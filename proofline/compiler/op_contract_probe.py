"""Dynamic PyTorch operator-contract prober and FX differential soundness verifier.

Complements Proofline's static rewrite verifier (`verify_rewrite_plan`) and Lean 4
soundness proofs (`proofs/RewriteAndLinkerSoundness.lean`) by dynamically verifying
two runtime properties against the installed PyTorch version on CPU:

1. `probe_torch_op_contracts()`:
   Probes every operator registered in `proofline.semantics.fx` (`_PURE`, `_VIEWS`)
   and `proofline.compiler.fx_rewrites` (`_CONTIGUOUS_OUTPUT_FUNCTIONS`,
   `_PRESERVE_FORMAT_LIKE_FUNCTIONS`) across contiguous, gapped-slice, transposed,
   broadcast-expanded, storage-offset, and empty tensors to detect:
     - silent non-contiguous returns on ops claimed `contiguous_output`,
     - silent storage aliasing (`data_ptr` sharing) on ops claimed fresh `_PURE`,
     - silent in-place `_version` mutation on `_PURE` or `_VIEWS` ops.

2. `verify_fx_equivalence()`:
   Runs multi-call differential execution comparing an original `nn.Module` against
   `optimize_fx_module(...)` on values, exception type parity, `data_ptr` aliasing
   matrices, `stride` / `is_contiguous`, and parameter/buffer values & `_version`.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from proofline.compiler.fx_rewrites import (
    _CONTIGUOUS_OUTPUT_FUNCTIONS,
    _PRESERVE_FORMAT_LIKE_FUNCTIONS,
    optimize_fx_module,
)
from proofline.semantics.fx import _PURE, _VIEWS


@dataclass(frozen=True, slots=True)
class OpContractViolation:
    """One concrete runtime contract mismatch observed on the active PyTorch build."""

    category: str
    op_name: str
    layout_case: str
    invariant: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "op_name": self.op_name,
            "layout_case": self.layout_case,
            "invariant": self.invariant,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class OpContractReport:
    """Summary of dynamic PyTorch operator-contract probing."""

    torch_version: str
    total_probed: int
    checks_by_category: dict[str, int]
    skipped_ops: tuple[str, ...]
    violations: tuple[OpContractViolation, ...] = ()

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "torch_version": self.torch_version,
            "passed": self.passed,
            "total_probed": self.total_probed,
            "checks_by_category": dict(self.checks_by_category),
            "skipped_ops": list(self.skipped_ops),
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(frozen=True, slots=True)
class FxEquivalenceFailure:
    """One differential discrepancy between original and Proofline-optimized FX execution."""

    call_index: int
    check: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_index": self.call_index,
            "check": self.check,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class FxEquivalenceReport:
    """Result of multi-call FX differential equivalence verification."""

    passed: bool
    semantics: str
    num_calls: int
    checked_calls: int
    stats: dict[str, int]
    failures: tuple[FxEquivalenceFailure, ...] = ()
    matched_exception_calls: int = 0
    compile_exception_matched: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "semantics": self.semantics,
            "num_calls": self.num_calls,
            "checked_calls": self.checked_calls,
            "matched_exception_calls": self.matched_exception_calls,
            "compile_exception_matched": self.compile_exception_matched,
            "stats": dict(self.stats),
            "failures": [f.to_dict() for f in self.failures],
        }


# ============================================================================
# Dynamic PyTorch Op-Contract Prober
# ============================================================================


def _make_layout_fixtures(seed: int = 0) -> dict[str, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(6, 10, generator=gen, dtype=torch.float32).abs() + 0.25
    return {
        "contiguous": base[:4, :6].contiguous(),
        "gapped_slice": base[:4, :6],
        "transposed": base[:6, :4].t(),
        "broadcast_expand": (torch.randn(1, 6, generator=gen).abs() + 0.25).expand(4, 6),
        "storage_offset": base[1:5, 2:8],
        "empty": torch.empty(0, 6, dtype=torch.float32),
    }


def _collect_tensors(obj: Any) -> list[Tensor]:
    if isinstance(obj, Tensor):
        return [obj]
    if isinstance(obj, (tuple, list)):
        out: list[Tensor] = []
        for item in obj:
            out.extend(_collect_tensors(item))
        return out
    return []


def _same_storage_region(a: Tensor, b: Tensor) -> bool:
    """Return True if two non-empty tensors share the same underlying storage."""
    if a.numel() == 0 or b.numel() == 0:
        return False
    try:
        return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    except (RuntimeError, NotImplementedError):
        return a.data_ptr() == b.data_ptr()


# Ops in `_PURE` that return Python scalars / metadata rather than tensors.
_METADATA_PURE_OPS: frozenset[str] = frozenset(
    {"size", "dim", "numel", "stride", "is_contiguous"}
)

# Ops in `_PURE` that are known to legitimately return a view / alias under
# specific degenerate inputs in PyTorch (audited explicitly if ever encountered).
_ALLOWED_PURE_NOOP_ALIAS: frozenset[str] = frozenset()


def _invoke_pure_op(name: str, x: Tensor) -> tuple[list[Tensor], Any] | None:
    """Execute one `_PURE` operator on tensor `x` (shape (R, C), positive values).

    Returns `(all_input_tensors, raw_output)` or `None` if this op requires
    specialized shapes that do not apply to `x` (e.g., empty tensor for conv).
    """
    r, c = int(x.shape[0]), int(x.shape[1])
    y = torch.full((r, c), 1.5, dtype=x.dtype)
    if not x.is_contiguous() and r > 0 and c > 0:
        y = torch.randn(r + 2, c + 2, dtype=x.dtype)[:r, :c].abs() + 0.5

    # Metadata queries
    if name == "size":
        return [x], x.size()
    if name == "dim":
        return [x], x.dim()
    if name == "numel":
        return [x], x.numel()
    if name == "stride":
        return [x], x.stride()
    if name == "is_contiguous":
        return [x], x.is_contiguous()

    # Pure unary elementwise ops
    unary_torch = {
        "abs", "neg", "square", "sqrt", "rsqrt", "reciprocal", "sin", "cos", "tan",
        "tanh", "sigmoid", "exp", "exp2", "expm1", "log", "log1p", "log2", "log10",
        "erf", "relu", "isfinite", "clone",
    }
    if name in unary_torch:
        return [x], getattr(torch, name)(x)

    unary_f = {
        "relu6", "leaky_relu", "gelu", "silu", "mish", "hardswish", "hardsigmoid", "softplus",
    }
    if name in unary_f:
        return [x], getattr(F, name)(x)

    if name in ("clamp", "clip"):
        return [x], getattr(torch, name)(x, min=0.1, max=2.0)
    if name == "clamp_min":
        return [x], torch.clamp_min(x, 0.5)
    if name == "clamp_max":
        return [x], torch.clamp_max(x, 1.5)
    if name == "pow":
        return [x], torch.pow(x, 2.0)

    # Pure binary elementwise & comparison ops
    binary_torch = {
        "add", "sub", "mul", "div", "true_divide", "floor_divide",
        "maximum", "minimum", "eq", "ne", "lt", "le", "gt", "ge",
    }
    if name in binary_torch:
        return [x, y], getattr(torch, name)(x, y)

    if name == "addcmul":
        return [x, y], torch.addcmul(x, y, y)
    if name == "addcdiv":
        return [x, y], torch.addcdiv(x, y, y)
    if name == "where":
        cond = x > 0.5
        return [x, y, cond], torch.where(cond, x, y)
    if name == "masked_fill":
        mask = x > 10.0
        return [x, mask], x.masked_fill(mask, 0.0)
    if name == "logical_not":
        b = x > 0.5
        return [b], torch.logical_not(b)
    if name in ("logical_and", "logical_or"):
        b1, b2 = x > 0.5, y > 0.5
        return [b1, b2], getattr(torch, name)(b1, b2)

    # Softmax / log_softmax
    if name in ("softmax", "log_softmax"):
        return [x], getattr(F, name)(x, dim=-1)
    if name == "_softmax":
        return [x], torch._C._nn._softmax(x, -1, False) if hasattr(torch._C._nn, "_softmax") else torch.ops.aten._softmax(x, -1, False)
    if name == "_log_softmax":
        return [x], torch._C._nn._log_softmax(x, -1, False) if hasattr(torch._C._nn, "_log_softmax") else torch.ops.aten._log_softmax(x, -1, False)

    # Contractions & convolutions
    if name in ("matmul", "mm"):
        w = torch.randn(c, 5, dtype=x.dtype)
        return [x, w], getattr(torch, name)(x, w)
    if name == "addmm":
        bias = torch.randn(5, dtype=x.dtype)
        w = torch.randn(c, 5, dtype=x.dtype)
        return [bias, x, w], torch.addmm(bias, x, w)
    if name == "bmm":
        xb = x.unsqueeze(0)
        wb = torch.randn(1, c, 5, dtype=x.dtype)
        return [xb, wb], torch.bmm(xb, wb)
    if name == "baddbmm":
        xb = x.unsqueeze(0)
        wb = torch.randn(1, c, 5, dtype=x.dtype)
        bb = torch.randn(1, r, 5, dtype=x.dtype)
        return [bb, xb, wb], torch.baddbmm(bb, xb, wb)
    if name == "mv":
        v = torch.randn(c, dtype=x.dtype)
        return [x, v], torch.mv(x, v)
    if name == "linear":
        w = torch.randn(5, c, dtype=x.dtype)
        b = torch.randn(5, dtype=x.dtype)
        return [x, w, b], F.linear(x, w, b)
    if name == "einsum":
        w = torch.randn(c, 5, dtype=x.dtype)
        return [x, w], torch.einsum("ij,jk->ik", x, w)
    if name == "conv1d":
        if r == 0:
            return None
        xc = x.unsqueeze(0)  # (1, r, c)
        w = torch.randn(3, r, 3, dtype=x.dtype)
        return [xc, w], F.conv1d(xc, w, padding=1)
    if name in ("conv2d", "convolution"):
        if r == 0:
            return None
        xc = x.unsqueeze(0).unsqueeze(0)  # (1, 1, r, c)
        w = torch.randn(2, 1, 3, 3, dtype=x.dtype)
        if name == "conv2d":
            return [xc, w], F.conv2d(xc, w, padding=1)
        return [xc, w], torch.convolution(xc, w, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
    if name == "conv3d":
        if r == 0:
            return None
        xc = x.unsqueeze(0).unsqueeze(0).unsqueeze(2).expand(1, 1, 3, r, c)
        w = torch.randn(2, 1, 3, 3, 3, dtype=x.dtype)
        return [xc, w], F.conv3d(xc, w, padding=1)

    # Normalizations
    if name == "layer_norm":
        w = torch.ones(c, dtype=x.dtype)
        b = torch.zeros(c, dtype=x.dtype)
        return [x, w, b], F.layer_norm(x, (c,), w, b)
    if name == "native_layer_norm":
        w = torch.ones(c, dtype=x.dtype)
        b = torch.zeros(c, dtype=x.dtype)
        return [x, w, b], torch.ops.aten.native_layer_norm(x, [c], w, b, 1e-5)[0]
    if name == "group_norm":
        if r == 0:
            return None
        xg = x.unsqueeze(0)  # (1, r, c)
        w = torch.ones(r, dtype=x.dtype)
        b = torch.zeros(r, dtype=x.dtype)
        return [xg, w, b], F.group_norm(xg, 1, w, b)
    if name == "rms_norm":
        if not hasattr(F, "rms_norm"):
            return None
        w = torch.ones(c, dtype=x.dtype)
        return [x, w], F.rms_norm(x, (c,), w)

    # Reductions
    if name in ("sum", "mean", "prod", "std", "var", "var_mean", "norm"):
        if r == 0 and name in ("std", "var", "var_mean"):
            return None
        return [x], getattr(torch, name)(x, dim=-1)
    if name in ("amax", "amin"):
        if r == 0:
            return None
        return [x], getattr(torch, name)(x, dim=-1)
    if name in ("max", "min"):
        if r == 0:
            return None
        res = getattr(torch, name)(x, dim=-1)
        return [x], res.values
    if name == "linalg_vector_norm":
        return [x], torch.linalg.vector_norm(x, dim=-1)

    # Creations & tensor assembly
    if name in ("zeros", "ones"):
        return [x], getattr(torch, name)((r, c), dtype=x.dtype)
    if name == "full":
        return [x], torch.full((r, c), 3.0, dtype=x.dtype)
    if name in ("zeros_like", "ones_like"):
        return [x], getattr(torch, name)(x)
    if name == "full_like":
        return [x], torch.full_like(x, 3.0)
    if name in ("new_ones", "new_zeros"):
        return [x], getattr(x, name)((r, c))
    if name == "arange":
        return [x], torch.arange(c, dtype=x.dtype)
    if name in ("tril", "triu"):
        return [x], getattr(torch, name)(x)
    if name == "_to_copy":
        return [x], torch.ops.aten._to_copy(x, dtype=x.dtype)
    if name == "cat":
        return [x, y], torch.cat([x, y], dim=0)
    if name == "stack":
        return [x, y], torch.stack([x, y], dim=0)
    if name == "repeat":
        return [x], x.repeat(2, 1)
    if name == "index_select":
        if r == 0:
            return None
        idx = torch.tensor([0, min(1, r - 1)], dtype=torch.long)
        return [x, idx], torch.index_select(x, 0, idx)
    if name == "gather":
        if r == 0:
            return None
        idx = torch.zeros((r, 2), dtype=torch.long)
        return [x, idx], torch.gather(x, 1, idx)

    return None


def _invoke_view_op(name: str, x: Tensor) -> tuple[list[Tensor], Any] | None:
    """Execute one `_VIEWS` operator on tensor `x` (shape (R, C))."""
    r, c = int(x.shape[0]), int(x.shape[1])
    if name == "t":
        return [x], x.t()
    if name == "transpose":
        return [x], x.transpose(0, 1)
    if name == "permute":
        return [x], x.permute(1, 0)
    if name in ("moveaxis", "movedim"):
        return [x], getattr(x, name)(0, 1)
    if name in ("swapaxes", "swapdims"):
        return [x], getattr(x, name)(0, 1)
    if name == "view":
        return [x], x.view(r, c)
    if name == "view_as":
        ref = torch.empty(r, c, dtype=x.dtype)
        return [x, ref], x.view_as(ref)
    if name == "reshape":
        return [x], x.reshape(r, c)
    if name == "reshape_as":
        ref = torch.empty(r, c, dtype=x.dtype)
        return [x, ref], x.reshape_as(ref)
    if name == "flatten":
        return [x], x.flatten()
    if name == "unflatten":
        return [x], x.unflatten(1, (2, c // 2)) if c % 2 == 0 and c > 0 else x.unflatten(1, (1, c))
    if name == "squeeze":
        return [x], x.squeeze()
    if name == "unsqueeze":
        return [x], x.unsqueeze(0)
    if name == "detach":
        return [x], x.detach()
    if name == "split":
        return [x], x.split(max(1, c // 2), dim=1)
    if name == "split_with_sizes":
        if c >= 2:
            return [x], x.split_with_sizes([c // 2, c - c // 2], dim=1)
        return [x], x.split_with_sizes([c], dim=1)
    if name == "chunk":
        return [x], x.chunk(2, dim=1)
    if name == "unbind":
        return [x], x.unbind(dim=0)
    if name == "expand":
        return [x], x.unsqueeze(0).expand(2, r, c)
    if name == "expand_as":
        ref = torch.empty(2, r, c, dtype=x.dtype)
        return [x, ref], x.unsqueeze(0).expand_as(ref)
    if name == "narrow":
        return [x], x.narrow(1, 0, max(0, c - 1))
    if name == "select":
        if r == 0:
            return None
        return [x], x.select(0, 0)
    if name == "slice":
        return [x], x[:, : max(0, c - 1)]
    if name == "as_strided":
        if r == 0 or c == 0:
            return None
        return [x], torch.as_strided(x, (r, c), x.stride(), x.storage_offset())
    if name == "diagonal":
        return [x], x.diagonal()
    if name == "unfold":
        if c < 2:
            return None
        return [x], x.unfold(1, 2, 1)
    if name == "contiguous":
        return [x], x.contiguous()
    if name == "to":
        return [x], x.to(dtype=x.dtype)
    if name == "type_as":
        ref = torch.empty(1, dtype=x.dtype)
        return [x, ref], x.type_as(ref)
    if name in ("float", "double", "half", "bfloat16", "long", "int", "bool"):
        return [x], getattr(x, name)()
    if name == "real":
        xc = torch.complex(x, x)
        return [xc], xc.real
    if name == "imag":
        xc = torch.complex(x, x)
        return [xc], xc.imag
    if name in ("conj", "resolve_conj", "resolve_neg"):
        xc = torch.complex(x, x)
        return [xc], getattr(xc, name)()
    if name == "alias":
        return [x], torch.ops.aten.alias(x)
    if name == "_unsafe_view":
        if not x.is_contiguous():
            return None
        return [x], torch.ops.aten._unsafe_view(x, [r * c])
    if name == "_reshape_alias":
        if not x.is_contiguous():
            return None
        return [x], torch.ops.aten._reshape_alias(x, [r, c], [c, 1])
    if name == "view_as_real":
        xc = torch.complex(x, x)
        return [xc], torch.view_as_real(xc)
    if name == "view_as_complex":
        if not x.is_contiguous() or c < 2 or r == 0:
            return None
        xr = x[:, :2].contiguous()
        return [xr], torch.view_as_complex(xr)
    return None


def probe_torch_op_contracts(
    *,
    include_pure: bool = True,
    include_views: bool = True,
    include_contiguous: bool = True,
    include_preserve_format: bool = True,
    seed: int = 0,
) -> OpContractReport:
    """Dynamically probe Proofline's PyTorch operator contracts on CPU.

    Verifies every op in `_CONTIGUOUS_OUTPUT_FUNCTIONS`, `_PRESERVE_FORMAT_LIKE_FUNCTIONS`,
    `_PURE`, and `_VIEWS` across contiguous, gapped-slice, transposed, broadcast-expanded,
    storage-offset, and empty tensors.
    """
    fixtures = _make_layout_fixtures(seed=seed)
    violations: list[OpContractViolation] = []
    skipped: list[str] = []
    counts: dict[str, int] = {
        "contiguous_output": 0,
        "preserve_format_like": 0,
        "pure": 0,
        "views": 0,
    }

    if include_contiguous:
        gen_4d = torch.Generator().manual_seed(seed + 101)
        channels_last_4d = (
            torch.randn(2, 3, 4, 6, generator=gen_4d, dtype=torch.float32).abs() + 0.25
        ).to(memory_format=torch.channels_last)
        contiguous_fixtures = {**fixtures, "channels_last_4d": channels_last_4d}
        lin = nn.Linear(6, 5).eval()
        for layout_name, x in contiguous_fixtures.items():
            # 1) Every function in _CONTIGUOUS_OUTPUT_FUNCTIONS
            for fn in sorted(_CONTIGUOUS_OUTPUT_FUNCTIONS, key=lambda f: f.__name__):
                fname = fn.__name__
                counts["contiguous_output"] += 1
                v0 = x._version
                if fn is torch.zeros or fn is torch.ones or fn is torch.empty:
                    out = fn(tuple(x.shape), dtype=x.dtype)
                elif fn is torch.full:
                    out = fn(tuple(x.shape), 2.0, dtype=x.dtype)
                elif fn is torch.cat:
                    out = fn([x, x], dim=1 if x.dim() == 4 else 0)
                elif fn is torch.stack:
                    out = fn([x, x], dim=0)
                elif fn is torch.arange:
                    out = fn(max(1, int(x.shape[-1])), dtype=x.dtype)
                elif fn is torch.linspace:
                    out = fn(0.0, 1.0, max(1, int(x.shape[-1])), dtype=x.dtype)
                elif fn is torch.nn.functional.linear:
                    out = fn(x, lin.weight, lin.bias)
                else:
                    skipped.append(f"contiguous:{fname}")
                    continue
                if x._version != v0:
                    violations.append(
                        OpContractViolation(
                            "contiguous_output", fname, layout_name, "no_input_mutation",
                            f"input _version changed {v0} -> {x._version}",
                        )
                    )
                if not out.is_contiguous():
                    violations.append(
                        OpContractViolation(
                            "contiguous_output", fname, layout_name, "contiguous_output",
                            f"output not contiguous (shape={tuple(out.shape)}, stride={out.stride()})",
                        )
                    )
                if _same_storage_region(x, out):
                    violations.append(
                        OpContractViolation(
                            "contiguous_output", fname, layout_name, "fresh_storage",
                            "claimed contiguous-output creator aliased input storage",
                        )
                    )

            # 2) Fresh-allocating methods/modules guaranteed contiguous_output by _is_contiguous_output
            method_probes: list[tuple[str, Callable[[Tensor], Tensor]]] = [
                ("nn.Linear", lambda t: lin(t)),
                ("clone(contiguous_format)", lambda t: t.clone(memory_format=torch.contiguous_format)),
                ("new_zeros", lambda t: t.new_zeros(tuple(t.shape))),
                ("new_ones", lambda t: t.new_ones(tuple(t.shape))),
                ("new_empty", lambda t: t.new_empty(tuple(t.shape))),
                ("new_full", lambda t: t.new_full(tuple(t.shape), 1.0)),
            ]
            for mname, fn_m in method_probes:
                counts["contiguous_output"] += 1
                v0 = x._version
                out = fn_m(x)
                if x._version != v0:
                    violations.append(
                        OpContractViolation(
                            "contiguous_output", mname, layout_name, "no_input_mutation",
                            f"input _version changed {v0} -> {x._version}",
                        )
                    )
                if not out.is_contiguous():
                    violations.append(
                        OpContractViolation(
                            "contiguous_output", mname, layout_name, "contiguous_output",
                            f"output not contiguous (shape={tuple(out.shape)}, stride={out.stride()})",
                        )
                    )
                if out.storage_offset() != 0:
                    violations.append(
                        OpContractViolation(
                            "contiguous_output", mname, layout_name, "zero_storage_offset",
                            f"claimed fresh contiguous creator returned storage_offset={out.storage_offset()}",
                        )
                    )

    if include_preserve_format:
        gen_4d_pf = torch.Generator().manual_seed(seed + 102)
        pf_fixtures = {
            **fixtures,
            "channels_last_4d": (
                torch.randn(2, 3, 4, 6, generator=gen_4d_pf, dtype=torch.float32).abs() + 0.25
            ).to(memory_format=torch.channels_last),
        }
        for layout_name, x in pf_fixtures.items():
            for fn in sorted(_PRESERVE_FORMAT_LIKE_FUNCTIONS, key=lambda f: f.__name__):
                fname = fn.__name__
                counts["preserve_format_like"] += 1
                v0 = x._version
                if fn is torch.full_like:
                    out_contig = fn(x, 2.0, memory_format=torch.contiguous_format)
                    out_default = fn(x, 2.0)
                else:
                    out_contig = fn(x, memory_format=torch.contiguous_format)
                    out_default = fn(x)
                if x._version != v0:
                    violations.append(
                        OpContractViolation(
                            "preserve_format_like", fname, layout_name, "no_input_mutation",
                            f"input _version changed {v0} -> {x._version}",
                        )
                    )
                if not out_contig.is_contiguous():
                    violations.append(
                        OpContractViolation(
                            "preserve_format_like", fname, layout_name, "contiguous_with_explicit_format",
                            f"memory_format=contiguous_format produced non-contiguous {out_contig.stride()}",
                        )
                    )
                if _same_storage_region(x, out_contig):
                    violations.append(
                        OpContractViolation(
                            "preserve_format_like", fname, layout_name, "fresh_storage",
                            "like-creator aliased input storage",
                        )
                    )
                # Sanity check: transposed default preserve_format stays non-contiguous
                if layout_name == "transposed" and out_default.is_contiguous():
                    violations.append(
                        OpContractViolation(
                            "preserve_format_like", fname, layout_name, "preserve_format_assumption_changed",
                            "default preserve_format unexpectedly returned contiguous on transposed tensor",
                        )
                    )

    if include_pure:
        for op_name in sorted(_PURE):
            any_probed = False
            for layout_name, x in fixtures.items():
                res = _invoke_pure_op(op_name, x)
                if res is None:
                    continue
                any_probed = True
                counts["pure"] += 1
                inputs, out = res
                # Capture versions by re-running on cloned views? Wait: capture before invoke!
                # Re-verify cleanly with pre-captured versions on fresh inputs:
                del inputs, out
            if not any_probed:
                skipped.append(f"pure:{op_name}")
                continue
            for layout_name, x_orig in fixtures.items():
                x_run = x_orig
                v_before = x_run._version
                res = _invoke_pure_op(op_name, x_run)
                if res is None:
                    continue
                inputs, out = res
                if x_run._version != v_before:
                    violations.append(
                        OpContractViolation(
                            "pure", op_name, layout_name, "no_input_mutation",
                            f"input _version mutated {v_before} -> {x_run._version}",
                        )
                    )
                if op_name in _METADATA_PURE_OPS or op_name in _ALLOWED_PURE_NOOP_ALIAS:
                    continue
                out_tensors = _collect_tensors(out)
                for ot in out_tensors:
                    for inp in inputs:
                        if _same_storage_region(inp, ot):
                            violations.append(
                                OpContractViolation(
                                    "pure", op_name, layout_name, "fresh_non_aliasing_pure",
                                    f"_PURE op '{op_name}' returned tensor aliasing input storage "
                                    f"(must be in _VIEWS, not _PURE)",
                                )
                            )
                            break

    if include_views:
        for op_name in sorted(_VIEWS):
            any_probed = False
            for layout_name, x_orig in fixtures.items():
                v_before = x_orig._version
                res = _invoke_view_op(op_name, x_orig)
                if res is None:
                    continue
                any_probed = True
                counts["views"] += 1
                if x_orig._version != v_before:
                    violations.append(
                        OpContractViolation(
                            "views", op_name, layout_name, "no_input_mutation",
                            f"_VIEWS op mutated input _version {v_before} -> {x_orig._version}",
                        )
                    )
            if not any_probed:
                skipped.append(f"views:{op_name}")

    return OpContractReport(
        torch_version=str(torch.__version__),
        total_probed=sum(counts.values()),
        checks_by_category=counts,
        skipped_ops=tuple(skipped),
        violations=tuple(violations),
    )


# ============================================================================
# Reusable Multi-Call FX Differential Equivalence Verifier
# ============================================================================


def _clone_arg(arg: Any) -> Any:
    """Clone nested inputs while preserving object identity (`a is b`), shared
    underlying storage aliasing across views, exact strides, and `storage_offset`."""
    obj_memo: dict[int, Any] = {}
    storage_memo: dict[tuple[int, int], Any] = {}

    def _clone_tensor_view(t: Tensor) -> Tensor:
        obj_id = id(t)
        if obj_id in obj_memo:
            return obj_memo[obj_id]
        try:
            src_storage = t.untyped_storage()
            s_ptr = int(src_storage.data_ptr())
            s_nbytes = int(src_storage.nbytes())
            if s_ptr != 0 and s_nbytes > 0:
                s_key = (s_ptr, s_nbytes)
                if s_key not in storage_memo:
                    storage_memo[s_key] = src_storage.clone()
                dst_storage = storage_memo[s_key]
            else:
                dst_storage = src_storage.clone()
            cloned = torch.empty(0, dtype=t.dtype, device=t.device)
            cloned.set_(dst_storage, t.storage_offset(), t.size(), t.stride())
            cloned = cloned.detach().requires_grad_(t.requires_grad)
        except (RuntimeError, NotImplementedError):
            cloned = t.detach().clone().requires_grad_(t.requires_grad)
        obj_memo[obj_id] = cloned
        return cloned

    def _walk(x: Any) -> Any:
        if isinstance(x, Tensor):
            return _clone_tensor_view(x)
        x_id = id(x)
        if x_id in obj_memo:
            return obj_memo[x_id]
        if isinstance(x, tuple):
            res = tuple(_walk(item) for item in x)
            obj_memo[x_id] = res
            return res
        if isinstance(x, list):
            res_l: list[Any] = []
            obj_memo[x_id] = res_l
            for item in x:
                res_l.append(_walk(item))
            return res_l
        if isinstance(x, dict):
            res_d: dict[Any, Any] = {}
            obj_memo[x_id] = res_d
            for k, v in x.items():
                res_d[k] = _walk(v)
            return res_d
        return copy.deepcopy(x)

    return _walk(arg)


def _flatten_tensors(obj: Any, path: str = "out") -> list[tuple[str, Tensor]]:
    if isinstance(obj, Tensor):
        return [(path, obj)]
    if isinstance(obj, (tuple, list)):
        res: list[tuple[str, Tensor]] = []
        for i, item in enumerate(obj):
            res.extend(_flatten_tensors(item, f"{path}[{i}]"))
        return res
    if isinstance(obj, dict):
        res = []
        for k, v in obj.items():
            res.extend(_flatten_tensors(v, f"{path}[{k!r}]"))
        return res
    return []


def _compare_outputs(
    expected: Any,
    actual: Any,
    *,
    call_index: int,
    path: str,
    rtol: float,
    atol: float,
    check_strides: bool,
    failures: list[FxEquivalenceFailure],
) -> None:
    if isinstance(expected, Tensor):
        if not isinstance(actual, Tensor):
            failures.append(
                FxEquivalenceFailure(
                    call_index, "output_type", f"{path}: expected Tensor, got {type(actual).__name__}"
                )
            )
            return
        if expected.dtype != actual.dtype:
            failures.append(
                FxEquivalenceFailure(
                    call_index, "dtype", f"{path}: expected dtype {expected.dtype}, got {actual.dtype}"
                )
            )
            return
        if expected.shape != actual.shape:
            failures.append(
                FxEquivalenceFailure(
                    call_index, "shape", f"{path}: expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}"
                )
            )
            return
        if check_strides and expected.numel() > 0:
            if expected.is_contiguous() != actual.is_contiguous():
                failures.append(
                    FxEquivalenceFailure(
                        call_index,
                        "contiguity",
                        f"{path}: expected is_contiguous={expected.is_contiguous()}, "
                        f"got {actual.is_contiguous()} (strides {expected.stride()} vs {actual.stride()})",
                    )
                )
            elif expected.stride() != actual.stride():
                failures.append(
                    FxEquivalenceFailure(
                        call_index,
                        "stride",
                        f"{path}: expected stride {expected.stride()}, got {actual.stride()}",
                    )
                )
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
        except AssertionError as exc:
            failures.append(
                FxEquivalenceFailure(call_index, "value", f"{path}: {str(exc).splitlines()[0]}")
            )
        return

    if isinstance(expected, (tuple, list)):
        if type(expected) is not type(actual) or len(expected) != len(actual):
            failures.append(
                FxEquivalenceFailure(
                    call_index,
                    "container",
                    f"{path}: expected {type(expected).__name__} len={len(expected)}, "
                    f"got {type(actual).__name__} len={len(actual) if hasattr(actual, '__len__') else 'N/A'}",
                )
            )
            return
        for i, (e_item, a_item) in enumerate(zip(expected, actual, strict=True)):
            _compare_outputs(
                e_item,
                a_item,
                call_index=call_index,
                path=f"{path}[{i}]",
                rtol=rtol,
                atol=atol,
                check_strides=check_strides,
                failures=failures,
            )
        return

    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or set(expected.keys()) != set(actual.keys()):
            failures.append(
                FxEquivalenceFailure(call_index, "mapping_keys", f"{path}: mapping keys mismatch")
            )
            return
        for k in expected:
            _compare_outputs(
                expected[k],
                actual[k],
                call_index=call_index,
                path=f"{path}[{k!r}]",
                rtol=rtol,
                atol=atol,
                check_strides=check_strides,
                failures=failures,
            )
        return

    if isinstance(expected, float) and isinstance(actual, float):
        if abs(expected - actual) > atol + rtol * abs(expected):
            failures.append(
                FxEquivalenceFailure(call_index, "scalar_float", f"{path}: {expected!r} vs {actual!r}")
            )
        return

    if expected != actual or type(expected) is not type(actual):
        failures.append(
            FxEquivalenceFailure(
                call_index,
                "scalar",
                f"{path}: expected {expected!r} ({type(expected).__name__}), "
                f"got {actual!r} ({type(actual).__name__})",
            )
        )


def _snapshot_state(module: nn.Module) -> dict[str, tuple[Tensor, int]]:
    snap: dict[str, tuple[Tensor, int]] = {}
    for name, p in module.named_parameters():
        snap[f"param:{name}"] = (p.detach().clone(), int(p._version))
    for name, b in module.named_buffers():
        snap[f"buffer:{name}"] = (b.detach().clone(), int(b._version))
    return snap


def verify_fx_equivalence(
    model: nn.Module,
    example_inputs: Any,
    *,
    semantics: str = "algebraic",
    rewrite_policy: str | None = None,
    num_calls: int = 2,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    check_strides: bool = True,
    check_data_ptr_independence: bool = True,
    check_state_parity: bool = True,
) -> FxEquivalenceReport:
    """Differentially verify `optimize_fx_module(model, example_inputs)` across `num_calls` runs.

    Checks:
      1. Zero mutation of the caller's original `model` during tracing / shape propagation.
      2. Exception-type equivalence (if reference raises, optimized must raise the same type;
         if reference succeeds, optimized must succeed).
      3. Output tensor values, dtypes, shapes, contiguity, and strides.
      4. Pairwise `data_ptr` / storage aliasing matrix parity across all returned tensors.
      5. Parameter and buffer values and `_version` delta parity across all shared state.
    """
    if num_calls < 1:
        raise ValueError(f"num_calls must be >= 1, got {num_calls}")

    supplied: tuple[Any, ...] = (
        tuple(example_inputs) if isinstance(example_inputs, (tuple, list)) else (example_inputs,)
    )
    failures: list[FxEquivalenceFailure] = []

    ref = copy.deepcopy(model).eval()
    before_model_state = _snapshot_state(model)
    before_ref_state = _snapshot_state(ref)

    opt_exc: Exception | None = None
    stats: dict[str, int] = {}
    opt: nn.Module | None = None
    try:
        opt, stats = optimize_fx_module(
            model,
            _clone_arg(supplied) if len(supplied) != 1 else _clone_arg(supplied[0]),
            rewrite_policy=rewrite_policy,
            semantics=semantics,
        )
    except Exception as exc:
        opt_exc = exc

    # Verify original model was NOT mutated by optimize_fx_module.
    after_model_state = _snapshot_state(model)
    for key, (val0, ver0) in before_model_state.items():
        val1, ver1 = after_model_state[key]
        if ver0 != ver1:
            failures.append(
                FxEquivalenceFailure(
                    -1, "caller_state_version", f"optimize_fx_module mutated {key} _version {ver0} -> {ver1}"
                )
            )
        elif not torch.equal(val0, val1):
            failures.append(
                FxEquivalenceFailure(
                    -1, "caller_state_value", f"optimize_fx_module mutated {key} tensor values"
                )
            )

    if opt_exc is not None or opt is None:
        # Check whether reference itself raises the same exception on call 0 (e.g. invalid view during ShapeProp).
        ref_exc: Exception | None = None
        try:
            ref(*_clone_arg(supplied))
        except Exception as exc:
            ref_exc = exc
        compile_exc_matched = False
        if ref_exc is None:
            failures.append(
                FxEquivalenceFailure(
                    -1,
                    "optimize_raised",
                    f"optimize_fx_module raised {type(opt_exc).__name__}: {opt_exc} while reference succeeded",
                )
            )
        elif type(ref_exc) is not type(opt_exc):
            failures.append(
                FxEquivalenceFailure(
                    -1,
                    "exception_type_mismatch",
                    f"reference raised {type(ref_exc).__name__}, optimize_fx_module raised {type(opt_exc).__name__}",
                )
            )
        else:
            compile_exc_matched = True
        return FxEquivalenceReport(
            passed=len(failures) == 0,
            semantics=semantics,
            num_calls=num_calls,
            checked_calls=0,
            matched_exception_calls=1 if compile_exc_matched else 0,
            compile_exception_matched=compile_exc_matched,
            stats=stats,
            failures=tuple(failures),
        )

    before_opt_state = _snapshot_state(opt)
    shared_state_keys = sorted(set(before_ref_state.keys()) & set(before_opt_state.keys()))

    # Initial shared state must match before call 0 (detects ShapeProp mutation on `opt`).
    if check_state_parity:
        for key in shared_state_keys:
            r_val, _ = before_ref_state[key]
            o_val, _ = before_opt_state[key]
            if r_val.shape == o_val.shape and r_val.dtype == o_val.dtype:
                try:
                    torch.testing.assert_close(o_val, r_val, rtol=rtol, atol=atol, equal_nan=True)
                except AssertionError:
                    failures.append(
                        FxEquivalenceFailure(
                            -1, "initial_state_drift", f"optimized {key} drifted before first call"
                        )
                    )

    checked_calls = 0
    matched_exception_calls = 0
    for call_idx in range(num_calls):
        ref_inputs = _clone_arg(supplied)
        opt_inputs = _clone_arg(supplied)
        ref_state_pre = _snapshot_state(ref)
        opt_state_pre = _snapshot_state(opt)

        ref_err: Exception | None = None
        opt_err: Exception | None = None
        ref_out: Any = None
        opt_out: Any = None

        try:
            ref_out = ref(*ref_inputs)
        except Exception as exc:
            ref_err = exc
        try:
            opt_out = opt(*opt_inputs)
        except Exception as exc:
            opt_err = exc

        if ref_err is not None or opt_err is not None:
            if ref_err is None:
                failures.append(
                    FxEquivalenceFailure(
                        call_idx,
                        "unexpected_exception",
                        f"reference succeeded, optimized raised {type(opt_err).__name__}: {opt_err}",
                    )
                )
            elif opt_err is None:
                failures.append(
                    FxEquivalenceFailure(
                        call_idx,
                        "missing_exception",
                        f"reference raised {type(ref_err).__name__}: {ref_err}, optimized succeeded",
                    )
                )
            elif type(ref_err) is not type(opt_err):
                failures.append(
                    FxEquivalenceFailure(
                        call_idx,
                        "exception_type_mismatch",
                        f"reference raised {type(ref_err).__name__}, optimized raised {type(opt_err).__name__}",
                    )
                )
            else:
                matched_exception_calls += 1
            continue

        checked_calls += 1

        _compare_outputs(
            ref_out,
            opt_out,
            call_index=call_idx,
            path="out",
            rtol=rtol,
            atol=atol,
            check_strides=check_strides,
            failures=failures,
        )

        if check_data_ptr_independence:
            ref_tensors = _flatten_tensors(ref_out)
            opt_tensors = _flatten_tensors(opt_out)
            ref_in_tensors = _flatten_tensors(ref_inputs, path="in")
            opt_in_tensors = _flatten_tensors(opt_inputs, path="in")
            if len(ref_tensors) == len(opt_tensors):
                n_t = len(ref_tensors)
                for i in range(n_t):
                    ri_path, ri = ref_tensors[i]
                    _, oi = opt_tensors[i]
                    if ri.numel() == 0:
                        continue
                    # 1) Output-to-output aliasing: check BOTH data_ptr AND underlying storage
                    #    (catches distinct-offset views of the same buffer) plus storage_offset.
                    for j in range(i + 1, n_t):
                        rj_path, rj = ref_tensors[j]
                        _, oj = opt_tensors[j]
                        if rj.numel() == 0:
                            continue
                        ref_same_ptr = ri.data_ptr() == rj.data_ptr()
                        opt_same_ptr = oi.data_ptr() == oj.data_ptr()
                        if ref_same_ptr != opt_same_ptr:
                            failures.append(
                                FxEquivalenceFailure(
                                    call_idx,
                                    "data_ptr_aliasing",
                                    f"aliasing mismatch between {ri_path} and {rj_path}: "
                                    f"ref={ref_same_ptr}, opt={opt_same_ptr}",
                                )
                            )
                        ref_same_st = _same_storage_region(ri, rj)
                        opt_same_st = _same_storage_region(oi, oj)
                        if ref_same_st != opt_same_st:
                            failures.append(
                                FxEquivalenceFailure(
                                    call_idx,
                                    "storage_aliasing",
                                    f"storage aliasing mismatch between {ri_path} and {rj_path}: "
                                    f"ref={ref_same_st}, opt={opt_same_st}",
                                )
                            )
                    # 2) Output-to-input aliasing (catches views aliasing input storage/offset).
                    if len(ref_in_tensors) == len(opt_in_tensors):
                        for (rin_path, rin), (_, oin) in zip(ref_in_tensors, opt_in_tensors, strict=True):
                            if rin.numel() == 0:
                                continue
                            ref_oi_st = _same_storage_region(ri, rin)
                            opt_oi_st = _same_storage_region(oi, oin)
                            if ref_oi_st != opt_oi_st:
                                failures.append(
                                    FxEquivalenceFailure(
                                        call_idx,
                                        "input_output_storage_aliasing",
                                        f"input/output storage aliasing mismatch between {ri_path} and {rin_path}: "
                                        f"ref={ref_oi_st}, opt={opt_oi_st}",
                                    )
                                )
                            ref_oi_ptr = ri.data_ptr() == rin.data_ptr()
                            opt_oi_ptr = oi.data_ptr() == oin.data_ptr()
                            if ref_oi_ptr != opt_oi_ptr:
                                failures.append(
                                    FxEquivalenceFailure(
                                        call_idx,
                                        "input_output_data_ptr_aliasing",
                                        f"input/output data_ptr aliasing mismatch between {ri_path} and {rin_path}: "
                                        f"ref={ref_oi_ptr}, opt={opt_oi_ptr}",
                                    )
                                )

        if check_state_parity:
            ref_state_post = _snapshot_state(ref)
            opt_state_post = _snapshot_state(opt)
            for key in shared_state_keys:
                r_pre_v = ref_state_pre[key][1]
                o_pre_v = opt_state_pre[key][1]
                r_post_val, r_post_v = ref_state_post[key]
                o_post_val, o_post_v = opt_state_post[key]
                if (r_post_v - r_pre_v) != (o_post_v - o_pre_v):
                    failures.append(
                        FxEquivalenceFailure(
                            call_idx,
                            "state_version_delta",
                            f"{key} _version delta mismatch: ref=+{r_post_v - r_pre_v}, "
                            f"opt=+{o_post_v - o_pre_v}",
                        )
                    )
                if r_post_val.shape == o_post_val.shape and r_post_val.dtype == o_post_val.dtype:
                    try:
                        torch.testing.assert_close(
                            o_post_val, r_post_val, rtol=rtol, atol=atol, equal_nan=True
                        )
                    except AssertionError:
                        failures.append(
                            FxEquivalenceFailure(
                                call_idx, "state_value_drift", f"{key} values diverged after call {call_idx}"
                            )
                        )

    return FxEquivalenceReport(
        passed=len(failures) == 0,
        semantics=semantics,
        num_calls=num_calls,
        checked_calls=checked_calls,
        matched_exception_calls=matched_exception_calls,
        compile_exception_matched=False,
        stats=stats,
        failures=tuple(failures),
    )


__all__ = [
    "FxEquivalenceFailure",
    "FxEquivalenceReport",
    "OpContractReport",
    "OpContractViolation",
    "probe_torch_op_contracts",
    "verify_fx_equivalence",
]
