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
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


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
    """One differential discrepancy between reference and candidate execution."""

    call_index: int
    check: str
    detail: str
    layout: str = "original"

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_index": self.call_index,
            "layout": self.layout,
            "check": self.check,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class ModelEquivalenceReport:
    """Compact differential equivalence report for arbitrary PyTorch reference vs candidate."""

    passed: bool
    verdict: str
    num_calls: int
    checked_calls: int
    matched_exception_calls: int
    layouts_tested: tuple[str, ...]
    max_fwd_abs_diff: float | None
    max_grad_abs_diff: float | None
    nonfinite_detected: bool
    first_diverging_op: str | None
    suggested_action: str
    failures: tuple[FxEquivalenceFailure, ...] = ()

    def to_agent_dict(self) -> dict[str, Any]:
        """Return a token-efficient, strict-JSON failure/pass contract for AI coding agents."""
        first = self.failures[0].to_dict() if self.failures else None
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "checked_calls": self.checked_calls,
            "matched_exception_calls": self.matched_exception_calls,
            "layouts_tested": list(self.layouts_tested),
            "max_fwd_abs_diff": self.max_fwd_abs_diff,
            "max_grad_abs_diff": self.max_grad_abs_diff,
            "nonfinite_detected": self.nonfinite_detected,
            "first_diverging_op": self.first_diverging_op,
            "first_failure": first,
            "failure_count": len(self.failures),
            "suggested_action": self.suggested_action,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.to_agent_dict(),
            "num_calls": self.num_calls,
            "failures": [f.to_dict() for f in self.failures],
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
    verdict: str = "PASS"
    max_fwd_abs_diff: float | None = None
    max_grad_abs_diff: float | None = None
    layouts_tested: tuple[str, ...] = ("original",)
    first_diverging_op: str | None = None
    suggested_action: str = "Equivalent across all checked calls, layouts, and state invariants."

    def to_agent_dict(self) -> dict[str, Any]:
        first = self.failures[0].to_dict() if self.failures else None
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "semantics": self.semantics,
            "checked_calls": self.checked_calls,
            "matched_exception_calls": self.matched_exception_calls,
            "compile_exception_matched": self.compile_exception_matched,
            "layouts_tested": list(self.layouts_tested),
            "max_fwd_abs_diff": self.max_fwd_abs_diff,
            "max_grad_abs_diff": self.max_grad_abs_diff,
            "first_diverging_op": self.first_diverging_op,
            "first_failure": first,
            "failure_count": len(self.failures),
            "suggested_action": self.suggested_action,
            "stats": dict(self.stats),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "semantics": self.semantics,
            "num_calls": self.num_calls,
            "checked_calls": self.checked_calls,
            "matched_exception_calls": self.matched_exception_calls,
            "compile_exception_matched": self.compile_exception_matched,
            "layouts_tested": list(self.layouts_tested),
            "max_fwd_abs_diff": self.max_fwd_abs_diff,
            "max_grad_abs_diff": self.max_grad_abs_diff,
            "first_diverging_op": self.first_diverging_op,
            "suggested_action": self.suggested_action,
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
    from proofline.compiler.fx_rewrites import (
        _CONTIGUOUS_OUTPUT_FUNCTIONS,
        _PRESERVE_FORMAT_LIKE_FUNCTIONS,
    )
    from proofline.semantics.fx import _PURE, _VIEWS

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


def _safe_max_abs_diff(expected: Tensor, actual: Tensor) -> tuple[float | None, bool]:
    """Compute finite max abs diff (including complex imaginary parts) without raising."""
    if expected.numel() == 0 or expected.shape != actual.shape:
        return 0.0, False
    try:
        if expected.is_complex() or actual.is_complex():
            e_c = expected.detach().to(torch.complex128)
            a_c = actual.detach().to(torch.complex128)
            e_fin = torch.isfinite(e_c.real) & torch.isfinite(e_c.imag)
            a_fin = torch.isfinite(a_c.real) & torch.isfinite(a_c.imag)
            nonfinite = bool((~e_fin).any().item() or (~a_fin).any().item())
            both_fin = e_fin & a_fin
            if not bool(both_fin.any().item()):
                return (0.0 if not nonfinite else None), nonfinite
            diff = float((e_c[both_fin] - a_c[both_fin]).abs().max().item())
            return (diff if math.isfinite(diff) else None), nonfinite
        e_f = expected.detach().to(torch.float64)
        a_f = actual.detach().to(torch.float64)
        e_fin = torch.isfinite(e_f)
        a_fin = torch.isfinite(a_f)
        nonfinite = bool((~e_fin).any().item() or (~a_fin).any().item())
        both_fin = e_fin & a_fin
        if not bool(both_fin.any().item()):
            return (0.0 if not nonfinite else None), nonfinite
        diff = float((e_f[both_fin] - a_f[both_fin]).abs().max().item())
        return (diff if math.isfinite(diff) else None), nonfinite
    except Exception:
        return None, False


def _compare_outputs(
    expected: Any,
    actual: Any,
    *,
    call_index: int,
    layout: str = "original",
    path: str,
    rtol: float,
    atol: float,
    check_strides: bool,
    failures: list[FxEquivalenceFailure],
    diff_tracker: list[float],
    nonfinite_flag: list[bool],
) -> None:
    if isinstance(expected, Tensor):
        if not isinstance(actual, Tensor):
            failures.append(
                FxEquivalenceFailure(
                    call_index, "output_type", f"{path}: expected Tensor, got {type(actual).__name__}", layout
                )
            )
            return
        if expected.dtype != actual.dtype:
            failures.append(
                FxEquivalenceFailure(
                    call_index, "dtype", f"{path}: expected dtype {expected.dtype}, got {actual.dtype}", layout
                )
            )
            return
        if expected.shape != actual.shape:
            failures.append(
                FxEquivalenceFailure(
                    call_index, "shape", f"{path}: expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}", layout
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
                        layout,
                    )
                )
            elif expected.stride() != actual.stride():
                failures.append(
                    FxEquivalenceFailure(
                        call_index,
                        "stride",
                        f"{path}: expected stride {expected.stride()}, got {actual.stride()}",
                        layout,
                    )
                )
        mdiff, has_nf = _safe_max_abs_diff(expected, actual)
        if mdiff is not None:
            diff_tracker.append(mdiff)
        if has_nf:
            nonfinite_flag[0] = True
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
        except AssertionError as exc:
            failures.append(
                FxEquivalenceFailure(call_index, "value", f"{path}: {str(exc).splitlines()[0]}", layout)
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
                    layout,
                )
            )
            return
        for i, (e_item, a_item) in enumerate(zip(expected, actual, strict=True)):
            _compare_outputs(
                e_item,
                a_item,
                call_index=call_index,
                layout=layout,
                path=f"{path}[{i}]",
                rtol=rtol,
                atol=atol,
                check_strides=check_strides,
                failures=failures,
                diff_tracker=diff_tracker,
                nonfinite_flag=nonfinite_flag,
            )
        return

    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or set(expected.keys()) != set(actual.keys()):
            failures.append(
                FxEquivalenceFailure(call_index, "mapping_keys", f"{path}: mapping keys mismatch", layout)
            )
            return
        for k in expected:
            _compare_outputs(
                expected[k],
                actual[k],
                call_index=call_index,
                layout=layout,
                path=f"{path}[{k!r}]",
                rtol=rtol,
                atol=atol,
                check_strides=check_strides,
                failures=failures,
                diff_tracker=diff_tracker,
                nonfinite_flag=nonfinite_flag,
            )
        return

    if isinstance(expected, float) and isinstance(actual, float):
        e_nan, a_nan = math.isnan(expected), math.isnan(actual)
        e_fin, a_fin = math.isfinite(expected), math.isfinite(actual)
        if not e_fin or not a_fin:
            nonfinite_flag[0] = True
            if e_nan and a_nan:
                return
            if expected == actual:
                return
            failures.append(
                FxEquivalenceFailure(call_index, "scalar_float", f"{path}: {expected!r} vs {actual!r}", layout)
            )
            return
        diff_tracker.append(abs(expected - actual))
        if abs(expected - actual) > atol + rtol * abs(expected):
            failures.append(
                FxEquivalenceFailure(call_index, "scalar_float", f"{path}: {expected!r} vs {actual!r}", layout)
            )
        return

    if expected != actual or type(expected) is not type(actual):
        failures.append(
            FxEquivalenceFailure(
                call_index,
                "scalar",
                f"{path}: expected {expected!r} ({type(expected).__name__}), "
                f"got {actual!r} ({type(actual).__name__})",
                layout,
            )
        )


def _snapshot_state(module: Any) -> dict[str, tuple[Tensor, int]]:
    if not isinstance(module, nn.Module):
        return {}
    snap: dict[str, tuple[Tensor, int]] = {}
    for name, p in module.named_parameters():
        snap[f"param:{name}"] = (p.detach().clone(), int(p._version))
    for name, b in module.named_buffers():
        snap[f"buffer:{name}"] = (b.detach().clone(), int(b._version))
    return snap


def _split_call_inputs(example_inputs: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Normalize positional, keyword (`dict`), or mixed `(args_tuple, kwargs_dict)` inputs."""
    if isinstance(example_inputs, dict) and all(isinstance(k, str) for k in example_inputs):
        return (), dict(example_inputs)
    if (
        isinstance(example_inputs, tuple)
        and len(example_inputs) == 2
        and isinstance(example_inputs[0], tuple)
        and isinstance(example_inputs[1], dict)
        and all(isinstance(k, str) for k in example_inputs[1])
    ):
        return example_inputs[0], dict(example_inputs[1])
    if isinstance(example_inputs, (tuple, list)):
        return tuple(example_inputs), {}
    return (example_inputs,), {}


def _capture_rng_state(cuda_devices: Sequence[int]) -> tuple[Any, Tensor, dict[int, Tensor]]:
    import random as _random

    py_state = _random.getstate()
    cpu_state = torch.random.get_rng_state()
    cuda_states: dict[int, Tensor] = {}
    if cuda_devices and torch.cuda.is_available():
        for dev in cuda_devices:
            cuda_states[dev] = torch.cuda.get_rng_state(dev)
    return py_state, cpu_state, cuda_states


def _restore_rng_state(state: tuple[Any, Tensor, dict[int, Tensor]]) -> None:
    import random as _random

    py_state, cpu_state, cuda_states = state
    _random.setstate(py_state)
    torch.random.set_rng_state(cpu_state)
    for dev, st in cuda_states.items():
        torch.cuda.set_rng_state(st, dev)


def _make_noncontig_offset_view(t: Tensor) -> Tensor:
    """Return a value-identical view with storage_offset >= 1 and non-contiguous stride (incl. 1D)."""
    if t.numel() == 0 or t.dim() == 0:
        return t.detach().clone().requires_grad_(t.requires_grad)
    if t.dim() == 1:
        n = int(t.shape[0])
        backing = torch.empty(2 * n + 1, dtype=t.dtype, device=t.device)
        view = backing[1::2][:n]
        with torch.no_grad():
            view.copy_(t.detach())
        return view.detach().requires_grad_(t.requires_grad)
    padded_shape = tuple(int(s) + (1 if i == t.dim() - 1 else 0) for i, s in enumerate(t.shape))
    total_padded = 1
    for d in padded_shape:
        total_padded *= d
    backing = torch.empty(total_padded + 1, dtype=t.dtype, device=t.device)
    view_pad = backing[1:].view(*padded_shape)
    slices = tuple(slice(0, int(s)) for s in t.shape)
    view = view_pad[slices]
    with torch.no_grad():
        view.copy_(t.detach())
    return view.detach().requires_grad_(t.requires_grad)


def _derive_stress_inputs(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> list[tuple[str, tuple[tuple[Any, ...], dict[str, Any]]]]:
    """Derive deterministic layout-stress input suites preserving logical values, object ties,
    and shared-storage aliasing across distinct input views."""
    base_pair = (args, kwargs)
    cases: list[tuple[str, tuple[tuple[Any, ...], dict[str, Any]]]] = [("original", base_pair)]
    flat = _flatten_tensors(base_pair, path="in")
    if not flat:
        return cases

    # Detect backing storages shared by >1 distinct tensor object so stress transforms
    # never break caller-supplied view aliasing across separate inputs.
    storage_obj_ids: dict[tuple[int, int], set[int]] = {}
    for _, t in flat:
        try:
            st = t.untyped_storage()
            s_ptr, s_nb = int(st.data_ptr()), int(st.nbytes())
            if s_ptr != 0 and s_nb > 0:
                storage_obj_ids.setdefault((s_ptr, s_nb), set()).add(id(t))
        except (RuntimeError, NotImplementedError):
            pass
    shared_storages = {k for k, ids in storage_obj_ids.items() if len(ids) > 1}

    def _storage_key(t: Tensor) -> tuple[int, int] | None:
        try:
            st = t.untyped_storage()
            s_ptr, s_nb = int(st.data_ptr()), int(st.nbytes())
            if s_ptr != 0 and s_nb > 0:
                return (s_ptr, s_nb)
        except (RuntimeError, NotImplementedError):
            pass
        return None

    # 1) Non-contiguous + storage_offset >= 1 view
    memo_nc: dict[int, Any] = {}
    shared_nc_backing: dict[tuple[int, int], tuple[Any, int]] = {}

    def _to_nc(x: Any) -> Any:
        if isinstance(x, Tensor):
            if id(x) not in memo_nc:
                sk = _storage_key(x)
                if sk is not None and sk in shared_storages:
                    if sk not in shared_nc_backing:
                        src_st = x.untyped_storage()
                        elem_b = max(1, x.element_size())
                        padded = torch.empty(int(src_st.nbytes()) + elem_b, dtype=torch.uint8, device=x.device)
                        padded[elem_b:].copy_(torch.empty(0, dtype=torch.uint8, device=x.device).set_(src_st))
                        shared_nc_backing[sk] = (padded.untyped_storage(), elem_b)
                    dst_st, pad_b = shared_nc_backing[sk]
                    extra_elems = pad_b // max(1, x.element_size())
                    v = torch.empty(0, dtype=x.dtype, device=x.device)
                    v.set_(dst_st, x.storage_offset() + extra_elems, x.size(), x.stride())
                    memo_nc[id(x)] = v.detach().requires_grad_(x.requires_grad)
                else:
                    memo_nc[id(x)] = _make_noncontig_offset_view(x)
            return memo_nc[id(x)]
        if isinstance(x, tuple):
            return tuple(_to_nc(v) for v in x)
        if isinstance(x, list):
            return [_to_nc(v) for v in x]
        if isinstance(x, dict):
            return {k: _to_nc(v) for k, v in x.items()}
        return copy.deepcopy(x)

    if any(t.dim() >= 1 and t.numel() > 0 for _, t in flat):
        cases.append(("noncontig_offset", (_to_nc(args), _to_nc(kwargs))))

    # 2) 4D channels_last stress layout when any unshared 4D tensor has spatial/channel extent > 1
    has_4d = any(
        t.dim() == 4
        and t.numel() > 0
        and int(t.shape[1]) > 1
        and int(t.shape[2]) * int(t.shape[3]) > 1
        and (_storage_key(t) not in shared_storages)
        for _, t in flat
    )
    if has_4d:
        memo_cl: dict[int, Any] = {}
        shared_cl_backing: dict[tuple[int, int], Any] = {}

        def _to_cl(x: Any) -> Any:
            if isinstance(x, Tensor):
                if id(x) not in memo_cl:
                    sk = _storage_key(x)
                    if sk is not None and sk in shared_storages:
                        if sk not in shared_cl_backing:
                            shared_cl_backing[sk] = x.untyped_storage().clone()
                        v = torch.empty(0, dtype=x.dtype, device=x.device)
                        v.set_(shared_cl_backing[sk], x.storage_offset(), x.size(), x.stride())
                        memo_cl[id(x)] = v.detach().requires_grad_(x.requires_grad)
                    elif x.dim() == 4 and x.numel() > 0:
                        memo_cl[id(x)] = (
                            x.detach()
                            .to(memory_format=torch.channels_last)
                            .requires_grad_(x.requires_grad)
                        )
                    else:
                        memo_cl[id(x)] = x.detach().clone().requires_grad_(x.requires_grad)
                return memo_cl[id(x)]
            if isinstance(x, tuple):
                return tuple(_to_cl(v) for v in x)
            if isinstance(x, list):
                return [_to_cl(v) for v in x]
            if isinstance(x, dict):
                return {k: _to_cl(v) for k, v in x.items()}
            return copy.deepcopy(x)

        cases.append(("channels_last", (_to_cl(args), _to_cl(kwargs))))

    return cases


def _enable_float_input_grads(obj: Any) -> list[tuple[str, Tensor]]:
    """Mark every floating-point or complex leaf tensor in cloned inputs `requires_grad_(True)`."""
    leaves: list[tuple[str, Tensor]] = []
    seen: set[int] = set()
    for path, t in _flatten_tensors(obj, path="in"):
        if id(t) in seen:
            continue
        seen.add(id(t))
        if t.is_floating_point() or t.is_complex():
            t.requires_grad_(True)
            leaves.append((path, t))
    return leaves


def _differentiable_scalar_probes(out: Any) -> list[tuple[str, Tensor]]:
    """Build distinct deterministic real scalar projections for each differentiable output.

    Using per-output VJP probes (and distinct non-collinear cosine weights per output index)
    prevents Jacobian swaps across equal-shaped outputs from canceling out.
    """
    probes: list[tuple[str, Tensor]] = []
    for out_idx, (path, t) in enumerate(_flatten_tensors(out, path="out")):
        if (t.is_floating_point() or t.is_complex()) and t.requires_grad and t.numel() > 0:
            real_view = torch.view_as_real(t) if t.is_complex() else t
            idx_vec = torch.arange(real_view.numel(), device=real_view.device, dtype=torch.float64)
            weights = torch.cos((out_idx + 1) * 1.37 + idx_vec * 0.73 + 0.19) + 1.25
            probe = weights.to(dtype=real_view.dtype).reshape(real_view.shape)
            probes.append((path, (real_view * probe).sum()))
    if len(probes) > 8:
        acc = probes[0][1]
        for _, item in probes[1:]:
            acc = acc + item
        return [("combined", acc)]
    return probes


def _weighted_scalar_loss(out: Any) -> Tensor | None:
    """Backward-compatible single scalar projection helper using distinct per-output weights."""
    probes = _differentiable_scalar_probes(out)
    if not probes:
        return None
    acc = probes[0][1]
    for _, item in probes[1:]:
        acc = acc + item
    return acc


def _classify_failures(
    failures: Sequence[FxEquivalenceFailure],
    first_diverging_op: str | None = None,
) -> tuple[str, str]:
    """Map concrete failure checks to a single actionable verdict and 1-line next step."""
    if not failures:
        return "PASS", "Equivalent across all checked calls, layouts, gradients, and state invariants."
    first = failures[0]
    chk = first.check
    if chk in ("grad_value", "grad_missing", "grad_unexpected", "grad_shape", "grad_dtype", "backward_exception"):
        return (
            "GRAD_DRIFT",
            f"Backward gradient mismatch ({first.detail}); inspect custom autograd/checkpoint/detach boundaries.",
        )
    if chk in ("contiguity", "stride"):
        return (
            "STRIDE_OR_LAYOUT_DRIFT",
            f"Output layout/stride diverged on '{first.layout}' ({first.detail}); preserve memory_format or materialize contiguous copy before layout-sensitive ops.",
        )
    if chk in (
        "data_ptr_aliasing",
        "storage_aliasing",
        "input_output_storage_aliasing",
        "input_output_data_ptr_aliasing",
    ):
        return (
            "ALIASING_DRIFT",
            f"Storage aliasing parity failed ({first.detail}); disable CSE/in-place reuse on tensors whose storage identity is observable.",
        )
    if chk in (
        "state_version_delta",
        "state_value_drift",
        "state_presence_drift",
        "input_version_delta",
        "input_value_drift",
        "initial_state_drift",
        "caller_state_version",
        "caller_state_value",
    ):
        return (
            "STATE_DRIFT",
            f"Parameter/buffer state drifted across calls ({first.detail}); avoid baking or mutating shared weights/buffers during compilation or tracing.",
        )
    if chk == "all_calls_raised":
        return (
            "ALL_CALLS_RAISED",
            f"Both models raised on every call with 0 successful forwards ({first.detail}); fix the input spec/shapes or pass allow_all_exceptions=True if testing exception-only parity.",
        )
    if chk in ("unexpected_exception", "missing_exception", "exception_type_mismatch", "optimize_raised"):
        return (
            "EXCEPTION_MISMATCH",
            f"Exception behavior diverged on '{first.layout}' ({first.detail}); inspect view/shape guards or fall back to semantics='exact'.",
        )
    if chk in ("output_type", "dtype", "shape", "container", "mapping_keys", "scalar"):
        return (
            "STRUCTURAL_MISMATCH",
            f"Output structure/dtype/shape changed ({first.detail}); align candidate return contract with reference.",
        )
    op_hint = f" around `{first_diverging_op}`" if first_diverging_op else ""
    return (
        "VALUE_DRIFT",
        f"Numerical drift on '{first.layout}'{op_hint} ({first.detail}); run locate-error or relax/disable algebraic reassociation/fusion.",
    )


def _try_localize_first_op(
    reference: Any,
    candidate: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    rtol: float,
    atol: float,
    eval_mode: bool,
) -> str | None:
    """Best-effort hook into Proofline's error locator to pinpoint the first diverging layer."""
    if not (isinstance(reference, nn.Module) and isinstance(candidate, nn.Module)):
        return None
    try:
        from proofline.experiments.error_locator import locate_operator_error

        if kwargs:
            inp: Any = (args, kwargs) if args else kwargs
        else:
            inp = args[0] if len(args) == 1 else args
        rep = locate_operator_error(
            reference,
            candidate,
            inp,
            eval_mode=eval_mode,
            rtol=rtol,
            atol=atol,
        )
        ll = rep.get("layer_localization")
        if isinstance(ll, Mapping):
            first_layer = ll.get("first_divergence_layer")
            if isinstance(first_layer, Mapping) and first_layer.get("path"):
                return str(first_layer["path"])
        sm = rep.get("summary")
        if isinstance(sm, Mapping):
            culprit = sm.get("primary_culprit_op")
            if isinstance(culprit, Mapping) and culprit.get("path"):
                return str(culprit["path"])
            if isinstance(sm.get("first_divergence_layer"), str) and sm["first_divergence_layer"]:
                return str(sm["first_divergence_layer"])
    except Exception:
        return None
    return None


def verify_model_equivalence(
    reference: Callable[..., Any],
    candidate: Callable[..., Any],
    example_inputs: Any,
    *,
    num_calls: int = 2,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    check_strides: bool = True,
    check_data_ptr_independence: bool = True,
    check_state_parity: bool = True,
    check_backward: bool = False,
    stress_layouts: bool = False,
    eval_mode: bool = True,
    localize_on_fail: bool = False,
    allow_all_exceptions: bool = False,
) -> ModelEquivalenceReport:
    """Differentially verify ANY candidate PyTorch module/callable against a reference.

    Designed as a zero-GPU, deterministic oracle for coding agents and compiler passes:
      1. Preserves input object identity `(z, z)`, shared storage views, strides, and `storage_offset`.
      2. Optionally sweeps layout stress variants (`noncontig_offset`, 4D `channels_last`).
      3. Runs `num_calls` consecutive calls to detect multi-call parameter/buffer `_version` drift.
      4. Optionally runs deterministic non-uniform backward pass verifying input & parameter gradients.
      5. Checks output-to-output and output-to-input aliasing matrices, strides, and exception types.
      6. Produces a compact, JSON-safe `agent_diagnosis` with optional `first_diverging_op` localization.
    """
    if num_calls < 1:
        raise ValueError(f"num_calls must be >= 1, got {num_calls}")

    base_args, base_kwargs = _split_call_inputs(example_inputs)
    layout_suites = (
        _derive_stress_inputs(base_args, base_kwargs)
        if stress_layouts
        else [("original", (base_args, base_kwargs))]
    )
    failures: list[FxEquivalenceFailure] = []
    fwd_diffs: list[float] = []
    grad_diffs: list[float] = []
    nonfinite_flag = [False]
    checked_calls = 0
    matched_exception_calls = 0
    first_matched_exc: tuple[str, Exception] | None = None

    for layout_name, (layout_args, layout_kwargs) in layout_suites:
        ref = copy.deepcopy(reference)
        cand = copy.deepcopy(candidate)
        if isinstance(ref, nn.Module):
            ref.train(not eval_mode)
        if isinstance(cand, nn.Module):
            cand.train(not eval_mode)

        before_ref_state = _snapshot_state(ref)
        before_cand_state = _snapshot_state(cand)
        shared_state_keys = sorted(set(before_ref_state.keys()) & set(before_cand_state.keys()))

        if check_state_parity and layout_name == "original":
            for key in shared_state_keys:
                r_val, _ = before_ref_state[key]
                c_val, _ = before_cand_state[key]
                if r_val.shape == c_val.shape and r_val.dtype == c_val.dtype:
                    try:
                        torch.testing.assert_close(c_val, r_val, rtol=rtol, atol=atol, equal_nan=True)
                    except AssertionError:
                        failures.append(
                            FxEquivalenceFailure(
                                -1, "initial_state_drift", f"candidate {key} drifted before first call", layout_name
                            )
                        )

        cuda_devs: list[int] = sorted(
            {
                t.get_device()
                for _, t in _flatten_tensors((layout_args, layout_kwargs), path="in")
                if t.is_cuda
            }
            | (
                {p.get_device() for p in ref.parameters() if p.is_cuda}
                if isinstance(ref, nn.Module)
                else set()
            )
            | (
                {p.get_device() for p in cand.parameters() if p.is_cuda}
                if isinstance(cand, nn.Module)
                else set()
            )
        )

        for call_idx in range(num_calls):
            ref_args, ref_kwargs = _clone_arg((layout_args, layout_kwargs))
            cand_args, cand_kwargs = _clone_arg((layout_args, layout_kwargs))
            ref_in_leaves = _enable_float_input_grads((ref_args, ref_kwargs)) if check_backward else []
            cand_in_leaves = _enable_float_input_grads((cand_args, cand_kwargs)) if check_backward else []
            if check_backward:
                if isinstance(ref, nn.Module):
                    ref.zero_grad(set_to_none=True)
                if isinstance(cand, nn.Module):
                    cand.zero_grad(set_to_none=True)

            ref_in_pre = [
                (p, t, int(t._version))
                for p, t in _flatten_tensors((ref_args, ref_kwargs), path="in")
            ]
            cand_in_pre = [
                (p, t, int(t._version))
                for p, t in _flatten_tensors((cand_args, cand_kwargs), path="in")
            ]
            ref_state_pre = _snapshot_state(ref)
            cand_state_pre = _snapshot_state(cand)

            ref_err: Exception | None = None
            cand_err: Exception | None = None
            ref_out: Any = None
            cand_out: Any = None

            rng_pre = _capture_rng_state(cuda_devs)
            ctx_ref = torch.enable_grad() if check_backward else torch.no_grad()
            with ctx_ref:
                try:
                    ref_out = ref(*ref_args, **ref_kwargs)
                except Exception as exc:
                    ref_err = exc
            _restore_rng_state(rng_pre)
            ctx_cand = torch.enable_grad() if check_backward else torch.no_grad()
            with ctx_cand:
                try:
                    cand_out = cand(*cand_args, **cand_kwargs)
                except Exception as exc:
                    cand_err = exc

            if ref_err is not None or cand_err is not None:
                if ref_err is None:
                    failures.append(
                        FxEquivalenceFailure(
                            call_idx,
                            "unexpected_exception",
                            f"reference succeeded, candidate raised {type(cand_err).__name__}: {cand_err}",
                            layout_name,
                        )
                    )
                elif cand_err is None:
                    failures.append(
                        FxEquivalenceFailure(
                            call_idx,
                            "missing_exception",
                            f"reference raised {type(ref_err).__name__}: {ref_err}, candidate succeeded",
                            layout_name,
                        )
                    )
                elif type(ref_err) is not type(cand_err):
                    failures.append(
                        FxEquivalenceFailure(
                            call_idx,
                            "exception_type_mismatch",
                            f"reference raised {type(ref_err).__name__}, candidate raised {type(cand_err).__name__}",
                            layout_name,
                        )
                    )
                else:
                    matched_exception_calls += 1
                    if first_matched_exc is None:
                        first_matched_exc = (layout_name, ref_err)
                continue

            checked_calls += 1

            _compare_outputs(
                ref_out,
                cand_out,
                call_index=call_idx,
                layout=layout_name,
                path="out",
                rtol=rtol,
                atol=atol,
                check_strides=check_strides,
                failures=failures,
                diff_tracker=fwd_diffs,
                nonfinite_flag=nonfinite_flag,
            )

            # Check caller-observable input mutations (e.g. candidate doing x.zero_() in place).
            if check_state_parity and len(ref_in_pre) == len(cand_in_pre):
                for (ip, rt, rv0), (_, ct, cv0) in zip(ref_in_pre, cand_in_pre, strict=True):
                    rd = int(rt._version) - rv0
                    cd = int(ct._version) - cv0
                    if rd != cd:
                        failures.append(
                            FxEquivalenceFailure(
                                call_idx,
                                "input_version_delta",
                                f"{ip} input _version delta mismatch: ref=+{rd}, cand=+{cd}",
                                layout_name,
                            )
                        )
                    if rt.shape == ct.shape and rt.dtype == ct.dtype:
                        try:
                            torch.testing.assert_close(
                                ct.detach(), rt.detach(), rtol=rtol, atol=atol, equal_nan=True
                            )
                        except AssertionError:
                            failures.append(
                                FxEquivalenceFailure(
                                    call_idx,
                                    "input_value_drift",
                                    f"{ip} input tensor values diverged after forward call {call_idx}",
                                    layout_name,
                                )
                            )

            if check_data_ptr_independence:
                ref_tensors = _flatten_tensors(ref_out)
                cand_tensors = _flatten_tensors(cand_out)
                ref_in_tensors = _flatten_tensors((ref_args, ref_kwargs), path="in")
                cand_in_tensors = _flatten_tensors((cand_args, cand_kwargs), path="in")
                if len(ref_tensors) == len(cand_tensors):
                    n_t = len(ref_tensors)
                    for i in range(n_t):
                        ri_path, ri = ref_tensors[i]
                        _, ci = cand_tensors[i]
                        if ri.numel() == 0:
                            continue
                        for j in range(i + 1, n_t):
                            rj_path, rj = ref_tensors[j]
                            _, cj = cand_tensors[j]
                            if rj.numel() == 0:
                                continue
                            ref_same_ptr = ri.data_ptr() == rj.data_ptr()
                            cand_same_ptr = ci.data_ptr() == cj.data_ptr()
                            if ref_same_ptr != cand_same_ptr:
                                failures.append(
                                    FxEquivalenceFailure(
                                        call_idx,
                                        "data_ptr_aliasing",
                                        f"aliasing mismatch between {ri_path} and {rj_path}: "
                                        f"ref={ref_same_ptr}, cand={cand_same_ptr}",
                                        layout_name,
                                    )
                                )
                            ref_same_st = _same_storage_region(ri, rj)
                            cand_same_st = _same_storage_region(ci, cj)
                            if ref_same_st != cand_same_st:
                                failures.append(
                                    FxEquivalenceFailure(
                                        call_idx,
                                        "storage_aliasing",
                                        f"storage aliasing mismatch between {ri_path} and {rj_path}: "
                                        f"ref={ref_same_st}, cand={cand_same_st}",
                                        layout_name,
                                    )
                                )
                        if len(ref_in_tensors) == len(cand_in_tensors):
                            for (rin_path, rin), (_, cin) in zip(ref_in_tensors, cand_in_tensors, strict=True):
                                if rin.numel() == 0:
                                    continue
                                ref_oi_st = _same_storage_region(ri, rin)
                                cand_oi_st = _same_storage_region(ci, cin)
                                if ref_oi_st != cand_oi_st:
                                    failures.append(
                                        FxEquivalenceFailure(
                                            call_idx,
                                            "input_output_storage_aliasing",
                                            f"input/output storage aliasing mismatch between {ri_path} and {rin_path}: "
                                            f"ref={ref_oi_st}, cand={cand_oi_st}",
                                            layout_name,
                                        )
                                    )
                                ref_oi_ptr = ri.data_ptr() == rin.data_ptr()
                                cand_oi_ptr = ci.data_ptr() == cin.data_ptr()
                                if ref_oi_ptr != cand_oi_ptr:
                                    failures.append(
                                        FxEquivalenceFailure(
                                            call_idx,
                                            "input_output_data_ptr_aliasing",
                                            f"input/output data_ptr aliasing mismatch between {ri_path} and {rin_path}: "
                                            f"ref={ref_oi_ptr}, cand={cand_oi_ptr}",
                                            layout_name,
                                        )
                                    )

            if check_backward:
                with torch.enable_grad():
                    ref_probes = _differentiable_scalar_probes(ref_out)
                    cand_probes = _differentiable_scalar_probes(cand_out)
                    if len(ref_probes) != len(cand_probes):
                        failures.append(
                            FxEquivalenceFailure(
                                call_idx,
                                "grad_missing",
                                f"differentiable output count mismatch: ref={len(ref_probes)}, cand={len(cand_probes)}",
                                layout_name,
                            )
                        )
                    elif ref_probes:
                        shared_param_names: list[str] = []
                        ref_params_map: dict[str, Tensor] = {}
                        cand_params_map: dict[str, Tensor] = {}
                        if isinstance(ref, nn.Module) and isinstance(cand, nn.Module):
                            ref_params_map = dict(ref.named_parameters())
                            cand_params_map = dict(cand.named_parameters())
                            shared_param_names = sorted(
                                set(ref_params_map.keys()) & set(cand_params_map.keys())
                            )
                        ref_targets = [t for _, t in ref_in_leaves] + [
                            ref_params_map[n] for n in shared_param_names
                        ]
                        cand_targets = [t for _, t in cand_in_leaves] + [
                            cand_params_map[n] for n in shared_param_names
                        ]
                        target_labels = [f"{p}.grad" for p, _ in ref_in_leaves] + [
                            f"param:{n}.grad" for n in shared_param_names
                        ]
                        n_probes = len(ref_probes)
                        for p_idx, ((r_lbl, r_loss), (_, c_loss)) in enumerate(
                            zip(ref_probes, cand_probes, strict=True)
                        ):
                            retain = p_idx < n_probes - 1
                            ref_bwd_err: Exception | None = None
                            cand_bwd_err: Exception | None = None
                            ref_grads: tuple[Tensor | None, ...] = ()
                            cand_grads: tuple[Tensor | None, ...] = ()
                            try:
                                if ref_targets:
                                    ref_grads = torch.autograd.grad(
                                        r_loss, ref_targets, retain_graph=retain, allow_unused=True
                                    )
                            except Exception as exc:
                                ref_bwd_err = exc
                            try:
                                if cand_targets:
                                    cand_grads = torch.autograd.grad(
                                        c_loss, cand_targets, retain_graph=retain, allow_unused=True
                                    )
                            except Exception as exc:
                                cand_bwd_err = exc
                            if ref_bwd_err is not None or cand_bwd_err is not None:
                                if type(ref_bwd_err) is not type(cand_bwd_err) or not allow_all_exceptions:
                                    failures.append(
                                        FxEquivalenceFailure(
                                            call_idx,
                                            "backward_exception",
                                            f"[{r_lbl}] backward error: ref={type(ref_bwd_err).__name__ if ref_bwd_err else None} ({ref_bwd_err}), "
                                            f"cand={type(cand_bwd_err).__name__ if cand_bwd_err else None} ({cand_bwd_err})",
                                            layout_name,
                                        )
                                    )
                                continue
                            for t_lbl, rg, cg in zip(target_labels, ref_grads, cand_grads, strict=True):
                                if rg is None and cg is None:
                                    continue
                                if (rg is None) != (cg is None):
                                    failures.append(
                                        FxEquivalenceFailure(
                                            call_idx,
                                            "grad_missing" if cg is None else "grad_unexpected",
                                            f"[{r_lbl}] {t_lbl}: presence mismatch (ref={rg is not None}, cand={cg is not None})",
                                            layout_name,
                                        )
                                    )
                                    continue
                                assert rg is not None and cg is not None
                                if rg.dtype != cg.dtype:
                                    failures.append(
                                        FxEquivalenceFailure(
                                            call_idx,
                                            "grad_dtype",
                                            f"[{r_lbl}] {t_lbl}: expected grad dtype {rg.dtype}, got {cg.dtype}",
                                            layout_name,
                                        )
                                    )
                                    continue
                                if rg.shape != cg.shape:
                                    failures.append(
                                        FxEquivalenceFailure(
                                            call_idx,
                                            "grad_shape",
                                            f"[{r_lbl}] {t_lbl}: expected grad shape {tuple(rg.shape)}, got {tuple(cg.shape)}",
                                            layout_name,
                                        )
                                    )
                                    continue
                                gdiff, gnf = _safe_max_abs_diff(rg, cg)
                                if gdiff is not None:
                                    grad_diffs.append(gdiff)
                                if gnf:
                                    nonfinite_flag[0] = True
                                try:
                                    torch.testing.assert_close(cg, rg, rtol=rtol, atol=atol, equal_nan=True)
                                except AssertionError as exc:
                                    failures.append(
                                        FxEquivalenceFailure(
                                            call_idx,
                                            "grad_value",
                                            f"[{r_lbl}] {t_lbl}: {str(exc).splitlines()[0]}",
                                            layout_name,
                                        )
                                    )

            if check_state_parity:
                ref_state_post = _snapshot_state(ref)
                cand_state_post = _snapshot_state(cand)
                post_keys = sorted(
                    set(shared_state_keys) | (set(ref_state_post.keys()) & set(cand_state_post.keys()))
                )
                for key in post_keys:
                    r_post = ref_state_post.get(key)
                    c_post = cand_state_post.get(key)
                    if r_post is None and c_post is None:
                        continue
                    if (r_post is None) != (c_post is None):
                        failures.append(
                            FxEquivalenceFailure(
                                call_idx,
                                "state_presence_drift",
                                f"{key} presence mismatch after call {call_idx}: "
                                f"ref={'present' if r_post is not None else 'None'}, "
                                f"cand={'present' if c_post is not None else 'None'}",
                                layout_name,
                            )
                        )
                        continue
                    assert r_post is not None and c_post is not None
                    r_post_val, r_post_v = r_post
                    c_post_val, c_post_v = c_post
                    r_pre = ref_state_pre.get(key)
                    c_pre = cand_state_pre.get(key)
                    if r_pre is not None and c_pre is not None:
                        if (r_post_v - r_pre[1]) != (c_post_v - c_pre[1]):
                            failures.append(
                                FxEquivalenceFailure(
                                    call_idx,
                                    "state_version_delta",
                                    f"{key} _version delta mismatch: ref=+{r_post_v - r_pre[1]}, "
                                    f"cand=+{c_post_v - c_pre[1]}",
                                    layout_name,
                                )
                            )
                    if r_post_val.shape == c_post_val.shape and r_post_val.dtype == c_post_val.dtype:
                        try:
                            torch.testing.assert_close(
                                c_post_val, r_post_val, rtol=rtol, atol=atol, equal_nan=True
                            )
                        except AssertionError:
                            failures.append(
                                FxEquivalenceFailure(
                                    call_idx,
                                    "state_value_drift",
                                    f"{key} values diverged after call {call_idx}",
                                    layout_name,
                                )
                            )

    if not failures and checked_calls == 0 and matched_exception_calls > 0 and not allow_all_exceptions:
        lay, exc_obj = first_matched_exc if first_matched_exc is not None else ("original", RuntimeError("unknown"))
        failures.append(
            FxEquivalenceFailure(
                0,
                "all_calls_raised",
                f"both models raised {type(exc_obj).__name__}: {exc_obj} on all {matched_exception_calls} calls",
                lay,
            )
        )

    first_div_op: str | None = None
    if failures and localize_on_fail and any(f.check == "value" for f in failures):
        first_div_op = _try_localize_first_op(
            reference, candidate, base_args, base_kwargs, rtol=rtol, atol=atol, eval_mode=eval_mode
        )
    verdict, suggested_action = _classify_failures(failures, first_diverging_op=first_div_op)
    max_fwd = max(fwd_diffs) if fwd_diffs else None
    max_grad = max(grad_diffs) if grad_diffs else None

    return ModelEquivalenceReport(
        passed=len(failures) == 0,
        verdict=verdict,
        num_calls=num_calls,
        checked_calls=checked_calls,
        matched_exception_calls=matched_exception_calls,
        layouts_tested=tuple(name for name, _ in layout_suites),
        max_fwd_abs_diff=max_fwd,
        max_grad_abs_diff=max_grad,
        nonfinite_detected=nonfinite_flag[0],
        first_diverging_op=first_div_op,
        suggested_action=suggested_action,
        failures=tuple(failures),
    )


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
    check_backward: bool = False,
    stress_layouts: bool = False,
    localize_on_fail: bool = False,
    allow_all_exceptions: bool = True,
) -> FxEquivalenceReport:
    """Differentially verify `optimize_fx_module(model, example_inputs)` across `num_calls` runs."""
    from proofline.compiler.fx_rewrites import optimize_fx_module

    if num_calls < 1:
        raise ValueError(f"num_calls must be >= 1, got {num_calls}")

    supplied: tuple[Any, ...] = (
        tuple(example_inputs) if isinstance(example_inputs, (tuple, list)) else (example_inputs,)
    )
    failures: list[FxEquivalenceFailure] = []

    ref = copy.deepcopy(model).eval()
    before_model_state = _snapshot_state(model)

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
        verdict, action = _classify_failures(failures)
        return FxEquivalenceReport(
            passed=len(failures) == 0,
            semantics=semantics,
            num_calls=num_calls,
            checked_calls=0,
            matched_exception_calls=1 if compile_exc_matched else 0,
            compile_exception_matched=compile_exc_matched,
            stats=stats,
            failures=tuple(failures),
            verdict=verdict,
            suggested_action=action,
        )

    mrep = verify_model_equivalence(
        ref,
        opt,
        supplied,
        num_calls=num_calls,
        rtol=rtol,
        atol=atol,
        check_strides=check_strides,
        check_data_ptr_independence=check_data_ptr_independence,
        check_state_parity=check_state_parity,
        check_backward=check_backward,
        stress_layouts=stress_layouts,
        eval_mode=True,
        localize_on_fail=localize_on_fail,
        allow_all_exceptions=allow_all_exceptions,
    )
    all_failures = tuple(failures) + mrep.failures
    verdict, action = _classify_failures(all_failures, first_diverging_op=mrep.first_diverging_op)
    return FxEquivalenceReport(
        passed=len(all_failures) == 0,
        semantics=semantics,
        num_calls=num_calls,
        checked_calls=mrep.checked_calls,
        matched_exception_calls=mrep.matched_exception_calls,
        compile_exception_matched=False,
        stats=stats,
        failures=all_failures,
        verdict=verdict,
        max_fwd_abs_diff=mrep.max_fwd_abs_diff,
        max_grad_abs_diff=mrep.max_grad_abs_diff,
        layouts_tested=mrep.layouts_tested,
        first_diverging_op=mrep.first_diverging_op,
        suggested_action=action,
    )


__all__ = [
    "FxEquivalenceFailure",
    "FxEquivalenceReport",
    "ModelEquivalenceReport",
    "OpContractReport",
    "OpContractViolation",
    "probe_torch_op_contracts",
    "verify_fx_equivalence",
    "verify_model_equivalence",
]
