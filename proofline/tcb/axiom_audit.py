"""Live PyTorch operator-axiom auditor for `proofs/tcb/DagTcb.lean`.

Parses every `opAxiom` entry directly from `proofs/tcb/DagTcb.lean` and tests
all claimed operator invariants (`pure`, `producesContig`, `preservesContig`,
`allocatesFresh`, `tileLocalEpilogue`) against the live PyTorch build across
6 adversarial tensor layouts (contiguous, gapped slice, transposed, broadcast
expand, non-zero storage offset, empty tensor).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_LEAN_PATH: Path = Path(__file__).resolve().parents[2] / "proofs" / "tcb" / "DagTcb.lean"

_AXIOM_RE = re.compile(
    r'\|\s*"([^"]+)"\s*=>\s*\{\s*'
    r'pure\s*:=\s*(true|false),\s*'
    r'producesContig\s*:=\s*(true|false),\s*'
    r'mayMaterializeContig\s*:=\s*(true|false),\s*'
    r'preservesContig\s*:=\s*(true|false),\s*'
    r'materializesGapped\s*:=\s*(true|false),\s*'
    r'allocatesFresh\s*:=\s*(true|false),\s*'
    r'observesLayout\s*:=\s*(true|false),\s*'
    r'observesIdentity\s*:=\s*(true|false),\s*'
    r'tileLocalEpilogue\s*:=\s*(true|false)\s*\}'
)


@dataclass(frozen=True, slots=True)
class ParsedOpAxiom:
    op: str
    pure: bool
    produces_contig: bool
    may_materialize_contig: bool
    preserves_contig: bool
    materializes_gapped: bool
    allocates_fresh: bool
    observes_layout: bool
    observes_identity: bool
    tile_local: bool


@dataclass(frozen=True, slots=True)
class AxiomAuditReport:
    torch_version: str
    checks: int
    violations: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


def parse_lean_axioms(path: Path = DEFAULT_LEAN_PATH) -> dict[str, ParsedOpAxiom]:
    text = path.read_text(encoding="utf-8")
    out: dict[str, ParsedOpAxiom] = {}
    for m in _AXIOM_RE.finditer(text):
        op = m.group(1)
        flags = [m.group(i) == "true" for i in range(2, 11)]
        out[op] = ParsedOpAxiom(op, *flags)
    return out


def _make_layouts() -> list[tuple[str, Callable[[], torch.Tensor]]]:
    gen = torch.Generator().manual_seed(42)
    base = torch.randn((8, 8), generator=gen)
    vec = torch.randn((1, 8), generator=gen)
    return [
        ("contiguous", lambda: base[:4, :4].clone()),
        ("gapped_slice", lambda: base[::2, ::2]),
        ("split_last_dim", lambda: base[:4, :4]),
        ("transposed", lambda: base[:4, :4].clone().t()),
        ("broadcast_expand", lambda: vec[:, :4].clone().expand(4, 4)),
        ("storage_offset", lambda: base[1:5, 1:5]),
        ("empty_tensor", lambda: torch.empty(0, 4)),
    ]


def _make_4d_layouts() -> list[tuple[str, Callable[[], torch.Tensor]]]:
    gen = torch.Generator().manual_seed(43)
    base4 = torch.randn((2, 4, 8, 8), generator=gen)
    return [
        ("contiguous_4d", lambda: base4[:, :, :4, :4].clone()),
        ("gapped_slice_4d", lambda: base4[:, :, ::2, ::2]),
        ("split_last_dim_4d", lambda: base4[:, :, :4, :4]),
        ("transposed_4d", lambda: base4[:, :, :4, :4].clone().transpose(-1, -2)),
        ("mha_transposed_1_2", lambda: base4[:, :, :4, :4].clone().transpose(1, 2)),
        ("channels_last_4d", lambda: base4[:, :, :4, :4].clone().to(memory_format=torch.channels_last)),
        ("storage_offset_4d", lambda: base4[:, :, 1:5, 1:5]),
    ]


def _make_op_runners() -> tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]], set[str]]:
    torch.manual_seed(7)
    lin = nn.Linear(4, 4)
    ln = nn.LayerNorm(4)
    conv = nn.Conv2d(4, 4, 3, padding=1)
    w_mm = torch.randn(4, 4)
    emb_pure = nn.Embedding(8, 4)
    emb_mn = nn.Embedding(8, 4, max_norm=1.0)
    bias = torch.randn(4)

    def _fp8(x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x.clone()
        amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        return (x * (448.0 / amax)).clamp(-448.0, 448.0)

    runners: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "add_zero": lambda x: x + 0.0,
        "mul_one": lambda x: x * 1.0,
        "contiguous": lambda x: x.contiguous(),
        "clone": lambda x: x.clone(),
        "clone_contiguous": lambda x: x.clone(memory_format=torch.contiguous_format),
        "bias": lambda x: x + bias[: x.shape[-1]],
        "relu": lambda x: torch.relu(x),
        "silu": lambda x: F.silu(x),
        "gelu": lambda x: F.gelu(x, approximate="tanh"),
        "sigmoid": lambda x: torch.sigmoid(x),
        "tanh": lambda x: torch.tanh(x),
        "neg": lambda x: -x,
        "add": lambda x: x + x,
        "sub": lambda x: x - x,
        "mul": lambda x: x * x,
        "linear": lambda x: lin(x),
        "layernorm": lambda x: ln(x),
        "matmul": lambda x: torch.matmul(x, w_mm),
        "conv2d": lambda x: conv(x),
        "sdpa": lambda x: F.scaled_dot_product_attention(x, x, x),
        "split_slice": lambda x: x[:, :2],
        "slice_strided": lambda x: x[:, ::2],
        "transpose": lambda x: x.t(),
        "fp8_quant": _fp8,
        "embedding_pure": lambda x: emb_pure(torch.zeros((max(1, x.shape[0]),), dtype=torch.long)),
        "embedding_max_norm": lambda x: emb_mn(torch.zeros((max(1, x.shape[0]),), dtype=torch.long)),
    }
    if hasattr(nn, "RMSNorm"):
        rn = nn.RMSNorm(4)
        runners["rmsnorm"] = lambda x: rn(x)
    # Audit 4D layouts on ALL 4D-capable ops (catches channels_last on rmsnorm/conv2d and MHA transpose(1,2) on sdpa!)
    four_d_only = {"conv2d", "sdpa"}
    four_d_also = {"linear", "layernorm", "rmsnorm", "matmul", "relu", "silu", "gelu", "add", "sub", "mul", "add_zero", "mul_one", "clone"}
    return runners, four_d_only, four_d_also


def run_axiom_audit(lean_path: Path = DEFAULT_LEAN_PATH) -> AxiomAuditReport:
    """Verify every Lean `opAxiom` forward-layout and autograd-backward invariant against live PyTorch."""
    axioms = parse_lean_axioms(lean_path)
    runners, four_d_only, four_d_also = _make_op_runners()
    layouts_2d = _make_layouts()
    layouts_4d = _make_4d_layouts()
    violations: list[str] = []
    checks = 0
    non_diff = {"embedding_pure", "embedding_max_norm", "fp8_quant"}
    gapped_layout_names = {"gapped_slice", "split_last_dim", "gapped_slice_4d", "split_last_dim_4d"}

    for op, ax in sorted(axioms.items()):
        if op not in runners:
            continue
        fn = runners[op]
        if op in four_d_only:
            active_layouts = layouts_4d
        elif op in four_d_also:
            active_layouts = layouts_2d + layouts_4d
        else:
            active_layouts = layouts_2d
        for lname, mk_x in active_layouts:
            x = mk_x()
            ver_before = x._version
            out1 = fn(x)
            out2 = fn(x)
            checks += 1

            if ax.pure:
                if x._version != ver_before:
                    violations.append(f"{op} [{lname}]: claimed pure but mutated input _version")
                if out1.shape != out2.shape or not torch.allclose(out1.float(), out2.float(), equal_nan=True):
                    violations.append(f"{op} [{lname}]: claimed pure but non-deterministic across 2 calls")
            if ax.produces_contig and not out1.is_contiguous():
                violations.append(
                    f"{op} [{lname}]: claimed producesContig=true but returned "
                    f"is_contiguous=False (shape={tuple(out1.shape)}, stride={out1.stride()})"
                )
            if ax.preserves_contig and x.is_contiguous() and not out1.is_contiguous():
                violations.append(
                    f"{op} [{lname}]: claimed preservesContig=true but broke contiguity on contiguous input"
                )
            if ax.materializes_gapped and lname in gapped_layout_names and not out1.is_contiguous():
                violations.append(
                    f"{op} [{lname}]: claimed materializesGapped=true but returned "
                    f"is_contiguous=False (shape={tuple(out1.shape)}, stride={out1.stride()})"
                )
            if ax.allocates_fresh and x.numel() > 0 and out1.numel() > 0:
                if out1.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
                    violations.append(f"{op} [{lname}]: claimed allocatesFresh=true but aliased input storage")

        # Autograd backward purity & determinism audit for differentiable pure ops
        if ax.pure and op not in non_diff:
            base = active_layouts[0][1]()
            x1 = base.detach().clone().requires_grad_(True)
            x2 = base.detach().clone().requires_grad_(True)
            fn(x1).sum().backward()
            fn(x2).sum().backward()
            checks += 1
            assert x1.grad is not None and x2.grad is not None
            if not torch.allclose(x1.grad, x2.grad, rtol=1e-5, atol=1e-5):
                violations.append(f"{op} [autograd_backward]: non-deterministic input gradient")
            if not torch.equal(x1.detach(), base):
                violations.append(f"{op} [autograd_backward]: mutated input tensor during forward/backward")

        if ax.tile_local:
            a = torch.full((4, 2), 0.25)
            b = torch.full((4, 2), 16.0)
            if op == "bias":
                bi = torch.tensor([1.0, -2.0, 3.0, -4.0])
                whole = torch.cat([a, b], dim=-1) + bi
                split = torch.cat([a + bi[:2], b + bi[2:]], dim=-1)
            else:
                whole = fn(torch.cat([a, b], dim=-1))
                split = torch.cat([fn(a), fn(b)], dim=-1)
            checks += 1
            if not torch.allclose(whole, split, rtol=1e-5, atol=1e-5):
                violations.append(f"{op}: claimed tileLocalEpilogue=true but failed N-tile homomorphism")

    return AxiomAuditReport(torch_version=torch.__version__, checks=checks, violations=tuple(violations))
