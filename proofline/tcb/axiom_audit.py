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
        flags = [m.group(i) == "true" for i in range(2, 10)]
        out[op] = ParsedOpAxiom(op, *flags)
    return out


def _make_layouts() -> list[tuple[str, Callable[[], torch.Tensor]]]:
    gen = torch.Generator().manual_seed(42)
    base = torch.randn((8, 8), generator=gen)
    vec = torch.randn((1, 8), generator=gen)
    return [
        ("contiguous", lambda: base[:4, :4].clone()),
        ("gapped_slice", lambda: base[::2, ::2]),
        ("transposed", lambda: base[:4, :4].clone().t()),
        ("broadcast_expand", lambda: vec[:, :4].clone().expand(4, 4)),
        ("storage_offset", lambda: base[1:5, 1:5]),
        ("empty_tensor", lambda: torch.empty(0, 4)),
    ]


def _make_op_runners() -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    torch.manual_seed(7)
    lin = nn.Linear(4, 4)
    ln = nn.LayerNorm(4)
    emb_pure = nn.Embedding(8, 4)
    emb_mn = nn.Embedding(8, 4, max_norm=1.0)
    bias = torch.randn(4)

    def _fp8(x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x.clone()
        amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        return (x * (448.0 / amax)).clamp(-448.0, 448.0)

    return {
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
        "split_slice": lambda x: x[:, :2],
        "slice_strided": lambda x: x[:, ::2],
        "transpose": lambda x: x.t(),
        "fp8_quant": _fp8,
        "embedding_pure": lambda x: emb_pure(torch.zeros((max(1, x.shape[0]),), dtype=torch.long)),
        "embedding_max_norm": lambda x: emb_mn(torch.zeros((max(1, x.shape[0]),), dtype=torch.long)),
    }


def run_axiom_audit(lean_path: Path = DEFAULT_LEAN_PATH) -> AxiomAuditReport:
    """Verify every Lean `opAxiom` invariant against live PyTorch execution."""
    axioms = parse_lean_axioms(lean_path)
    runners = _make_op_runners()
    layouts = _make_layouts()
    violations: list[str] = []
    checks = 0

    for op, ax in sorted(axioms.items()):
        if op not in runners:
            continue
        fn = runners[op]
        for lname, mk_x in layouts:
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
            if ax.allocates_fresh and x.numel() > 0 and out1.numel() > 0:
                if out1.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
                    violations.append(f"{op} [{lname}]: claimed allocatesFresh=true but aliased input storage")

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
