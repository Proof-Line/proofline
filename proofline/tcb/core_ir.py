"""Closed-world Canonical IR, wire encoding, and scope auditor for Proofline's Lean 4 TCB.

Hard TCB hygiene invariants:
  1. STRICTLY STDLIB-ONLY: zero `torch`, `numpy`, or `z3` imports anywhere in this module.
  2. SMALL AUDITABLE CORE (< 500 LOC): defines the closed-world operator allowlist
     synchronized with `proofs/tcb/DagTcb.lean`, canonical IR dataclasses, wire
     validation/serialization primitives, and the explicit closed-world scope auditor.
  3. FAIL-CLOSED SCOPE BOUNDARY: any operator outside `CLOSED_WORLD_OPS`, root-module
     hook/state/codegen taint marker, or unresolved meta/opaque tag produces explicit
     `OutOfScopeReason` diagnostics rather than ever fabricating `VERIFIED`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_.+-]")
STRICT_IDENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
FORBIDDEN_GUARD_CHARS: frozenset[str] = frozenset({",", "|", ";", "\n", "\r"})

# Exact closed-world operator allowlist synchronized 1-to-1 with `opAxiom` in `proofs/tcb/DagTcb.lean`.
CLOSED_WORLD_OPS: frozenset[str] = frozenset(
    {
        "input",
        "add_zero",
        "mul_one",
        "contiguous",
        "clone",
        "clone_contiguous",
        "bias",
        "relu",
        "silu",
        "gelu",
        "sigmoid",
        "tanh",
        "neg",
        "add",
        "sub",
        "mul",
        "linear",
        "linear_packed",
        "layernorm",
        "rmsnorm",
        "matmul",
        "sdpa",
        "conv2d",
        "embedding_pure",
        "split_slice",
        "slice_strided",
        "transpose",
        "dropout",
        "block",
        "view",
        "stride_read",
        "data_ptr",
        "fp8_quant",
        "batchnorm",
        "embedding_max_norm",
        "inplace_add",
    }
)

_OPAQUE_TAG_PREFIXES: tuple[str, ...] = ("opq_", "tied_", "rm_")
_UNRESOLVED_TAG_MARKERS: tuple[str, ...] = (
    "meta(",
    "zero_meta(",
    "MISSING@",
    "OBJ(",
    "UNBOUND_NODE(",
    "STALE_CODE=",
    "CODE_ERR@",
)


@dataclass(frozen=True, slots=True)
class ClosedWorldNode:
    """Single acyclic IR DAG node in Proofline's closed-world TCB representation.

    `scope_flags` records frontend-detected out-of-scope conditions (such as `meta`
    tensors or stale `tensor_meta` conflicts) without altering the Lean 4 wire tag.
    """

    id: int
    op: str
    tag: str = ""
    args: tuple[int, ...] = ()
    scope_flags: tuple[str, ...] = ()

    def to_wire(self) -> str:
        args_s = ",".join(str(a) for a in self.args)
        return f"{self.id}:{self.op}:{self.tag}:{args_s}"


@dataclass(frozen=True, slots=True)
class ClosedWorldDag:
    """Canonical DAG snapshot produced by an FX frontend for Lean 4 TCB verification."""

    nodes: tuple[ClosedWorldNode, ...]
    outputs: tuple[int, ...]
    skeleton: str = ""
    input_contig: tuple[tuple[int, bool], ...] = ()
    root_meta_tag: str = ""
    root_meta_issues: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OutOfScopeReason:
    """Structured explanation of why a DAG or node falls outside Lean 4 closed-world scope."""

    node_id: int | None
    op: str
    reason: str


class OutOfScopeError(ValueError):
    """Raised when a caller insists on closed-world verification for an out-of-scope graph."""

    def __init__(self, reasons: Sequence[OutOfScopeReason]) -> None:
        self.reasons: tuple[OutOfScopeReason, ...] = tuple(reasons)
        summary = "; ".join(
            f"node={r.node_id if r.node_id is not None else 'root'} op={r.op}: {r.reason}"
            for r in self.reasons
        )
        super().__init__(f"Graph is outside Lean 4 TCB closed-world scope: {summary}")


@dataclass(frozen=True, slots=True)
class ExtractionOutcome:
    """Explicit result of attempting closed-world extraction on a PyTorch FX GraphModule."""

    in_scope: bool
    dag: ClosedWorldDag | None
    out_of_scope_reasons: tuple[OutOfScopeReason, ...] = ()

    def require_in_scope(self) -> ClosedWorldDag:
        if not self.in_scope or self.dag is None:
            raise OutOfScopeError(
                self.out_of_scope_reasons
                or (OutOfScopeReason(None, "graph", "closed-world extraction failed"),)
            )
        return self.dag


def validate_ident(raw: str, *, field: str = "identifier") -> str:
    """Strictly validate wire identifier (NEVER silently mangle `add?zero` into `add_zero`)."""
    if not isinstance(raw, str) or not raw or not STRICT_IDENT_RE.fullmatch(raw):
        raise ValueError(f"Invalid TCB {field}: {raw!r} (must match {STRICT_IDENT_RE.pattern})")
    return raw


def validate_guard(raw: str) -> str:
    """Strictly validate a single guard token (blocks comma-smuggling multiple guards)."""
    if not isinstance(raw, str) or not raw or any(ch in FORBIDDEN_GUARD_CHARS for ch in raw):
        raise ValueError(f"Invalid TCB guard token: {raw!r}")
    return raw


def sanitize_ident(raw: str) -> str:
    cleaned = SAFE_TAG_RE.sub("_", str(raw))
    if len(cleaned) <= 48:
        return cleaned
    digest = hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:20]
    return f"{cleaned[:24]}_{digest}"


def hash_tag(prefix: str, payload: str) -> str:
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}_{digest}"


def audit_closed_world_dag(dag: ClosedWorldDag) -> tuple[OutOfScopeReason, ...]:
    """Audit a `ClosedWorldDag` against Lean 4 closed-world admissibility rules.

    Returns an empty tuple iff every node, tag, and root metadata field stays strictly
    inside `CLOSED_WORLD_OPS` with zero opaque/meta/hook/state taint markers.
    """
    reasons: list[OutOfScopeReason] = []

    if dag.root_meta_issues:
        for issue in dag.root_meta_issues:
            reasons.append(
                OutOfScopeReason(
                    node_id=None,
                    op="root_module",
                    reason=f"root module taint: {issue}",
                )
            )
    elif dag.root_meta_tag:
        reasons.append(
            OutOfScopeReason(
                node_id=None,
                op="root_module",
                reason=f"root module metadata taint marker present ({dag.root_meta_tag})",
            )
        )

    if "#" in dag.skeleton and not dag.root_meta_issues and not dag.root_meta_tag:
        reasons.append(
            OutOfScopeReason(
                node_id=None,
                op="root_module",
                reason=f"skeleton carries root metadata taint suffix ({dag.skeleton})",
            )
        )

    for node in dag.nodes:
        if node.op not in CLOSED_WORLD_OPS:
            reasons.append(
                OutOfScopeReason(
                    node_id=node.id,
                    op=node.op,
                    reason=f"operator {node.op!r} is outside CLOSED_WORLD_OPS",
                )
            )
            continue

        for flag in node.scope_flags:
            reasons.append(
                OutOfScopeReason(
                    node_id=node.id,
                    op=node.op,
                    reason=f"node carries out-of-scope frontend flag: {flag}",
                )
            )

        if node.tag:
            if node.tag.startswith(_OPAQUE_TAG_PREFIXES):
                reasons.append(
                    OutOfScopeReason(
                        node_id=node.id,
                        op=node.op,
                        reason=f"node tag carries opaque marker prefix ({node.tag})",
                    )
                )
            else:
                for marker in _UNRESOLVED_TAG_MARKERS:
                    if marker in node.tag:
                        reasons.append(
                            OutOfScopeReason(
                                node_id=node.id,
                                op=node.op,
                                reason=f"node tag contains unresolved meta/opaque marker {marker!r}",
                            )
                        )
                        break

    return tuple(reasons)


def serialize_closed_world_dag(dag: ClosedWorldDag) -> tuple[str, str, str, str]:
    """Serialize a `ClosedWorldDag` to Lean 4 wire `(nodes, outs@skel, contig, skel_ext)`."""
    node_tokens = [node.to_wire() for node in dag.nodes]
    skel_ext = dag.skeleton
    if dag.root_meta_tag and f"#{dag.root_meta_tag}" not in skel_ext:
        skel_ext = f"{skel_ext}#{dag.root_meta_tag}"
    outs_with_skel = f"{','.join(str(o) for o in dag.outputs)}@{skel_ext}"
    contig_tokens = [f"{nid}={'1' if is_c else '0'}" for nid, is_c in dag.input_contig]
    return ";".join(node_tokens), outs_with_skel, ",".join(contig_tokens), skel_ext


def build_fx_dag_wire(
    orig_dag: ClosedWorldDag,
    opt_dag: ClosedWorldDag,
    *,
    kind: str = "fx_dag",
) -> str:
    """Encode a pair of `ClosedWorldDag`s into a Lean 4 `fx_dag` or `linpack_dag` request."""
    if kind not in ("fx_dag", "linpack_dag"):
        raise ValueError(f"Unsupported FX TCB request kind: {kind!r}")
    on, oo, ic, _ = serialize_closed_world_dag(orig_dag)
    pn, po, _, _ = serialize_closed_world_dag(opt_dag)
    return f"{kind}|{on}|{oo}|{pn}|{po}|{ic}"


def build_checkpoint_wire(
    slot_names: Sequence[str],
    spans: Sequence[tuple[int, int]],
    emitted_guards: Sequence[str],
) -> str:
    """Encode a Lean 4 TCB `replay` activation-checkpointing request from canonical slot names."""
    slots_s = ",".join(validate_ident(s, field="checkpoint_slot") for s in slot_names)
    spans_s = ",".join(f"{int(s)}-{int(e)}" for s, e in spans)
    guards_s = ",".join(validate_guard(g) for g in emitted_guards)
    return f"replay|{slots_s}|{spans_s}|{guards_s}"


def build_epilogue_request(
    split_k: int,
    cta_ops: Sequence[str],
    host_ops: Sequence[str],
    orig_ops: Sequence[str],
    *,
    c_is_fp32: bool,
) -> str:
    """Encode a Lean 4 TCB `epilogue` GEMM CTA/host fusion verification request."""
    return (
        f"epilogue|{int(split_k)}|"
        f"{','.join(validate_ident(o, field='epilogue_op') for o in cta_ops)}|"
        f"{','.join(validate_ident(o, field='epilogue_op') for o in host_ops)}|"
        f"{','.join(validate_ident(o, field='epilogue_op') for o in orig_ops)}|"
        f"{1 if c_is_fp32 else 0}"
    )


def build_matrix_chain_request(
    dims: Sequence[int],
    orig_rpn: Sequence[str | int],
    opt_rpn: Sequence[str | int],
) -> str:
    """Build a Lean 4 TCB `matrix_chain` verification request."""
    dims_s = ",".join(str(int(d)) for d in dims)
    orig_s = ",".join(
        validate_ident(str(t), field="rpn_token") if str(t) != "*" else "*"
        for t in orig_rpn
    )
    opt_s = ",".join(
        validate_ident(str(t), field="rpn_token") if str(t) != "*" else "*"
        for t in opt_rpn
    )
    return f"matrix_chain|{dims_s}|{orig_s}|{opt_s}"


def build_revolve_window_request(
    horizon: int,
    budget: int,
    checkpoints: Sequence[int],
    step_op: str,
    emitted_guards: Sequence[str],
) -> str:
    """Build a Lean 4 TCB `revolve_window` verification request for recurrent checkpointing."""
    ckpts_s = ",".join(str(int(c)) for c in checkpoints)
    guards_s = ",".join(validate_guard(g) for g in emitted_guards)
    return (
        f"revolve_window|{int(horizon)}|{int(budget)}|{ckpts_s}|"
        f"{validate_ident(step_op, field='step_op')}|{guards_s}"
    )


__all__ = [
    "CLOSED_WORLD_OPS",
    "ClosedWorldDag",
    "ClosedWorldNode",
    "ExtractionOutcome",
    "FORBIDDEN_GUARD_CHARS",
    "OutOfScopeError",
    "OutOfScopeReason",
    "SAFE_TAG_RE",
    "STRICT_IDENT_RE",
    "audit_closed_world_dag",
    "build_checkpoint_wire",
    "build_epilogue_request",
    "build_fx_dag_wire",
    "build_matrix_chain_request",
    "build_revolve_window_request",
    "hash_tag",
    "sanitize_ident",
    "serialize_closed_world_dag",
    "validate_guard",
    "validate_ident",
]
