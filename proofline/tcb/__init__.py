"""Executable Lean 4 Minimal Trusted Computing Base (TCB) client, IR, and comparator.

Keep top-level imports strictly stdlib-only (no `torch`, `numpy`, or `z3`) so
the lightweight framed client, closed-world core IR, and process-isolated
comparator work in torch-free native wheel environments. PyTorch-dependent
FX extractors and the live `opAxiom` fuzzer load lazily on access.
"""

from __future__ import annotations

from typing import Any

from proofline.tcb.client import (
    MAX_FRAME_BYTES,
    ProoflineTcbClient,
    TcbMode,
    TcbStatus,
    TcbVerdict,
    check_tcb_request,
    decode_hex_header,
    encode_hex_header,
    find_tcb_binary,
    get_default_tcb_client,
    reset_default_tcb_client,
)

_LAZY_CORE_IR = frozenset(
    {
        "CLOSED_WORLD_OPS",
        "ClosedWorldDag",
        "ClosedWorldNode",
        "ExtractionOutcome",
        "OutOfScopeError",
        "OutOfScopeReason",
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
    }
)
_LAZY_FX = frozenset(
    {
        "build_checkpoint_request",
        "build_closed_world_rewrite_request",
        "build_fx_rewrite_request",
        "extract_closed_world_fx",
        "extract_fx_dag",
        "extract_fx_dag_with_skeleton",
        "extract_fx_ir",
    }
)
_LAZY_COMPARATOR = frozenset(
    {
        "ComparatorChallenge",
        "ComparatorReport",
        "EvidenceTier",
        "InputTensorSpec",
        "adjudicate_equivalence",
        "run_isolated_comparator",
    }
)
_LAZY_AUDIT = frozenset(
    {"AxiomAuditReport", "ParsedOpAxiom", "parse_lean_axioms", "run_axiom_audit"}
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_CORE_IR:
        from proofline.tcb import core_ir

        return getattr(core_ir, name)
    if name in _LAZY_FX:
        from proofline.tcb import fx_extractor

        return getattr(fx_extractor, name)
    if name in _LAZY_COMPARATOR:
        from proofline.tcb import comparator

        return getattr(comparator, name)
    if name in _LAZY_AUDIT:
        from proofline.tcb import axiom_audit

        return getattr(axiom_audit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CLOSED_WORLD_OPS",
    "ClosedWorldDag",
    "ClosedWorldNode",
    "ComparatorChallenge",
    "ComparatorReport",
    "EvidenceTier",
    "ExtractionOutcome",
    "InputTensorSpec",
    "MAX_FRAME_BYTES",
    "OutOfScopeError",
    "OutOfScopeReason",
    "ProoflineTcbClient",
    "TcbMode",
    "TcbStatus",
    "TcbVerdict",
    "adjudicate_equivalence",
    "audit_closed_world_dag",
    "build_checkpoint_request",
    "build_checkpoint_wire",
    "build_closed_world_rewrite_request",
    "build_epilogue_request",
    "build_fx_dag_wire",
    "build_fx_rewrite_request",
    "build_matrix_chain_request",
    "build_revolve_window_request",
    "check_tcb_request",
    "decode_hex_header",
    "encode_hex_header",
    "extract_closed_world_fx",
    "extract_fx_dag",
    "extract_fx_dag_with_skeleton",
    "extract_fx_ir",
    "find_tcb_binary",
    "get_default_tcb_client",
    "hash_tag",
    "reset_default_tcb_client",
    "run_axiom_audit",
    "run_isolated_comparator",
    "sanitize_ident",
    "serialize_closed_world_dag",
    "validate_guard",
    "validate_ident",
]
