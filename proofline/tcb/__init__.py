"""Executable Lean 4 Minimal Trusted Computing Base (TCB) client and extractors.

Keep top-level imports strictly stdlib-only (no `torch`, `numpy`, or `z3`) so
the lightweight framed client works in torch-free native wheel environments.
PyTorch-dependent extractors and the live `opAxiom` fuzzer load lazily on access.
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

_LAZY_FX = frozenset(
    {
        "build_checkpoint_request",
        "build_epilogue_request",
        "build_fx_rewrite_request",
        "build_matrix_chain_request",
        "build_revolve_window_request",
        "extract_fx_dag",
    }
)
_LAZY_AUDIT = frozenset({"AxiomAuditReport", "ParsedOpAxiom", "parse_lean_axioms", "run_axiom_audit"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_FX:
        from proofline.tcb import fx_extractor

        return getattr(fx_extractor, name)
    if name in _LAZY_AUDIT:
        from proofline.tcb import axiom_audit

        return getattr(axiom_audit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MAX_FRAME_BYTES",
    "ProoflineTcbClient",
    "TcbMode",
    "TcbStatus",
    "TcbVerdict",
    "build_checkpoint_request",
    "build_epilogue_request",
    "build_fx_rewrite_request",
    "build_matrix_chain_request",
    "build_revolve_window_request",
    "check_tcb_request",
    "decode_hex_header",
    "encode_hex_header",
    "extract_fx_dag",
    "find_tcb_binary",
    "get_default_tcb_client",
    "reset_default_tcb_client",
    "run_axiom_audit",
]
