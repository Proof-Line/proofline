"""MCP schema and request adapter for proofline_locate_error."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_backend,
    _opt_raw_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _BACKEND_RE, _INT64_MAX, _b, _i, _n, _ns, _s
from proofline.commands.runtime import pair_fields, pair_schema, run_pair, wire_pair
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("locate_error")
    return {
        "description": (
            "Locate which operator/layer and root cause (precision vs formula bug vs race/TF32) "
            "explains numerical discrepancy between candidate and baseline, with worst-element witness and causal substitution."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                **pair_fields(),
                "input_spec": _ns(),
                "dtype": _ns(default=policy["dtype"]),
                "backend": _s(pattern=_BACKEND_RE),
                "rtol": _n(0.0),
                "atol": _n(0.0),
                "seed": _i(0, _INT64_MAX, default=policy["seed"]),
                "eval_mode": _b(default=True),
                "ptx_source": _ns(),
            },
            **pair_schema(),
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("locate_error")

    pair = wire_pair(args)
    dtype_s = _req_nonempty_str(args, "dtype", policy["dtype"])
    seed_raw = _req_strict_int(
        args, "seed", policy["seed"], min_val=0, max_val=(2**63 - 1)
    )
    eval_m = _req_strict_bool(args, "eval_mode", True)
    rtol_v = (
        _req_strict_float(args, "rtol", 0.0, min_val=0.0) if "rtol" in args else None
    )
    atol_v = (
        _req_strict_float(args, "atol", 0.0, min_val=0.0) if "atol" in args else None
    )
    backend_v = _opt_backend(args)
    ptx_e = _opt_raw_str(args, "ptx_source")
    return run_pair(
        "locate_error",
        **pair,
        dtype=dtype_s,
        backend=backend_v,
        seed=seed_raw,
        eval_mode=eval_m,
        rtol=rtol_v,
        atol=atol_v,
        ptx_source=ptx_e,
    )
