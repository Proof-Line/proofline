"""Interpret a declarative program using the same front end as proofline solve."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str, _req_strict_float, _req_strict_int, _req_strict_bool,
)
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _b, _i, _n, _ns
from proofline.commands.mcp.semantic import fields, read


def description() -> dict[str, Any]:
    from proofline.engine import program_schema

    return {
        "description": "Evaluate a Cost Program, a semantic image or their composition using the native solver.",
        "inputSchema": {
            "type": "object",
            **EXCLUSIVE_TARGET,
            "properties": {
                "program": program_schema(),
                **fields("ir", optional=True),
                "gpu": _ns("Override program.device"),
                "constraints": CONSTRAINTS,
                "dtype": _ns("Override program.dtype"),
                "batch_size": _i(1, default=1),
                "prompt_len": _i(1, default=1),
                "context_len": _i(1),
                "gen_len": _i(0, default=0, desc="Decoder generation steps"),
                "num_gpus": _i(1),
                "hourly_usd": _n(0),
                "frontier_only": _b(default=False),
            },
            "anyOf": [{"required": ["program"]}, {"required": ["ir"]}],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.engine import solve

    program: Any = args.get("program")
    if "program" in args and not isinstance(program, dict):
        raise ValueError("'program' must be a JSON object")
    subject = read(args, "ir")
    if subject is None:
        if program is None:
            raise ValueError("Supply program or ir")
        if any(key in args for key in ("entry", "inputs", "members", "bindings")):
            raise ValueError("Semantic bindings require ir; use program.inputs for resource axes")
    target = selector(args, "") if "gpu" in args or "constraints" in args else None
    return solve(
        program, semantic=subject,
        constraints=None if isinstance(target, str) else target,
        device=target if isinstance(target, str) else None,
        dtype=_opt_nonempty_str(args, "dtype"),
        batch_size=_req_strict_int(args, "batch_size", 1, min_val=1),
        prompt_len=_req_strict_int(args, "prompt_len", 1, min_val=1),
        gen_len=_req_strict_int(args, "gen_len", 0, min_val=0),
        context_len=_req_strict_int(args, "context_len", 1, min_val=1) if "context_len" in args else None,
        num_gpus=_req_strict_int(args, "num_gpus", 1, min_val=1) if "num_gpus" in args else None,
        hourly_usd=_req_strict_float(args, "hourly_usd", 0., min_val=0) if "hourly_usd" in args else None,
        frontier_only=_req_strict_bool(args, "frontier_only", False),
    )
