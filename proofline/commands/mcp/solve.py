"""Interpret a declarative program using the same front end as proofline solve."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _b, _i, _n, _ns
from proofline.commands.mcp.semantic import fields, read

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import SemanticInput


def description() -> dict[str, Any]:
    from proofline.engine import program_schema

    # The semantic projection supplies the stage DAG. A companion program
    # can add just metrics, gates, or objectives to that DAG.
    program: dict[str, Any] = program_schema()
    required: list[str] = program.pop("required")
    return {
        "description": "Evaluate a Cost Program, a semantic image or their composition using the native solver.",
        "inputSchema": {
            "type": "object",
            **EXCLUSIVE_TARGET,
            "properties": {
                "program": program,
                "overrides": {
                    **program["properties"]["inputs"],
                    "description": "Replacement numeric axes for program.inputs (CLI --set)",
                },
                **fields("ir", optional=True),
                "gpu": _ns("Override program.device"),
                "constraints": CONSTRAINTS,
                "dtype": _ns("Override program.dtype"),
                "kv_dtype": _ns("Decoder cache format"),
                "lm_head_dtype": _ns("Decoder output projection format"),
                "embed_dtype": _ns("Decoder token embedding format"),
                "batch_size": _i(1, default=1),
                "prompt_len": _i(1, default=1),
                "context_len": _i(1),
                "gen_len": _i(0, default=0, desc="Decoder generation steps"),
                "num_gpus": _i(1),
                "hourly_usd": _n(0),
                "frontier_only": _b(default=False),
            },
            "anyOf": [{"required": ["program"]}, {"required": ["ir"]}],
            "if": {"not": {"required": ["ir"]}},
            "then": {"properties": {"program": {"required": required}}},
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.engine import solve

    program: Any = args.get("program")
    if "program" in args and not isinstance(program, dict):
        raise ValueError("'program' must be a JSON object")
    if "overrides" in args and not isinstance(args["overrides"], dict):
        raise ValueError("'overrides' must be a JSON object of numeric axes")
    subject: SemanticInput | None = read(args, "ir")
    if subject is None and program is None:
        raise ValueError("Supply program or ir")
    target: str | ConstraintIR | None = (
        selector(args, "") if "gpu" in args or "constraints" in args else None
    )
    return solve(
        program,
        semantic=subject,
        inputs=args.get("overrides"),
        constraints=None if isinstance(target, str) else target,
        device=target if isinstance(target, str) else None,
        dtype=_opt_nonempty_str(args, "dtype"),
        kv_dtype=_opt_nonempty_str(args, "kv_dtype"),
        lm_head_dtype=_opt_nonempty_str(args, "lm_head_dtype"),
        embed_dtype=_opt_nonempty_str(args, "embed_dtype"),
        batch_size=_req_strict_int(args, "batch_size", 1, min_val=1),
        prompt_len=_req_strict_int(args, "prompt_len", 1, min_val=1),
        gen_len=_req_strict_int(args, "gen_len", 0, min_val=0),
        context_len=_req_strict_int(args, "context_len", 1, min_val=1)
        if "context_len" in args
        else None,
        num_gpus=_req_strict_int(args, "num_gpus", 1, min_val=1)
        if "num_gpus" in args
        else None,
        hourly_usd=_req_strict_float(args, "hourly_usd", 0.0, min_val=0)
        if "hourly_usd" in args
        else None,
        frontier_only=_req_strict_bool(args, "frontier_only", False),
    )
