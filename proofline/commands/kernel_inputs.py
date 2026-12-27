"""Semantic selectors shared by the scheduling and forge transports."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from proofline.commands.options import CommandParser, add_ir_input, ir_input

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput


# Policy geometry is for stand-alone examples. For linked calls, only explicit
# assertions may reach the solver, never the default size of an unrelated op.
_SITE_FIELDS: frozenset[str] = frozenset(
    {
        "dtype",
        "num_kernels_in_chain",
        "batch",
        "m",
        "n",
        "k",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
        "v_head_dim",
        "mla_kv_lora_rank",
        "mla_rope_dim",
        "causal",
        "causal_alignment",
        "num_rows",
        "hidden_dim",
        "op_kind",
        "total_tokens",
        "num_experts",
        "top_k_experts",
        "ffn_dim",
        "gated_mlp",
    }
)
_DEST: dict[str, str] = {
    "num_kernels_in_chain": "kernels",
    "num_q_heads": "heads",
    "num_kv_heads": "kv_heads",
    "mla_kv_lora_rank": "mla_rank",
    "num_rows": "rows",
    "hidden_dim": "hidden",
    "num_experts": "experts",
    "total_tokens": "tokens",
    "ffn_dim": "ffn",
}
_AXES: tuple[str, ...] = ("batch_size", "prompt_len", "context_len")


def routing_counts(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    parts: list[str] = raw.split(",")
    if any(not x.strip() for x in parts):
        raise ValueError(
            f"--routing-counts must be a non-empty comma-separated list of non-negative integers without missing slots, got {raw!r}"
        )
    return [int(x.strip()) for x in parts]


def add_kernel_input(parser: CommandParser, *, whole: bool = False) -> None:
    from proofline.commands.verbs.arguments import (
        _parse_cli_nonempty_str,
        _parse_cli_pos_int,
    )

    add_ir_input(parser, positional=whole)
    if not whole:
        parser.add_argument(
            "--training", action="store_true", help="Include training workload geometry"
        )
        parser.add_argument(
            "--region",
            type=_parse_cli_nonempty_str,
            help="Semantic site ID, name or decoder role",
        )
    parser.add_argument(
        "--batch-size", type=_parse_cli_pos_int, help="Semantic batch B"
    )
    parser.add_argument("--prompt-len", type=_parse_cli_pos_int, help="New tokens T")
    parser.add_argument(
        "--context-len",
        type=_parse_cli_pos_int,
        help="Total context S, including new tokens",
    )


def cli_subject(args: argparse.Namespace) -> SemanticInput | None:
    if getattr(args, "frontend", None) == "original" and args.inputs:
        if len(args.inputs) != 1:
            raise ValueError("Use one --input specification for a live FX module")
        args.input, args.inputs = args.inputs[0], None
    subject: SemanticInput | None = ir_input(args, getattr(args, "target", None))
    if subject is None and getattr(args, "training", False):
        raise ValueError("--training requires a Semantic IR")
    if subject is None and any(
        getattr(args, key, None) is not None for key in (*_AXES, "region")
    ):
        raise ValueError("Region and workload selectors require a Semantic IR")
    return subject


def cli_kernel_options(
    args: argparse.Namespace, params: dict[str, Any]
) -> dict[str, Any]:
    supplied: frozenset[str] = CommandParser.supplied(args)
    explicit: set[str] = {
        key for key in _SITE_FIELDS if _DEST.get(key, key) in supplied
    }
    if "op" in supplied:
        explicit.add("op_kind")
    for key in ("causal", "gated_mlp", "causal_alignment"):
        if (
            getattr(args, "forge_action", None) == "scaffold"
            or key == "causal_alignment"
        ) and getattr(args, key, None) is not None:
            explicit.add(key)
    return {
        **site_options(params, explicit),
        **({"training": True} if getattr(args, "training", False) else {}),
        **{
            key: getattr(args, key)
            for key in (*_AXES, "region")
            if getattr(args, key, None) is not None
        },
    }


def site_options(params: dict[str, Any], supplied: set[str]) -> dict[str, Any]:
    return {
        key: value
        for key, value in params.items()
        if key not in _SITE_FIELDS or key in supplied
    }


def kernel_fields(*, whole: bool = False) -> dict[str, Any]:
    from proofline.commands.mcp.schema import _b, _i, _ns
    from proofline.commands.mcp.semantic import fields

    result: dict[str, Any] = fields() if whole else fields("ir", optional=True)
    if not whole:
        result["training"] = _b()
        result["region"] = {"anyOf": [_i(0), _ns("Semantic site name or decoder role")]}
    result.update(batch_size=_i(1), prompt_len=_i(1), context_len=_i(1))
    return result


def mcp_kernel_input(
    args: dict[str, Any], *, whole: bool = False
) -> tuple[SemanticInput | None, dict[str, Any]]:
    from proofline.commands.mcp.arguments import (
        _req_nonempty_str,
        _req_strict_bool,
        _req_strict_int,
    )
    from proofline.commands.mcp.semantic import read

    subject: SemanticInput | None = read(args, "target" if whole else "ir")
    options: dict[str, Any] = {
        key: _req_strict_int(args, key, 1, min_val=1) for key in _AXES if key in args
    }
    if "training" in args:
        options["training"] = _req_strict_bool(args, "training", False)
    if "region" in args:
        options["region"] = (
            _req_nonempty_str(args, "region")
            if isinstance(args["region"], str)
            else _req_strict_int(args, "region", 0, min_val=0)
        )
    if options and subject is None:
        raise ValueError("Region and workload selectors require a Semantic IR")
    return subject, options


def run_forge(
    subject: SemanticInput | None,
    target: GPU | ConstraintIR,
    action: str,
    **options: Any,
) -> dict[str, Any]:
    """Route validated options, preserving the direct solver for explicit problems."""
    if subject is not None:
        from proofline.host.kernels import forge_ir

        return forge_ir(subject, target, action, **options)
    from proofline.compiler.kernel_forge import (
        forge_iterate,
        plan_launch_strategy,
        synthesize_kernel_scaffold,
    )

    if action == "scaffold":
        return synthesize_kernel_scaffold(gpu=target, **options)
    if action == "launch":
        return plan_launch_strategy(gpu=target, **options)
    if action == "iterate":
        return forge_iterate(gpu=target, **options)
    raise ValueError(f"Unknown forge action: {action!r}")
