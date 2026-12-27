"""Paired execution selectors shared by benchmark and numerical diagnosis."""

from __future__ import annotations

import argparse
from typing import Any

from proofline.commands.mcp.arguments import _opt_nonempty_str, _req_strict_int
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _i, _ns
from proofline.commands.mcp.semantic import fields, read
from proofline.commands.options import add_ir_input, add_physical_target, ir_input

_CHECKOUT = ("project_root", "candidate_root", "factory", "candidate_factory")


def add_pair(parser: argparse.ArgumentParser) -> None:
    add_ir_input(parser, input_flag=None)
    add_physical_target(parser)
    parser.add_argument(
        "--input",
        action="append",
        help="Live tensor spec or repeated IR [NAME=]SHAPE[:DTYPE]",
    )
    parser.add_argument(
        "--candidate-entry", help="Candidate symbol; defaults to --entry"
    )
    parser.add_argument(
        "--project-root",
        help="Run the original Python models from this matching checkout",
    )
    parser.add_argument(
        "--candidate-root", help="Matching checkout for the candidate if different"
    )
    parser.add_argument(
        "--factory", help="Baseline factory expression in the entry module"
    )
    parser.add_argument(
        "--candidate-factory", help="Candidate factory expression in the entry module"
    )
    parser.add_argument("--batch-size", type=int, default=1, help="IR batch axis B")
    parser.add_argument("--prompt-len", type=int, default=1, help="IR token axis T")
    parser.add_argument("--context-len", type=int, help="IR context axis S")


def cli_pair(args: argparse.Namespace) -> dict[str, Any] | None:
    left = ir_input(args, args.baseline, inputs=args.input)
    if left is None:
        if not args.input:
            raise ValueError("--input is required for live factories")
        if any(getattr(args, k) for k in (*_CHECKOUT, "candidate_entry")):
            raise ValueError("Source binding requires --from ir")
        if (
            args.constraints is not None
            or args.gpu is not None
            or (args.batch_size, args.prompt_len, args.context_len) != (1, 1, None)
        ):
            raise ValueError(
                "Modeled device and symbolic axes require --from ir; select the live device with --backend"
            )
        args.input = ";".join(args.input)
        return None
    right = ir_input(args, args.candidate, inputs=args.input)
    assert right is not None
    return dict(
        baseline=left,
        candidate=right,
        candidate_entry=args.candidate_entry,
        target=args.constraints or args.gpu,
        batch_size=args.batch_size,
        prompt_len=args.prompt_len,
        context_len=args.context_len,
        **{k: getattr(args, k) for k in _CHECKOUT},
    )


def pair_schema() -> dict[str, Any]:
    return {
        **EXCLUSIVE_TARGET,
        "required": ["baseline", "candidate"],
        "if": {"properties": {"baseline": {"type": "string"}}},
        "then": {
            "required": ["input_spec"],
            "properties": {"candidate": {"type": "string"}},
            "not": {
                "anyOf": [
                    {"required": [key]}
                    for key in pair_fields()
                    if key not in ("baseline", "candidate")
                ]
            },
        },
        "else": {"properties": {"candidate": {"type": "object"}}},
    }


def pair_fields() -> dict[str, Any]:
    result = fields("baseline")
    # Keep the existing string schema hints; JSON Schema ignores them on objects.
    result["baseline"] = {**result["baseline"], "minLength": 1, "pattern": r"\S"}
    result["candidate"] = result["baseline"]
    return {
        **result,
        "candidate_entry": _ns(),
        "gpu": _ns(),
        "constraints": CONSTRAINTS,
        "batch_size": _i(1),
        "prompt_len": _i(1),
        "context_len": _i(1),
        **{k: _ns() for k in _CHECKOUT},
    }


def wire_pair(args: dict[str, Any]) -> dict[str, Any] | None:
    left = read(args, "baseline")
    right = read(args, "candidate")
    if (left is None) != (right is None):
        raise ValueError("Supply two semantic images or two live selectors")
    if left is None or right is None:
        if any(k in args for k in (*_CHECKOUT, "candidate_entry")):
            raise ValueError("Source binding requires inline Semantic IR images")
        if any(
            k in args
            for k in ("constraints", "gpu", "batch_size", "prompt_len", "context_len")
        ):
            raise ValueError(
                "Modeled device and symbolic axes require inline images; select the live device with backend"
            )
        return None
    return dict(
        baseline=left,
        candidate=right,
        candidate_entry=_opt_nonempty_str(args, "candidate_entry"),
        target=selector(args, "") if "constraints" in args or "gpu" in args else None,
        input_spec=_opt_nonempty_str(args, "input_spec"),
        **{k: _opt_nonempty_str(args, k) for k in _CHECKOUT},
        **{
            k: _req_strict_int(args, k, 1, min_val=1)
            for k in ("batch_size", "prompt_len", "context_len")
            if k in args
        },
    )
