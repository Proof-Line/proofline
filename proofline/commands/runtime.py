"""Paired execution selectors shared by benchmark and numerical diagnosis."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from proofline.experiments.semantic import RuntimeCall
    from proofline.host.ir import SemanticInput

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


def cli_pair(args: argparse.Namespace) -> dict[str, Any]:
    left = ir_input(args, args.baseline, inputs=args.input)
    if left is None:
        if not args.input:
            raise ValueError("--input is required for live factories")
        if any(getattr(args, k) for k in (*_CHECKOUT, "candidate_entry")):
            raise ValueError("Source binding requires --from ir")
        return {
            "baseline": args.baseline,
            "candidate": args.candidate,
            "input_spec": ";".join(args.input),
            "target": args.constraints or args.gpu,
            "batch_size": args.batch_size,
            "prompt_len": args.prompt_len,
            "context_len": args.context_len,
        }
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
                    for key in (
                        *_CHECKOUT,
                        "candidate_entry",
                        "entry",
                        "inputs",
                        "bindings",
                        "members",
                    )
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


def wire_pair(args: dict[str, Any]) -> dict[str, Any]:
    left: SemanticInput | str | None = read(args, "baseline")
    right: SemanticInput | str | None = read(args, "candidate")
    if (left is None) != (right is None):
        raise ValueError("Supply two semantic images or two live selectors")
    if left is None or right is None:
        if any(k in args for k in (*_CHECKOUT, "candidate_entry")):
            raise ValueError("Source binding requires inline Semantic IR images")
        from proofline.commands.mcp.arguments import _req_nonempty_str

        left = _req_nonempty_str(args, "baseline")
        right = _req_nonempty_str(args, "candidate")
        _req_nonempty_str(args, "input_spec")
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


def live_calls(
    baseline: str,
    candidate: str,
    input_spec: str,
    *,
    dtype: str,
    seed: int,
    expected_baseline: str | None = None,
) -> tuple[RuntimeCall, RuntimeCall]:
    """Resolve both constructors inside the caller's pinned physical vocabulary."""
    from proofline.commands.verbs.random_state import (
        _isolated_rng_context_for_autoloop,
        _seed_all_rngs_for_init,
    )
    from proofline.experiments.semantic import RuntimeCall
    from proofline.host.models import _instantiate_model, parse_input_spec

    with _isolated_rng_context_for_autoloop(seed):
        inputs: Any = parse_input_spec(input_spec, default_dtype=dtype)
        _seed_all_rngs_for_init(seed)
        left_name, left = _instantiate_model(baseline, meta_init=False)
        if expected_baseline is not None and left_name != expected_baseline:
            raise ValueError(
                f"eval baseline {left_name!r} conflicts with persisted session baseline {expected_baseline!r}"
            )
        _seed_all_rngs_for_init(seed)
        right_name, right = _instantiate_model(candidate, meta_init=False)
        return RuntimeCall.live(left, inputs, left_name), RuntimeCall.live(
            right, inputs, right_name
        )


def run_pair(
    operation: Literal["bench", "locate_error"],
    *,
    baseline: Any,
    candidate: Any,
    input_spec: str | None = None,
    target: Any = None,
    dtype: str,
    seed: int,
    **options: Any,
) -> dict[str, Any]:
    """Resolve selectors once for both transports; measurement owns execution."""
    from contextlib import nullcontext

    from proofline.experiments.semantic import benchmark_ir, locate_error_ir
    from proofline.host.ir import physical

    run = benchmark_ir if operation == "bench" else locate_error_ir
    if isinstance(baseline, str):
        if not input_spec:
            raise ValueError(f"{operation} requires an input_spec for live factories")
        with physical(target) if target is not None else nullcontext() as bound:
            if bound is not None:
                if bound.count != 1:
                    raise ValueError("A paired benchmark predicts one device at a time")
                target = bound.constraints
            baseline, candidate = live_calls(
                baseline, candidate, input_spec, dtype=dtype, seed=seed
            )
            input_spec = None
    return run(
        baseline,
        candidate,
        input_spec=input_spec,
        target=target,
        dtype=dtype,
        seed=seed,
        **options,
    )
