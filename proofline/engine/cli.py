"""CLI adapter for the program language shared by Python and MCP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .bindings import Number
from .program import CompiledProgram, compile_program
from .schema import program_schema

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput


def _overrides(items: list[str]) -> dict[str, Number | list[Number]]:
    result: dict[str, Number | list[Number]] = {}
    item: str
    for item in items:
        key: str
        sep: str
        text: str
        key, sep, text = item.partition("=")
        key = key.strip()
        if not key or not sep or key in result:
            raise ValueError(f"--set {item!r}: expected a unique NAME=VALUE")
        try:
            result[key] = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"--set {item!r}: expected a number or JSON array of numbers"
            ) from exc
    return result


def _duration(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.6g} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.6g} ms"
    if 0 < seconds < 1e-6:
        return f"{seconds * 1e9:.6g} ns"
    return f"{seconds * 1e6:.6g} µs"


def _print_result(result: dict[str, Any]) -> None:
    print(
        f"{result['name']}: {result['feasible']}/{result['evaluated']} feasible · "
        f"{len(result['frontier'])} Pareto-optimal"
    )
    for name, count in result["rejected"].items():
        if count:
            print(f"  {name}: {count} rejected")
    row: dict[str, Any]
    for row in result["rows"]:
        context: str = " / ".join(
            name for name in (row["device"], row["dtype"], row.get("case")) if name
        )
        arguments: str = ", ".join(
            f"{key}={value:g}" for key, value in row["inputs"].items()
        )
        cost: str = _duration(row["metrics"]["latency_s"])
        by: str = row["binding_resource"] or " → ".join(row["critical_path"]) or "idle"
        goals: str = ", ".join(
            f"{key}={value:.6g}"
            for key, value in row["objective_values"].items()
            if key != "latency_s"
        )
        print(
            f"  #{row['id']}  {context}  {arguments}  {cost}  "
            f"binding: {by}" + (f"  {goals}" if goals else "")
        )


def main(argv: list[str] | None = None) -> None:
    from proofline.commands.options import add_ir_input, add_physical_target, ir_input

    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline solve",
        description="Solve a configured resource DAG and rank feasible settings.",
    )
    parser.add_argument(
        "program",
        nargs="?",
        help="TOML/JSON Cost Program, or a saved Semantic IR with --from ir",
    )
    add_physical_target(parser)
    add_ir_input(parser)
    parser.add_argument(
        "--ir", type=Path, help="Prepend a Semantic IR to this Cost Program"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Semantic request batch B"
    )
    parser.add_argument(
        "--prompt-len", type=int, default=1, help="New tokens T per input"
    )
    parser.add_argument(
        "--context-len", type=int, help="Full context S, including cached prefix"
    )
    parser.add_argument(
        "--gen-len", type=int, default=0, help="Decoder steps after prefill"
    )
    parser.add_argument("--num-gpus", type=int, help="Value for the devices slot")
    parser.add_argument(
        "--hourly-usd", type=float, help="Rate per device-hour (0 means unknown)"
    )
    parser.add_argument("--dtype", help="Override program.dtype")
    parser.add_argument("--kv-dtype", help="Decoder cache format")
    parser.add_argument("--lm-head-dtype", help="Decoder output projection format")
    parser.add_argument("--embed-dtype", help="Decoder token embedding format")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="replace an input with a number or a JSON array, repeatable",
    )
    parser.add_argument(
        "--frontier", action="store_true", help="return only nondominated witnesses"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit all rows as JSON by default"
    )
    parser.add_argument(
        "--schema", action="store_true", help="print the program JSON schema and exit"
    )
    args: argparse.Namespace = parser.parse_args(argv)
    if args.schema:
        print(json.dumps(program_schema(), indent=2))
        return
    if args.ir and args.frontend == "ir":
        parser.error("Use --from ir FILE or --ir FILE alongside a Cost Program")
    subject: SemanticInput | None = ir_input(args, args.program)
    plan: CompiledProgram = compile_program(
        None if args.frontend == "ir" else args.program,
        device=args.gpu,
        dtype=args.dtype,
        kv_dtype=args.kv_dtype,
        lm_head_dtype=args.lm_head_dtype,
        embed_dtype=args.embed_dtype,
        semantic=subject,
        constraints=args.constraints,
        batch_size=args.batch_size,
        prompt_len=args.prompt_len,
        context_len=args.context_len,
        gen_len=args.gen_len,
        num_gpus=args.num_gpus,
        hourly_usd=args.hourly_usd,
    )
    result: dict[str, Any] = plan.solve(
        _overrides(args.overrides), frontier_only=args.frontier or not args.json
    )
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
    else:
        _print_result(result)
    if not result["feasible"]:
        raise SystemExit(1)
