"""Semantic association shared by the two code inspection commands."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

from proofline.commands.options import add_ir_input, ir_input


def add_region(parser: argparse.ArgumentParser) -> None:
    add_ir_input(parser, positional=False)
    parser.add_argument(
        "--region", help="Semantic site ID, name, function%%term or unique operation"
    )
    parser.add_argument("--static-source", action="store_true", help="Read file.py:kernel as source instead of importing it")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=1)
    parser.add_argument("--context-len", type=int)


def region_args(args: argparse.Namespace) -> dict[str, Any]:
    subject = ir_input(args)
    if subject is None:
        if args.region is not None or (
            args.batch_size,
            args.prompt_len,
            args.context_len,
        ) != (1, 1, None):
            raise ValueError(
                "Supply --ir to select a semantic region or specialize its workload"
            )
        return {}
    return {
        "ir": subject,
        "region": args.region,
        "batch_size": args.batch_size,
        "prompt_len": args.prompt_len,
        "context_len": args.context_len,
    }


def print_region(report: dict[str, Any]) -> None:
    if "region" in report:
        region: dict[str, Any] = report["region"]
        print(
            f"[Selected region {region['id']}] {region['name']} ({region['op']}, {region['dtype']})"
            f" → {region['output_shape']} | logical roofline={region['roofline_us']:.4g} us"
        )

def triton_target(target: str, static_source: bool) -> Any:
    """Select an exact source definition or load a real JIT/compiled wrapper."""
    if not static_source:
        from proofline.cli import load_target

        return load_target(target)
    filename, _, symbol = target.rpartition(":")
    if not filename or not symbol.isidentifier():
        raise ValueError("static_source requires file.py:kernel")
    path: Path = Path(filename)
    try:
        tree: ast.Module = ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Cannot parse {filename}: {exc}") from exc
    matches: list[ast.FunctionDef] = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == symbol
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one top-level definition of {symbol!r} in {filename}; found {len(matches)}")
    return matches[0]
