"""Inspect or save the physical environment used by the compiler."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from proofline.commands.options import add_physical_target
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.host.documents import write_report


def _cmd_constraints(argv: list[str]) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline constraints",
        description=__doc__,
        epilog=(
            "Use --config PATH to apply a TOML or JSON overlay. "
            "Replay it with --constraints FILE in a compiler or schedule command."
        ),
        allow_abbrev=False,
    )
    add_physical_target(parser)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write the resolved Constraint IR to FILE",
        metavar="FILE",
    )
    parser.add_argument("--json", action="store_true", help="Print the full IR as JSON")
    args: argparse.Namespace = parser.parse_args(argv)
    try:
        ir: ConstraintIR = args.constraints or compile_constraints(args.gpu)
        if args.json or args.output:
            content: str = (
                json.dumps(ir.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
            if args.output:
                write_report(args.output, content)
            if args.json:
                sys.stdout.write(content)
            return
        print(f"{ir.profile.name} [{ir.architecture.vendor}, {ir.arch}]")
        print(f"  Constraint IR: {ir.revision()}")
        print(
            f"  Memory: {ir.profile.usable_vram_bytes() / 1024**3:g} GiB usable, "
            f"{ir.profile.bandwidth() / 1e9:g} GB/s"
        )
        if ir.limits.supported:
            print(
                f"  Per block: {ir.limits.max_threads} threads, "
                f"{ir.limits.smem_per_cta / 1024:g} KiB shared"
            )
            print(
                f"  Per SM: {ir.limits.register_words} register words, "
                f"{ir.limits.smem_per_sm / 1024:g} KiB shared"
            )
            print(
                f"  Shared allocation: {ir.limits.smem_reservation} B reserved per block, "
                f"{ir.limits.smem_quantum} B granularity"
            )
        else:
            print("  Occupancy: unknown for this architecture")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
