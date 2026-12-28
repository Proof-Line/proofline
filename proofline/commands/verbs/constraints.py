"""Inspect or save the physical environment used by the compiler."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from proofline.commands.options import add_physical_target
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.host.documents import write_report

if TYPE_CHECKING:
    from proofline.fleet.system import SystemIR


def _environment(path: str) -> ConstraintIR | SystemIR:
    from proofline.fleet.system import load_environment

    try:
        return load_environment(path)
    except (OSError, TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _resolve(args: argparse.Namespace) -> ConstraintIR | SystemIR:
    if args.constraints is not None and not isinstance(args.constraints, ConstraintIR):
        if args.topology or args.storage or args.reliability:
            raise ValueError(
                "To change a saved system, compile --system from a device image"
            )
        return args.constraints
    if args.system:
        from proofline.fleet.system import compile_system

        return compile_system(
            args.constraints or args.gpu,
            topology=args.topology,
            storage=args.storage,
            reliability=args.reliability,
        )
    if args.topology or args.storage or args.reliability:
        raise ValueError("Use --system with --topology, --storage or --reliability")
    return args.constraints or compile_constraints(args.gpu)


def _cmd_constraints(argv: list[str]) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline constraints",
        description=__doc__,
        epilog=(
            "Use --config PATH to apply a TOML or JSON overlay. "
            "Replay a device with --constraints FILE in compiler or schedule commands. "
            "Use --system to include physical cluster resources for cluster queries."
        ),
        allow_abbrev=False,
    )
    add_physical_target(parser, loader=_environment)
    parser.add_argument(
        "--system", action="store_true", help="Compile a cluster system image"
    )
    parser.add_argument(
        "--topology", help="Fabric preset for --system (default: device routing)"
    )
    parser.add_argument("--storage", help="Storage preset for --system")
    parser.add_argument(
        "--reliability", help="Failure and straggler preset for --system"
    )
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
        environment: ConstraintIR | SystemIR = _resolve(args)
        if args.json or args.output:
            content: str = (
                json.dumps(
                    environment.to_dict(), indent=2, ensure_ascii=False, allow_nan=False
                )
                + "\n"
            )
            if args.output:
                write_report(args.output, content)
            if args.json:
                sys.stdout.write(content)
            return
        ir: ConstraintIR
        if isinstance(environment, ConstraintIR):
            ir = environment
        else:
            ir = environment.device
            print(f"System IR: {environment.revision()}")
            print(
                f"  Fabric: {environment.topology.name} ({environment.topology.ranks_per_node} ranks/node)"
            )
            print(f"  Storage: {environment.storage.name}")
            print(
                f"  Failure rate: {environment.reliability.gpu_afr:g} per device-year"
            )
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
