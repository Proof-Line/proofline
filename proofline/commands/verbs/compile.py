"""Publish an importable source package or patch directly from a PyTorch target."""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.commands.options import (
    CommandParser,
    add_ir_input,
    add_physical_target,
    ir_input,
)
from proofline.config import effective_settings
from proofline.config.domains import numeric_domain
from proofline.config.export import CHOICES

if TYPE_CHECKING:
    from proofline.export.api import SourcePlan
    from proofline.host.ir import SemanticInput


def _memory_budget_mb(text: str) -> float:
    """Accept IEC or SI byte sizes; the application contract uses decimal MB."""
    token: str = text.strip().lower()
    unit: re.Match[str] | None = re.search(r"([kmgt]i?)?b$", token)
    try:
        if unit is None:
            mb: float = float(token)
        else:
            prefix: str = unit[1] or ""
            exponent: int = "kmgt".index(prefix[0]) + 1 if prefix else 0
            scale: int = (1024 if prefix.endswith("i") else 1000) ** exponent
            mb = float(token[: unit.start()]) * scale / 1e6
        numeric_domain("compile", "memory_budget_mb").parse(mb, "memory budget")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a nonnegative memory size such as 24GiB, 8GB, or 256 (MB); got {text!r}"
        ) from exc
    return mb


def add_export_options(parser: CommandParser) -> None:
    add_ir_input(parser, input_flag=None)
    parser.add_argument("--input", action="append", dest="input_values", metavar="SPEC",
                        help="Live tensor spec or repeated IR name=shape[:dtype]")
    ir: argparse._ArgumentGroup = parser.add_argument_group("saved program (--from ir)")
    ir.add_argument("--project-root", type=Path, help="Checkout matching the source map for native edits")
    ir.add_argument("--emit-kernels", type=Path, metavar="DIR", help="Write backend kernels with site assignments")
    ir.add_argument("--batch-size", type=int, help="Bind B")
    ir.add_argument("--prompt-len", type=int, help="Bind T")
    ir.add_argument("--context-len", type=int, help="Bind S (defaults to T)")
    ir.add_argument("--dispatch", choices=("static", "multiversion", "adaptive"))
    ir.add_argument("--cost-model", choices=("auto", "legacy", "ktier"))
    ir.add_argument("--decode-steps", type=int)
    ir.add_argument("--frozen", action="store_true", help="Treat model state as frozen during inference")
    group: argparse._ArgumentGroup = parser.add_argument_group("source export")
    group.add_argument(
        "--emit-source",
        "--output",
        metavar="DIR",
        help="Write an importable optimized Python package",
    )
    group.add_argument(
        "--emit-patch",
        metavar="FILE",
        help="Write a unified diff against the input project",
    )
    group.add_argument(
        "--backend", choices=CHOICES["backend"], help="Implementation backend"
    )
    group.add_argument(
        "--mode",
        choices=CHOICES["mode"],
        help="Execution contract for the generated model",
    )
    group.add_argument(
        "--objective",
        choices=CHOICES["objective"],
        help="Training or inference objective",
    )
    budget: argparse._MutuallyExclusiveGroup = group.add_mutually_exclusive_group()
    budget.add_argument(
        "--memory-budget",
        dest="memory_budget_mb",
        type=_memory_budget_mb,
        metavar="SIZE",
        help="Training activation budget, e.g. 24GiB or 24000MB",
    )
    budget.add_argument(
        "--memory-budget-mb",
        type=float,
        metavar="MB",
        help="Training activation budget in decimal MB",
    )
    group.add_argument(
        "--semantics",
        choices=CHOICES["semantics"],
        help="Allowed numerical transformations",
    )
    group.add_argument(
        "--specialize",
        choices=CHOICES["specialize"],
        help="Kernel specialization strategy",
    )
    group.add_argument(
        "--dynamic",
        action=argparse.BooleanOptionalAction,
        help="Dispatch on runtime tensor metadata",
    )
    group.add_argument(
        "--profile",
        metavar="JSON",
        type=Path,
        help="Workload shape distribution and dispatch costs",
    )
    group.add_argument(
        "--atol", type=float, help="Absolute tolerance for numerical comparison"
    )
    group.add_argument(
        "--rtol", type=float, help="Relative tolerance for numerical comparison"
    )
    group.add_argument("--source-ir", type=Path, help="Bind an existing lexical image to a live selector")
    group.add_argument("--chain-objective", choices=("work", "target"),
                       help="Choose the work policy or target cost for matrix chains")
    group.add_argument(
        "--rewrite-policy", help="Named rewrite policy from catalogs.rewrites"
    )


def export_requested(a: argparse.Namespace) -> bool:
    for flag in ("emit_source", "emit_patch"):
        path: str | None = getattr(a, flag)
        if path is not None and not path.strip():
            raise ValueError(f"--{flag.replace('_', '-')} expects a nonempty path")
    if a.emit_source is not None or a.emit_patch is not None:
        return True
    if any(
        getattr(a, key) is not None
        for key in (
            *CHOICES,
            "memory_budget_mb",
            "dynamic",
            "profile",
            "atol",
            "rtol",
            "rewrite_policy",
            "source_ir",
            "chain_objective",
        )
    ):
        raise ValueError(
            "source export options require --emit-source DIR or --emit-patch FILE"
        )
    return False


def export_mode(a: argparse.Namespace) -> str:
    if a.train or a.backward:
        if a.mode == "inference":
            raise ValueError("--train and --backward require training mode")
        return "training"
    mode: str = a.mode or effective_settings("compile")["mode"]
    return mode


def publish_export(plan: SourcePlan, a: argparse.Namespace) -> dict[str, Any]:
    try:
        report: dict[str, Any] = plan.export(
            a.emit_source, patch=a.emit_patch
        ).as_dict()
        return report
    except (ImportError, OSError, SyntaxError, TypeError) as exc:
        raise ValueError(f"source export for {a.target}: {exc}") from exc


def _profile(a: argparse.Namespace) -> dict[str, Any] | None:
    profile: dict[str, Any] | None = None
    if a.profile is not None:
        try:
            profile = json.loads(a.profile.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError(f"--profile {a.profile}: {exc}") from exc
        if not isinstance(profile, dict):
            raise ValueError(f"--profile {a.profile}: expected a JSON object")
    return profile


def _policy(a: argparse.Namespace) -> dict[str, Any]:
    return {
        "backend": a.backend, "mode": export_mode(a), "semantics": a.semantics,
        "objective": a.objective, "dynamic": a.dynamic, "specialize": a.specialize,
        "profile": _profile(a), "atol": a.atol, "rtol": a.rtol,
        **({"chain_objective": a.chain_objective} if a.chain_objective else {}),
    }


def prepare_export(a: argparse.Namespace, target: str, inputs: object) -> SourcePlan:
    from proofline.export.api import plan_source

    try:
        return plan_source(
            target, inputs, gpu=a.constraints or a.gpu, dtype=a.dtype,
            memory_budget_mb=a.memory_budget_mb, rewrite_policy=a.rewrite_policy,
            source_ir=a.source_ir, **_policy(a),
        )
    except (ImportError, OSError, SyntaxError, TypeError) as exc:
        raise ValueError(f"source export for {a.target}: {exc}") from exc


def print_export(report: dict[str, Any]) -> None:
    applied: int = sum(row["status"] == "applied" for row in report["decisions"])
    print(
        f"[Compile] {report['symbol']} ({report['backend']}, {report['semantics']}) | applied: {applied}"
    )
    if report["output"]:
        print(f"  Package: {report['output']}")
    if report["patch"]:
        print(f"  Patch: {report['patch']}")
    for row in report["decisions"]:
        print(
            f"  {row['status']} {row['kind']} {row['source']}:{row['line']}: {row['reason']}"
        )


def compiler_input(a: argparse.Namespace, *, default: str | None = None) -> SemanticInput | None:
    subject: SemanticInput | None = ir_input(a, a.target, inputs=a.input_values)
    if subject is not None and a.source_ir is not None:
        raise ValueError("Supply the saved source once: --from ir or --source-ir with a live selector")
    if subject is None:
        a.input = a.input_values[-1] if a.input_values else default
        if a.frozen or any(getattr(a, key) is not None for key in (
            "project_root", "emit_kernels", "batch_size", "prompt_len", "context_len", "dispatch",
            "cost_model", "decode_steps",
        )):
            raise ValueError("Saved-program options require --from ir")
    return subject


def compiler_options(a: argparse.Namespace, *, live: bool = False) -> dict[str, Any]:
    options: dict[str, Any] = {
        **_policy(a), "emit_source": a.emit_source, "emit_patch": a.emit_patch,
    }
    if live:
        options.update(input_spec=a.input, source_ir=a.source_ir)
    else:
        options.update(
            project_root=a.project_root, emit_kernels=a.emit_kernels, frozen=a.frozen,
            batch_size=1 if a.batch_size is None else a.batch_size,
            prompt_len=1 if a.prompt_len is None else a.prompt_len,
            context_len=a.context_len, cost_model=a.cost_model, dispatch=a.dispatch,
            decode_steps=a.decode_steps,
        )
    return options


def print_compilation(report: dict[str, Any]) -> None:
    plan: dict[str, Any] = report["optimization"]
    contract: dict[str, Any] = report["compile_contract"]
    print(f"[Compile] {', '.join(report['linkage']['roots'])} on {plan['target']['gpu']} "
          f"({contract['dtype']}, {contract['backend']}, {contract['semantics']})")
    print(f"  Functions: {len(plan['functions'])} | Objective: {contract['objective']} | Dispatch: {contract['dispatch']}")
    if "physical_plan" in report:
        physical: dict[str, Any] = report["physical_plan"]
        print(f"  GEMM schedules: {len(physical['kernel_schedules'])} | "
              f"Forward stage: {physical['bounds_summary_us']['T_stage_fwd_us']} us")
    if "deployment" in report:
        deployment: dict[str, Any] = report["deployment"]
        print(f"  Source edits: {len(deployment['changes'])}")
        for row in deployment["changes"]:
            location: dict[str, Any] = row["location"]
            print(f"  {location['path']}:{location['line']}: {row['site']}")
        if deployment.get("emit_source"):
            print(f"  Project: {deployment['emit_source']}")
        if deployment.get("emit_patch"):
            print(f"  Patch: {deployment['emit_patch']}")
    if "package" in report:
        print(f"  Package: {report['package']['output']} (run_fused_module(state, *args))")
    if "kernels" in report:
        print(f"  Kernels: {len(report['kernels']['files'])} in {report['kernels']['output']}")


def run_compilation(a: argparse.Namespace, subject: SemanticInput | None = None) -> None:
    from proofline.host.compilation import compile_model

    try:
        with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
            report: dict[str, Any] = compile_model(
                a.target if subject is None else subject,
                a.constraints or a.gpu, dtype=a.dtype, memory_budget_mb=a.memory_budget_mb,
                rewrite_policy=a.rewrite_policy, **compiler_options(a, live=subject is None),
            )
    except (ImportError, OSError, SyntaxError, TypeError) as exc:
        raise ValueError(f"source export for {a.target}: {exc}") from exc
    if a.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    elif "decisions" in report:
        print_export(report)
    else:
        print_compilation(report)


def _cmd_compile(argv: list[str]) -> None:
    parser: CommandParser = CommandParser(
        section="compile",
        prog="proofline compile",
        description="Compile a live model or saved semantic program. Plan, emit a package, or write a patch.",
        allow_abbrev=False,
    )
    parser.add_target("target", help="file.py:Class, module:factory, or @target recipe")
    add_physical_target(parser, "--target", default=effective_settings("compile")["gpu"])
    parser.add_argument(
        "--dtype",
        help="Target tensor format (otherwise infer from typed inputs or policy)",
    )
    parser.add_argument(
        "--train", "--backward", action="store_true", help="Use training mode"
    )
    parser.set_defaults(backward=False)
    add_export_options(parser)
    parser.add_argument(
        "--json", action="store_true", help="Print the export manifest as JSON"
    )
    a: argparse.Namespace = parser.parse_args(argv)
    subject: SemanticInput | None = compiler_input(a, default=effective_settings("compile")["input"])
    if subject is None and not export_requested(a):
        parser.error("supply --emit-source DIR or --emit-patch FILE")
    run_compilation(a, subject)
