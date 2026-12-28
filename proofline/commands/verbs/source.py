"""Run native source queries without loading a model or the legacy compiler."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, get_args

from proofline.commands.options import add_physical_target, add_semantic_bindings
from proofline.host.documents import read_json, write_report
from proofline.source import Backend, CostModel, Dispatch, Objective, _run


def _optimization_options(cmd: argparse.ArgumentParser) -> None:
    target: argparse._ArgumentGroup = cmd.add_argument_group("optimization target")
    target.add_argument(
        "--semantics",
        choices=("exact", "algebraic", "numerical"),
        default="exact",
        help=(
            "Preserve reduction order (exact, default), allow reassociation "
            "(algebraic), or permit numerical substitutions (numerical)"
        ),
    )
    mode: argparse._MutuallyExclusiveGroup = target.add_mutually_exclusive_group()
    mode.add_argument(
        "--inference", action="store_true", help="Optimize for evaluation and inference"
    )
    mode.add_argument(
        "--training",
        action="store_true",
        help="Plan training activations and recomputation",
    )
    target.add_argument(
        "--frozen",
        action="store_true",
        help="Treat weights as stable for deployment; implies --inference",
    )
    target.add_argument(
        "--decode-steps",
        type=int,
        metavar="TOKENS",
        help=(
            "Price TOKENS new tokens after the prompt (1 for prefill only); "
            "implies --inference. By default the generation call supplies the length"
        ),
    )
    target.add_argument(
        "--objective",
        choices=get_args(Objective),
        help="Minimize latency (default) or peak extra device storage",
    )
    target.add_argument(
        "--memory-budget",
        metavar="BYTES",
        help=(
            "Budget extra device storage for persistent data, saved activations "
            "and workspace, in bytes or with SI/IEC units (512MB, 1.5GiB)"
        ),
    )
    target.add_argument(
        "--backend",
        choices=get_args(Backend),
        default="auto",
        help=(
            "Choose implementations for the execution backend. Auto (default) "
            "can emit portable accelerated variants without a hardware profile"
        ),
    )
    add_physical_target(target, default="")
    target.add_argument(
        "--dtype",
        default="",
        help=(
            "Pin device arithmetic format (default: follow local types; "
            "price the entry from floating inputs, bound floating members "
            "or a trace hint, falling back to fp32)"
        ),
    )
    target.add_argument(
        "--cost-model",
        choices=get_args(CostModel),
        default=None,
        help=(
            "Cost model for modeled pricing: auto (use ktier when calibrated or "
            "memory_tiers/q_half_bytes are supplied), ktier (unified K-tier physics "
            "prior), or legacy"
        ),
    )
    target.add_argument(
        "--profile",
        type=Path,
        metavar="JSON",
        help="Use device rates, L2 calibration, memory tiers, measurements, and choices from JSON",
    )
    export: argparse._ArgumentGroup = cmd.add_argument_group("project export")
    export.add_argument(
        "--dispatch",
        choices=get_args(Dispatch),
        default="multiversion",
        help=(
            "Bind a fixed target (static), choose once at region entry "
            "(multiversion, default), or specialize at runtime (adaptive)"
        ),
    )
    export.add_argument(
        "--instrument-dispatch",
        action="store_true",
        help="Emit dispatch counters in generated kernel modules (default: off)",
    )
    export.add_argument(
        "--cuda-graphs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic CUDA Graph replay for eligible inference entries (default: on)",
    )
    export.add_argument(
        "--project-root",
        type=Path,
        metavar="DIR",
        help="Root for project assets and patch paths; enables source previews with --from ir",
    )
    export.add_argument(
        "--emit-source",
        type=Path,
        metavar="DIR",
        help="Write an optimized copy of the project, including its assets",
    )
    export.add_argument(
        "--emit-patch",
        type=Path,
        metavar="FILE",
        help="Write the same source changes as a Git-compatible unified diff",
    )
    cmd.formatter_class = argparse.RawDescriptionHelpFormatter
    cmd.epilog = (
        "Example:\n"
        "  proofline source optimize examples/source_ir --entry Projection \\\n"
        "    --input x=256,16 --semantics algebraic \\\n"
        "    --emit-source build/optimized --emit-patch build/model.patch \\\n"
        "    -o build/report.json"
    )


def _cmd_source(argv: list[str]) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline source",
        description="Inspect and transform model programs directly from Python syntax.",
        allow_abbrev=False,
    )
    stages: dict[str, str] = {
        "index": "Resolve declarations, aliases, inheritance and skipped classes",
        "extract": "Extract static nn.Module subclasses and original locations",
        "compile": "Build reusable semantic IR from syntax, a spec, an LLM or observations",
        "link": "Resolve function definitions and list their call sites",
        "analyze": "Evaluate symbolic shape constraints and per-site work",
        "optimize": "Optimize tensor IR and export Python projects or patches",
    }
    commands: argparse._SubParsersAction = parser.add_subparsers(
        dest="stage", required=True
    )
    for stage, description in stages.items():
        cmd: argparse.ArgumentParser = commands.add_parser(
            stage, help=description, description=description, allow_abbrev=False
        )
        cmd.add_argument(
            "paths",
            nargs="+",
            help="Python files or directories"
            if stage in {"index", "extract"}
            else "Python files, directories, JSON documents, ONNX, GGUF or an LLM selector (--from llm)"
            if stage == "compile"
            else "Python files, directories or --from JSON documents",
        )
        cmd.add_argument("--root", type=Path, help="Import root for qualified symbols")
        cmd.add_argument(
            "--json", action="store_true", help="Write the full JSON document to stdout"
        )
        cmd.add_argument(
            "-o",
            "--output",
            type=Path,
            metavar="FILE",
            help="Save the full IR report as JSON",
        )
        cmd.add_argument(
            "--diagnostics",
            action="store_true",
            help="Show skipped bases, decision reasons and Pareto alternatives in text mode",
        )
        if stage in {"index", "extract"}:
            continue
        frontends: tuple[str, ...] = ("python", "ir", "spec", "trace")
        if stage == "compile":
            frontends += ("llm", "onnx", "gguf")
            cmd.add_argument(
                "--online",
                action="store_true",
                help="Allow a Hub configuration lookup with --from llm",
            )
        cmd.add_argument(
            "--from",
            dest="frontend",
            choices=frontends,
            default="python",
            help="Select the input representation",
        )
        if stage == "compile":
            cmd.add_argument(
                "--library",
                action="store_true",
                help="Also export top-level helper functions",
            )
            continue
        add_semantic_bindings(cmd)
        if stage == "optimize":
            _optimization_options(cmd)
    args: argparse.Namespace = parser.parse_args(argv)
    options: dict[str, Any] = vars(args).copy()
    frontend: str = options.pop("frontend", "python")
    data: object = options.pop("paths")
    as_json: bool = options.pop("json")
    options["text"] = not (as_json or args.output)
    online: bool = options.pop("online", False)
    try:
        if online and frontend != "llm":
            parser.error("--online applies to --from llm")
        if options.get("profile") is not None:
            profile: object = read_json(args.profile)
            if not isinstance(profile, dict):
                parser.error(f"{args.profile}: --profile expects a JSON object")
            options["profile"] = profile
        result: dict[str, Any] | str
        if frontend in {"llm", "onnx", "gguf"}:
            if len(args.paths) != 1 or args.library or args.root:
                parser.error(
                    f"--from {frontend} expects one model selector; --library and --root apply to Python sources"
                )
            if frontend == "llm":
                from proofline.serving.ir import compile_serving_ir

                result = compile_serving_ir(args.paths[0], online=online)
            else:
                from proofline.host.interchange import compile_interchange_ir

                result = compile_interchange_ir(args.paths[0], frontend=frontend)
            if options["text"]:
                result = _run("ir", result, **options)
        else:
            if frontend != "python":
                if frontend != "ir" and len(args.paths) != 1:
                    parser.error(f"--from {frontend} reads one JSON document")
                documents: list[object] = [read_json(Path(path)) for path in args.paths]
                data = documents[0] if len(documents) == 1 else documents
            result = _run(frontend, data, **options)
        if isinstance(result, str):
            sys.stdout.write(result)
            return
        content: str = (
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        if args.output:
            write_report(args.output, content)
        if as_json:
            sys.stdout.write(content)
    except SyntaxError as exc:
        parser.error(f"{exc.filename}:{exc.lineno}:{exc.offset}: {exc.msg}")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError) as exc:
        parser.error(str(exc))
