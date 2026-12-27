"""Proofline optimize command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.commands.options import CommandParser, add_physical_target
from proofline.commands.verbs.compile import (
    add_export_options,
    compiler_input,
    compiler_options,
    export_mode,
    export_requested,
    prepare_export,
    print_compilation,
    print_export,
    publish_export,
    run_export,
)
from proofline.config import current_config, effective_settings, use_config
from proofline.host.analysis import _parse_single_gpu_spec, _suppress_faketensor_logs
from proofline.host.targets import Target, resolve_target

if TYPE_CHECKING:
    from torch import nn

    from proofline.export.api import SourcePlan
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput


def _parse_args(argv: list[str]) -> argparse.Namespace:
    from proofline.compiler.plans.policy import VALID_DEPTHS

    p: CommandParser = CommandParser(
        section="optimize",
        prog="proofline optimize",
        description=(
            "Multi-layer zero-GPU low-level optimization planner: tensor layout/coalescing, "
            "SMEM bank-conflict swizzle, competitive tile/Split-K/Stream-K solver, counterfactual "
            "Pareto plans, optional Z3 schedule certificates, and narrowed Triton autotune configs."
        ),
    )
    p.add_argument("target", help="'file.py:Class(k=v)' or 'module:factory' for a PyTorch nn.Module")
    add_physical_target(p, default=effective_settings("optimize")["gpu"])
    p.add_argument("--dtype", help="Element dtype (bf16|fp16|fp32|fp8|tf32)")
    p.add_argument(
        "--depth", choices=VALID_DEPTHS, setting="depth", help="Analysis depth (graph|kernel|warp|instruction)"
    )
    p.add_argument("--top-k", type=int, setting="top_k", help="Top-K candidate schedules per heavy GEMM/Conv")
    p.add_argument("--train", action="store_true", help="Analyze training forward graph (eval_mode=False)")
    p.add_argument(
        "--backward", action="store_true", help="Include joint forward+backward blueprint & rematerialization"
    )
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="Activation rematerialization policy (requires --backward)",
    )
    p.add_argument(
        "--mem-budget-mb", type=float, default=None,
        help="Activation budget in decimal MB for backward analysis and any export (requires --backward)",
    )
    p.add_argument("--max-regs", type=int, help="Register pressure guardrail (regs/thread, 1..255)")
    p.add_argument(
        "--emit-triton", action="store_true", help="Emit narrowed @triton.autotune configs & parity/bench harness"
    )
    p.add_argument(
        "--z3",
        "--formal-z3",
        dest="z3",
        action="store_true",
        help="Run Z3 SMT discrete schedule feasibility certificate",
    )
    p.add_argument("--ptx", default=None, help="Optional .ptx file to run static instruction/pipeline audit")
    p.add_argument(
        "--ptxas-log", default=None, help="Optional ptxas --verbose output file for COMPILED register/spill audit"
    )
    p.add_argument("--inductor-code", default=None, help="Optional TorchInductor output_code.py / debug dir")
    p.add_argument(
        "--from-trace", default=None, help="Optional Chrome trace JSON for baseline profiler trace observations"
    )
    p.add_argument(
        "--ncu-csv", default=None, help="Optional Nsight Compute CSV for MEASURED hardware counter reconciliation"
    )
    p.add_argument(
        "--sass", default=None, help="Optional cuobjdump SASS dump for COMPILED spill/vectorization reconciliation"
    )
    p.add_argument("--inductor-cache", default=None, help="Optional TorchInductor / .triton/cache directory")
    p.add_argument(
        "--target-kernel", default=None, help="Optional kernel name to bind identity in NCU/SASS reconciliation"
    )
    p.add_argument("--bench-report", type=Path, help="Paired benchmark JSON for the baseline workload")
    p.add_argument("--html", default=None, help="Write standalone interactive HTML optimization report to path")
    p.add_argument("--json", action="store_true", help="Emit strict JSON report")
    add_export_options(p)
    parsed: argparse.Namespace = p.parse_args(argv)
    return parsed


def _joint_budget_mb(a: argparse.Namespace) -> float | None:
    """Resolve one activation limit for the backward blueprint and emitted code."""
    analytical: float | None = a.mem_budget_mb
    source: float | None = a.memory_budget_mb
    if analytical is None:
        return source if source is not None else effective_settings("compile")["memory_budget_mb"]
    # Unit conversion through a fractional SI/IEC value may round by a few ULPs.
    if source is not None and not math.isclose(analytical, source, rel_tol=1e-15):
        raise ValueError(
            f"--mem-budget-mb ({analytical:g} MB) and --memory-budget/--memory-budget-mb "
            f"({source:g} MB) must specify the same activation budget"
        )
    return analytical


def _cmd_optimize(argv: list[str]) -> None:
    from proofline.hardware.constraints import host_configuration

    a: argparse.Namespace = _parse_args(argv)
    with use_config(host_configuration(a.constraints)):
        _optimize(a, argv)


def _optimize(a: argparse.Namespace, argv: list[str]) -> None:
    semantic: SemanticInput | None = compiler_input(a)
    exporting: bool = semantic is None and export_requested(a)
    if a.dtype is None and (not exporting or current_config().has_override("optimize", "dtype")):
        # Preserve the analytical defaults; source exports also have a typed
        # signature that can determine the input precision before modeling.
        a.dtype = effective_settings("optimize")["dtype"]
    if exporting:
        # Source export handles branch-local code. Only ask for a separate
        # whole-model analysis if the caller explicitly requests its artifacts.
        analysis_requested: bool = any((
            a.html, a.emit_triton, a.z3, a.ptx, a.ptxas_log, a.inductor_code,
            a.from_trace, a.ncu_csv, a.sass, a.inductor_cache, a.target_kernel,
            a.recompute, a.mem_budget_mb is not None, a.bench_report,
            any(token.split("=", 1)[0] in {"--depth", "--max-regs", "--top-k"} for token in argv),
        ))
        if not analysis_requested:
            run_export(a)
            return
        if export_mode(a) == "training":
            a.train = True
        if a.backward:
            a.mem_budget_mb = a.memory_budget_mb = _joint_budget_mb(a)
    from proofline.compiler.optimizer import (
        format_optimization_plan,
        optimize_module,
    )

    if a.top_k <= 0 or a.top_k > 20:
        raise ValueError(f"--top-k must be in [1, 20], got {a.top_k}")
    if a.max_regs is not None and not 1 <= a.max_regs <= 255:
        raise ValueError(f"--max-regs must be in [1, 255], got {a.max_regs}")
    if a.recompute is not None and not a.backward:
        raise ValueError("--recompute requires --backward")
    if a.mem_budget_mb is not None:
        if not math.isfinite(a.mem_budget_mb) or a.mem_budget_mb <= 0.0:
            raise ValueError(f"--mem-budget-mb must be finite and > 0, got {a.mem_budget_mb!r}")
        if not a.backward:
            raise ValueError("--mem-budget-mb requires --backward")

    if semantic is not None:
        a.mem_budget_mb = _joint_budget_mb(a) if a.backward else a.memory_budget_mb
    options: dict[str, Any] = dict(
        depth=a.depth,
        top_k=a.top_k,
        eval_mode=not (a.train or a.backward),
        include_backward=bool(a.backward),
        recompute_policy=a.recompute or "auto",
        memory_budget_mb=a.mem_budget_mb,
        max_regs_per_thread=a.max_regs,
        emit_triton=bool(a.emit_triton),
        use_z3=bool(a.z3),
        ptx_source=a.ptx,
        ptxas_log=a.ptxas_log,
        inductor_code=a.inductor_code,
        trace_json=a.from_trace,
        ncu_csv=a.ncu_csv,
        sass_dump=a.sass,
        inductor_cache=a.inductor_cache,
        target_kernel_name=a.target_kernel,
    )
    if a.bench_report is not None:
        from proofline.host.documents import read_json

        report: object = read_json(a.bench_report)
        if not isinstance(report, dict):
            raise ValueError("--bench-report expects a paired benchmark JSON object")
        options["bench_report"] = report
    rep: dict[str, Any]
    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        if semantic is not None:
            from proofline.compiler.semantic import optimize_ir

            options["eval_mode"] = export_mode(a) == "inference"
            rep = optimize_ir(
                semantic, a.constraints or a.gpu, dtype=a.dtype, rewrite_policy=a.rewrite_policy,
                **options, **compiler_options(a),
            )
        else:
            from proofline.host.models import _instantiate_model, parse_input_spec

            target: Target = resolve_target(a.target, a.input)
            if not target.inputs:
                raise ValueError("--input or an input shape in the target recipe is required")
            inp: Any
            with _suppress_faketensor_logs():
                prepared: SourcePlan | None = None
                gpu: GPU | ConstraintIR
                model: nn.Module
                if exporting:
                    prepared = prepare_export(a, target.spec, target.inputs)
                    gpu, model, inp = prepared.device, prepared.model, prepared.example_inputs
                else:
                    inp = parse_input_spec(target.inputs, default_dtype=a.dtype)
                    gpu = a.constraints or _parse_single_gpu_spec(a.gpu, command="proofline optimize")
                    _, model = _instantiate_model(target.spec, meta_init=True)
                rep = optimize_module(
                    model,
                    inp,
                    gpu=gpu,
                    dtype=prepared.dtype if prepared is not None else a.dtype,
                    **options,
                )
            if prepared is not None:
                rep["source_export"] = publish_export(prepared, a)
    if a.html:
        from proofline.presentation.reporting import render_optimize_html_report

        render_optimize_html_report(rep, out_path=a.html)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_optimization_plan(rep))
        if semantic is not None:
            print_compilation(rep["source_plan"])
        elif exporting:
            print_export(rep["source_export"])
        if a.html:
            print(f"\n[HTML] wrote interactive optimization report to {a.html}")
