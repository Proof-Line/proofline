"""Proofline gap command support."""

from __future__ import annotations

import argparse
import contextlib
import json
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
from proofline.host.analysis import (
    _parse_single_gpu_spec,
    _suppress_faketensor_logs,
)
from proofline.host.ir import SemanticInput, physical
from proofline.host.targets import Target, resolve_target

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="gap",
        prog="proofline gap",
        description="Measured-vs-Roofline attribution, TorchInductor fusion diff, or calibration scorecard.",
    )
    p.add_argument(
        "target",
        nargs="?",
        default=None,
        help="PyTorch model spec, or a semantic image with --from ir",
    )
    add_ir_input(p)
    add_physical_target(p, default=effective_settings("gap")["gpu"])
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--prompt-len", type=int, default=1)
    p.add_argument(
        "--context-len",
        type=int,
        help="Full context S after T new prompt tokens, including S-T cached tokens",
    )
    p.add_argument(
        "--gen-len",
        type=int,
        default=0,
        help="Compare the full prompt plus these generated tokens",
    )
    p.add_argument(
        "--as-decoder", action="store_true", help="Price decoder prefill and generation"
    )
    p.add_argument("--quant", help="Decoder quantization")
    p.add_argument("--kv-dtype", help="Decoder K/V cache format")
    p.add_argument("--lm-head-dtype", help="Decoder output projection format")
    p.add_argument("--embed-dtype", help="Decoder embedding format")
    p.add_argument(
        "--steps", type=int, help="Steps in a trace lacking ProfilerStep markers"
    )
    p.add_argument(
        "--benchmark",
        type=Path,
        help="Replay a paired benchmark report against its semantic image",
    )
    p.add_argument(
        "--train",
        action="store_true",
        help="Replay training-mode forward benchmark samples",
    )
    p.add_argument("--side", choices=["baseline", "candidate"], default="baseline")
    p.add_argument(
        "--region", help="Semantic site ID to associate with --target-kernel"
    )
    p.add_argument("--launch-id", help="Nsight Compute launch ID")
    p.add_argument(
        "--launch-seq", type=int, help="Zero-based launch sequence within the dump"
    )
    p.add_argument(
        "--report-segment",
        type=int,
        help="Disambiguate a concatenated Nsight Compute dump",
    )
    p.add_argument("--dtype", setting="dtype")
    p.add_argument(
        "--from-trace", default=None, help="Offline torch.profiler Chrome trace JSON"
    )
    p.add_argument(
        "--inductor-code",
        default=None,
        help="Path to TorchInductor output_code.py or debug dir",
    )
    p.add_argument(
        "--ncu-csv",
        default=None,
        help="Nsight Compute `ncu --csv` export file for MEASURED counter reconciliation",
    )
    p.add_argument(
        "--sass",
        default=None,
        help="`cuobjdump --dump-sass` / `nvdisasm` file for COMPILED SASS audit",
    )
    p.add_argument(
        "--inductor-cache",
        default=None,
        help="TorchInductor debug dir or `.triton/cache` tree",
    )
    p.add_argument("--ptxas-log", default=None, help="`ptxas --verbose` log file")
    p.add_argument(
        "--target-kernel",
        default=None,
        help="Optional kernel name to bind identity in multi-kernel NCU/SASS dumps",
    )
    p.add_argument(
        "--scorecard",
        action="store_true",
        help="Print calibrated Predicted-vs-Measured validation scorecard",
    )
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def _cmd_gap(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    subject: SemanticInput | None = None
    if a.frontend == "ir":
        subject = ir_input(a, a.target)
    elif a.entry or a.members or a.bindings:
        raise ValueError("Semantic entry, members and bindings require --from ir")
    a.input = ";".join(a.inputs) if a.inputs else None
    if subject is not None:
        if a.scorecard:
            raise ValueError(
                "proofline gap calibration scorecard does not accept a semantic target"
            )
        from proofline.evidence.semantic import analyze_gap

        result: dict[str, Any] = analyze_gap(
            subject,
            a.constraints or a.gpu,
            dtype=a.dtype,
            batch_size=a.batch_size,
            prompt_len=a.prompt_len,
            context_len=a.context_len,
            gen_len=a.gen_len,
            quant=a.quant,
            kv_dtype=a.kv_dtype,
            lm_head_dtype=a.lm_head_dtype,
            embed_dtype=a.embed_dtype,
            as_decoder=a.as_decoder,
            trace=a.from_trace,
            n_steps_in_trace=a.steps,
            benchmark=a.benchmark,
            side=a.side,
            eval_mode=not a.train,
            inductor_code=Path(a.inductor_code) if a.inductor_code else None,
            ncu_csv=a.ncu_csv,
            sass_dump=a.sass,
            inductor_cache=a.inductor_cache,
            ptxas_log=a.ptxas_log,
            target_kernel_name=a.target_kernel,
            region=a.region,
            launch_id=a.launch_id,
            launch_seq=a.launch_seq,
            report_segment=a.report_segment,
        )
        _print_gap(result, a.json)
        return
    if (
        a.train
        or a.benchmark is not None
        or a.region is not None
        or a.side != "baseline"
    ):
        raise ValueError("--benchmark, --train, --side and --region require --from ir")
    if (
        a.context_len is not None
        or a.prompt_len != 1
        or a.batch_size != 1
        or a.gen_len
        or a.quant
        or a.kv_dtype
        or a.lm_head_dtype
        or a.embed_dtype
        or a.as_decoder
    ):
        raise ValueError("Symbolic workload and generation options require --from ir")
    if a.steps is not None and not a.from_trace:
        raise ValueError("--steps requires --from-trace")
    if (
        any(v is not None for v in (a.launch_id, a.launch_seq, a.report_segment))
        and not a.ncu_csv
    ):
        raise ValueError("Launch selectors require --ncu-csv")
    with physical(
        a.constraints or _parse_single_gpu_spec(a.gpu, command="proofline gap")
    ) as target:
        _ordinary_gap(a, target.gpu)


def _print_gap(report: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    elif "identity_binding" in report:
        from proofline.evidence.hw_evidence import format_reconciliation_report

        print(format_reconciliation_report(report))
    elif "inductor_kernels" in report:
        print(
            f"[Inductor Gap] {report['model']} on {report['device']}: "
            f"Inductor kernels={report['inductor_kernels']} vs Canonical G*={report['canonical_optimal_nodes']} "
            f"(fusion breaks={report['n_fusion_breaks']}, est gap=+{report['est_inductor_fusion_gap_us']:.2f} us)"
        )
    else:
        comparison: dict[str, Any] = report["evidence_comparison"]
        values: str = "  ".join(
            f"{key}={comparison[key]:.5g}"
            for key in ("predicted_us", "observed_us", "gap_us")
            if comparison[key] is not None
        )
        print(f"[{comparison['scope']}] {comparison['status']}  {values}")
        if comparison.get("reason"):
            print(comparison["reason"])
        if report.get("buckets_us"):
            for name, duration in report["buckets_us"].items():
                if duration is not None:
                    print(f"  {name}: {duration:.5g}")


def _ordinary_gap(a: argparse.Namespace, gpu: GPU) -> None:
    if a.target:
        resolved: Target = resolve_target(a.target, a.input)
        a.target, a.input = resolved.spec, resolved.inputs
    for flag_nm, raw_val in (
        ("target", a.target),
        ("--input", a.input),
        ("--from-trace", a.from_trace),
        ("--inductor-code", a.inductor_code),
        ("--ncu-csv", a.ncu_csv),
        ("--sass", a.sass),
        ("--inductor-cache", a.inductor_cache),
        ("--ptxas-log", a.ptxas_log),
        ("--target-kernel", a.target_kernel),
    ):
        if raw_val is not None and not str(raw_val).strip():
            raise ValueError(f"proofline gap {flag_nm} must be a non-empty value")

    has_hw_artifacts: bool = any(
        x is not None for x in (a.ncu_csv, a.sass, a.inductor_cache, a.ptxas_log)
    )
    if a.target_kernel is not None and not has_hw_artifacts:
        raise ValueError(
            "proofline gap --target-kernel requires at least one hardware artifact "
            "(--ncu-csv, --sass, --inductor-cache, or --ptxas-log)"
        )
    active_modes: list[str] = [
        nm
        for nm, flag in (
            ("--scorecard", bool(a.scorecard)),
            ("--inductor-code", a.inductor_code is not None),
            (
                "hardware_artifacts(--ncu-csv/--sass/--inductor-cache/--ptxas-log)",
                has_hw_artifacts,
            ),
            ("--from-trace", a.from_trace is not None),
        )
        if flag
    ]
    if len(active_modes) > 1:
        raise ValueError(
            f"proofline gap modes are mutually exclusive; got: {', '.join(active_modes)}"
        )
    if a.scorecard or not active_modes:
        if a.target is not None or a.input is not None:
            raise ValueError(
                "proofline gap calibration scorecard does not accept <target> or --input; "
                "pass --inductor-code or hardware artifacts (--ncu-csv/--sass/--inductor-cache/--ptxas-log) to analyze a model."
            )
        from proofline.presentation.profiles import get_validation_scorecard

        sc: dict[str, Any] = get_validation_scorecard()
        if a.json:
            print(json.dumps(sc, indent=2, ensure_ascii=False, allow_nan=False))
            return
        print(
            f"[Calibration Validation Scorecard] n={sc['n_benchmarks']} | "
            f"mean datasheet attainment={sc['mean_datasheet_attainment_pct']:.1f}% "
            f"(datasheet gap={sc['mean_datasheet_gap_pct']:.1f}%, closed by 15s calibrate)"
        )
        print(
            "%-30s %-14s %10s %10s %10s %8s"
            % ("Workload", "Device", "Spec(us)", "Cal(us)", "Meas(us)", "Attain")
        )
        print("-" * 88)
        for r in sc["rows"]:
            print(
                "%-30s %-14s %10.1f %10.1f %10.1f %7.1f%%"
                % (
                    r["workload"][:30],
                    r["device"][:14],
                    r["T_spec_floor_us"],
                    r["T_cal_floor_us"],
                    r["T_measured_us"],
                    r["roofline_attainment_pct"],
                )
            )
        return

    if a.inductor_code:
        from proofline.evidence.inductor_gap import analyze_inductor_gap
        from proofline.host.models import _instantiate_model, parse_input_spec

        if not a.target or not a.input:
            raise ValueError(
                "proofline gap --inductor-code requires <target> and --input"
            )
        with (
            contextlib.redirect_stdout(sys.stderr)
            if a.json
            else contextlib.nullcontext()
        ):
            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp: Any = parse_input_spec(a.input, default_dtype=a.dtype)
            rep: dict[str, Any] = analyze_inductor_gap(
                mod, inp, a.inductor_code, gpu=gpu, dtype=a.dtype
            )
        if a.constraints:
            rep["constraint_revision"] = a.constraints.revision()
        _print_gap(rep, a.json)
        return

    if has_hw_artifacts:
        from proofline.evidence.hw_evidence import (
            reconcile_hardware_evidence,
        )

        if bool(a.target) != bool(a.input):
            raise ValueError(
                "proofline gap hardware reconciliation requires both <target> and --input together (or neither)"
            )
        plan_opt: dict[str, Any] | None = None
        if a.target and a.input:
            from proofline.compiler.optimizer import optimize_module
            from proofline.host.models import _instantiate_model, parse_input_spec

            with (
                contextlib.redirect_stdout(sys.stderr)
                if a.json
                else contextlib.nullcontext(),
                _suppress_faketensor_logs(),
            ):
                _lbl, mod = _instantiate_model(a.target, meta_init=True)
                inp = parse_input_spec(a.input, default_dtype=a.dtype)
                plan_opt = optimize_module(
                    mod, inp, gpu=gpu, dtype=a.dtype, depth="kernel"
                )
        rep = reconcile_hardware_evidence(
            plan_opt,
            ncu_csv=a.ncu_csv,
            sass_dump=a.sass,
            inductor_cache=a.inductor_cache,
            ptxas_log=a.ptxas_log,
            device=gpu,
            target_kernel_name=a.target_kernel,
            launch_id=a.launch_id,
            launch_seq=a.launch_seq,
            report_segment=a.report_segment,
        )
        if a.constraints:
            rep["constraint_revision"] = a.constraints.revision()
        _print_gap(rep, a.json)
        return

    if a.from_trace is not None:
        if a.target is not None or a.input is not None:
            raise ValueError(
                "proofline gap --from-trace does not accept <target> or --input "
                "(use `proofline optimize <target> --input <spec> --from-trace <path>` for model+trace attribution)"
            )
        from proofline.evidence.timeline import attribute_from_profiler_trace

        rep = attribute_from_profiler_trace(
            a.from_trace, gpu=gpu, n_steps_in_trace=a.steps
        )
        if a.constraints:
            rep["constraint_revision"] = a.constraints.revision()
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
