"""Reconcile a bound program and an immutable device with offline evidence.

A requested physical model describes the prediction. The capture device is an
independent observation: replaying a CPU benchmark against H100 never turns it
into an H100 measurement.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._utils import strict_int
from proofline.hardware.formats import _dtype_key
from proofline.host.documents import read_json
from proofline.host.ir import BoundTarget, SemanticInput, physical

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU

Report: TypeAlias = dict[str, Any]
Artifact: TypeAlias = str | Path | Report


def benchmark_observation(
    report: Report,
    subject: SemanticInput,
    target: BoundTarget,
    *,
    side: str = "baseline",
    dtype: str,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    eval_mode: bool = True,
) -> Report:
    """Replay the paired protocol first, then bind the selected timed side."""
    from proofline.experiments.measurement.device import _gpu_devices_match
    from proofline.experiments.measurement.replay_identity import semantic_differences
    from proofline.experiments.measurement.validation import validate_bench_report
    from proofline.experiments.semantic import runtime_dtype

    if side not in ("baseline", "candidate"):
        raise ValueError("side must be baseline or candidate")
    ok, tier, reason = validate_bench_report(report)
    observation: Report = {
        "side": side,
        "observed_us": None,
        "validation_tier": tier,
        "reason": reason,
        "status": "invalid",
    }
    if not ok:
        return observation
    env: Report = report["environment"]
    observation.update(backend=env["backend"], device_name=env["device_name"])
    run: Any = report.get(side)
    if not isinstance(run, dict):
        return {
            **observation,
            "status": "mismatched",
            "reason": f"missing {side} semantic identity",
        }
    actual: str = runtime_dtype(dtype)
    expected: Report = {
        "semantic_revision": subject.revision,
        "binding_revision": subject.binding_revision,
        "workload_revision": subject.workload_revision(
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
            dtype=actual,
            eval_mode=eval_mode,
        ),
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "context_len": context_len or prompt_len,
        "dtype": actual,
        "eval_mode": eval_mode,
    }
    differences: list[str] = semantic_differences(
        report, expected, side, allow_legacy=True
    )
    if differences:
        return {
            **observation,
            "status": "mismatched",
            "reason": "different " + ", ".join(differences),
        }
    observation.update(
        observed_us=report[f"{side}_us"]["median_us_raw"],
        materialization=run.get("materialization"),
        runtime_dtype=actual,
        modeled_dtype=_dtype_key(dtype),
        recorded_constraint_revision=run.get("constraint_revision"),
    )
    if not _gpu_devices_match(target.gpu.name, env["device_name"]):
        observation.update(
            status="cross_device",
            reason="capture device differs from prediction target",
        )
    elif run.get("constraint_revision") != target.revision:
        observation.update(
            status="cross_device",
            reason="prediction uses a different physical revision",
        )
    elif actual != _dtype_key(dtype):
        observation.update(
            status="surrogate_dtype",
            reason="runtime dtype differs from the modeled layout",
        )
    else:
        observation.update(status="matched")
    return observation


@dataclass(frozen=True)
class _Prediction:
    report: Report
    measure: str
    time_us: float
    canonical: Report | None = None

    def floors(self) -> tuple[float, float]:
        if self.canonical is None:
            raise ValueError(
                "A forward tensor projection is required for canonical attribution"
            )
        return self.report["T_stage_l2_recurrent_us"], self.canonical[
            "T_canonical_stage_us"
        ]

    def compare(self, scope: str, observation: Report) -> Report:
        observed: float | None = observation["observed_us"]
        gap: float | None = observed - self.time_us if observed is not None else None
        return {
            "scope": scope,
            "prediction_metric": self.measure,
            "predicted_us": self.time_us,
            **observation,
            "gap_us": gap,
            "observed_over_predicted": observed / self.time_us
            if observed is not None and self.time_us > 0
            else None,
        }


def live_input(
    model: Any, inputs: Any, target: BoundTarget, dtype: Any, *, eval_mode: bool = True
) -> SemanticInput:
    """Capture one path for all static comparisons without running a profiler."""
    from proofline.graph.semantic import graph_input

    return graph_input(
        model, inputs, gpu=target.gpu, dtype=dtype, input_requires_grad=False, eval_mode=eval_mode
    )


def selector_input(
    selector: str, input_spec: str, target: BoundTarget, dtype: str, *, eval_mode: bool = True
) -> SemanticInput:
    from proofline.graph.stage_checks import parse_dtype
    from proofline.host.models import _instantiate_model, parse_input_spec

    parse_dtype(dtype)
    inputs: Any = parse_input_spec(input_spec, default_dtype=dtype)
    _, model = _instantiate_model(selector, meta_init=True)
    return live_input(model, inputs, target, dtype, eval_mode=eval_mode)


def _predict(
    subject: SemanticInput,
    target: BoundTarget,
    workload: Report,
    *,
    canonical: bool,
    as_decoder: bool,
    eval_mode: bool,
    context_len: int | None,
) -> _Prediction:
    from proofline.host.interchange import interchange_kind

    image_kind: str | None = interchange_kind(subject)
    if image_kind or as_decoder or workload["gen_len"] or workload["quant"] is not None:
        from proofline.host.analysis import check_model

        result = check_model(
            subject,
            target.constraints,
            dtype=workload["dtype"],
            batch_size=workload["batch_size"],
            prompt_len=workload["prompt_len"],
            context_len=context_len,
            gen_len=workload["gen_len"],
            quant=workload["quant"],
            kv_dtype=workload.get("kv_dtype"),
            lm_head_dtype=workload.get("lm_head_dtype"),
            embed_dtype=workload.get("embed_dtype"),
            as_decoder=image_kind is None,
        )
        report: Report = result.payload(stages=True)
        if result.kind == "llm":
            return _Prediction(
                report,
                "prefill_plus_decode",
                report["T_prefill_us"] + 1e3 * report["T_decode_total_ms"],
            )
        if result.kind == "gguf":
            return _Prediction(
                report,
                "gguf_no_draft_floor",
                1e6 * report["TTFT_floor_s"]
                + 1e3 * workload["gen_len"] * report["TPOT_no_draft_floor_ms"],
            )
        return _Prediction(
            report,
            "T_microarch_us",
            float(
                report["T_microarch_us_raw"]
                if "T_microarch_us_raw" in report
                else report["T_microarch_us"]
            ),
        )

    return tensor_prediction(
        subject,
        target,
        dtype=workload["dtype"],
        batch_size=workload["batch_size"],
        prompt_len=workload["prompt_len"],
        context_len=context_len,
        eval_mode=eval_mode,
        canonical=canonical,
    )


def tensor_prediction(
    subject: SemanticInput,
    target: BoundTarget,
    *,
    dtype: str,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    eval_mode: bool = True,
    canonical: bool = False,
) -> _Prediction:
    """One typed stage projection for attribution, paired trials and live profiling."""
    from proofline.graph.semantic import read_dag
    from proofline.graph.stage_checks import check_dag
    from proofline.graph.trace import require_complete_report

    dag = read_dag(
        subject,
        dtype,
        batch_size=batch_size,
        prompt_len=prompt_len,
        context_len=context_len,
        training=not eval_mode,
    )
    _, report = check_dag(dag, target.gpu, dtype=dtype)
    require_complete_report(report)
    report.pop("rec", None)
    report.update(
        target.identity(subject),
        model=dag.name,
        device=target.gpu.name,
        semantic_kind="decoder" if subject.is_decoder else "tensor",
    )
    bounds: Report | None = None
    if canonical:
        from proofline.compiler.canonical_passes import evaluate_canonical_bounds

        bounds = evaluate_canonical_bounds(dag, target.gpu)
        bounds.pop("canonical_dag", None)
    return _Prediction(report, "T_stage_fwd_us", report["T_stage_fwd_us"], bounds)


def _trace_gap(
    trace: str | os.PathLike[str] | Report,
    target: BoundTarget,
    identity: Report,
    workload: Report,
    prediction: _Prediction,
    steps: int | None,
) -> Report:
    from proofline.evidence.timeline import _attribute, _read_trace

    sample, policy, meta = _read_trace(trace)
    captured: Any = meta.get("proofline", {})
    if not isinstance(captured, dict):
        raise ValueError("Expected an object for profiler proofline metadata")
    expected: Report = {**identity, **workload}
    # A profiler can record a cached token count instead of total context.
    # Check either representation against the generation model that priced it.
    if (
        "prefix_cached_tokens" in captured
        and "prefix_cached_tokens" in prediction.report
    ):
        expected["prefix_cached_tokens"] = prediction.report["prefix_cached_tokens"]
    differences: list[str] = [
        key
        for key in expected
        if key in captured and key != "dtype" and captured[key] != expected[key]
    ]
    if "dtype" in captured and _dtype_key(captured["dtype"]) != _dtype_key(
        workload["dtype"]
    ):
        differences.append("dtype")
    matched: bool = all(k in captured for k in expected)
    status: str = "matched" if matched else "user_associated"
    if differences:
        status = (
            "cross_device" if differences == ["constraint_revision"] else "mismatched"
        )
    floors: tuple[float, float] | None = None
    if prediction.canonical is not None and status in ("matched", "user_associated"):
        floors = prediction.floors()
    report, wall = _attribute(
        sample,
        policy,
        "<inline>" if isinstance(trace, dict) else trace,
        target.gpu,
        steps,
        floors,
    )
    scope: str = (
        "profiler_step_wall" if report["has_step_markers"] else "gpu_span_per_step"
    )
    observation: Report = {
        "status": status,
        "observed_us": None if status == "mismatched" else wall,
    }
    if differences:
        observation["reason"] = "different " + ", ".join(differences)
    if captured:
        report["capture_identity"] = captured
    report["evidence_comparison"] = prediction.compare(scope, observation)
    return report


def _hardware_gap(
    subject: SemanticInput,
    target: BoundTarget,
    workload: Report,
    region: str | int | None,
    artifacts: Report,
) -> Report:
    from proofline.evidence.hw_evidence import reconcile_hardware_evidence

    options: Report = {
        key: workload[key]
        for key in ("dtype", "batch_size", "prompt_len", "context_len")
    }
    mapping: Report | None = None
    if region is not None:
        from proofline.host.kernels import schedule_ir

        schedule: Report = schedule_ir(
            subject, target.constraints, region=region, **options
        )
        source: Report = schedule["region"]
        symbol: str = artifacts["target_kernel_name"] or source["name"]
        mapping = {
            "region": source,
            "symbol": symbol,
            "association": "user_declared"
            if artifacts["target_kernel_name"]
            else "name",
        }
        plan: Report = {
            "kernel_schedules": [
                {"target": symbol, "best_schedule": schedule.get("best_schedule")}
            ],
            **target.identity(subject),
        }
    else:
        from proofline.compiler.semantic import optimize_ir

        plan = optimize_ir(
            subject, target=target.constraints, depth="kernel", **options
        )
    report: Report = reconcile_hardware_evidence(plan, device=target.gpu, **artifacts)
    if mapping is not None:
        report["identity_binding"]["semantic_kernel"] = mapping
        report["workload_revision"] = schedule["workload_revision"]
    report["schedule_predictions"] = {
        key: plan[key]
        for key in ("kernel_schedules", "non_gemm_schedules")
        if key in plan
    }
    return report


def analyze_gap(
    subject: SemanticInput | Mapping[str, Any] | Path | str | None,
    target: GPU | ConstraintIR | str | None = None,
    *,
    input_spec: str | None = None,
    dtype: str | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    gen_len: int = 0,
    quant: str | None = None,
    kv_dtype: str | None = None,
    lm_head_dtype: str | None = None,
    embed_dtype: str | None = None,
    as_decoder: bool = False,
    trace: str | os.PathLike[str] | Report | None = None,
    n_steps_in_trace: int | None = None,
    inductor_code: str | Path | None = None,
    benchmark: Artifact | None = None,
    side: str = "baseline",
    eval_mode: bool = True,
    ncu_csv: Artifact | None = None,
    sass_dump: Artifact | None = None,
    inductor_cache: Artifact | None = None,
    ptxas_log: Artifact | None = None,
    target_kernel_name: str | None = None,
    region: str | int | None = None,
    launch_id: str | int | None = None,
    launch_seq: int | None = None,
    report_segment: int | None = None,
) -> Report:
    """Bind one evidence mode. Only an explicit input_spec executes a live selector.

    Without a subject, return standalone trace or hardware attribution, not a
    comparison. A path or image without input_spec is always treated as IR.
    """
    from proofline.config import effective_settings
    from proofline.hardware.constraints import ConstraintIR

    policy = effective_settings("gap")
    if dtype is None:
        dtype = policy["dtype"]
    if target is None:
        target = policy["gpu"]
    has_hardware: bool = any(
        x is not None for x in (ncu_csv, sass_dump, inductor_cache, ptxas_log)
    )
    if (
        sum(
            (
                has_hardware,
                trace is not None,
                inductor_code is not None,
                benchmark is not None,
            )
        )
        != 1
    ):
        raise ValueError(
            "Select exactly one evidence mode: trace, benchmark, inductor_code, or hardware artifacts"
        )
    if not has_hardware and any(
        x is not None
        for x in (region, target_kernel_name, launch_id, launch_seq, report_segment)
    ):
        raise ValueError(
            "Region, kernel and launch selectors require hardware artifacts"
        )
    if n_steps_in_trace is not None:
        if trace is None:
            raise ValueError("n_steps_in_trace requires a trace")
        strict_int(n_steps_in_trace, "n_steps_in_trace", min_val=1)
    if not isinstance(as_decoder, bool):
        raise ValueError("as_decoder must be a boolean")
    if not isinstance(eval_mode, bool):
        raise TypeError("eval_mode must be boolean")
    if not eval_mode and benchmark is None:
        raise ValueError("Training-mode forward replay requires a paired benchmark")
    if ncu_csv is None and any(
        x is not None for x in (launch_id, launch_seq, report_segment)
    ):
        raise ValueError("Launch selectors require ncu_csv")
    if side not in ("baseline", "candidate"):
        raise ValueError("side must be baseline or candidate")
    if side != "baseline" and benchmark is None:
        raise ValueError("side requires a paired benchmark")
    # Reject malformed requests before importing or invoking a live selector.
    batch_size = strict_int(batch_size, "batch_size", min_val=1)
    prompt_len = strict_int(prompt_len, "prompt_len", min_val=1)
    if context_len is not None:
        context_len = strict_int(context_len, "context_len", min_val=1)
    gen_len = strict_int(gen_len, "gen_len", min_val=0)
    if launch_seq is not None:
        strict_int(launch_seq, "launch_seq", min_val=0)
    if report_segment is not None:
        strict_int(report_segment, "report_segment", min_val=0)
    if benchmark is not None:
        payload = read_json(Path(benchmark)) if isinstance(benchmark, (str, Path)) else benchmark
        if not isinstance(payload, dict):
            raise ValueError("Expected a paired benchmark JSON object")
        benchmark = payload
    formats: dict[str, str] = {
        key: value
        for key, value in (
            ("kv_dtype", kv_dtype),
            ("lm_head_dtype", lm_head_dtype),
            ("embed_dtype", embed_dtype),
        )
        if value is not None
    }
    as_decoder = as_decoder or bool(formats)
    if trace is None and (gen_len or quant is not None or as_decoder):
        raise ValueError(
            "Generation observations require a profiler trace spanning the request"
        )
    hardware: Report = {
        "ncu_csv": ncu_csv, "sass_dump": sass_dump, "inductor_cache": inductor_cache,
        "ptxas_log": ptxas_log, "target_kernel_name": target_kernel_name,
        "launch_id": launch_id, "launch_seq": launch_seq, "report_segment": report_segment,
    }
    with physical(target) as bound:
        if bound.count != 1:
            raise ValueError(
                "Single-device gap attribution requires one prediction target"
            )
        if subject is None:
            if input_spec is not None or benchmark is not None or inductor_code is not None or region is not None:
                raise ValueError("Paired replay, Inductor comparison and region selection require a model")
            if context_len is not None or prompt_len != 1 or batch_size != 1 or gen_len or quant or as_decoder:
                raise ValueError("Symbolic workload and generation options require a model")
            if trace is not None:
                from proofline.evidence.timeline import attribute_from_profiler_trace

                raw_report = attribute_from_profiler_trace(
                    trace, gpu=bound.gpu, n_steps_in_trace=n_steps_in_trace
                )
            else:
                from proofline.evidence.hw_evidence import reconcile_hardware_evidence

                raw_report = reconcile_hardware_evidence(device=bound.gpu, **hardware)
            if isinstance(target, ConstraintIR):
                raw_report["constraint_revision"] = bound.revision
            return raw_report
        if input_spec is None:
            source = SemanticInput.coerce(subject)
        else:
            if not isinstance(subject, str):
                raise ValueError("Bind a semantic image using inputs, not input_spec")
            source = selector_input(subject, input_spec, bound, dtype, eval_mode=eval_mode)
        if (as_decoder or gen_len or quant is not None) and source.frontend not in (
            "gguf",
            "onnx",
        ):
            quant = _dtype_key(quant or effective_settings("check")["quant"])
        identity: Report = bound.identity(source)
        workload: Report = {
            "dtype": _dtype_key(dtype),
            "batch_size": batch_size,
            "prompt_len": prompt_len,
            "context_len": prompt_len if context_len is None else context_len,
            "gen_len": gen_len,
            "quant": quant,
            **formats,
        }
        prediction: _Prediction = _predict(
            source,
            bound,
            workload,
            canonical=trace is not None or inductor_code is not None,
            as_decoder=as_decoder,
            eval_mode=eval_mode,
            context_len=context_len,
        )
        # Generation traces share the check/solver invocation ID. For a live
        # tensor pair the protocol also binds precision and execution mode.
        revision: str | None = prediction.report.get("workload_revision")
        identity["workload_revision"] = revision or source.workload_revision(
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
            dtype=workload["dtype"],
            eval_mode=eval_mode,
        )
        result: Report
        if trace is not None:
            result = _trace_gap(
                trace, bound, identity, workload, prediction, n_steps_in_trace
            )
        elif benchmark is not None:
            observation: Report = benchmark_observation(
                benchmark,
                source,
                bound,
                side=side,
                dtype=dtype,
                batch_size=batch_size,
                prompt_len=prompt_len,
                context_len=context_len,
                eval_mode=eval_mode,
            )
            result = {
                "evidence_comparison": prediction.compare(
                    "paired_forward_median", observation
                )
            }
        elif inductor_code is not None:
            from proofline.evidence.inductor_gap import _inductor_report

            if prediction.canonical is None:
                raise ValueError(
                    "Inductor comparison requires a semantic tensor forward graph"
                )
            result = _inductor_report(
                source.name, prediction.canonical, bound.gpu, inductor_code
            )
            result["evidence_comparison"] = prediction.compare(
                "inductor_compilation",
                {"status": "static", "observed_us": None},
            )
        else:
            result = _hardware_gap(source, bound, workload, region, hardware)
        return {
            **identity,
            "workload": workload,
            "prediction": prediction.report,
            **(
                {"canonical": prediction.canonical}
                if prediction.canonical is not None
                else {}
            ),
            **result,
        }
