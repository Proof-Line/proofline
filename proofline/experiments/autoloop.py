"""Session orchestration and public entry points for the automated optimization loop."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import torch.nn as nn

from proofline._compat import publish_records
from proofline._native import autoloop as loop
from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.optimization_input import OptimizationInput
from proofline.config import use_config
from proofline.evidence.hw_evidence import reconcile_hardware_evidence
from proofline.evidence.ptx_perf import audit_ptx_performance
from proofline.experiments.measurement.device import _gpu_devices_match
from proofline.experiments.optimization.diagnosis import (
    diagnose_optimization_gap as diagnose_optimization_gap,
)
from proofline.experiments.optimization.frontier import (
    _pareto_nondominated_ids as _pareto_nondominated_ids,
)
from proofline.experiments.optimization.frontier import (
    _pareto_provably_dominated_ids as _pareto_provably_dominated_ids,
)
from proofline.experiments.optimization.history import (
    _IR_SESSION_SCHEMA_VERSION,
    _SESSION_SCHEMA_VERSION,
    read_session,
)
from proofline.experiments.optimization.memory import (
    _estimate_dag_peak_mem_mb as _estimate_dag_peak_mem_mb,
)
from proofline.experiments.optimization.memory import (
    _extract_peak_mem_mb as _extract_peak_mem_mb,
)
from proofline.experiments.optimization.memory import (
    _extract_primary_est_us as _extract_primary_est_us,
)
from proofline.experiments.optimization.policy import option
from proofline.experiments.optimization.projection import project_winner, read_incumbent
from proofline.experiments.optimization.ranking import rank_candidates
from proofline.experiments.optimization.residuals import (
    OnlineResidualCalibrator as OnlineResidualCalibrator,
)
from proofline.experiments.optimization.residuals import (
    calibrate_for_autoloop as calibrate_for_autoloop,
)
from proofline.experiments.optimization.runtime import (
    _finite_nonneg,
    _finite_pos,
    _resolve_gpu_device,
    _sanitize_json,
    _serialize_gpu_profile,
    _strict_int,
    _with_target_formats,
    as_mapping,
    evidence_source,
    validate_dtype,
)
from proofline.experiments.optimization.runtime import (
    _normalize_bound_label as _normalize_bound_label,
)
from proofline.experiments.optimization.schedules import (
    _evaluate_schedule_candidate as _evaluate_schedule_candidate,
)
from proofline.experiments.optimization.schedules import (
    _extract_schedule_ws_mb as _extract_schedule_ws_mb,
)
from proofline.experiments.optimization.semantic import (
    Invocation,
    as_subject,
    candidate_spec,
    external_pair,
    restore,
    runtime_baseline,
    snapshot,
)
from proofline.experiments.optimization.signals import (
    _has_positive_hw_defect as _has_positive_hw_defect,
)
from proofline.experiments.optimization.store import SessionStore, _with_session_formats
from proofline.experiments.optimization.workload import (
    _candidate_pattern_signature as _candidate_pattern_signature,
)
from proofline.experiments.semantic import RuntimeCall
from proofline.graph.trace import (
    IncompleteTraceError,
    report_error,
    require_complete_report,
)
from proofline.hardware.constraints import ConstraintIR, host_configuration
from proofline.hardware.devices import GPU, _dtype_key
from proofline.host.ir import SemanticInput


def _compute_module_buffer_digest(model: nn.Module) -> str | None:
    from proofline.experiments.optimization.buffers import (
        _compute_module_buffer_digest as digest,
    )

    return digest(model)


def _compute_module_code_digest(model: nn.Module) -> str:
    from proofline.experiments.optimization.identity import (
        _compute_module_code_digest as digest,
    )

    return digest(model)


def build_workload_identity(*args: Any, **kwargs: Any) -> dict[str, Any]:
    from proofline.experiments.bench import build_workload_identity as identity

    return identity(*args, **kwargs)


def optimize_module(
    model: Any, example_input: Any = None, gpu: Any = None, **options: Any,
) -> dict[str, Any]:
    from proofline.compiler.semantic import optimize_ir

    return optimize_ir(model, gpu, example_input=example_input, **options)


def _measured_median_us(report: Mapping[str, object], role: str) -> float | None:
    """Prefer raw timing and preserve an explicitly empty modern record over a legacy alias."""
    stats: object = report.get(f"{role}_us")
    if not isinstance(stats, Mapping):
        stats = report.get(role)
    if not isinstance(stats, Mapping):
        return None
    return _opt_finite_nonneg(stats.get("median_us_raw", stats.get("median_us")))


def prune_and_rank_candidates(
    baseline: nn.Module | SemanticInput | Path | Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any] | SemanticInput | Path],
    *,
    example_input: Any = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    gpu: GPU | ConstraintIR | str | Path | None = None,
    dtype: str | None = None,
    eval_mode: bool = True,
    top_k: int | None = None,
    min_expected_speedup_x: float | None = None,
    memory_budget_mb: float | None = None,
    max_regs_per_thread: int | None = None,
    reject_non_bottleneck_only: bool = True,
    prune_pareto_dominated: bool = False,
    online_calibrator: OnlineResidualCalibrator | None = None,
    failure_blacklist: Sequence[Mapping[str, Any]] | None = None,
    expected_workload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Zero-GPU millisecond pruner & ranker for module rewrites and kernel schedule candidates."""
    target: GPU = _resolve_gpu_device(gpu if gpu is not None else option("gpu", None))
    with use_config(host_configuration(target)):
        return rank_candidates(
            baseline,
            candidates,
            evaluate_schedule=_evaluate_schedule_candidate,
            invocation=Invocation(batch_size, prompt_len, context_len),
            example_input=example_input,
            gpu=target,
            dtype=dtype,
            eval_mode=eval_mode,
            top_k=top_k,
            min_expected_speedup_x=min_expected_speedup_x,
            memory_budget_mb=memory_budget_mb,
            max_regs_per_thread=max_regs_per_thread,
            reject_non_bottleneck_only=reject_non_bottleneck_only,
            prune_pareto_dominated=prune_pareto_dominated,
            online_calibrator=online_calibrator,
            failure_blacklist=failure_blacklist,
            expected_workload=expected_workload,
        )


class OptimizationSession(SessionStore):
    """Crash-safe JSON-backed optimization session for human/agent/search closed loops."""

    @classmethod
    @_with_target_formats
    def create(
        cls,
        state_path: str | Path,
        *,
        baseline_model: nn.Module | SemanticInput | Mapping[str, Any] | Path,
        example_input: Any = None,
        batch_size: int = 1,
        prompt_len: int = 1,
        context_len: int | None = None,
        gpu: GPU | ConstraintIR | str | Path | None = None,
        dtype: str | None = None,
        eval_mode: bool = True,
        memory_budget_mb: float | None = None,
        max_regs_per_thread: int | None = None,
        target_efficiency: float | None = None,
        patience_no_gain: int | None = None,
        min_expected_speedup_x: float | None = None,
        min_remaining_headroom_x: float | None = None,
        baseline_label: str = "baseline",
        baseline_source_sha256: str | None = None,
    ) -> "OptimizationSession":
        device_spec: GPU | ConstraintIR | str | Path = gpu if gpu is not None else option("gpu", None)
        dtype = option("dtype", dtype)
        target_efficiency = option("target_efficiency", target_efficiency)
        patience_no_gain = option("patience", patience_no_gain)
        min_remaining_headroom_x = option("min_headroom", min_remaining_headroom_x)
        max_regs_per_thread = option("max_regs", max_regs_per_thread)
        min_expected_speedup_x = option("session_min_speedup", min_expected_speedup_x)
        request: Invocation = Invocation(batch_size, prompt_len, context_len)
        baseline_label_s = str(baseline_label).strip() if isinstance(baseline_label, str) else ""
        if not baseline_label_s:
            raise ValueError(f"baseline_label must be a non-empty string, got {baseline_label!r}")
        baseline_label = baseline_label_s
        if isinstance(target_efficiency, bool) or not isinstance(target_efficiency, (int, float)) or not (math.isfinite(float(target_efficiency)) and 0.0 < float(target_efficiency) <= 1.0):
            raise ValueError(f"target_efficiency must be in (0, 1], got {target_efficiency!r}")
        target_efficiency = float(target_efficiency)
        validate_dtype(dtype)
        profile: GPU = _resolve_gpu_device(device_spec)
        constraints: ConstraintIR = profile.constraint_ir()
        gpu_obj: GPU = _resolve_gpu_device(constraints)
        max_regs_per_thread = _strict_int(max_regs_per_thread, "max_regs_per_thread", min_val=1, max_val=255)
        patience_no_gain = _strict_int(patience_no_gain, "patience_no_gain", min_val=1, max_val=100)
        min_sp = _finite_pos(min_expected_speedup_x, "min_expected_speedup_x")
        min_hr = _finite_pos(min_remaining_headroom_x, "min_remaining_headroom_x")
        if memory_budget_mb is not None:
            validate_budget = _finite_nonneg if eval_mode else _finite_pos
            memory_budget_mb = validate_budget(memory_budget_mb, "memory_budget_mb")

        source: OptimizationInput = OptimizationInput.bind(
            baseline_model, example_input, gpu=gpu_obj, dtype=dtype,
            eval_mode=eval_mode, include_backward=not eval_mode, label=baseline_label,
        )
        subject: SemanticInput = source.subject
        trace_error: str | None = None
        try:
            base_an = request.analysis(subject, gpu_obj, dtype, eval_mode)
            base_plan = request.plan(
                source, gpu_obj, dtype, eval_mode,
                memory_budget_mb=memory_budget_mb, max_regs_per_thread=max_regs_per_thread,
            )
            require_complete_report(base_plan)
        except IncompleteTraceError as exc:
            # One diagnostic prefix is still an identity for a measurement-only study.
            trace_error = str(exc)
            base_an, base_plan = {}, {}
        persisted: dict[str, Any] = snapshot(subject, request, dtype, eval_mode)
        interface: dict[str, Any] = base_an.get("workload_identity") or {}
        live_baseline: nn.Module | None = source.live_model
        wl_binding: dict[str, Any] = interface
        if live_baseline is not None:
            # The module protocol authenticates the actual runtime attachment,
            # separately from the semantic ABI used by detached replay.
            wl_binding = source.runtime_identity(dtype, eval_mode) or {}
            base_buf_dig: str | None = _compute_module_buffer_digest(live_baseline)
            persisted.update(
                code_digest=_compute_module_code_digest(live_baseline),
                buffer_digest=base_buf_dig, buffer_digest_meta=base_buf_dig is None,
                source_sha256=str(baseline_source_sha256) if baseline_source_sha256 else None,
                semantic_interface=interface,
            )
        init_diag = diagnose_optimization_gap(
            gpu=gpu_obj,
            dtype=dtype,
            eval_mode=eval_mode,
            opt_plan=base_plan,
            analysis=base_an,
            target_efficiency=target_efficiency,
            patience_no_gain=patience_no_gain,
            min_remaining_headroom_x=min_hr,
        )

        gpu_spec_str = str(device_spec) if isinstance(device_spec, (str, Path)) else gpu_obj.name
        base_est_us = _extract_primary_est_us(base_an, eval_mode=eval_mode)
        base_kernel_scheds = [
            {"target": ks.get("target"), "best_schedule": ks.get("best_schedule")}
            for ks in (base_plan.get("kernel_schedules") or [])
            if isinstance(ks, Mapping)
        ]
        base_mem_mb = _extract_peak_mem_mb(base_an, base_plan)
        init_diag.update(request.identity(subject, dtype, eval_mode))
        if trace_error is not None:
            init_diag["trace_error"] = trace_error
        base_bsum: dict[str, object] = dict(as_mapping(base_plan.get("bounds_summary_us")))
        state: dict[str, Any] = {
            "schema_version": _IR_SESSION_SCHEMA_VERSION if live_baseline is None else _SESSION_SCHEMA_VERSION,
            "created_at_epoch_s": round(time.time(), 3),
            "updated_at_epoch_s": round(time.time(), 3),
            "config": {
                "invocation": request.options(),
                "gpu_spec": gpu_spec_str,
                "gpu_profile": _serialize_gpu_profile(profile),
                "constraint_ir": constraints.to_dict(),
                "constraint_revision": constraints.revision(),
                "device_name": gpu_obj.name,
                "arch": gpu_obj.arch,
                "dtype": dtype,
                "eval_mode": bool(eval_mode),
                "memory_budget_mb": memory_budget_mb,
                "max_regs_per_thread": max_regs_per_thread,
                "target_efficiency": float(target_efficiency),
                "patience_no_gain": patience_no_gain,
                "min_expected_speedup_x": min_sp,
                "min_remaining_headroom_x": min_hr,
            },
            "baseline": {
                "label": str(baseline_label),
                "trace_error": trace_error,
                "trace_assumptions": base_an.get("trace_assumptions", {}),
                "est_latency_us": base_est_us,
                "T_stage_fwd_us": _opt_finite_nonneg(base_an.get("T_stage_fwd_us")),
                "T_stage_train_us": _opt_finite_nonneg(base_an.get("T_stage_train_us")),
                "T_eager_us": _opt_finite_nonneg(base_an.get("T_eager_us")),
                "T_eager_train_us": (
                    _opt_finite_nonneg(base_an.get("T_eager_train_us"))
                    or _opt_finite_nonneg(base_bsum.get("T_eager_train_us"))
                ),
                "T_abs_floor_fwd_us": (
                    _opt_finite_nonneg(base_an.get("T_abs_floor_fwd_us"))
                    or _opt_finite_nonneg(base_bsum.get("T_abs_floor_fwd_us"))
                    or (_opt_finite_nonneg(base_bsum.get("T_abs_floor_us")) if eval_mode else None)
                    or (_opt_finite_nonneg(base_bsum.get("abs_floor_us")) if eval_mode else None)
                ),
                "T_abs_floor_us": (
                    _opt_finite_nonneg(base_an.get("T_abs_floor_us"))
                    or _opt_finite_nonneg(base_bsum.get("T_abs_floor_us"))
                ),
                "W_GFLOP": _opt_finite_nonneg(base_an.get("W_GFLOP")),
                "Q_MB": _opt_finite_nonneg(base_an.get("Q_MB")),
                "n_ops": _opt_finite_nonneg(base_an.get("n_ops")),
                "bound": _normalize_bound_label(base_an.get("binding") or base_an.get("bound")),
                "est_mem_mb": base_mem_mb,
                "peak_mem_MB": base_mem_mb,
                "measured_median_us": None,
                "bounds_summary_us": _sanitize_json(base_bsum),
                "layout_analysis": _sanitize_json(base_plan.get("layout_analysis") or {}),
                "counterfactual_plans": _sanitize_json(base_plan.get("counterfactual_plans") or []),
                "kernel_schedules": _sanitize_json(base_kernel_scheds),
                "workload_identity": _sanitize_json(wl_binding),
                **persisted,
            },
            "best_candidate": {
                **request.identity(subject, dtype, eval_mode),
                "constraint_revision": constraints.revision(),
                "id": str(baseline_label),
                "is_baseline": True,
                "speedup_vs_baseline_x": 1.0,
                "speedup_vs_baseline_x_raw": 1.0,
                "speedup_ci95_x": [1.0, 1.0],
                "speedup_ci95_x_raw": [1.0, 1.0],
                "measured_median_us": None,
                "evidence_tier": "BASELINE",
                "analysis": None,
                "opt_plan": None,
            },
            "calibrator": OnlineResidualCalibrator().to_dict(),
            "failure_blacklist": [],
            "pruning_totals": {
                "batches_run": 0,
                "total_candidates_seen": 0,
                "total_pruned": 0,
                "total_kept": 0,
            },
            "history": [],
            "latest_diagnosis": _sanitize_json(init_diag),
        }
        sess = cls(state_path, state, gpu_obj)
        sess._save()
        return sess

    @classmethod
    def load(cls, state_path: str | Path) -> "OptimizationSession":
        return cls(*read_session(state_path))

    @property
    def semantic_baseline(self) -> SemanticInput | None:
        if "semantic_ir" in self.state["baseline"]:
            return restore(self.state["baseline"])
        return None

    def _checked_subject(self, supplied: object) -> SemanticInput | None:
        baseline: SemanticInput | None = self.semantic_baseline
        if baseline is not None and supplied is not None:
            other: SemanticInput | None = as_subject(supplied)
            if other is None and "code_digest" in self.state["baseline"]:
                return baseline
            if other is None or other.revision != baseline.revision or other.binding_revision != baseline.binding_revision:
                raise ValueError("Supplied Semantic IR conflicts with persisted session baseline")
        return baseline

    def diagnose(
        self,
        *,
        measured_latency_us: float | None = None,
        ptx_source: str | Path | None = None,
        ptxas_log: str | Path | None = None,
        ncu_csv: str | Path | Mapping[str, Any] | None = None,
        sass_dump: str | Path | Mapping[str, Any] | None = None,
        inductor_cache: str | Path | Mapping[str, Any] | None = None,
        inductor_code: str | Path | None = None,
        gpu_override: GPU | ConstraintIR | str | Path | None = None,
    ) -> dict[str, Any]:
        eff_gpu: GPU = self._gpu(gpu_override)
        cfg = self.state["config"]
        base = self.state["baseline"]
        best = self.state["best_candidate"]
        is_promoted_best = not bool(
            best.get("is_baseline")
            if "is_baseline" in best
            else (best.get("evidence_tier") == "BASELINE" or best.get("id") == base.get("label"))
        )
        using_promoted_cand = False
        best_meas_raw = best.get("measured_median_us_raw") if best.get("measured_median_us_raw") is not None else best.get("measured_median_us")
        base_meas_raw = base.get("measured_median_us_raw") if base.get("measured_median_us_raw") is not None else base.get("measured_median_us")
        if measured_latency_us is not None:
            eff_meas = _finite_pos(measured_latency_us, "measured_latency_us")
            using_promoted_cand = bool(best_meas_raw is not None and is_promoted_best)
        elif best_meas_raw is not None:
            eff_meas = best_meas_raw
            using_promoted_cand = bool(is_promoted_best)
        else:
            eff_meas = base_meas_raw

        if using_promoted_cand:
            analysis: object = best.get("analysis")
            active_an = analysis if isinstance(analysis, Mapping) else None
            cand_opt: object = best.get("opt_plan")
            opt_stub = (
                dict(cand_opt)
                if isinstance(cand_opt, Mapping)
                else {"layout_analysis": {}, "counterfactual_plans": [], "kernel_schedules": []}
            )
        else:
            active_an = None if report_error(base) else base
            opt_stub = {
                "bounds_summary_us": base.get("bounds_summary_us") or {},
                "layout_analysis": base.get("layout_analysis") or {},
                "counterfactual_plans": base.get("counterfactual_plans") or [],
                "kernel_schedules": base.get("kernel_schedules") or [],
            }
        diag = diagnose_optimization_gap(
            gpu=eff_gpu,
            dtype=str(cfg["dtype"]),
            eval_mode=bool(cfg["eval_mode"]),
            opt_plan=opt_stub,
            analysis=active_an,
            measured_latency_us=float(eff_meas) if eff_meas is not None else None,
            ptx_source=ptx_source,
            ptxas_log=ptxas_log,
            ncu_csv=ncu_csv,
            sass_dump=sass_dump,
            inductor_cache=inductor_cache,
            inductor_code=inductor_code,
            history=self.state.get("history") or [],
            target_efficiency=float(cfg["target_efficiency"]),
            patience_no_gain=int(cfg["patience_no_gain"]),
            min_remaining_headroom_x=float(cfg["min_remaining_headroom_x"]),
        )
        if not using_promoted_cand and report_error(base):
            diag["trace_error"] = report_error(base)
        active = best if using_promoted_cand else base
        if active.get("semantic_revision"):
            diag["semantic_revision"] = active["semantic_revision"]
            diag["binding_revision"] = active["binding_revision"]
            if "workload_revision" in active:
                diag["workload_revision"] = active["workload_revision"]
        self.state["latest_diagnosis"] = _sanitize_json(diag)
        self._save()
        return copy.deepcopy(diag)

    def prune(
        self,
        candidates: Sequence[Mapping[str, Any] | SemanticInput | Path],
        *,
        example_input: Any = None,
        top_k: int | None = None,
        min_expected_speedup_x: float | None = None,
        prune_pareto_dominated: bool = False,
        gpu_override: GPU | ConstraintIR | str | Path | None = None,
        baseline_model: nn.Module | SemanticInput | Path | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = self.state["config"]
        base_gpu = self._gpu(None)
        eff_gpu = self._gpu(gpu_override, allow_retarget=True)
        base_target: nn.Module | SemanticInput | Mapping[str, Any] = self.state["baseline"]
        if eff_gpu is not base_gpu or baseline_model is not None:
            subject: SemanticInput | None = self._checked_subject(baseline_model)
            if baseline_model is not None and not isinstance(baseline_model, (SemanticInput, Path, Mapping)):
                from proofline.experiments.optimization.baseline import verify_baseline

                with use_config(host_configuration(base_gpu)):
                    verify_baseline(
                        self.state["baseline"], cfg, baseline_model, example_input, measuring=False
                    )
                if subject is None:
                    # Profile-only checkpoints predate the retained observation.
                    base_target = baseline_model
            elif subject is None:
                raise ValueError(
                    "gpu_override differs from persisted session GPU; pass baseline_model and example_input "
                    "so the baseline and candidates are evaluated on the same device"
                )
            if eff_gpu is not base_gpu and subject is not None:
                base_target = subject
        use_calibrator = self._calibrator() if eff_gpu is base_gpu else None
        res = prune_and_rank_candidates(
            base_target,
            candidates,
            example_input=example_input,
            gpu=eff_gpu,
            dtype=str(cfg["dtype"]) if eff_gpu is base_gpu else base_gpu.constraint_ir().canonical_format(str(cfg["dtype"])),
            eval_mode=bool(cfg["eval_mode"]),
            top_k=top_k,
            min_expected_speedup_x=(
                float(min_expected_speedup_x)
                if min_expected_speedup_x is not None
                else float(cfg["min_expected_speedup_x"])
            ),
            memory_budget_mb=cfg.get("memory_budget_mb"),
            max_regs_per_thread=int(cfg["max_regs_per_thread"]),
            prune_pareto_dominated=prune_pareto_dominated,
            online_calibrator=use_calibrator,
            failure_blacklist=self.state.get("failure_blacklist") or [],
            expected_workload=self.state["baseline"].get("workload_identity"),
            **cfg.get("invocation", {}),
        )
        pt = self.state["pruning_totals"]
        pt["batches_run"] = int(pt.get("batches_run", 0)) + 1
        pt["total_candidates_seen"] = int(pt.get("total_candidates_seen", 0)) + int(res["pruning_summary"]["total_candidates"])
        pt["total_pruned"] = int(pt.get("total_pruned", 0)) + int(res["pruning_summary"]["pruned_count"])
        pt["total_kept"] = int(pt.get("total_kept", 0)) + int(res["pruning_summary"]["kept_count"])
        self._save()
        return res

    def _add_blacklist_entry(
        self,
        pattern_sig: str,
        reason: str,
        candidate_id: str,
        tags: Sequence[str],
        *,
        match_by_tags: bool = False,
        match_by_id: bool = False,
        dtype: str | None = None,
    ) -> None:
        bl = self.state.setdefault("failure_blacklist", [])
        norm_tags = sorted({str(t).strip().lower() for t in tags if str(t).strip()})
        norm_dt = _dtype_key(dtype) if (isinstance(dtype, str) and dtype.strip()) else None
        eff_match_tags = bool(match_by_tags and bool(norm_tags))
        eff_match_id = bool(match_by_id and bool(str(candidate_id).strip()))
        if any(
            isinstance(x, dict)
            and x.get("pattern_sig") == pattern_sig
            and x.get("dtype") == norm_dt
            and bool(x.get("match_by_id", False)) == eff_match_id
            and (not eff_match_id or str(x.get("candidate_id") or "") == str(candidate_id))
            and bool(x.get("match_by_tags", False)) == eff_match_tags
            and (
                not eff_match_tags
                or sorted({str(t).strip().lower() for t in (x.get("tags") or []) if str(t).strip()}) == norm_tags
            )
            for x in bl
        ):
            return
        bl.append(
            {
                "pattern_sig": pattern_sig,
                "reason": reason,
                "candidate_id": candidate_id,
                "dtype": norm_dt,
                "tags": list(tags),
                "match_by_tags": eff_match_tags,
                "match_by_id": eff_match_id,
            }
        )

    def _record_verified_bench(
        self,
        *,
        candidate_id: str,
        bench_rep: Mapping[str, Any],
        cand_est_us: float | None,
        cand_bound: str,
        pattern_sig: str,
        tags: Sequence[str],
        notes: str,
        require_workload_binding: bool | None = None,
        expected_device_override: GPU | ConstraintIR | str | Path | None = None,
        diag_evidence: Mapping[str, Any] | None = None,
        cand_analysis: Mapping[str, Any] | None = None,
        cand_opt_plan: Mapping[str, Any] | None = None,
        hw_evidence_summary: Mapping[str, Any] | None = None,
        error_localization_summary: Mapping[str, Any] | None = None,
        runtime_workload: Mapping[str, Any] | None = None,
        evidence: Mapping[str, Any] | None = None,
        notes_explicit: bool = False,
    ) -> dict[str, Any]:
        from proofline.experiments.measurement.validation import validate_bench_report

        rep_fp: str | None = None
        if require_workload_binding:
            rep_payload: str = json.dumps(
                {
                    "candidate_id": candidate_id,
                    "bench_report": _sanitize_json(dict(bench_rep)),
                },
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            rep_fp = hashlib.sha256(rep_payload.encode("utf-8")).hexdigest()
            for existing in self.state.get("history") or []:
                if isinstance(existing, dict) and existing.get("report_fingerprint") == rep_fp:
                    if notes_explicit and existing.get("notes") != notes:
                        existing["notes"] = notes
                        self._save()
                    cal_existing: OnlineResidualCalibrator = self._calibrator()
                    diag_existing: dict[str, Any] = (
                        copy.deepcopy(self.state["latest_diagnosis"])
                        if isinstance(self.state.get("latest_diagnosis"), Mapping)
                        else self.diagnose(gpu_override=expected_device_override)
                    )
                    return {
                        "record": copy.deepcopy(existing),
                        "replayed": True,
                        "best_candidate": copy.deepcopy(self.state["best_candidate"]),
                        "calibrator": copy.deepcopy(cal_existing.fit_parameters()),
                        "stopping_decision": copy.deepcopy(diag_existing["stopping_decision"]),
                        "next_actions": copy.deepcopy((diag_existing.get("next_actions") or [])[:3]),
                    }

        cfg = self.state["config"]
        baseline: dict[str, Any] = self.state["baseline"]
        semantic: bool = "semantic_ir" in baseline
        paired_ir: bool = semantic and "code_digest" not in baseline
        provenance: dict[str, Any] = dict(evidence or {})
        if paired_ir and require_workload_binding:
            runtime_workload = runtime_baseline(as_mapping(bench_rep.get("workload_identity")))
        base_wl: Mapping[str, object] = as_mapping(
            baseline.get("runtime_workload") or runtime_workload or baseline.get("workload_identity")
        )
        gpu_target: GPU = self._gpu(expected_device_override)
        dev_name_cfg = str(gpu_target.name or "")
        wl_valid: bool = all(
            isinstance(base_wl.get(k), str) and bool(str(base_wl.get(k)).strip())
            for k in ("input_shape_digest", "input_layout_digest", "baseline_class")
        )
        is_cpu_session = self._is_cpu_profile(gpu_target, cfg)
        exp_dev = None if is_cpu_session else dev_name_cfg
        if not wl_valid:
            val_ok, val_tier, val_reason = False, "UNMEASURED", "missing_session_workload_identity"
        else:
            val_ok, val_tier, val_reason = validate_bench_report(
                bench_rep,
                expected_device=exp_dev,
                expected_dtype=_dtype_key(cfg["dtype"]),
                expected_workload=dict(base_wl),
                require_workload_binding=True,
            )
        if val_ok and paired_ir and require_workload_binding:
            try:
                provenance = external_pair(bench_rep, baseline, cfg)
                # Reuse the pre-flight estimate only for the exact planned rewrite.
                offer: Any = self.state.get("planned", {}).get(candidate_id)
                if offer is not None:
                    if offer["workload_revision"] != provenance["workload_revision"]:
                        raise ValueError("different planned candidate workload_revision")
                    cand_analysis = offer.get("analysis")
                    cand_opt_plan = offer.get("opt_plan")
                    if cand_est_us is None:
                        cand_est_us = offer["est_latency_us"]
                    if cand_bound == "unknown":
                        cand_bound = offer["bound"]
                    pattern_sig = offer["pattern_sig"]
            except ValueError as exc:
                val_ok, val_tier, val_reason = False, "UNMATCHED_WORKLOAD", str(exc)
        # In a semantic session the revision identifies each side, while
        # candidate_id is the local experiment name (a rewrite can keep its label).
        if val_ok and require_workload_binding and not paired_ir:
            rep_cand_lbl = str(bench_rep.get("label_candidate") or "").strip()
            if not rep_cand_lbl or rep_cand_lbl != candidate_id:
                val_ok = False
                val_tier = "UNMEASURED"
                val_reason = f"external_candidate_label_mismatch:{rep_cand_lbl!r}!={candidate_id!r}"
            else:
                sess_base_lbl = str(self.state["baseline"].get("label") or "").strip()
                rep_base_lbl = str(bench_rep.get("label_baseline") or "").strip()
                if (not sess_base_lbl) or (not rep_base_lbl) or (rep_base_lbl != sess_base_lbl):
                    val_ok = False
                    val_tier = "UNMEASURED"
                    val_reason = f"external_baseline_label_mismatch:{rep_base_lbl!r}!={sess_base_lbl!r}"
        if val_ok and is_cpu_session:
            rep_env: Mapping[str, object] = as_mapping(bench_rep.get("environment"))
            rep_bk = str(rep_env.get("backend") or "").strip().lower()
            rep_dev = str(rep_env.get("device_name") or "").strip().lower()
            if rep_bk != "cpu":
                val_ok = False
                val_tier = "UNMEASURED"
                val_reason = f"cpu_session_rejects_non_cpu_backend:{rep_bk or 'unknown'}"
            elif rep_dev and rep_dev != "cpu" and dev_name_cfg.lower() not in rep_dev and rep_dev not in dev_name_cfg.lower():
                val_ok = False
                val_tier = "UNMEASURED"
                val_reason = f"cpu_session_device_mismatch:{rep_dev}!={dev_name_cfg}"
        pc: Mapping[str, object] = as_mapping(bench_rep.get("paired_comparison"))
        parity: Mapping[str, object] = as_mapping(bench_rep.get("parity"))
        base_med_us: float | None = _measured_median_us(bench_rep, "baseline")
        cand_med_us: float | None = _measured_median_us(bench_rep, "candidate")
        sp_med = _opt_finite_nonneg(pc.get("speedup_median_x_raw", pc.get("speedup_median_x")))
        interval: object = pc.get("speedup_ci95_x_raw")
        if not (isinstance(interval, list) and len(interval) == 2):
            interval = pc.get("speedup_ci95_x")
        sp_ci: list[object] | None = list(interval) if isinstance(interval, list) else None
        timing_valid = bool(pc.get("timing_valid") is True)
        stat_dist = bool(pc.get("statistically_distinguishable") is True)
        perf_verdict = str(bench_rep.get("performance_verdict") or "").strip().upper()
        speedup_valid = (
            bench_rep.get("speedup_valid") is not False
            and perf_verdict != "CONFLICTING_METRICS"
        )
        parity_checked = bool(parity.get("checked") is True)
        parity_passed: bool | None = bool(parity.get("passed") is True) if parity_checked else None
        dyn_ver: Mapping[str, object] = as_mapping(bench_rep.get("dynamic_verification"))
        if dyn_ver and dyn_ver.get("passed") is False:
            parity_passed = False

        incumbent, best_ci = read_incumbent(self.state)
        numeric_ci: tuple[float, float] | None = (
            (float(sp_ci[0]), float(sp_ci[1]))
            if sp_ci and len(sp_ci) == 2 and isinstance(sp_ci[0], (int, float)) and isinstance(sp_ci[1], (int, float))
            else None
        )
        pair: loop.Measurement = loop.Measurement(
            bench_rep.get("ok") is True and val_ok and timing_valid,
            bool(require_workload_binding), parity_passed, stat_dist,
            base_med_us, cand_med_us, sp_med, numeric_ci,
            speedup_valid=speedup_valid,
        )
        decision: loop.Judgment = loop.adjudicate(incumbent, pair)
        eff_sp_med: float | None = decision.speedup
        eff_sp_ci_raw: tuple[float, float] | None = decision.interval
        eff_sp_ci: list[object] | None = (
            [round(v, 4) for v in eff_sp_ci_raw] if eff_sp_ci_raw is not None else sp_ci
        )
        cal: OnlineResidualCalibrator = self._calibrator()
        # bench.v2 times forward even when train-mode layers are enabled.
        # Keep the actual sample, but never fit a backward-inclusive estimate
        # to a forward sample or rank a training winner by that ratio.
        phase: object = as_mapping(bench_rep.get("workload_identity")).get("phase_scope")
        forward_only: bool = semantic and not cfg["eval_mode"] and phase == "fwd"
        if semantic:
            provenance.update(
                modeled_phase="fwd" if cfg["eval_mode"] else "train_fwd_bwd",
                measured_phase=phase,
                baseline_measured_us=base_med_us,
            )
        if decision.pin_baseline and semantic and runtime_workload:
            baseline.setdefault("runtime_workload", runtime_baseline(runtime_workload))
        if decision.pin_baseline and not forward_only and base_med_us is not None:
            self.state["baseline"]["measured_median_us"] = round(base_med_us, 4)
            self.state["baseline"]["measured_median_us_raw"] = float(base_med_us)
            base_est_us = _opt_finite_nonneg(self.state["baseline"].get("est_latency_us"))
            if base_est_us is not None and base_est_us > 0.0 and base_med_us > 0.0:
                cal.add_sample(
                    predicted_us=base_est_us,
                    measured_us=base_med_us,
                    candidate_id=str(self.state["baseline"]["label"]),
                    bound=str(self.state["baseline"].get("bound") or "unknown"),
                )

        if decision.verdict == loop.Verdict.INVALID:
            status = "INVALID_MEASUREMENT"
            detail = f"Benchmark invalid or unverified (ok={bench_rep.get('ok')}, valid={val_ok}, reason={val_reason}, timing_valid={timing_valid})"
        elif decision.verdict == loop.Verdict.MISSING_PARITY:
            status = "INVALID_MEASUREMENT"
            detail = "External benchmark ingestion requires parity.checked=True"
        elif decision.verdict == loop.Verdict.PARITY_FAILURE:
            status = "REJECTED_PARITY_FAILED"
            detail = f"Candidate failed numerical/side-effect parity ({parity.get('reason') or val_tier})"
            if pattern_sig:
                norm_tags_bl = [str(t).strip() for t in tags if str(t).strip()]
                self._add_blacklist_entry(
                    pattern_sig,
                    "parity_failed",
                    candidate_id,
                    tags,
                    match_by_tags=bool(require_workload_binding and bool(norm_tags_bl)),
                    match_by_id=bool(require_workload_binding and not norm_tags_bl),
                    dtype=str(cfg.get("dtype") or ""),
                )
        elif decision.verdict == loop.Verdict.UNCHECKED:
            status = "ACCEPTED_PARITY_UNCHECKED"
            detail = (
                f"Measured {eff_sp_med:.3f}x vs baseline (95% CI={eff_sp_ci}) with parity check skipped; "
                "candidate is NOT eligible for best-candidate promotion or calibrator updates without parity verification"
                if eff_sp_med is not None
                else "Timing recorded with parity check skipped; not eligible for promotion or calibrator updates"
            )
        elif forward_only:
            status = "MEASURED_FORWARD_ONLY"
            detail = "Recorded paired forward timing; promotion and calibration require a complete training step."
        else:
            if cand_est_us is not None and cand_est_us > 0.0 and cand_med_us is not None and cand_med_us > 0.0:
                cal.add_sample(
                    predicted_us=cand_est_us,
                    measured_us=cand_med_us,
                    candidate_id=candidate_id,
                    bound=cand_bound,
                )
            if decision.verdict == loop.Verdict.PROMOTE:
                assert eff_sp_med is not None
                status = "PROMOTED_NEW_BEST"
                detail = f"New best candidate: {eff_sp_med:.3f}x vs baseline (95% CI={eff_sp_ci}, tier={val_tier})"
                saved_an, saved_opt = project_winner(
                    cand_analysis, cand_opt_plan, cand_est_us, cand_bound,
                    eval_mode=bool(cfg["eval_mode"]),
                )
                self.state["best_candidate"] = {
                    "id": candidate_id,
                    "is_baseline": False,
                    **provenance,
                    "speedup_vs_baseline_x": round(eff_sp_med, 4),
                    "speedup_vs_baseline_x_raw": float(eff_sp_med),
                    "speedup_ci95_x": list(eff_sp_ci) if eff_sp_ci is not None else None,
                    "speedup_ci95_x_raw": list(eff_sp_ci_raw) if eff_sp_ci_raw is not None else None,
                    "measured_median_us": round(cand_med_us, 4) if cand_med_us is not None else None,
                    "measured_median_us_raw": float(cand_med_us) if cand_med_us is not None else None,
                    "evidence_tier": val_tier,
                    "analysis": _sanitize_json(saved_an) if saved_an is not None else None,
                    "opt_plan": saved_opt,
                }
            else:
                status = "ACCEPTED_NO_SIGNIFICANT_GAIN"
                if not speedup_valid:
                    verdict_note = f" (performance_verdict={perf_verdict})" if perf_verdict else ""
                    detail = (
                        f"Measured {eff_sp_med:.3f}x vs session baseline (95% CI={eff_sp_ci}) "
                        f"was not promoted because speedup_valid=False{verdict_note}"
                        if eff_sp_med is not None
                        else f"Measurement was not promoted because speedup_valid=False{verdict_note}"
                    )
                else:
                    detail = (
                        f"Measured {eff_sp_med:.3f}x vs session baseline (95% CI={eff_sp_ci}, distinguishable={stat_dist}) "
                        f"did not significantly beat current best {incumbent.speedup:.3f}x (CI95={best_ci})"
                        if eff_sp_med is not None
                        else "No measurable speedup over current best"
                    )

        self.state["calibrator"] = cal.to_dict()
        rec = {
            "iteration": len(self.state["history"]) + 1,
            "candidate_id": candidate_id,
            **provenance,
            "status": status,
            "detail": detail,
            "pattern_sig": pattern_sig,
            "tags": list(tags),
            "notes": notes,
            "est_latency_us": round(cand_est_us, 4) if cand_est_us is not None else None,
            "measured_median_us": round(cand_med_us, 4) if cand_med_us is not None else None,
            "speedup_vs_baseline_x": round(eff_sp_med, 4) if eff_sp_med is not None else None,
            "speedup_ci95_x": list(eff_sp_ci) if eff_sp_ci is not None else None,
            "statistically_distinguishable": stat_dist,
            "speedup_valid": speedup_valid,
            "parity_passed": parity_passed,
            "timing_valid": timing_valid,
            "evidence_tier": val_tier,
            **({"report_fingerprint": rep_fp} if rep_fp is not None else {}),
            "hardware_evidence": _sanitize_json(dict(hw_evidence_summary)) if hw_evidence_summary else None,
            "error_localization": _sanitize_json(dict(error_localization_summary)) if error_localization_summary else None,
        }
        self.state["history"].append(rec)
        ev_kw = dict(diag_evidence) if isinstance(diag_evidence, Mapping) else {}
        has_diag_ev = any(v is not None for v in ev_kw.values())
        cand_diag: dict[str, Any] | None = None
        if status == "PROMOTED_NEW_BEST":
            diag = self.diagnose(gpu_override=expected_device_override, **ev_kw)
        else:
            diag = self.diagnose(gpu_override=expected_device_override)
            if has_diag_ev:
                cand_an_for_diag: Mapping[str, Any] | None = cand_analysis if isinstance(cand_analysis, Mapping) else None
                if cand_an_for_diag is None and cand_est_us is not None and cand_est_us > 0.0:
                    cand_an_for_diag = {
                        ("T_stage_fwd_us" if bool(cfg["eval_mode"]) else "T_stage_train_us"): cand_est_us,
                        "bound": cand_bound,
                    }
                meas_trusted_for_diag: bool = decision.trusted and not forward_only and cand_med_us is not None and cand_med_us > 0.0
                cand_diag = diagnose_optimization_gap(
                    gpu=self._gpu(expected_device_override),
                    dtype=str(cfg["dtype"]),
                    eval_mode=bool(cfg["eval_mode"]),
                    opt_plan=cand_opt_plan if isinstance(cand_opt_plan, Mapping) else None,
                    analysis=cand_an_for_diag,
                    measured_latency_us=cand_med_us if meas_trusted_for_diag else None,
                    history=self.state.get("history") or [],
                    target_efficiency=float(cfg["target_efficiency"]),
                    patience_no_gain=int(cfg["patience_no_gain"]),
                    min_remaining_headroom_x=float(cfg["min_remaining_headroom_x"]),
                    **ev_kw,
                )
                cand_diag["candidate_status"] = status
                cand_diag["measurement_valid"] = meas_trusted_for_diag
        out_res = {
            "record": copy.deepcopy(rec),
            "best_candidate": copy.deepcopy(self.state["best_candidate"]),
            "calibrator": copy.deepcopy(cal.fit_parameters()),
            "stopping_decision": copy.deepcopy(diag["stopping_decision"]),
            "next_actions": copy.deepcopy(diag["next_actions"][:3]),
        }
        if cand_diag is not None:
            out_res["candidate_diagnosis"] = _sanitize_json(cand_diag)
        if error_localization_summary:
            out_res["error_localization"] = _sanitize_json(dict(error_localization_summary))
        return out_res

    @staticmethod
    def _is_cpu_profile(gpu_obj: GPU, cfg: Mapping[str, Any] | None = None) -> bool:
        vendor_l = str(gpu_obj.vendor or "").strip().lower()
        arch_l = str(gpu_obj.arch or "").strip().lower()
        name_l = str(gpu_obj.name or "").strip().lower()
        cfg_dev_l = str((cfg or {}).get("device_name") or "").strip().lower()
        return bool(
            vendor_l == "cpu"
            or "cpu" in arch_l
            or "cpu" in name_l
            or "cpu" in cfg_dev_l
            or (arch_l == "generic" and vendor_l in ("", "generic", "cpu"))
        )

    def _benchmark_backend(
        self, base_gpu: GPU, cfg: Mapping[str, Any], backend: str | None,
    ) -> str | None:
        is_cpu_sess = self._is_cpu_profile(base_gpu, cfg)
        eff_backend = backend
        if is_cpu_sess:
            if eff_backend is None:
                eff_backend = "cpu"
            elif str(eff_backend).strip().lower() != "cpu":
                raise ValueError(
                    f"CPU session ({base_gpu.name}) cannot execute benchmark on non-CPU backend={eff_backend!r}"
                )
        else:
            import torch

            if eff_backend is not None and str(eff_backend).strip().lower() == "cpu":
                raise ValueError(
                    f"GPU session ({base_gpu.name}) cannot execute benchmark on CPU backend={eff_backend!r}"
                )
            if eff_backend is None:
                if torch.cuda.is_available():
                    eff_backend = "cuda"
                elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                    eff_backend = "mps"
                else:
                    raise ValueError(
                        f"GPU session ({base_gpu.name}) requires a matching GPU backend, but no CUDA/MPS accelerator is available"
                    )
            if str(eff_backend).strip().lower().startswith("cuda"):
                if not torch.cuda.is_available():
                    raise ValueError(
                        f"GPU session ({base_gpu.name}) requested backend={eff_backend!r}, but CUDA is unavailable"
                    )
                bk_s = str(eff_backend).strip().lower()
                dev_i = int(bk_s.split(":", 1)[1]) if ":" in bk_s else torch.cuda.current_device()
                act_dev_name = torch.cuda.get_device_name(dev_i)
                if not _gpu_devices_match(base_gpu.name, act_dev_name):
                    raise ValueError(
                        f"Active CUDA device {act_dev_name!r} does not match persisted session GPU {base_gpu.name!r}"
                    )
        return eff_backend

    @_with_session_formats
    def evaluate_candidate(
        self,
        candidate_id: str,
        candidate_model: nn.Module | SemanticInput | Path | Mapping[str, Any],
        *,
        baseline_model: nn.Module | SemanticInput | Path | Mapping[str, Any] | None = None,
        example_input: Any = None,
        plan_only: bool = False,
        project_root: str | Path | None = None,
        candidate_root: str | Path | None = None,
        factory: str | None = None,
        candidate_factory: str | None = None,
        backend: str | None = None,
        warmup: int | None = None,
        iters: int | None = None,
        flush_l2: bool = True,
        allow_shared_gpu: bool = False,
        allow_unisolated_module: bool = False,
        check_parity: bool = True,
        rtol: float | None = None,
        atol: float | None = None,
        seed: int | None = None,
        ptx_source: str | Path | None = None,
        ptxas_log: str | Path | None = None,
        ncu_csv: str | Path | Mapping[str, Any] | None = None,
        sass_dump: str | Path | Mapping[str, Any] | None = None,
        inductor_cache: str | Path | Mapping[str, Any] | None = None,
        notes: str | None = None,
        tags: Sequence[str] = (),
        force_skip_prune: bool = False,
        gpu_override: GPU | ConstraintIR | str | Path | None = None,
        baseline_source_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Full closed-loop step: zero-GPU prune -> optional HW audit -> isolated paired bench -> update state."""
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        warmup = option("warmup", warmup)
        iters = option("iters", iters)
        seed = option("seed", seed)
        notes = option("notes", notes)
        cid = candidate_id.strip()
        base_gpu: GPU = self._gpu(gpu_override)
        cfg = self.state["config"]
        subject: SemanticInput | None = self._checked_subject(baseline_model)
        request: Invocation = Invocation(**cfg.get("invocation", {}))
        baseline: dict[str, Any] = self.state["baseline"]
        reference: RuntimeCall | SemanticInput
        eff_backend: str | None = None
        if isinstance(candidate_model, (SemanticInput, Path, Mapping)):
            if subject is None:
                raise ValueError("A module session requires live baseline and candidate modules")
            if "code_digest" in baseline and not plan_only:
                raise ValueError("A live benchmark requires the original baseline and candidate modules")
            trial = as_subject(candidate_spec(candidate_model, baseline=subject).get("model"))
            if trial is None:
                raise ValueError("A semantic session requires a Semantic IR candidate")
            reference = subject
            source = OptimizationInput(trial)
        else:
            from proofline.experiments.optimization.baseline import verify_baseline

            if "code_digest" not in baseline:
                raise ValueError("A semantic session requires a Semantic IR candidate")
            if baseline_model is None or example_input is None:
                raise ValueError("A module session requires baseline_model and example_input")
            if isinstance(baseline_model, (SemanticInput, Path, Mapping)):
                raise ValueError("A module session requires live baseline and candidate modules")
            verify_baseline(baseline, cfg, baseline_model, example_input, measuring=not plan_only)
            base_src_sha = self.state["baseline"].get("source_sha256")
            if isinstance(base_src_sha, str) and base_src_sha.strip():
                if not (isinstance(baseline_source_sha256, str) and baseline_source_sha256.strip()):
                    raise ValueError(
                        "Session baseline requires baseline_source_sha256 authentication, but none was supplied"
                    )
                if str(baseline_source_sha256).strip() != base_src_sha.strip():
                    raise ValueError(
                        "Supplied baseline source file conflicts with persisted session baseline (source_sha256 mismatch)"
                    )
            if not plan_only:
                eff_backend = self._benchmark_backend(base_gpu, cfg, backend)
            if subject is None:
                subject = OptimizationInput.bind(
                    baseline_model, example_input, gpu=base_gpu, dtype=cfg["dtype"],
                    eval_mode=cfg["eval_mode"], include_backward=not cfg["eval_mode"],
                ).subject
            reference = RuntimeCall.live(baseline_model, example_input, baseline["label"], subject=subject)
            source = OptimizationInput.bind(
                candidate_model, example_input, gpu=base_gpu, dtype=cfg["dtype"],
                eval_mode=cfg["eval_mode"], include_backward=not cfg["eval_mode"], label=cid,
            )
        trial = source.subject
        provenance: dict[str, Any] = {
            **request.identity(trial, cfg["dtype"], cfg["eval_mode"]),
            "constraint_revision": base_gpu.constraint_ir().revision(),
            "baseline_semantic_revision": subject.revision,
        }
        if force_skip_prune and source.runtime is None:
            interface = baseline.get("semantic_interface", baseline["workload_identity"])
            if request.interface(trial, cfg["dtype"], cfg["eval_mode"]) != interface:
                raise ValueError("Semantic candidate input or output signature differs from baseline")
        cand_spec = {"id": cid, "model": source, "tags": list(tags), "notes": notes}
        pat_sig = _candidate_pattern_signature(cand_spec, dtype=str(cfg["dtype"]))

        # Step 1: Zero-GPU pre-flight prune
        cand_est_us: float | None = None
        cand_bound = "unknown"
        if not force_skip_prune:
            pr = self.prune(
                [cand_spec],
                example_input=example_input,
                top_k=1,
                min_expected_speedup_x=float(cfg["min_expected_speedup_x"]),
                gpu_override=gpu_override,
            )
            if not pr["kept"]:
                pruned_info = pr["pruned"][0]
                rec = {
                    "iteration": len(self.state["history"]) + 1,
                    "candidate_id": cid,
                    "status": "PRUNED_BEFORE_GPU",
                    **provenance,
                    "detail": f"{pruned_info.get('prune_reason')}: {pruned_info.get('prune_detail')}",
                    "pattern_sig": pat_sig,
                    "tags": list(tags),
                    "notes": notes,
                    "est_latency_us": pruned_info.get("est_latency_us"),
                    "measured_median_us": None,
                    "speedup_vs_baseline_x": None,
                    "speedup_ci95_x": None,
                    "statistically_distinguishable": False,
                    "parity_passed": None,
                    "timing_valid": False,
                    "evidence_tier": "STATIC_PRUNED",
                    "hardware_evidence": None,
                }
                if not plan_only:
                    self.state["history"].append(rec)
                diag = self.diagnose(gpu_override=gpu_override)
                return {
                    "record": copy.deepcopy(rec),
                    "pruned": copy.deepcopy(pruned_info),
                    "best_candidate": copy.deepcopy(self.state["best_candidate"]),
                    "calibrator": copy.deepcopy(self._calibrator().fit_parameters()),
                    "stopping_decision": copy.deepcopy(diag["stopping_decision"]),
                    "next_actions": copy.deepcopy(diag["next_actions"][:3]),
                }
            kept_info = pr["kept"][0]
            cand_est_us = _opt_finite_nonneg(kept_info.get("est_latency_us_raw", kept_info.get("est_latency_us")))
            cand_bound = str(kept_info.get("binding") or "unknown")

        cand_an_full: dict[str, Any] | None = None
        cand_opt_full: dict[str, Any] | None = None
        try:
            cand_an_full = request.analysis(trial, base_gpu, cfg["dtype"], cfg["eval_mode"])
            cand_est_us = _extract_primary_est_us(cand_an_full, eval_mode=cfg["eval_mode"])
            cand_bound = _normalize_bound_label(cand_an_full.get("binding"))
            cand_opt_full = request.plan(
                source, base_gpu, cfg["dtype"], cfg["eval_mode"], include_source_plan=plan_only,
                memory_budget_mb=cfg.get("memory_budget_mb"), max_regs_per_thread=cfg["max_regs_per_thread"],
            )
            require_complete_report(cand_opt_full)
        except IncompleteTraceError:
            if plan_only:
                raise
            # A partial path can still be measured. Estimates are all-or-nothing.
            cand_an_full = cand_opt_full = None
            cand_est_us = None
            cand_bound = "unknown"

        # Step 2: Optional PTX/ptxas/NCU/SASS/cache audit
        # Use the same decoded evidence for reconciliation and the later diagnosis.
        ncu_csv = evidence_source(ncu_csv)
        sass_dump = evidence_source(sass_dump)
        inductor_cache = evidence_source(inductor_cache)
        hw_sum: dict[str, Any] | None = None
        if any(x is not None for x in (ptx_source, ptxas_log, ncu_csv, sass_dump, inductor_cache)):
            hw_sum = {}
            if ptx_source is not None:
                pa = audit_ptx_performance(ptx_source, device=self._gpu(gpu_override), ptxas_log=ptxas_log)
                hw_sum["ptx_high_severity_findings"] = int(pa.get("high_severity_count") or 0)
                hw_sum["ptx_status"] = pa.get("status")
            if any(x is not None for x in (ncu_csv, sass_dump, inductor_cache, ptxas_log)):
                rc = reconcile_hardware_evidence(
                    dict(cand_opt_full) if isinstance(cand_opt_full, Mapping) else None,
                    ncu_csv=ncu_csv,
                    sass_dump=sass_dump,
                    inductor_cache=inductor_cache,
                    ptxas_log=ptxas_log,
                    device=self._gpu(gpu_override),
                )
                hw_sum["reconcile_summary"] = rc.get("summary")

        if plan_only:
            saved_an, saved_opt = project_winner(
                cand_an_full, cand_opt_full, cand_est_us, cand_bound,
                eval_mode=cfg["eval_mode"],
            )
            self.state.setdefault("planned", {})[cid] = {
                **provenance, "analysis": saved_an, "opt_plan": saved_opt,
                "est_latency_us": cand_est_us, "bound": cand_bound, "pattern_sig": pat_sig,
            }
            self._save()
            return {
                "record": {
                    "iteration": len(self.state["history"]) + 1,
                    "candidate_id": cid, "pattern_sig": pat_sig, **provenance,
                    "status": "PLANNED", "evidence_tier": "STATIC_MODEL",
                    "est_latency_us": cand_est_us, "measured_median_us": None,
                    "timing_valid": False, "hardware_evidence": hw_sum,
                    "detail": f"Modeled {cand_bound}-bound latency: {cand_est_us} us",
                },
                "analysis": cand_an_full, "opt_plan": cand_opt_full,
                "best_candidate": copy.deepcopy(self.state["best_candidate"]),
                "calibrator": self._calibrator().fit_parameters(),
            }

        # Step 3: one isolated paired protocol for attached and materialized calls.
        from proofline.experiments.semantic import benchmark_ir, locate_error_ir

        if eff_backend is None:
            eff_backend = self._benchmark_backend(base_gpu, cfg, backend)
        runtime_options: dict[str, Any] = {
            **request.options(), "target": base_gpu.constraint_ir(),
            "project_root": project_root, "candidate_root": candidate_root,
            "factory": factory, "candidate_factory": candidate_factory,
            "dtype": cfg["dtype"], "backend": eff_backend, "seed": seed,
            "eval_mode": bool(cfg["eval_mode"]), "rtol": rtol, "atol": atol,
        }
        implementation: RuntimeCall | SemanticInput = source.runtime or trial
        bench_rep = benchmark_ir(
            reference, implementation, **runtime_options,
            warmup=warmup,
            iters=iters,
            flush_l2=flush_l2,
            allow_shared_gpu=allow_shared_gpu,
            allow_unisolated_module=allow_unisolated_module,
            check_parity=check_parity, label_baseline=baseline["label"], label_candidate=cid,
        )
        runtime_workload = runtime_baseline(as_mapping(bench_rep.get("workload_identity"))) if source.runtime is None else None
        provenance["runtime_evidence"] = {
            "baseline": bench_rep.get("baseline"), "candidate": bench_rep.get("candidate"),
            "phase_scope": "fwd", "seed": seed,
        }
        # Step 4: Dynamic multi-call state & backward verification gate + automatic error localization
        err_loc_sum: dict[str, Any] | None = None
        par_rep: Mapping[str, object] = as_mapping(bench_rep.get("parity"))
        if (
            bench_rep.get("ok")
            and check_parity
            and par_rep.get("checked") is True
            and par_rep.get("passed") is True
            and isinstance(reference, RuntimeCall)
            and isinstance(implementation, RuntimeCall)
        ):
            from torch import nn as _torch_nn

            if isinstance(reference.model, _torch_nn.Module) and isinstance(
                implementation.model, _torch_nn.Module
            ):
                try:
                    from proofline.compiler.op_contract_probe import verify_model_equivalence

                    is_train_mode = not bool(cfg["eval_mode"])
                    eff_rtol = (
                        float(rtol)
                        if rtol is not None
                        else float(par_rep.get("rtol") if isinstance(par_rep.get("rtol"), (int, float)) else 1e-3)
                    )
                    eff_atol = (
                        float(atol)
                        if atol is not None
                        else float(par_rep.get("atol") if isinstance(par_rep.get("atol"), (int, float)) else 1e-3)
                    )
                    dyn_rep = verify_model_equivalence(
                        reference.model,
                        implementation.model,
                        reference.inputs,
                        num_calls=2,
                        rtol=eff_rtol,
                        atol=eff_atol,
                        check_strides=False,
                        check_data_ptr_independence=False,
                        check_state_parity=True,
                        check_backward=is_train_mode,
                        stress_layouts=False,
                        eval_mode=not is_train_mode,
                        localize_on_fail=False,
                    )
                    dyn_diag = dyn_rep.to_agent_dict()
                    bench_rep["dynamic_verification"] = dyn_diag
                    if not dyn_rep.passed:
                        err_loc_sum = {
                            "summary": dyn_diag,
                            "recommendations": [dyn_rep.suggested_action],
                        }
                except Exception as exc:
                    dyn_err = {
                        "passed": False,
                        "verdict": "VERIFICATION_ERROR",
                        "detail": f"{type(exc).__name__}: {exc}",
                        "suggested_action": "Dynamic verification raised an unexpected error; inspect model state or inputs before promoting candidate.",
                    }
                    bench_rep["dynamic_verification"] = dyn_err
                    err_loc_sum = {
                        "summary": dyn_err,
                        "recommendations": [dyn_err["suggested_action"]],
                    }
        if bench_rep.get("ok") and par_rep.get("checked") is True and par_rep.get("passed") is False and err_loc_sum is None:
            try:
                el = locate_error_ir(reference, implementation, **runtime_options, ptx_source=ptx_source)
                err_loc_sum = {
                    "summary": el.get("summary"),
                    "worst_output_witness": el.get("worst_output_witness"),
                    "first_divergence_layer": (el.get("layer_localization") or {}).get("first_divergence_layer"),
                    "causal_interventions": (el.get("layer_localization") or {}).get("causal_interventions"),
                    "root_cause_attribution": el.get("root_cause_attribution"),
                    "recommendations": el.get("recommendations"),
                }
            except Exception:
                err_loc_sum = None

        return self._record_verified_bench(
            candidate_id=cid,
            bench_rep=bench_rep,
            cand_est_us=cand_est_us,
            cand_bound=cand_bound,
            pattern_sig=pat_sig,
            tags=tags,
            notes=notes,
            require_workload_binding=False,
            expected_device_override=gpu_override,
            diag_evidence={
                "ptx_source": ptx_source,
                "ptxas_log": ptxas_log,
                "ncu_csv": ncu_csv,
                "sass_dump": sass_dump,
                "inductor_cache": inductor_cache,
            },
            cand_analysis=cand_an_full,
            cand_opt_plan=cand_opt_full,
            hw_evidence_summary=hw_sum,
            error_localization_summary=err_loc_sum,
            runtime_workload=runtime_workload,
            evidence=provenance,
        )

    @_with_session_formats
    def record_external_bench(
        self,
        candidate_id: str,
        bench_report: Mapping[str, Any],
        *,
        est_latency_us: float | None = None,
        bound: str = "unknown",
        tags: Sequence[str] = (),
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Ingest an externally run `benchmark_pair` JSON report (validated via `validate_bench_report`)."""
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        cid = candidate_id.strip()
        if not isinstance(bench_report, Mapping):
            raise TypeError("bench_report must be a mapping")
        notes_explicit: bool = notes is not None
        notes = option("notes", notes)
        cfg = self.state["config"]
        pat_sig = _candidate_pattern_signature({"id": cid, "kind": "external", "tags": list(tags)}, dtype=str(cfg["dtype"]))
        return self._record_verified_bench(
            candidate_id=cid,
            bench_rep=dict(bench_report),
            cand_est_us=_opt_finite_nonneg(est_latency_us),
            cand_bound=_normalize_bound_label(bound),
            pattern_sig=pat_sig,
            tags=tags,
            notes=notes,
            require_workload_binding=True,
            notes_explicit=notes_explicit,
        )

    def summary(self) -> dict[str, Any]:
        pt = self.state.get("pruning_totals") or {}
        seen_n = int(pt.get("total_candidates_seen", 0))
        pruned_n = int(pt.get("total_pruned", 0))
        cal = self._calibrator().fit_parameters()
        diag = self.state.get("latest_diagnosis") or {}
        plans: dict[str, dict[str, Any]] = {
            cid: {key: offer[key] for key in (
                "semantic_revision", "binding_revision", "workload_revision",
                "constraint_revision", "est_latency_us", "bound",
            )}
            for cid, offer in self.state.get("planned", {}).items()
        }
        return copy.deepcopy(
            {
                "schema_version": self.state["schema_version"],
                "state_path": str(self.state_path),
                **{key: self.state["baseline"][key] for key in ("semantic_revision", "binding_revision", "workload_revision")
                   if key in self.state["baseline"]},
                "device": self.state["config"]["device_name"],
                "constraint_revision": self.state["config"].get("constraint_revision"),
                "arch": self.state["config"]["arch"],
                "dtype": self.state["config"]["dtype"],
                "eval_mode": self.state["config"]["eval_mode"],
                "iterations": len(self.state.get("history") or []),
                **({"planned_candidates": plans} if plans else {}),
                "baseline_est_us": self.state["baseline"].get("est_latency_us"),
                "baseline_trace_error": report_error(self.state["baseline"]),
                "baseline_measured_us": self.state["baseline"].get("measured_median_us"),
                "best_candidate": self.state["best_candidate"],
                "pruning_efficiency": {
                    "batches_run": int(pt.get("batches_run", 0)),
                    "total_candidates_seen": seen_n,
                    "total_pruned": pruned_n,
                    "gpu_trials_saved_pct": round(100.0 * pruned_n / seen_n, 2) if seen_n > 0 else 0.0,
                },
                "calibrator": cal,
                "blacklisted_patterns": len(self.state.get("failure_blacklist") or []),
                "stopping_decision": diag.get("stopping_decision"),
                "next_actions": (diag.get("next_actions") or [])[:5],
            }
        )


def format_autoloop_report(summary: Mapping[str, Any]) -> str:
    """Render a concise human-readable report for `OptimizationSession.summary()`."""
    best: Mapping[str, object] = as_mapping(summary.get("best_candidate"))
    pe: Mapping[str, object] = as_mapping(summary.get("pruning_efficiency"))
    cal: Mapping[str, object] = as_mapping(summary.get("calibrator"))
    stop: Mapping[str, object] = as_mapping(summary.get("stopping_decision"))
    lines = [
        f"Proofline AutoLoop Session | {summary.get('device')} ({summary.get('arch')}) | dtype={summary.get('dtype')} | iters={summary.get('iterations', 0)}",
        f"  Baseline : est={summary.get('baseline_est_us')} us | measured={summary.get('baseline_measured_us')} us",
        f"  Best     : {best.get('id')} | speedup={best.get('speedup_vs_baseline_x')}x (CI95={best.get('speedup_ci95_x')}) | tier={best.get('evidence_tier')}",
        f"  Pruning  : pruned={pe.get('total_pruned', 0)}/{pe.get('total_candidates_seen', 0)} ({pe.get('gpu_trials_saved_pct', 0.0)}% GPU trials saved) | blacklist={summary.get('blacklisted_patterns', 0)}",
        f"  Calib    : mode={cal.get('mode')} (n={cal.get('n_samples', 0)}) | alpha={cal.get('alpha')} beta={cal.get('beta_us')} us | LOO_MAPE={cal.get('loo_mape_pct')}%",
        f"  Decision : stop={stop.get('should_stop')} ({stop.get('stop_reason')}) — {stop.get('detail')}",
    ]
    if summary.get("baseline_trace_error"):
        lines.append(f"  Trace    : measurement only; {summary['baseline_trace_error']}")
    acts: object = summary.get("next_actions")
    if isinstance(acts, list) and acts:
        lines.append("  Next Actions:")
        for a in acts[:3]:
            if isinstance(a, Mapping):
                lines.append(
                    f"    #{a.get('priority')} [{a.get('evidence_tier')}] {a.get('action_type')} "
                    f"(gap~{a.get('expected_gap_us')} us, est {a.get('expected_speedup_x')}x): {a.get('guidance')}"
                )
    return "\n".join(lines)


publish_records("proofline.autoloop", OptimizationSession)
