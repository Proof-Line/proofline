"""
optimizer -- Multi-Layer Low-Level GPU Kernel & Counterfactual Graph Optimization Planner.

Unifies Proofline's hardware capability model (`arch_specs`), tensor layout/stride/coalescing &
SMEM bank-conflict analyzer (`layout_analyzer`), multi-candidate GEMM/2D-SRAM schedule & Z3
constraint solver (`schedule_solver`), fusion blueprint (`fusion_blueprint`), and PTX/ptxas/Inductor
static performance auditor (`ptx_perf`) into a single layered planner (`optimize_module`,
`proofline optimize`, MCP `proofline_optimize`):

  Depths (`--depth`):
    - `graph`       : baseline + canonical DAG + tensor layout/stride/copy analysis + self-consistent counterfactual plans
    - `kernel`      : + fusion blueprint + dense GEMM / exact 1x1-Conv competitive tile/Split-K/Stream-K solver
    - `warp`        : + warp 32B sector coalescing + SMEM 32-bank/XOR-swizzle + register-cliff occupancy + Little's Law + optional Z3 schedule certificate
    - `instruction` : + ISA MMA/TMA pipeline contract + FP16-accum precision gate + external PTX / ptxas-log / Inductor / trace audits

Strict scientific & mathematical invariants:
  - Every counterfactual plan (`P0..P3`) comes from a SINGLE internally consistent execution model
    with matched `(phase, eval_mode, dtype, device)` scope — never splicing time from one plan with
    HBM from another, and never double-counting epilogue savings on top of an already fused plan.
  - Non-finite floats are never silently converted to `0.0`: required cost inputs are validated
    before comparisons/sorting, and missing metrics are encoded explicitly as `None`.
  - Per-claim evidence provenance strictly separates `STATIC`, `DERIVED`, `ESTIMATED`, `COMPILED`
    (matched backend log only), and `MEASURED` (paired speedup remains `UNMEASURED` on single traces).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from proofline._native import selection
from proofline.compiler.forge.common import _requested_registers
from proofline.compiler.fusion_blueprint import plan_fusion_blueprint
from proofline.compiler.megakernel import analyze_inter_kernel_boundaries
from proofline.compiler.plans.certification import (
    evaluate_blueprint_step_certification as evaluate_blueprint_step_certification,
)
from proofline.compiler.plans.certification import (
    evaluate_megakernel_certification as evaluate_megakernel_certification,
)
from proofline.compiler.plans.constraints import _budget_tol_mb as _budget_tol_mb
from proofline.compiler.plans.constraints import (
    _extract_primary_baseline_act_mb as _extract_primary_baseline_act_mb,
)
from proofline.compiler.plans.constraints import (
    _infer_blueprint_has_work_standalone as _infer_blueprint_has_work_standalone,
)
from proofline.compiler.plans.constraints import (
    _infer_blueprint_scope as _infer_blueprint_scope,
)
from proofline.compiler.plans.constraints import (
    _matches_serialized_ratio as _matches_serialized_ratio,
)
from proofline.compiler.plans.constraints import _raw_first as _raw_first
from proofline.compiler.plans.constraints import (
    _require_finite_nonneg,
    _round_preserve_pos,
)
from proofline.compiler.plans.constraints import (
    _validate_kernel_lat_entry as _validate_kernel_lat_entry,
)
from proofline.compiler.plans.diagnostics import schedule_diagnostics
from proofline.compiler.plans.frontier import render_selection
from proofline.compiler.plans.manifest import (
    _validate_blueprint_completeness as _validate_blueprint_completeness,
)
from proofline.compiler.plans.occupancy import occupancy_snapshot
from proofline.compiler.plans.persistent import read_persistent
from proofline.compiler.plans.policy import current_policy
from proofline.compiler.plans.presentation import (
    _revalidate_plan_paired_benchmark as _revalidate_plan_paired_benchmark,
)
from proofline.compiler.plans.presentation import (
    format_optimization_plan as format_optimization_plan,
)
from proofline.compiler.plans.provenance import Evidence, gather_evidence
from proofline.compiler.plans.scaffold import (
    _emit_triton_autotune_scaffold as _emit_triton_autotune_scaffold,
)
from proofline.compiler.plans.schedules import (
    _DEPTH_RANK,
    Schedules,
    _aligned_eval_mode,
    plan_schedules,
)
from proofline.compiler.plans.schedules import VALID_DEPTHS as VALID_DEPTHS
from proofline.config import effective_settings, use_config
from proofline.graph.bounds import evaluate_dag_bounds
from proofline.graph.ir import ComputeDAG
from proofline.graph.trace import require_complete_dag, require_complete_report
from proofline.hardware.arch_specs import (
    get_arch_capability,
)
from proofline.hardware.constraints import ConstraintIR, host_configuration
from proofline.hardware.devices import GPU, DeviceSelection, parse_device_spec
from proofline.scheduling.layout_analyzer import analyze_dag_layouts

if TYPE_CHECKING:
    from torch import nn

    from proofline.host.ir import SemanticInput


def report_from_dag(dag: ComputeDAG, gpu: GPU, dtype: str) -> dict[str, Any]:
    """One stage projection shared by offline and live optimizer inputs."""
    from proofline.graph.stage_checks import check_dag

    return check_dag(dag, gpu, dtype)[1]


def _sanitize_json_tree(obj: Any) -> Any:
    """Convert non-finite floats to `None` (NEVER `0.0`!) so JSON stays strict without fabricating zero costs."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_tree(v) for v in obj]
    return obj


def optimize_module(
    model: nn.Module | SemanticInput,
    example_input: Any = None,
    gpu: GPU | str | ConstraintIR | None = None,
    *,
    dtype: str | None = None,
    depth: str | None = None,
    top_k: int | None = None,
    eval_mode: bool | None = None,
    include_backward: bool = False,
    recompute_policy: str = "auto",
    memory_budget_mb: float | None = None,
    max_regs_per_thread: int | None = None,
    emit_triton: bool = False,
    use_z3: bool = False,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    inductor_code: str | None = None,
    trace_json: str | None = None,
    ncu_csv: str | None = None,
    sass_dump: str | None = None,
    inductor_cache: str | None = None,
    target_kernel_name: str | None = None,
    bench_report: dict[str, Any] | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    rewrite_policy: str | None = None,
) -> dict[str, Any]:
    """Produce a layered, hardware-grounded low-level optimization plan for a live module or linked semantic input."""
    defaults: dict[str, Any] = effective_settings("optimize")
    if depth is None:
        depth = defaults["depth"]
    if top_k is None:
        top_k = defaults["top_k"]
    requested_regs: int | None = _requested_registers("optimize", max_regs_per_thread)
    if max_regs_per_thread is None:
        max_regs_per_thread = defaults["max_regs"]
    if gpu is None:
        gpu = defaults["gpu"]
    d_norm = str(depth).strip().lower()
    if d_norm not in VALID_DEPTHS:
        raise ValueError(f"depth must be one of {VALID_DEPTHS}, got {depth!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0 or top_k > 20:
        raise ValueError(f"top_k must be an integer in [1, 20], got {top_k!r}")
    if not isinstance(include_backward, bool):
        raise ValueError(f"include_backward must be a bool, got {include_backward!r}")
    if eval_mode is None:
        eff_eval_mode = not include_backward
    else:
        if not isinstance(eval_mode, bool):
            raise ValueError(f"eval_mode must be a bool or None, got {eval_mode!r}")
        eff_eval_mode = eval_mode
    if not isinstance(emit_triton, bool):
        raise ValueError(f"emit_triton must be a bool, got {emit_triton!r}")
    if not isinstance(use_z3, bool):
        raise ValueError(f"use_z3 must be a bool, got {use_z3!r}")
    if (
        isinstance(max_regs_per_thread, bool)
        or not isinstance(max_regs_per_thread, int)
        or max_regs_per_thread < 1
        or max_regs_per_thread > 255
    ):
        raise ValueError(f"max_regs_per_thread must be an integer in [1, 255], got {max_regs_per_thread!r}")
    if recompute_policy not in ("auto", "store_all", "recompute_cheap"):
        raise ValueError(
            f"recompute_policy must be one of ('auto', 'store_all', 'recompute_cheap'), got {recompute_policy!r}"
        )
    if memory_budget_mb is not None:
        if (
            isinstance(memory_budget_mb, bool)
            or not isinstance(memory_budget_mb, (int, float))
            or not math.isfinite(float(memory_budget_mb))
            or float(memory_budget_mb) <= 0.0
        ):
            raise ValueError(f"memory_budget_mb must be a finite number > 0 or None, got {memory_budget_mb!r}")
        if not include_backward:
            raise ValueError("memory_budget_mb requires include_backward=True")

    dtype = defaults["dtype"] if dtype is None else dtype
    device: GPU
    if isinstance(gpu, ConstraintIR):
        device = DeviceSelection.resolve(gpu).gpu
    elif isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu

    # Resolve tensor signatures, storage ratios and all downstream schedulers
    # in the saved device's format namespace. Restore the caller's policies
    # even if a model callback raises during capture.
    with use_config(host_configuration(device)):
        environment: ConstraintIR = device.constraint_ir()
        cap = get_arch_capability(device)
        d_rank = _DEPTH_RANK[d_norm]
        phase_scope = "fwd_bwd" if include_backward else "fwd"

        from proofline.host.ir import SemanticInput

        workload_identity: dict[str, Any]
        raw_dag: ComputeDAG
        canon_dag: ComputeDAG
        canon_stats: dict[str, Any]
        planner_model: nn.Module | ComputeDAG
        semantic: SemanticInput | None = None
        if isinstance(model, SemanticInput):
            from proofline.compiler.canonical_passes import canonicalize_dag
            from proofline.compiler.semantic import execution_revision

            if example_input is not None:
                raise ValueError("Bind semantic inputs on SemanticInput, not example_input")
            semantic = model
            # A report can be revalidated without the defining catalog.
            dtype = environment.canonical_format(dtype)
            raw_dag = semantic.dag(
                dtype, batch_size=batch_size, prompt_len=prompt_len, context_len=context_len,
                training=not eff_eval_mode, input_requires_grad=include_backward or not eff_eval_mode,
            )
            require_complete_dag(raw_dag)
            planner_model = raw_dag
            workload_identity = {
                **semantic.identity(environment),
                "workload_revision": execution_revision(
                    semantic, environment, dtype, batch_size=batch_size, prompt_len=prompt_len,
                    context_len=context_len, eval_mode=eff_eval_mode, include_backward=include_backward,
                ),
                "dtype": dtype, "dtype_canonical": dtype,
                "eval_mode": eff_eval_mode, "phase_scope": phase_scope,
                "batch_size": batch_size, "prompt_len": prompt_len,
                "context_len": prompt_len if context_len is None else context_len,
            }
            canon_dag = canonicalize_dag(raw_dag, device, rewrite_policy=rewrite_policy)
            canon_stats = dict(canon_dag.notes.get("canonical_stats", {}))
            canon_stats.update(n_raw_nodes=len(raw_dag.nodes), n_canon_nodes=len(canon_dag.nodes))
        else:
            from proofline.compiler.canonical import trace_canonical_dag
            from proofline.experiments.bench import build_workload_identity
            from proofline.graph.autodiff_bounds import dag_from_torch_module
            from proofline.graph.meter import _parse_dtype

            planner_model = model
            workload_identity = build_workload_identity(
                model, example_input, dtype=_parse_dtype(dtype),
                eval_mode=eff_eval_mode, phase_scope=phase_scope,
            )
            with _aligned_eval_mode(model, eff_eval_mode):
                raw_dag = dag_from_torch_module(
                    model, example_input, dtype=dtype, gpu=device,
                    eval_mode=eff_eval_mode, enable_grad=include_backward,
                )
                require_complete_dag(raw_dag)
                canon_dag, canon_stats = trace_canonical_dag(
                    model, example_input, dtype=dtype, gpu=device, eval_mode=eff_eval_mode,
                    rewrite_policy=rewrite_policy,
                )
        m_rep: dict[str, Any] = report_from_dag(raw_dag, device, dtype=dtype)
        require_complete_report(m_rep)
        ev_canon = evaluate_dag_bounds(canon_dag, device, phase="train_store" if include_backward else "forward")
        ev_canon_fwd = evaluate_dag_bounds(canon_dag, device, phase="forward") if include_backward else ev_canon
        layout_rep = analyze_dag_layouts(raw_dag, device)

        t_eager_fwd_us = _require_finite_nonneg(m_rep["T_eager_us"], "T_eager_us")
        t_stage_fwd_us = _require_finite_nonneg(m_rep["T_stage_fwd_us"], "T_stage_fwd_us")
        t_stage_train_us = _require_finite_nonneg(m_rep["T_stage_train_us"], "T_stage_train_us")
        t_canon_stage_us = _require_finite_nonneg(ev_canon["T_stage_floor_us"], "T_canon_stage_us")
        t_abs_floor_us = _require_finite_nonneg(ev_canon["T_abs_floor_us"], "T_abs_floor_us")
        t_fwd_abs_floor_us = _require_finite_nonneg(ev_canon_fwd["T_abs_floor_us"], "T_abs_floor_fwd_us")
        hbm_unfused_mb = _require_finite_nonneg(m_rep["Q_unfused_MB"], "Q_unfused_MB")
        _require_finite_nonneg(m_rep["Q_fused_MB"], "Q_fused_MB")
        # Fail closed on missing canonical stage HBM — NEVER cross-splice from `m_rep["Q_fused_MB"]`!
        if "Q_stage_MB" not in ev_canon or ev_canon["Q_stage_MB"] is None:
            raise ValueError("evaluate_dag_bounds did not return required canonical 'Q_stage_MB'")
        hbm_canon_stage_mb = _require_finite_nonneg(ev_canon["Q_stage_MB"], "Q_canon_stage_MB")

        schedules: Schedules = plan_schedules(
            planner_model,
            example_input,
            raw_dag,
            device,
            dtype=dtype,
            eff_eval_mode=eff_eval_mode,
            include_backward=include_backward,
            max_regs_per_thread=max_regs_per_thread,
            memory_budget_mb=memory_budget_mb,
            recompute_policy=recompute_policy,
            top_k=top_k,
            d_rank=d_rank,
            plan_fusion_blueprint=plan_fusion_blueprint,
            gemm_backend="triton" if emit_triton else "model",
            requested_regs=requested_regs,
        )
        evidence: Evidence = gather_evidence(
            model,
            example_input,
            raw_dag,
            device,
            cap,
            dtype,
            eff_eval_mode,
            schedules,
            layout_rep,
            ptx_source=ptx_source,
            ptxas_log=ptxas_log,
            inductor_code=inductor_code,
            trace_json=trace_json,
            ncu_csv=ncu_csv,
            sass_dump=sass_dump,
            inductor_cache=inductor_cache,
            target_kernel_name=target_kernel_name,
            bench_report=bench_report,
            workload_identity=workload_identity,
            batch_size=batch_size, prompt_len=prompt_len, context_len=context_len,
        )
        warp_summary, instruction_summary = schedule_diagnostics(
            schedules,
            layout_rep,
            evidence.reports,
            device,
            cap,
            dtype,
            d_rank,
            max_regs_per_thread,
            use_z3,
        )

        scope: selection.ExecutionScope = selection.ExecutionScope(
            backward=include_backward,
            evaluation=eff_eval_mode,
            kernel_depth=d_rank >= _DEPTH_RANK["kernel"],
            work=schedules.work,
            floor_us=t_abs_floor_us,
            forward_floor_us=t_fwd_abs_floor_us,
            resolution_us=current_policy().advice.headroom_resolution_us,
            activation_budget_mb=memory_budget_mb,
        )
        if scope.inference:
            megakernel_rep: dict[str, Any] = dict(
                analyze_inter_kernel_boundaries(
                    canon_dag,
                    device,
                    dtype=dtype,
                    blueprint=schedules.blueprint.source if schedules.blueprint.structurally_feasible else None,
                    t_abs_floor_us=t_abs_floor_us,
                    max_regs_per_thread=max_regs_per_thread,
                )
            )
        else:
            excl_regime = "training_scope_excluded" if include_backward else "train_mode_forward_excluded"
            excl_reason = (
                "persistent_megakernel_analysis_is_forward_inference_only"
                if include_backward
                else "persistent_megakernel_analysis_requires_eval_mode_inference"
            )
            megakernel_rep = {
                "applicable": False,
                "model": raw_dag.name,
                "device": device.name,
                "arch": cap.arch,
                "dtype": dtype,
                "n_stages": len(canon_dag.nodes),
                "n_boundaries": max(0, len(canon_dag.nodes) - 1),
                "n_dep_boundaries": 0,
                "megakernel_feasible": False,
                "certified_megakernel_feasible": False,
                "certified_bounds_consistent": False,
                "certified_speedup_vs_seq_graph_x": None,
                "regime": excl_regime,
                "infeasibility_reasons": [excl_reason],
                "recommendation": "Persistent megakernel boundary analysis applies strictly to eval-mode forward inference (eval_mode=True, include_backward=False).",
                "evidence_tier": "UNAVAILABLE",
            }

        offer: selection.BlueprintOffer = schedules.blueprint.offer
        proxy: selection.TrainingProxy | None = None
        if include_backward and not offer.has_training_costs():
            # This is the only additional graph evaluation needed for an unavailable
            # training-step manifest. The native application marks it ineligible as a baseline.
            ev_raw_train: dict[str, Any] = evaluate_dag_bounds(raw_dag, device, phase="train_store")
            proxy = selection.TrainingProxy(
                selection.ExecutionCost(
                    _require_finite_nonneg(ev_raw_train["T_stage_floor_us"], "raw_train_stage_us"),
                    _require_finite_nonneg(ev_raw_train["Q_stage_MB"], "raw_train_stage_mb"),
                ),
                len(raw_dag.nodes),
                device.tau_graph,
                device.tau_eager,
            )
        estimates: selection.PlanEstimates = selection.PlanEstimates(
            selection.ExecutionCost(t_eager_fwd_us, hbm_unfused_mb),
            selection.ExecutionCost(t_canon_stage_us, hbm_canon_stage_mb),
            proxy,
        )
        request: selection.SelectionRequest = selection.SelectionRequest(
            scope, estimates, offer, read_persistent(megakernel_rep)
        )
        selected: selection.PlanSelection = selection.select_execution_plan(request)
        bounds_fields, plan_fields = render_selection(
            request,
            selected,
            schedules,
            layout=layout_rep,
            persistent=megakernel_rep,
            raw_nodes=int(canon_stats.get("n_raw_nodes", m_rep.get("n_kernels", 0))),
            canonical_nodes=int(canon_stats.get("n_canon_nodes", m_rep.get("n_stages", 0))),
        )

        # Optional Triton autotune + benchmark scaffold (prefer first FEASIBLE schedule!)
        triton_scaffold: str | None = None
        if emit_triton:
            for ks_triton in schedules.kernel_schedules:
                if ks_triton.get("triton_autotune_configs"):
                    triton_scaffold = _emit_triton_autotune_scaffold(
                        ks_triton, device, environment.canonical_format(str(dtype)),
                        include_backward=include_backward,
                    )
                    break

        validation_protocol = [
            "1. Numerical parity: validate forward (and backward `gradcheck` if training) against FP32 PyTorch reference before benchmarking.",
            f"2. Compiler check: inspect matched `ptxas --verbose` output for 0 spills and SMEM <= {cap.max_smem_per_cta_kb:.0f} KiB/CTA on {cap.arch}.",
            "3. Pre-GPU audit: run `proofline lint-triton` and `proofline verify-ptx --perf --strict` on generated kernels.",
            "4. Paired idle-GPU benchmark: verify GPU util <= 5% via `nvidia-smi`, benchmark baseline vs candidate on identical inputs/dtype/mode, and reject any regression.",
        ]

        arch_capability_snapshot: dict[str, Any] = occupancy_snapshot(
            cap,
            device,
            schedules.kernel_schedules,
            schedules.non_gemm_schedules,
        )
        result: dict[str, Any] = {
            "model": raw_dag.name,
            "device": device.name,
            "constraint_revision": environment.revision(),
            "arch": cap.arch,
            "dtype": dtype,
            "depth": d_norm,
            "workload_identity": workload_identity,
            "execution_contract": {
                "phase_scope": phase_scope,
                "eval_mode": eff_eval_mode,
                "include_backward": include_backward,
                "recompute_policy": recompute_policy if include_backward else None,
                "memory_budget_mb": float(memory_budget_mb) if memory_budget_mb is not None else None,
                "activation_budget_evaluated": selected.budget_evaluated,
                "max_regs_per_thread": max_regs_per_thread,
            },
            "arch_capability_snapshot": arch_capability_snapshot,
            "bounds_summary_us": {
                "T_eager_us": _round_preserve_pos(t_eager_fwd_us, 3),
                "T_eager_fwd_us": _round_preserve_pos(t_eager_fwd_us, 3),
                **bounds_fields,
                "T_stage_fwd_us": _round_preserve_pos(t_stage_fwd_us, 3),
                "T_stage_train_us": _round_preserve_pos(t_stage_train_us, 3),
                "T_canonical_stage_us": _round_preserve_pos(t_canon_stage_us, 3),
                "T_abs_floor_us": _round_preserve_pos(t_abs_floor_us, 3),
                "T_abs_floor_us_raw": t_abs_floor_us,
                "T_abs_floor_fwd_us": _round_preserve_pos(t_fwd_abs_floor_us, 3),
                "T_abs_floor_fwd_us_raw": t_fwd_abs_floor_us,
                "dag_work_valid": schedules.work != selection.GraphWork.INVALID,
            },
            "canonical_stats": canon_stats,
            "layout_analysis": layout_rep,
            "inter_kernel_boundary_analysis": megakernel_rep,
            **plan_fields,
            "blueprint_summary": schedules.blueprint.summary,
            "gemm_schedule_coverage": schedules.gemm_coverage_info,
            "kernel_schedules": schedules.kernel_schedules,
            "non_gemm_schedules": schedules.non_gemm_schedules,
            "schedule_assignments": schedules.schedule_assignments,
            "warp_analysis": warp_summary,
            "instruction_analysis": instruction_summary,
            "external_evidence": evidence.reports,
            "triton_scaffold": triton_scaffold,
            "evidence_tiers": {
                **evidence.tiers,
                "inter_kernel_megakernel_model": str(megakernel_rep.get("evidence_tier", "UNAVAILABLE")),
            },
            "validation_protocol": validation_protocol,
        }
        if semantic is not None:
            result.update(semantic.identity(environment))
            result["workload_revision"] = workload_identity["workload_revision"]
        return _sanitize_json_tree(result)
