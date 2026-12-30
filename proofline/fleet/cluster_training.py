"""Translate configured workloads into native cluster studies and present ranked decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from proofline._native import cluster_training as native
from proofline._native import fleet as kernel
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import settings
from proofline.fleet import profiles
from proofline.fleet.profiles import (
    _PIPELINE_SCHEDULES,
    ClusterReliabilitySpec,
    ClusterStorageSpec,
    ClusterTopologySpec,
)
from proofline.fleet.resources import (
    _GIB,
    ClusterInputs,
    ClusterModel,
    ClusterTarget,
    bind_cluster,
    tiers,
)
from proofline.serving.llm_moe import LLMQuantSpec, _coerce_quant_spec

if TYPE_CHECKING:
    from proofline._native import cluster_ir


class Layout(NamedTuple):
    dp: int
    tp: int
    pp: int
    cp: int
    ep: int
    zero_stage: int
    pipeline_schedule: str
    deepep_overlap: bool
    sequence_parallel: bool


class Run(NamedTuple):
    ranks: int
    sequence: int
    batch: int
    micro_batch: int
    chunks: int
    skew: float
    efficiency: float
    remat: float
    traffic: float
    stored: float
    weight_reads: float


class Snapshot(NamedTuple):
    bandwidth_gbs: float
    pause_seconds: float
    asynchronous: bool


@dataclass(frozen=True, slots=True)
class Plan:
    study: native.Study
    topology: ClusterTopologySpec
    storage: ClusterStorageSpec
    reliability: ClusterReliabilitySpec
    run: Run
    usable: float
    vocabulary_delta: float


def _plan(
    bound: ClusterInputs,
    quant: LLMQuantSpec,
    *,
    ranks: int,
    sequence: int,
    batch: int,
    micro_batch: int,
    chunks: int,
    skew: float,
    checkpointing: str,
    reserve: float,
) -> Plan:
    policy: profiles.Training = profiles.training()
    if checkpointing not in policy.activation:
        raise ValueError(
            f"unknown activation checkpointing policy {checkpointing!r}; choose from {sorted(policy.activation)}"
        )
    a: profiles.Activation = policy.activation[checkpointing]
    run: Run = Run(
        ranks,
        sequence,
        batch,
        micro_batch,
        chunks,
        skew,
        1.0,
        a.remat,
        a.traffic,
        a.stored,
        a.weight_reads,
    )
    rank: cluster_ir.Projection = bound.project(quant, reserve)
    study: native.Study = native.Study(
        rank.model,
        rank.device,
        profiles.network(bound.topology),
        run,
        policy,
        bound.reliability,
        bound.storage,
        bound.hourly_usd,
    )
    return Plan(
        study, bound.topology, bound.storage, bound.reliability, run, rank.usable_bytes,
        rank.vocabulary_delta,
    )


_BREAKDOWN: tuple[str, ...] = (
    "compute",
    "hbm_and_opt",
    "tp_comm_exposed",
    "ep_comm_exposed",
    "cp_comm_exposed",
    "pp_bubble_and_p2p",
    "dp_fsdp_exposed",
    "straggler_tail",
    "fault_and_checkpoint_ettr_equiv",
)


def _step_metrics(plan: Plan, estimate: native.Estimate) -> dict[str, Any]:
    s: kernel.Step = estimate.step
    r: kernel.Reliability = s.reliability
    return {
        "fits_vram": estimate.fits,
        "vram_per_gpu_GiB": round(s.vram / _GIB, 3),
        "usable_vram_per_gpu_GiB": round(plan.usable / _GIB, 3),
        "vram_breakdown_GiB": {
            "weights": round(s.weights / _GIB, 3),
            "grads": round(s.gradients / _GIB, 3),
            "optimizer": round(s.optimizer / _GIB, 3),
            "activations": round(s.activations / _GIB, 3),
        },
        "num_microbatches": s.micro_batches,
        "micro_batch_seqs": s.micro_batch,
        "global_tokens_per_step": plan.run.sequence * plan.run.batch,
        "sm_avail_ratio": round(s.sm_fraction, 4),
        "pipeline_bubble_pct": round(s.bubble_fraction * 100.0, 2),
        "ep_tiers_crossed": tiers(s.ep),
        "dp_tiers_crossed": tiers(s.dp),
        "concurrent_spine_contention": s.contention,
        "ep_fabric_share": round(s.ep_share, 3),
        "dp_fabric_share": round(s.dp_share, 3),
        "T_step_ideal_ms": round(s.ideal_ms, 3),
        "T_step_with_straggler_ms": round(s.elapsed_ms, 3),
        "straggler_tax_pct": round((s.stragglers.multiplier - 1.0) * 100.0, 2),
        "straggler_jitter_mult": round(s.stragglers.jitter, 4),
        "straggler_heavy_tail_mult": round(s.stragglers.heavy, 4),
        "step_mfu_ideal_pct": round(s.ideal_mfu, 2),
        "step_mfu_with_straggler_pct": round(s.mfu, 2),
        "ettr": round(r.ettr, 4),
        "ettr_pct": round(r.ettr * 100.0, 2),
        "effective_goodput_mfu_pct": round(s.mfu * r.ettr, 2),
        "tokens_per_sec_step": round(s.tokens_per_second, 1),
        "tokens_per_sec_cluster_goodput": round(s.goodput, 1),
        "days_per_1t_tokens": round(estimate.days, 3),
        "fleet_hourly_usd": round(estimate.hourly, 2),
        "usd_per_1t_tokens": round(estimate.cost, 2),
        "reliability": {
            "num_nodes": r.nodes,
            "mtbf_hours": round(r.mtbf_hours, 3),
            "expected_interrupts_per_day": round(24.0 / max(r.mtbf_hours, 1e-6), 3),
            "unique_checkpoint_GiB": round(r.snapshot_bytes / _GIB, 2),
            "checkpoint_mode": plan.reliability.checkpoint_mode,
            "checkpoint_stall_s": round(r.stall_seconds, 2),
            "checkpoint_bg_drain_s": round(r.drain_seconds, 2),
            "async_drain_overrun": r.drain_seconds > r.active_min * 60.0,
            "young_daly_optimal_interval_min": round(r.optimal_min, 2),
            "active_checkpoint_interval_min": round(r.active_min, 2),
            "ckpt_overhead_pct": round(r.overhead * 100.0, 3),
            "fault_recovery_overhead_pct": round(r.recovery * 100.0, 3),
        },
        "step_breakdown_ms": dict(zip(_BREAKDOWN, estimate.breakdown, strict=True)),
        "dominant_bottleneck": _BREAKDOWN[estimate.dominant],
    }


def _roi_levers(
    plan: Plan, impacts: Sequence[native.Impact], policy: profiles.Roi | None
) -> list[dict[str, Any]]:
    if policy is None:
        return []
    descriptions: dict[str, str] = {
        "kernel_compute_plus_10pct": f"Optimize GEMM/Attention kernels ({policy.compute_scale - 1:+.0%} sustained compute)",
        "enable_dualpipe": "Adopt DualPipe bidirectional pipeline overlap",
        "enable_deepep_overlap": "Adopt DeepEP async dispatch/combine overlap",
        "reduce_moe_skew": f"Improve MoE router load balance (skew {plan.run.skew:.2f} -> {policy.target_skew:.2f})",
        "upgrade_spine_nonblocking": "Upgrade Clos spine to 1:1 non-blocking adaptive routing",
        "cut_straggler_jitter_50pct": f"Mitigate stragglers (lock clocks/GC/telemetry, {policy.jitter_scale - 1:+.0%} jitter)",
        "switch_async_nvme_ckpt": "Switch blocking sync checkpoints to async local-NVMe staging",
        "fast_spare_recovery_3min": f"Hot-spare elastic recovery ({plan.reliability.restart_recovery_min:.0f}m -> {policy.target_recovery_min:g}m restart)",
    }
    return [
        {
            "lever_id": impact.lever,
            "action": descriptions[impact.lever],
            "goodput_gain_pct": impact.gain,
            "new_goodput_mfu_pct": round(impact.mfu, 2),
            "saved_usd_per_1t_tokens": round(impact.saved, 2),
            "fits_vram": impact.fits,
        }
        for impact in impacts
    ]


def _strategy(layout: Layout, run: Run, activation: str) -> dict[str, Any]:
    return {
        **layout._asdict(),
        "vpp_chunks": run.chunks,
        "activation_checkpointing": activation,
        "moe_skew_factor": run.skew,
    }


def _training_report(
    plan: Plan,
    estimate: native.Estimate,
    impacts: Sequence[native.Impact],
    bound: ClusterInputs,
    quant: LLMQuantSpec,
    activation: str,
    roi: profiles.Roi | None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = _step_metrics(plan, estimate)
    return _sanitize_json(
        {
            "kind": "cluster_training",
            **bound.identity,
            "model": bound.model.name,
            "device": bound.gpu.name,
            "quant_label": quant.label,
            "world_size": plan.run.ranks,
            "strategy": _strategy(Layout(*estimate.layout), plan.run, activation),
            "topology": plan.topology.to_dict(),
            "storage": plan.storage.to_dict(),
            **metrics,
            "roi_levers": _roi_levers(plan, impacts, roi),
            "provenance": "DERIVED_AND_ESTIMATED",
        }
    )


def analyze_cluster_training(
    cfg: ClusterModel,
    gpu: ClusterTarget = None,
    *,
    world_size: int | None = None,
    hourly_usd: float | None = None,
    dp: int | None = None,
    tp: int | None = None,
    pp: int | None = None,
    cp: int | None = None,
    ep: int | None = None,
    zero_stage: int | None = None,
    seq_len: int | None = None,
    global_batch_seqs: int | None = None,
    micro_batch_seqs: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    reliability: ClusterReliabilitySpec | None = None,
    pipeline_schedule: str | None = None,
    vpp_chunks: int | None = None,
    deepep_overlap: bool | None = None,
    sequence_parallel: bool | None = None,
    activation_checkpointing: str | None = None,
    moe_skew_factor: float | None = None,
    vram_reserve_gib: float | None = None,
    include_roi_levers: bool = True,
) -> dict[str, Any]:
    """Analyze 1k-10k+ GPU production training goodput, 4-tier congestion, stragglers, and ETTR."""
    if tp is None:
        tp = settings("cluster")["tp"]
    if pp is None:
        pp = settings("cluster")["pp"]
    if cp is None:
        cp = settings("cluster")["cp"]
    if ep is None:
        ep = settings("cluster")["ep"]
    if zero_stage is None:
        zero_stage = settings("cluster")["zero_stage"]
    if seq_len is None:
        seq_len = settings("cluster")["seq_len"]
    if global_batch_seqs is None:
        global_batch_seqs = settings("cluster")["global_batch_seqs"]
    if micro_batch_seqs is None:
        micro_batch_seqs = settings("cluster")["micro_batch_seqs"]
    if quant is None:
        quant = settings("cluster")["quant"]
    if pipeline_schedule is None:
        pipeline_schedule = settings("cluster")["schedule"]
    if vpp_chunks is None:
        vpp_chunks = settings("cluster")["vpp_chunks"]
    if activation_checkpointing is None:
        activation_checkpointing = settings("cluster")["act_ckpt"]
    if moe_skew_factor is None:
        moe_skew_factor = settings("cluster")["moe_skew"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet")["vram_reserve_gib"]
    if deepep_overlap is None:
        deepep_overlap = settings("fleet")["deepep_overlap"]
    if sequence_parallel is None:
        sequence_parallel = settings("fleet")["sequence_parallel"]
    tp_v = _strict_int(tp, "tp", min_val=1)
    pp_v = _strict_int(pp, "pp", min_val=1)
    cp_v = _strict_int(cp, "cp", min_val=1)
    ep_v = _strict_int(ep, "ep", min_val=1)
    zero_v = _strict_int(zero_stage, "zero_stage", min_val=0, max_val=3)
    slen = _strict_int(seq_len, "seq_len", min_val=1)
    gbs = _strict_int(global_batch_seqs, "global_batch_seqs", min_val=1)
    mbs = _strict_int(micro_batch_seqs, "micro_batch_seqs", min_val=1)
    vpp_v = _strict_int(vpp_chunks, "vpp_chunks", min_val=1)
    skew_v = _strict_float(moe_skew_factor, "moe_skew_factor", min_val=1.0)
    vres_v = _strict_float(vram_reserve_gib, "vram_reserve_gib", min_val=0.0)
    _strict_bool(deepep_overlap, "deepep_overlap")
    _strict_bool(sequence_parallel, "sequence_parallel")
    if pipeline_schedule not in _PIPELINE_SCHEDULES:
        raise ValueError(
            f"pipeline_schedule must be one of {_PIPELINE_SCHEDULES}, got {pipeline_schedule!r}"
        )

    dp_v: int = 0 if dp is None else _strict_int(dp, "dp", min_val=1)
    with bind_cluster(
        cfg, gpu, topology=topology, storage=storage, reliability=reliability, hourly_usd=hourly_usd
    ) as bound:
        ws: int = bound.world_size(world_size)
        qspec = _coerce_quant_spec(quant)

        plan: Plan = _plan(
            bound,
            qspec,
            ranks=ws,
            sequence=slen,
            batch=gbs,
            micro_batch=mbs,
            chunks=vpp_v,
            skew=skew_v,
            checkpointing=activation_checkpointing,
            reserve=vres_v,
        )
        layout: Layout = Layout(
            dp_v,
            tp_v,
            pp_v,
            cp_v,
            ep_v,
            zero_v,
            pipeline_schedule,
            deepep_overlap,
            sequence_parallel,
        )
        roi: profiles.Roi | None = profiles.roi() if include_roi_levers else None
        estimate: native.Estimate
        impacts: list[native.Impact]
        estimate, impacts = plan.study.analyze(layout, roi, plan.vocabulary_delta)
        return _training_report(
            plan, estimate, impacts, bound, qspec, activation_checkpointing, roi
        )


def recommend_cluster_training(
    cfg: ClusterModel,
    gpu: ClusterTarget = None,
    *,
    world_size: int | None = None,
    hourly_usd: float | None = None,
    seq_len: int | None = None,
    global_batch_seqs: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    reliability: ClusterReliabilitySpec | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Rank configured parallel layouts by goodput, then by per-rank VRAM."""
    if seq_len is None:
        seq_len = settings("cluster")["seq_len"]
    if global_batch_seqs is None:
        global_batch_seqs = settings("cluster")["global_batch_seqs"]
    if quant is None:
        quant = settings("cluster")["quant"]
    if top_k is None:
        top_k = settings("cluster")["top_k"]
    k_top = _strict_int(top_k, "top_k", min_val=1, max_val=20)
    with bind_cluster(
        cfg, gpu, topology=topology, storage=storage, reliability=reliability, hourly_usd=hourly_usd
    ) as bound:
        ws: int = bound.world_size(world_size)

        seq: int = _strict_int(seq_len, "seq_len", min_val=1)
        batch: int = _strict_int(global_batch_seqs, "global_batch_seqs", min_val=1)
        search: profiles.Search = profiles.search()
        spec: LLMQuantSpec = _coerce_quant_spec(quant)

        plan: Plan = _plan(
            bound,
            spec,
            ranks=ws,
            sequence=seq,
            batch=batch,
            micro_batch=search.micro_batch,
            chunks=search.chunks,
            skew=search.skew,
            checkpointing=search.activation,
            reserve=search.reserve_gib,
        )
        roi: profiles.Roi = profiles.roi()
        ranking: native.Ranking = plan.study.recommend(search, k_top, roi, plan.vocabulary_delta)
        best: dict[str, Any] | None = None
        ranked: list[dict[str, Any]] = []
        for estimate in ranking.top:
            metrics: dict[str, Any] = _step_metrics(plan, estimate)
            strategy: dict[str, Any] = _strategy(
                Layout(*estimate.layout), plan.run, search.activation
            )
            if best is None:
                best = _training_report(
                    plan, estimate, ranking.impacts, bound, spec, search.activation, roi
                )
            ranked.append(
                {
                    "strategy": strategy,
                    **{
                        key: metrics[key]
                        for key in (
                            "effective_goodput_mfu_pct",
                            "step_mfu_ideal_pct",
                            "ettr_pct",
                            "tokens_per_sec_cluster_goodput",
                            "usd_per_1t_tokens",
                            "vram_per_gpu_GiB",
                            "dominant_bottleneck",
                        )
                    },
                }
            )
        return _sanitize_json(
            {
                "kind": "cluster_training_recommend",
                **bound.identity,
                "model": bound.model.name,
                "device": bound.gpu.name,
                "topology": bound.topology.name,
                "world_size": ws,
                "num_candidates_evaluated": ranking.evaluated,
                "num_fitting": ranking.fitting,
                "best": best,
                "top_candidates": ranked,
            }
        )


def prove_cluster_training_z3(
    report: Mapping[str, Any],
    *,
    min_goodput_mfu_pct: float | None = None,
    min_ettr: float | None = None,
    max_usd_per_1t_tokens: float | None = None,
    require_tp_in_scale_up: bool = True,
) -> dict[str, Any]:
    """Non-circular exact-rational `z3.Q` + Farkas feasibility & lower-bound prover for
    cluster training reports.

    Derives physical makespan, exact Track B pipeline schedule bounds (`zero_bubble`,
    `dualpipe`, `interleaved_1f1b`, `1f1b`), VRAM sum, ETTR availability, and `$/1T tokens`
    floors from primitive report fields with real Z3 decision variables (zero display-float
    tautology, zero float-string truncation), extracts exact Farkas dual shadow
    prices, and certifies SLA feasibility / UNSAT conflict cores.
    """
    from fractions import Fraction

    from proofline.graph.comparability import (
        BoundLadder,
        BoundTier,
        IntervalCert,
        LinearRow,
        MakespanLP,
        MultiObjCert,
        WallVector8,
        solve_makespan_lp_z3,
        to_fraction,
    )
    from proofline.scheduling.tight_bounds import (
        asymmetric_1f1b_lb,
        dualpipe_pipeline_lb,
        interleaved_1f1b_pipeline_lb,
        zero_bubble_pipeline_lb,
    )

    if min_goodput_mfu_pct is None:
        min_goodput_mfu_pct = settings("cluster")["min_goodput_mfu"]
    if min_ettr is None:
        min_ettr = settings("cluster")["min_ettr"]
    _strict_float(min_goodput_mfu_pct, "min_goodput_mfu_pct", min_val=0.0, max_val=100.0)
    _strict_float(min_ettr, "min_ettr", min_val=0.0, max_val=1.0)
    if max_usd_per_1t_tokens is not None:
        _strict_float(max_usd_per_1t_tokens, "max_usd_per_1t_tokens", exclusive_min=0.0)
        if report.get("fleet_hourly_usd") == 0:
            raise ValueError("A cost target requires a price; supply hourly_usd for this study")
    try:
        import z3
    except ImportError:
        return {
            "z3_available": False,
            "status": "UNAVAILABLE",
            "feasible": None,
            "unsat_core": [],
        }

    def _q(val: Fraction) -> Any:
        return z3.Q(val.numerator, val.denominator)

    # 1. Extract primitive physical inputs (mutating any primitive changes the Z3 floor!)
    strat = report.get("strategy", {})
    topo = report.get("topology", {})
    bd = report.get("step_breakdown_ms", {})
    vbd = report.get("vram_breakdown_GiB", {})
    rel = report.get("reliability", {})

    tp_deg_i = max(1, int(strat.get("tp", 1)))
    pp_deg_i = max(1, int(strat.get("pp", 1)))
    vpp_i = max(1, int(strat.get("vpp_chunks", 1)))
    sched_name = str(strat.get("pipeline_schedule", "1f1b")).lower()
    su_size_i = max(1, int(topo.get("scale_up_domain_size", tp_deg_i)))
    m_micro = max(1, int(report.get("num_microbatches", 1)))
    global_tokens = max(1, int(report.get("global_tokens_per_step", 1)))

    # Primitive VRAM sum from breakdown (non-circular against display `vram_per_gpu_GiB`)
    if vbd:
        vram_weights = to_fraction(max(0.0, float(vbd.get("weights", 0.0))))
        vram_grads = to_fraction(max(0.0, float(vbd.get("grads", 0.0))))
        vram_opt = to_fraction(max(0.0, float(vbd.get("optimizer", 0.0))))
        vram_acts = to_fraction(max(0.0, float(vbd.get("activations", 0.0))))
        vram_prim_gib = vram_weights + vram_grads + vram_opt + vram_acts
    else:
        vram_prim_gib = to_fraction(max(0.0, float(report.get("vram_per_gpu_GiB", 0.0))))
    vram_usable_gib = to_fraction(max(0.0, float(report.get("usable_vram_per_gpu_GiB", 0.0))))

    # Primitive step components (ms)
    t_comp_ms = to_fraction(max(0.0, float(bd.get("compute", 0.0))))
    t_hbm_ms = to_fraction(max(0.0, float(bd.get("hbm_and_opt", 0.0))))
    t_tp_ms = to_fraction(max(0.0, float(bd.get("tp_comm_exposed", 0.0))))
    t_ep_ms = to_fraction(max(0.0, float(bd.get("ep_comm_exposed", 0.0))))
    t_cp_ms = to_fraction(max(0.0, float(bd.get("cp_comm_exposed", 0.0))))
    t_dp_ms = to_fraction(max(0.0, float(bd.get("dp_fsdp_exposed", 0.0))))
    t_pp_bd_ms = to_fraction(max(0.0, float(bd.get("pp_bubble_and_p2p", 0.0))))
    t_straggler_ms = to_fraction(max(0.0, float(bd.get("straggler_tail", 0.0))))
    t_comm_exp_ms = t_tp_ms + t_ep_ms + t_cp_ms + t_dp_ms

    # Exact Track B operational pipeline makespan floor from (pp, M, schedule, T_comp)
    t_stage_ms = float(t_comp_ms) / float(m_micro) if t_comp_ms > 0 else 0.0
    if pp_deg_i > 1 and t_stage_ms > 0.0:
        t_f = t_stage_ms / 3.0
        t_x = t_stage_ms / 3.0
        t_w = t_stage_ms / 3.0
        t_b = 2.0 * t_stage_ms / 3.0
        if "dual" in sched_name and pp_deg_i % 2 == 0:
            pp_phys_ms = dualpipe_pipeline_lb(
                pp=pp_deg_i, microbatches=m_micro, t_f=t_f, t_x=t_x, t_w=t_w
            )
        elif "zb" in sched_name or "zero" in sched_name:
            pp_phys_ms = zero_bubble_pipeline_lb(
                pp=pp_deg_i, microbatches=m_micro, t_f=t_f, t_x=t_x, t_w=t_w
            )
        elif vpp_i > 1 and "interleav" in sched_name:
            pp_phys_ms = interleaved_1f1b_pipeline_lb(
                pp=pp_deg_i,
                v_chunks=vpp_i,
                microbatches=m_micro,
                t_f_chunk=t_f / vpp_i,
                t_b_chunk=t_b / vpp_i,
            )
        else:
            pp_phys_ms = asymmetric_1f1b_lb(
                pp=pp_deg_i, microbatches=m_micro, t_f=t_f, t_b=t_b
            )
        t_pp_exact_ms = to_fraction(pp_phys_ms)
    else:
        t_pp_exact_ms = t_comp_ms

    # Concurrent compute & HBM stage active floor + exact PP floor + exposed comm + straggler
    # (`pipeline.cpp` overlaps compute and HBM concurrently: `max(compute, hbm)`).
    t_active_stage_ms = max(t_comp_ms, t_hbm_ms)
    t_step_pp_phys_ms = max(t_pp_exact_ms, t_active_stage_ms + t_pp_bd_ms) + t_comm_exp_ms + t_straggler_ms
    t_closed_ms = max(t_comp_ms, t_hbm_ms, t_comm_exp_ms, t_pp_exact_ms, t_step_pp_phys_ms)
    if t_closed_ms == 0 and float(report.get("T_step_with_straggler_ms", 0.0)) > 0.0:
        t_closed_ms = to_fraction(float(report["T_step_with_straggler_ms"]))

    # 2. Canonical MakespanLP + exact Farkas dual shadow-price extraction
    lp = MakespanLP(
        var_names=(),
        rows=(
            LinearRow("compute_stage_floor", Fraction(1), (), t_comp_ms),
            LinearRow("hbm_and_optimizer_floor", Fraction(1), (), t_hbm_ms),
            LinearRow("exposed_collectives_floor", Fraction(1), (), t_comm_exp_ms),
            LinearRow("exact_pipeline_schedule_floor", Fraction(1), (), t_pp_exact_ms),
            LinearRow("exposed_step_conservation_floor", Fraction(1), (), t_step_pp_phys_ms),
        ),
    )
    farkas = solve_makespan_lp_z3(lp, T_closed_form=t_closed_ms)
    t_step_floor_ms = farkas.T_z3_exact

    # 3. Primitive ETTR, MFU, and $/1T tokens conservation ceilings (zero display-float smuggling)
    if rel and ("ckpt_overhead_pct" in rel or "fault_recovery_overhead_pct" in rel):
        ckpt_oh = to_fraction(max(0.0, float(rel.get("ckpt_overhead_pct", 0.0)))) / Fraction(100)
        rec_oh = to_fraction(max(0.0, float(rel.get("fault_recovery_overhead_pct", 0.0)))) / Fraction(100)
        ettr_phys = max(Fraction(0), min(Fraction(1), Fraction(1) - ckpt_oh - rec_oh))
        # Also respect reported ETTR if stricter (e.g. async drain overrun penalty)
        if "ettr" in report:
            ettr_phys = min(ettr_phys, to_fraction(max(0.0, min(1.0, float(report["ettr"])))))
    else:
        ettr_phys = to_fraction(max(0.0, min(1.0, float(report.get("ettr", 1.0)))))

    t_rep_ms = to_fraction(max(0.0, float(report.get("T_step_with_straggler_ms", 0.0))))
    step_mfu_rep = to_fraction(max(0.0, min(100.0, float(report.get("step_mfu_with_straggler_pct", 0.0)))))
    if t_step_floor_ms > 0 and t_rep_ms > 0:
        # Scale step MFU inversely if physical floor exceeds reported step time (e.g. ZB heuristic fix!)
        step_mfu_phys_cap = min(Fraction(100), step_mfu_rep * (t_rep_ms / t_step_floor_ms))
    else:
        step_mfu_phys_cap = step_mfu_rep
    goodput_mfu_phys_cap = step_mfu_phys_cap * ettr_phys

    fleet_hourly = to_fraction(max(0.0, float(report.get("fleet_hourly_usd", 0.0))))
    # Exact cost floor: usd_per_1t >= fleet_hourly * (T_step_ms / 3.6e6) * (10^12 / (global_tokens * ettr))
    if fleet_hourly > 0 and ettr_phys > 0:
        cost_factor = (fleet_hourly * Fraction(10**12)) / (
            Fraction(3_600_000) * Fraction(global_tokens) * ettr_phys
        )
        usd_1t_floor = cost_factor * t_step_floor_ms
    else:
        cost_factor = Fraction(0)
        usd_1t_floor = to_fraction(max(0.0, float(report.get("usd_per_1t_tokens", 0.0))))

    # 4. Real-variable Z3 SLA feasibility & conflict-core solver (exact z3.Q!)
    s = z3.Solver()
    s.set(unsat_core=True)

    t_step_v = z3.Real("T_step_ms")
    vram_v = z3.Real("vram_per_gpu_gib")
    ettr_v = z3.Real("ettr")
    goodput_mfu_v = z3.Real("goodput_mfu_pct")
    usd_1t_v = z3.Real("usd_per_1t_tokens")

    # Physical conservation constraints on decision variables
    s.add(t_step_v >= 0, vram_v >= _q(vram_prim_gib))
    for row in lp.rows:
        s.add(_q(row.a) * t_step_v >= _q(row.c))
    s.add(ettr_v >= 0, ettr_v <= _q(ettr_phys))
    s.add(goodput_mfu_v >= 0, goodput_mfu_v <= _q(step_mfu_phys_cap) * ettr_v)
    if cost_factor > 0:
        s.add(usd_1t_v >= _q(cost_factor) * t_step_v)
    else:
        s.add(usd_1t_v >= _q(usd_1t_floor))

    # Tracked SLA constraints (preserving exact core labels for callers/tests)
    fits: bool = bool(report.get("fits_vram", True))
    s.assert_and_track(z3.And(fits, vram_v <= _q(vram_usable_gib)), z3.Bool("vram_fit"))
    if require_tp_in_scale_up:
        s.assert_and_track(
            z3.IntVal(tp_deg_i) <= z3.IntVal(su_size_i),
            z3.Bool("tp_within_scale_up_domain"),
        )
    s.assert_and_track(
        goodput_mfu_v >= _q(to_fraction(min_goodput_mfu_pct)),
        z3.Bool("target_goodput_mfu_pct"),
    )
    s.assert_and_track(
        ettr_v >= _q(to_fraction(min_ettr)),
        z3.Bool("target_min_ettr"),
    )
    if max_usd_per_1t_tokens is not None:
        s.assert_and_track(
            usd_1t_v <= _q(to_fraction(max_usd_per_1t_tokens)),
            z3.Bool("target_max_usd_per_1t"),
        )

    chk = s.check()
    core = sorted(str(c) for c in s.unsat_core()) if chk == z3.unsat else []

    wall8 = WallVector8(
        tc=t_comp_ms,
        hbm=t_hbm_ms,
        comm=t_comm_exp_ms,
        pipe=max(t_pp_bd_ms, max(Fraction(0), t_pp_exact_ms - t_comp_ms)),
        launch=t_straggler_ms,
        unit="ms",
    )
    t_uncond_ms = max(Fraction(1, 10**6), min(t_step_floor_ms, max(t_comp_ms, t_hbm_ms)))
    t_alg_ms = max(t_uncond_ms, min(max(t_uncond_ms, t_step_floor_ms), t_pp_exact_ms))
    t_sched_ms = max(t_alg_ms, t_step_floor_ms)
    ladder = BoundLadder(
        t_uncond=t_uncond_ms,
        t_alg=t_alg_ms,
        t_sched=t_sched_ms,
        unit="ms",
        label=f"cluster_{report.get('model', 'model')}_{report.get('device', 'gpu')}",
    )
    cost_1m_l = usd_1t_floor / Fraction(10**6)
    cost_1m_u = max(cost_1m_l, to_fraction(max(0.0, float(report.get("usd_per_1t_tokens", 0.0)))) / Fraction(10**6))
    multi_obj = MultiObjCert(
        name=f"{report.get('model', 'model')}@{report.get('device', 'gpu')}_x{report.get('world_size', 1)}",
        tier=BoundTier.SCHEDULE_CLASS,
        latency=IntervalCert(BoundTier.SCHEDULE_CLASS, t_step_floor_ms, max(t_sched_ms, t_rep_ms), "step_ms"),
        cost_per_1m_tok=IntervalCert(BoundTier.SCHEDULE_CLASS, cost_1m_l, cost_1m_u, "usd_per_1m_tok"),
        vram=IntervalCert(BoundTier.SCHEDULE_CLASS, vram_prim_gib, max(vram_prim_gib, to_fraction(max(0.0, float(report.get("vram_per_gpu_GiB", 0.0))))), "vram_gib"),
    )

    return {
        "z3_available": True,
        "status": "SAT" if chk == z3.sat else ("UNSAT" if chk == z3.unsat else "UNKNOWN"),
        "feasible": chk == z3.sat,
        "unsat_core": core,
        "T_step_floor_ms": float(t_step_floor_ms),
        "T_pipeline_exact_ms": float(t_pp_exact_ms),
        "T_floor_exact_rat": (t_step_floor_ms.numerator, t_step_floor_ms.denominator),
        "vram_floor_GiB": float(vram_prim_gib),
        "max_goodput_mfu_pct": float(goodput_mfu_phys_cap),
        "min_usd_per_1t_tokens": float(usd_1t_floor),
        "bound_tier": BoundTier.SCHEDULE_CLASS.name,
        "wall_vector_8": wall8.to_dict(),
        "farkas_sensitivity": farkas.to_dict(),
        "bound_ladder": ladder.to_dict(),
        "multi_obj_cert": {**multi_obj.to_dict(), "scope": "model_only", "upper_source": "report_estimate_or_floor"},
        "proven_physical_floor": bool(farkas.proven),
        "checked_targets": {
            "min_goodput_mfu_pct": min_goodput_mfu_pct,
            "min_ettr": min_ettr,
            "max_usd_per_1t_tokens": max_usd_per_1t_tokens,
            "require_tp_in_scale_up": require_tp_in_scale_up,
        },
    }
