"""Public cluster API: all policy resolution precedes native evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from proofline._native import fleet as kernel
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import settings
from proofline.fleet import profiles
from proofline.fleet.cluster_serving import (
    analyze_adaptive_depth_batching,
    analyze_cluster_inference,
)
from proofline.fleet.cluster_training import (
    analyze_cluster_training,
    prove_cluster_training_z3,
    recommend_cluster_training,
)
from proofline.fleet.latencies import (
    cluster_latency_numbers,
    format_cluster_latency_numbers,
)
from proofline.fleet.profiles import (
    CLUSTER_RELIABILITY_PRESETS,
    CLUSTER_STORAGE_PRESETS,
    CLUSTER_TOPOLOGY_PRESETS,
    ClusterReliabilitySpec,
    ClusterStorageSpec,
    ClusterTopologySpec,
    default_reliability,
    infer_cluster_storage,
    infer_cluster_topology,
    network,
)
from proofline.fleet.resources import ClusterModel, ClusterTarget, tiers
from proofline.fleet.system import SystemIR, load_environment, read_environment
from proofline.fleet.telemetry import (
    parse_cluster_training_log,
    parse_flight_recorder,
    parse_nccl_trace,
    parse_serving_latency_log,
    reconcile_cluster_evidence,
)
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, DeviceSelection

_erlang_c = kernel.erlang_c
_CHECKPOINT_MODES = profiles._CHECKPOINT_MODES

__all__ = [
    "CLUSTER_RELIABILITY_PRESETS",
    "CLUSTER_STORAGE_PRESETS",
    "CLUSTER_TOPOLOGY_PRESETS",
    "ClusterReliabilitySpec",
    "ClusterStorageSpec",
    "ClusterTopologySpec",
    "analyze_adaptive_depth_batching",
    "analyze_cluster_collective",
    "analyze_cluster_inference",
    "analyze_cluster_training",
    "cluster_latency_numbers",
    "cluster_query",
    "default_reliability",
    "format_cluster_latency_numbers",
    "format_cluster_report",
    "infer_cluster_storage",
    "infer_cluster_topology",
    "parse_cluster_training_log",
    "parse_flight_recorder",
    "parse_nccl_trace",
    "parse_serving_latency_log",
    "prove_cluster_training_z3",
    "recommend_cluster_training",
    "reconcile_cluster_evidence",
]
_COLLECTIVE_OPS: tuple[str, ...] = (
    "all_reduce",
    "reduce_scatter",
    "all_gather",
    "all_to_all",
    "p2p",
)


def analyze_cluster_collective(
    op: str,
    msg_bytes: float,
    n_ranks: int,
    topology: ClusterTopologySpec | str | GPU | SystemIR | ConstraintIR,
    *,
    rank_stride: int = 1,
    skew_factor: float = 1.0,
    concurrent_fabric_share: float = 1.0,
    congestion_load: float | None = None,
    use_symmetric_mem: bool = False,
    hierarchical_overlap: bool = True,
) -> dict[str, Any]:
    """Model a collective across 3 network tiers (Scale-Up, Leaf Rail, Spine Clos).

    Captures NVL72 / XGMI / ICI scale-up domains, leaf rail locality, spine oversubscription,
    ECMP hash polarization, PFC congestion penalties, and concurrent multi-collective fabric sharing.
    """
    if congestion_load is None:
        congestion_load = settings("fleet")["collective_load"]
    if op not in _COLLECTIVE_OPS:
        raise ValueError(f"unknown collective op {op!r}; choose from {_COLLECTIVE_OPS}")
    mbytes = _strict_float(msg_bytes, "msg_bytes", min_val=0.0)
    ranks = _strict_int(n_ranks, "n_ranks", min_val=1)
    stride = _strict_int(rank_stride, "rank_stride", min_val=1)
    skew = max(1.0, _strict_float(skew_factor, "skew_factor", min_val=1.0))
    fab_share = _strict_float(
        concurrent_fabric_share, "concurrent_fabric_share", exclusive_min=0.0, max_val=1.0
    )
    cong = _strict_float(congestion_load, "congestion_load", min_val=0.0, max_val=1.0)
    identity: dict[str, str] = {}
    if isinstance(topology, (SystemIR, ConstraintIR, GPU)):
        from proofline.fleet.system import compile_system

        site: SystemIR = topology if isinstance(topology, SystemIR) else compile_system(topology)
        fabric: kernel.Network = network(site.topology, site.wire)
        identity.update(constraint_revision=site.device.revision(), system_revision=site.revision())
    else:
        fabric = network(infer_cluster_topology(None, topology))
    result = fabric.collective(
        op, mbytes, ranks, stride, skew, fab_share, cong, use_symmetric_mem, hierarchical_overlap
    )
    t_su, t_leaf, t_spine, setup, transfer, vol_su, vol_leaf, vol_spine = result.links
    total_vol: float = vol_su + vol_leaf + vol_spine
    t_total: float = result.duration_us
    eff_bw: float = total_vol / (t_total * 1000.0) if t_total > 0 else 0.0
    return {
        **identity,
        "op": op,
        "n_ranks": ranks,
        "rank_stride": stride,
        "msg_bytes": mbytes,
        "tiers_crossed": tiers(result),
        "local_scale_up_ranks": result.local_ranks,
        "local_leaf_ranks": result.leaf_ranks,
        "num_leaves_spanned": result.leaves,
        "T_scale_up_us": round(t_su, 3),
        "T_leaf_us": round(t_leaf, 3),
        "T_spine_us": round(t_spine, 3),
        "T_latency_us": round(setup, 3),
        "T_bandwidth_us": round(transfer, 3),
        "T_collective_us": round(t_total, 3),
        "hbm_comm_bytes_per_rank": 2.0 * total_vol,
        "link_bytes_scale_up": vol_su,
        "link_bytes_leaf": vol_leaf,
        "link_bytes_spine": vol_spine,
        "comm_sms_used": result.sms,
        "effective_bw_gbs": round(eff_bw, 3),
        "provenance": "DERIVED",
    }


def cluster_query(
    action: str,
    model: ClusterModel | None = None,
    target: ClusterTarget = None,
    **options: Any,
) -> dict[str, Any]:
    """Evaluate one cluster query against an independently reusable semantic and physical image.

    Workload and strategy keywords are those of the corresponding public
    cluster function. For reconcile, pass the saved prediction as model.
    """
    if action == "reconcile":
        if model is None:
            return reconcile_cluster_evidence(**options)
        if model is not None and not isinstance(model, Mapping):
            raise TypeError("Cluster reconciliation expects a saved prediction object")
        return reconcile_cluster_evidence(model, **options)
    if action == "numbers":
        return cluster_latency_numbers(target, llm_config=model, **options)
    if model is None:
        raise ValueError(f"cluster {action} requires a decoder")
    if action == "serve":
        # The command and SDK use prompt_len/gen_len; keep the low-level
        # distribution API's explicit mean names valid as well.
        for axis in ("prompt_len", "gen_len"):
            if axis in options:
                if axis + "_mean" in options:
                    raise ValueError(f"Supply either {axis} or {axis}_mean")
                options[axis + "_mean"] = options.pop(axis)
        if options.get("world_size") is None:
            if isinstance(target, str):
                target = DeviceSelection.resolve(target)
            if not isinstance(target, DeviceSelection) or target.count == 1:
                options["world_size"] = settings("cluster")["world_size"]
        return analyze_cluster_inference(model, target, **options)
    if action in ("train", "recommend_train", "recommend-train"):
        overrides: dict[str, Any] = {
            key: options.pop(key)
            for key in ("checkpoint_mode", "checkpoint_interval_min", "gpu_afr",
                        "restart_recovery_min", "rank_jitter_cv") if key in options
        }
        if overrides:
            if isinstance(target, Path):
                target = load_environment(target)
            elif isinstance(target, Mapping):
                target = read_environment(target)
            reliability: ClusterReliabilitySpec | None = options.get("reliability")
            if reliability is None:
                reliability = target.resolve_reliability() if isinstance(target, SystemIR) else default_reliability()
            options["reliability"] = replace(reliability, **overrides)
        if action == "train":
            return analyze_cluster_training(model, target, **options)
        return recommend_cluster_training(model, target, **options)
    raise ValueError(f"Unknown cluster action: {action!r}")


def format_cluster_report(report: Mapping[str, Any]) -> str:
    """Format any `cluster_scale` report (`numbers`, `train`, `recommend`, `serve`, `reconcile`) cleanly."""
    kind = str(report.get("kind", ""))
    if kind == "cluster_latency_numbers":
        return format_cluster_latency_numbers(report)
    if kind == "cluster_training":
        s = report["strategy"]
        rel = report["reliability"]
        priced: bool = report["fleet_hourly_usd"] > 0
        training_cost: str = (
            f"${report['usd_per_1t_tokens']:,.0f}/1T tok (fleet ${report['fleet_hourly_usd']:,.0f}/hr)"
            if priced
            else "unknown price"
        )
        lines = [
            f"[Cluster Training] {report['model']} on {report['world_size']:,}x {report['device']} ({report['quant_label']} | {report['topology']['name']})",
            (
                f"  Layout    : DP={s['dp']} TP={s['tp']} PP={s['pp']} CP={s['cp']} EP={s['ep']} ZeRO-{s['zero_stage']} | "
                f"sched={s['pipeline_schedule']} DeepEP={'on' if s['deepep_overlap'] else 'off'} | microbatches={report['num_microbatches']}"
            ),
            f"  VRAM/GPU  : {report['vram_per_gpu_GiB']:.2f} / {report['usable_vram_per_gpu_GiB']:.2f} GiB ({'FIT' if report['fits_vram'] else 'OOM'})",
            (
                f"  Step/MFU  : ideal={report['T_step_ideal_ms']:.1f} ms ({report['step_mfu_ideal_pct']:.1f}% MFU) -> "
                f"straggler={report['T_step_with_straggler_ms']:.1f} ms (+{report['straggler_tax_pct']:.2f}%) | "
                f"ETTR={report['ettr_pct']:.2f}% -> Goodput MFU={report['effective_goodput_mfu_pct']:.2f}%"
            ),
            (
                f"  Goodput   : {report['tokens_per_sec_cluster_goodput']:,.1f} tok/s | {report['days_per_1t_tokens']:.2f} days/1T tok | "
                f"{training_cost}"
            ),
            (
                f"  Fault/Ckpt: MTBF={rel['mtbf_hours']:.2f} hr ({rel['expected_interrupts_per_day']:.2f}/day) | "
                f"mode={rel['checkpoint_mode']} stall={rel['checkpoint_stall_s']:.1f}s | Young-Daly T*={rel['young_daly_optimal_interval_min']:.1f} min"
            ),
            f"  Bottleneck: {report['dominant_bottleneck']} | spine_contention={report['concurrent_spine_contention']}",
        ]
        levers = report.get("roi_levers", [])
        if levers:
            lines.append("  Top ROI Levers (ranked by wall-clock goodput gain):")
            for i, lv in enumerate(levers[:5], 1):
                saved_s = (
                    "unknown price"
                    if not priced
                    else f"save ${lv['saved_usd_per_1t_tokens']:,.0f}/1T"
                    if lv["saved_usd_per_1t_tokens"] >= 0
                    else f"cost +${abs(lv['saved_usd_per_1t_tokens']):,.0f}/1T"
                )
                lines.append(
                    f"    #{i} {lv['goodput_gain_pct']:+.2f}% goodput ({saved_s}): {lv['action']}"
                )
        z3_r = report.get("z3")
        if isinstance(z3_r, Mapping):
            lines.append(
                f"  Z3 Check  : status={z3_r.get('status')} feasible={z3_r.get('feasible')} core={z3_r.get('unsat_core', [])}"
            )
        return "\n".join(lines)

    if kind == "cluster_training_recommend":
        lines = [
            (
                f"[Cluster Training Recommender] {report['model']} | N={report['world_size']:,}x {report['device']} ({report['topology']}) | "
                f"fitting={report['num_fitting']}/{report['num_candidates_evaluated']}"
            ),
        ]
        if report.get("best"):
            lines.append(format_cluster_report(report["best"]))
        else:
            lines.append("  No fitting layout found within per-GPU VRAM budget.")
        return "\n".join(lines)

    if kind == "cluster_inference":
        sel = report.get("selected") or {}
        wl = report["workload"]
        serving_cost: str = (
            "unknown price"
            if report.get("fleet_hourly_usd") == 0
            else f"${sel.get('usd_per_1m_output_tokens', 0.0):.4f}/1M out tok"
        )
        lines = [
            f"[Cluster Inference] {report['model']} on {report['world_size']:,}x {report['device']} ({report['quant_label']} | {report['topology']['name']})",
            (
                f"  Workload  : L0_mean={wl['prompt_len_mean']:.0f} (P99={wl['prompt_len_p99']:.0f}) gen={wl['gen_len_mean']:.0f} | "
                f"KV/req={wl['kv_per_req_mean_MiB']:.1f} MiB | SLO: TTFT_P99<={wl['ttft_p99_slo_ms']:.0f}ms, TPOT_P99<={wl['tpot_p99_slo_ms']:.0f}ms"
            ),
            (
                f"  Selected  : mode={report['recommended_mode']} | meets_P99_SLO={sel.get('meets_p99_slo')} | "
                f"QPS={sel.get('evaluated_qps')}/{sel.get('fleet_capacity_qps')} (rho={sel.get('utilization_rho')})"
            ),
            (
                f"  Latency   : TTFT P50/P95/P99 = {sel.get('TTFT_p50_ms')}/{sel.get('TTFT_p95_ms')}/{sel.get('TTFT_p99_ms')} ms | "
                f"TPOT P50/P95/P99 = {sel.get('TPOT_p50_ms')}/{sel.get('TPOT_p95_ms')}/{sel.get('TPOT_p99_ms')} ms"
            ),
            f"  Economics : {sel.get('output_tok_per_s', 0.0):,.1f} out tok/s | {serving_cost}",
        ]
        if sel.get("unservable_request_fraction") is not None:
            lines.append(
                f"  Resident  : max KV/request={wl['max_request_kv_MiB']:.3f} MiB | "
                f"unservable={sel['unservable_request_fraction']:.2%} (full context)"
            )
        if sel.get("reason"):
            lines.append(f"  Capacity  : {sel['reason']}")
        if sel.get("mode") == "pd_disaggregated" and "kv_transfer" in sel:
            kv = sel["kv_transfer"]
            lines.append(
                f"  PD Split  : Prefill={sel['prefill_gpus']} GPUs ({sel['prefill_replicas']} reps) | "
                f"Decode={sel['decode_gpus']} GPUs ({sel['decode_replicas']} reps, EP={sel['decode_layout']['ep']}) | "
                f"KV({kv['path']}): {kv['payload_per_req_MiB']:.1f} MiB, exp={kv['exposed_ttft_ms']:.2f}ms, rho={kv['kv_fabric_utilization_rho']:.2f}"
            )
        ad = report.get("adaptive_depth_comparison")
        if ad:
            lines.append(
                f"  Loop Depth: E[D]={ad['mean_depth_steps']:.2f} | Sync E[max D]={ad['synchronous_expected_max_steps']:.2f} "
                f"(waste={ad['synchronous_depth_straggler_waste_pct']:.1f}%) -> Continuous-Depth {ad['continuous_depth_speedup_x']:.2f}x"
            )
        return "\n".join(lines)

    if kind == "cluster_reconcile":
        lines = [
            f"[Cluster Evidence Reconciliation] status={report['overall_status']} | dominant_gap={report['dominant_gap_bucket']} | cal_scale={report['suggested_calibration_scale']}",
        ]
        window = report.get("serving_window")
        if window:
            log = report["parsed_evidence"]["serving_log"]
            lines.append(
                f"  Serving   : identity={window['identity_status']} | "
                f"paired={log['n_paired']}/{log['num_requests']} | eligible={window['eligible']}"
            )
        for chk in report.get("checks", []):
            lines.append(
                f"  [{chk['status']:10s}] {chk['metric']}: pred={chk.get('predicted')} vs meas={chk.get('measured')} {chk.get('unit', '')}"
            )
        for p in report.get("prescriptions", []):
            lines.append(f"  -> {p}")
        return "\n".join(lines)

    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
