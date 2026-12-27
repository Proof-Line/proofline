"""Lower a trace summary and the current cost policy to one native stage batch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from proofline._native import analysis
from proofline._native import stages as native
from proofline._native.constraints import ConstraintIR
from proofline.config import settings
from proofline.graph.ir import ComputeDAG
from proofline.graph.storage import StorageLayout, price_stages
from proofline.hardware.devices import (
    GPU,
    parse_device_spec,
    rate_channel,
    uses_gpu_rates,
)


def default_gpu() -> GPU:
    return parse_device_spec(settings("analysis")["gpu"])[0]


def stage_policy() -> native.Policy:
    policy: Mapping[str, Any] = settings("stages")
    return native.Policy(
        backward_work_ratio=policy["backward_work_ratio"],
        backward_traffic_ratio=policy["backward_traffic_ratio"],
        recurrent_l2_fraction=policy["recurrent_l2_fraction"],
    )


def stage_machine(
    gpu: Any,
    throughput: float,
    bandwidth: float,
    step_seconds: float | None = None,
) -> native.Machine:
    if step_seconds is None:
        step_seconds = getattr(gpu, "tau_graph", None)
    if step_seconds is None:
        step_seconds = default_gpu().tau_graph
    dispatch: float | None = getattr(gpu, "tau_eager", None)
    return native.Machine(
        throughput=throughput,
        bandwidth=bandwidth,
        step_seconds=step_seconds,
        dispatch_seconds=getattr(gpu, "t", 0.0) if dispatch is None else dispatch,
        cache_capacity=float(
            getattr(gpu, "l2_bytes", getattr(gpu, "sram_bytes", 0.0)) or 0.0
        ),
        cache_bandwidth=float(getattr(gpu, "l2_bw_gbs", 0.0) or 0.0) * 1e9,
    )


def stage_trace(
    dag: ComputeDAG, layout: StorageLayout, *, repetitions: int = 1
) -> native.Trace:
    """Repeat an invariant transition with warm weight reads after its first call."""
    return project_stage_trace(dag, layout, repetitions=repetitions)[1]


def project_stage_trace(
    dag: ComputeDAG, layout: StorageLayout, *, repetitions: int = 1
) -> tuple[Mapping[str, Any], native.Trace]:
    """Project widths once for both the editable report and native evaluation."""
    summary: Mapping[str, Any] = dag.notes["stage_summary"]
    if "storage_ledger" in summary and (
        layout.weight_scale != 1 or layout.activation_scale != 1
    ):
        summary = price_stages(
            summary,
            summary["storage_ledger"],
            layout.weight_scale,
            layout.activation_scale,
        )
        layout = replace(layout, activation_scale=1.0, weight_scale=1.0)
    unfused: float | None = summary.get("unfused_bytes")
    if unfused is None:
        unfused = sum(op["bytes"] for op in summary["rec"].values())
    costs: list[tuple[float, float]] = summary["stages"]
    serial: list[float] = summary["stage_serial_steps"]
    ratios: list[float] = summary["stage_bwd_ratios"]
    hits: list[float] = summary["stage_l2_hits"]
    reads: list[float] = layout.parameter_reads(dag)
    if repetitions > 1:
        # A fused stage can reference a shared root more than once. Its cold
        # footprint is the union, even if other stages read that root too.
        warm: list[float] | None = summary.get("stage_parameter_bytes")
        if warm is None and "storage_ledger" in summary:
            warm = summary["storage_ledger"]["stage_weights"]
        if warm is None:
            roots: list[dict[int, float]] = [{} for _ in costs]
            for index, node in enumerate(dag.nodes):
                stage: int = node.attrs.get("stage_index", index)
                for key, amount in node.attrs.get("param_root_bytes", {}).items():
                    roots[stage][key] = max(roots[stage].get(key, 0.0), amount)
            warm = [sum(row.values()) for row in roots]
        hits = [*hits, *(warm * (repetitions - 1))]
        costs = costs * repetitions
        serial = serial * repetitions
        ratios = ratios * repetitions
        reads *= repetitions
    return summary, native.Trace(
        costs,
        minimum_io=summary["Q_min_io_bytes"],
        unfused_bytes=unfused * repetitions,
        kernels=summary["n_kernels"] * repetitions,
        serial_steps=serial,
        backward_ratios=ratios,
        cache_hits=hits,
        parameter_bytes=summary["unique_param_bytes"],
        peak_activation_bytes=summary["max_stage_act_bytes"],
        max_reuse=summary["max_param_reuse"] * repetitions,
        parameter_reads=reads,
        weight_scale=layout.weight_scale,
        activation_scale=layout.activation_scale,
    )


def stage_target(gpu: Any, layout: StorageLayout) -> native.Machine:
    if isinstance(gpu, ConstraintIR) or uses_gpu_rates(gpu):
        return analysis.stage_target(*rate_channel(gpu, layout.key))
    throughput: float = (
        gpu.peak_flops(layout.key) if hasattr(gpu, "peak_flops") else gpu.F
    )
    return stage_machine(gpu, throughput, gpu.BW)


def estimate_stages(
    dag: ComputeDAG, gpu: Any, layout: StorageLayout
) -> native.Estimate:
    """Compatibility entry point for callers that request numerical estimates only."""
    return analysis.check(
        stage_trace(dag, layout), stage_target(gpu, layout), stage_policy()
    ).estimate
