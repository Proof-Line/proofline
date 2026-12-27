"""Reproduce allocator boundaries through the optimizer and its report consumers."""

from __future__ import annotations

from typing import Any

from torch import nn

from proofline import ConstraintIR, compile_constraints, optimize_module, use_config
from proofline.presentation.hardware_charts import _build_occupancy_cliff_series

Record = dict[str, Any]


def _local_peak(plan: Record) -> Record:
    return next(
        p for p in plan["counterfactual_plans"] if "peak_schedule_workspace_bytes" in p
    )


def test_optimizer_uses_the_same_sixteen_byte_exchange_as_admission() -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {"architectures": {"sm90": {"max_smem_per_cta_kb": 16 / 1024}}}
        },
    )
    policy: Record = {"threads": [64], "splits": [1]}
    with use_config({"catalogs": {"nongemm": {"reduction": policy}}}):
        plan: Record = optimize_module(
            nn.LayerNorm(1024), (4, 1024), gpu=target, dtype="fp32", depth="warp"
        )
    (norm,) = plan["non_gemm_schedules"]["reduction"]
    row: Record = norm["best_schedule"]
    snap: Record = plan["arch_capability_snapshot"]
    assert row["shared_bytes"] == snap["representative_shared_bytes"] == 16
    # The old presentation-only field remains readable, even at its rounding boundary.
    assert row["staged_smem_kb"] == snap["representative_smem_kb"] == 0.02
    chart: Record = _build_occupancy_cliff_series(plan)
    assert chart["shared_bytes"] == 16 and "16 B SMEM" in chart["label"]
    point: Record = next(
        r for r in chart["points"] if r["regs"] == row["est_regs_per_thread"]
    )
    assert point["ctas"] == row["active_ctas_per_sm"] > 0


def test_stream_k_assignment_keeps_workspace_bytes_before_display_rounding() -> None:
    plan: Record = optimize_module(
        nn.Linear(1024, 64), (256, 1024), gpu="h100", dtype="fp32", depth="warp"
    )
    (job,) = plan["kernel_schedules"]
    (assignment,) = plan["schedule_assignments"]
    best: Record = job["best_schedule"]
    assert best["schedule_kind"] == "stream_k_persistent"
    assert best["workspace_bytes"] == assignment["workspace_bytes"] == 65536
    assert best["split_k_workspace_mib"] == assignment["split_k_workspace_mib"] == 0.062
    peak: Record = _local_peak(plan)
    assert peak["peak_schedule_workspace_bytes"] == 65536
    assert peak["peak_schedule_workspace_mb_raw"] == 65536 / 1e6


def test_workspace_is_visible_even_without_a_product_in_the_graph() -> None:
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"BW": 1.0e12}}}}
    )
    plan: Record = optimize_module(
        nn.Softmax(-1), (4, 16384), gpu=target, dtype="fp32", depth="kernel"
    )
    assert plan["schedule_assignments"] == []
    (schedule,) = plan["non_gemm_schedules"]["reduction"]
    row: Record = schedule["best_schedule"]
    assert row["split_row"] > 1
    peak: Record = _local_peak(plan)
    assert peak["peak_schedule_workspace_bytes"] == row["workspace_bytes"] > 0
    assert peak["peak_schedule_workspace_mb_raw"] == row["workspace_bytes"] / 1e6
