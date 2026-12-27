"""The starter-code boundary distinguishes selected schedules from editable examples."""

from __future__ import annotations

import ast
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    auto_optimize_operator,
    compare_host_device_stacks,
    compile_constraints,
    forge_iterate,
    format_forge_report,
    plan_launch_strategy,
    synthesize_kernel_scaffold,
)
from proofline.config import use_config

_TINY: dict[str, Any] = {"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 1}}}}


@pytest.mark.parametrize(
    "family",
    ["gemm", "fused_mlp", "attention", "moe", "reduction", "recurrent_megakernel"],
)
def test_empty_domain_has_diagnostics_instead_of_a_placeholder(family: str) -> None:
    target: ConstraintIR = compile_constraints("h100", config=_TINY)
    report: dict[str, Any] = synthesize_kernel_scaffold(family, target)
    assert report["status"] == "unplaced"
    assert report["constraint_revision"] == target.revision()
    assert report["code"] is report["launch_plan"] is report["estimate_scope"] is None
    assert report["schedule_summary"] == {}
    assert report["problem"] and report["n_feasible"] == 0
    assert (
        report["n_candidates_evaluated"]
        == sum(report["rejection_histogram"].values())
        > 0
    )
    text: str = format_forge_report(report)
    assert f"No feasible {family} schedule" in text
    assert "exec_floor=" not in text
    assert all(
        f"{key}={count}" in text for key, count in report["rejection_histogram"].items()
    )


def test_overrides_preserve_editing_but_only_price_an_admitted_base() -> None:
    overrides: dict[str, int] = {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 16}
    tiny: ConstraintIR = compile_constraints("h100", config=_TINY)
    starter: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", tiny, config_overrides=overrides
    )
    assert starter["status"] == "override"
    assert starter["launch_plan"] is starter["estimate_scope"] is None
    assert starter["static_audit"]["smem_within_cta_cap"] is None
    assert "Explicit starter override" in format_forge_report(starter)
    ast.parse(starter["code"])
    assert "'BLOCK_M': 16" in starter["code"]
    assert starter["code"].count("triton.Config(") == 1
    cuda: dict[str, Any] = synthesize_kernel_scaffold("gemm", tiny, backend="cuda")
    assert cuda["code"] is None
    edited: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", "h100", backend="cuda", config_overrides=overrides
    )
    assert edited["status"] == "override"
    assert edited["launch_plan"] and edited["estimate_scope"] == "base_schedule"
    assert "Starter tile: BM=16" in edited["code"]
    assert "estimates refer to the base schedule" in format_forge_report(edited)


def test_detached_target_drives_all_forge_queries_and_prices() -> None:
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"formats": {"bf16": {"aliases": ["lab-bf16"]}}}}
    )
    with use_config(_TINY):
        scaffold: dict[str, Any] = synthesize_kernel_scaffold(
            "gemm", target, dtype="lab-bf16"
        )
        assert scaffold["status"] == "scheduled"
        assert "exec_floor=" in format_forge_report(scaffold)
        for report in (
            scaffold,
            scaffold["launch_plan"],
            plan_launch_strategy(1.0, target),
            compare_host_device_stacks(1.0, target, dtype="lab-bf16"),
            forge_iterate(1.0, target),
        ):
            assert report["constraint_revision"] == target.revision()
        assert synthesize_kernel_scaffold("gemm", "h100")["status"] == "unplaced"
        with pytest.raises(
            ValueError, match="No feasible gemm schedule.*smem_cta_limit"
        ):
            auto_optimize_operator({"mode": "family", "family": "gemm"}, "h100")
