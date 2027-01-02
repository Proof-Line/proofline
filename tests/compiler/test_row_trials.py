"""Reproduce the two independent physical interventions in examples/physical_rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    auto_optimize_operator,
    compile_constraints,
    solve_fused_reduction_schedule,
    synthesize_kernel_scaffold,
    use_config,
)
from proofline.compiler.tuning.search import schedule_coordinates

Record = dict[str, Any]
EXAMPLES: Path = Path(__file__).resolve().parents[2] / "examples/physical_rows"
SHAPE: Record = {"op_kind": "rmsnorm", "num_rows": 4, "hidden_dim": 16384}


def _environment(name: str) -> ConstraintIR:
    config: Path | None = None if name == "stock" else EXAMPLES / f"{name}.toml"
    return compile_constraints("h100", config=config)


def test_capacity_changes_the_domain_and_bandwidth_changes_the_ranking() -> None:
    targets: list[ConstraintIR] = [
        _environment(name) for name in ("stock", "low-bandwidth", "one-warp")
    ]
    assert len({target.revision() for target in targets}) == 3
    for lowering in ("any", "triton"):
        stock, slow, narrow = [
            solve_fused_reduction_schedule(
                **SHAPE, device=target, dtype="bf16", lowering=lowering, top_k=1
            )
            for target in targets
        ]
        assert stock["domain"] == slow["domain"]
        assert stock["n_feasible"] == slow["n_feasible"] > narrow["n_feasible"] > 0
        assert narrow["domain"]["threads"] == [32]
        assert narrow["best_schedule"]["num_warps"] == 1
        assert stock["best_schedule"]["split_row"] == 1
        assert slow["best_schedule"]["split_row"] == 10
        for result in (stock, slow, narrow):
            assert result["n_candidates_evaluated"] == result["n_feasible"]


@pytest.mark.parametrize("environment", ["stock", "low-bandwidth", "one-warp"])
def test_row_override_reprices_its_own_chain_and_workspace(environment: str) -> None:
    target: ConstraintIR = _environment(environment)
    report: Record = solve_fused_reduction_schedule(
        **SHAPE, device=target, dtype="bf16", lowering="triton", top_k=1
    )
    schedules: list[Record] = [
        row for row in report["regime_comparison"].values() if row is not None
    ]
    # A query for one recommendation still leaves the other implementation
    # available to an editor. The trials have different synchronization needs.
    assert len(schedules) == 2
    for row in schedules:
        edit: Record = schedule_coordinates(row)
        trial: Record = synthesize_kernel_scaffold(
            "reduction",
            ConstraintIR.from_dict(target.to_dict()),
            **SHAPE,
            dtype="bf16",
            backend="triton",
            config_overrides=edit,
        )
        assert trial["constraint_revision"] == target.revision()
        assert trial["override_in_domain"]
        assert trial["estimate_scope"] == "admitted_geometry"
        assert trial["schedule_summary"] == row
        split: int = row["split_row"]
        chain: Record = trial["launch_plan"]
        assert chain["num_kernels_in_chain"] == (2 if split > 1 else 1)
        assert chain["kernel_exec_floor_us"] == row["est_effective_us"]
        assert row["est_effective_us"] == row["estimated_seconds"] * 1e6
        assert trial["override_resources"] == {
            "shared_bytes": row["shared_bytes"],
            "registers": row["est_regs_per_thread"],
            "workspace_bytes": 4 * split * 4 if split > 1 else 0,
        }
        if split > 1:
            assert row["merge_cta_count"] == 4 * split
            assert (
                row["chunk_hidden_dim"] * (split - 1) + row["tail_hidden_dim"] == 16384
            )
            assert f"SPLITS={split}," in trial["code"]
            assert all(
                not regime["feasible"]
                for regime in chain["regimes"]
                if regime["regime"] == "persistent_megakernel"
            )


def test_a_sixteen_byte_exchange_is_an_executable_offer() -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {"architectures": {"sm90": {"max_smem_per_cta_kb": 16 / 1024}}}
        },
    )
    policy: Record = {"threads": [128], "splits": [1]}
    with use_config({"catalogs": {"nongemm": {"reduction": policy}}}):
        plan: Record = auto_optimize_operator(
            {"family": "reduction", **SHAPE, "hidden_dim": 1024}, target, dtype="bf16"
        )
    (trial,) = [
        row
        for row in plan["surviving_candidates"]
        if row["strategy"] == "solver_optimal_triton"
    ]
    assert trial["smem_kb"] * 1024 == 16
    assert trial["static_audit"]["smem_within_cta_cap"]
    assert trial["config"]["num_warps"] == 4
    assert trial["predicted_occupancy_pct"] > 0
    assert trial["config"]["split_row"] == 1


def test_editable_cuda_contracts_and_runnable_kernels_stay_distinct() -> None:
    plan: Record = auto_optimize_operator(
        {"family": "reduction", **SHAPE}, "h100", dtype="bf16", max_candidates=1
    )
    (winner,) = plan["surviving_candidates"]
    assert winner["backend"] == "triton"
    (template,) = [row for row in plan["pruned_candidates"] if row["backend"] == "cuda"]
    assert template["cuda"]["requires_device_body"]
    assert template["prune_reasons"] == ["REQUIRES_DEVICE_BODY(family_skeleton)"]
    assert "template<class TileBody>" in template["code"]
    executable: Record = auto_optimize_operator(
        {"family": "gemm", "m": 256, "n": 64, "k": 1024}, "h100", dtype="fp32"
    )
    (cuda,) = [
        row for row in executable["surviving_candidates"] if row["backend"] == "cuda"
    ]
    assert not cuda["cuda"]["requires_device_body"]
    assert cuda["cuda"]["implementation"] == "portable_fma"
