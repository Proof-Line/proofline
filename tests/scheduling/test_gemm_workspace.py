"""A caller budget changes the native split domain, not the target or the display cut."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from proofline import (
    ConstraintIR,
    compile_constraints,
    prove_schedule_z3,
    solve_gemm_schedule,
    synthesize_kernel_scaffold,
    use_config,
)
from proofline.scheduling.gemm_domain import prepare_gemm_planner

if TYPE_CHECKING:
    from proofline._native.gemm_search import GemmDomain, GemmPlanner

Report = dict[str, Any]


def test_query_intersects_physical_capacity_before_scoring_and_proof() -> None:
    # A masked two-batch product: partials store real output elements, not a padded CTA.
    m, n, k, batch = 15, 13, 96, 2
    plane: int = 4 * batch * m * n
    physical: int = 5 * plane - 1
    env: ConstraintIR = compile_constraints(
        "a100",
        config={"catalogs": {"devices": {"a100": {"usable_vram_gb": physical / 2**30}}}},
    )
    planner: GemmPlanner = prepare_gemm_planner(env, "bf16")
    open_domain: GemmDomain = planner.feasibility(m, n, k, batch, 255, 0, 0, None, "triton")
    rows: list[tuple[Report, float]] = [open_domain.candidate(i) for i in range(len(open_domain))]
    assert {row["split_k"] for row, _ in rows} == {1, 2, 3, 4}
    for bound in (3 * plane - 1, 3 * plane, 0, 6 * plane, None):
        limit: int = min(physical, bound) if bound is not None else physical
        expected = [
            (row, t) for row, t in rows if row["split_k"] == 1 or row["split_k"] * plane <= limit
        ]
        actual: GemmDomain = planner.feasibility(m, n, k, batch, 255, 0, 0, None, "triton", bound)
        assert [actual.candidate(i) for i in range(len(actual))] == expected
        query: Report = {
            "device": env,
            "batch": batch,
            "dtype": "bf16",
            "backend": "triton",
            "max_regs_per_thread": 255,
            "max_workspace_bytes": bound,
        }
        result: Report = solve_gemm_schedule(
            m, n, k, **query, top_k=1, inspect=(16, 16, 16, 2), inspect_split_k=3
        )
        proof: Report = prove_schedule_z3(m, n, k, **query, min_occupancy_pct=0.0)
        assert result["constraint_revision"] == proof["constraint_revision"] == env.revision()
        assert result["n_feasible"] == result["n_candidates_evaluated"] == len(expected)
        assert proof["n_domain_candidates"] == len(expected)
        domain: Report = result["domain"]
        for record in domain, proof:
            assert record["workspace_capacity_bytes"] == physical
            assert record["workspace_limit_bytes"] == limit
            assert record["max_workspace_bytes"] == bound
        view: Report = domain["slice"]
        assert view["workspace_bytes"] == 3 * plane
        assert view["status"] == ("feasible" if limit >= 3 * plane else "workspace")
        floor: float = max(proof["walls_us"].values())
        assert proof["witness_est_us_exact"] == min(t for _, t in expected if t >= floor)


def test_zero_budget_retains_stream_partitions_without_fixups() -> None:
    env: ConstraintIR = compile_constraints(
        "a100", config={"catalogs": {"devices": {"a100": {"sm_count": 2}}}}
    )
    # Each worker owns a complete tile at BK=16. Stream-K then communicates zero bytes.
    result: Report = solve_gemm_schedule(
        15,
        13,
        64,
        batch=2,
        dtype="bf16",
        device=env,
        max_workspace_bytes=0,
        inspect=(16, 16, 16, 2),
        inspect_mode="stream_k_persistent",
    )
    assert result["domain"]["slice"]["status"] == "feasible"
    assert result["domain"]["slice"]["workspace_bytes"] == 0
    rows: list[Report] = [*result["top_candidates"], *result["alternatives"]]
    assert any(r["schedule_kind"] == "stream_k_persistent" for r in rows)
    assert all(r["workspace_bytes"] == 0 for r in rows)


def test_explicit_replay_names_the_budget_instead_of_a_register_limit() -> None:
    axes: Report = {
        "extends": "gemm_legacy",
        "tiles": [[16, 16]],
        "block_k": [16],
        "warps": [2],
        "async_stages": [1],
        "modes": ["split_k_two_stage"],
        "split_k": [2, 3],
    }
    with use_config({"catalogs": {"schedules": {"two_trials": axes}}}):
        report: Report = solve_gemm_schedule(
            64,
            128,
            512,
            device="h100",
            policy="two_trials",
            dtype="bf16",
            max_workspace_bytes=98303,
        )
    assert report["n_candidates_evaluated"] == 2
    assert report["n_feasible"] == 1 and report["best_schedule"]["split_k"] == 2
    assert report["rejection_histogram"] == {"workspace_cap_exceeded": 1}
    assert "98303 B workspace" in report["rejected_candidates"][0]["reason"]


def test_forge_split_only_edit_uses_actual_planes_and_cached_geometry() -> None:
    args: Report = {"m": 64, "n": 128, "k": 65536, "dtype": "bf16", "backend": "triton"}
    for budget, split in [(None, 4), (98303, 2), (98304, 3), (0, 1), (98304, 3)]:
        report: Report = synthesize_kernel_scaffold(
            "gemm", "h100", **args, max_workspace_bytes=budget, config_overrides={"split_k": 3}
        )
        assert report["schedule_summary"]["split_k"] == split
        assert report["domain"]["slice"]["workspace_bytes"] == 98304
        assert report["override_in_domain"] == (budget is None or budget >= 98304)
        if report["override_in_domain"]:
            assert report["override_resources"]["workspace_bytes"] == 98304
        else:
            assert "override_resources" not in report


@pytest.mark.parametrize("value", [-1, False, 0.1])
def test_workspace_is_a_nonnegative_byte_count(value: Any) -> None:
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        solve_gemm_schedule(max_workspace_bytes=value)
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        prove_schedule_z3(max_workspace_bytes=value)
