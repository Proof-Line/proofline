"""Cross-check the streaming predicate partition against the complete materialized domain."""

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, Any

import pytest

from proofline import prove_schedule_z3
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.scheduling.gemm_domain import prepare_gemm_planner
from proofline.scheduling.policies import GemmBackend, GemmPolicy, resolve_policy

if TYPE_CHECKING:
    from proofline._native.gemm_search import GemmDomain, GemmPlanner

Point = tuple[float, float, int, float]


@pytest.mark.parametrize(
    ("policy", "backend"),
    [("gemm", "model"), ("gemm", "triton"), ("gemm", "cuda"), ("gemm_legacy", "model")],
)
def test_predicate_partition_retains_each_class_optimum(policy: str, backend: GemmBackend) -> None:
    # Keep the independent full-materialization oracle small through real resource
    # limits. The generated case still derives its axes from the environment.
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "devices": {"h100": {"smem_per_sm_kb": 16, "tau_graph": 1e-8}},
                "architectures": {"sm90": {"max_threads_per_cta": 128}},
            }
        },
    )
    planner: GemmPlanner = prepare_gemm_planner(target, "bf16", resolve_policy(policy, GemmPolicy))
    shape: tuple[int, int, int] = (96, 128, 256)
    full: GemmDomain = planner.feasibility(*shape, 1, 255, 0.0, 0.0, None, backend)
    points: list[Point] = full.points()
    times: list[float] = sorted({point[0] for point in points})
    # Deliberately put the individual lower bounds inside the latency range.
    # A reduction on just their maximum would give spurious smaller cores.
    walls: tuple[float, float, float] = (
        times[len(times) // 2],
        math.nextafter(times[0], math.inf),
        times[len(times) // 4],
    )
    deadline: float = times[3 * len(times) // 4]
    threshold: float = 25.0

    def signature(point: Point) -> tuple[bool, ...]:
        time, shared, regs, occupancy = point
        return (
            *(time >= wall for wall in walls),
            shared * 1024 <= target.limits.smem_per_cta,
            regs <= min(255, target.limits.max_registers_per_thread),
            occupancy >= threshold,
            time <= deadline,
        )

    def objective(point: Point) -> tuple[float, float]:
        return point[0], -point[3]

    expected: dict[tuple[bool, ...], tuple[float, float]] = {}
    for point in points:
        key: tuple[bool, ...] = signature(point)
        score: tuple[float, float] = objective(point)
        expected[key] = min(expected.get(key, score), score)
    assert 5 <= len(expected) < len(points)
    partition: GemmDomain = planner.certificate(*shape, 1, 255, threshold, walls, deadline, backend)
    assert partition.attempted == full.attempted
    assert partition.histogram == full.histogram
    assert partition.feasible == len(points)
    assert len(partition) == len(expected)
    assert {signature(p): objective(p) for p in partition.points()} == expected
    assert set(partition.points()) <= set(points)
    if backend != "model":
        proof: dict[str, Any] = prove_schedule_z3(
            *shape,
            device=target,
            backend=backend,
            dtype="bf16",
            min_occupancy_pct=0.0,
            max_regs_per_thread=255,
        )
        assert proof["backend"] == backend
        assert proof["n_domain_candidates"] == len(points)
        floor: float = max(proof["walls_us"].values())
        assert min(objective(p) for p in points if p[0] >= floor) == (
            proof["witness_est_us_exact"],
            -proof["witness_occupancy_pct_exact"],
        )


def test_latency_occupancy_conflict_and_one_ulp_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("z3")
    # The fastest RTX 5090 schedule in the archived policy has low occupancy.
    # A 50% minimum leaves a slower optimum. Both goals are achievable alone.
    target: ConstraintIR = compile_constraints("rtx5090_measured")
    shape: tuple[int, int, int] = (192, 2304, 5120)
    planner: GemmPlanner = prepare_gemm_planner(
        target, "bf16", resolve_policy("gemm_legacy", GemmPolicy)
    )
    domain: GemmDomain = planner.feasibility(*shape, 1, 255, 0.0, 0.0, None)
    points: list[Point] = domain.points()
    latency, neg_occupancy = min((p[0], -p[3]) for p in points if p[3] >= 50)
    assert min(p[0] for p in points) < latency

    def certify(deadline: float) -> dict[str, Any]:
        return prove_schedule_z3(
            *shape,
            device=target,
            dtype="bf16",
            policy="gemm_legacy",
            min_occupancy_pct=50,
            max_regs_per_thread=255,
            target_us=deadline,
        )

    proof: dict[str, Any] = certify(latency)
    assert proof["solver"] == "z3"
    assert proof["status"] == "SAT"
    assert proof["constraint_revision"] == target.revision()
    assert proof["n_domain_candidates"] == len(points)
    assert proof["n_domain_attempted"] == len(points) + sum(proof["rejection_histogram"].values())
    assert 1 < proof["n_domain_representatives"] <= 128
    assert proof["witness_est_us_exact"] == latency
    assert proof["witness_occupancy_pct_exact"] == -neg_occupancy
    below: float = math.nextafter(latency, 0.0)
    excluded: dict[str, Any] = certify(below)
    assert excluded["status"] == "UNSAT"
    assert {
        "requested_target_latency",
        "min_occupancy_requirement",
        "enumerated_tile_schedule_domain",
    } <= set(excluded["unsat_core"])
    monkeypatch.setitem(sys.modules, "z3", None)
    fallback: dict[str, Any] = certify(latency)
    assert fallback == {**proof, "solver": "static_fallback"}
    assert certify(below)["status"] == "UNSAT"
