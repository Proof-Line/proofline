"""Replay portfolio decisions through the same candidate records used by AutoOpt."""

from pathlib import Path
from typing import Any

from proofline import (
    GPU_PRESETS,
    ConstraintIR,
    OperatorOptSession,
    auto_optimize_operator,
    compile_constraints,
    synthesize_kernel_scaffold,
)
from proofline.compiler.tuning.portfolio import _select_neighbors


def test_error_recipe_retains_the_only_slot() -> None:
    report: dict[str, Any] = auto_optimize_operator(
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        dtype="bf16",
        max_rel_error=0.05,
        max_candidates=1,
    )
    (winner,) = report["surviving_candidates"]
    assert (
        winner["candidate_id"]
        in report["accuracy_pareto_summary"]["injected_candidate_ids"]
    )
    assert winner["pareto_active_error"] <= 0.05
    assert winner["predicted_wall_us"] == report["predicted_best_wall_us"]
    assert winner["predicted_occupancy_pct"] > 0
    assert any(
        "DOMINATED_OUTSIDE_TOP_K" in c["prune_reasons"]
        for c in report["pruned_candidates"]
    )


def test_recalibrated_neighbors_share_target_limits_and_tie_order() -> None:
    def candidate(label: str, score: float, memory: float) -> dict[str, Any]:
        return {
            "config_signature": label,
            "calibrated_pred_us": score,
            "predicted_wall_us": 10.0 - score,
            "smem_kb": memory,
            "regs_per_thread": 64,
            "config": {"num_warps": 4},
            "backend": "triton",
        }

    candidates: list[dict[str, Any]] = [
        candidate("overflow", 1.0, 512.0),
        candidate("slow", 6.0, 4.0),
        candidate("tie", 2.0, 32.0),
        candidate("winner", 2.0, 16.0),
    ]
    picked: list[dict[str, Any]] = _select_neighbors(candidates, GPU_PRESETS["h100"], 2)
    assert [row["config_signature"] for row in picked] == ["winner", "tie"]
    assert all(0.0 < row["predicted_occupancy_pct"] <= 100 for row in picked)


def test_exhausted_dot_does_not_exclude_a_scalar_strip(tmp_path: Path) -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "architectures": {
                    "sm90": {"max_smem_per_cta_kb": 1, "max_regs_per_thread_hw": 64}
                }
            }
        },
    )
    shape: dict[str, Any] = {"m": 64, "n": 64, "k": 128}
    spec: dict[str, Any] = {"family": "gemm", **shape}
    plan: dict[str, Any] = auto_optimize_operator(spec, target, dtype="fp32")
    assert "2048 B shared, 1024 B available" in plan["unplaced_backends"]["triton"]
    winner: dict[str, Any] = plan["surviving_candidates"][0]
    reference: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", target, dtype="fp32", backend="cuda", **shape
    )
    assert winner["backend"] == "cuda"
    assert winner["code"] == reference["code"]
    assert winner["cuda"] == reference["cuda"]
    assert winner["cuda"]["dynamic_shared_bytes"] == 960
    assert winner["config"]["BLOCK_K"] == 1
    assert winner["predicted_wall_us"] == plan["model_floor_us"]

    path: Path = tmp_path / "study.json"
    session: OperatorOptSession = OperatorOptSession.create(
        path, spec, target, dtype="fp32"
    )
    assert session.status()["constraint_revision"] == target.revision()
    initial: list[dict[str, Any]] = session.next_batch(12)
    session.observe(
        [
            {
                "trial_key": trial["trial_key"],
                "measured_us": 15.0 + index,
                "parity_passed": True,
            }
            for index, trial in enumerate(initial)
        ]
    )
    batch: dict[str, Any] = OperatorOptSession.load(path).request_batch(12)
    assert batch["constraint_revision"] == target.revision()
    children: list[dict[str, Any]] = batch["proposed_candidates"]
    assert any(trial["maxnreg"] < 64 for trial in children)
    assert any(trial["config"]["BLOCK_M"] == 1 for trial in children)
    for trial in children:
        assert trial["constraint_revision"] == target.revision()
        assert trial["backend"] == "cuda" and not trial["config"].get("persistent")
        assert trial["cuda"]["dynamic_shared_bytes"] == trial["smem_kb"] * 1024 <= 1024
        assert trial["cuda"]["num_warps"] == trial["config"]["num_warps"]


def test_model_floor_includes_both_product_implementations() -> None:
    result: dict[str, Any] = auto_optimize_operator(
        {"family": "gemm", "m": 256, "n": 64, "k": 1024}, "h100", dtype="fp32"
    )
    executable: dict[str, float] = {
        row["backend"]: row["predicted_wall_us"]
        for row in result["surviving_candidates"]
        if row["strategy"] in ("solver_optimal_triton", "cuda_cute_graph")
    }
    assert result["model_floor_us"] == executable["cuda"] < executable["triton"]
