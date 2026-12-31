"""Trial identity, codegen and timing must come from the same physical query."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline import (
    GPU_PRESETS,
    OperatorOptSession,
    auto_optimize_operator,
    mutate_kernel_from_evidence,
    synthesize_kernel_scaffold,
)
from proofline.compiler.forge.policy import TUNING
from proofline.compiler.tuning.neighbors import _moves, _schedule_moves, merge_configs
from proofline.compiler.tuning.search import schedule_coordinates
from proofline.config import use_config
from proofline.scheduling.moe import solve_moe_grouped_gemm_schedule
from proofline.scheduling.schedule_solver import solve_gemm_schedule


def test_named_cuda_skeleton_is_not_a_launchable_symbol() -> None:
    template = synthesize_kernel_scaffold(
        "reduction",
        "h100",
        backend="cuda",
        op_kind="softmax",
        num_rows=32,
        hidden_dim=128,
    )
    assert template["cuda"]["symbol"] and template["cuda"]["requires_device_body"]
    assert template["entry_point"] is None


def test_query_budget_compiler_grant_and_pressure_survive_feedback(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "session.json"
    shape: dict[str, Any] = {"m": 512, "n": 512, "k": 512}
    with use_config({"defaults": {"forge": {"max_regs": 67}}}):
        session: OperatorOptSession = OperatorOptSession.create(
            path, {"family": "gemm", **shape}, "h100", dtype="bf16", max_rounds=20
        )
        proposals: list[dict[str, Any]] = session.next_batch(12)
        seed: dict[str, Any] = next(
            row for row in proposals if row["strategy"] == "solver_optimal_triton"
        )
        for row in proposals:
            if row["backend"] not in ("triton", "cuda"):
                continue
            ceiling: int = row["config"]["max_regs_per_thread"]
            direct: dict[str, Any] = synthesize_kernel_scaffold(
                "gemm",
                "h100",
                dtype="bf16",
                backend=row["backend"],
                max_regs_per_thread=ceiling,
                **shape,
            )
            assert row["requested_max_regs"] == ceiling <= 67
            assert row["maxnreg"] == direct["maxnreg"]
            assert (
                row["regs_per_thread"]
                == direct["schedule_summary"]["est_regs_per_thread"]
            )
            assert row["code"] == direct["code"]
            expected = (
                "launch_proofline_gemm"
                if row["backend"] == "triton"
                else "proofline_gemm_kernel"
            )
            assert row["config"]["entry_point"] == direct["entry_point"] == expected
            assert expected in row["code"]
    assert seed["regs_per_thread"] < seed["maxnreg"] == 64
    with use_config({"defaults": {"forge": {"max_regs": 40}}}):
        resumed: OperatorOptSession = OperatorOptSession.load(path)
        resumed.observe(
            [
                {
                    "trial_key": seed["trial_key"],
                    "measured_us": 100.0,
                    "parity_passed": False,
                    "error_report": {
                        "summary": {"primary_root_cause": "TF32_MANTISSA_TRUNCATION"}
                    },
                }
            ]
        )
        child: dict[str, Any] = next(
            row
            for row in resumed.state["candidates"].values()
            if row.get("parent_id") == seed["candidate_id"]
        )
        assert (
            child["config"]["max_regs_per_thread"] == child["requested_max_regs"] == 67
        )
        assert child["config"]["entry_point"] == seed["config"]["entry_point"]
        assert child["maxnreg"] == 64 and "maxnreg=64" in child["code"]
        assert child["regs_per_thread"] < child["maxnreg"]
        assert child["config"]["allow_tf32"] is False


def test_legacy_sparse_spec_preserves_worker_keys_and_signatures(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "legacy.json"
    session: OperatorOptSession = OperatorOptSession.create(
        path, {"family": "gemm", "m": 64, "n": 256, "k": 512}, "h100"
    )
    del session.state["spec"]["batch"]
    trial: dict[str, Any] = session.next_batch(1, explore_neighbors=False)[0]
    del session.state["family_query"], session.state["constraint_ir"]
    session.save()
    with use_config({"defaults": {"forge": {"batch": 4}}}):
        resumed: OperatorOptSession = OperatorOptSession.load(path)
        assert resumed.state["spec"]["batch"] == 1
        assert (
            resumed.next_batch(1, explore_neighbors=False)[0]["trial_key"]
            == trial["trial_key"]
        )
        observation: dict[str, Any] = {
            "trial_key": trial["trial_key"],
            "measured_us": 50.0,
            "parity_passed": True,
        }
        assert resumed.observe([observation])["accepted"] == 1
    again: OperatorOptSession = OperatorOptSession.load(path)
    assert again.observe([observation])["accepted"] == 0
    assert (
        again.state["candidates"][trial["candidate_id"]]["config_signature"]
        == trial["config_signature"]
    )
    assert len(again.state["trials"]) == 1
    assert "max_regs_per_thread" not in merge_configs("gemm", {}, {}, {})


def test_moe_histogram_owns_emitted_panels_and_active_weight_traffic() -> None:
    device = GPU_PRESETS["h100"]
    traffic: list[float] = []
    work: list[float] = []
    panels: list[list[dict[str, Any]]] = []
    for counts in ([2] + [0] * 7, [1, 1] + [0] * 6):
        shape: dict[str, Any] = {
            "num_experts": 8,
            "total_tokens": 2,
            "top_k_experts": 1,
            "hidden_dim": 2048,
            "ffn_dim": 8192,
            "skew_factor": 1.25,
            "routing_counts": counts,
        }
        plan: dict[str, Any] = auto_optimize_operator(
            {"family": "moe", **shape}, device, dtype="bf16"
        )
        seed: dict[str, Any] = next(
            row
            for row in plan["surviving_candidates"]
            if row["strategy"] == "solver_optimal_triton"
        )
        scaffold: dict[str, Any] = synthesize_kernel_scaffold(
            "moe", device, dtype="bf16", backend="triton", **shape
        )
        assert seed["code"] == scaffold["code"]
        assert seed["predicted_wall_us"] == pytest.approx(
            scaffold["launch_plan"]["recommended_wall_us"], abs=0.0001
        )
        assert seed["requested_max_regs"] is None
        traffic.append(seed["t_memory_us"])
        work.append(seed["t_compute_us"])
        reference: dict[str, Any] = solve_moe_grouped_gemm_schedule(
            **shape,
            dtype="bf16",
            device=device,
            gated_mlp=True,
            weight_dtype=None,
            max_regs_per_thread=seed["config"]["max_regs_per_thread"],
            backend="triton",
            top_k=TUNING["default"].autotune_limit,
        )
        moves = [
            schedule_coordinates(row)
            for _, row in _schedule_moves("moe", seed["config"], device, "bf16", shape)
        ]
        assert moves == [
            schedule_coordinates(row)
            for row in reference["top_candidates"]
            if row["schedule_kind"] == "persistent_grouped_gemm"
        ]
        panels.append(moves)
        counts.clear()
        assert sum(plan["spec"]["routing_counts"]) == 2
    assert panels[0] != panels[1]
    # Two assignments do equal work, but only the second histogram loads two weight sets.
    assert work[1] == pytest.approx(work[0], rel=0.01)
    assert traffic[1] == pytest.approx(2 * traffic[0], rel=0.01)


def test_cuda_neighbors_and_wave_feedback_use_unsplit_teams() -> None:
    shape: dict[str, Any] = {"m": 16, "n": 16, "k": 2048, "batch": 1}
    seed: dict[str, Any] = {"backend": "cuda", "split_k": 4}
    with use_config({"catalogs": {"tuning": {"default": {"split_k": [1, 2, 4]}}}}):
        proposals = list(_moves("gemm", seed, {}, GPU_PRESETS["h100"], "bf16", shape))
    assert seed["split_k"] == 4
    direct: dict[str, Any] = solve_gemm_schedule(
        **shape,
        dtype="bf16",
        device=GPU_PRESETS["h100"],
        backend="cuda",
        allow_stream_k=False,
        allow_warp_spec=False,
        allow_split_k=False,
        max_regs_per_thread=255,
        top_k=TUNING["default"].autotune_limit,
    )
    assert direct["top_candidates"]
    assert [
        schedule_coordinates(row) for tag, row in proposals if tag.startswith("panel")
    ] == [schedule_coordinates(row) for row in direct["top_candidates"]]
    assert all(row.get("split_k", 1) == 1 for _, row in proposals)
    for backend, expected in (("cuda", 1), ("triton", 2)):
        result: dict[str, Any] = mutate_kernel_from_evidence(
            {"family": "gemm", **shape},
            {"backend": backend, "split_k": 1},
            "h100",
            floor_us=8.0,
            measured_us=12.0,
            schedule_hint={"wave_efficiency": 0.2},
        )
        assert result["mutated_config"]["split_k"] == expected


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_trial_and_partial_edit_keep_their_own_group_order(backend: str) -> None:
    shape: dict[str, Any] = {"m": 3072, "n": 1536, "k": 128, "batch": 1}
    seed: dict[str, Any] = {"backend": backend, "group_m": 1}
    proposals: list[dict[str, Any]] = [
        row
        for _, row in _schedule_moves("gemm", seed, GPU_PRESETS["h100"], "bf16", shape)
    ]
    assert len({row["group_m"] for row in proposals}) > 1
    leader: dict[str, Any] = proposals[0]
    changed: dict[str, Any] = next(
        row for row in proposals if row["group_m"] != leader["group_m"]
    )
    for edit in (
        changed,
        {"BLOCK_M": changed["BLOCK_M"], "BLOCK_N": changed["BLOCK_N"]},
    ):
        trial: dict[str, Any] = synthesize_kernel_scaffold(
            "gemm",
            "h100",
            dtype="bf16",
            backend=backend,
            **shape,
            config_overrides=edit,
        )
        point: dict[str, Any] = trial["domain"]["slice"]
        assert point["group_m"] == changed["group_m"]
        assert trial["config_overrides"] == edit
        if backend == "cuda":
            assert trial["cuda"]["group_m"] == point["group_m"]
        else:
            assert (
                trial["narrowed_autotune_configs"][0]["GROUP_SIZE_M"]
                == point["group_m"]
            )
