"""AutoLoop must price the requested implementation, not a row in a printed shortlist."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    compile_constraints,
    prune_and_rank_candidates,
    use_config,
)
from proofline.experiments.optimization.schedules import (
    _extract_schedule_ws_mb,
    _workspace_limit,
)

Record = dict[str, Any]
_SLOW: Path = (
    Path(__file__).resolve().parents[2] / "examples/physical_rows/low-bandwidth.toml"
)


def _offer(
    target: ConstraintIR,
    kind: str,
    problem: Record,
    config: Record,
    *,
    limit: int | None = None,
    dtype: str = "bf16",
) -> Record:
    result: Record = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100000.0},
        [
            {
                "id": "physical_trial",
                "kind": kind,
                "problem": problem,
                "config": config,
                "standalone_kernel": True,
            }
        ],
        gpu=target,
        dtype=dtype,
        memory_budget_mb=limit / 1e6 if limit is not None else None,
        max_regs_per_thread=255,
    )
    assert result["constraint_revision"] == target.revision()
    (trial,) = result["kept"] + result["pruned"]
    return trial


def test_row_workspace_matches_the_byte_boundary_and_falls_back_to_single_owner() -> (
    None
):
    target: ConstraintIR = compile_constraints("h100", config=_SLOW)
    problem: Record = {"num_rows": 4, "hidden_dim": 16384, "op_kind": "rmsnorm"}
    config: Record = {
        "lowering": "triton",
        "split_row": 10,
        "num_warps": 2,
        "iteration_elements": 128,
        "chunk_hidden_dim": 1640,
        "vector_elems": 2,
    }
    with use_config({"defaults": {"optimization_tiles": {"selector_pool_size": 1}}}):
        tight: Record = _offer(target, "reduction", problem, config, limit=159)
        exact: Record = _offer(target, "reduction", problem, config, limit=160)
        single: Record = _offer(
            target, "reduction", problem, {"lowering": "triton"}, limit=1
        )
    assert tight["prune_reason"] == "PRUNED_EXCEEDS_MEMORY_BUDGET"
    assert "0.000159" in tight["prune_detail"]
    assert exact["feasible"] and exact["metrics"]["split_row"] == 10
    for offer in (tight, exact):
        assert offer["est_mem_mb_raw"] == 160 / 1e6
        assert offer["metrics"]["workspace_bytes"] == 160
        assert offer["metrics"]["lowering"] == "triton"
    assert single["metrics"]["split_row"] == 1 and single["est_mem_mb_raw"] == 0
    assert (
        _extract_schedule_ws_mb({"workspace_bytes": 160, "split_k_workspace_mib": 0.0})
        == 160 / 1e6
    )
    assert _extract_schedule_ws_mb({"split_k_workspace_mib": 1.0}) == 2**20 / 1e6


def test_row_exchange_uses_raw_bytes_not_display_kib() -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {"architectures": {"sm90": {"max_smem_per_cta_kb": 16 / 1024}}}
        },
    )
    row: Record = _offer(
        target,
        "reduction",
        {"op_kind": "rmsnorm", "num_rows": 128, "hidden_dim": 1024},
        {"lowering": "triton", "split_row": 1, "num_warps": 4},
    )
    assert row["feasible"] and row["metrics"]["shared_bytes"] == 16
    assert row["metrics"]["staged_smem_kb"] * 1024 > 16


def test_emitter_width_and_alias_come_from_saved_target_while_price_is_calibrated() -> (
    None
):
    config: Record = {
        "BLOCK_M": 16,
        "BLOCK_N": 16,
        "BLOCK_K": 16,
        "num_stages": 1,
        "num_warps": 2,
    }
    problem: Record = {"M": 7, "N": 9, "K": 12}
    for capacity in (2047, 2048):
        ir: ConstraintIR = compile_constraints(
            "h100",
            config={
                "catalogs": {
                    "formats": {"fp32": {"storage_bytes": 1, "aliases": ["trial32"]}},
                    "architectures": {"sm90": {"max_smem_per_cta_kb": capacity / 1024}},
                }
            },
        )
        row: Record = _offer(
            ConstraintIR.from_dict(ir.to_dict()),
            "triton_config",
            problem,
            config,
            dtype="trial32",
        )
        assert row["metrics"]["shared_bytes"] == 2048
        if capacity == 2047:
            assert row["prune_reason"] == "PRUNED_INFEASIBLE_SMEM"
        else:
            assert (
                row["feasible"]
                and row["metrics"]["traffic_bytes"] == 7 * 12 + 12 * 9 + 7 * 9
            )


def test_triton_output_exchange_and_fragment_team_are_physical_limits() -> None:
    ir: ConstraintIR = compile_constraints(
        "h100",
        config={"catalogs": {"architectures": {"sm90": {"max_smem_per_cta_kb": 8}}}},
    )
    problem: Record = {"M": 128, "N": 128, "K": 512}
    config: Record = {
        "BLOCK_M": 64,
        "BLOCK_N": 64,
        "BLOCK_K": 16,
        "num_stages": 1,
        "num_warps": 4,
    }
    single: Record = _offer(ir, "triton_config", problem, config)
    split: Record = _offer(ir, "triton_config", problem, {**config, "split_k": 2})
    assert (
        single["metrics"]["stage_bytes"] == 4096
        and single["metrics"]["shared_bytes"] == 8192
    )
    assert split["prune_reason"] == "PRUNED_INFEASIBLE_SMEM"
    assert split["metrics"]["exchange_bytes"] == 16384
    excessive: Record = _offer(
        ir, "triton_config", problem, {**config, "BLOCK_M": 16, "BLOCK_N": 16}
    )
    assert excessive["prune_reason"] == "PRUNED_INVALID_TRITON_CONFIG"
    assert excessive["metrics"]["max_warps"] == 2


def test_masked_deep_and_high_split_trials_pay_for_their_complete_storage() -> None:
    ir: ConstraintIR = compile_constraints("h100")
    problem: Record = {"M": 7, "N": 9, "K": 12, "batch": 2}
    config: Record = {
        "BLOCK_M": 16,
        "BLOCK_N": 16,
        "BLOCK_K": 32,
        "num_warps": 2,
        "num_stages": 17,
    }
    deep: Record = _offer(ir, "triton_config", problem, config)
    assert deep["feasible"] and deep["metrics"]["shared_bytes"] == 17 * 32 * 32 * 2
    size: int = 65 * 7 * 9 * 2 * 4
    split: Record = _offer(
        ir,
        "triton_config",
        {**problem, "K": 4096},
        {**config, "SPLIT_K": 65},
        limit=size,
    )
    assert split["feasible"] and split["metrics"]["workspace_bytes"] == size
    tight: Record = _offer(
        ir,
        "triton_config",
        {**problem, "K": 4096},
        {**config, "SPLIT_K": 65},
        limit=size - 1,
    )
    assert tight["prune_reason"] == "PRUNED_EXCEEDS_MEMORY_BUDGET"
    assert tight["metrics"]["workspace_limit_bytes"] == size - 1
    assert tight["metrics"]["workspace_bytes"] == size


@pytest.mark.parametrize(
    ("kind", "problem", "config", "workspace"),
    [
        (
            "gemm",
            {"M": 77, "N": 139, "K": 512},
            {
                "BLOCK_M": 16,
                "BLOCK_N": 16,
                "BLOCK_K": 16,
                "num_warps": 2,
                "num_stages": 1,
                "split_k": 5,
                "backend": "triton",
            },
            214060,
        ),
        (
            "gemm",
            {"M": 128, "N": 128, "K": 1024},
            {
                "BLOCK_M": 8,
                "BLOCK_N": 16,
                "BLOCK_K": 8,
                "num_warps": 3,
                "num_stages": 3,
                "backend": "cuda",
            },
            0,
        ),
        (
            "attention",
            {"q_len": 3, "kv_len": 4096, "head_dim": 64, "num_q_heads": 8},
            {
                "Br": 16,
                "Bc": 64,
                "num_warps": 4,
                "num_stages": 1,
                "split_kv": 3,
                "backend": "triton",
            },
            18720,
        ),
        (
            "moe",
            {},
            {
                "BLOCK_M": 16,
                "BLOCK_N": 16,
                "BLOCK_K": 16,
                "num_warps": 1,
                "num_stages": 1,
                "backend": "triton",
            },
            0,
        ),
    ],
)
def test_select_before_ranking(
    kind: str, problem: Record, config: Record, workspace: int
) -> None:
    target: ConstraintIR = compile_constraints("h100")
    with use_config({"defaults": {"optimization_tiles": {"selector_pool_size": 1}}}):
        row: Record = _offer(target, kind, problem, config, limit=max(1, workspace))
        assert row["feasible"], row
        assert row["est_mem_mb_raw"] == workspace / 1e6
        assert row["metrics"].items() >= config.items()
        if workspace:
            rejected: Record = _offer(
                target, kind, problem, config, limit=workspace - 1
            )
            assert rejected["prune_reason"] == "PRUNED_EXCEEDS_MEMORY_BUDGET"
            assert rejected["metrics"]["workspace_bytes"] == workspace


def test_explicit_schedule_policy_keeps_its_team_restriction() -> None:
    with use_config({"catalogs": {"schedules": {"gemm": {"warps": [1]}}}}):
        row: Record = _offer(
            compile_constraints("h100"),
            "gemm",
            {"M": 128, "N": 128, "K": 512},
            {
                "BLOCK_M": 16,
                "BLOCK_N": 16,
                "BLOCK_K": 16,
                "num_warps": 2,
                "num_stages": 1,
                "backend": "triton",
            },
        )
    assert row["prune_reason"] == "PRUNED_UNMATCHED_OR_INFEASIBLE_CONFIG"


@pytest.mark.parametrize("size", [5, 64, 160, 249, 119537, 1 << 40])
def test_decimal_workspace_integer_boundary(size: int) -> None:
    mb: float = size / 1e6
    assert _workspace_limit(math.nextafter(mb, 0), {}) == size - 1
    assert _workspace_limit(mb, {}) == size
    assert _workspace_limit(math.nextafter(mb, math.inf), {}) == size
    assert _workspace_limit(mb, {"max_workspace_bytes": 0}) == 0


def test_reselection_intersects_global_candidate_and_exact_byte_allowances() -> None:
    target: ConstraintIR = compile_constraints("h100", config=_SLOW)
    problem: Record = {"num_rows": 4, "hidden_dim": 16384, "op_kind": "rmsnorm"}
    candidates: list[Record] = [
        {
            "id": name,
            "kind": "reduction",
            "problem": problem,
            "standalone_kernel": True,
            "memory_budget_mb": mb,
            "config": {"lowering": "triton", **pins},
        }
        for name, mb, pins in [
            ("global", 1.0, {"max_workspace_bytes": 1024}),
            ("local", math.nextafter(64 / 1e6, 0), {}),
            ("integer", 1.0, {"max_workspace_bytes": 48}),
            ("zero", 0.0, {}),
            ("pinned", 1.0, {"split_row": 10}),
        ]
    ]
    with use_config({"defaults": {"optimization_tiles": {"selector_pool_size": 1}}}):
        report: Record = prune_and_rank_candidates(
            {"T_stage_fwd_us": 100.0},
            candidates,
            gpu=target,
            dtype="bf16",
            memory_budget_mb=64 / 1e6,
            top_k=10,
        )
        keep: dict[str, Record] = {row["id"]: row for row in report["kept"]}
        assert keep["global"]["est_latency_us"] == 2.706
        for name, maximum, owners, allocated in [
            ("global", 64, 4, 64),
            ("local", 63, 3, 48),
            ("integer", 48, 3, 48),
            ("zero", 0, 1, 0),
        ]:
            metrics: Record = keep[name]["metrics"]
            assert (
                metrics["max_workspace_bytes"],
                metrics["split_row"],
                metrics["workspace_bytes"],
            ) == (maximum, owners, allocated)
        (rejected,) = report["pruned"]
        assert rejected["id"] == "pinned"
        assert rejected["prune_reason"] == "PRUNED_EXCEEDS_MEMORY_BUDGET"
        assert rejected["metrics"]["split_row"] == 10
        assert rejected["metrics"]["workspace_bytes"] == 160
        assert report["constraint_revision"] == target.revision()


@pytest.mark.parametrize(
    ("kind", "problem", "axis", "unit", "open_split"),
    [
        ("gemm", {"M": 64, "N": 128, "K": 65536}, "split_k", 32768, 4),
        (
            "attention",
            {
                "q_len": 1,
                "kv_len": 32768,
                "head_dim": 128,
                "num_q_heads": 1,
                "num_kv_heads": 1,
                "causal": False,
            },
            "split_kv",
            516,
            8,
        ),
    ],
)
def test_solver_owns_budget_not_displayed_shortlist(
    kind: str, problem: Record, axis: str, unit: int, open_split: int
) -> None:
    target: ConstraintIR = compile_constraints("h100")
    cfg: Record = {"backend": "triton"}
    with use_config({"defaults": {"optimization_tiles": {"selector_pool_size": 1}}}):
        for size, owners in [
            (None, open_split),
            (3 * unit, 3),
            (3 * unit - 1, 2),
            (0, 1),
        ]:
            trial: Record = _offer(target, kind, problem, cfg, limit=size)
            assert trial["feasible"], trial
            metrics: Record = trial["metrics"]
            assert metrics[axis] == owners and metrics["workspace_bytes"] == (
                unit * owners if owners > 1 else 0
            )
        fixed: Record = _offer(
            target, kind, problem, {**cfg, axis: 3}, limit=3 * unit - 1
        )
        assert fixed["prune_reason"] == "PRUNED_EXCEEDS_MEMORY_BUDGET"
        assert (
            fixed["metrics"][axis] == 3
            and fixed["metrics"]["workspace_bytes"] == 3 * unit
        )
