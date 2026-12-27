"""A traversal is selected inside an output grid, independently of launch counts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline import solve_gemm_schedule, use_config
from proofline._native.schedule import grouped_reuse
from proofline.scheduling.policies import GemmPolicy, resolve_policy


def test_catalog_compiles_group_search_and_pins(tmp_path: Path) -> None:
    config: Path = tmp_path / "locality.toml"
    config.write_text(
        """version = 1

[catalogs.schedules.product]
extends = "gemm"
tiles = [[64, 64]]
block_k = [32]
warps = [4]
async_stages = [1]
modes = ["data_parallel"]

[catalogs.schedules.pinned]
extends = "product"
group_m = [13, 16]
""",
        encoding="utf-8",
    )

    def study(policy: str) -> dict[str, Any]:
        return solve_gemm_schedule(
            8192, 8192, 1024, device="h100", dtype="bf16", backend="triton", policy=policy
        )

    with use_config(config):
        derived: dict[str, Any] = study("product")
        fixed: dict[str, Any] = study("pinned")
        assert derived["constraint_revision"] == fixed["constraint_revision"]
        assert derived["domain"]["traversal"]["group_m"] == "derive"
        assert fixed["domain"]["traversal"]["group_m"] == [13, 16]
        assert derived["n_feasible"] == fixed["n_feasible"] == 1
        chosen: dict[str, Any] = derived["best_schedule"]
        assert chosen["group_m"] == chosen["triton_config"]["GROUP_SIZE_M"] == 11
        assert fixed["best_schedule"]["group_m"] in (13, 16)
        assert chosen["est_l2_reuse_ratio"] > fixed["best_schedule"]["est_l2_reuse_ratio"]
        legacy: GemmPolicy = resolve_policy("gemm_legacy", GemmPolicy)
        assert legacy.group_m == (1, 2, 4, 8, 16)
        assert grouped_reuse(128, 128, 131072, 131072, 132, 5e7, legacy)[0] == 16

    with (
        use_config({"catalogs": {"schedules": {"gemm": {"group_m": []}}}}),
        pytest.raises(ValueError, match="group_m"),
    ):
        study("gemm")
