"""Cross the native histogram/periodic-integer boundary with the same model."""

from __future__ import annotations

from typing import Any

import pytest

from proofline import ConstraintIR, compile_constraints
from proofline._utils import ceil_div
from proofline.config import use_config
from proofline.scheduling import attention
from proofline.scheduling.attention_cost import AttentionBatch
from proofline.scheduling.causal_tiles import _single_shard_floor


@pytest.mark.parametrize(
    ("queries", "keys", "heads", "causal"),
    [
        (1, 8193, 1, True),  # packed decode with split-KV and a partial page
        (257, 63, 2, True),  # whole empty query blocks and an odd active tail
        (4097, 8192, 8, True),  # paired prefill
        (257, 256, 8, False),
    ],
)
def test_native_and_wide_population_equivalence(
    monkeypatch: pytest.MonkeyPatch, queries: int, keys: int, heads: int, causal: bool
) -> None:
    options: dict[str, Any] = {
        "batch": 1,
        "num_q_heads": 8,
        "num_kv_heads": heads,
        "q_len": queries,
        "kv_len": keys,
        "head_dim": 64,
        "v_head_dim": 32,
        "causal": causal,
        "dtype": "bf16",
        "device": "h100",
        "paged_kv_block_size": 24,
        "top_k": 64,
    }
    native: dict[str, Any] = attention.solve_attention_schedule(**options)
    monkeypatch.setattr(AttentionBatch, "fits_word", lambda self: False)
    # A separate target label gives the second report a fresh cache identity.
    periodic: dict[str, Any] = attention.solve_attention_schedule(
        **options, target_name="wide"
    )
    assert native["best_schedule"]
    assert native == {**periodic, "target": native["target"]}


def test_pinned_storage_changes_the_generated_domain_before_pricing() -> None:
    def pinned(kib: int) -> ConstraintIR:
        with use_config(
            {"catalogs": {"architectures": {"sm90": {"max_smem_per_cta_kb": kib}}}}
        ):
            return ConstraintIR.from_dict(compile_constraints("h100").to_dict())

    narrow: dict[str, Any] = attention.solve_attention_schedule(device=pinned(16))
    wide: dict[str, Any] = attention.solve_attention_schedule(device=pinned(24))
    assert narrow["domain"]["columns"] == [16]
    assert wide["domain"]["columns"] == [16, 32]
    assert narrow["domain"]["max_stages"] == 1
    assert wide["domain"]["max_stages"] == 2
    # 32 heads share 132 SMs. Covering three waves takes ceil(396/32)
    # shards. The larger carveout both doubles depth and adds a wider tile.
    assert narrow["domain"]["splits"] == list(range(1, 14))
    assert narrow["n_candidates_evaluated"] == narrow["n_feasible"] == 13 * 5
    assert wide["n_candidates_evaluated"] == wide["n_feasible"] == 13 * 5 * 3
    exhausted: dict[str, Any] = attention.solve_attention_schedule(device=pinned(12))
    assert exhausted["domain"]["n_shapes"] == exhausted["n_candidates_evaluated"] == 0
    assert exhausted["best_schedule"] is None


def test_windows_reconstruct_the_correlated_domain() -> None:
    target: ConstraintIR = compile_constraints("h100")
    report: dict[str, Any] = attention.solve_attention_schedule(
        device=target, num_q_heads=64, num_kv_heads=4, q_len=3, kv_len=8193, head_dim=96
    )
    domain: dict[str, Any] = report["domain"]
    total: int = 0
    for window in domain["windows"]:
        fixed: int = int(window["fixed_shared_bytes"])
        panel: int = int(window["stage_bytes"])
        slots: int = (domain["shared_bytes_per_cta"] - fixed) // panel
        assert slots == window["storage_stages"]
        tiles: int = ceil_div(8193, window["Bc"])
        groups: int = 4 * ceil_div(16, window["gqa_packed_heads"])
        splits: int = min(tiles, ceil_div(132 * 3, groups))
        assert splits == window["max_split_kv"]
        by_team: int = sum(
            min(slots, ceil_div(tiles, split)) for split in range(1, splits + 1)
        )
        assert by_team * len(window["warps"]) == window["launches"]
        total += window["launches"]
    assert total == report["n_feasible"] == report["n_candidates_evaluated"]


def test_workspace_inverts_the_causal_shard_staircase() -> None:
    # The first query block sees one panel; only the last row reaches
    # panel two. Two shards need 16 + 2 rows, not a dense 17 * 2.
    budget: int = (16 + 2) * (16 + 1) * 4
    for available, offered, upper in (
        (budget - 1, None, 1),
        (budget, None, 2),
        (budget + 1, budget - 1, 1),
        (budget - 1, budget + 1, 1),
        (budget + 1, budget, 2),
    ):
        ir: ConstraintIR = compile_constraints(
            "h100",
            config={
                "catalogs": {"devices": {"h100": {"usable_vram_gb": available / 2**30}}}
            },
        )
        for queries in (17, 2**105 + 1):
            report: dict[str, Any] = attention.solve_attention_schedule(
                device=ir,
                num_q_heads=1,
                head_dim=16,
                q_len=queries,
                kv_len=17,
                causal=True,
                max_workspace_bytes=offered,
            )
            window: dict[str, Any] = next(
                w for w in report["domain"]["windows"] if w["Br"] == w["Bc"] == 16
            )
            assert window["max_split_kv"] == upper
            assert report["domain"]["workspace_capacity_bytes"] == available
            assert report["domain"]["max_workspace_bytes"] == offered
            limit: int = available if offered is None else min(available, offered)
            assert report["domain"]["workspace_limit_bytes"] == limit


def test_workspace_budget_ranks_admitted_shards_before_top_one() -> None:
    target: ConstraintIR = compile_constraints("h100")
    # Each shard writes one FP32 partial and one log-sum-exp per output head.
    per_shard: int = 128 * (512 + 1) * 4
    for budget, expected in ((None, 9), (5 * per_shard, 5), (5 * per_shard - 1, 4), (0, 1)):
        report: dict[str, Any] = attention.solve_attention_schedule(
            device=target,
            num_q_heads=128,
            mla_kv_lora_rank=512,
            top_k=1,
            max_workspace_bytes=budget,
        )
        assert report["constraint_revision"] == target.revision()
        assert len(report["top_candidates"]) == 1
        assert report["best_schedule"]["split_kv"] == expected
        assert report["best_schedule"]["workspace_bytes"] == (expected * per_shard if expected > 1 else 0)
        if budget is not None:
            assert max(report["domain"]["splits"]) == expected


def test_zero_workspace_only_admits_an_unsplit_explicit_schedule() -> None:
    legacy: dict[str, Any] = attention.solve_attention_schedule(
        device="h100", policy="attention_legacy", max_workspace_bytes=0
    )
    assert legacy["domain"]["splits"] == [1]
    with use_config({"catalogs": {"nongemm": {"attention": {"decode_splits": [2, 3]}}}}):
        empty: dict[str, Any] = attention.solve_attention_schedule(
            device="h100", max_workspace_bytes=0
        )
        assert empty["best_schedule"] is None
        assert empty["domain"]["splits"] == []
        assert "workspace" in empty["alerts"][0]


@pytest.mark.parametrize(("br", "bc"), [(256, 16), (16, 512), (64, 64)])
def test_periodic_wave_maximum_matches_explicit_causal_suffixes(
    br: int, bc: int
) -> None:
    for q_len, kv_len in ((65537, 131071), (131073, 65537), (131071, 131071), (251, 2)):
        tensor: int = 0
        scalar: int = 0
        for start in range(0, q_len, br):
            keys: int = max(0, kv_len - q_len + min(start + br, q_len))
            if not keys:
                continue
            waves: int = ceil_div(ceil_div(q_len - start, br) * 7, 132)
            panels: int = ceil_div(keys, bc)
            tensor = max(tensor, waves * panels)
            scalar = max(scalar, waves * br * (panels * (bc + 1) - 1))
        assert _single_shard_floor(q_len, kv_len, br, bc, 7, 132) == (tensor, scalar)


def test_decode_bounds_follow_group_packing_and_the_pv_dot_grain() -> None:
    packed: dict[str, Any] = attention.solve_attention_schedule(
        device="h100", num_q_heads=24, num_kv_heads=2, q_len=3, kv_len=127, head_dim=64
    )
    assert packed["domain"]["rows"] == [
        16,
        32,
        64,
    ]  # 3 rows for each of 12 grouped heads
    assert packed["domain"]["columns"] == [16, 32, 64, 128]
    assert packed["best_schedule"]["gqa_packed_heads"] == 5
    short: dict[str, Any] = attention.solve_attention_schedule(
        device="h100", num_q_heads=1, kv_len=7, head_dim=64, dtype="fp8"
    )
    assert short["domain"]["rows"] == [16]
    assert short["domain"]["columns"] == [32]
    assert short["domain"]["max_stages"] == 1
    assert short["domain"]["splits"] == [1]


def test_explicit_axes_restrict_the_remaining_derived_intervals() -> None:
    with use_config(
        {
            "catalogs": {
                "nongemm": {
                    "attention": {
                        "decode_columns": [16],
                        "decode_splits": [1, 2, 3],
                        "warps": [1],
                    }
                }
            }
        }
    ):
        report: dict[str, Any] = attention.solve_attention_schedule(
            device="h100", num_q_heads=1, q_len=1, kv_len=63, head_dim=16
        )
    assert report["domain"]["derived"] == ["rows", "stages"]
    # Four panels split three ways have two consecutive panels at most.
    assert report["n_candidates_evaluated"] == report["n_feasible"] == 4 + 2 + 2
    assert {row["split_kv"] for row in report["top_candidates"]} == {1, 2, 3}


def test_mla_can_select_a_nonbinary_split_and_replay_the_prior_catalog() -> None:
    options: dict[str, Any] = {
        "device": "h100",
        "num_q_heads": 128,
        "mla_kv_lora_rank": 512,
    }
    prior: dict[str, Any] = attention.solve_attention_schedule(
        **options, policy="attention_legacy"
    )
    current: dict[str, Any] = attention.solve_attention_schedule(**options)
    assert prior["domain"]["derived"] == []
    assert prior["n_candidates_evaluated"] == 432 and prior["n_feasible"] == 264
    assert prior["best_schedule"]["split_kv"] == 8
    assert current["best_schedule"]["split_kv"] == 9
    assert (
        current["best_schedule"]["est_effective_us"]
        < prior["best_schedule"]["est_effective_us"]
    )
