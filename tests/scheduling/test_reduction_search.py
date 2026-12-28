"""Public row planning across execution contracts and tight launch domains."""

from typing import Any

import pytest

from proofline import ConstraintIR, compile_constraints
from proofline.config import use_config
from proofline.scheduling.reduction import solve_fused_reduction_schedule


def test_derived_row_teams_reach_hardware_outside_the_legacy_grid() -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "devices": {"h100": {"sm_count": 3}},
                "architectures": {
                    "sm90": {"max_threads_per_cta": 32, "max_ctas_per_sm": 2}
                },
            }
        },
    )
    query: dict[str, Any] = {
        "num_rows": 1,
        "hidden_dim": 64,
        "dtype": "bf16",
        "device": target,
        "op_kind": "rmsnorm",
        "max_regs_per_thread": 36,
        "top_k": 32,
    }
    actual: dict[str, Any] = solve_fused_reduction_schedule(**query)
    assert actual["domain"]["derived"] == ["threads", "splits"]
    assert actual["domain"]["threads"] == [32]
    assert actual["domain"]["splits"] == [1, 2, 3, 4, 5, 6]
    assert actual["n_feasible"] == actual["n_candidates_evaluated"] == 8
    five: dict[str, Any] = next(
        c for c in actual["top_candidates"] if c["split_row"] == 5
    )
    assert five["chunk_hidden_dim"] == 13
    assert five["vector_elems"] == 1
    legacy: dict[str, Any] = solve_fused_reduction_schedule(
        **query, policy="reduction_legacy"
    )
    assert legacy["best_schedule"] is None


def test_reduction_axis_overrides_and_legacy_replay() -> None:
    query: dict[str, Any] = {
        "num_rows": 4,
        "hidden_dim": 16384,
        "dtype": "bf16",
        "device": "h100",
        "op_kind": "rmsnorm",
    }
    legacy: dict[str, Any] = solve_fused_reduction_schedule(
        **query, policy="reduction_legacy"
    )
    assert legacy["domain"]["derived"] == []
    assert (legacy["n_candidates_evaluated"], legacy["n_feasible"]) == (105, 104)
    with use_config({"catalogs": {"nongemm": {"reduction": {"splits": [3]}}}}):
        fixed: dict[str, Any] = solve_fused_reduction_schedule(**query)
        assert fixed["domain"]["derived"] == ["threads"]
        assert fixed["domain"]["threads"][0] == 32
        assert fixed["domain"]["splits"] == [3]
        assert fixed["best_schedule"]["split_row"] == 3


def test_useful_work_bounds_the_derived_warp_team() -> None:
    # 65 scalar tasks occupy at most three warps. Triton teams are binary.
    result: dict[str, Any] = solve_fused_reduction_schedule(
        num_rows=512, hidden_dim=65, device="h100", dtype="bf16"
    )
    assert result["domain"]["threads"] == [32, 64]
    assert result["domain"]["splits"] == [1]
    assert result["domain"]["max_warps_per_cta"] > 2


def test_archived_wavefront_exchange_is_independent_of_thread_restrictions() -> None:
    # One AMD wave is 64 threads. The archived path always exchanged two
    # FP32 statistics through shared memory; the new path uses shuffles.
    query: dict[str, Any] = {
        "device": "mi300x",
        "dtype": "bf16",
        "num_rows": 512,
        "hidden_dim": 128,
        "op_kind": "rmsnorm",
    }
    replay: dict[str, Any] = solve_fused_reduction_schedule(
        **query, policy="reduction_legacy"
    )
    with use_config(
        {"catalogs": {"nongemm": {"reduction": {"threads": [64], "splits": [1]}}}}
    ):
        explicit: dict[str, Any] = solve_fused_reduction_schedule(**query)
    key: str = "max_hidden_dim_persistent_smem"
    assert replay["capacity_limits"][key] + 4 == explicit["capacity_limits"][key]


@pytest.mark.parametrize(
    ("op", "regime"),
    [("rmsnorm", "looped_two_pass"), ("cross_entropy", "looped_online_one_pass")],
)
def test_streaming_lowering_prices_the_emitted_iteration(op: str, regime: str) -> None:
    query: dict[str, Any] = {
        "num_rows": 1,
        "hidden_dim": 128256,
        "op_kind": op,
        "device": "h100",
        "dtype": "bf16",
    }
    loop: dict[str, Any] = solve_fused_reduction_schedule(**query, lowering="streaming")
    assert loop["domain"]["splits"] == [1]
    best: dict[str, Any] = loop["best_schedule"]
    assert best == loop["regime_comparison"][regime]
    assert best["iteration_elements"] == best["block_threads"] * best["vector_elems"]
    assert all(c["regime"] == regime for c in loop["top_candidates"])
    with use_config({"catalogs": {"nongemm": {"reduction": {"splits": [3]}}}}):
        conflict: dict[str, Any] = solve_fused_reduction_schedule(
            **query, lowering="streaming"
        )
        assert conflict["best_schedule"] is None


@pytest.mark.parametrize("price", [0.5, 1.0, 4.0])
def test_streaming_vector_uses_pointer_abi_and_independent_traffic_price(
    price: float,
) -> None:
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"formats": {"bf16": {"storage_bytes": price}}}}
    )
    query: dict[str, Any] = {
        "device": target,
        "num_rows": 4,
        "hidden_dim": 4096,
        "dtype": "bf16",
        "op_kind": "rmsnorm",
    }
    loop: dict[str, Any] = solve_fused_reduction_schedule(**query, lowering="streaming")
    assert loop["problem"]["operand_bytes"] == 2
    assert loop["problem"]["traffic_operand_bytes"] == price
    assert loop["problem"]["max_legal_vector_elems"] == 8
    assert loop["work_summary"]["Q_1pass_MB"] == round(9 * 4096 * price / 1e6, 4)
    if price >= 1:
        model: dict[str, Any] = solve_fused_reduction_schedule(**query)
        assert model["problem"]["max_legal_vector_elems"] == 16 // round(price)
    else:
        with pytest.raises(ValueError, match="Sub-byte packed reduction dtype"):
            solve_fused_reduction_schedule(**query)


@pytest.mark.parametrize(
    ("op", "split_kind"),
    [
        ("rmsnorm", "split_row_two_kernel"),
        ("layernorm", "split_row_two_kernel"),
        ("rmsnorm_residual_rope", "split_row_two_kernel"),
        ("softmax", "split_row_two_kernel"),
        ("cross_entropy", "split_row_online_merge"),
    ],
)
def test_regime_winners_survive_display_limit(op: str, split_kind: str) -> None:
    inputs: dict[str, Any] = {
        "num_rows": 4,
        "hidden_dim": 4234,
        "dtype": "bf16",
        "device": "h100",
        "op_kind": op,
    }
    one: dict[str, Any] = solve_fused_reduction_schedule(**inputs, top_k=1)
    all_rows: dict[str, Any] = solve_fused_reduction_schedule(**inputs, top_k=100)
    assert one["regime_comparison"] == all_rows["regime_comparison"]
    assert one["top_candidates"] == [all_rows["best_schedule"]]
    signatures: set[tuple[str, int, int]] = set()
    for row in all_rows["top_candidates"]:
        signatures.add((row["regime"], row["block_threads"], row["split_row"]))
        if op == "rmsnorm_residual_rope":
            assert row["chunk_hidden_dim"] % 2 == 0
    assert len(signatures) == len(all_rows["top_candidates"])
    assert one["regime_comparison"][split_kind]["hbm_read_passes"] == (
        1 if op == "cross_entropy" else 2
    )
    assert one["n_candidates_evaluated"] == one["n_feasible"] + sum(
        one["rejection_histogram"].values()
    )


def test_tight_register_cap_and_split_only_domain() -> None:
    with use_config(
        {"catalogs": {"nongemm": {"reduction": {"splits": [3], "threads": [128]}}}}
    ):
        query: dict[str, Any] = {
            "num_rows": 7,
            "hidden_dim": 4096,
            "device": "h100",
            "dtype": "bf16",
            "op_kind": "softmax",
        }
        no_fit: dict[str, Any] = solve_fused_reduction_schedule(
            **query, max_regs_per_thread=35
        )
        assert no_fit["best_schedule"] is None
        assert no_fit["rejection_histogram"] == {"register_cap_exceeded": 4}
        tight: dict[str, Any] = solve_fused_reduction_schedule(
            **query, max_regs_per_thread=36
        )
        assert tight["best_schedule"]["vector_elems"] == 1
        assert tight["best_schedule"]["chunk_hidden_dim"] == 1368
        assert tight["n_feasible"] == 1


def test_symbolic_dimensions_preserve_exact_grid_counts() -> None:
    width: int = (1 << 84) + 10
    large: dict[str, Any] = solve_fused_reduction_schedule(
        num_rows=2,
        hidden_dim=width,
        dtype="bf16",
        device="h100",
        op_kind="rmsnorm_residual_rope",
    )
    split: dict[str, Any] = large["regime_comparison"]["split_row_two_kernel"]
    assert (
        split["chunk_hidden_dim"]
        == ((width + 2 * split["split_row"] - 1) // (2 * split["split_row"])) * 2
    )
    assert large["problem"]["max_legal_vector_elems"] == 2
    rows: int = (1 << 85) + 9
    tall: dict[str, Any] = solve_fused_reduction_schedule(
        num_rows=rows, hidden_dim=64, device="h100", op_kind="softmax"
    )
    assert tall["best_schedule"]["cta_count"] == rows
