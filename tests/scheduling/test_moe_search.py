"""Exercise the MoE scheduler through its public, snapshot-aware adapter."""

from typing import TYPE_CHECKING, Any

from proofline import solve_moe_grouped_gemm_schedule
from proofline.config import use_config

if TYPE_CHECKING:
    from proofline._native.constraints import LaunchAssessment


def test_native_moe_trial_accounting_and_stable_order() -> None:
    domain: dict[str, Any] = {
        "extends": "moe",
        "block_m": [16],
        "block_n": [64],
        "block_k": [32, 64],
        "warps": [8, 4],
        "async_stages": [3, 2, 200],
    }
    options: dict[str, Any] = {
        "device": "h100",
        "policy": "paired",
        "num_experts": 4,
        "total_tokens": 33,
        "routing_counts": [17, 0, 16, 0],
        "top_k_experts": 1,
        "hidden_dim": 256,
        "ffn_dim": 512,
        "gated_mlp": True,
    }
    with use_config({"catalogs": {"nongemm": {"paired": domain}}}):
        plan: dict[str, Any] = solve_moe_grouped_gemm_schedule(**options, top_k=1)
        full: dict[str, Any] = solve_moe_grouped_gemm_schedule(**options, top_k=100)
        rejected: dict[str, Any] = solve_moe_grouped_gemm_schedule(
            **options, max_regs_per_thread=1
        )
    assert plan["n_candidates_evaluated"] == 36
    assert plan["rejection_histogram"] == {"smem_cap_exceeded": 12}
    assert plan["n_feasible"] == 24
    assert plan["strategy_comparison"] == full["strategy_comparison"]
    assert len(full["top_candidates"]) == 3
    best: dict[str, Any] = plan["best_schedule"]
    assert plan["top_candidates"] == [best]
    assert (best["num_warps"], best["num_stages"]) == (8, 3)
    assert best["requires_paired_up_gate_layout"]
    assert best["total_tiles"] == 3 * (16 + 4)
    assert plan["strategy_comparison"]["padded_batched_gemm"]["total_tiles"] == 4 * (
        16 + 4
    )
    assert plan["strategy_comparison"]["per_expert_loop"]["kernel_launches"] == 4
    assert rejected["rejection_histogram"] == {"register_cap_exceeded": 36}
    assert rejected["top_candidates"] == []
    assert rejected["best_schedule"] is None


def test_wave_ceiling_keeps_the_last_token_beyond_uint64() -> None:
    count: int = 2**105 + 1
    plan: dict[str, Any] = solve_moe_grouped_gemm_schedule(
        device="h100",
        num_experts=2,
        total_tokens=count,
        routing_counts=[count, 0],
        top_k_experts=1,
        hidden_dim=2048,
        ffn_dim=2048,
        gated_mlp=False,
    )
    best: dict[str, Any] = plan["best_schedule"]
    rows: int = 2**105 // best["BLOCK_M"] + 1
    assert best["total_tiles"] == rows * (4096 // best["BLOCK_N"])
    assert (
        len({c["est_effective_us"] for c in plan["strategy_comparison"].values()}) == 1
    )


def test_zipf_sweep_reuses_policy_without_reusing_token_counts() -> None:
    from decimal import localcontext

    from proofline.scheduling.expert_routing import _build_routing_counts

    with localcontext() as context:
        context.prec = 3
        first, _ = _build_routing_counts(8, 101, 3, None, 1.5)
        second, _ = _build_routing_counts(8, 103, 3, None, 1.5)
        capped, _ = _build_routing_counts(8, 101, 3, None, 1.5e9)
        replay, _ = _build_routing_counts(8, 101, 3, None, 1.5)
    assert first == replay
    assert sum(first) == 303 and sum(second) == 309
    assert capped[:2] == [101, 101] and sum(capped) == 303


def test_mixed_width_launch_windows_match_explicit_allocation() -> None:
    from itertools import product

    from proofline import ConstraintIR, compile_constraints

    # SM reservation rounds this to 16 KiB of actual staged operands.
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 17}}}}
    )
    options: dict[str, Any] = {
        "device": target,
        "num_experts": 4,
        "top_k_experts": 1,
        "total_tokens": 33,
        "routing_counts": [17, 0, 16, 0],
        "hidden_dim": 96,
        "ffn_dim": 128,
        "dtype": "bf16",
        "weight_dtype": "int4",
        "gated_mlp": True,
    }
    report: dict[str, Any] = solve_moe_grouped_gemm_schedule(**options)
    domain: dict[str, Any] = report["domain"]
    assert domain["block_m"] == [16, 32]
    assert domain["block_n"] == [16, 32, 64, 128, 256]
    assert domain["block_k"] == [16, 32, 64, 128]
    assert domain["warps"] == [1, 2, 4, 8, 16, 32]
    assert domain["max_stages"] == 8
    assert domain["shared_bytes_per_cta"] == 16 * 1024
    physical: int = 0
    tiles: set[tuple[int, int, int]] = set()
    for m, n, k, warps in product(
        domain["block_m"], domain["block_n"], domain["block_k"], domain["warps"]
    ):
        if warps > (m // 16) * (n // 8):
            continue
        threads: int = warps * 32
        registers: int = 44 + (m * n + threads - 1) // threads
        for stages in range(1, 128 // k + 1):
            scratch: int = stages * (m * k * 2 + n * k // 2)
            if target.evaluate_launch(threads, registers, scratch)["feasible"]:
                physical += 1
                tiles.add((m, n, k))
    assert report["n_feasible"] == 3 * physical
    assert domain["admitted_tiles"] == len(tiles)
    assert domain["priced_tiles"] < len({(m, n) for m, n, _ in tiles})

    # Materialize K explicitly: all tiles receive prices, with the same
    # latency-minimizing representatives for each (strategy, M, N).
    with use_config({"catalogs": {"nongemm": {"moe": {"block_k": domain["block_k"]}}}}):
        priced: dict[str, Any] = solve_moe_grouped_gemm_schedule(**options)
    assert priced["domain"]["priced_tiles"] == len(tiles)
    assert priced["top_candidates"] == report["top_candidates"]
    assert priced["strategy_comparison"] == report["strategy_comparison"]


def test_archived_moe_axes_and_partial_policy_overrides() -> None:
    options: dict[str, Any] = {
        "device": "h100",
        "num_experts": 4,
        "top_k_experts": 1,
        "total_tokens": 33,
        "routing_counts": [17, 0, 16, 0],
        "hidden_dim": 256,
        "ffn_dim": 512,
    }
    previous: dict[str, Any] = solve_moe_grouped_gemm_schedule(**options, policy="moe_legacy")
    assert previous["domain"]["derived"] == []
    assert (previous["n_candidates_evaluated"], previous["n_feasible"]) == (432, 414)
    with use_config({"catalogs": {"nongemm": {"moe": {"block_k": [16], "warps": [1]}}}}):
        restricted: dict[str, Any] = solve_moe_grouped_gemm_schedule(**options)
    assert restricted["domain"]["derived"] == ["block_m", "block_n", "stages"]
    assert restricted["best_schedule"]["BLOCK_K"] == 16
    assert restricted["best_schedule"]["num_warps"] == 1


def test_team_depth_prefix_matches_quantized_triton_launches() -> None:
    from itertools import product

    from proofline import ConstraintIR, compile_constraints

    target: ConstraintIR = compile_constraints("h100")
    options: dict[str, Any] = {
        "device": target,
        "backend": "triton",
        "num_experts": 4,
        "top_k_experts": 1,
        "total_tokens": 33,
        "routing_counts": [17, 0, 16, 0],
        "hidden_dim": 256,
        "ffn_dim": 512,
    }
    # 63 permits 56 allocated words/thread. At 16×16×16 this excludes
    # one warp (60 raw), but the two-warp team (52 raw) fits.
    cap: int = 63
    plan: dict[str, Any] = solve_moe_grouped_gemm_schedule(
        **options, max_regs_per_thread=cap
    )
    domain: dict[str, Any] = plan["domain"]
    teams: set[tuple[int, int, int]] = set()
    windows: set[tuple[int, int, int, int]] = set()
    launches: int = 0
    for m, n, k, w in product(
        domain["block_m"], domain["block_n"], domain["block_k"], domain["warps"]
    ):
        if w > m // 16 * (n // 8):
            continue
        threads: int = w * 32
        payload: int = 2 * k * (m + n)
        regs: int = (
            44
            + (m * n + threads - 1) // threads
            + (payload + 4 * threads - 1) // (4 * threads)
        )
        for stage in range(1, 512 // k + 1):
            allocation: LaunchAssessment = target.evaluate_launch(
                threads, regs, max(stage * payload, 2 * m * n)
            )
            if (
                allocation["feasible"]
                and allocation["allocated_registers_per_warp"] is not None
                and allocation["allocated_registers_per_warp"] <= cap * 32
            ):
                teams.add((m, n, w))
                windows.add((m, n, w, k))
                launches += 1
    assert domain["team_windows"] == len(teams)
    assert domain["stage_windows"] == len(windows)
    assert plan["n_candidates_evaluated"] == plan["n_feasible"] == 3 * launches
    assert plan["rejection_histogram"] == {}
    assert plan["best_schedule"]["num_warps"] == 2

    # Forcing K restores the independent per-tile replay with all rejections.
    with use_config({"catalogs": {"nongemm": {"moe": {"block_k": domain["block_k"]}}}}):
        replay: dict[str, Any] = solve_moe_grouped_gemm_schedule(
            **options, max_regs_per_thread=cap
        )
    assert replay["n_candidates_evaluated"] > replay["n_feasible"] == plan["n_feasible"]
    assert replay["strategy_comparison"] == plan["strategy_comparison"]
    assert replay["top_candidates"] == plan["top_candidates"]

    empty: dict[str, Any] = solve_moe_grouped_gemm_schedule(
        **options, max_regs_per_thread=44
    )
    assert empty["n_candidates_evaluated"] == empty["n_feasible"] == 0
    assert empty["domain"]["stage_windows"] == empty["domain"]["team_windows"] == 0
    assert "44 registers/thread" in empty["domain"]["empty_reason"]
