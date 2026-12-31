"""Deterministic CPU CI test suite for Proofline v3.0.0 tightened lower bounds.

Covers all 10 formally verified Lean 4 theorem families exported via
`proofline.scheduling.tight_bounds` and `proofline.graph.comparability`,
all soundness regression witnesses fixed in v3.0.0, and exact Z3 Farkas
primal-dual / Pareto certification tests (guarded by `pytest.importorskip("z3")`).
"""

from __future__ import annotations

import math
import pathlib
import random
import re
from fractions import Fraction

import pytest

from proofline.graph import comparability as cmp_mod
from proofline.scheduling import tight_bounds as tb

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _require_native() -> None:
    try:
        from proofline._native.constraints import ConstraintIR  # noqa: F401
    except Exception:
        pytest.skip("rebuilt proofline._native extension with constraints submodule not installed")


def _require_z3_and_native() -> None:
    pytest.importorskip("z3")
    _require_native()


# ============================================================================
# Family 1: Loomis-Whitney GEMM, Unmaterialized Epilogue & RMW Hybrid Bounds
# ============================================================================


def test_gemm_s0_counterexample_and_zero_loss_cold_bound() -> None:
    """Regression: naive L=M+S fails at S=0 (256 MACs > (100/3)^(3/2) = 192.45).

    Witness: M=100 words, A (8x8), B (8x4), C (8x4); streaming C rows while
    evicting dead A rows achieves peak live <= 100 with S=0 warm slow I/O and
    Q_cold = 64 + 32 + 32 = 128 words. Both cold and warm bounds must stay sound.
    """
    m, n, k, cap = 8, 4, 8, 100.0
    macs = m * n * k
    assert macs == 256
    assert macs > (cap / 3.0) ** 1.5  # Refutes naive f_seg(M + 0) = (M/3)^(3/2)

    q_cold = tb.gemm_cold_zero_loss_io(m, n, k, cap, b_a=1.0, b_b=1.0, b_c=1.0, cold=True)
    q_warm = tb.gemm_cold_zero_loss_io(m, n, k, cap, b_a=1.0, b_b=1.0, b_c=1.0, cold=False)
    assert q_cold <= 64 + 32 + 32
    assert q_warm <= 0.0

    # Large square GEMM hits exact 2 * sqrt(b_a*b_b*b_c) * W / sqrt(M) without 5.2x dead zone
    q_big = tb.gemm_cold_zero_loss_io(4096, 4096, 4096, 228 * 1024, b_a=2.0, b_b=2.0, b_c=2.0, p_eff=132, cold=True)
    expected = 2.0 * math.sqrt(8.0) * (4096.0**3) / math.sqrt(228.0 * 1024.0)
    assert q_big == pytest.approx(expected, rel=1e-12)


def test_gemm_unmaterialized_fused_epilogue_and_rmw_midpoint_witness() -> None:
    """Regression: Theorem 2.4 fused-epilogue S*=3M lift & midpoint-spill counterexample."""
    # W2-G1: 4096^3 BF16 fused-epilogue GEMM (M=228 KiB): S*=3M gives ~485.39 MB vs S=M ~371.22 MB
    res_opt = tb.gemm_unmaterialized_io(4096, 4096, 4096, 228 * 1024)
    res_sm = tb.gemm_unmaterialized_io(4096, 4096, 4096, 228 * 1024, s_bytes=228 * 1024)
    assert res_opt["s_opt_bytes"] == pytest.approx(3.0 * 228 * 1024, rel=1e-12)
    assert res_opt["tight_io_bytes"] / res_sm["tight_io_bytes"] == pytest.approx(1.30754, rel=1e-3)
    assert res_opt["tight_io_bytes"] > res_opt["input_compulsory_bytes"]

    # Unit fused epilogue beats cold materialized access (2 < 3)
    unit = tb.gemm_unmaterialized_io(1, 1, 1, 10, b_a=1.0, b_b=1.0, b_c=1.0)
    assert unit["input_compulsory_bytes"] == pytest.approx(2.0)
    assert unit["tight_io_bytes"] == pytest.approx(2.0)

    # Midpoint-spill counterexample from LoomisWhitneyGEMM.lean:
    # m=n=4, k=128, M=24, Q_achievable = 4*128 + 4*128 + 16 + 2*16 = 1072
    # Refutes naive 8*W^2 <= M*Q^2, while hybrid RMW bound remains sound when w_rmw is separated.
    m, n, k, cap = 4, 4, 128, 24
    w_tot = m * n * k
    q_mid = m * k + k * n + m * n + 2 * (m * n)
    assert q_mid == 1072
    assert cap * (q_mid**2) < 8 * (w_tot**2)
    assert cap * ((q_mid + 2 * cap) ** 2) < 8 * (w_tot**2)

    # Hybrid RMW lifts strictly over write-once when w_rmw > 0
    rmw = tb.gemm_rmw_hybrid_io(1000.0, 1000.0, 24.0, b_a=1.0, b_b=1.0, b_c=1.0)
    assert rmw["hybrid_io_bytes"] > rmw["write_once_baseline_bytes"]
    assert rmw["lift_vs_write_once"] == pytest.approx((1.0 + math.sqrt(2.0)) / 2.0, rel=1e-12)


def test_gemm_piecewise_rectangular_and_hbl_segment_lift() -> None:
    """Piecewise rectangular GEMM and HBL optimal segment lift (alpha=1.5 -> sqrt(2))."""
    tall = tb.piecewise_rectangular_gemm_io(16, 4096, 4096, 228 * 1024)
    sq = tb.piecewise_rectangular_gemm_io(4096, 4096, 4096, 228 * 1024)
    assert tall["tight_io_bytes"] >= tall["compulsory_bytes"]
    assert sq["regime"] == "volume_loomis_whitney"
    assert tb.hbl_optimal_segment_lift(1.5) == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert tb.hbl_optimal_segment_lift(2.0) == pytest.approx(1.125, rel=1e-12)


# ============================================================================
# Family 2: Causal FlashAttention / SDPA, MLA, Backward {Q}|{KV} & CTA Waves
# ============================================================================


def test_deepseek_v3_mla_overcount_fix_fwd_and_bwd() -> None:
    """Regression: DeepSeek-V3 MLA shares K/V latent, eliminating 1.89x fwd & 1.308x bwd overcount."""
    fwd_mla = tb.mixed_precision_online_sdpa_io(
        1, 128, 1, 16384, 16384, 576, 512, 228 * 1024,
        b_q=2.0, b_k=2.0, b_v=2.0, b_o=2.0, causal=True, mla=True,
    )
    fwd_sep = tb.mixed_precision_online_sdpa_io(
        1, 128, 1, 16384, 16384, 576, 512, 228 * 1024,
        b_q=2.0, b_k=2.0, b_v=2.0, b_o=2.0, causal=True, mla=False,
    )
    assert fwd_mla["c_k"] == pytest.approx(576.0 * 2.0)  # max(d_q*b_k, d_v*b_v), NOT sum
    assert fwd_sep["c_k"] == pytest.approx((576.0 + 512.0) * 2.0)
    assert fwd_sep["tight_io_bytes"] / fwd_mla["tight_io_bytes"] == pytest.approx(1.8888889, rel=1e-3)

    # Backward DeepSeek-V3 uniform MLA (d_q=192, d_v=128, d_latent=512, d_rope=64) vs separate
    bwd_mla = tb.sdpa_backward_online_io(
        1, 128, 1, 8192, 8192, 192, 128, 228 * 1024,
        causal=True, mla=True, d_latent=512, d_rope=64, b_latent=2.0, b_rope=2.0,
    )
    bwd_sep = tb.sdpa_backward_online_io(
        1, 128, 1, 8192, 8192, 576, 512, 228 * 1024,
        causal=True, mla=False,
    )
    assert bwd_mla["tight_io_bytes"] < bwd_sep["tight_io_bytes"]


def test_sdpa_backward_q_kv_partition_104_lt_112() -> None:
    """Regression: {Q}|{KV} backward partition achieves 104 < 112 ({QK}|{V}) < 120 ({QKV})."""
    res = tb.sdpa_backward_online_io(
        1, 1, 1, 1024, 1024, 1, 1, 4096,
        b_q=4.0, b_k=1.0, b_v=1.0, b_o=4.0, b_do=4.0,
        b_lse=4.0, b_dq=4.0, b_dk=4.0, b_dv=4.0, causal=False,
    )
    assert res["best_partition"] == "Q|KV"
    assert res["row_coeff"] == pytest.approx(104.0)
    assert res["partition_coeffs"]["Q|KV"] == pytest.approx(104.0)
    assert res["partition_coeffs"]["QK|V"] == pytest.approx(112.0)
    assert res["partition_coeffs"]["QKV"] == pytest.approx(120.0)
    assert res["bmin_collapsed_coeff"] == pytest.approx(12.0)
    assert res["lift_vs_bmin_coeff"] == pytest.approx(104.0 / 12.0, rel=1e-12)


def test_top_left_tall_causal_pruned_kv_positions() -> None:
    """Regression: top_left tall causal (n_k < n_q) exact pruning (14 < 16, 150 < 168, brute force)."""
    assert tb.causal_tile_kv_positions(8, 4, 2, 1, causal=True, alignment="top_left") == 14
    assert tb.causal_tile_kv_positions(8, 4, 2, 1, causal=True, alignment="top_left", prune_top_left_tall=False) == 16
    assert tb.causal_tile_kv_positions(24, 7, 1, 2, causal=True, alignment="top_left") == 150
    assert tb.causal_tile_kv_positions(24, 7, 1, 2, causal=True, alignment="top_left", prune_top_left_tall=False) == 168

    # Exhaustive brute-force tile check for tall top_left causal cases (n_k < n_q)
    for n_q, n_k, b_r, b_c in [
        (7, 4, 2, 1),
        (11, 5, 3, 2),
        (17, 9, 4, 3),
        (25, 11, 5, 4),
        (36, 18, 4, 6),
    ]:
        expected = 0
        for q0 in range(0, n_q, b_r):
            q_max = min(n_q, q0 + b_r) - 1
            for k0 in range(0, n_k, b_c):
                if k0 <= q_max:
                    expected += min(b_c, n_k - k0)
        got = tb.causal_tile_kv_positions(n_q, n_k, b_r, b_c, causal=True, alignment="top_left")
        assert got == expected


def test_gqa_bilinear_sram_unified_spill_and_cta_two_wave_chain() -> None:
    """GQA Q-outer min IO, bilinear SRAM split, unified SDPA spill, and CTA 2-wave minimax chain."""
    gqa = tb.gqa_flash_q_outer_min_io(16, 16, 4, 64, 8192)
    assert gqa["feasible"] and gqa["min_io_bytes"] >= gqa["analytic_lb_bytes"]

    bilin = tb.sram_split_bilinear_min_rate(128.0, 128.0, 2.0, 65536.0, 1.0, 1.0)
    assert bilin["min_rate"] > bilin["cs0_rate"]
    assert bilin["lift_vs_cs0"] == pytest.approx(2.0, rel=1e-12)

    uni = tb.sdpa_unified_spill_io(1, 32, 8, 4096, 4096, 128, 128, 228 * 1024, b_p=2.0)
    assert uni["tight_io_bytes"] >= uni["compulsory_bytes"]
    assert uni["m_materialization_crossover_bytes"] > 0

    # Lean witness cta_causal_strict_chain_witness: N_q=11, N_k=17, B_r=2, P=4 -> [31,27,23,19,17,15]
    workloads = tb.causal_cta_workloads(11, 17, 2, causal=True, alignment="bottom_right")
    assert sorted(workloads, reverse=True) == [31, 27, 23, 19, 17, 15]
    cta = tb.cta_two_wave_minimax_floor(workloads, 4)
    assert cta["average_lb"] == 33
    assert cta["threshold_lb"] == 34
    assert cta["suffix_sum_lb"] == 36
    assert cta["two_wave_minimax_lb"] == 38
    assert cta["best_lb"] == 38


# ============================================================================
# Family 3: K-Tier Hierarchy, Little's Law BDP, SMEM Bank & Warp Coalescing
# ============================================================================


def test_ktier_hierarchy_littles_law_smem_and_warp_sectors() -> None:
    """K-tier inclusive vs exclusive capacities, HK cliff, Little's Law, SMEM banks & warp sectors."""
    tiers_inc = [
        tb.MemoryTierSpec("SMEM", 228 * 1024, 20e12, inclusive=True),
        tb.MemoryTierSpec("L2", 50 * 1024 * 1024, 5e12, inclusive=True),
        tb.MemoryTierSpec("HBM", float("inf"), 3.35e12, inclusive=True),
    ]
    tiers_exc = [
        tb.MemoryTierSpec("SMEM", 228 * 1024, 20e12, inclusive=False),
        tb.MemoryTierSpec("L2", 50 * 1024 * 1024, 5e12, inclusive=False),
        tb.MemoryTierSpec("HBM", float("inf"), 3.35e12, inclusive=False),
    ]
    caps_inc = tb.ktier_cumulative_capacities(tiers_inc)
    caps_exc = tb.ktier_cumulative_capacities(tiers_exc)
    assert caps_inc[1]["live_cap"] < caps_exc[1]["live_cap"]
    assert math.isinf(caps_inc[2]["live_cap"])

    comp = tb.ktier_compulsory_bytes(1000, 1000, 200.0, 200.0, line_size_bytes=128)
    assert comp % 128 == 0 and comp >= 1600

    dom_bal = tb.ktier_domainwise_epoch_bytes([100, 100, 100, 100], 25, 1024, end_cap_bytes=0.0)
    dom_skew = tb.ktier_domainwise_epoch_bytes([400, 0, 0, 0], 25, 1024, end_cap_bytes=0.0)
    assert dom_bal == 12 * 1024
    assert dom_skew == 15 * 1024 and dom_skew > dom_bal

    ms = tb.ktier_hierarchy_makespan(1e12, 1e15, 1e-6, tiers_inc, tier_raw_bytes=[1e9, 1e9, 1e9])
    assert ms["ktier_floor_seconds"] >= ms["compute_seconds"]

    cliff = tb.check_hk_bandwidth_capacity_cliff(228 * 1024, 20e12, 50 * 1024 * 1024, 5e12)
    assert cliff["inner_strictly_dominates"] is True

    ll = tb.littles_law_effective_bw(1e9, 400e-9, 1e6, 3.35e12)
    assert ll["bdp_starved"] is True
    assert ll["lift_vs_peak_bw"] == pytest.approx(1.34, rel=1e-9)

    assert tb.smem_stride_bank_replay(1, 32)["min_replay_cycles"] == 1
    assert tb.smem_stride_bank_replay(4, 32)["min_replay_cycles"] == 4
    assert tb.smem_stride_bank_replay(32, 32)["min_replay_cycles"] == 32
    assert tb.warp_sector_amplification(0, 4)["amplification_factor"] == pytest.approx(1.0)
    assert tb.warp_sector_amplification(0, 16)["amplification_factor"] == pytest.approx(4.0)


# ============================================================================
# Family 4: Binomial Rematerialization, Layer-Cake & Coupled Farkas Remat
# ============================================================================


def test_revolve_layer_cake_byte_coupled_and_farkas_remat() -> None:
    """Griewank-Walther Revolve exact DP, constructive plan, Layer-Cake, and coupled Farkas."""
    assert tb.revolve_min_recomp(80, 4) == 274
    plan = tb.revolve_construct_plan(25, 4)
    assert plan["replays"] == tb.revolve_min_recomp(25, 4)
    assert plan["slots_used"] <= 4

    # Layer-cake weighted binomial strictly beats uniform when heavy layers dominate
    lc = tb.hetero_layer_cake_binomial_lb([10, 10, 10, 100], 2)
    assert lc >= 10 * tb.revolve_min_recomp(4, 2)

    bc = tb.byte_coupled_multireplay_lb([(4, 10), (4, 10), (4, 10), (4, 10)], 8)
    assert bc["unified_layer_cake_lb"] >= bc["selective_1x_lb"]

    cf = tb.coupled_farkas_remat_floor(
        [(10.0, 20.0), (10.0, 40.0)], 10.0, 100.0, 50.0, 10.0, 5.0, 2.0
    )
    assert cf["t_coupled_s"] >= cf["t_uncoupled_s"] - 1e-9


# ============================================================================
# Family 5: Microkernel Minimax SFU Offload, Estrin Degree & Occupancy Cliff
# ============================================================================


def test_microkernel_offload_estrin_degree_and_occupancy_cliff() -> None:
    """Continuous 4-unit offload strictly beats binary {0,1}, Estrin minimax degree, occupancy veto."""
    mk = tb.microkernel_optimal_offload(
        t_tc=100.0, t_hbm=80.0, s_fixed=10.0, s_off=500.0,
        f_0=100.0, i_0=100.0, r_sfu=1.0, r_fma=16.0, r_issue=32.0, d_fma=6.0, c_issue=6.0,
    )
    assert 0.0 < mk["rho_star"] < 1.0
    assert mk["makespan_star"] < mk["makespan_binary_best"]
    assert mk["is_zero_gain"] is False

    # Zero-gain regime when TC dominates everything
    zg = tb.microkernel_optimal_offload(
        t_tc=1000.0, t_hbm=80.0, s_fixed=10.0, s_off=50.0,
        f_0=100.0, i_0=100.0, r_sfu=1.0, r_fma=16.0, r_issue=32.0, d_fma=6.0, c_issue=6.0,
    )
    assert zg["is_zero_gain"] is True

    est = tb.certify_min_estrin_degree("log2_1p", (0.0, 1.0), 1e-4)
    assert est["min_degree_lb"] == 4
    assert tb.estrin_critical_path_cycles(4, 4.0) == pytest.approx(12.0)

    occ = tb.occupancy_cliff_veto(
        base_params=dict(t_tc=100.0, t_hbm=80.0, s_fixed=10.0, s_off=500.0, f_0=100.0, i_0=100.0, r_sfu=1.0, r_fma=16.0, r_issue=32.0, d_fma=6.0, c_issue=6.0),
        cliff_params=dict(t_tc=600.0, t_hbm=160.0, s_fixed=10.0, s_off=500.0, f_0=100.0, i_0=100.0, r_sfu=1.0, r_fma=8.0, r_issue=16.0, d_fma=6.0, c_issue=6.0),
    )
    assert occ["cliff_vetoed"] is True
    assert occ["coupled_makespan_star"] > occ["uncoupled_makespan_star"]


# ============================================================================
# Family 6: MoE Routing/Offload, Collective Comm, SM-Stealing & Zero-Bubble PP
# ============================================================================


def test_zb_pipeline_55_gt_51_1_and_dualpipe_and_barrier_cut() -> None:
    """Regression: Zero-Bubble PP (PP=8, M=16, T_F=T_X=T_W=1) exact floor 55.0 > 51.1 heuristic."""
    zb = tb.zero_bubble_pipeline_lb(pp=8, microbatches=16, t_f=1.0, t_x=1.0, t_w=1.0)
    dp = tb.dualpipe_pipeline_lb(pp=8, microbatches=16, t_f=1.0, t_x=1.0, t_w=1.0)
    i1f1b = tb.interleaved_1f1b_pipeline_lb(pp=8, v_chunks=2, microbatches=16, t_f_chunk=0.5, t_b_chunk=1.0)
    assert zb == pytest.approx(55.0)
    assert zb > 51.1  # Falsifies old fleet/pipeline.cpp 0.20 bubble heuristic
    assert dp == pytest.approx(51.0)
    assert dp < zb
    assert i1f1b > 0.0

    bc = tb.barrier_cut_additive_roofline([(100.0, 10.0), (10.0, 100.0)], 1.0, 1.0)
    assert bc["t_additive_s"] == pytest.approx(200.0)
    assert bc["t_lumped_s"] == pytest.approx(110.0)


def test_moe_active_experts_rtx5090_spill_sm_stealing_and_collectives() -> None:
    """Regression: RTX 5090 MoE offload 6.21 GB spill, SM-stealing 112.12/112.82, k-port & 2-tier comm."""
    # DeepSeek-V3 MoE: E=256, K=8, N=4096 tokens, capacity factor 1.25 -> cap=160 -> E_min=205
    e_min = tb.moe_active_experts_lb(total_tokens=4096, top_k=8, num_experts=256, capacity=160)
    assert e_min == 205
    rows = tb.moe_tile_quantization_rows(4096 * 8, e_min, 128)
    assert rows >= 4096 * 8

    # RTX 5090 E_gpu=64, q_exp = 44.04 MB -> (205 - 64) * 44.04e6 = 6.20964 GB (~6.21 GB)
    spill = tb.upgraded_tiered_moe_offload_spill(e_min=205, e_gpu=64, q_exp_bytes=44.04e6)
    assert spill == pytest.approx(141 * 44.04e6, rel=1e-12)
    assert spill > 6.2e9

    # H100 SM-stealing witness (S=132, s_sat=16, balanced W=13200, V=1600): 100 -> 112.12 dyn / 112.82 stat
    sm = tb.sm_stealing_optimal_makespan(
        total_sms=132, f_sm=1.0, b_sm=1.0, b_peak=16.0, work=13200.0, volume=1600.0
    )
    assert sm["t_uncoupled"] == pytest.approx(100.0)
    assert sm["t_time_varying_lb"] == pytest.approx(13200.0 / 132.0 + 1600.0 / 132.0, rel=1e-9)
    assert sm["t_static_optimal_lb"] > sm["t_time_varying_lb"]

    ar = tb.kport_allreduce_lb(ranks=8, k_ports=4, message_bytes=1e9, alpha_s=1e-6, b_port_bps=50e9)
    assert ar > 0.0
    hier = tb.hierarchical_two_tier_collective_lb(
        num_nodes=2, gpus_per_node=2,
        traffic_matrix=[[0, 1, 2, 2], [1, 0, 2, 2], [2, 2, 0, 1], [2, 2, 1, 0]],
        k_up=1, alpha_up_s=1e-6, b_up_bps=1e9,
    )
    assert hier["max_node_cut_bytes"] == pytest.approx(8.0)

    nd = tb.node_dedup_alltoall_lb(num_tokens=1024, num_nodes=4, top_k=8, experts_per_node=8)
    assert nd["per_node_assignment_cap"] == 8


# ============================================================================
# Family 7: Multi-Pass Row Reduction, DAG Min-Cut Fusion & Liveness Pebbling
# ============================================================================


def test_fusion_reduction_liveness_bounds() -> None:
    """Multi-pass row reduction (720,896 vs 524,288), DAG min-cut spill, and tree pebbling."""
    # Fits in fast memory -> 1-pass streaming (2W)
    fits = tb.row_reduction_multipass_io(1, 16384, 2, 65536)
    assert fits["fits_fast_mem"] is True
    assert fits["tight_io_per_row"] == 2 * 16384 * 2

    # Exceeds fast memory -> mandatory 3W - M (H=131072 BF16, M=64 KiB -> 720,896 B/row, 1.375x)
    spill = tb.row_reduction_multipass_io(1, 131072, 2, 65536)
    assert spill["fits_fast_mem"] is False
    assert spill["tight_io_per_row"] == 720896
    assert spill["naive_compulsory_per_row"] == 524288
    assert spill["lift_vs_naive"] == pytest.approx(1.375, rel=1e-12)

    cut = tb.dag_cut_spill_io(1000, 400)
    assert cut["fused_spill_floor"] == 1200 and cut["zero_spill_impossible"] is True

    live = tb.dag_liveness_min_cut_lb([10, 10, 10], [[], [], [0, 1]])
    assert live["exact_min_peak_live"] == 30

    tree = tb.complete_binary_tree_pebble_bounds(3, 64)
    assert tree["sethi_ullman_pebbles"] == 4
    assert tree["alloc_before_free_pebbles"] == 5
    assert tree["alloc_before_free_bytes"] == 320


# ============================================================================
# Family 8: Coupled Serving Pareto, Paged KV, Speculative Decoding & PD-Disagg
# ============================================================================


def test_serving_kv_speculative_chunked_and_pd_extreme_ratio_clamping() -> None:
    """Coupled VRAM+HBM serving, paged/prefix KV, speculative decoding, chunked prefill, PD clamping."""
    srv = tb.coupled_serving_pareto_ceiling(
        v_kv=1e10, kv_req=1e8, kv_tok=1e5, w_model=1e10, f_peak=1e14, c_tok=1e9, b_hbm=3e12
    )
    assert srv["b_max_vram"] == 100
    assert srv["theta_coupled_ceiling"] < srv["theta_uncoupled_kv"]

    pkv = tb.paged_kv_fragmentation_bounds([17, 33, 64], 16)
    assert pkv["exact_tokens"] == 114
    assert pkv["paged_slots"] == 144
    assert pkv["waste_tokens"] == 30 <= pkv["worst_case_waste_bound"]

    pfx = tb.prefix_sharing_kv_bounds([100, 120, 80], 64, 16)
    assert pfx["paged_saved_blocks"] == 8

    # Speculative decoding: beneficial vs impossible regimes
    good = tb.speculative_decoding_exact_bounds(Fraction(4, 5), Fraction(10), Fraction(1), Fraction(0))
    assert good["impossible"] is False
    assert good["gamma_star"] == 6
    assert good["optimal_expected_latency"] < good["autoregressive_latency"]

    imposs = tb.speculative_decoding_exact_bounds(Fraction(1, 5), Fraction(10), Fraction(5), Fraction(0))
    assert imposs["impossible"] is True
    assert imposs["gamma_star"] == 0

    cp = tb.chunked_prefill_makespan_bound(4096, 512, 1.0, 0.01, 0.5)
    assert cp["min_chunks"] == 8
    assert cp["interleaved_ttft_floor"] > cp["unchunked_prefill_floor"]

    # Regression: extreme-ratio clamping in pd_disagg_throughput_bounds (must never raise ValueError)
    for r_p, r_d in [(1e-18, 1.0), (1.0, 1e-18), (1e-12, 1e12), (1e12, 1e-12)]:
        res = tb.pd_disagg_throughput_bounds(8, r_p, r_d, 100.0)
        brute = max(min(k * r_p, (8 - k) * r_d, 100.0) for k in range(1, 8))
        assert res["optimal_throughput"] == pytest.approx(brute, rel=1e-12)
        assert 1 <= res["optimal_np"] <= 7
        assert res["optimal_np"] + res["optimal_nd"] == 8


# ============================================================================
# Family 9: Higham Roundoff, Precision-Bandwidth Pareto & Launch-Hiding DAG
# ============================================================================


def test_higham_precision_bw_and_launch_hiding_regressions() -> None:
    """Higham exact Rat roundoff, precision-BW Pareto, & launch-hiding 34<42 / multi-graph 27<31."""
    hi = tb.higham_tree_roundoff_bound(1024, Fraction(1, 2**24))
    assert hi["depth_seq"] == 1023 and hi["depth_tree"] == 10
    assert hi["factor_tree"] < hi["factor_seq"]

    pb = tb.precision_bandwidth_pareto_floor(Fraction(1, 1000), 10000)
    assert pb["p_star"] == 9 and pb["b_star_bits"] == 15
    assert pb["achieved_err_floor"] <= Fraction(1, 1000)
    assert pb["min_hbm_bytes"] == Fraction(18750, 1)

    # Regression 1: heterogeneous serial kernel buffering witness (alpha=10, d=[20, 2, 2] => 34 < 42)
    lh = tb.launch_hidden_dag_bounds([20, 2, 2], 10)
    assert lh["serial_chain_exact_floor"] == pytest.approx(34.0)
    assert lh["eager_floor"] == pytest.approx(34.0)
    assert lh["eager_floor"] < 42.0  # Refutes naive alpha + sum max(alpha, d_i) + d_{K-1}

    # Regression 2: multi-graph CUDA Graph overlap witness (K=4, G=2, a_g=10, a_hw=5, d=[1,1,1,1] => <= 27 < 31)
    mg = tb.launch_hidden_dag_bounds([1, 1, 1, 1], 10, alpha_graph=10, alpha_hw=5, num_graphs=2)
    assert mg["graph_floor"] <= 27
    assert mg["graph_floor"] < 31  # Refutes unsound g*a_g + (k-g)*a_hw + min_dur


# ============================================================================
# Family 10: Unified Comparability Contract (BoundLadder, WallVector8, Pareto)
# ============================================================================


def _check_model_ladder(cert):
    from proofline.commands.flat_reports import _format_comparability_lines

    ladder = cert["bound_ladder"]
    assert ladder["measurement_status"] == "not_provided"
    assert ladder["is_sound"] is None
    assert ladder["measured"] is ladder["exact_rat"]["measured"] is None
    assert ladder["efficiency_sched"] is ladder["efficiency_uncond"] is None
    gaps = ladder["gaps"]
    assert gaps["engineering_headroom"] is gaps["total_gap"] is None
    assert gaps["schedule_tax"] >= 0 and gaps["algorithmic_tax"] >= 0
    line = _format_comparability_lines(cert)[0]
    assert "[Ladder:MODEL_ONLY]" in line and "meas=unavailable" in line and "eta=" not in line


def test_partial_ladder_cannot_issue_four_tier_certificates() -> None:
    from proofline.graph.certificates import emit_bound_ladder_cert

    model = cmp_mod.BoundLadder(10, 12, 13)
    _check_model_ladder({"bound_ladder": model.to_dict()})
    assert model.at_tier("schedule_class") == 13
    for operation in (
        model.gap_decomposition,
        model.efficiency,
        lambda: model.as_interval("uncond"),
        lambda: model.at_tier("measured"),
        lambda: emit_bound_ladder_cert(model),
    ):
        with pytest.raises(ValueError, match="measurement"):
            operation()
    assert cmp_mod.BoundLadder(10, 9, 13).is_sound is False
    for invalid in (True, -1, 0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="t_meas"):
            cmp_mod.BoundLadder(10, 12, 13, invalid)
    for t in (12, 13, 14):
        checked = cmp_mod.BoundLadder(10, 12, 13, t).to_dict()
        assert checked["measured"] == t and checked["is_sound"] is (t >= 13)
        assert checked["efficiency_sched"] == 13 / t


def test_bound_ladder_soundness_falsifier_and_comparability_contract() -> None:
    """BoundLadder monotonicity, soundness falsifier, TIER_MISMATCH, STRICT_DOMINANCE vs OVERLAP."""
    good = cmp_mod.BoundLadder(Fraction(100), Fraction(120), Fraction(150), Fraction(200), label="A")
    assert good.is_sound
    gaps = good.gap_decomposition()
    assert gaps["algorithmic_tax"] + gaps["schedule_tax"] + gaps["engineering_headroom"] == gaps["total_gap"]

    # Soundness falsifier catches T_bound > T_meas
    falsified = cmp_mod.BoundLadder(Fraction(100), Fraction(120), Fraction(210), Fraction(200), label="bad")
    assert not falsified.is_sound
    assert any("soundness_falsified" in msg for msg in falsified.falsification_violations())
    with pytest.raises(ValueError, match="falsified"):
        falsified.as_interval(cmp_mod.BoundTier.SCHEDULE_CLASS)

    # Strict dominance vs engineering-dependent overlap vs TIER_MISMATCH
    ia_sched = good.as_interval(cmp_mod.BoundTier.SCHEDULE_CLASS)
    ib_dom = cmp_mod.IntervalCert(cmp_mod.BoundTier.SCHEDULE_CLASS, Fraction(210), Fraction(260), "B_slower")
    ib_ovl = cmp_mod.IntervalCert(cmp_mod.BoundTier.SCHEDULE_CLASS, Fraction(180), Fraction(240), "B_overlap")
    ib_mis = cmp_mod.IntervalCert(cmp_mod.BoundTier.UNCOND, Fraction(210), Fraction(260), "B_uncond")

    c_dom = cmp_mod.compare_certified(ia_sched, ib_dom)
    c_rev = cmp_mod.compare_certified(ib_dom, ia_sched)
    c_ovl = cmp_mod.compare_certified(ia_sched, ib_ovl)
    c_mis = cmp_mod.compare_certified(ia_sched, ib_mis)

    assert c_dom.verdict is cmp_mod.DominanceVerdict.STRICT_DOMINANCE_AB
    assert c_rev.verdict is cmp_mod.DominanceVerdict.STRICT_DOMINANCE_BA
    assert c_ovl.verdict is cmp_mod.DominanceVerdict.ENGINEERING_DEPENDENT_OVERLAP
    assert c_mis.verdict is cmp_mod.DominanceVerdict.TIER_MISMATCH

    # WallVector8 second-wall speedup cap & non-serialization
    wv = cmp_mod.WallVector8(tc=Fraction(100), hbm=Fraction(250), comm=Fraction(125), launch=Fraction(20))
    hr = wv.headroom_report()
    assert hr["dominant_wall"] == "HBM"
    assert hr["second_wall"] == "Comm"
    assert hr["max_single_wall_speedup"] == Fraction(2, 1)


def test_z3_farkas_exact_parity_on_comparability_lps() -> None:
    """Exact Z3 Farkas parity: T_closed == T_z3_exact, dual_obj == T_z3_exact, CS == 0."""
    pytest.importorskip("z3")

    # 1. Coupled VRAM-remat LP parity across deterministic random instances
    rng = random.Random(20261229)
    for _ in range(5):
        layers = [(Fraction(rng.randint(5, 25)), Fraction(rng.randint(10, 60))) for _ in range(4)]
        lp, t_closed = cmp_mod.build_coupled_vram_remat_lp(
            W_base=Fraction(rng.randint(80, 200)),
            Q_base=Fraction(rng.randint(40, 120)),
            F_tc=Fraction(rng.randint(8, 20)),
            B_hbm=Fraction(rng.randint(4, 15)),
            B_pcie=Fraction(rng.randint(1, 5)),
            M_free_vram=Fraction(rng.randint(5, 30)),
            layers=layers,
            allow_pcie_spill=True,
        )
        cert = cmp_mod.solve_makespan_lp_z3(lp, T_closed_form=t_closed, vram_row_name="vram_capacity")
        assert cert.proven is True
        assert cert.T_z3_exact == t_closed
        assert cert.dual_obj == cert.T_z3_exact
        assert cert.complementary_slackness_exact is True
        assert cert.zero_duality_gap is True
        assert cert.closed_form_parity is True

    # 2. Zero-Bubble (55) and DualPipe (51) LP exact Farkas parity
    for dualpipe, expected in [(False, Fraction(55)), (True, Fraction(51))]:
        lp_pp, t_pp = cmp_mod.build_zb_pipeline_lp(M=16, P=8, T_F=1, T_X=1, T_W=1, dualpipe=dualpipe)
        assert t_pp == expected
        cert_pp = cmp_mod.solve_makespan_lp_z3(lp_pp, T_closed_form=t_pp)
        assert cert_pp.proven is True
        assert cert_pp.T_z3_exact == expected
        assert cert_pp.dual_obj == expected
        assert cert_pp.complementary_slackness_exact is True

    # 3. WallVector8 LP exact Farkas parity + multi-objective Pareto UNSAT certification
    wv = cmp_mod.WallVector8(tc=Fraction(100), hbm=Fraction(250), comm=Fraction(125))
    cert_wv = cmp_mod.solve_makespan_lp_z3(wv.to_makespan_lp(), T_closed_form=wv.wall_max())
    assert cert_wv.proven is True
    assert cert_wv.T_z3_exact == Fraction(250)
    assert cert_wv.shadow_prices["wall_HBM"] == Fraction(1)
    assert cert_wv.shadow_prices["wall_TC"] == Fraction(0)

    m_a = cmp_mod.MultiObjCert(
        "MLA", cmp_mod.BoundTier.SCHEDULE_CLASS,
        cmp_mod.IntervalCert(cmp_mod.BoundTier.SCHEDULE_CLASS, Fraction(100), Fraction(120)),
        cmp_mod.IntervalCert(cmp_mod.BoundTier.SCHEDULE_CLASS, Fraction(1), Fraction(2)),
        cmp_mod.IntervalCert(cmp_mod.BoundTier.SCHEDULE_CLASS, Fraction(20), Fraction(25)),
    )
    m_b = cmp_mod.MultiObjCert(
        "GQA", cmp_mod.BoundTier.SCHEDULE_CLASS,
        cmp_mod.IntervalCert(cmp_mod.BoundTier.SCHEDULE_CLASS, Fraction(140), Fraction(180)),
        cmp_mod.IntervalCert(cmp_mod.BoundTier.SCHEDULE_CLASS, Fraction(3), Fraction(4)),
        cmp_mod.IntervalCert(cmp_mod.BoundTier.SCHEDULE_CLASS, Fraction(30), Fraction(40)),
    )
    pcert = cmp_mod.compare_certified(m_a, m_b, verify_z3=True)
    assert pcert.verdict is cmp_mod.DominanceVerdict.STRICT_DOMINANCE_AB
    assert pcert.z3_dominance_unsat is True
    frontier = cmp_mod.certified_pareto_frontier([m_a, m_b], verify_z3=True)
    assert frontier["frontier"] == ["MLA"]


# ============================================================================
# Static Source-Lint & Upgraded 6-Module Exact Z3 Regression Tests
# ============================================================================


def test_z3_modules_no_float_string_or_slop_hacks() -> None:
    """Static lint: zero RealVal(f\"...\"), RealVal(str(...)), eps_rel=1e-7, 100001, or pinned*0."""
    z3_modules = [
        "proofline/graph/formal_prover.py",
        "proofline/discovery/contractions.py",
        "proofline/fleet/cluster_training.py",
        "proofline/fleet/distributed.py",
        "proofline/fleet/concurrent_certificates.py",
        "proofline/serving/certificates.py",
    ]
    forbidden_patterns = [
        ("RealVal_fstring", re.compile(r'RealVal\(\s*f["\']')),
        ("RealVal_str", re.compile(r"RealVal\(\s*str\(")),
        ("eps_rel_1e-7", re.compile(r"eps_rel\s*=\s*1e-7")),
        ("witness_slop_100001", re.compile(r"\b100001\b")),
        ("dead_pinned_zero", re.compile(r"pinned[_a-zA-Z0-9]*\s*\*\s*0\b")),
    ]
    violations: list[str] = []
    for rel in z3_modules:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for label, pat in forbidden_patterns:
            if pat.search(src):
                violations.append(f"{rel}:{label}")
    assert violations == [], f"Forbidden float-string / slop hacks found: {violations}"


def test_z3_concurrent_hbm_l2_simultaneous_overlap() -> None:
    """Regression: concurrent_certificates.py models HBM and L2 simultaneously (max, not sum)."""
    _require_z3_and_native()
    from proofline.fleet.concurrent_certificates import prove_concurrent_makespan_z3
    from proofline.fleet.packing import ConcurrentWorkloadSpec
    from proofline.hardware.devices import GPU

    dev = GPU(
        "TestConcurrentGPU",
        F=1000e12,
        BW=1000e9,       # 1 TB/s HBM -> 100 MB takes 100 us
        t=1e-6,
        F_fp32=100e12,
        tau_graph=1e-6,
        tau_eager=5e-6,
        sram_bytes=64 * 1024 * 1024,
        sm_sram_bytes=228 * 1024,
        vram_gb=80.0,
        l2_bw_gbs=2000.0,  # 2 TB/s L2 -> 160 MB takes 80 us
        sm_count=100,
    )
    job = ConcurrentWorkloadSpec(
        name="HbmAndL2Job",
        dtype="bf16",
        phase="forward",
        batch_size=1,
        W_tc_flops=1e9,
        Q_hbm_cold_bytes=100e6,       # 100 us on HBM
        Q_l2_reused_bytes=160e6,      # 80 us on L2 (fits L2 working set)
        l2_working_set_bytes=16e6,    # < 64 MB L2 -> no L2 thrash
        peak_vram_bytes=4e9,
        T_crit_solo_s=10e-6,
        n_kernels=2,
    )
    cert = prove_concurrent_makespan_z3([job], dev, mode="multiprocess")
    assert cert["proven"] is True
    _check_model_ladder(cert)
    assert cert["hbm_l2_concurrent_ports"] is True
    assert cert["T_concurrent_floor_us"] == pytest.approx(100.0, rel=1e-5)
    assert cert["T_concurrent_floor_us"] < 150.0  # Must NOT sum 100 + 80 = 180 us!
    assert cert["farkas_sensitivity"]["closed_form_parity"] is True


def test_z3_cluster_training_non_circular_mutation() -> None:
    """Regression: cluster_training.py Z3 prover is non-circular and enforces exact ZB PP floor."""
    _require_z3_and_native()
    from proofline.fleet.cluster_training import prove_cluster_training_z3

    base_report = {
        "model": "TestClusterModel",
        "device": "h100",
        "world_size": 128,
        "fits_vram": True,
        "vram_per_gpu_GiB": 40.0,
        "usable_vram_per_gpu_GiB": 72.0,
        "vram_breakdown_GiB": {"weights": 10.0, "grads": 10.0, "optimizer": 10.0, "activations": 10.0},
        "num_microbatches": 16,
        "global_tokens_per_step": 1_000_000,
        "T_step_with_straggler_ms": 51.1,  # Artificially low heuristic claim!
        "step_mfu_with_straggler_pct": 50.0,
        "ettr": 0.95,
        "fleet_hourly_usd": 256.0,
        "usd_per_1t_tokens": 1000.0,
        "strategy": {"tp": 8, "pp": 8, "vpp_chunks": 1, "pipeline_schedule": "zero_bubble"},
        "topology": {"scale_up_domain_size": 8},
        "step_breakdown_ms": {
            "compute": 48.0,  # 16 microbatches * 3.0 ms -> T_F = T_X = T_W = 1.0 ms -> ZB = 55.0 ms!
            "hbm_and_opt": 0.0,
            "tp_comm_exposed": 0.0,
            "ep_comm_exposed": 0.0,
            "cp_comm_exposed": 0.0,
            "dp_fsdp_exposed": 0.0,
            "pp_bubble_and_p2p": 3.1,
            "straggler_tail": 0.0,
        },
        "reliability": {"ckpt_overhead_pct": 2.0, "fault_recovery_overhead_pct": 3.0},
    }
    res8 = prove_cluster_training_z3(base_report, min_goodput_mfu_pct=20.0, min_ettr=0.90)
    assert res8["z3_available"] is True
    _check_model_ladder(res8)
    assert res8["multi_obj_cert"]["scope"] == "model_only"
    assert res8["proven_physical_floor"] is True
    assert res8["T_pipeline_exact_ms"] == pytest.approx(55.0, rel=1e-9)
    assert res8["T_step_floor_ms"] == pytest.approx(55.0, rel=1e-9)
    assert res8["T_step_floor_ms"] > 51.1

    # Mutating primitive `pp` from 8 -> 16 MUST raise the certified Z3 floor (55.0 -> 63.0 ms)
    mutated = {
        **base_report,
        "strategy": {**base_report["strategy"], "pp": 16},
    }
    res16 = prove_cluster_training_z3(mutated, min_goodput_mfu_pct=20.0, min_ettr=0.90)
    assert res16["T_pipeline_exact_ms"] == pytest.approx(63.0, rel=1e-9)
    assert res16["T_step_floor_ms"] > res8["T_step_floor_ms"]

    # Impossible MFU SLA must return UNSAT with exact core label
    unsat_res = prove_cluster_training_z3(base_report, min_goodput_mfu_pct=99.0, min_ettr=0.90)
    assert unsat_res["status"] == "UNSAT" and unsat_res["feasible"] is False
    assert "target_goodput_mfu_pct" in unsat_res["unsat_core"]


def test_z3_distributed_exact_zb_and_dualpipe_parity() -> None:
    """Regression: distributed.py exact z3.Q zero-slack Farkas parity on 1F1B (69), ZB (55), DualPipe (51)."""
    _require_z3_and_native()
    from proofline.fleet.distributed import prove_distributed_step_z3

    # M=16 microbatches, PP=8, total compute work = 48 us (so stage unit = 3 us -> T_F=T_X=T_W=1 us)
    synthetic_report = {
        "strategy": {"dp": 1, "tp": 1, "pp": 8, "num_microbatches": 16},
        "model_work_flops_per_gpu": 48_000_000.0,
        "opt_work_flops_per_gpu": 0.0,
        "hbm_bytes_per_gpu": 1_000_000.0,
        "flops_available_per_us": 1_000_000.0,      # 48 us compute
        "alu_flops_available_per_us": 1_000_000.0,
        "hbm_bytes_per_us": 1_000_000.0,            # 1 us HBM
        "comm_exposed_us": 0.0,
        "comm_overlapped_us": 0.0,
        "T_step_floor_us": 69.0,
    }
    for sched, expected in [("1f1b", 69.0), ("zero_bubble", 55.0), ("dualpipe", 51.0)]:
        cert = prove_distributed_step_z3(
            None, None, None, None, report=synthetic_report, pipeline_schedule=sched  # type: ignore[arg-type]
        )
        assert cert["proven"] is True
        _check_model_ladder(cert)
        assert cert["T_step_floor_us"] == pytest.approx(expected, rel=1e-9)
        assert cert["farkas_sensitivity"]["closed_form_parity"] is True

    cert_steal = prove_distributed_step_z3(
        None, None, None, None,
        report=synthetic_report,
        pipeline_schedule="zero_bubble",
        sm_stealing_comm_frac=0.1,
    )
    assert cert_steal["proven"] is True
    assert cert_steal["T_step_floor_us"] > 55.0


def test_z3_serving_moe_rtx5090_spill_and_trajectory() -> None:
    """Regression: serving/certificates.py fixes dead pinned*0 and certifies RTX 5090 6.21 GB MoE spill."""
    _require_z3_and_native()
    from proofline.hardware.devices import GPU_PRESETS
    from proofline.serving.certificates import (
        prove_hybrid_moe_offload_bound_z3,
        prove_llm_trajectory_z3,
        prove_moe_routing_bounds_z3,
    )
    from proofline.serving.models import deepseek_v3_config
    from proofline.serving.routing import MoELayerConfig

    ds = deepseek_v3_config()
    rtx5090 = GPU_PRESETS["rtx5090_measured"]

    # DeepSeek-V3 on 32 GB RTX 5090 (n_tokens=4096, capacity_factor=1.25 -> E_min=205)
    off = prove_hybrid_moe_offload_bound_z3(
        ds, rtx5090, quant="w4a16", prompt_len=4096, gen_len=128,
        host_bw_gbs=64.0, n_tokens=4096, capacity_factor=1.25,
    )
    assert off["proven"] is True
    assert off["e_min_active"] == 205
    assert off["min_host_active_experts"] > 100.0
    assert off["min_host_active_spill_MB"] > 5000.0
    assert off["dT_dE_gpu_us_per_expert"] <= 0.0
    assert off["farkas_sensitivity"]["closed_form_parity"] is True

    # MoE routing Z3 proof with capacity factor and tile quantization
    moe_cfg = MoELayerConfig(
        name="DSv3_MoE", d_model=7168, d_expert=2048, n_routed_experts=256, top_k=8, ep_degree=8, tile_m=128
    )
    rt = prove_moe_routing_bounds_z3(moe_cfg, 4096, rtx5090, capacity_factor=1.25, tile_m=128)
    assert rt["proven"] is True
    assert rt["active_experts_min"] == 205
    assert rt["padded_rows_min"] >= 4096 * 8

    # Trajectory Z3 proof with paged-KV, shared prefix, and speculative decoding gamma*
    traj = prove_llm_trajectory_z3(
        ds, rtx5090, prompt_len=1024, gen_len=4, batch_size=1, quant="w4a16",
        page_size_tokens=16, shared_prefix_tokens=512, spec_alpha=0.8, spec_draft_ratio=0.1,
    )
    _check_model_ladder(traj)
    assert traj["proven"] is True
    assert traj["farkas_sensitivity"]["closed_form_parity"] is True
    assert traj["speculative_bound"] is not None
    assert traj["proof_scope"] == "base_prefill_decode_latency_only"
    spec = traj["speculative_bound"]
    assert spec["optimal_gamma"] == 3 and spec["steady_state_gamma"] == 6
    assert spec["horizon_limited"] and spec["search_truncated"]
    assert not spec["finite_request_optimum_proven"] and not spec["steady_state_truncated"]


def test_z3_formal_prover_and_contractions_exact_q() -> None:
    """Regression: formal_prover.py & contractions.py exact z3.Q Farkas parity & non-circularity."""
    _require_z3_and_native()
    from proofline.discovery.contractions import solve_hbl_io_bound
    from proofline.graph.formal_prover import prove_unconditional_l1_z3
    from proofline.graph.ir import ComputeDAG, OpNode
    from proofline.hardware.devices import GPU_PRESETS

    h100 = GPU_PRESETS["h100"]

    # 1. contractions.py exact z3.Q HBL edge-cover & optimal segment lift
    hbl = solve_hbl_io_bound("mk,kn->mn", {"m": 4096, "n": 4096, "k": 4096}, "h100", dtype="bf16", verify_z3=True)
    assert hbl["asymptotic_hbl_exponent_alpha"] == "3/2"
    assert hbl["z3_certificate"]["verified"] is True

    # 2. formal_prover.py non-circularity & exact Farkas parity on a pure-Python ComputeDAG
    dag = ComputeDAG(
        name="TinyTwoOpDAG",
        dtype="bf16",
        param_bytes=32 * 1024 * 1024,
        input_bytes=8 * 1024 * 1024,
        output_bytes=8 * 1024 * 1024,
        nodes=[
            OpNode(
                id=0, name="gemm0", kind="linear",
                W_fwd=2.0 * 1024 * 1024 * 1024, W_bwd_dx=0.0, W_bwd_dw=0.0,
                Q_fwd=24 * 1024 * 1024, Q_bwd_store=0.0, Q_bwd_remat=0.0,
                attrs={"M": 1024, "N": 1024, "K": 1024, "b_a": 2, "b_b": 2, "b_c": 2},
            ),
            OpNode(
                id=1, name="norm1", kind="layernorm",
                W_fwd=4 * 1024 * 1024, W_bwd_dx=0.0, W_bwd_dw=0.0,
                Q_fwd=16 * 1024 * 1024, Q_bwd_store=0.0, Q_bwd_remat=0.0,
                parents=(0,),
            ),
        ],
    )
    cert = prove_unconditional_l1_z3(dag, h100, phase="fwd")
    assert cert.proven is True
    assert cert.z3_refutation_unsat is True
    assert cert.z3_tight_witness_sat is True

    # Perturbing target above exact floor MUST fail UNSAT refutation
    perturbed = prove_unconditional_l1_z3(dag, h100, phase="fwd", target_us=cert.T_floor_us + 1e-2)
    assert perturbed.z3_refutation_unsat is False
    assert perturbed.proven is False


def test_native_cpp_tight_bounds_parity() -> None:
    """C++ _native tight-bound & comparability surfaces match Python/Lean canonical formulas."""
    _require_native()
    from proofline._native import (
        comparison,
        fleet,
        inference,
        launch,
        microarch,
        pareto,
        reduction_search,
        routing,
    )

    assert fleet.zero_bubble_pipeline_lb(8, 16, 1.0, 1.0, 1.0) == pytest.approx(55.0)
    assert fleet.dualpipe_pipeline_lb(8, 16, 1.0, 1.0, 1.0, 0.0, True) == pytest.approx(51.0)
    assert fleet.dualpipe_pipeline_lb(8, 16, 1.0, 1.0, 1.0, 0.0, False) == pytest.approx(57.0)
    assert launch.serial_chain_max_plus_lb(10.0, [20.0, 2.0, 2.0]) == pytest.approx(34.0)
    assert launch.launch_dag_lb(10.0, [1.0, 1.0, 1.0, 1.0], -1.0, 2, 10.0, 5.0) <= 27.0
    assert microarch.pigeonhole_cta_makespan([31.0, 27.0, 23.0, 19.0, 17.0, 15.0], 4) == pytest.approx(38.0)
    assert reduction_search.row_reduction_multipass_io(1.0, 131072.0, 2.0, 65536.0) == pytest.approx(720896.0)
    assert routing.active_experts_capacity_lb(4096, 8, 256, 160) == 205
    assert routing.tiered_moe_offload_spill_lb(205, 64, 44.04e6) == pytest.approx(141 * 44.04e6, rel=1e-12)

    sb = inference.speculative_decoding_bounds(0.8, 10.0, 1.0, 0.0)
    assert sb.gamma_star == 6 and sb.impossible is False

    r_a = comparison.IntervalReading(comparison.BoundTier.SCHEDULE_CLASS, 100.0, 120.0)
    r_b = comparison.IntervalReading(comparison.BoundTier.SCHEDULE_CLASS, 150.0, 180.0)
    r_mis = comparison.IntervalReading(comparison.BoundTier.UNCOND, 150.0, 180.0)
    assert comparison.compare_certified(r_a, r_b).verdict == comparison.DominanceVerdict.STRICT_DOMINANCE_AB
    assert comparison.compare_certified(r_a, r_mis).verdict == comparison.DominanceVerdict.TIER_MISMATCH

    boxes = [
        pareto.IntervalBox(comparison.BoundTier.SCHEDULE_CLASS, [(100.0, 120.0), (1.0, 2.0)]),
        pareto.IntervalBox(comparison.BoundTier.SCHEDULE_CLASS, [(150.0, 180.0), (3.0, 4.0)]),
    ]
    fr = pareto.certified_frontier(boxes)
    assert fr.tier_mismatch is False
    assert list(fr.frontier_indices) == [0]
    assert len(fr.strictly_dominated) == 1


def test_native_hbl_conv_fft_ssm_sort_spmm_and_p1_p5_bounds() -> None:
    """Verify new C++ unified HBL/Conv/FFT/SSM/Sort/SpMM lower bounds and P1-P5 fixes."""
    _require_native()
    from proofline._native import graph as ng

    # 1. Conv 1x1 pointwise matches exact GEMM HBL; 3x3 ResNet tightens over compulsory;
    #    depthwise 3x3 never exceeds feasible compulsory streaming traffic.
    m_sm = 228.0 * 1024.0
    pw = ng.conv_hbl_desc(4.0, 256.0, 512.0, 56.0 * 56.0, 1.0, 1.0, 2.0, 2.0, 2.0)
    pw_gemm = ng.GemmDesc(4.0 * 56.0 * 56.0, 512.0, 256.0, 1.0, 2.0, 2.0, 2.0, b_param_fraction=1.0)
    assert ng.hbl_hk_exact(pw, m_sm) == pytest.approx(ng.gemm_hk_exact(pw_gemm, m_sm), rel=1e-6)

    c3 = ng.conv_hbl_desc(16.0, 256.0, 256.0, 56.0 * 56.0, 9.0, 1.0, 2.0, 2.0, 2.0)
    assert ng.hbl_io_exact(c3, m_sm) > c3.compulsory_reads + c3.compulsory_writes

    dw = ng.conv_hbl_desc(16.0, 256.0, 256.0, 56.0 * 56.0, 9.0, 256.0, 2.0, 2.0, 2.0)
    assert ng.hbl_io_exact(dw, m_sm) == pytest.approx(dw.compulsory_reads + dw.compulsory_writes, rel=1e-9)

    # 2. FFT, SSM/LSTM, External Sort/TopK, and SpMM (ALG_FAMILY cache-line amplification)
    fft = ng.FftDesc(n=1048576.0, batch=4.0, elem_bytes=8.0)
    assert ng.fft_io_exact(fft, 16.0 * 1024.0) >= 2.0 * 4.0 * 1048576.0 * 8.0

    mamba = ng.SsmScanDesc(batch=1.0, seq_len=4096.0, n_heads=16.0, d_model=256.0, d_state=256.0)
    assert ng.ssm_scan_io_exact(mamba, 16.0 * 1024.0) > 4.0 * (4096.0 * 16.0 * 256.0 * 2.0)

    lstm = ng.SsmScanDesc(
        batch=1.0, seq_len=512.0, n_heads=1.0, d_model=1024.0, d_state=1024.0,
        b_act=2.0, b_state=2.0, dense_transition=True,
    )
    assert ng.ssm_scan_io_exact(lstm, 256.0 * 1024.0) >= 512.0 * (1024.0 * 1024.0 * 2.0 - 256.0 * 1024.0) - 1.0

    srt = ng.SortTopkDesc(n=64.0 * 1024.0 * 1024.0, batch=1.0, k=0.0, elem_bytes=4.0, line_bytes=64.0)
    assert ng.sort_topk_io_exact(srt, 16.0 * 1024.0) > 0.0

    # Astra Round-2 SpMV single-column counterexample (m=k=nnz=16, n=1, elem=idx=line=4 -> 264 B).
    spmv_same = ng.SpmmDesc(nnz=16.0, m=16.0, n=1.0, k=16.0, elem_bytes=4.0, idx_bytes=4.0, line_bytes=4.0)
    assert ng.spmm_io_exact(spmv_same, 256.0 * 1024.0) == pytest.approx(264.0)

    spmv_64 = ng.SpmmDesc(
        nnz=100000.0, m=10000.0, n=1.0, k=10000.0, elem_bytes=4.0, idx_bytes=4.0, line_bytes=64.0,
        distinct_b_rows=10000.0, distinct_b_lines=10000.0,
    )
    spmv_4 = ng.SpmmDesc(
        nnz=100000.0, m=10000.0, n=1.0, k=10000.0, elem_bytes=4.0, idx_bytes=4.0, line_bytes=4.0,
        distinct_b_rows=10000.0, distinct_b_lines=10000.0,
    )
    assert ng.spmm_io_exact(spmv_64, 256.0 * 1024.0) > ng.spmm_io_exact(spmv_4, 256.0 * 1024.0)

    # Astra Round-2 regressions: non-param expanded BMM, RFFT-64 FP32 (520 B), padded 31x31 Conv2d.
    bmm_bcast = ng.GemmDesc(
        1.0, 1.0, 16.0, 1024.0, 4.0, 4.0, 4.0,
        a_shared_batch=True, b_shared_batch=True,
    )
    assert ng.gemm_io_exact(bmm_bcast, 256.0, 1.0, False, False) == pytest.approx(4224.0)

    rfft64 = ng.FftDesc(
        n=64.0, batch=1.0, elem_bytes=8.0,
        in_elems=64.0, out_elems=33.0, in_elem_bytes=4.0, out_elem_bytes=8.0, is_real_fft=True,
    )
    assert ng.fft_io_exact(rfft64, 4096.0) == pytest.approx(520.0)

    pad31 = ng.conv_hbl_desc(1.0, 64.0, 64.0, 1.0, 961.0, 1.0, 4.0, 4.0, 4.0, spatial_in=1.0)
    assert ng.hbl_hk_exact(pad31, 256.0) <= 33024.0

    # 3. Astra P1/P2 double-broadcast GEMM must not exceed 4,224 B cold schedule.
    dbl = ng.GemmDesc(
        1.0, 1.0, 16.0, 1024.0, 4.0, 4.0, 4.0,
        aliased_ab=False, output_materialized=True, g_a=True, g_b=False,
        a_param_fraction=1.0, b_param_fraction=1.0,
    )
    assert ng.gemm_io_exact(dbl, 256.0, 1.0, False, False) == pytest.approx(4224.0)
    assert ng.gemm_io_exact(dbl, 256.0, 1.0, False, True) == pytest.approx(4224.0)

    # 4. MemoryTier line_size_bytes parsed cleanly through Python bindings.
    tiers = [
        {"level_name": "hbm", "tier_class": "main_memory", "capacity_per_domain_bytes": 1e9,
         "bandwidth_bps": 1e9, "num_domains": 1, "line_size_bytes": 128.0},
    ]
    mach = ng.Machine(1e12, 1e9, 0.0, 0.0, memory_tiers=tiers)
    assert mach is not None

    # 5. Astra Round-2 disjoint_group_id storage-ID provenance enforcement in Plan binding.
    from proofline.graph.ir import OpNode

    def _gemm_op(nid: int, gid: int, sids: list[int] | None) -> OpNode:
        attrs: dict[str, object] = {
            "m": 2048.0, "n": 2048.0, "k": 2048.0, "batch": 1.0,
            "b_a": 2.0, "b_b": 2.0, "b_c": 2.0, "disjoint_group_id": gid,
        }
        if sids is not None:
            attrs["disjoint_storage_ids"] = sids
        return OpNode(
            nid, "mm", "gemm", 2.0 * (2048.0**3), 0.0, 0.0, 3.0 * 2048.0 * 2048.0 * 2.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False, attrs=attrs,
        )

    pers_tiers = [
        {"level_name": "smem", "tier_class": "on_chip_local", "capacity_per_domain_bytes": 384.0 * 1024.0,
         "bandwidth_bps": 0.0, "num_domains": 170, "persists_across_launches": False},
        {"level_name": "l2", "tier_class": "shared_cache", "capacity_per_domain_bytes": 96e6,
         "bandwidth_bps": 6.5e12, "num_domains": 1, "persists_across_launches": True},
        {"level_name": "hbm", "tier_class": "main_memory", "capacity_per_domain_bytes": 32e9,
         "bandwidth_bps": 1.792e12, "num_domains": 1, "persists_across_launches": True},
    ]
    pers_mach = ng.Machine(209.5e12, 1.792e12, 0.93e-6, 10e-6, memory_tiers=pers_tiers)
    single_est = ng.Plan([_gemm_op(0, 1, [10, 11, 12])], 8e6, 8e6, 8e6).evaluate(
        pers_mach, ng.Phase.PERSISTENT_FORWARD
    )
    disj_est = ng.Plan(
        [_gemm_op(0, 1, [10, 11, 12]), _gemm_op(1, 2, [20, 21, 22])], 16e6, 16e6, 16e6
    ).evaluate(pers_mach, ng.Phase.PERSISTENT_FORWARD)
    uncert_est = ng.Plan(
        [_gemm_op(0, 1, None), _gemm_op(1, 2, None)], 16e6, 16e6, 16e6
    ).evaluate(pers_mach, ng.Phase.PERSISTENT_FORWARD)
    assert single_est.tiers[0].hk_bytes > 0.0
    assert uncert_est.tiers[0].hk_bytes == pytest.approx(single_est.tiers[0].hk_bytes, rel=1e-9)
    assert disj_est.tiers[0].hk_bytes > 1.8 * single_est.tiers[0].hk_bytes
    with pytest.raises(ValueError, match="conflicting disjoint_group_id"):
        ng.Plan([_gemm_op(0, 1, [10, 11]), _gemm_op(1, 2, [10, 21])], 16e6, 16e6, 16e6)
