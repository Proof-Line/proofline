"""Tests for irregular gather, atomic contention, skewed block-sparse attention, and workload contracts."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import re

import pytest

from proofline.scheduling import irregular_bounds as ib
from proofline.scheduling import tight_bounds as tb


REPO_ROOT = Path(__file__).resolve().parents[2]
LEAN_PROOF_PATH = REPO_ROOT / "proofs" / "IrregularSparseAtomicBounds.lean"

# Representative RTX 5090 specs (170 SMs, 1792 GB/s GDDR7, 209.5 TFLOP/s BF16 dense, 104.8 TFLOP/s FP32)
RTX5090_NUM_SMS = 170
RTX5090_HBM_BW_GBS = 1792.0
RTX5090_BF16_TFLOPS = 209.5
RTX5090_FP32_TFLOPS = 104.8
RTX5090_L2_BYTES = 96 * 1024 * 1024
RTX5090_L2_BW_GBS = 5000.0


def test_reexports_from_tight_bounds() -> None:
    expected = (
        "irregular_gather_io_bound",
        "atomic_contention_bounds",
        "dcnv4_gather_and_atomic_bounds",
        "block_sparse_attention_bounds",
        "CustomKernelWorkloadContract",
        "contract_workload_revision",
        "compare_ref_vs_kernel_contracts",
    )
    for name in expected:
        assert name in tb.__all__
        assert getattr(tb, name) is getattr(ib, name)


# ---------------------------------------------------------------------------
# 1. Irregular gather sector amplification bounds
# ---------------------------------------------------------------------------


def test_irregular_gather_exact_amplification_and_monotonicity() -> None:
    # 1024 BF16 elements (2048 B), 32 threads/warp, 32 B sectors -> min 2 sectors/warp
    ideal = ib.irregular_gather_io_bound(
        1024,
        2,
        unique_sectors_per_warp=2,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
    )
    scattered = ib.irregular_gather_io_bound(
        1024,
        2,
        unique_sectors_per_warp=16,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
    )
    worst = ib.irregular_gather_io_bound(
        1024,
        2,
        unique_sectors_per_warp=32,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
    )

    assert ideal["n_warps"] == 32
    assert ideal["ideal_bytes"] == 2048
    assert ideal["min_ideal_sectors_per_warp"] == 2
    assert ideal["sectors_clamped"] is False
    assert ideal["sector_amplified_bytes"] == 2048
    assert ideal["amplification_factor"] == Fraction(1, 1)

    assert scattered["sector_amplified_bytes"] == 32 * 16 * 32
    assert scattered["amplification_factor"] == Fraction(8, 1)
    assert worst["amplification_factor"] == Fraction(16, 1)

    assert ideal["hbm_time_us_exact"] < scattered["hbm_time_us_exact"] < worst["hbm_time_us_exact"]
    assert scattered["hbm_time_us_exact"] == 8 * ideal["hbm_time_us_exact"]


def test_irregular_gather_clamps_below_min_ideal_and_vectorized_lanes() -> None:
    # Vectorized 8 BF16 elems/thread -> 256 elems/warp = 512 B -> min 16 sectors/warp
    res = ib.irregular_gather_io_bound(
        1000,
        2,
        elems_per_thread=8,
        unique_sectors_per_warp=4,  # impossible (< 16), must clamp
    )
    assert res["lanes_per_warp"] == 256
    assert res["n_warps"] == 4
    assert res["min_ideal_sectors_per_warp"] == 16
    assert res["raw_unique_sectors_per_warp"] == Fraction(4, 1)
    assert res["effective_sectors_per_warp"] == Fraction(16, 1)
    assert res["sectors_clamped"] is True
    assert res["sector_amplified_bytes"] == 4 * 16 * 32
    assert res["sector_amplified_bytes"] >= res["ideal_bytes"]
    assert res["amplification_factor"] == Fraction(2048, 2000) == Fraction(128, 125)


def test_irregular_gather_l2_and_hbm_working_set_tiers() -> None:
    # Fits in L2: only compulsory working set hits HBM; L2 serves full sector-amplified traffic
    fits_l2 = ib.irregular_gather_io_bound(
        1_048_576,
        2,
        unique_sectors_per_warp=16,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        l2_bw_gbs=RTX5090_L2_BW_GBS,
        working_set_bytes=4 * 1024 * 1024,
        l2_bytes=RTX5090_L2_BYTES,
    )
    assert fits_l2["hbm_miss_fraction"] == Fraction(0, 1)
    assert fits_l2["hbm_traffic_bytes_exact"] == Fraction(4 * 1024 * 1024, 1)
    assert fits_l2["l2_traffic_bytes_exact"] == fits_l2["sector_amplified_bytes_exact"]
    assert fits_l2["io_floor_us_exact"] == max(
        fits_l2["hbm_time_us_exact"], fits_l2["l2_time_us_exact"]
    )

    # Exceeds L2 (2x L2 capacity -> 50% capacity miss fraction hits HBM)
    overflow_l2 = ib.irregular_gather_io_bound(
        100_000_000,
        2,
        unique_sectors_per_warp=16,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        l2_bw_gbs=RTX5090_L2_BW_GBS,
        working_set_bytes=2 * RTX5090_L2_BYTES,
        l2_bytes=RTX5090_L2_BYTES,
    )
    assert overflow_l2["hbm_miss_fraction"] == Fraction(1, 2)
    assert overflow_l2["hbm_traffic_bytes_exact"] == overflow_l2["sector_amplified_bytes_exact"] * Fraction(1, 2)
    assert overflow_l2["hbm_time_us_exact"] > fits_l2["hbm_time_us_exact"]


def test_irregular_gather_zero_elements_and_validation() -> None:
    empty = ib.irregular_gather_io_bound(0, 2, unique_sectors_per_warp=2, hbm_bw_gbs=1000.0)
    assert empty["n_warps"] == 0
    assert empty["ideal_bytes"] == 0
    assert empty["sector_amplified_bytes"] == 0
    assert empty["amplification_factor"] == Fraction(1, 1)
    assert empty["io_floor_us_exact"] == Fraction(0, 1)

    with pytest.raises(ValueError):
        ib.irregular_gather_io_bound(-1, 2, unique_sectors_per_warp=2)
    with pytest.raises(ValueError):
        ib.irregular_gather_io_bound(32, 2, unique_sectors_per_warp=-1)
    with pytest.raises(ValueError):
        ib.irregular_gather_io_bound(32, 2, unique_sectors_per_warp=2, hbm_bw_gbs=0)


# ---------------------------------------------------------------------------
# 2. Atomic contention bounds
# ---------------------------------------------------------------------------


def test_atomic_contention_smooth_vs_hotspot_and_local_reduction() -> None:
    smooth_counts = [4] * 100  # 400 atomics, max 4
    hotspot_counts = [301] + [1] * 99  # 400 atomics, max 301

    smooth = ib.atomic_contention_bounds(
        smooth_counts,
        atomic_latency_ns=12.0,
        global_atomic_rate_gops=20.0,
        local_reduction_factor=4,
    )
    hotspot = ib.atomic_contention_bounds(
        hotspot_counts,
        atomic_latency_ns=12.0,
        global_atomic_rate_gops=20.0,
        local_reduction_factor=4,
    )

    assert smooth["total_atomics"] == hotspot["total_atomics"] == 400
    assert smooth["max_bin_collisions"] == 4
    assert hotspot["max_bin_collisions"] == 301
    assert smooth["serial_hotspot_ns"] == Fraction(48, 1)
    assert hotspot["serial_hotspot_ns"] == Fraction(3612, 1)
    assert smooth["global_throughput_ns"] == Fraction(20, 1)
    assert smooth["atomic_floor_ns"] < hotspot["atomic_floor_ns"]
    assert smooth["atomic_floor_us"] < hotspot["atomic_floor_us"]
    assert smooth["atomic_order_nondeterministic"] is True
    assert hotspot["atomic_order_nondeterministic"] is True

    # Local reduction factor r=4: ceil(301/4) = 76
    assert hotspot["reduced_max_bin_collisions"] == 76
    assert hotspot["reduced_serial_hotspot_ns"] == Fraction(76 * 12, 1)
    assert hotspot["reduced_total_atomics_lb"] == 76 + 99
    assert Fraction(1, 1) <= hotspot["local_reduction_speedup_upper_bound"] <= Fraction(4, 1)
    assert hotspot["local_reduction_speedup_upper_bound"] == Fraction(301, 76)


def test_atomic_contention_deterministic_single_collision_and_summary_mode() -> None:
    det = ib.atomic_contention_bounds(
        total_atomics=10_000,
        max_bin_collisions=1,
        atomic_latency_ns=12,
        global_atomic_rate_gops=50,
        local_reduction_factor=8,
    )
    assert det["atomic_order_nondeterministic"] is False
    assert det["serial_hotspot_ns"] == Fraction(12, 1)
    assert det["global_throughput_ns"] == Fraction(200, 1)
    assert det["bottleneck"] == "global_throughput"
    assert det["atomic_floor_ns"] == Fraction(200, 1)
    assert det["reduced_max_bin_collisions"] == 1

    with pytest.raises(ValueError):
        ib.atomic_contention_bounds(total_atomics=10, max_bin_collisions=11, atomic_latency_ns=12)
    with pytest.raises(ValueError):
        ib.atomic_contention_bounds(total_atomics=10, max_bin_collisions=0, atomic_latency_ns=12)
    with pytest.raises(ValueError):
        ib.atomic_contention_bounds([2, 3], total_atomics=99, atomic_latency_ns=12)


# ---------------------------------------------------------------------------
# 3. DCNv4 forward gather + backward col2im atomic bounds (RTX 5090)
# ---------------------------------------------------------------------------


def test_dcnv4_rtx5090_smooth_vs_hotspot_and_gather_sensitivity() -> None:
    # RTX 5090 DCNv4: 16 x 56 x 56 x 256, K=9, BF16 (elem_bytes=2) with L2 hierarchy
    smooth_coalesced = ib.dcnv4_gather_and_atomic_bounds(
        16, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=2,
        max_bin_collisions_bwd=36,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
        atomic_latency_ns=12.0,
        l2_bytes=RTX5090_L2_BYTES,
        l2_bw_gbs=RTX5090_L2_BW_GBS,
    )
    smooth_irregular = ib.dcnv4_gather_and_atomic_bounds(
        16, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=16,
        max_bin_collisions_bwd=36,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
        atomic_latency_ns=12.0,
        l2_bytes=RTX5090_L2_BYTES,
        l2_bw_gbs=RTX5090_L2_BW_GBS,
    )
    hotspot_irregular = ib.dcnv4_gather_and_atomic_bounds(
        16, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=16,
        max_bin_collisions_bwd=28_224,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
        atomic_latency_ns=12.0,
        l2_bytes=RTX5090_L2_BYTES,
        l2_bw_gbs=RTX5090_L2_BW_GBS,
    )

    n_out = 16 * 56 * 56 * 256
    assert smooth_coalesced["fwd_effective_flops"] == 9 * n_out * 9
    assert smooth_coalesced["bwd_effective_flops"] == 18 * n_out * 9
    assert smooth_coalesced["fwd_gather_elements"] == 4 * n_out * 9
    assert smooth_coalesced["bwd_total_atomics"] == 4 * n_out * 9
    assert smooth_coalesced["fwd_input_bytes"] == n_out * 2
    assert smooth_coalesced["fwd_compulsory_hbm_bytes"] == 2 * n_out * 2
    assert smooth_coalesced["fwd_gather_amplification"] == Fraction(1, 1)
    assert smooth_irregular["fwd_gather_amplification"] == Fraction(8, 1)
    assert smooth_coalesced["fwd_io_dominates_compute"] is True

    # Without l2_bytes, fwd_floor_us stays on the unconditional compulsory HBM floor (never no-cache!)
    nocache_mode = ib.dcnv4_gather_and_atomic_bounds(
        16, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=2,
        max_bin_collisions_bwd=36,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
        atomic_latency_ns=12.0,
    )
    assert nocache_mode["fwd_tiered_io_floor_us_exact"] is None
    assert nocache_mode["fwd_floor_us_exact"] == nocache_mode["fwd_unconditional_floor_us_exact"]
    assert nocache_mode["fwd_floor_us_exact"] < nocache_mode["fwd_cold_nocache_io_floor_us_exact"]

    # Strict sensitivity to unique_sectors_per_warp_fwd on L2-tiered & no-cache models
    assert smooth_coalesced["fwd_floor_us_exact"] < smooth_irregular["fwd_floor_us_exact"]
    assert smooth_coalesced["combined_floor_us_exact"] < smooth_irregular["combined_floor_us_exact"]
    assert smooth_coalesced["fwd_cold_nocache_io_floor_us_exact"] < smooth_irregular["fwd_cold_nocache_io_floor_us_exact"]

    # Strict sensitivity to max_bin_collisions_bwd (hotspot strictly lifts bwd & combined floors)
    assert smooth_irregular["bwd_atomic_hotspot_dominates"] is False
    assert hotspot_irregular["bwd_atomic_hotspot_dominates"] is True
    assert smooth_irregular["bwd_atomic_floor_us_exact"] < hotspot_irregular["bwd_atomic_floor_us_exact"]
    assert smooth_irregular["bwd_floor_us_exact"] < hotspot_irregular["bwd_floor_us_exact"]
    assert smooth_irregular["combined_floor_us_exact"] < hotspot_irregular["combined_floor_us_exact"]

    # With finite global_atomic_rate_gops (B=1 -> 28.9M atomics -> 289.0 us global floor at 100 Gops):
    # hotspot (338.69 us) still strictly dominates global throughput (289.0 us)
    b1_smooth = ib.dcnv4_gather_and_atomic_bounds(
        1, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=16,
        max_bin_collisions_bwd=36,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
        atomic_latency_ns=12.0,
        global_atomic_rate_gops=100.0,
    )
    b1_hotspot = ib.dcnv4_gather_and_atomic_bounds(
        1, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=16,
        max_bin_collisions_bwd=28_224,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
        atomic_latency_ns=12.0,
        global_atomic_rate_gops=100.0,
    )
    assert b1_smooth["bwd_atomic"]["bottleneck"] == "global_throughput"
    assert b1_hotspot["bwd_atomic"]["bottleneck"] == "serial_hotspot"
    assert b1_smooth["bwd_floor_us_exact"] < b1_hotspot["bwd_floor_us_exact"]


def test_rtx5090_ground_truth_non_falsification() -> None:
    """Lower bounds must NEVER exceed measured RTX 5090 Triton p50 runtimes (L2-flushed)."""
    # 1. DCNv4 forward (16x56x56x256, K=9, BF16): measured Triton p50 = 464.0 us
    dcn_measured_us = 464.0
    dcn_l2 = ib.dcnv4_gather_and_atomic_bounds(
        16, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=2,
        max_bin_collisions_bwd=36,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
        atomic_latency_ns=12.0,
        groups=4,
        l2_bytes=RTX5090_L2_BYTES,
        l2_bw_gbs=RTX5090_L2_BW_GBS,
    )
    assert dcn_l2["fwd_offset_mask_bytes"] > 0
    assert dcn_l2["fwd_unconditional_floor_us"] < dcn_l2["fwd_floor_us"] < dcn_measured_us

    # Also verify unconditional floor without l2_bytes stays strictly below measured runtime
    dcn_uncond = ib.dcnv4_gather_and_atomic_bounds(
        16, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=2,
        max_bin_collisions_bwd=36,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
        atomic_latency_ns=12.0,
        groups=4,
    )
    assert dcn_uncond["fwd_floor_us"] == dcn_uncond["fwd_unconditional_floor_us"]
    assert dcn_uncond["fwd_floor_us"] < dcn_measured_us

    # 2. Block-Sparse 8k 12.5% (B=1, H=4, seq=8192, d=128, 64x64, 17.18 GFLOPs):
    #    measured Triton uniform = 164.8 us, heavy_skew = 375.3 us
    bs_uniform_measured_us = 164.8
    bs_skew_measured_us = 375.3

    bs_unif = ib.block_sparse_attention_bounds(
        batch=1,
        n_heads=4,
        seq_q=8192,
        seq_k=8192,
        head_dim=128,
        block_m=64,
        block_n=64,
        active_blocks_per_q_block=[16] * 128,
        num_sms=RTX5090_NUM_SMS,
        peak_flops_tflops=RTX5090_BF16_TFLOPS,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        elem_bytes=2,
        l2_bytes=RTX5090_L2_BYTES,
        l2_bw_gbs=RTX5090_L2_BW_GBS,
    )
    bs_skew = ib.block_sparse_attention_bounds(
        batch=1,
        n_heads=4,
        seq_q=8192,
        seq_k=8192,
        head_dim=128,
        block_m=64,
        block_n=64,
        active_blocks_per_q_block=[128] * 16 + [0] * 112,
        num_sms=RTX5090_NUM_SMS,
        peak_flops_tflops=RTX5090_BF16_TFLOPS,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        elem_bytes=2,
        l2_bytes=RTX5090_L2_BYTES,
        l2_bw_gbs=RTX5090_L2_BW_GBS,
    )

    assert bs_unif["effective_flops"] == bs_skew["effective_flops"] == 17_179_869_184
    assert bs_unif["dense_overestimate_ratio"] == Fraction(8, 1)
    assert bs_unif["static_makespan_floor_us"] < bs_uniform_measured_us
    assert (
        bs_unif["static_makespan_floor_us"]
        < bs_skew["static_makespan_floor_us"]
        < bs_skew_measured_us
    )


# ---------------------------------------------------------------------------
# 4. Block-sparse attention & skewed CTA makespan bounds (RTX 5090 8k 12.5%)
# ---------------------------------------------------------------------------


def test_block_sparse_attention_rtx5090_8k_12p5pct_uniform_vs_heavy_skew() -> None:
    # 8192 / 64 = 128 Q-tiles, 128 KV-tiles -> 16384 dense blocks; 2048 active = 12.5% (exact 8x ratio)
    uniform_pattern = [16] * 128
    heavy_skew_pattern = [128] * 16 + [0] * 112

    unif = ib.block_sparse_attention_bounds(
        batch=1,
        n_heads=1,
        seq_q=8192,
        seq_k=8192,
        head_dim=128,
        block_m=64,
        block_n=64,
        active_blocks_per_q_block=uniform_pattern,
        num_sms=RTX5090_NUM_SMS,
        peak_flops_tflops=RTX5090_BF16_TFLOPS,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        elem_bytes=2,
    )
    skew = ib.block_sparse_attention_bounds(
        batch=1,
        n_heads=1,
        seq_q=8192,
        seq_k=8192,
        head_dim=128,
        block_m=64,
        block_n=64,
        active_blocks_per_q_block=heavy_skew_pattern,
        num_sms=RTX5090_NUM_SMS,
        peak_flops_tflops=RTX5090_BF16_TFLOPS,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        elem_bytes=2,
    )

    assert unif["total_q_blocks_per_head"] == 128
    assert unif["total_kv_blocks_per_head"] == 128
    assert unif["dense_blocks_total"] == 16384
    assert unif["active_blocks_total"] == skew["active_blocks_total"] == 2048
    assert unif["density"] == skew["density"] == Fraction(1, 8)
    assert unif["dense_overestimate_ratio"] == skew["dense_overestimate_ratio"] == Fraction(8, 1)
    assert unif["dense_flops"] == 8 * unif["effective_flops"]
    assert unif["effective_flops"] == skew["effective_flops"] == 4 * 2048 * 64 * 64 * 128
    assert unif["avg_work_floor_us_exact"] == skew["avg_work_floor_us_exact"]

    # Heavy skew strictly lifts straggler & static makespan over uniform!
    assert unif["straggler_floor_us_exact"] < skew["straggler_floor_us_exact"]
    assert unif["static_makespan_floor_us_exact"] < skew["static_makespan_floor_us_exact"]
    assert skew["straggler_floor_us_exact"] == 8 * unif["straggler_floor_us_exact"]

    # Split-KV / work-stealing reduces heavy-skew makespan floor back toward avg work
    assert skew["split_kv_makespan_floor_us_exact"] < skew["static_makespan_floor_us_exact"]
    assert skew["split_kv_makespan_floor_us_exact"] <= skew["static_makespan_floor_us_exact"]
    assert skew["skew_penalty_ratio"] > Fraction(1, 1)
    assert skew["work_stealing_speedup_upper_bound"] > Fraction(1, 1)


def test_block_sparse_attention_all_tiles_mode_wave_quantization_and_sram() -> None:
    # 2 heads x 128 Q-tiles = 256 > 170 SMs -> triggers wave quantization (>1 wave)
    per_tile = [32] * 256
    res_all = ib.block_sparse_attention_bounds(
        batch=1,
        n_heads=2,
        seq_q=8192,
        seq_k=8192,
        head_dim=128,
        block_m=64,
        block_n=64,
        active_blocks_per_q_block=per_tile,
        num_sms=RTX5090_NUM_SMS,
        peak_flops_tflops=RTX5090_BF16_TFLOPS,
        hbm_bw_gbs=100_000.0,  # compute-bound so wave quantization is clearly visible
        elem_bytes=2,
    )
    assert res_all["per_head_pattern"] is False
    # 256 identical CTAs on 170 SMs requires at least 2 full waves => wave lb == 2 * single CTA
    assert res_all["wave_quantized_compute_us_exact"] == 2 * res_all["straggler_floor_us_exact"]
    assert res_all["static_makespan_floor_us_exact"] >= res_all["wave_quantized_compute_us_exact"]
    assert res_all["split_kv_makespan_floor_us_exact"] <= res_all["static_makespan_floor_us_exact"]

    # Small SRAM forces red-blue pebble reload spills above base IO
    no_sram = ib.block_sparse_attention_bounds(
        batch=1, n_heads=1, seq_q=256, seq_k=256, head_dim=128,
        block_m=64, block_n=64, active_blocks_per_q_block=[4, 4, 4, 4],
        num_sms=16, peak_flops_tflops=100.0, hbm_bw_gbs=1000.0, elem_bytes=2,
    )
    tiny_sram = ib.block_sparse_attention_bounds(
        batch=1, n_heads=1, seq_q=256, seq_k=256, head_dim=128,
        block_m=64, block_n=64, active_blocks_per_q_block=[4, 4, 4, 4],
        num_sms=16, peak_flops_tflops=100.0, hbm_bw_gbs=1000.0, elem_bytes=2,
        sram_bytes=16384,
    )
    assert tiny_sram["total_io_bytes_exact"] > no_sram["total_io_bytes_exact"]

    # Validation checks
    with pytest.raises(ValueError):
        ib.block_sparse_attention_bounds(
            batch=1, n_heads=1, seq_q=256, seq_k=256, head_dim=64,
            block_m=64, block_n=64, active_blocks_per_q_block=[5, 0, 0, 0],  # 5 > 4 KV blocks
            num_sms=16, peak_flops_tflops=100.0, hbm_bw_gbs=1000.0,
        )
    with pytest.raises(ValueError):
        ib.block_sparse_attention_bounds(
            batch=1, n_heads=2, seq_q=256, seq_k=256, head_dim=64,
            block_m=64, block_n=64, active_blocks_per_q_block=[1, 1, 1],  # wrong length
            num_sms=16, peak_flops_tflops=100.0, hbm_bw_gbs=1000.0,
        )


# ---------------------------------------------------------------------------
# 5. CustomKernelWorkloadContract, workload_revision, & ruler alignment audit
# ---------------------------------------------------------------------------


def test_workload_revision_separates_distributions_and_aligns_implementations() -> None:
    dcn_smooth = ib.dcnv4_gather_and_atomic_bounds(
        16, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=2,
        max_bin_collisions_bwd=36,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
    )
    dcn_hotspot = ib.dcnv4_gather_and_atomic_bounds(
        16, 56, 56, 256, 9,
        elem_bytes=2,
        unique_sectors_per_warp_fwd=16,
        max_bin_collisions_bwd=28_224,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
        peak_flops_tflops=RTX5090_FP32_TFLOPS,
    )

    c_dcn_ref_smooth = ib.CustomKernelWorkloadContract(
        kernel_name="dcnv4_pytorch_ref",
        algorithm_family="dcnv4",
        source_kind="pytorch_ref",
        effective_flops=dcn_smooth["fwd_effective_flops"],
        ideal_io_bytes=dcn_smooth["fwd_ideal_io_bytes"],
        sector_amplified_bytes=dcn_smooth["fwd_sector_amplified_io_bytes"],
        active_ratio=Fraction(1, 1),
        max_bin_collisions=36,
        max_cta_work_units=36,
        mean_cta_work_units=Fraction(36, 1),
        distribution_tag="smooth",
        distribution_summary=(("offset_std", "0.5"), ("sectors_per_warp", "2")),
    )
    c_dcn_triton_smooth = ib.CustomKernelWorkloadContract(
        kernel_name="dcnv4_triton",
        algorithm_family="dcnv4",
        source_kind="triton_kernel",
        effective_flops=dcn_smooth["fwd_effective_flops"],
        ideal_io_bytes=dcn_smooth["fwd_ideal_io_bytes"],
        sector_amplified_bytes=dcn_smooth["fwd_sector_amplified_io_bytes"],
        active_ratio=Fraction(1, 1),
        max_bin_collisions=36,
        max_cta_work_units=36,
        mean_cta_work_units=Fraction(36, 1),
        distribution_tag="smooth",
        distribution_summary=(("sectors_per_warp", "2"), ("offset_std", "0.5")),  # order-invariant
    )
    c_dcn_hotspot = ib.CustomKernelWorkloadContract(
        kernel_name="dcnv4_triton",
        algorithm_family="dcnv4",
        source_kind="triton_kernel",
        effective_flops=dcn_hotspot["fwd_effective_flops"],
        ideal_io_bytes=dcn_hotspot["fwd_ideal_io_bytes"],
        sector_amplified_bytes=dcn_hotspot["fwd_sector_amplified_io_bytes"],
        active_ratio=Fraction(1, 1),
        max_bin_collisions=28_224,
        max_cta_work_units=36,
        mean_cta_work_units=Fraction(36, 1),
        distribution_tag="hotspot",
        distribution_summary=(("offset_std", "0.0"), ("sectors_per_warp", "16")),
    )

    rev_ref = ib.contract_workload_revision(c_dcn_ref_smooth)
    rev_triton = ib.contract_workload_revision(c_dcn_triton_smooth)
    rev_hotspot = ib.contract_workload_revision(c_dcn_hotspot)

    assert re.fullmatch(r"workload-irregular-v1:[0-9a-f]{32}", rev_ref)
    assert rev_ref == rev_triton
    assert rev_ref != rev_hotspot

    # Aligned RTX 5090 DCNv4 Ref vs Triton passes cleanly with work_ratio == 1.0 < 1.5
    aligned_dcn = ib.compare_ref_vs_kernel_contracts(c_dcn_ref_smooth, c_dcn_triton_smooth)
    assert aligned_dcn["comparable"] is True
    assert aligned_dcn["ruler_misaligned"] is False
    assert aligned_dcn["strictly_aligned"] is True
    assert aligned_dcn["work_ratio"] == Fraction(1, 1)
    assert aligned_dcn["work_ratio_float"] == 1.0

    # Smooth vs Hotspot is rejected as distribution/collision mismatch
    dist_mismatch = ib.compare_ref_vs_kernel_contracts(c_dcn_ref_smooth, c_dcn_hotspot)
    assert dist_mismatch["comparable"] is False
    assert dist_mismatch["ruler_misaligned"] is True
    assert "distribution_tag_mismatch" in dist_mismatch["mismatch_reasons"]
    assert "collision_regime_mismatch" in dist_mismatch["mismatch_reasons"]


def test_compare_contracts_catches_misaligned_8p1x_and_30p6x_rulers_and_passes_8k_sparse() -> None:
    bs_unif = ib.block_sparse_attention_bounds(
        batch=1, n_heads=1, seq_q=8192, seq_k=8192, head_dim=128,
        block_m=64, block_n=64, active_blocks_per_q_block=[16] * 128,
        num_sms=RTX5090_NUM_SMS, peak_flops_tflops=RTX5090_BF16_TFLOPS,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
    )
    bs_skew = ib.block_sparse_attention_bounds(
        batch=1, n_heads=1, seq_q=8192, seq_k=8192, head_dim=128,
        block_m=64, block_n=64, active_blocks_per_q_block=[128] * 16 + [0] * 112,
        num_sms=RTX5090_NUM_SMS, peak_flops_tflops=RTX5090_BF16_TFLOPS,
        hbm_bw_gbs=RTX5090_HBM_BW_GBS,
    )

    # 1. Aligned 8k 12.5% Block-Sparse Ref vs Triton passes (work_ratio == 1.0 < 1.5)
    c_bs_ref_unif = ib.CustomKernelWorkloadContract(
        kernel_name="block_sparse_pytorch_ref",
        algorithm_family="block_sparse_attention",
        source_kind="pytorch_ref",
        effective_flops=bs_unif["effective_flops"],
        ideal_io_bytes=bs_unif["total_io_bytes"],
        sector_amplified_bytes=bs_unif["total_io_bytes"],
        active_ratio=bs_unif["density"],
        max_bin_collisions=1,
        max_cta_work_units=16,
        mean_cta_work_units=Fraction(16, 1),
        distribution_tag="uniform",
        distribution_summary=(("density", "1/8"),),
    )
    c_bs_triton_unif = ib.CustomKernelWorkloadContract(
        kernel_name="block_sparse_triton",
        algorithm_family="block_sparse_attention",
        source_kind="triton_kernel",
        effective_flops=bs_unif["effective_flops"],
        ideal_io_bytes=bs_unif["total_io_bytes"],
        sector_amplified_bytes=bs_unif["total_io_bytes"],
        active_ratio=bs_unif["density"],
        max_bin_collisions=1,
        max_cta_work_units=16,
        mean_cta_work_units=Fraction(16, 1),
        distribution_tag="uniform",
        distribution_summary=(("density", "1/8"),),
    )
    c_bs_triton_skew = ib.CustomKernelWorkloadContract(
        kernel_name="block_sparse_triton",
        algorithm_family="block_sparse_attention",
        source_kind="triton_kernel",
        effective_flops=bs_skew["effective_flops"],
        ideal_io_bytes=bs_skew["total_io_bytes"],
        sector_amplified_bytes=bs_skew["total_io_bytes"],
        active_ratio=bs_skew["density"],
        max_bin_collisions=1,
        max_cta_work_units=128,
        mean_cta_work_units=Fraction(16, 1),
        distribution_tag="heavy_skew",
        distribution_summary=(("density", "1/8"),),
    )

    assert ib.contract_workload_revision(c_bs_ref_unif) == ib.contract_workload_revision(c_bs_triton_unif)
    assert ib.contract_workload_revision(c_bs_triton_unif) != ib.contract_workload_revision(c_bs_triton_skew)

    aligned_bs = ib.compare_ref_vs_kernel_contracts(c_bs_ref_unif, c_bs_triton_unif)
    assert aligned_bs["comparable"] is True
    assert aligned_bs["ruler_misaligned"] is False
    assert aligned_bs["work_ratio"] == Fraction(1, 1)

    # 2. Catch 8.1x misaligned ruler (dense-charged Ref vs sparse Triton)
    dense_overcharged_flops_8p1x = (bs_unif["effective_flops"] * 81) // 10
    c_bs_dense_ref_8p1x = ib.CustomKernelWorkloadContract(
        kernel_name="dense_charged_ref",
        algorithm_family="block_sparse_attention",
        source_kind="pytorch_ref",
        effective_flops=dense_overcharged_flops_8p1x,
        ideal_io_bytes=bs_unif["total_io_bytes"],
        sector_amplified_bytes=bs_unif["total_io_bytes"],
        active_ratio=Fraction(1, 1),
        max_bin_collisions=1,
        max_cta_work_units=128,
        mean_cta_work_units=Fraction(128, 1),
        distribution_tag="uniform",
    )
    audit_8p1x = ib.compare_ref_vs_kernel_contracts(c_bs_dense_ref_8p1x, c_bs_triton_unif)
    assert audit_8p1x["comparable"] is False
    assert audit_8p1x["ruler_misaligned"] is True
    assert audit_8p1x["work_comparable"] is False
    assert audit_8p1x["work_ratio_float"] == pytest.approx(8.1, rel=1e-6)
    assert "effective_flops_misaligned" in audit_8p1x["mismatch_reasons"]

    # 3. Catch 30.6x misaligned ruler (unfused dense/grid-sample Ref vs outer-IO-guessed Triton)
    c_dcn_ref_30p6x = ib.CustomKernelWorkloadContract(
        kernel_name="unfused_grid_sample_ref",
        algorithm_family="dcnv4",
        source_kind="pytorch_ref",
        effective_flops=306_000_000,
        ideal_io_bytes=100_000_000,
        sector_amplified_bytes=100_000_000,
        active_ratio=Fraction(1, 1),
        max_bin_collisions=36,
        max_cta_work_units=36,
        mean_cta_work_units=Fraction(36, 1),
        distribution_tag="smooth",
    )
    c_dcn_outer_io_triton = ib.CustomKernelWorkloadContract(
        kernel_name="outer_io_guessed_triton",
        algorithm_family="dcnv4",
        source_kind="triton_kernel",
        effective_flops=10_000_000,
        ideal_io_bytes=10_000_000,
        sector_amplified_bytes=10_000_000,
        active_ratio=Fraction(1, 1),
        max_bin_collisions=36,
        max_cta_work_units=36,
        mean_cta_work_units=Fraction(36, 1),
        distribution_tag="smooth",
    )
    audit_30p6x = ib.compare_ref_vs_kernel_contracts(c_dcn_ref_30p6x, c_dcn_outer_io_triton)
    assert audit_30p6x["comparable"] is False
    assert audit_30p6x["ruler_misaligned"] is True
    assert audit_30p6x["work_ratio"] == Fraction(153, 5)
    assert audit_30p6x["work_ratio_float"] == pytest.approx(30.6)
    assert "effective_flops_misaligned" in audit_30p6x["mismatch_reasons"]


# ---------------------------------------------------------------------------
# 6. Static audit of standalone Lean 4 formalization
# ---------------------------------------------------------------------------


def test_lean_proof_file_clean_and_zero_sorry_zero_axiom() -> None:
    assert LEAN_PROOF_PATH.is_file(), f"missing Lean proof file: {LEAN_PROOF_PATH}"
    text = LEAN_PROOF_PATH.read_text(encoding="utf-8")

    # Strip block comments /- ... -/ and line comments -- ...
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_lines = [line.split("--", 1)[0] for line in no_block.splitlines()]
    code = "\n".join(code_lines)

    assert "import Std" in code
    assert "Mathlib" not in code
    assert not re.search(r"\bsorry\b", code), "Lean proof must contain zero `sorry`"
    assert not re.search(r"^\s*axiom\b", code, flags=re.MULTILINE), (
        "Lean proof must declare zero custom `axiom`s"
    )
    assert "native_decide" not in code
    assert not re.search(r"\bunsafe\b", code)

    # Key required theorems & RTX 5090 witnesses are present
    for thm in (
        "gather_sector_amp_ge_ideal",
        "gather_sector_amp_strict_mono",
        "compulsory_hbm_le_sector_amp",
        "cache_tiered_hbm_sandwich",
        "cache_tiered_hbm_resident",
        "cache_tiered_hbm_spill_strict_mono",
        "atomic_hotspot_ge_serial",
        "atomic_hotspot_ge_global",
        "atomic_hotspot_strict_dominance",
        "local_reduction_monotone",
        "sparse_work_le_dense",
        "sparse_dense_ratio_exact",
        "graham_makespan_ge_max",
        "graham_makespan_ge_avg",
        "skewed_cta_strictly_beats_balanced_lb",
        "split_kv_reduces_straggler",
        "rtx5090_8k_12p5pct_dense_overestimate",
        "rtx5090_skewed_cta_witness",
        "rtx5090_dcnv4_hotspot_witness",
        "rtx5090_dcnv4_l2_resident_witness",
    ):
        assert re.search(rf"\btheorem\s+{thm}\b", code), f"missing theorem {thm}"
