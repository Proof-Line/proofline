"""Canonical stdlib-only evaluators for Proofline v3.0.0 machine-checked Lean 4 tight lower bounds.

Zero external dependencies (pure Python stdlib only: `math`, `decimal`, `fractions`, `dataclasses`).
The following Lean sources cover core mathematical statements, not Python execution,
finite search budgets, numerical sampling or fitted hardware inputs:

- **Track A (I/O & Memory Hierarchy):**
  `proofs/LoomisWhitneyGEMM.lean`, `proofs/CausalFlashAttentionIO.lean`,
  `proofs/KTierHierarchyBounds.lean`
- **Track B (Rematerialization, Microkernel SFU & Distributed/MoE/Pipeline):**
  `proofs/BinomialRematerialization.lean`, `proofs/MicrokernelMinimaxSFU.lean`,
  `proofs/MoECollectiveTightBounds.lean`
- **Track C (Fusion/Liveness, Serving/KV-Cache & Numerical Roundoff/Launch):**
  `proofs/FusionReductionLivenessBounds.lean`, `proofs/ServingDecodeKVCacheBounds.lean`,
  `proofs/NumericalRoundoffLaunchBounds.lean`
"""

from __future__ import annotations

import decimal
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    # Utilities
    "ceil_div",
    "ceil_log",
    "ceil_log2",
    "align_up",
    # Track A: GEMM, SDPA, CTA Waves, K-Tier Hierarchy, Little's Law, SMEM, Sectors
    "gemm_cold_access_bytes",
    "gemm_cold_zero_loss_io",
    "gemm_integer_segment_io_lower_bound",
    "gemm_unmaterialized_io",
    "gemm_rmw_additive_io_bound",
    "gemm_rmw_hybrid_io",
    "piecewise_rectangular_gemm_io",
    "hbl_optimal_segment_lift",
    "hbl_optimal_pebble_bound",
    "causal_active_pairs",
    "causal_tile_kv_positions",
    "mixed_precision_online_sdpa_io",
    "sdpa_allow_p_mat_crossovers",
    "sdpa_unified_spill_io",
    "sdpa_backward_online_io",
    "gqa_flash_q_outer_resident_cap",
    "gqa_flash_q_outer_min_io",
    "sram_split_bilinear_min_rate",
    "causal_cta_workloads",
    "cta_two_wave_minimax_floor",
    "MemoryTierSpec",
    "ktier_cumulative_capacities",
    "ktier_compulsory_bytes",
    "ktier_domainwise_epoch_bytes",
    "ktier_hierarchy_makespan",
    "check_hk_bandwidth_capacity_cliff",
    "littles_law_effective_bw",
    "inflight_littles_law_ticks",
    "smem_bank_conflict_degree",
    "smem_stride_bank_replay",
    "xor_swizzle_bank",
    "warp_sector_coalescing_bytes",
    "warp_sector_amplification",
    # Track B: Revolve/Byte-Coupled Remat, Microkernel SFU/Estrin/Cliff, Collectives/MoE/Pipelines
    "binom",
    "revolve_capacity",
    "revolve_credit",
    "revolve_opt_repetition",
    "revolve_min_recomp",
    "revolve_construct_plan",
    "hetero_selective_density_lb",
    "hetero_layer_cake_binomial_lb",
    "byte_coupled_slot_cap",
    "byte_coupled_multireplay_lb",
    "bplan_exact_dp_opt",
    "coupled_farkas_remat_floor",
    "microkernel_optimal_offload",
    "eval_poly_exact",
    "barycentric_weights",
    "de_la_vallee_poussin_lb",
    "CERTIFIED_SFU_DEGREE_TABLE",
    "certify_min_estrin_degree",
    "estrin_critical_path_cycles",
    "resident_warps",
    "aligned_warp_regs",
    "arch_resident_warps",
    "arch_occupancy_cliff_drop",
    "fractional_strictly_beats_binary_check",
    "exp2_shift_scaled_error_lb",
    "occupancy_cliff_veto",
    "kport_allreduce_lb",
    "kport_unidirectional_collective_lb",
    "hierarchical_two_tier_collective_lb",
    "sm_stealing_optimal_makespan",
    "balanced_vector",
    "is_majorized",
    "moe_dropped_tokens",
    "moe_active_experts_lb",
    "moe_tile_quantization_rows",
    "upgraded_tiered_moe_offload_spill",
    "moe_straggler_peak_lb",
    "node_dedup_alltoall_lb",
    "zero_bubble_pipeline_lb",
    "asymmetric_1f1b_lb",
    "dualpipe_warmup_cooldown_lb",
    "dualpipe_pipeline_lb",
    "interleaved_1f1b_pipeline_lb",
    "barrier_cut_additive_roofline",
    # Track C: Fusion/Reduction/Liveness, Serving/KV/SpecDecode/PD, Higham/Precision/Launch
    "row_reduction_multipass_io",
    "dag_cut_spill_io",
    "dag_liveness_peak_for_order",
    "dag_liveness_min_cut_lb",
    "sethi_ullman_number",
    "complete_binary_tree",
    "complete_binary_tree_pebble_bounds",
    "coupled_serving_pareto_ceiling",
    "paged_kv_fragmentation_bounds",
    "prefix_sharing_kv_bounds",
    "speculative_geom_sum",
    "speculative_phi",
    "speculative_decoding_exact_bounds",
    "chunked_prefill_makespan_bound",
    "pd_disagg_throughput_bounds",
    "higham_acc_factor_exact",
    "higham_acc_factor_float",
    "higham_tree_roundoff_bound",
    "quantization_err_floor",
    "precision_bandwidth_pareto_floor",
    "mixed_precision_lagrangian_floor",
    "launch_hidden_dag_bounds",
    # Irregular Gather, Atomic Contention, Skewed Block-Sparse & Workload Contracts
    "irregular_gather_io_bound",
    "atomic_contention_bounds",
    "dcnv4_gather_and_atomic_bounds",
    "block_sparse_attention_bounds",
    "CustomKernelWorkloadContract",
    "contract_workload_revision",
    "compare_ref_vs_kernel_contracts",
]


def _to_fraction(x: Fraction | int | float) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    return Fraction(str(x))


def ceil_div(n: int, d: int) -> int:
    """Exact integer ceiling division for `n >= 0, d > 0`."""
    if d <= 0:
        raise ValueError(f"denominator must be positive, got {d}")
    if n <= 0:
        return 0
    return (n + d - 1) // d


def ceil_log(base: int, n: int) -> int:
    """Exact `ceil(log_base(n))` matching Lean `ceilLog` for `base >= 2`."""
    if base < 2:
        raise ValueError("base must be >= 2")
    if n <= 1:
        return 0
    h = 0
    p = 1
    while p < n:
        p *= base
        h += 1
    return h


def ceil_log2(n: int) -> int:
    """Exact `ceil(log2(n))` for `n >= 1` (`0` for `n <= 1`), matching Lean `ceilLog2`."""
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def align_up(line_size: int, byte_count: int) -> int:
    """Exact cache-line / sector alignment `ceil(byte_count / line_size) * line_size`."""
    if line_size <= 0:
        raise ValueError(f"line_size must be positive, got {line_size}")
    if byte_count <= 0:
        return 0
    return ceil_div(byte_count, line_size) * line_size


# =============================================================================
# TRACK A: LoomisWhitneyGEMM.lean, CausalFlashAttentionIO.lean, KTierHierarchyBounds.lean
# =============================================================================


def gemm_cold_access_bytes(
    m: int,
    n: int,
    k: int,
    *,
    b_a: float = 2.0,
    b_b: float = 2.0,
    b_c: float = 2.0,
    batch: int = 1,
    a_shared_across_batch: bool = False,
    b_shared_across_batch: bool = False,
) -> float:
    """Cold-access compulsory GEMM floor (`cold_access_lower_bound`): `bA*m*k + bB*n*k + bC*m*n`."""
    if m <= 0 or n <= 0 or k <= 0 or batch <= 0:
        return 0.0
    a_mult = 1 if a_shared_across_batch else batch
    b_mult = 1 if b_shared_across_batch else batch
    return float(a_mult * m * k) * b_a + float(b_mult * n * k) * b_b + float(batch * m * n) * b_c


def gemm_cold_zero_loss_io(
    m: int,
    n: int,
    k: int,
    m_fast_bytes: float,
    *,
    b_a: float = 2.0,
    b_b: float = 2.0,
    b_c: float = 2.0,
    batch: int = 1,
    p_eff: int = 1,
    cold: bool = True,
) -> float:
    """Sharp `2 / sqrt(M)` Smith-van de Geijn / Kwasniewski GEMM volume lower bound.

    Lean 4 certificates:
      - Cold (`cold=True`): `gemm_cold_zero_loss_square_bound` & `gemm_parallel_cold_zero_deadzone`
        (`4 * bA * bB * bC * W^2 <= M * Q^2`, ZERO `-M` and ZERO `-P*S` dead zone).
      - Warm (`cold=False`): `gemm_sharp_square_bound_warm`
        (`Q >= max(0, 2 * sqrt(bA * bB * bC) * W / sqrt(M) - 2 * p_eff * M)`).
    """
    if m <= 0 or n <= 0 or k <= 0 or batch <= 0:
        return 0.0
    if not math.isfinite(m_fast_bytes) or m_fast_bytes <= 0.0:
        return 0.0
    if b_a <= 0.0 or b_b <= 0.0 or b_c <= 0.0:
        raise ValueError("operand byte widths must be positive")
    w = float(batch) * float(m) * float(n) * float(k)
    vol = 2.0 * math.sqrt(b_a * b_b * b_c) * w / math.sqrt(m_fast_bytes)
    if cold:
        return vol
    p = max(1, int(p_eff))
    return max(0.0, vol - 2.0 * float(p) * m_fast_bytes)


def gemm_integer_segment_io_lower_bound(
    m: int,
    n: int,
    k: int,
    m_fast_bytes: int,
    *,
    b_a: int = 1,
    b_b: int = 1,
    b_c: int = 1,
    s_bytes: int | None = None,
    cold: bool = True,
) -> int:
    """Exact pure-integer segment certificate (`ioLower` / `cold_start_ioLower`)."""
    if m <= 0 or n <= 0 or k <= 0:
        return 0
    if m_fast_bytes <= 0:
        raise ValueError("m_fast_bytes must be positive")
    if b_a <= 0 or b_b <= 0 or b_c <= 0:
        raise ValueError("integer operand widths must be positive")
    s = 2 * m_fast_bytes if s_bytes is None else int(s_bytes)
    if s <= 0:
        raise ValueError("s_bytes must be positive")
    w = m * n * k
    L = m_fast_bytes + (s - 1)
    denom = 27 * b_a * b_b * b_c
    f_cap = math.isqrt((L**3) // denom)
    while L**3 >= denom * (f_cap + 1) ** 2:
        f_cap += 1
    cold_floor = b_a * m * k + b_b * n * k + b_c * m * n if cold else 0
    if f_cap == 0:
        return max(cold_floor, m_fast_bytes + s if cold else s)
    epochs_needed = ceil_div(w, f_cap)
    h = max(0, epochs_needed - 1)
    seg_lb = (m_fast_bytes + h * s) if (cold and h > 0) else (h * s)
    if cold:
        rhs = 4 * b_a * b_b * b_c * w * w
        q_sq = math.isqrt(ceil_div(rhs, m_fast_bytes))
        while m_fast_bytes * q_sq * q_sq < rhs:
            q_sq += 1
        return max(cold_floor, seg_lb, q_sq)
    return seg_lb


def gemm_unmaterialized_io(
    m: int,
    n: int,
    k: int,
    m_fast_bytes: float,
    *,
    b_a: float = 2.0,
    b_b: float = 2.0,
    b_c: float = 2.0,
    batch: int = 1,
    p_eff: int = 1,
    cold: bool = True,
    s_bytes: float | None = None,
) -> dict[str, Any]:
    """Operational unmaterialized fused-epilogue GEMM lower bound (Proofline Theorem 2.4).

    Lean 4 certificates: `unmat_partial_segment`, `unmat_complete_segment`,
    `unmat_gemm_io_lower`, `unmat_cold_input_floor`.
    """
    if m <= 0 or n <= 0 or k <= 0 or batch <= 0:
        return {
            "input_compulsory_bytes": 0.0,
            "volume_bound_bytes": 0.0,
            "tight_io_bytes": 0.0,
            "s_opt_bytes": 0.0,
        }
    if b_a <= 0.0 or b_b <= 0.0 or b_c <= 0.0:
        raise ValueError("operand byte widths must be positive")
    raw_in = float(batch) * (float(m * k) * b_a + float(n * k) * b_b)
    p = max(1, int(p_eff))
    if cold:
        comp = raw_in
    else:
        shelter = float(p) * m_fast_bytes if math.isfinite(m_fast_bytes) else math.inf
        comp = max(0.0, raw_in - shelter)

    if not math.isfinite(m_fast_bytes) or m_fast_bytes <= 0.0:
        return {
            "input_compulsory_bytes": comp,
            "volume_bound_bytes": 0.0,
            "tight_io_bytes": comp,
            "s_opt_bytes": 0.0,
        }

    w = float(batch) * float(m) * float(n) * float(k)

    def _seg_eval(s: float) -> tuple[float, float, float]:
        if s <= 0.0:
            return (0.0, 0.0, 0.0)
        f_part = ((2.0 * m_fast_bytes + s) ** 1.5) / math.sqrt(27.0 * b_a * b_b * b_c)
        f_comp = ((m_fast_bytes + s) ** 2) / (4.0 * b_a * b_b * float(k))
        f_tot = f_part + f_comp
        if f_tot <= 0.0:
            return (0.0, f_part, f_comp)
        z_epochs = max(0, math.ceil(w / f_tot) - p)
        return (float(z_epochs) * s, f_part, f_comp)

    if s_bytes is not None:
        q_vol, fp, fc = _seg_eval(float(s_bytes))
        s_best = float(s_bytes)
    else:
        # Universal Theorem 2.4 global optimum `u* = S*/M in [1, 4]` solving the strictly monotonic
        # equation `(A_p / 2) * sqrt(2 + u) * (4 - u) = A_c * (u^2 - 1)` (LoomisWhitneyGEMM.lean).
        a_p = math.sqrt(m_fast_bytes) / math.sqrt(27.0 * b_a * b_b * b_c)
        a_c = m_fast_bytes / (4.0 * float(k) * b_a * b_b)
        lo_u, hi_u = 1.0, 4.0
        for _ in range(60):
            mid_u = 0.5 * (lo_u + hi_u)
            lhs = 0.5 * a_p * math.sqrt(2.0 + mid_u) * (4.0 - mid_u)
            rhs = a_c * (mid_u * mid_u - 1.0)
            if lhs > rhs:
                lo_u = mid_u
            else:
                hi_u = mid_u
        u_star = 0.5 * (lo_u + hi_u)
        s_star = u_star * m_fast_bytes
        q_vol, fp, fc = _seg_eval(s_star)
        s_best = s_star
        # Every `S > 0` gives a sound `unmat_gemm_io_lower` floor; taking the max across the
        # asymptotic continuous optimum `u*` and integer `S/M` grid points captures finite-`p` shifts too.
        for u_try in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            s_try = u_try * m_fast_bytes
            q_try, fp_try, fc_try = _seg_eval(s_try)
            if q_try > q_vol:
                q_vol, fp, fc, s_best = q_try, fp_try, fc_try, s_try

    return {
        "input_compulsory_bytes": comp,
        "volume_bound_bytes": q_vol,
        "tight_io_bytes": max(comp, q_vol),
        "s_opt_bytes": s_best,
        "f_part_at_s_opt": fp,
        "f_comp_at_s_opt": fc,
    }


def gemm_rmw_additive_io_bound(
    m: int,
    n: int,
    k: int,
    *,
    b_a: float = 2.0,
    b_b: float = 2.0,
    b_c: float = 2.0,
    final_stores: int | None = None,
    partial_spills: int = 0,
) -> float:
    """Exact additive RMW C-spill lower bound (`rmw_additive_io_lower`)."""
    if m <= 0 or n <= 0 or k <= 0:
        return 0.0
    fin = (m * n) if final_stores is None else max(0, int(final_stores))
    spills = max(0, int(partial_spills))
    return (
        float(m * k) * b_a
        + float(n * k) * b_b
        + float(fin) * b_c
        + 2.0 * float(spills) * b_c
    )


def gemm_rmw_hybrid_io(
    w_once: float,
    w_rmw: float,
    m_fast_bytes: float,
    *,
    b_a: float = 2.0,
    b_b: float = 2.0,
    b_c: float = 2.0,
    cold: bool = True,
) -> dict[str, float]:
    """Sharp hybrid write-once + per-epoch RMW-C GEMM bound (`rmw_hybrid_cold_bound`, `rmw_double_cold_bound`)."""
    if not math.isfinite(m_fast_bytes) or m_fast_bytes <= 0.0:
        return {"hybrid_io_bytes": 0.0, "write_once_baseline_bytes": 0.0, "lift_vs_write_once": 1.0}
    if b_a <= 0.0 or b_b <= 0.0 or b_c <= 0.0:
        raise ValueError("operand byte widths must be positive")
    w1 = max(0.0, float(w_once))
    w2 = max(0.0, float(w_rmw))
    scale = 2.0 * math.sqrt(b_a * b_b * b_c) / math.sqrt(m_fast_bytes)
    q_raw = scale * (w1 + math.sqrt(2.0) * w2)
    q_base_raw = scale * (w1 + w2)
    if cold:
        q = q_raw
        q_base = q_base_raw
    else:
        q = max(0.0, q_raw - 2.0 * m_fast_bytes)
        q_base = max(0.0, q_base_raw - 2.0 * m_fast_bytes)
    return {
        "hybrid_io_bytes": q,
        "write_once_baseline_bytes": q_base,
        "lift_vs_write_once": q / q_base if q_base > 0.0 else 1.0,
    }


def piecewise_rectangular_gemm_io(
    m: int,
    n: int,
    k: int,
    m_fast_bytes: float,
    *,
    b_a: float = 2.0,
    b_b: float = 2.0,
    b_c: float = 2.0,
    batch: int = 1,
    p_eff: int = 1,
    cold: bool = True,
    a_shared_across_batch: bool = False,
    b_shared_across_batch: bool = False,
) -> dict[str, Any]:
    """Piecewise-tight rectangular GEMM I/O bound (`piecewise_rectangular_gemm_io_bound`)."""
    raw_reads = (
        float((1 if a_shared_across_batch else batch) * m * k) * b_a
        + float((1 if b_shared_across_batch else batch) * n * k) * b_b
    )
    raw_writes = float(batch * m * n) * b_c
    if cold:
        comp = raw_reads + raw_writes
    else:
        shelter = float(max(1, int(p_eff))) * m_fast_bytes if math.isfinite(m_fast_bytes) else math.inf
        comp = max(0.0, raw_reads - shelter) + max(0.0, raw_writes - shelter)
    vol = gemm_cold_zero_loss_io(
        m,
        n,
        k,
        m_fast_bytes,
        b_a=b_a,
        b_b=b_b,
        b_c=b_c,
        batch=batch,
        p_eff=p_eff,
        cold=cold,
    )
    tight = max(comp, vol)
    regime = "volume_loomis_whitney" if vol > comp else "cold_access_rectangular"
    return {
        "compulsory_bytes": comp,
        "volume_bound_bytes": vol,
        "tight_io_bytes": tight,
        "regime": regime,
    }


def hbl_optimal_segment_lift(alpha: float) -> float:
    """Exact HBL/Shearer constant improvement from `S* = 2M/(alpha - 1)` vs Proofline `S = M`."""
    if alpha <= 1.0:
        return 1.0
    return 2.0 * ((alpha - 1.0) ** (alpha - 1.0)) * (3.0**alpha) / ((2.0 * alpha) ** alpha)


def hbl_optimal_pebble_bound(
    iterations: float,
    m_words: float,
    alpha: float,
    s_exponents: Sequence[float],
    atoms: Sequence[float],
    dim_extents: Sequence[float] = (),
    z_caps: Sequence[float] = (),
) -> dict[str, float]:
    """Compare Proofline `projection_study.cpp` (`S = M`) against optimal `S* = 2M / (alpha - 1)`."""
    if alpha <= 1.0 or m_words <= 0.0 or iterations <= 0.0:
        return {"old_hbl_words": 0.0, "opt_hbl_words": 0.0, "s_opt_words": m_words, "lift": 1.0}

    def _eval(s_budget: float) -> float:
        L = 2.0 * m_words + s_budget
        log_vol = 0.0
        for s_j, atom in zip(s_exponents, atoms, strict=True):
            if s_j > 0.0:
                log_vol += s_j * math.log((L * s_j) / (alpha * atom))
        for ext, z_i in zip(dim_extents, z_caps, strict=True):
            if z_i > 0.0:
                log_vol += z_i * math.log(ext)
        vol = math.exp(min(log_vol, 700.0))
        return s_budget * max(0.0, iterations / max(vol, 1.0) - 1.0)

    old_q = _eval(m_words)
    s_opt = (2.0 * m_words) / (alpha - 1.0)
    opt_q = max(old_q, _eval(s_opt))
    return {
        "old_hbl_words": old_q,
        "opt_hbl_words": opt_q,
        "s_opt_words": s_opt,
        "asymptotic_lift": hbl_optimal_segment_lift(alpha),
        "finite_lift": opt_q / old_q if old_q > 0.0 else (math.inf if opt_q > 0.0 else 1.0),
    }


def causal_active_pairs(
    n_q: int,
    n_k: int,
    *,
    causal: bool = True,
    alignment: str = "bottom_right",
) -> int:
    """Exact rectangular active `(q, k)` pair count (`causal_active_pairs_top_left_exact` / `_bottom_right_exact`)."""
    if n_q <= 0 or n_k <= 0:
        return 0
    if not causal:
        return n_q * n_k
    if alignment not in ("top_left", "bottom_right"):
        raise ValueError(f"alignment must be 'top_left' or 'bottom_right', got {alignment!r}")
    m = min(n_q, n_k)
    extent = n_q if alignment == "top_left" else n_k
    return (m * (2 * extent - m + 1)) // 2


def _floor_sum_int(n: int, m: int, a: int, b: int) -> int:
    """Exact O(log(max(m, a))) sum_{i=0}^{n-1} floor((a*i + b) / m)."""
    ans = 0
    while n > 0:
        if a >= m:
            ans += (n - 1) * n * (a // m) // 2
            a %= m
        if b >= m:
            ans += n * (b // m)
            b %= m
        y_max = a * n + b
        if y_max < m:
            break
        n = y_max // m
        b = y_max % m
        m, a = a, m
    return ans


def causal_tile_kv_positions(
    n_q: int,
    n_k: int,
    b_r: int,
    b_c: int,
    *,
    causal: bool = True,
    alignment: str = "bottom_right",
    prune_top_left_tall: bool = True,
) -> int:
    """Exact in-bounds KV positions read across all Q-blocks (`kvPositions` in Lean 4)."""
    if n_q <= 0 or n_k <= 0:
        return 0
    if b_r <= 0 or b_c <= 0:
        raise ValueError("tile dimensions b_r, b_c must be positive")
    q_blocks = ceil_div(n_q, b_r)
    if not causal:
        return q_blocks * n_k
    if alignment not in ("top_left", "bottom_right"):
        raise ValueError(f"alignment must be 'top_left' or 'bottom_right', got {alignment!r}")
    if alignment == "top_left" and n_q > n_k and not prune_top_left_tall:
        return q_blocks * n_k

    k_eff = min(n_q, n_k) if alignment == "top_left" else n_k
    n_kv_tiles = ceil_div(k_eff, b_c)

    def _visits_at_tile(h: int) -> int:
        i0 = h * b_c
        if alignment == "top_left":
            t = min(n_q, i0)
        else:
            t = min(n_q, max(0, n_q + i0 - n_k))
        return (q_blocks - t // b_r) if t < n_q else 0

    if alignment == "top_left":
        n_full = n_kv_tiles - 1
        sum_full_visits = n_full * q_blocks - _floor_sum_int(n_full, b_r, b_c, 0)
        last_w = k_eff - n_full * b_c
        return b_c * sum_full_visits + last_w * _visits_at_tile(n_full)

    n_full = n_kv_tiles - 1
    diff = n_q - n_k
    if diff >= 0:
        h_zero = 0
    else:
        h_zero = min(n_full, (-diff) // b_c + 1)
    n_pos = n_full - h_zero
    sum_zero_visits = h_zero * q_blocks
    if n_pos > 0:
        b0 = h_zero * b_c + diff
        sum_pos_visits = n_pos * q_blocks - _floor_sum_int(n_pos, b_r, b_c, b0)
    else:
        sum_pos_visits = 0
    last_w = k_eff - n_full * b_c
    return b_c * (sum_zero_visits + sum_pos_visits) + last_w * _visits_at_tile(n_full)


def mixed_precision_online_sdpa_io(
    batch: int,
    h_q: int,
    h_kv: int,
    n_q: int,
    n_k: int,
    d_q: int,
    d_v: int,
    m_fast_bytes: float,
    *,
    b_q: float = 2.0,
    b_k: float = 2.0,
    b_v: float = 2.0,
    b_o: float = 2.0,
    causal: bool = True,
    alignment: str = "bottom_right",
    mla: bool = False,
    p_eff: int = 1,
    cold: bool = True,
    allow_p_mat: bool = False,
    b_p: float | None = None,
) -> dict[str, Any]:
    """Weighted mixed-precision causal/GQA/MLA SDPA Red-Blue Pebble I/O lower bound.

    Lean 4 certificates: `mixed_precision_online_sdpa_segment`, `mixed_precision_online_sdpa_io`,
    `sdpa_trace_allow_p_mat_cold`, `mixed_precision_strictly_tightens_bmin`.
    """
    if batch <= 0 or h_q <= 0 or h_kv <= 0 or n_q <= 0 or n_k <= 0 or d_q <= 0 or d_v <= 0:
        return {"compulsory_bytes": 0.0, "hk_bytes": 0.0, "tight_io_bytes": 0.0}
    pairs_per_head = causal_active_pairs(n_q, n_k, causal=causal, alignment=alignment)
    n_pairs = float(batch) * float(h_q) * float(pairs_per_head)

    if causal:
        if alignment == "top_left":
            n_q_eff = n_q
            n_k_eff = min(n_q, n_k)
        else:
            n_q_eff = min(n_q, n_k)
            n_k_eff = n_k
    else:
        n_q_eff, n_k_eff = n_q, n_k

    c_q = float(d_q) * b_q + float(d_v) * b_o
    c_k = max(float(d_q) * b_k, float(d_v) * b_v) if mla else (float(d_q) * b_k + float(d_v) * b_v)

    # Exact d_v-slicing AM-GM minimum over integer slice widths `s in [1, d_v]` (non-MLA):
    # splitting V & O into width `s_clamped = min(d_v, max(1, d_q * sqrt((b_q*b_k)/(b_o*b_v))))`
    # minimizes `(d_v / s) * (d_q*b_q + s*b_o) * (d_q*b_k + s*b_v)` (sound for all d_v >= 1!).
    if (not mla) and d_v > 1:
        s_cont = float(d_q) * math.sqrt((b_q * b_k) / (b_o * b_v))
        if s_cont < float(d_v):
            if s_cont >= 1.0:
                raw_coeff = float(d_q * d_v) * ((math.sqrt(b_q * b_v) + math.sqrt(b_k * b_o)) ** 2)
            else:
                raw_coeff = float(d_v) * (float(d_q) * b_q + b_o) * (float(d_q) * b_k + b_v)
        else:
            raw_coeff = c_q * c_k
    else:
        raw_coeff = c_q * c_k

    q_reads = float(batch) * (
        float(h_q) * float(n_q_eff) * float(d_q) * b_q
        + float(h_kv) * float(n_k_eff) * c_k
    )
    q_writes = float(batch) * float(h_q) * float(n_q) * float(d_v) * b_o
    if cold:
        comp = q_reads + q_writes
    else:
        shelter = float(max(1, int(p_eff))) * m_fast_bytes if math.isfinite(m_fast_bytes) else math.inf
        comp = max(0.0, q_reads - shelter) + max(0.0, q_writes - shelter)

    if not math.isfinite(m_fast_bytes) or m_fast_bytes <= 0.0:
        return {
            "compulsory_bytes": comp,
            "hk_bytes": 0.0,
            "tight_io_bytes": comp,
            "c_q": c_q,
            "c_k": c_k,
            "online_coeff": raw_coeff,
            "active_pairs": n_pairs,
        }

    q_online_raw = (n_pairs * raw_coeff) / m_fast_bytes
    q_online = q_online_raw if cold else max(0.0, q_online_raw - float(max(1, int(p_eff))) * m_fast_bytes)

    if not allow_p_mat:
        q_hk = q_online
    else:
        bp_eff = min(b_q, b_k, b_v, b_o) if b_p is None else float(b_p)
        coeff = min(raw_coeff, 2.0 * bp_eff * m_fast_bytes)
        q_mat_raw = (coeff * n_pairs) / m_fast_bytes
        q_hk = q_mat_raw if cold else max(0.0, q_mat_raw - float(max(1, int(p_eff))) * m_fast_bytes)

    return {
        "compulsory_bytes": comp,
        "hk_bytes": q_hk,
        "tight_io_bytes": max(comp, q_hk),
        "c_q": c_q,
        "c_k": c_k,
        "online_coeff": raw_coeff,
        "active_pairs": n_pairs,
    }


def sdpa_allow_p_mat_crossovers(
    c_q: float,
    c_k: float,
    b_p: float,
    m_fast_bytes: float,
    *,
    h_q: int = 1,
    h_kv: int = 1,
    n_q: int = 1,
    n_k: int = 1,
) -> dict[str, Any]:
    """Exact crossover predicates (`sdpa_online_vs_mat_crossover`, `sdpa_dense_reload_crossover`)."""
    if b_p <= 0.0 or m_fast_bytes <= 0.0:
        raise ValueError("b_p and m_fast_bytes must be positive")
    m_mat_threshold = (c_q * c_k) / (2.0 * b_p)
    online_strictly_cheaper_coeff = (c_q * c_k) < (2.0 * b_p * m_fast_bytes)
    mat_strictly_cheaper_coeff = (2.0 * b_p * m_fast_bytes) < (c_q * c_k)
    dense_comp = float(h_q * n_q) * c_q + float(h_kv * n_k) * c_k
    dense_online = (c_q * c_k) * float(h_q * n_q * n_k) / m_fast_bytes
    return {
        "m_materialization_crossover_bytes": m_mat_threshold,
        "online_coeff_lt_mat_coeff": online_strictly_cheaper_coeff,
        "mat_coeff_lt_online_coeff": mat_strictly_cheaper_coeff,
        "dense_reload_dominates_compulsory": dense_online > dense_comp,
        "dense_online_bytes": dense_online,
        "dense_compulsory_bytes": dense_comp,
    }


def sdpa_unified_spill_io(
    batch: int,
    h_q: int,
    h_kv: int,
    n_q: int,
    n_k: int,
    d_q: int,
    d_v: int,
    m_fast_bytes: float,
    *,
    b_q: float = 2.0,
    b_k: float = 2.0,
    b_v: float = 2.0,
    b_o: float = 2.0,
    b_p: float | None = None,
    causal: bool = True,
    alignment: str = "bottom_right",
    mla: bool = False,
    p_eff: int = 1,
    cold: bool = True,
) -> dict[str, Any]:
    """Unified `allow_p_mat=True` SDPA lower bound + exact materialization crossover (`sdpa_unified_spill_io_cold`)."""
    out = mixed_precision_online_sdpa_io(
        batch,
        h_q,
        h_kv,
        n_q,
        n_k,
        d_q,
        d_v,
        m_fast_bytes,
        b_q=b_q,
        b_k=b_k,
        b_v=b_v,
        b_o=b_o,
        causal=causal,
        alignment=alignment,
        mla=mla,
        p_eff=p_eff,
        cold=cold,
        allow_p_mat=True,
        b_p=b_p,
    )
    if math.isfinite(m_fast_bytes) and m_fast_bytes > 0.0 and "online_coeff" in out:
        bp_eff = min(b_q, b_k, b_v, b_o) if b_p is None else float(b_p)
        raw_c = float(out["online_coeff"])
        m_mat_threshold = raw_c / (2.0 * bp_eff)
        out.update(
            {
                "m_materialization_crossover_bytes": m_mat_threshold,
                "online_coeff_lt_mat_coeff": raw_c < (2.0 * bp_eff * m_fast_bytes),
                "mat_coeff_lt_online_coeff": (2.0 * bp_eff * m_fast_bytes) < raw_c,
            }
        )
    return out


def sdpa_backward_online_io(
    batch: int,
    h_q: int,
    h_kv: int,
    n_q: int,
    n_k: int,
    d_q: int,
    d_v: int,
    m_fast_bytes: float,
    *,
    b_q: float = 2.0,
    b_k: float = 2.0,
    b_v: float = 2.0,
    b_o: float = 2.0,
    b_do: float = 2.0,
    b_lse: float = 4.0,
    b_dq: float = 2.0,
    b_dk: float = 2.0,
    b_dv: float = 2.0,
    grad_q: bool = True,
    grad_k: bool = True,
    grad_v: bool = True,
    causal: bool = True,
    alignment: str = "bottom_right",
    mla: bool = False,
    d_latent: int | None = None,
    d_rope: int = 0,
    b_latent: float | None = None,
    b_rope: float | None = None,
    p_eff: int = 1,
    cold: bool = True,
) -> dict[str, Any]:
    """Exact mixed-precision / GQA / MLA FlashAttention backward I/O lower bound over ALL 5 partitions.

    Lean 4 certificates: `sdpa_bwd_compulsory`, `sdpa_bwd_online_io_cold`,
    `sdpa_bwd_mixed_precision_witness`.
    """
    if (
        batch <= 0 or h_q <= 0 or h_kv <= 0 or n_q <= 0 or n_k <= 0 or d_q <= 0 or d_v <= 0
        or not (grad_q or grad_k or grad_v)
    ):
        return {
            "compulsory_bytes": 0.0,
            "online_bwd_bytes": 0.0,
            "tight_io_bytes": 0.0,
            "row_coeff": 0.0,
            "best_partition": "",
        }

    pairs_per_head = causal_active_pairs(n_q, n_k, causal=causal, alignment=alignment)
    n_pairs = float(batch) * float(h_q) * float(pairs_per_head)
    if causal:
        if alignment == "top_left":
            n_q_eff, n_k_eff = n_q, min(n_q, n_k)
        else:
            n_q_eff, n_k_eff = min(n_q, n_k), n_k
    else:
        n_q_eff, n_k_eff = n_q, n_k

    def _k_read(needs_v: bool) -> float:
        if mla:
            dl = d_q if d_latent is None else d_latent
            bl = b_k if b_latent is None else b_latent
            br = b_k if b_rope is None else b_rope
            return float(dl) * bl + float(d_rope) * br
        return float(d_q) * b_k + (float(d_v) * b_v if needs_v else 0.0)

    def _kv_write(wk: bool, wv: bool) -> float:
        return (float(d_q) * b_dk if wk else 0.0) + (float(d_v) * b_dv if wv else 0.0)

    def _group_price(gq: bool, gk: bool, gv: bool) -> float:
        if not (gq or gk or gv):
            return 0.0
        # Exact d_v-slicing AM-GM minimum over integer slice widths `s in [1, d_v]` for dV-only (non-MLA)
        if (not gq) and (not gk) and gv and (not mla) and d_v > 1:
            s_cont = float(d_q) * math.sqrt((b_q * b_k) / (b_do * b_dv))
            if s_cont < float(d_v):
                if s_cont >= 1.0:
                    return float(d_q * d_v) * ((math.sqrt(b_q * b_dv) + math.sqrt(b_k * b_do)) ** 2)
                return float(d_v) * (float(d_q) * b_q + b_do) * (float(d_q) * b_k + b_dv)
        x = float(d_q) * b_q + float(d_v) * b_do + (float(d_q) * b_dq if gq else 0.0)
        y = _k_read(gq or gk) + _kv_write(gk, gv)
        return x * y

    active_tags = tuple(t for t, flag in (("Q", grad_q), ("K", grad_k), ("V", grad_v)) if flag)
    if active_tags == ("Q", "K", "V"):
        plans = [
            (("Q", "K", "V"),),
            (("Q", "K"), ("V",)),
            (("Q", "V"), ("K",)),
            (("Q",), ("K", "V")),
            (("Q",), ("K",), ("V",)),
        ]
    elif len(active_tags) == 2:
        plans = [(active_tags,), ((active_tags[0],), (active_tags[1],))]
    else:
        plans = [(active_tags,)]

    plan_prices: dict[str, float] = {}
    best_plan: tuple[tuple[str, ...], ...] = plans[0]
    best_coeff = math.inf
    for pl in plans:
        tot = sum(_group_price("Q" in grp, "K" in grp, "V" in grp) for grp in pl)
        label = "|".join("".join(grp) for grp in pl)
        plan_prices[label] = tot
        if tot < best_coeff:
            best_coeff = tot
            best_plan = pl

    score_grad = grad_q or grad_k
    q_read_row = (
        float(d_q) * b_q
        + float(d_v) * b_do
        + float(b_lse)
        + (float(d_v) * b_o if score_grad else 0.0)
    )
    k_read_row = _k_read(score_grad)
    q_write_row = float(d_q) * b_dq if grad_q else 0.0
    kv_write_row = _kv_write(grad_k, grad_v)

    raw_reads = float(batch) * (
        float(h_q * n_q_eff) * q_read_row + float(h_kv * n_k_eff) * k_read_row
    )
    raw_writes = float(batch) * (
        float(h_q * n_q) * q_write_row + float(h_kv * n_k) * kv_write_row
    )
    if cold:
        comp = raw_reads + raw_writes
    else:
        shelter = float(max(1, int(p_eff))) * m_fast_bytes if math.isfinite(m_fast_bytes) else math.inf
        comp = max(0.0, raw_reads - shelter) + max(0.0, raw_writes - shelter)

    if not math.isfinite(m_fast_bytes) or m_fast_bytes <= 0.0:
        q_online = 0.0
    else:
        q_raw = (best_coeff * n_pairs) / m_fast_bytes
        q_online = q_raw if cold else max(0.0, q_raw - float(max(1, int(p_eff))) * m_fast_bytes)

    used_widths = [b_q, b_do]
    if mla:
        used_widths.append(b_k if b_latent is None else b_latent)
        if d_rope > 0:
            used_widths.append(b_k if b_rope is None else b_rope)
    else:
        used_widths.append(b_k)
        if score_grad:
            used_widths.append(b_v)
    if score_grad:
        used_widths.append(b_o)
    if grad_q:
        used_widths.append(b_dq)
    if grad_k:
        used_widths.append(b_dk)
    if grad_v:
        used_widths.append(b_dv)
    b_min = min(used_widths)

    def _k_read_bmin(needs_v: bool) -> float:
        if mla:
            dl = d_q if d_latent is None else d_latent
            return float(dl + d_rope) * b_min
        return float(d_q + (d_v if needs_v else 0)) * b_min

    bmin_coeff = min(
        sum(
            (float(d_q) + float(d_v) + (float(d_q) if "Q" in grp else 0.0)) * b_min
            * (
                _k_read_bmin("Q" in grp or "K" in grp)
                + (float(d_q) if "K" in grp else 0.0) * b_min
                + (float(d_v) if "V" in grp else 0.0) * b_min
            )
            for grp in pl
        )
        for pl in plans
    )

    return {
        "compulsory_bytes": comp,
        "online_bwd_bytes": q_online,
        "tight_io_bytes": max(comp, q_online),
        "row_coeff": best_coeff,
        "best_partition": "|".join("".join(grp) for grp in best_plan),
        "partition_coeffs": plan_prices,
        "bmin_collapsed_coeff": bmin_coeff,
        "lift_vs_bmin_coeff": best_coeff / bmin_coeff if bmin_coeff > 0.0 else 1.0,
        "active_pairs": n_pairs,
    }


def gqa_flash_q_outer_resident_cap(
    m_sram: int,
    d: int,
    *,
    c_q: int = 2,
    c_kv: int = 2,
    c_s: int = 0,
    b_c_min: int = 1,
) -> int:
    """Exact SRAM resident query-row cap (`resident_cap`): `(M - c_kv*cmin*d) // (c_q*d + c_s*cmin)`."""
    if d <= 0 or c_q <= 0 or b_c_min <= 0:
        raise ValueError("d, c_q, b_c_min must be positive")
    rem = m_sram - c_kv * b_c_min * d
    if rem <= 0:
        return 0
    return rem // (c_q * d + c_s * b_c_min)


def gqa_flash_q_outer_min_io(
    n_q: int,
    n_k: int,
    g: int,
    d: int,
    m_sram: int,
    *,
    c_q: int = 2,
    c_kv: int = 2,
    c_s: int = 1,
    b_c_min: int = 1,
    causal: bool = True,
    alignment: str = "bottom_right",
    qo_bytes_per_group: float | None = None,
    kv_bytes_per_pos: float | None = None,
    b_elem: float = 2.0,
    exact_search_budget: int = 200000,
) -> dict[str, Any]:
    """Exact Q-outer GQA FlashAttention constrained minimum HBM traffic per KV head (`gqa_flash_q_outer_io_lower_bound`)."""
    if n_q <= 0 or n_k <= 0 or g <= 0 or d <= 0:
        return {"feasible": False, "min_io_bytes": 0.0, "optimal_tile": None}
    r_max = gqa_flash_q_outer_resident_cap(
        m_sram, d, c_q=c_q, c_kv=c_kv, c_s=c_s, b_c_min=b_c_min
    )
    if r_max <= 0:
        return {"feasible": False, "min_io_bytes": math.inf, "optimal_tile": None, "r_max": 0}

    pairs = causal_active_pairs(n_q, n_k, causal=causal, alignment=alignment)
    active_q = min(n_q, n_k) if (causal and alignment == "bottom_right") else n_q
    if qo_bytes_per_group is None:
        qo_bytes_per_group = float(g * (active_q + n_q) * d) * b_elem
    if kv_bytes_per_pos is None:
        kv_bytes_per_pos = float(c_kv * d) * b_elem

    eff_r = min(g * n_q, r_max)
    analytic_min_kv_pos = ceil_div(g * pairs, eff_r)
    analytic_lb = qo_bytes_per_group + kv_bytes_per_pos * float(analytic_min_kv_pos)

    c_max = (m_sram - c_q * d) // (c_kv * d + c_s)
    if c_max < b_c_min:
        return {"feasible": False, "min_io_bytes": math.inf, "optimal_tile": None, "r_max": r_max}

    p_hi = min(g, r_max)
    approx_triples = p_hi * min(n_q, r_max) * (c_max - b_c_min + 1)
    if approx_triples <= exact_search_budget:
        best_kv_pos: int | None = None
        best_tile: tuple[int, int, int] | None = None
        for p in range(1, p_hi + 1):
            p_groups = ceil_div(g, p)
            for c in range(b_c_min, c_max + 1):
                r_cap_c = (m_sram - c_kv * c * d) // (c_q * d + c_s * c)
                r_hi = min(n_q, r_cap_c // p)
                if r_hi < 1:
                    break
                for r in range(1, r_hi + 1):
                    kv_pos = p_groups * causal_tile_kv_positions(
                        n_q, n_k, r, c, causal=causal, alignment=alignment, prune_top_left_tall=True
                    )
                    if best_kv_pos is None or kv_pos < best_kv_pos:
                        best_kv_pos = kv_pos
                        best_tile = (p, r, c)
        assert best_kv_pos is not None
        exact_io = qo_bytes_per_group + kv_bytes_per_pos * float(best_kv_pos)
        return {
            "feasible": True,
            "exact": True,
            "r_max": r_max,
            "active_pairs_per_head": pairs,
            "min_kv_positions_per_kv_head": best_kv_pos,
            "analytic_lb_bytes": analytic_lb,
            "min_io_bytes": exact_io,
            "optimal_tile": best_tile,
        }

    best_witness_kv: int | None = None
    best_witness_tile: tuple[int, int, int] | None = None
    for p in range(1, p_hi + 1):
        r = min(n_q, r_max // p)
        if r < 1:
            continue
        kv_pos = ceil_div(g, p) * causal_tile_kv_positions(
            n_q, n_k, r, b_c_min, causal=causal, alignment=alignment, prune_top_left_tall=True
        )
        if best_witness_kv is None or kv_pos < best_witness_kv:
            best_witness_kv = kv_pos
            best_witness_tile = (p, r, b_c_min)
    return {
        "feasible": True,
        "exact": False,
        "r_max": r_max,
        "active_pairs_per_head": pairs,
        "min_kv_positions_per_kv_head": analytic_min_kv_pos,
        "analytic_lb_bytes": analytic_lb,
        "min_io_bytes": analytic_lb,
        "witness_upper_bytes": (
            qo_bytes_per_group + kv_bytes_per_pos * float(best_witness_kv)
            if best_witness_kv is not None
            else math.inf
        ),
        "optimal_tile": best_witness_tile,
    }


def sram_split_bilinear_min_rate(
    a: float,
    b: float,
    c_s: float,
    m_sram: float,
    alpha: float,
    beta: float,
) -> dict[str, float]:
    """Exact continuous minimum of `alpha / B_c + beta / B_r` s.t. `a*B_r + b*B_c + c_s*B_r*B_c <= M`."""
    if a <= 0.0 or b <= 0.0 or m_sram <= 0.0 or alpha <= 0.0 or beta <= 0.0 or c_s < 0.0:
        raise ValueError("require a, b, m_sram, alpha, beta > 0 and c_s >= 0")
    D = a * b + c_s * m_sram
    f_star = (beta * a + alpha * b + 2.0 * math.sqrt(alpha * beta * D)) / m_sram
    f_cs0 = (beta * a + alpha * b + 2.0 * math.sqrt(alpha * beta * a * b)) / m_sram
    br_star = m_sram / (a + math.sqrt(alpha * D / beta))
    bc_star = m_sram / (b + math.sqrt(beta * D / alpha))
    return {
        "min_rate": f_star,
        "cs0_rate": f_cs0,
        "lift_vs_cs0": f_star / f_cs0 if f_cs0 > 0.0 else 1.0,
        "br_star": br_star,
        "bc_star": bc_star,
    }


def causal_cta_workloads(
    n_q: int,
    n_k: int,
    b_r: int,
    *,
    causal: bool = True,
    alignment: str = "bottom_right",
) -> list[int]:
    """Exact per-CTA active-pair counts for Q-blocks of size `b_r` (sorted descending)."""
    if n_q <= 0 or n_k <= 0 or b_r <= 0:
        return []
    blocks: list[int] = []
    for q0 in range(0, n_q, b_r):
        q1 = min(n_q, q0 + b_r)
        if not causal:
            w = (q1 - q0) * n_k
        elif alignment == "top_left":
            w = sum(min(n_k, q + 1) for q in range(q0, q1))
        elif alignment == "bottom_right":
            w = sum(max(0, min(n_k, q + 1 + n_k - n_q)) for q in range(q0, q1))
        else:
            raise ValueError(f"alignment must be 'top_left' or 'bottom_right', got {alignment!r}")
        blocks.append(w)
    blocks.sort(reverse=True)
    return blocks


def cta_two_wave_minimax_floor(
    workloads: Sequence[float | int],
    num_sms: int,
) -> dict[str, Any]:
    """Exact heterogeneous CTA wave makespan lower bounds (`cta_two_wave_minimax_bound`)."""
    if num_sms <= 0:
        raise ValueError(f"num_sms must be positive, got {num_sms}")
    if not workloads:
        return {
            "average_lb": 0,
            "max_single_lb": 0,
            "threshold_lb": 0,
            "suffix_sum_lb": 0,
            "two_wave_minimax_lb": 0,
            "best_lb": 0,
            "lift_vs_avg": 1.0,
            "lift_vs_suffix": 1.0,
            "best_two_wave_witness": None,
        }
    all_int = all(isinstance(x, int) and not isinstance(x, bool) for x in workloads)
    w = sorted(workloads, reverse=True)
    n = len(w)
    P = int(num_sms)
    total_w = sum(w)
    avg_lb = ceil_div(int(total_w), P) if all_int else (float(total_w) / float(P))
    max_single = w[0]

    thresh_lb = max_single
    suffix_lb = max_single
    k = 1
    while k * P < n:
        hi = k * P
        lo = hi - k
        thresh_lb = max(thresh_lb, (k + 1) * w[hi])
        suffix_lb = max(suffix_lb, sum(w[lo : hi + 1]))
        k += 1

    two_wave_lb: float | int = 0
    best_witness: tuple[int, int] | None = None
    m_hi = min(n, 2 * P)
    for m in range(P + 1, m_hi + 1):
        triple = (w[m - 3] + w[m - 2] + w[m - 1]) if m >= 3 else math.inf
        for i in range(0, m - P):
            pair = w[2 * P - m + i] + w[m - 1 - i]
            cand = pair if triple == math.inf else min(triple, pair)
            if cand > two_wave_lb:
                two_wave_lb = cand
                best_witness = (m, i)

    best_lb = max(avg_lb, max_single, thresh_lb, suffix_lb, two_wave_lb)
    return {
        "average_lb": avg_lb,
        "max_single_lb": max_single,
        "threshold_lb": thresh_lb,
        "suffix_sum_lb": suffix_lb,
        "two_wave_minimax_lb": two_wave_lb,
        "best_lb": best_lb,
        "lift_vs_avg": float(best_lb) / float(avg_lb) if avg_lb > 0 else 1.0,
        "lift_vs_suffix": float(best_lb) / float(suffix_lb) if suffix_lb > 0 else 1.0,
        "best_two_wave_witness": best_witness,
    }


@dataclass(frozen=True, slots=True)
class MemoryTierSpec:
    """Single physical memory tier ordered innermost (0) -> outermost (K-1)."""

    name: str
    capacity_per_domain_bytes: float
    bandwidth_bps: float
    num_domains: int = 1
    inclusive: bool = False
    on_chip: bool = False
    non_inclusive_storage: bool = False
    peer_group_size: int = 1
    line_size_bytes: int = 1
    persists_across_launches: bool = True

    @property
    def is_exempt(self) -> bool:
        return self.on_chip or self.non_inclusive_storage


def ktier_cumulative_capacities(tiers: Sequence[MemoryTierSpec]) -> list[dict[str, float]]:
    """Exact Proofline Lemma 3.1 (`cumulative_capacity_sound` in `KTierHierarchyBounds.lean`)."""
    out: list[dict[str, float]] = []
    prev_domains = 1
    prev_live = 0.0
    prev_exempt = 0.0
    for t in tiers:
        p = max(1, int(t.num_domains))
        cap = (
            float(t.capacity_per_domain_bytes)
            if (math.isfinite(t.capacity_per_domain_bytes) and t.capacity_per_domain_bytes > 0.0)
            else math.inf
        )
        r = ceil_div(prev_domains, p)
        inner_live = float(r) * prev_live if prev_live > 0.0 else 0.0
        inner_exempt = float(r) * prev_exempt if prev_exempt > 0.0 else 0.0
        if t.inclusive:
            cur_live = max(cap + inner_exempt, inner_live)
        else:
            cur_live = cap + inner_live
        cur_exempt = inner_exempt + (cap if t.is_exempt else 0.0)
        out.append({"name": t.name, "domains": p, "live_cap": cur_live, "exempt_cap": cur_exempt})
        prev_domains = p
        prev_live = cur_live
        prev_exempt = cur_exempt
    return out


def ktier_compulsory_bytes(
    input_bytes: int,
    output_bytes: int,
    start_cap_bytes: float,
    end_cap_bytes: float,
    *,
    line_size_bytes: int = 1,
    distinct_touched_lines: int = 0,
) -> int:
    """Directional compulsory + cache-line/sector granularity floor (`compulsory_sound`)."""
    def _debt(cap: float, demand: int) -> int:
        if demand <= 0 or not math.isfinite(cap):
            return 0
        return max(0, demand - int(math.floor(cap)))

    raw = _debt(start_cap_bytes, input_bytes) + _debt(end_cap_bytes, output_bytes)
    aligned = align_up(line_size_bytes, raw)
    line_floor = max(0, int(distinct_touched_lines)) * line_size_bytes
    return max(aligned, line_floor)


def ktier_domainwise_epoch_bytes(
    domain_works: Sequence[int],
    seg_work_cap: int,
    seg_io_bytes: int,
    end_cap_bytes: float = 0.0,
) -> int:
    """Exact `max(pooled, byDomain)` multi-domain Hong-Kung epoch floor (`epoch_sound`)."""
    if seg_work_cap <= 0 or seg_io_bytes <= 0 or not domain_works or not math.isfinite(end_cap_bytes):
        return 0
    total_work = sum(max(0, int(w)) for w in domain_works)
    p = len(domain_works)
    pooled = max(0, ceil_div(total_work, seg_work_cap) - p)
    by_domain = sum(max(0, ceil_div(max(0, int(w)), seg_work_cap) - 1) for w in domain_works)
    gross = seg_io_bytes * max(pooled, by_domain)
    return max(0, gross - int(math.floor(end_cap_bytes)))


def ktier_hierarchy_makespan(
    work_flops: float,
    peak_flops: float,
    span_s: float,
    tiers: Sequence[MemoryTierSpec],
    *,
    tier_raw_bytes: Sequence[float],
    tier_distinct_lines: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Sharp K-tier composite max-bottleneck latency lower bound (`ktier_makespan`)."""
    if peak_flops <= 0.0:
        raise ValueError("peak_flops must be positive")
    t_comp = work_flops / peak_flops
    lines_seq = (
        list(tier_distinct_lines)
        if tier_distinct_lines is not None
        else [0] * len(tier_raw_bytes)
    )
    if len(tiers) != len(tier_raw_bytes) or len(tiers) != len(lines_seq):
        raise ValueError("tiers, tier_raw_bytes, and tier_distinct_lines must have equal length")

    per_tier: list[dict[str, Any]] = []
    best_mem_s = 0.0
    binding_tier = "compute"
    for tier, raw_b, n_lines in zip(tiers, tier_raw_bytes, lines_seq, strict=True):
        if tier.bandwidth_bps <= 0.0 or not math.isfinite(tier.bandwidth_bps):
            continue
        L = max(1, int(tier.line_size_bytes))
        raw_int = int(math.ceil(max(0.0, raw_b)))
        phys_b = float(max(align_up(L, raw_int), max(0, int(n_lines)) * L))
        t_s = phys_b / tier.bandwidth_bps
        per_tier.append(
            {
                "tier": tier.name,
                "raw_bytes": raw_b,
                "line_size_bytes": L,
                "physical_bytes": phys_b,
                "bandwidth_bps": tier.bandwidth_bps,
                "seconds": t_s,
            }
        )
        if t_s > best_mem_s:
            best_mem_s = t_s
            binding_tier = tier.name

    t_ktier = max(t_comp, span_s, best_mem_s)
    if t_ktier == t_comp and t_comp >= best_mem_s and t_comp >= span_s:
        binding = "compute"
    elif t_ktier == span_s and span_s >= best_mem_s:
        binding = "serial_span"
    else:
        binding = f"tier:{binding_tier}"

    outer_t = per_tier[-1]["raw_bytes"] / per_tier[-1]["bandwidth_bps"] if per_tier else 0.0
    t_two_level = max(t_comp, span_s, outer_t)
    return {
        "compute_seconds": t_comp,
        "span_seconds": span_s,
        "best_memory_seconds": best_mem_s,
        "ktier_floor_seconds": t_ktier,
        "two_level_floor_seconds": t_two_level,
        "lift_vs_two_level": t_ktier / t_two_level if t_two_level > 0.0 else 1.0,
        "binding": binding,
        "tiers": per_tier,
    }


def check_hk_bandwidth_capacity_cliff(
    m_inner_bytes: float,
    b_inner_bps: float,
    m_outer_bytes: float,
    b_outer_bps: float,
) -> dict[str, Any]:
    """Exact HK bandwidth-capacity cliff criterion (`hk_bandwidth_capacity_cliff`)."""
    lhs = (b_inner_bps**2) * m_inner_bytes
    rhs = (b_outer_bps**2) * m_outer_bytes
    ratio = math.sqrt(rhs / lhs) if lhs > 0.0 else math.inf
    return {
        "inner_strictly_dominates": lhs < rhs,
        "hk_time_ratio_inner_over_outer": ratio,
    }


def littles_law_effective_bw(
    q_bytes: float,
    latency_s: float,
    inflight_cap_bytes: float,
    peak_bw_bps: float,
) -> dict[str, Any]:
    """Operational Little's Law in-flight concurrency ceiling (`littles_law_inflight_ceiling`)."""
    if q_bytes < 0.0 or latency_s <= 0.0 or peak_bw_bps <= 0.0 or inflight_cap_bytes <= 0.0:
        raise ValueError("require q_bytes >= 0 and latency_s, inflight_cap_bytes, peak_bw_bps > 0")
    t_peak = q_bytes / peak_bw_bps
    t_inflight = (q_bytes * latency_s) / inflight_cap_bytes
    t_cold = latency_s if q_bytes > 0.0 else 0.0
    t_coupled = max(t_peak, t_inflight, t_cold)
    bdp_bytes = peak_bw_bps * latency_s
    eff_bw = min(peak_bw_bps, inflight_cap_bytes / latency_s)
    return {
        "peak_bw_seconds": t_peak,
        "inflight_ceiling_seconds": t_inflight,
        "cold_latency_seconds": t_cold,
        "coupled_makespan_seconds": t_coupled,
        "bdp_bytes": bdp_bytes,
        "bdp_starved": inflight_cap_bytes < bdp_bytes,
        "effective_bw_ceiling_bps": eff_bw,
        "lift_vs_peak_bw": t_coupled / t_peak if t_peak > 0.0 else 1.0,
    }


def inflight_littles_law_ticks(
    q_bytes: int,
    latency_ticks: int,
    inflight_cap_bytes: int,
    peak_bw_bpt: int,
) -> dict[str, Any]:
    """Exact discrete-tick Little's Law bound (`inflight_coupled_makespan`, `inflight_strict_rounded_iff`)."""
    if q_bytes < 0 or latency_ticks <= 0 or inflight_cap_bytes <= 0 or peak_bw_bpt <= 0:
        raise ValueError("require q_bytes >= 0 and positive latency/cap/peak_bw")
    t_peak = ceil_div(q_bytes, peak_bw_bpt)
    t_inflight = ceil_div(q_bytes * latency_ticks, inflight_cap_bytes)
    t_cold = latency_ticks if q_bytes > 0 else 0
    t_coupled = max(t_peak, t_inflight, t_cold)
    return {
        "peak_ticks": t_peak,
        "inflight_ticks": t_inflight,
        "cold_ticks": t_cold,
        "coupled_ticks": t_coupled,
        "strictly_tightens_peak_ticks": (t_peak * inflight_cap_bytes) < (q_bytes * latency_ticks),
    }


def smem_bank_conflict_degree(word_addrs: Sequence[int], num_banks: int = 32) -> dict[str, Any]:
    """Exact SMEM bank-conflict replay floor with hardware broadcast (`smem_bank_conflict_replay_bound`)."""
    if num_banks <= 0:
        raise ValueError("num_banks must be positive")
    by_bank: dict[int, set[int]] = {}
    for w in word_addrs:
        b = w % num_banks
        by_bank.setdefault(b, set()).add(w)
    if not by_bank:
        return {"min_replay_cycles": 0, "worst_bank": None, "bank_distinct_counts": {}}
    counts = {b: len(ws) for b, ws in by_bank.items()}
    worst_bank = max(counts, key=lambda b: counts[b])
    return {
        "min_replay_cycles": counts[worst_bank],
        "worst_bank": worst_bank,
        "bank_distinct_counts": counts,
    }


def smem_stride_bank_replay(stride_words: int, num_banks: int = 32) -> dict[str, int]:
    """Exact strided warp bank-conflict degree (`smem_stride_gcd_conflict_bound`, `strideOptimalSchedule`)."""
    if num_banks <= 0 or stride_words < 0:
        raise ValueError("require num_banks > 0 and stride_words >= 0")
    if stride_words == 0:
        return {"min_replay_cycles": 1, "period_lanes": num_banks, "is_broadcast": 1}
    g = math.gcd(stride_words, num_banks)
    return {"min_replay_cycles": g, "period_lanes": num_banks // g, "is_broadcast": 0}


def xor_swizzle_bank(row: int, col: int, b_bits: int = 5) -> int:
    """CuTe XOR swizzle bank mapping (`xor_swizzle_conflict_free`): `(col ^ row) mod 2^B`."""
    mask = (1 << b_bits) - 1
    return (col & mask) ^ (row & mask)


def warp_sector_coalescing_bytes(
    byte_addrs: Sequence[int],
    sector_bytes: int = 32,
    elem_bytes: int = 4,
) -> dict[str, Any]:
    """Exact warp sector-coalescing amplification (`warp_sector_coalescing_bound`)."""
    if sector_bytes <= 0 or elem_bytes <= 0:
        raise ValueError("sector_bytes and elem_bytes must be positive")
    sectors = {a // sector_bytes for a in byte_addrs}
    phys = len(sectors) * sector_bytes
    useful = len(byte_addrs) * elem_bytes
    return {
        "distinct_sectors": len(sectors),
        "physical_bytes": phys,
        "useful_bytes": useful,
        "amplification_factor": float(phys) / float(useful) if useful > 0 else 1.0,
    }


def warp_sector_amplification(
    base_addr: int,
    stride_bytes: int,
    *,
    warp_size: int = 32,
    sector_bytes: int = 32,
    elem_bytes: int = 4,
) -> dict[str, Any]:
    """Strided warp sector amplification (`warp_strided_sector_amplification`)."""
    addrs = [base_addr + i * stride_bytes for i in range(warp_size)]
    out = warp_sector_coalescing_bytes(addrs, sector_bytes=sector_bytes, elem_bytes=elem_bytes)
    out["guarantees_full_warp_sectors"] = stride_bytes >= sector_bytes
    return out


# =============================================================================
# TRACK B: BinomialRematerialization.lean, MicrokernelMinimaxSFU.lean, MoECollectiveTightBounds.lean
# =============================================================================


def binom(n: int, k: int) -> int:
    """Exact binomial coefficient `C(n, k)` matching Lean `binom`."""
    if k < 0 or n < 0 or k > n:
        return 0
    return math.comb(n, k)


def revolve_capacity(slots: int, max_replays: int) -> int:
    """Maximum reversible chain length `C(slots + max_replays, slots)`."""
    if slots < 0 or max_replays < 0:
        raise ValueError("slots and max_replays must be non-negative")
    return binom(slots + max_replays, slots)


def revolve_credit(slots: int, price: int) -> int:
    """Dual intercept `C(slots + price, slots + 1)` matching Lean `credit`."""
    if slots < 0 or price < 0:
        raise ValueError("slots and price must be non-negative")
    return binom(slots + price, slots + 1)


def revolve_opt_repetition(layers: int, slots: int) -> int:
    """Smallest `t >= 0` with `layers <= C(slots + t, slots)`."""
    if layers < 0 or slots < 0:
        raise ValueError("layers and slots must be non-negative")
    if layers <= 1:
        return 0
    if slots == 0:
        raise ValueError("layers > 1 is infeasible with 0 checkpoint slots")
    t = 0
    while revolve_capacity(slots, t) < layers:
        t += 1
    return t


def revolve_min_recomp(layers: int, slots: int) -> int:
    """Exact Griewank-Walther minimum extra forward evaluations `R*(L, s) = t*L - C(s+t, s+1)`."""
    if layers <= 1:
        return 0
    t = revolve_opt_repetition(layers, slots)
    return t * layers - revolve_credit(slots, t)


def revolve_construct_plan(layers: int, slots: int) -> dict[str, int]:
    """Constructively build a valid Revolve schedule tree attaining `revolve_min_recomp(layers, slots)`."""
    if layers == 0:
        return {"layers": 0, "slots_used": 0, "replay_depth": 0, "replays": 0, "forward_calls": 0}
    if layers == 1:
        return {"layers": 1, "slots_used": 0, "replay_depth": 0, "replays": 0, "forward_calls": 1}
    if slots <= 0:
        raise ValueError("infeasible: layers > 1 requires slots >= 1")
    t = revolve_opt_repetition(layers, slots)

    def _build(n: int, s: int, r: int) -> tuple[int, int, int, int]:
        if n == 0:
            return (0, 0, 0, 0)
        if n == 1:
            return (1, 0, 0, 0)
        lo_a = 0 if r == 1 else revolve_capacity(s, r - 2)
        hi_a = revolve_capacity(s, r - 1)
        lo_b = revolve_capacity(s - 1, r - 1) if s >= 1 else 1
        x = max(lo_a, n - lo_b) if n <= hi_a + lo_b else hi_a
        y = n - x
        la, sa, da, ra = _build(x, s, r - 1)
        lb, sb, db, rb = _build(y, s - 1, r)
        if la == 0:
            return (lb, sb, db, rb)
        return (la + lb, max(sa, sb + 1), max(da + 1, db), ra + la + rb)

    ln, su, rd, rep = _build(layers, slots, t)
    return {"layers": ln, "slots_used": su, "replay_depth": rd, "replays": rep, "forward_calls": ln + rep}


def hetero_selective_density_lb(layers: Sequence[tuple[int, int]], budget: int) -> Fraction:
    """Exact greedy density-prefix fractional-knapsack lower bound (`hetero_density_prefix_lower_bound`)."""
    if budget < 0:
        raise ValueError("budget must be non-negative")
    pos_layers: list[tuple[int, int]] = []
    for a, w in layers:
        if a < 0 or w < 0:
            raise ValueError("act_bytes and work must be non-negative")
        if a > 0:
            pos_layers.append((a, w))
    pos_layers.sort(key=lambda aw: Fraction(aw[1], aw[0]), reverse=True)
    rem_budget = budget
    total_pos_work = sum(w for _, w in pos_layers)
    saved_work = Fraction(0)
    for a, w in pos_layers:
        if rem_budget >= a:
            saved_work += w
            rem_budget -= a
        else:
            saved_work += Fraction(rem_budget * w, a)
            break
    return Fraction(total_pos_work) - saved_work


def hetero_layer_cake_binomial_lb(layer_works: Sequence[int], slots: int) -> int:
    """Exact Layer-Cake Weighted Binomial lower bound (`WPlan.hetero_weighted_binomial_lower_bound`)."""
    ws = sorted(int(w) for w in layer_works)
    if any(w < 0 for w in ws):
        raise ValueError("layer works must be non-negative")
    n = len(ws)
    if n <= 1:
        return 0
    if slots <= 0:
        raise ValueError("slots >= 1 required for >1 layers")
    total = 0
    prev = 0
    for idx, w in enumerate(ws):
        delta = w - prev
        if delta > 0:
            total += delta * revolve_min_recomp(n - idx, slots)
            prev = w
    return total


def byte_coupled_slot_cap(entry_bytes: Sequence[int], m_bytes: int) -> int:
    """Exact distinct-boundary byte-packing slot cap (`BPlan.prefix_sum_slot_cap`)."""
    if m_bytes < 0 or any(a < 0 for a in entry_bytes):
        raise ValueError("m_bytes and entry_bytes must be non-negative")
    if len(entry_bytes) <= 1:
        return 0
    acc = 0
    cap = 0
    for a in sorted(int(x) for x in entry_bytes[1:]):
        if acc + a <= m_bytes:
            acc += a
            cap += 1
        else:
            break
    return cap


def byte_coupled_multireplay_lb(
    layers: Sequence[tuple[int, int]],
    m_bytes: int,
) -> dict[str, Any]:
    """Unified byte-capacity-coupled multi-replay heterogeneous lower bound (`BPlan.unified_byte_multireplay_bound`)."""
    if not layers:
        return {
            "s_byte": 0,
            "s_uniform": 0,
            "unified_layer_cake_lb": 0,
            "uniform_revolve_lb": 0,
            "selective_1x_lb": 0.0,
            "lift_vs_uniform": 1.0,
            "lift_vs_selective_1x": 1.0,
        }
    entry_bytes = [int(a) for a, _ in layers]
    works = [int(w) for _, w in layers]
    n = len(layers)
    s_byte = byte_coupled_slot_cap(entry_bytes, m_bytes)
    min_a = min(entry_bytes)
    min_w = min(works)
    s_uniform = (m_bytes // min_a) if min_a > 0 else max(0, n - 1)
    if n <= 1:
        unified_lb = 0
        uniform_lb = 0
    elif s_byte == 0:
        unified_lb = -1
        uniform_lb = 0 if s_uniform == 0 else min_w * revolve_min_recomp(n, s_uniform)
    else:
        unified_lb = hetero_layer_cake_binomial_lb(works, s_byte)
        uniform_lb = min_w * revolve_min_recomp(n, max(1, s_uniform))
    sel_1x = float(hetero_selective_density_lb(layers, m_bytes))
    return {
        "s_byte": s_byte,
        "s_uniform": s_uniform,
        "unified_layer_cake_lb": unified_lb,
        "uniform_revolve_lb": uniform_lb,
        "selective_1x_lb": sel_1x,
        "lift_vs_uniform": (unified_lb / uniform_lb) if (unified_lb >= 0 and uniform_lb > 0) else 1.0,
        "lift_vs_selective_1x": (unified_lb / sel_1x) if (unified_lb >= 0 and sel_1x > 0) else 1.0,
    }


def bplan_exact_dp_opt(layers: Sequence[tuple[int, int]], m_bytes: int) -> int | None:
    """Exact dynamic-programming minimum recomputation work over all ordered `BPlan` trees."""
    n = len(layers)
    if n == 0:
        return 0
    if n == 1:
        return 0 if m_bytes >= 0 else None
    works = [int(w) for _, w in layers]
    entry = [int(a) for a, _ in layers]
    prefix_w = [0]
    for w in works:
        prefix_w.append(prefix_w[-1] + w)
    memo: dict[tuple[int, int, int], int | None] = {}

    def solve(lo: int, hi: int, rem: int) -> int | None:
        if rem < 0:
            return None
        if hi - lo <= 1:
            return 0
        key = (lo, hi, rem)
        if key in memo:
            return memo[key]
        best: int | None = None
        for mid in range(lo + 1, hi):
            r_cost = entry[mid]
            if r_cost > rem:
                continue
            left_v = solve(lo, mid, rem)
            if left_v is None:
                continue
            right_v = solve(mid, hi, rem - r_cost)
            if right_v is None:
                continue
            cand = left_v + (prefix_w[mid] - prefix_w[lo]) + right_v
            if best is None or cand < best:
                best = cand
        memo[key] = best
        return best

    return solve(0, n, m_bytes)


def coupled_farkas_remat_floor(
    layers: Sequence[tuple[float, float]],
    vram_free: float,
    w_base: float,
    q_base: float,
    f_tc: float,
    b_hbm: float,
    b_pcie: float,
) -> dict[str, float]:
    """Exact 3-way coupled `(TC, HBM, VRAM -> PCIe)` Farkas water-filling lower bound (`coupled_farkas_remat_bound`)."""
    if f_tc <= 0 or b_hbm <= 0 or b_pcie <= 0:
        raise ValueError("hardware rates must be positive")
    total_w = sum(w for _, w in layers)
    total_s = sum(s for s, _ in layers)
    zero_w = sum(w for s, w in layers if s <= 0.0)
    pos = sorted([(s, w) for s, w in layers if s > 0.0], key=lambda sw: sw[1] / sw[0], reverse=True)

    def max_saved_work(s_cap: float) -> float:
        if s_cap <= 0.0:
            return zero_w
        rem = s_cap
        saved = zero_w
        for s, w in pos:
            if rem >= s:
                saved += w
                rem -= s
            else:
                saved += (rem / s) * w
                break
        return saved

    def feasible(t: float) -> bool:
        if f_tc * t < w_base - 1e-15 or b_hbm * t < q_base - 1e-15:
            return False
        s_cap = min(max(0.0, 0.5 * (b_hbm * t - q_base)), max(0.0, vram_free) + 0.5 * b_pcie * t)
        req_saved = max(0.0, total_w - (f_tc * t - w_base))
        return max_saved_work(s_cap) >= req_saved - 1e-12 * max(1.0, total_w)

    def feasible_uncoupled(t: float) -> bool:
        if f_tc * t < w_base - 1e-15 or b_hbm * t < q_base - 1e-15:
            return False
        s_cap = max(0.0, 0.5 * (b_hbm * t - q_base))
        req_saved = max(0.0, total_w - (f_tc * t - w_base))
        return max_saved_work(s_cap) >= req_saved - 1e-12 * max(1.0, total_w)

    def bisect_min(pred: Any) -> float:
        lo = max(w_base / f_tc, q_base / b_hbm)
        hi = max(
            (w_base + total_w) / f_tc,
            (q_base + 2.0 * total_s) / b_hbm,
            2.0 * max(0.0, total_s - vram_free) / b_pcie,
            lo + 1e-9,
        )
        while not pred(hi):
            hi *= 2.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if pred(mid):
                hi = mid
            else:
                lo = mid
        return hi

    t_coupled = bisect_min(feasible)
    t_uncoupled = bisect_min(feasible_uncoupled)
    s_cap = min(max(0.0, 0.5 * (b_hbm * t_coupled - q_base)), max(0.0, vram_free) + 0.5 * b_pcie * t_coupled)
    saved_w = max_saved_work(s_cap)
    return {
        "t_coupled_s": t_coupled,
        "t_uncoupled_s": t_uncoupled,
        "lift_vs_uncoupled": t_coupled / max(t_uncoupled, 1e-18),
        "stored_bytes_at_opt": s_cap,
        "recomp_work_at_opt": max(0.0, total_w - saved_w),
        "pcie_spill_bytes_at_opt": max(0.0, s_cap - max(0.0, vram_free)),
    }


def microkernel_optimal_offload(
    *,
    t_tc: float,
    t_hbm: float,
    s_fixed: float,
    s_off: float,
    f_0: float,
    i_0: float,
    r_sfu: float,
    r_fma: float,
    r_issue: float,
    d_fma: float,
    c_issue: float,
) -> dict[str, Any]:
    """Exact 4-unit + issue-port contention optimal continuous SFU-to-FMA offload (`optimal_offload_min`)."""
    if s_off <= 0 or r_sfu <= 0 or r_fma <= 0 or r_issue <= 0 or d_fma <= 0 or c_issue < 0:
        raise ValueError("invalid physical microkernel parameters")
    t_floor = max(t_tc, t_hbm)

    def t_sfu(rho: float) -> float:
        return (s_fixed + (1.0 - rho) * s_off) / r_sfu

    def t_fma(rho: float) -> float:
        return (f_0 + rho * d_fma * s_off) / r_fma

    def t_iss(rho: float) -> float:
        return (i_0 + rho * c_issue * s_off) / r_issue

    def makespan(rho: float) -> float:
        return max(t_floor, t_sfu(rho), t_fma(rho), t_iss(rho))

    rho_fma = ((s_fixed + s_off) / r_sfu - f_0 / r_fma) / (s_off * (1.0 / r_sfu + d_fma / r_fma))
    rho_iss = ((s_fixed + s_off) / r_sfu - i_0 / r_issue) / (s_off * (1.0 / r_sfu + c_issue / r_issue))
    rho_star = max(0.0, min(1.0, min(rho_fma, rho_iss)))

    t_0 = makespan(0.0)
    t_1 = makespan(1.0)
    t_opt = makespan(rho_star)
    t_bin = min(t_0, t_1)
    is_zero_gain = t_sfu(0.0) <= max(t_floor, t_fma(0.0), t_iss(0.0)) + 1e-15
    beats_both_binary = (
        max(t_floor, t_fma(0.0), t_iss(0.0)) < t_sfu(0.0) - 1e-15
        and max(t_floor, t_sfu(1.0)) < max(t_fma(1.0), t_iss(1.0)) - 1e-15
        and (c_issue > 0.0 or t_iss(0.0) < t_fma(1.0) - 1e-15)
    )
    return {
        "rho_fma": rho_fma,
        "rho_iss": rho_iss,
        "rho_star": rho_star,
        "makespan_0": t_0,
        "makespan_1": t_1,
        "makespan_star": t_opt,
        "makespan_binary_best": t_bin,
        "is_zero_gain": is_zero_gain,
        "beats_both_binary": beats_both_binary,
        "speedup_vs_no_offload": t_0 / max(t_opt, 1e-18),
        "speedup_vs_binary_best": t_bin / max(t_opt, 1e-18),
    }


def fractional_strictly_beats_binary_check(
    *,
    t_tc: float,
    t_hbm: float,
    s_fixed: float,
    s_off: float,
    f_0: float,
    i_0: float,
    r_sfu: float,
    r_fma: float,
    r_issue: float,
    d_fma: float,
    c_issue: float,
) -> dict[str, Any]:
    """Universal full-parameter criterion for `makespan(rho*) < min(makespan(0), makespan(1))`.

    Directly mirrors Lean `fractional_strictly_beats_binary_iff` & `_pos_issue`.
    """
    res = microkernel_optimal_offload(
        t_tc=t_tc,
        t_hbm=t_hbm,
        s_fixed=s_fixed,
        s_off=s_off,
        f_0=f_0,
        i_0=i_0,
        r_sfu=r_sfu,
        r_fma=r_fma,
        r_issue=r_issue,
        d_fma=d_fma,
        c_issue=c_issue,
    )
    return {
        "beats_both_binary": bool(res["beats_both_binary"]),
        "rho_star": float(res["rho_star"]),
        "makespan_star": float(res["makespan_star"]),
        "makespan_binary_best": float(res["makespan_binary_best"]),
        "speedup_vs_binary_best": float(res["speedup_vs_binary_best"]),
    }


def eval_poly_exact(coeffs: Sequence[Fraction], x: Fraction) -> Fraction:
    """Ascending Horner evaluation matching Lean `evalPoly`."""
    acc = Fraction(0)
    for c in reversed(coeffs):
        acc = c + x * acc
    return acc


def barycentric_weights(xs: Sequence[Fraction]) -> list[Fraction]:
    """Positive barycentric denominator weights `w_j = prod_{k != j} |x_j - x_k|`."""
    n = len(xs)
    for i in range(n - 1):
        if not xs[i] < xs[i + 1]:
            raise ValueError("xs must be strictly increasing")
    ws: list[Fraction] = []
    for j in range(n):
        prod = Fraction(1)
        for k in range(n):
            if k != j:
                prod *= abs(xs[j] - xs[k])
        ws.append(prod)
    return ws


def de_la_vallee_poussin_lb(
    xs: Sequence[Fraction],
    lo: Sequence[Fraction],
    hi: Sequence[Fraction],
    poly_coeffs: Sequence[Fraction],
    sigma: int,
) -> dict[str, Any]:
    """Exact rational Weighted & Uniform de la Vallee Poussin minimax error lower bounds."""
    n = len(xs)
    if n < 2 or len(lo) != n or len(hi) != n:
        raise ValueError("xs, lo, hi must have identical length >= 2")
    if len(poly_coeffs) > n - 1:
        raise ValueError("polynomial degree must be <= len(xs) - 2")
    if sigma not in (1, -1):
        raise ValueError("sigma must be +1 or -1")
    ws = barycentric_weights(xs)
    margins: list[Fraction] = []
    for j in range(n):
        if lo[j] > hi[j]:
            raise ValueError("invalid enclosure: lo > hi")
        s = sigma * (1 if j % 2 == 0 else -1)
        px = eval_poly_exact(poly_coeffs, xs[j])
        m = (lo[j] - px) if s == 1 else (px - hi[j])
        margins.append(m)
    inv_w = [Fraction(1, 1) / w for w in ws]
    denom = sum(inv_w, Fraction(0))
    num = sum((m * iw for m, iw in zip(margins, inv_w)), Fraction(0))
    return {"weighted_lb": num / denom, "uniform_lb": min(margins), "margins": margins}


CERTIFIED_SFU_DEGREE_TABLE: dict[str, dict[str, Any]] = {
    "log2_1p_fp16": {
        "lean_theorem": "log2_1p_fp16_deg3_cert",
        "function": "log2_1p",
        "domain": (0.0, 1.0),
        "target_eps": 1e-4,
        "ruled_out_degree": 3,
        "certified_error_lb": Fraction(6, 10000),
        "min_degree_lb": 4,
        "estrin_depth_lb": ceil_log(2, 4 + 1),
    },
    "log2_1p_bf16": {
        "lean_theorem": "log2_1p_deg4_cert",
        "function": "log2_1p",
        "domain": (0.0, 1.0),
        "target_eps": 5e-5,
        "ruled_out_degree": 4,
        "certified_error_lb": Fraction(1, 12500),
        "min_degree_lb": 5,
        "estrin_depth_lb": ceil_log(2, 5 + 1),
    },
    "log2_1p_fp32": {
        "lean_theorem": "log2_1p_fp32_deg6_cert",
        "function": "log2_1p",
        "domain": (0.0, 1.0),
        "target_eps": 1e-6,
        "ruled_out_degree": 6,
        "certified_error_lb": Fraction(17, 10000000),
        "min_degree_lb": 7,
        "estrin_depth_lb": ceil_log(2, 7 + 1),
    },
    "exp2_fp16": {
        "lean_theorem": "exp2_fp16_deg2_cert",
        "function": "exp2",
        "domain": (-1.0, 0.0),
        "target_eps": 1e-4,
        "ruled_out_degree": 2,
        "certified_error_lb": Fraction(1, 1000),
        "min_degree_lb": 3,
        "estrin_depth_lb": ceil_log(2, 3 + 1),
    },
    "exp2_bf16": {
        "lean_theorem": "exp2_bf16_deg3_cert",
        "function": "exp2",
        "domain": (-1.0, 0.0),
        "target_eps": 5e-5,
        "ruled_out_degree": 3,
        "certified_error_lb": Fraction(53, 1000000),
        "min_degree_lb": 4,
        "estrin_depth_lb": ceil_log(2, 4 + 1),
    },
    "exp2_fp32": {
        "lean_theorem": "exp2_fp32_deg4_cert",
        "function": "exp2",
        "domain": (-1.0, 0.0),
        "target_eps": 1e-6,
        "ruled_out_degree": 4,
        "certified_error_lb": Fraction(18, 10000000),
        "min_degree_lb": 5,
        "estrin_depth_lb": ceil_log(2, 5 + 1),
    },
    "sigmoid_10_deg4": {
        "lean_theorem": "sigmoid_deg4_cert",
        "function": "sigmoid",
        "domain": (-10.0, 10.0),
        "target_eps": 5e-5,
        "ruled_out_degree": 4,
        "certified_error_lb": Fraction(7, 100),
        "min_degree_lb": 5,
        "estrin_depth_lb": ceil_log(2, 5 + 1),
    },
    "sigmoid_10_deg6": {
        "lean_theorem": "sigmoid_10_deg6_cert",
        "function": "sigmoid",
        "domain": (-10.0, 10.0),
        "target_eps": 5e-5,
        "ruled_out_degree": 6,
        "certified_error_lb": Fraction(17, 1000),
        "min_degree_lb": 7,
        "estrin_depth_lb": ceil_log(2, 7 + 1),
    },
    "sigmoid_20_deg6": {
        "lean_theorem": "sigmoid_20_deg6_cert",
        "function": "sigmoid",
        "domain": (-20.0, 20.0),
        "target_eps": 5e-5,
        "ruled_out_degree": 6,
        "certified_error_lb": Fraction(67, 1000),
        "min_degree_lb": 7,
        "estrin_depth_lb": ceil_log(2, 7 + 1),
    },
}


def _dec_target(fn_name: str, x: decimal.Decimal) -> decimal.Decimal:
    if fn_name == "log2_1p":
        return (decimal.Decimal(1) + x).ln() / decimal.Decimal(2).ln()
    if fn_name == "sigmoid":
        if x >= 0:
            return decimal.Decimal(1) / (decimal.Decimal(1) + (-x).exp())
        ex = x.exp()
        return ex / (decimal.Decimal(1) + ex)
    if fn_name == "exp2":
        return (x * decimal.Decimal(2).ln()).exp()
    if fn_name == "tanh":
        if x >= 0:
            e2 = (-2 * x).exp()
            return (decimal.Decimal(1) - e2) / (decimal.Decimal(1) + e2)
        e2 = (2 * x).exp()
        return (e2 - decimal.Decimal(1)) / (e2 + decimal.Decimal(1))
    raise ValueError(f"unsupported function {fn_name!r}")


def _table_degree_bound(fn_name: str, domain: tuple[float, float], target_eps: float) -> dict[str, Any]:
    """Static node-envelope theorems only, with domain inclusion and exp2 shift."""
    if not math.isfinite(target_eps) or target_eps <= 0 or isinstance(target_eps, bool):
        raise ValueError("target_eps must be finite and positive")
    lo_f, hi_f = Fraction(str(domain[0])), Fraction(str(domain[1]))
    if not lo_f < hi_f:
        raise ValueError("domain must satisfy lo < hi")
    eps_frac = Fraction(str(target_eps))
    min_degree_lb = 0
    matched_lean_certs: list[str] = []

    for cert in CERTIFIED_SFU_DEGREE_TABLE.values():
        if cert["function"] != fn_name:
            continue
        c_lo, c_hi = Fraction(str(cert["domain"][0])), Fraction(str(cert["domain"][1]))
        # Universal monotonic superset inheritance (`minimax_degree_domain_monotone`)
        if lo_f <= c_lo and c_hi <= hi_f and cert["certified_error_lb"] > eps_frac:
            if cert["min_degree_lb"] > min_degree_lb:
                min_degree_lb = cert["min_degree_lb"]
            matched_lean_certs.append(cert["lean_theorem"])
        # Universal exp2 shift scaling law (`exp2_neg_shift_scaling_law`, `exp2_pos_shift_and_neg_domain_laws`):
        # if `[lo_f, hi_f]` contains a shifted unit interval `[k - 1, k]` (`k = floor(hi_f)`),
        # `exp2` on `[k - 1, k]` scales error by exact `2^k` relative to `[-1, 0]`!
        elif fn_name == "exp2" and c_lo == -1 and c_hi == 0:
            k_hi = math.floor(hi_f)
            if lo_f <= Fraction(k_hi - 1, 1) and Fraction(k_hi, 1) <= hi_f:
                scaled_lb = exp2_shift_scaled_error_lb(cert["certified_error_lb"], k_hi)
                if scaled_lb > eps_frac:
                    if cert["min_degree_lb"] > min_degree_lb:
                        min_degree_lb = cert["min_degree_lb"]
                    matched_lean_certs.append(f"{cert['lean_theorem']}@shift({k_hi})")

    return {
        "function": fn_name,
        "domain": domain,
        "target_eps": target_eps,
        "min_degree_lb": min_degree_lb,
        "min_estrin_fma_lb": min_degree_lb + max(0, ceil_log2(min_degree_lb + 1) - 1),
        "min_estrin_depth_lb": ceil_log2(min_degree_lb + 1),
        "lean_certificates": matched_lean_certs,
        "scope": "single_exact_polynomial_given_node_envelopes",
    }


def certify_min_estrin_degree(
    fn_name: str,
    domain: tuple[float, float],
    target_eps: float,
    max_degree: int = 10,
) -> dict[str, Any]:
    """Separate theorem-backed degree bounds from numerical alternation searches.

    Decimal samples are rounded to rational envelopes; their containment of
    the true target is an assumption, not verified outward rounding.
    """
    static = _table_degree_bound(fn_name, domain, target_eps)
    min_degree_lb = static["min_degree_lb"]
    lo_f, hi_f = Fraction(str(domain[0])), Fraction(str(domain[1]))
    eps_frac = Fraction(str(target_eps))
    per_degree: list[dict[str, Any]] = []
    if fn_name in ("log2_1p", "exp2", "sigmoid", "tanh"):
        ctx = decimal.Context(prec=60)
        with decimal.localcontext(ctx):
            for d in range(max_degree + 1):
                n = d + 2
                denom = 64
                xs: list[Fraction] = []
                for j in range(n):
                    t = -math.cos(math.pi * j / (d + 1))
                    v = 0.5 * float(lo_f + hi_f) + 0.5 * float(hi_f - lo_f) * t
                    q = max(lo_f, min(hi_f, Fraction(round(v * denom), denom)))
                    xs.append(q)
                xs[0], xs[-1] = lo_f, hi_f
                if any(not xs[i] < xs[i + 1] for i in range(n - 1)):
                    xs = [lo_f + (hi_f - lo_f) * Fraction(j, d + 1) for j in range(n)]
                ys = [_dec_target(fn_name, decimal.Decimal(x.numerator) / decimal.Decimal(x.denominator)) for x in xs]
                A: list[list[decimal.Decimal]] = []
                b: list[decimal.Decimal] = []
                for j in range(n):
                    xd = decimal.Decimal(xs[j].numerator) / decimal.Decimal(xs[j].denominator)
                    row = [decimal.Decimal(1) if k == 0 else xd**k for k in range(d + 1)]
                    row.append(decimal.Decimal(1 if j % 2 == 0 else -1))
                    A.append(row)
                    b.append(ys[j])
                for col in range(n):
                    piv = max(range(col, n), key=lambda r: abs(A[r][col]))
                    A[col], A[piv] = A[piv], A[col]
                    b[col], b[piv] = b[piv], b[col]
                    diag = A[col][col]
                    if diag == 0:
                        break
                    for r in range(col + 1, n):
                        fac = A[r][col] / diag
                        for c in range(col, n):
                            A[r][c] -= fac * A[col][c]
                        b[r] -= fac * b[col]
                else:
                    sol = [decimal.Decimal(0)] * n
                    for r in range(n - 1, -1, -1):
                        s = b[r] - sum(A[r][c] * sol[c] for c in range(r + 1, n))
                        sol[r] = s / A[r][r]
                    coeffs_d, err_d = sol[: d + 1], sol[d + 1]
                    sgn = 1 if err_d >= 0 else -1
                    scale = 10**12
                    q_coeffs = [Fraction(int(round(c * scale)), scale) for c in coeffs_d]
                    lo_q = [Fraction(math.floor(y * scale), scale) for y in ys]
                    hi_q = [Fraction(math.ceil(y * scale), scale) for y in ys]
                    res = de_la_vallee_poussin_lb(xs, lo_q, hi_q, q_coeffs, sgn)
                    w_lb = res["weighted_lb"]
                    u_lb = res["uniform_lb"]
                    imposs = w_lb > eps_frac
                    if imposs:
                        min_degree_lb = max(min_degree_lb, d + 1)
                    per_degree.append(
                        {
                            "degree": d,
                            "weighted_lb": float(w_lb),
                            "uniform_lb": float(u_lb),
                            "ruled_out": imposs,
                        }
                    )

    return {
        **static,
        "conditional_min_degree_lb": min_degree_lb,
        "per_degree_scope": "conditional_on_decimal_sample_enclosures",
        "per_degree": per_degree,
    }


def estrin_critical_path_cycles(degree: int, l_fma: float) -> float:
    """Exact Estrin binary-tree critical-path latency floor `ceilLog2(degree + 1) * l_fma`."""
    if degree < 0 or l_fma < 0:
        raise ValueError("degree and l_fma must be non-negative")
    return ceil_log2(degree + 1) * l_fma


def resident_warps(reg_file_warps: int, regs_per_thread: int, max_warps: int) -> int:
    """SM resident warps `min(max_warps, reg_file_warps // regs_per_thread)` (`residentWarps_antitone`)."""
    if reg_file_warps < 0 or regs_per_thread <= 0 or max_warps < 0:
        raise ValueError("invalid register-file parameters")
    return min(max_warps, reg_file_warps // regs_per_thread)


def aligned_warp_regs(warp_size: int, reg_alloc_granularity: int, regs_per_thread: int) -> int:
    """Architecture-aligned per-warp register consumption (`alignedWarpRegs`)."""
    if warp_size <= 0 or reg_alloc_granularity <= 0 or regs_per_thread <= 0:
        raise ValueError("warp_size, reg_alloc_granularity, and regs_per_thread must be positive")
    return ceil_div(regs_per_thread * warp_size, reg_alloc_granularity) * reg_alloc_granularity


def arch_resident_warps(
    regs_per_sm: int,
    warp_size: int,
    reg_alloc_granularity: int,
    max_warps_per_sm: int,
    regs_per_thread: int,
) -> int:
    """Universal architecture-parametric resident warps per SM/CU (`archResidentWarps`)."""
    if regs_per_sm < 0 or max_warps_per_sm < 0:
        raise ValueError("regs_per_sm and max_warps_per_sm must be non-negative")
    per_warp = aligned_warp_regs(warp_size, reg_alloc_granularity, regs_per_thread)
    return min(max_warps_per_sm, regs_per_sm // per_warp)


def arch_occupancy_cliff_drop(
    regs_per_sm: int,
    warp_size: int,
    reg_alloc_granularity: int,
    max_warps_per_sm: int,
    r1: int,
    r2: int,
) -> dict[str, Any]:
    """Exact universal register-occupancy cliff drop predicate (`archResidentWarps_strict_drop_iff`)."""
    if r1 <= 0 or r2 < r1:
        raise ValueError("require 0 < r1 <= r2")
    a1 = aligned_warp_regs(warp_size, reg_alloc_granularity, r1)
    a2 = aligned_warp_regs(warp_size, reg_alloc_granularity, r2)
    q1 = regs_per_sm // a1
    q2 = regs_per_sm // a2
    w1 = min(max_warps_per_sm, q1)
    w2 = min(max_warps_per_sm, q2)
    strict_drop = (q2 < max_warps_per_sm) and (q2 < q1)
    return {
        "aligned_regs_r1": a1,
        "aligned_regs_r2": a2,
        "warps_r1": w1,
        "warps_r2": w2,
        "strict_cliff_drop": strict_drop,
        "hbm_hiding_degradation_ratio": (w1 / w2) if (w2 > 0 and strict_drop) else (math.inf if w2 == 0 and w1 > 0 else 1.0),
    }


def exp2_shift_scaled_error_lb(base_error_lb: Fraction | int | float, shift_k: int) -> Fraction:
    """Exact `exp2` shift scaling law (`exp2_neg_shift_scaling_law` / `exp2_pos_shift_and_neg_domain_laws`):
    scales a minimax error lower bound certified on `[-1, 0]` to `[shift_k - 1, shift_k]` by `2^shift_k`.
    """
    base = _to_fraction(base_error_lb)
    if shift_k >= 0:
        return base * Fraction(1 << shift_k, 1)
    return base / Fraction(1 << (-shift_k), 1)


def occupancy_cliff_veto(
    *,
    base_params: dict[str, float],
    cliff_params: dict[str, float],
) -> dict[str, Any]:
    """Two-regime register-file occupancy-cliff coupled SFU offload evaluator (`occupancy_cliff_global_opt`)."""
    base_res = microkernel_optimal_offload(**base_params)
    cliff_res = microkernel_optimal_offload(**cliff_params)
    t_zero = base_res["makespan_0"]
    t_cliff_opt = cliff_res["makespan_star"]
    if t_zero <= t_cliff_opt + 1e-15:
        coupled_rho = 0.0
        coupled_t = t_zero
        vetoed = True
    else:
        coupled_rho = cliff_res["rho_star"]
        coupled_t = t_cliff_opt
        vetoed = False
    return {
        "uncoupled_rho_star": base_res["rho_star"],
        "uncoupled_makespan_star": base_res["makespan_star"],
        "base_no_offload_makespan": t_zero,
        "cliff_best_offload_makespan": t_cliff_opt,
        "coupled_rho_star": coupled_rho,
        "coupled_makespan_star": coupled_t,
        "cliff_vetoed": vetoed,
        "false_speedup_eliminated_ratio": coupled_t / max(base_res["makespan_star"], 1e-18),
    }


def kport_allreduce_lb(
    *,
    ranks: int,
    k_ports: int,
    message_bytes: float,
    alpha_s: float,
    b_port_bps: float,
) -> float:
    """Exact simultaneous `k`-port non-multicast AllReduce `alpha-beta` floor (`multiport_allreduce_bound`)."""
    if ranks <= 1:
        return 0.0
    if k_ports < 1 or alpha_s < 0 or b_port_bps <= 0 or message_bytes < 0:
        raise ValueError("invalid collective parameters")
    hops = ceil_log(k_ports + 1, ranks)
    vol = 2.0 * (ranks - 1) / ranks * message_bytes
    return hops * alpha_s + vol / (k_ports * b_port_bps)


def kport_unidirectional_collective_lb(
    *,
    ranks: int,
    k_ports: int,
    message_bytes: float,
    alpha_s: float,
    b_port_bps: float,
) -> float:
    """Exact simultaneous `k`-port unidirectional `1x` ReduceScatter/AllGather floor (`multiport_unidirectional_collective_bound`)."""
    if ranks <= 1:
        return 0.0
    if k_ports < 1 or alpha_s < 0 or b_port_bps <= 0 or message_bytes < 0:
        raise ValueError("invalid collective parameters")
    hops = ceil_log(k_ports + 1, ranks)
    vol = 1.0 * (ranks - 1) / ranks * message_bytes
    return hops * alpha_s + vol / (k_ports * b_port_bps)


def hierarchical_two_tier_collective_lb(
    *,
    num_nodes: int,
    gpus_per_node: int,
    traffic_matrix: Sequence[Sequence[float]],
    k_up: int,
    alpha_up_s: float,
    b_up_bps: float,
    require_full_coverage: bool = True,
) -> dict[str, float]:
    """Exact 2-tier hierarchical NVLink+IB cut-set & hop lower bound (`hierarchical_two_tier_bound`)."""
    p = num_nodes * gpus_per_node
    if len(traffic_matrix) != p or any(len(row) != p for row in traffic_matrix):
        raise ValueError("traffic_matrix must be (G*L) x (G*L)")
    if k_up < 1 or alpha_up_s < 0 or b_up_bps <= 0:
        raise ValueError("invalid hierarchical uplink parameters")
    off_send = [0.0] * num_nodes
    off_recv = [0.0] * num_nodes
    for g in range(num_nodes):
        for j in range(num_nodes):
            if j == g:
                continue
            blk = 0.0
            for i in range(gpus_per_node):
                u = g * gpus_per_node + i
                row = traffic_matrix[u]
                for v in range(gpus_per_node):
                    blk += row[j * gpus_per_node + v]
            off_send[g] += blk
            off_recv[j] += blk
    max_cut_bytes = max(max(s, r) for s, r in zip(off_send, off_recv)) if num_nodes > 0 else 0.0
    hops = ceil_log(k_up + 1, num_nodes) if (require_full_coverage and num_nodes > 1) else 0
    return {
        "inter_node_hops_lb": float(hops),
        "max_node_cut_bytes": max_cut_bytes,
        "inter_node_time_lb_s": hops * alpha_up_s + max_cut_bytes / b_up_bps,
    }


def sm_stealing_optimal_makespan(
    *,
    total_sms: int,
    f_sm: float,
    b_sm: float,
    b_peak: float,
    work: float,
    volume: float,
) -> dict[str, Any]:
    """Exact operational SM-stealing compute-communication coupled lower bound (`sm_stealing_operational_bound`)."""
    if total_sms <= 0 or f_sm <= 0 or b_sm <= 0 or b_peak <= 0 or work < 0 or volume < 0:
        raise ValueError("invalid SM-stealing parameters")
    t_uncoupled = max(work / (total_sms * f_sm), volume / b_peak)
    t_additive = work / (total_sms * f_sm) + volume / (total_sms * b_sm)
    t_time_varying = max(t_additive, volume / b_peak, work / (total_sms * f_sm))

    best_static_t = math.inf
    best_sc = 0
    for sc in range(total_sms + 1):
        comp_rate = (total_sms - sc) * f_sm
        comm_rate = min(b_peak, sc * b_sm)
        t_comp = 0.0 if work == 0 else (math.inf if comp_rate <= 0 else work / comp_rate)
        t_comm = 0.0 if volume == 0 else (math.inf if comm_rate <= 0 else volume / comm_rate)
        t_cand = max(t_comp, t_comm)
        if t_cand < best_static_t:
            best_static_t = t_cand
            best_sc = sc
    return {
        "t_uncoupled": t_uncoupled,
        "t_time_varying_lb": t_time_varying,
        "t_static_optimal_lb": best_static_t,
        "best_static_s_comm": best_sc,
        "lift_time_varying_vs_uncoupled": t_time_varying / max(t_uncoupled, 1e-18),
        "lift_static_vs_uncoupled": best_static_t / max(t_uncoupled, 1e-18),
    }


def balanced_vector(total: int, count: int) -> list[int]:
    """Exact balanced integer vector matching Lean `balancedVec`."""
    if count <= 0 or total < 0:
        raise ValueError("count must be positive and total non-negative")
    q, r = divmod(total, count)
    return [q + 1] * r + [q] * (count - r)


def is_majorized(a: Sequence[int], b: Sequence[int]) -> bool:
    """Return True iff `a` is majorized by `b`, matching Lean `Majorizes`."""
    if len(a) != len(b):
        return False
    sa = sorted(a, reverse=True)
    sb = sorted(b, reverse=True)
    if sum(sa) != sum(sb):
        return False
    pa = pb = 0
    for xa, xb in zip(sa, sb):
        pa += xa
        pb += xb
        if pa > pb:
            return False
    return True


def moe_dropped_tokens(loads: Sequence[int], capacity: int) -> int:
    """Total capacity-factor dropped tokens `sum max(0, n_e - C)` (`dropped_tokens_monotone`)."""
    return sum(max(0, n - capacity) for n in loads)


def moe_active_experts_lb(
    *,
    total_tokens: int,
    top_k: int,
    num_experts: int,
    capacity: int | None = None,
    sum_sq: int | None = None,
) -> int:
    """Tight MoE active-expert lower bound (`capacity_factor_active_experts_bound`, `cauchy_schwarz_active_experts`)."""
    if total_tokens <= 0 or top_k <= 0 or num_experts <= 0:
        return 0
    s = total_tokens * top_k
    lb = min(num_experts, top_k)
    if capacity is not None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        lb = max(lb, ceil_div(s, capacity))
    if sum_sq is not None:
        if sum_sq <= 0:
            raise ValueError("sum_sq must be positive")
        lb = max(lb, ceil_div(s * s, sum_sq))
    return min(num_experts, lb)


def moe_tile_quantization_rows(total_assignments: int, active_experts: int, block_m: int) -> int:
    """Exact grouped-GEMM MMA tile-quantized rows floor `max(KN, E_act * B_M)` (`moe_tile_quantization_rows_bound`)."""
    if block_m <= 0:
        raise ValueError("block_m must be positive")
    return max(total_assignments, active_experts * block_m)


def upgraded_tiered_moe_offload_spill(e_min: int, e_gpu: int, q_exp_bytes: float) -> float:
    """Upgraded tiered MoE PCIe spill lower bound `(E_min - E_gpu)^+ * q_exp` (`upgraded_tiered_moe_offload_spill`)."""
    return max(0, e_min - e_gpu) * q_exp_bytes


def moe_straggler_peak_lb(
    *,
    total: int,
    num_experts: int,
    sum_sq: int,
    min_load: int = 0,
) -> int:
    """Combined Bhatia-Davis + Reverse-Samuelson straggler peak lower bound on `max_e n_e`."""
    if num_experts <= 0 or total < 0 or sum_sq < 0 or min_load < 0:
        raise ValueError("invalid MoE straggler parameters")
    if total == 0:
        return 0
    lb = ceil_div(total, num_experts)
    denom = total - num_experts * min_load
    if denom > 0 and sum_sq > min_load * total:
        lb = max(lb, ceil_div(sum_sq - min_load * total, denom))
    var_num = num_experts * sum_sq - total * total
    if num_experts >= 2 and var_num > 0:
        need_sq = ceil_div(var_num, num_experts - 1)
        root = math.isqrt(need_sq)
        if root * root < need_sq:
            root += 1
        lb = max(lb, ceil_div(total + root, num_experts))
    return lb


def node_dedup_alltoall_lb(
    *,
    num_tokens: int,
    num_nodes: int,
    top_k: int,
    experts_per_node: int,
    assign_to_node: Sequence[int] | None = None,
    max_expert_on_node: Sequence[int] | None = None,
    local_tokens_on_node: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Operational node-deduplicated MoE All-to-All IB ingress & cluster floor (`NodeRoutes`)."""
    if num_tokens < 0 or num_nodes <= 0 or top_k <= 0 or experts_per_node <= 0:
        raise ValueError("invalid node-dedup MoE parameters")
    per_node_cap = min(top_k, experts_per_node)
    cluster_remote_lb = num_tokens * max(0, ceil_div(top_k, experts_per_node) - 1)
    per_node_remote_lbs: list[int] = []
    if assign_to_node is not None and max_expert_on_node is not None and local_tokens_on_node is not None:
        if not (len(assign_to_node) == len(max_expert_on_node) == len(local_tokens_on_node) == num_nodes):
            raise ValueError("per-node sequences must have length num_nodes")
        for a_g, m_g, loc_g in zip(assign_to_node, max_expert_on_node, local_tokens_on_node):
            uniq_lb = max(m_g, ceil_div(a_g, per_node_cap))
            per_node_remote_lbs.append(max(0, uniq_lb - loc_g))
    return {
        "per_node_assignment_cap": per_node_cap,
        "cluster_mandatory_remote_tokens_lb": cluster_remote_lb,
        "per_node_remote_unique_recv_lbs": per_node_remote_lbs,
        "peak_node_remote_unique_recv_lb": max(per_node_remote_lbs) if per_node_remote_lbs else 0,
    }


def zero_bubble_pipeline_lb(
    *,
    pp: int,
    microbatches: int,
    t_f: float,
    t_x: float,
    t_w: float,
    t_p2p: float = 0.0,
) -> float:
    """Exact Zero-Bubble split-backward `(T_F, T_X, T_W)` makespan lower bound (`zero_bubble_pipeline_bound`)."""
    if pp < 1 or microbatches < 1:
        raise ValueError("pp and microbatches must be >= 1")
    b1 = microbatches * (t_f + t_x + t_w) + (pp - 1) * (t_f + t_p2p)
    b2 = (microbatches + pp - 1) * (t_f + t_x) + 2.0 * (pp - 1) * t_p2p
    return max(b1, b2)


def asymmetric_1f1b_lb(
    *,
    pp: int,
    microbatches: int,
    t_f: float,
    t_b: float,
    t_p2p: float = 0.0,
) -> float:
    """Exact asymmetric unsplit 1F1B / GPipe lower bound (`asymmetric_1f1b_pipeline_bound`)."""
    if pp < 1 or microbatches < 1:
        raise ValueError("pp and microbatches must be >= 1")
    return (microbatches + pp - 1) * (t_f + t_b) + 2.0 * (pp - 1) * t_p2p


def dualpipe_warmup_cooldown_lb(
    *,
    pp: int,
    microbatches: int,
    t_f: float,
    t_x: float,
    t_w: float,
    t_p2p: float = 0.0,
) -> dict[str, Any]:
    """Exact bidirectional DualPipe operational warmup + cooldown + 2x P2P bound (`dualpipe_full_warmup_cooldown_bound`)."""
    if pp < 2 or pp % 2 != 0 or microbatches < 1:
        raise ValueError("pp must be even >= 2 and microbatches >= 1")
    half_p = pp // 2
    b_full_warmup = microbatches * (t_f + t_x + t_w) + (half_p - 1) * (t_f + t_p2p)
    b_fx_cooldown = (microbatches + half_p - 1) * (t_f + t_x) + 2.0 * (half_p - 1) * t_p2p
    return {
        "bound_full_warmup": b_full_warmup,
        "bound_fx_cooldown": b_fx_cooldown,
        "makespan_lb": max(b_full_warmup, b_fx_cooldown),
        "cooldown_strictly_tightens": b_fx_cooldown > b_full_warmup + 1e-15,
    }


def dualpipe_pipeline_lb(
    *,
    pp: int,
    microbatches: int,
    t_f: float,
    t_x: float,
    t_w: float,
    t_p2p: float = 0.0,
) -> float:
    """Exact bidirectional DualPipe makespan lower bound for even `pp >= 2`."""
    return dualpipe_warmup_cooldown_lb(
        pp=pp, microbatches=microbatches, t_f=t_f, t_x=t_x, t_w=t_w, t_p2p=t_p2p
    )["makespan_lb"]


def interleaved_1f1b_pipeline_lb(
    *,
    pp: int,
    v_chunks: int,
    microbatches: int,
    t_f_chunk: float,
    t_b_chunk: float,
    t_p2p: float = 0.0,
) -> float:
    """Exact Interleaved-1F1B (`v` virtual chunks/stage) lower bound (`interleaved_1f1b_pipeline_bound`)."""
    if pp < 1 or v_chunks < 1 or microbatches < 1:
        raise ValueError("pp, v_chunks, and microbatches must be >= 1")
    return (v_chunks * microbatches + pp - 1) * (t_f_chunk + t_b_chunk) + 2.0 * (pp - 1) * t_p2p


def barrier_cut_additive_roofline(
    epochs: Sequence[tuple[float, float]],
    f_tc: float,
    b_hbm: float,
) -> dict[str, float]:
    """Barrier-cut additive operational roofline vs lumped global roofline (`barrier_cut_additive_roofline`)."""
    if f_tc <= 0 or b_hbm <= 0:
        raise ValueError("f_tc and b_hbm must be positive")
    t_additive = sum(max(w / f_tc, q / b_hbm) for w, q in epochs)
    t_lumped = max(sum(w for w, _ in epochs) / f_tc, sum(q for _, q in epochs) / b_hbm)
    return {
        "t_additive_s": t_additive,
        "t_lumped_s": t_lumped,
        "lift": t_additive / max(t_lumped, 1e-18),
    }


# =============================================================================
# TRACK C: FusionReductionLivenessBounds.lean, ServingDecodeKVCacheBounds.lean,
#          NumericalRoundoffLaunchBounds.lean
# =============================================================================


def row_reduction_multipass_io(
    num_rows: int,
    hidden_dim: int,
    elem_bytes: int,
    fast_mem_bytes: int,
    *,
    num_barriers: int = 1,
    scalar_out: bool = False,
    out_scalar_bytes: int = 4,
) -> dict[str, Any]:
    """Exact multi-pass row-reduction I/O lower bound (`row_reduction_total_io_lower_bound`)."""
    if num_rows < 0 or hidden_dim < 0 or elem_bytes < 0 or fast_mem_bytes < 0 or num_barriers < 0:
        raise ValueError("parameters must be non-negative")
    row_bytes = hidden_dim * elem_bytes
    if scalar_out:
        per_row = row_bytes + out_scalar_bytes
        naive_per_row = row_bytes + out_scalar_bytes
        reread_per_row = 0
    else:
        reread_per_row = max(0, row_bytes - fast_mem_bytes)
        per_row = 2 * row_bytes + num_barriers * reread_per_row
        naive_per_row = 2 * row_bytes
    tight_total = num_rows * per_row
    naive_total = num_rows * naive_per_row
    return {
        "row_bytes": row_bytes,
        "fits_fast_mem": row_bytes <= fast_mem_bytes,
        "reread_bytes_per_row": reread_per_row,
        "tight_io_per_row": per_row,
        "naive_compulsory_per_row": naive_per_row,
        "tight_io_total": tight_total,
        "naive_compulsory_total": naive_total,
        "lift_vs_naive": tight_total / naive_total if naive_total > 0 else 1.0,
    }


def dag_cut_spill_io(cut_bytes: int, fast_mem_bytes: int) -> dict[str, Any]:
    """Exact DAG min-cut intermediate spill bound across fused vs unfused partitions (`fused_cut_spill_lower_bound`)."""
    if cut_bytes < 0 or fast_mem_bytes < 0:
        raise ValueError("cut_bytes and fast_mem_bytes must be non-negative")
    return {
        "unfused_traffic": 2 * cut_bytes,
        "fused_spill_floor": 2 * max(0, cut_bytes - fast_mem_bytes),
        "max_fusion_savings": 2 * min(cut_bytes, fast_mem_bytes),
        "zero_spill_impossible": cut_bytes > fast_mem_bytes,
    }


def dag_liveness_peak_for_order(
    sizes: Sequence[int],
    parents: Sequence[Sequence[int]],
    order: Sequence[int],
    retained: Sequence[bool] | None = None,
) -> int:
    """Exact allocate-before-free peak live bytes matching `cpp/src/performance/liveness.cpp:peak_live`."""
    n = len(sizes)
    if len(parents) != n or len(order) != n:
        raise ValueError("sizes, parents, and order must have identical length")
    ret = list(retained) if retained is not None else [False] * n
    pos = [0] * n
    for t, u in enumerate(order):
        pos[u] = t
    for u in range(n):
        for p in parents[u]:
            if not (pos[p] < pos[u]):
                raise ValueError(f"invalid topological order: parent {p} after child {u}")
    last_use = [-1] * n
    for t, u in enumerate(order):
        for p in parents[u]:
            if t > last_use[p]:
                last_use[p] = t
    expires = [0] * n
    for i in range(n):
        if (not ret[i]) and last_use[i] != -1:
            expires[last_use[i]] += sizes[i]
    live = 0
    peak = 0
    for t, u in enumerate(order):
        live += sizes[u]
        if live > peak:
            peak = live
        live -= expires[t]
    return peak


def dag_liveness_min_cut_lb(
    sizes: Sequence[int],
    parents: Sequence[Sequence[int]],
    retained: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Order-independent peak liveness lower bounds across ALL valid topological schedules (`order_independent_min_cut_liveness_bound`)."""
    n = len(sizes)
    ret = list(retained) if retained is not None else [False] * n
    node_par = 0
    children: list[list[int]] = [[] for _ in range(n)]
    for v in range(n):
        uniq_p = set(parents[v])
        for p in uniq_p:
            children[p].append(v)
        val = sizes[v] + sum(sizes[p] for p in uniq_p)
        if val > node_par:
            node_par = val

    out: dict[str, Any] = {
        "node_plus_parents_floor": node_par,
        "exact_min_peak_live": None,
        "max_prefix_cut_floor": None,
    }
    if n == 0:
        out["exact_min_peak_live"] = 0
        out["max_prefix_cut_floor"] = 0
        return out
    if n <= 16:
        par_masks = [0] * n
        for v in range(n):
            m = 0
            for p in parents[v]:
                m |= 1 << p
            par_masks[v] = m
        closed_masks: list[list[int]] = [[] for _ in range(n + 1)]
        boundary: dict[int, int] = {}
        for mask in range(1 << n):
            closed = True
            for v in range(n):
                if (mask & (1 << v)) and (par_masks[v] & mask) != par_masks[v]:
                    closed = False
                    break
            if not closed:
                continue
            closed_masks[mask.bit_count()].append(mask)
            b = 0
            for u in range(n):
                if mask & (1 << u):
                    if ret[u] or not children[u] or any(not (mask & (1 << c)) for c in children[u]):
                        b += sizes[u]
            boundary[mask] = b
        max_cut_lb = 0
        for k in range(1, n + 1):
            if closed_masks[k]:
                layer_min = min(boundary[m] for m in closed_masks[k])
                if layer_min > max_cut_lb:
                    max_cut_lb = layer_min
        inf = 10**30
        dp = {0: 0}
        for k in range(n):
            for mask in closed_masks[k]:
                cur = dp.get(mask, inf)
                if cur == inf:
                    continue
                b_mask = boundary[mask]
                for v in range(n):
                    if not (mask & (1 << v)) and (par_masks[v] & mask) == par_masks[v]:
                        nxt = mask | (1 << v)
                        cand = max(cur, b_mask + sizes[v])
                        if cand < dp.get(nxt, inf):
                            dp[nxt] = cand
        out["exact_min_peak_live"] = dp[(1 << n) - 1]
        out["max_prefix_cut_floor"] = max_cut_lb
    return out


def sethi_ullman_number(tree: Any) -> int:
    """Exact Sethi-Ullman / Strahler pebble number for a binary tree (`None` = leaf, `(l, r)` = node)."""
    if tree is None:
        return 1
    l, r = tree
    sl = sethi_ullman_number(l)
    sr = sethi_ullman_number(r)
    return sl + 1 if sl == sr else max(sl, sr)


def complete_binary_tree(height: int) -> Any:
    if height < 0:
        raise ValueError("height must be non-negative")
    if height == 0:
        return None
    sub = complete_binary_tree(height - 1)
    return (sub, sub)


def complete_binary_tree_pebble_bounds(height: int, tensor_bytes: int = 1) -> dict[str, Any]:
    """Exact pebble / allocate-before-free liveness bounds for complete binary tree of height `k`."""
    if height < 0 or tensor_bytes < 0:
        raise ValueError("height and tensor_bytes must be non-negative")
    su = height + 1
    alloc_before_free = 1 if height == 0 else height + 2
    bfs_live_leaves = 1 << height
    bfs_alloc_before_free = 1 if height == 0 else (1 << height) + 1
    return {
        "height": height,
        "num_leaves": 1 << height,
        "num_nodes": (1 << (height + 1)) - 1,
        "sethi_ullman_pebbles": su,
        "sethi_ullman_bytes": su * tensor_bytes,
        "alloc_before_free_pebbles": alloc_before_free,
        "alloc_before_free_bytes": alloc_before_free * tensor_bytes,
        "bfs_worst_pebbles": bfs_live_leaves,
        "bfs_alloc_before_free_pebbles": bfs_alloc_before_free,
        "bfs_over_optimal_ratio": bfs_alloc_before_free / alloc_before_free,
    }


def coupled_serving_pareto_ceiling(
    *,
    v_kv: float,
    kv_req: float,
    kv_tok: float,
    w_model: float,
    f_peak: float,
    c_tok: float,
    b_hbm: float,
    t_lat: float = 0.0,
    tpot_slo: float | None = None,
) -> dict[str, Any]:
    """Exact VRAM + Compute + HBM + Serial coupled decode throughput ceiling (`coupled_decode_throughput_ceiling`)."""
    if v_kv <= 0 or kv_req <= 0 or kv_tok <= 0 or w_model < 0 or f_peak <= 0 or c_tok <= 0 or b_hbm <= 0:
        raise ValueError("positive hardware and workload parameters required")
    b_max = int(v_kv // kv_req)
    theta_uncoupled_kv = b_hbm / kv_tok
    theta_compute = f_peak / c_tok
    if b_max == 0:
        return {
            "b_max_vram": 0,
            "feasible": False,
            "theta_uncoupled_kv": theta_uncoupled_kv,
            "theta_coupled_ceiling": 0.0,
            "tightening_ratio": math.inf,
        }
    theta_coupled_hbm = b_hbm / (kv_tok + w_model / b_max)
    theta_lat = (b_max / t_lat) if t_lat > 0 else math.inf
    tpot_at_bmax = max((w_model + b_max * kv_tok) / b_hbm, (b_max * c_tok) / f_peak, t_lat)
    theta_ceiling = min(theta_coupled_hbm, theta_compute, theta_lat)

    b_slo = b_max
    theta_slo = theta_ceiling
    slo_feasible = True
    if tpot_slo is not None:
        if tpot_slo < t_lat or b_hbm * tpot_slo < w_model:
            b_slo = 0
            theta_slo = 0.0
            slo_feasible = False
        else:
            b_hbm_cap = int((b_hbm * tpot_slo - w_model) // kv_tok)
            b_cmp_cap = int((f_peak * tpot_slo) // c_tok)
            b_slo = min(b_max, b_hbm_cap, b_cmp_cap)
            if b_slo <= 0:
                b_slo = 0
                theta_slo = 0.0
                slo_feasible = False
            else:
                tpot_b = max((w_model + b_slo * kv_tok) / b_hbm, (b_slo * c_tok) / f_peak, t_lat)
                theta_slo = b_slo / tpot_b

    uncoupled_naive = min(theta_uncoupled_kv, theta_compute)
    return {
        "b_max_vram": b_max,
        "feasible": True,
        "theta_uncoupled_kv": theta_uncoupled_kv,
        "theta_uncoupled_naive": uncoupled_naive,
        "theta_coupled_hbm": theta_coupled_hbm,
        "theta_compute": theta_compute,
        "theta_lat": theta_lat,
        "theta_coupled_ceiling": theta_ceiling,
        "tpot_at_bmax": tpot_at_bmax,
        "tightening_vs_uncoupled_kv": theta_uncoupled_kv / theta_ceiling,
        "tightening_vs_uncoupled_naive": uncoupled_naive / theta_ceiling,
        "b_max_slo": b_slo,
        "slo_feasible": slo_feasible,
        "theta_slo_ceiling": theta_slo,
    }


def paged_kv_fragmentation_bounds(
    lengths: Sequence[int],
    block_size: int,
    *,
    total_kv_slots: int | None = None,
) -> dict[str, Any]:
    """Exact paged-KV internal fragmentation & batch capacity tightening bounds (`paged_kv_alloc_ge_exact`)."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if any(L < 0 for L in lengths):
        raise ValueError("lengths must be non-negative")
    exact_sum = sum(lengths)
    total_blocks = sum(ceil_div(L, block_size) for L in lengths)
    paged_slots = total_blocks * block_size
    out: dict[str, Any] = {
        "exact_tokens": exact_sum,
        "total_blocks": total_blocks,
        "paged_slots": paged_slots,
        "waste_tokens": paged_slots - exact_sum,
        "worst_case_waste_bound": len(lengths) * (block_size - 1),
        "avg_cycle_waste_per_seq": Fraction(block_size - 1, 2),
        "amplification_ratio": paged_slots / exact_sum if exact_sum > 0 else 1.0,
    }
    if total_kv_slots is not None and lengths:
        L0 = lengths[0]
        total_pages = total_kv_slots // block_size
        out["unpaged_max_batch"] = total_kv_slots // L0 if L0 > 0 else 0
        out["paged_max_batch"] = total_pages // ceil_div(L0, block_size) if L0 > 0 else 0
    return out


def prefix_sharing_kv_bounds(
    lengths: Sequence[int],
    shared_prefix: int,
    block_size: int = 16,
) -> dict[str, Any]:
    """Exact unpaged and paged prefix-sharing KV token & block floors (`prefix_sharing_paged_block_floor`)."""
    if block_size <= 0 or shared_prefix < 0:
        raise ValueError("block_size must be positive and shared_prefix non-negative")
    if any(L < shared_prefix for L in lengths):
        raise ValueError("every sequence length must be >= shared_prefix")
    n = len(lengths)
    if n == 0:
        return {
            "unpaged_total_tokens": 0,
            "unpaged_unique_tokens": 0,
            "unpaged_saved_tokens": 0,
            "paged_unshared_blocks": 0,
            "paged_shared_blocks": 0,
            "paged_saved_blocks": 0,
            "unshareable_prefix_rem": shared_prefix % block_size,
        }
    total_tokens = sum(lengths)
    unique_tokens = shared_prefix + sum(L - shared_prefix for L in lengths)
    saved_tokens = (n - 1) * shared_prefix
    full_shared_blocks = shared_prefix // block_size
    full_shared_tokens = full_shared_blocks * block_size
    unshared_blocks = sum(ceil_div(L, block_size) for L in lengths)
    shared_blocks_total = full_shared_blocks + sum(
        ceil_div(L - full_shared_tokens, block_size) for L in lengths
    )
    saved_blocks = (n - 1) * full_shared_blocks
    return {
        "unpaged_total_tokens": total_tokens,
        "unpaged_unique_tokens": unique_tokens,
        "unpaged_saved_tokens": saved_tokens,
        "paged_unshared_blocks": unshared_blocks,
        "paged_shared_blocks": shared_blocks_total,
        "paged_saved_blocks": saved_blocks,
        "unshareable_prefix_rem": shared_prefix % block_size,
    }


def speculative_geom_sum(alpha: Fraction | int | float, gamma: int) -> Fraction:
    """Exact `E[tau(gamma, alpha)] = sum_{j=0}^{gamma} alpha^j`."""
    if type(gamma) is not int or gamma < 0:
        raise ValueError("gamma must be a non-negative integer")
    a = _to_fraction(alpha)
    if isinstance(alpha, bool) or not 0 <= a <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    s = Fraction(0)
    p = Fraction(1)
    for _ in range(gamma + 1):
        s += p
        p *= a
    return s


def speculative_phi(alpha: Fraction | int | float, gamma: int) -> Fraction:
    """Exact strictly-increasing threshold `phi(alpha, g) = (geomSum(g) - g * alpha^(g+1)) / alpha^(g+1)`."""
    a = _to_fraction(alpha)
    if not (0 < a < 1):
        raise ValueError("alpha must lie strictly in (0, 1)")
    gs = speculative_geom_sum(a, gamma)
    ap = a ** (gamma + 1)
    return (gs - gamma * ap) / ap


def speculative_decoding_exact_bounds(
    alpha: Fraction | int | float,
    t_v0: Fraction | int | float,
    t_d: Fraction | int | float,
    c_v: Fraction | int | float = Fraction(0),
    *,
    max_gamma: int | None = None,
) -> dict[str, Any]:
    """Stationary cost per output token under constant conditional acceptance.

    The shortest minimizer wins ties. No finite-horizon or distributional
    correctness claim follows from this scalar cost model.
    """
    if max_gamma is not None and (type(max_gamma) is not int or max_gamma < 0):
        raise ValueError("max_gamma must be a non-negative integer")
    if any(isinstance(v, bool) or not isinstance(v, (int, float, Fraction)) for v in (alpha, t_v0, t_d, c_v)):
        raise ValueError("Acceptance and latency parameters must be numbers")
    a = _to_fraction(alpha)
    tv0 = _to_fraction(t_v0)
    td = _to_fraction(t_d)
    cv = _to_fraction(c_v)
    if not (0 <= a < 1):
        raise ValueError("alpha must lie in [0, 1)")
    if tv0 <= 0 or td <= 0 or cv < 0:
        raise ValueError("t_v0 > 0, t_d > 0, c_v >= 0 required")
    step = td + cv

    # Adjacent comparison of (V+g*step)/sum(alpha**i). The first
    # non-improving increment is globally decisive in this model.
    gamma_star = 0
    output = Fraction(1)
    next_mass = a
    truncated = False
    while step * output < (tv0 + step * gamma_star) * next_mass:
        if gamma_star == max_gamma:
            truncated = True
            break
        gamma_star += 1
        output += next_mass
        next_mass *= a
    opt_lat = (tv0 + step * gamma_star) / output
    return {
        "impossible": a * tv0 <= step,
        "gamma_star": gamma_star,
        "max_gamma": max_gamma,
        "search_truncated": truncated,
        "expected_output_tokens": output,
        "scope": "steady_state_conditional_acceptance_linear_cost",
        "autoregressive_latency": tv0,
        "optimal_expected_latency": opt_lat,
        "optimal_speedup": tv0 / opt_lat,
        "universal_speedup_ceiling": Fraction(1, 1) / (Fraction(1, 1) - a),
        "universal_latency_floor": (Fraction(1, 1) - a) * tv0,
    }


def chunked_prefill_makespan_bound(
    prompt_tokens: int,
    chunk_max: int,
    t_w: float,
    t_tok: float,
    t_dec_min: float = 0.0,
) -> dict[str, Any]:
    """Exact chunked-prefill makespan, chunking tax, and interleaved TTFT floor (`chunked_prefill_makespan_lower_bound`)."""
    if prompt_tokens <= 0 or chunk_max <= 0 or t_w < 0 or t_tok < 0 or t_dec_min < 0:
        raise ValueError("invalid chunked prefill parameters")
    k_min = ceil_div(prompt_tokens, chunk_max)
    unchunked = t_w + prompt_tokens * t_tok
    chunked_prefill = k_min * t_w + prompt_tokens * t_tok
    chunk_tax = (k_min - 1) * t_w
    return {
        "min_chunks": k_min,
        "unchunked_prefill_floor": unchunked,
        "chunked_prefill_floor": chunked_prefill,
        "chunk_weight_launch_tax": chunk_tax,
        "interleaved_ttft_floor": chunked_prefill + (k_min - 1) * t_dec_min,
        "lift_vs_unchunked": chunked_prefill / unchunked if unchunked > 0 else 1.0,
    }


def pd_disagg_throughput_bounds(
    n_gpus: int,
    r_p: float,
    r_d: float,
    r_kv: float = math.inf,
) -> dict[str, Any]:
    """Exact PD-disaggregation fleet throughput ceiling & integer optimal rank split (`pd_disagg_integer_crossing_optimal`)."""
    if n_gpus < 2 or r_p <= 0 or r_d <= 0 or r_kv <= 0:
        raise ValueError("n_gpus >= 2 and positive rates required")
    harmonic_ceiling = n_gpus * r_p * r_d / (r_p + r_d)
    kv_bisection_ceiling = (n_gpus / 2.0) * r_kv
    continuous_ceiling = min(harmonic_ceiling, kv_bisection_ceiling)

    def rate(np: int) -> float:
        nd = n_gpus - np
        return min(np * r_p, nd * r_d, min(np, nd) * r_kv)

    k0 = max(1, min(n_gpus - 1, int((n_gpus * r_d) // (r_p + r_d))))
    crossing_cands = sorted({k for k in (k0 - 1, k0, k0 + 1) if 1 <= k <= n_gpus - 1})
    best_crossing_np = max(crossing_cands, key=lambda k: min(k * r_p, (n_gpus - k) * r_d))
    best_all_np = max(range(1, n_gpus), key=rate)
    return {
        "harmonic_ceiling": harmonic_ceiling,
        "kv_bisection_ceiling": kv_bisection_ceiling,
        "continuous_ceiling": continuous_ceiling,
        "optimal_np_no_kv": best_crossing_np,
        "optimal_throughput_no_kv": min(best_crossing_np * r_p, (n_gpus - best_crossing_np) * r_d),
        "optimal_np": best_all_np,
        "optimal_nd": n_gpus - best_all_np,
        "optimal_throughput": rate(best_all_np),
    }


def higham_acc_factor_exact(u: Fraction | int | float, depth: int) -> Fraction:
    """Exact rational `(1 + u)^depth - 1` matching Lean `accFactor`."""
    uf = _to_fraction(u)
    if uf < 0 or depth < 0:
        raise ValueError("u and depth must be non-negative")
    return (Fraction(1, 1) + uf) ** depth - Fraction(1, 1)


def higham_acc_factor_float(u: float, depth: int) -> float:
    """Overflow-safe `(1 + u)^depth - 1 = expm1(depth * log1p(u))`."""
    if u < 0 or depth < 0:
        raise ValueError("u and depth must be non-negative")
    if depth == 0 or u == 0.0:
        return 0.0
    x = depth * math.log1p(u)
    return math.inf if x > 709.0 else math.expm1(x)


def higham_tree_roundoff_bound(
    n: int,
    u: Fraction | int | float,
    *,
    block_size: int | None = None,
    exact_large: bool = False,
) -> dict[str, Any]:
    """Compare sequential vs balanced binary tree vs blocked summation Higham factors (`higham_tree_roundoff_bound`)."""
    uf = _to_fraction(u)
    if n < 1 or uf < 0:
        raise ValueError("n >= 1 and u >= 0 required")
    d_seq = n - 1
    d_tree = ceil_log2(n)
    d_blk = (
        (block_size - 1) + ceil_log2(ceil_div(n, block_size))
        if block_size is not None and block_size >= 1
        else None
    )
    u_f = float(uf)
    f_tree_exact = higham_acc_factor_exact(uf, d_tree)
    f_seq_exact = higham_acc_factor_exact(uf, d_seq) if (exact_large or d_seq <= 512) else None
    f_seq_float = float(f_seq_exact) if f_seq_exact is not None else higham_acc_factor_float(u_f, d_seq)
    f_tree_float = float(f_tree_exact)
    f_blk_float = (
        float(higham_acc_factor_exact(uf, d_blk))
        if (d_blk is not None and (exact_large or d_blk <= 512))
        else (higham_acc_factor_float(u_f, d_blk) if d_blk is not None else None)
    )
    gamma_tree = (d_tree * uf) / (Fraction(1, 1) - d_tree * uf) if d_tree * uf < 1 else None
    return {
        "n": n,
        "depth_seq": d_seq,
        "depth_tree": d_tree,
        "depth_blocked": d_blk,
        "factor_seq_exact": f_seq_exact,
        "factor_tree_exact": f_tree_exact,
        "factor_seq": f_seq_float,
        "factor_tree": f_tree_float,
        "factor_blocked": f_blk_float,
        "gamma_tree_exact": gamma_tree,
        "tree_tightening_vs_seq": (f_seq_float / f_tree_float) if f_tree_float > 0 else 1.0,
        "blocked_tightening_vs_seq": (
            (f_seq_float / f_blk_float) if (f_blk_float is not None and f_blk_float > 0) else None
        ),
    }


def quantization_err_floor(p: int) -> Fraction:
    """Exact midpoint quantization relative-error lower bound `1 / (2^(p+1) + 1)`."""
    if p < 0:
        raise ValueError("mantissa bits p must be non-negative")
    return Fraction(1, (1 << (p + 1)) + 1)


def precision_bandwidth_pareto_floor(
    eps: Fraction | int | float,
    n_elements: int,
    *,
    header_bits: int = 6,
) -> dict[str, Any]:
    """Exact minimum precision `p*(eps)`, bit-width `b*(eps)`, and HBM traffic floor (`unavoidable_hbm_traffic_floor`)."""
    eps_f = _to_fraction(eps)
    if eps_f <= 0 or n_elements < 0 or header_bits < 0:
        raise ValueError("eps > 0 and non-negative n_elements/header_bits required")
    p = 0
    while quantization_err_floor(p) > eps_f:
        p += 1
    b_star = header_bits + p
    return {
        "eps": eps_f,
        "p_star": p,
        "header_bits": header_bits,
        "b_star_bits": b_star,
        "achieved_err_floor": quantization_err_floor(p),
        "min_hbm_bits": n_elements * b_star,
        "min_hbm_bytes": Fraction(n_elements * b_star, 8),
    }


def mixed_precision_lagrangian_floor(
    layer_options: Sequence[Sequence[tuple[Fraction, Fraction]]],
    eps: Fraction,
    lam: Fraction,
) -> Fraction:
    """Exact Lagrangian lower bound `sum_i min_r (lat + lam * err) - lam * eps`."""
    if lam < 0:
        raise ValueError("multiplier lam must be non-negative")
    return sum(min(lat + lam * err for lat, err in opts) for opts in layer_options) - lam * eps


def launch_hidden_dag_bounds(
    durations: Sequence[float],
    alpha_launch: float,
    *,
    crit_path: float | None = None,
    work_floor: float = 0.0,
    mem_floor: float = 0.0,
    serial_chain: bool = True,
    alpha_graph: float | None = None,
    alpha_hw: float = 0.0,
    num_graphs: int = 1,
) -> dict[str, Any]:
    """Exact operational host-queue + DAG critical-path + CUDA-Graph makespan floors (`launch_hidden_multistream_makespan_bound`)."""
    k = len(durations)
    if k == 0:
        return {"eager_floor": max(work_floor, mem_floor), "graph_floor": max(work_floor, mem_floor)}
    if alpha_launch < 0 or any(d < 0 for d in durations):
        raise ValueError("non-negative launch latency and kernel durations required")
    min_dur = min(durations)
    sum_dur = sum(durations)
    cp = sum_dur if crit_path is None else crit_path

    host_tail_floor = k * alpha_launch + min_dur
    cp_plus_launch = cp + alpha_launch
    if serial_chain:
        suffix_sums = [0.0] * k
        acc = 0.0
        for j in range(k - 1, -1, -1):
            acc += durations[j]
            suffix_sums[j] = acc
        chain_floor = max((j + 1) * alpha_launch + suffix_sums[j] for j in range(k))
        overlappable = (sum_dur + k * alpha_launch) - chain_floor
    else:
        overlappable = 0.0
        chain_floor = 0.0
    eager_floor = max(work_floor, mem_floor, cp_plus_launch, host_tail_floor, chain_floor)

    a_g = alpha_launch if alpha_graph is None else alpha_graph
    g = max(1, min(k, num_graphs))
    graph_cp_floor = cp + a_g
    if g == 1:
        graph_queue_floor = a_g + (k - 1) * alpha_hw + min_dur
        if serial_chain:
            suffix_sums = [0.0] * k
            acc = 0.0
            for j in range(k - 1, -1, -1):
                acc += durations[j]
                suffix_sums[j] = acc
            graph_chain_floor = max(a_g + j * alpha_hw + suffix_sums[j] for j in range(k))
        else:
            graph_chain_floor = 0.0
    else:
        graph_queue_floor = g * a_g + min_dur
        graph_chain_floor = (a_g + sum_dur) if serial_chain else 0.0
    graph_floor = max(work_floor, mem_floor, graph_cp_floor, graph_queue_floor, graph_chain_floor)
    return {
        "k_launches": k,
        "naive_canonical_launch_floor": k * alpha_launch,
        "host_queue_plus_tail_floor": host_tail_floor,
        "crit_path_plus_launch_floor": cp_plus_launch,
        "serial_chain_exact_floor": chain_floor,
        "overlappable_launch_time": overlappable,
        "eager_floor": eager_floor,
        "graph_floor": graph_floor,
        "max_cuda_graph_speedup": eager_floor / graph_floor if graph_floor > 0 else 1.0,
    }


from .irregular_bounds import (  # noqa: E402
    CustomKernelWorkloadContract,
    atomic_contention_bounds,
    block_sparse_attention_bounds,
    compare_ref_vs_kernel_contracts,
    contract_workload_revision,
    dcnv4_gather_and_atomic_bounds,
    irregular_gather_io_bound,
)
