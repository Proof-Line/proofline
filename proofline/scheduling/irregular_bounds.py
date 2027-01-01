"""Stdlib-only exact lower bounds for irregular gather, atomic contention, and skewed block-sparse kernels.

Zero external dependencies (pure Python stdlib only: `math`, `fractions`, `dataclasses`,
`hashlib`, `json`, `collections.abc`, `typing`). All structural inequalities match the
machine-checked Lean 4 formalization in `proofs/IrregularSparseAtomicBounds.lean`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

__all__ = [
    "irregular_gather_io_bound",
    "atomic_contention_bounds",
    "dcnv4_gather_and_atomic_bounds",
    "block_sparse_attention_bounds",
    "CustomKernelWorkloadContract",
    "contract_workload_revision",
    "compare_ref_vs_kernel_contracts",
]

SourceKind = Literal["pytorch_ref", "triton_kernel", "cuda_kernel"]
_VALID_SOURCE_KINDS: frozenset[str] = frozenset(
    {"pytorch_ref", "triton_kernel", "cuda_kernel"}
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if not _is_strict_int(value):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return int(value)


def _to_fraction(value: Fraction | int | float, name: str = "value") -> Fraction:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be numeric, got bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}")
        return Fraction(str(value))
    raise TypeError(f"{name} must be int, float, or Fraction, got {type(value).__name__}")


def _ceil_div(n: int, d: int) -> int:
    if d <= 0:
        raise ValueError(f"denominator must be positive, got {d}")
    if n <= 0:
        return 0
    return (n + d - 1) // d


def _fraction_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def _positive_ratio(a: int, b: int) -> Fraction | None:
    if a == 0 and b == 0:
        return Fraction(1, 1)
    if a == 0 or b == 0:
        return None
    return Fraction(max(a, b), min(a, b))


def irregular_gather_io_bound(
    n_elements: int,
    elem_bytes: int,
    *,
    sector_bytes: int = 32,
    warp_size: int = 32,
    elems_per_thread: int = 1,
    unique_sectors_per_warp: int | Fraction | float,
    hbm_bw_gbs: float | Fraction | None = None,
    l2_bw_gbs: float | Fraction | None = None,
    working_set_bytes: int | None = None,
    l2_bytes: int | None = None,
) -> dict[str, Any]:
    """Exact cache-line / sector amplification lower bound for 2D / irregular gathers.

    Lean 4 certificates (`proofs/IrregularSparseAtomicBounds.lean`):
      - `gather_sector_amp_ge_ideal`
      - `gather_effective_clamp_ge_ideal`
      - `gather_sector_amp_strict_mono`

    Bandwidth units are SI GB/s (`1 GB/s = 10^9 B/s = 10^3 B/us`).
    """
    n_el = _require_int("n_elements", n_elements, min_value=0)
    eb = _require_int("elem_bytes", elem_bytes, min_value=1)
    sb = _require_int("sector_bytes", sector_bytes, min_value=1)
    wsz = _require_int("warp_size", warp_size, min_value=1)
    ept = _require_int("elems_per_thread", elems_per_thread, min_value=1)

    raw_sec = _to_fraction(unique_sectors_per_warp, "unique_sectors_per_warp")
    if raw_sec < 0:
        raise ValueError(f"unique_sectors_per_warp must be >= 0, got {unique_sectors_per_warp}")

    hbm_bw: Fraction | None = None
    if hbm_bw_gbs is not None:
        hbm_bw = _to_fraction(hbm_bw_gbs, "hbm_bw_gbs")
        if hbm_bw <= 0:
            raise ValueError(f"hbm_bw_gbs must be positive, got {hbm_bw_gbs}")

    l2_bw: Fraction | None = None
    if l2_bw_gbs is not None:
        l2_bw = _to_fraction(l2_bw_gbs, "l2_bw_gbs")
        if l2_bw <= 0:
            raise ValueError(f"l2_bw_gbs must be positive, got {l2_bw_gbs}")

    ws_bytes: int | None = None
    if working_set_bytes is not None:
        ws_bytes = _require_int("working_set_bytes", working_set_bytes, min_value=0)
    l2_cap: int | None = None
    if l2_bytes is not None:
        l2_cap = _require_int("l2_bytes", l2_bytes, min_value=0)

    lanes_per_warp = wsz * ept
    n_warps = _ceil_div(n_el, lanes_per_warp)
    ideal_bytes = n_el * eb
    min_ideal_sectors = _ceil_div(lanes_per_warp * eb, sb)

    min_ideal_sec_frac = Fraction(min_ideal_sectors, 1)
    sectors_clamped = raw_sec < min_ideal_sec_frac
    eff_sec = max(raw_sec, min_ideal_sec_frac)

    sector_amp_exact = Fraction(n_warps, 1) * eff_sec * sb
    sector_amp_bytes = (
        int(sector_amp_exact)
        if sector_amp_exact.denominator == 1
        else math.ceil(sector_amp_exact)
    )
    amp_factor = (
        sector_amp_exact / Fraction(ideal_bytes, 1)
        if ideal_bytes > 0
        else Fraction(1, 1)
    )

    l2_traffic_exact = sector_amp_exact
    if ws_bytes is not None and l2_cap is not None:
        ws_frac = Fraction(ws_bytes, 1)
        compulsory_hbm = min(ws_frac, sector_amp_exact)
        if ws_bytes > l2_cap and ws_bytes > 0:
            hbm_miss_frac = Fraction(ws_bytes - l2_cap, ws_bytes)
            hbm_traffic_exact = max(compulsory_hbm, sector_amp_exact * hbm_miss_frac)
        else:
            hbm_miss_frac = Fraction(0, 1)
            hbm_traffic_exact = compulsory_hbm
    else:
        hbm_miss_frac = Fraction(1, 1)
        hbm_traffic_exact = sector_amp_exact

    ideal_hbm_us_exact: Fraction | None = None
    hbm_us_exact: Fraction | None = None
    if hbm_bw is not None:
        bytes_per_us = hbm_bw * 1_000
        ideal_hbm_us_exact = Fraction(ideal_bytes, 1) / bytes_per_us
        hbm_us_exact = hbm_traffic_exact / bytes_per_us

    l2_us_exact: Fraction | None = None
    if l2_bw is not None:
        l2_us_exact = l2_traffic_exact / (l2_bw * 1_000)

    tier_floors = [t for t in (hbm_us_exact, l2_us_exact) if t is not None]
    io_floor_us_exact = max(tier_floors) if tier_floors else None

    return {
        "n_elements": n_el,
        "elem_bytes": eb,
        "sector_bytes": sb,
        "warp_size": wsz,
        "elems_per_thread": ept,
        "lanes_per_warp": lanes_per_warp,
        "n_warps": n_warps,
        "ideal_bytes": ideal_bytes,
        "min_ideal_sectors_per_warp": min_ideal_sectors,
        "raw_unique_sectors_per_warp": raw_sec,
        "effective_sectors_per_warp": eff_sec,
        "sectors_clamped": sectors_clamped,
        "sector_amplified_bytes_exact": sector_amp_exact,
        "sector_amplified_bytes": sector_amp_bytes,
        "amplification_factor": amp_factor,
        "amplification_factor_float": float(amp_factor),
        "hbm_miss_fraction": hbm_miss_frac,
        "hbm_traffic_bytes_exact": hbm_traffic_exact,
        "l2_traffic_bytes_exact": l2_traffic_exact,
        "ideal_hbm_time_us_exact": ideal_hbm_us_exact,
        "ideal_hbm_time_us": float(ideal_hbm_us_exact) if ideal_hbm_us_exact is not None else None,
        "hbm_time_us_exact": hbm_us_exact,
        "hbm_time_us": float(hbm_us_exact) if hbm_us_exact is not None else None,
        "l2_time_us_exact": l2_us_exact,
        "l2_time_us": float(l2_us_exact) if l2_us_exact is not None else None,
        "io_floor_us_exact": io_floor_us_exact,
        "io_floor_us": float(io_floor_us_exact) if io_floor_us_exact is not None else None,
    }


def atomic_contention_bounds(
    collision_counts: Sequence[int] | None = None,
    *,
    total_atomics: int | None = None,
    max_bin_collisions: int | None = None,
    atomic_latency_ns: float | Fraction | int,
    global_atomic_rate_gops: float | Fraction | int | None = None,
    local_reduction_factor: int = 1,
) -> dict[str, Any]:
    """Exact backward `col2im` / `atomicAdd` hotspot serialization lower bounds.

    Lean 4 certificates (`proofs/IrregularSparseAtomicBounds.lean`):
      - `atomic_hotspot_ge_serial`
      - `atomic_hotspot_ge_global`
      - `atomic_hotspot_strict_dominance`
      - `local_reduction_monotone`
      - `local_reduction_speedup_le_factor`

    `global_atomic_rate_gops` is in G-atomics/s (`10^9` atomics/s = `1` atomic/ns).
    """
    r = _require_int("local_reduction_factor", local_reduction_factor, min_value=1)
    lat_ns = _to_fraction(atomic_latency_ns, "atomic_latency_ns")
    if lat_ns < 0:
        raise ValueError(f"atomic_latency_ns must be non-negative, got {atomic_latency_ns}")

    rate_gops: Fraction | None = None
    if global_atomic_rate_gops is not None:
        rate_gops = _to_fraction(global_atomic_rate_gops, "global_atomic_rate_gops")
        if rate_gops <= 0:
            raise ValueError(
                f"global_atomic_rate_gops must be positive, got {global_atomic_rate_gops}"
            )

    counts_list: list[int] | None = None
    if collision_counts is not None:
        counts_list = [
            _require_int(f"collision_counts[{i}]", c, min_value=0)
            for i, c in enumerate(collision_counts)
        ]
        tot = sum(counts_list)
        mx = max(counts_list, default=0)
        if total_atomics is not None:
            tot_arg = _require_int("total_atomics", total_atomics, min_value=0)
            if tot_arg != tot:
                raise ValueError(
                    f"total_atomics={tot_arg} disagrees with sum(collision_counts)={tot}"
                )
        if max_bin_collisions is not None:
            mx_arg = _require_int("max_bin_collisions", max_bin_collisions, min_value=0)
            if mx_arg != mx:
                raise ValueError(
                    f"max_bin_collisions={mx_arg} disagrees with max(collision_counts)={mx}"
                )
    else:
        if total_atomics is None or max_bin_collisions is None:
            raise ValueError(
                "provide either collision_counts or both total_atomics and max_bin_collisions"
            )
        tot = _require_int("total_atomics", total_atomics, min_value=0)
        mx = _require_int("max_bin_collisions", max_bin_collisions, min_value=0)
        if mx > tot:
            raise ValueError(
                f"max_bin_collisions ({mx}) cannot exceed total_atomics ({tot})"
            )
        if tot > 0 and mx == 0:
            raise ValueError("max_bin_collisions must be >= 1 when total_atomics > 0")

    serial_hotspot_ns = Fraction(mx, 1) * lat_ns
    global_throughput_ns = (
        Fraction(tot, 1) / rate_gops if rate_gops is not None else Fraction(0, 1)
    )
    atomic_floor_ns = max(serial_hotspot_ns, global_throughput_ns)
    atomic_floor_us_exact = atomic_floor_ns / 1_000

    if atomic_floor_ns == 0:
        bottleneck = "none"
    elif serial_hotspot_ns > global_throughput_ns:
        bottleneck = "serial_hotspot"
    elif global_throughput_ns > serial_hotspot_ns:
        bottleneck = "global_throughput"
    else:
        bottleneck = "tied"

    reduced_max_collisions = _ceil_div(mx, r)
    reduced_serial_hotspot_ns = Fraction(reduced_max_collisions, 1) * lat_ns
    if counts_list is not None:
        reduced_total_atomics_lb = sum(_ceil_div(c, r) for c in counts_list)
    else:
        reduced_total_atomics_lb = _ceil_div(tot, r)
    reduced_global_throughput_ns = (
        Fraction(reduced_total_atomics_lb, 1) / rate_gops
        if rate_gops is not None
        else Fraction(0, 1)
    )
    reduced_atomic_floor_ns = max(
        reduced_serial_hotspot_ns, reduced_global_throughput_ns
    )
    reduced_atomic_floor_us_exact = reduced_atomic_floor_ns / 1_000
    speedup_ub = (
        atomic_floor_ns / reduced_atomic_floor_ns
        if reduced_atomic_floor_ns > 0
        else Fraction(1, 1)
    )

    num_bins = len(counts_list) if counts_list is not None else None
    mean_collisions = (
        Fraction(tot, num_bins)
        if (num_bins is not None and num_bins > 0)
        else None
    )
    hotspot_to_mean = (
        Fraction(mx, 1) / mean_collisions
        if (mean_collisions is not None and mean_collisions > 0)
        else None
    )

    return {
        "total_atomics": tot,
        "max_bin_collisions": mx,
        "num_bins": num_bins,
        "mean_collisions_per_bin": mean_collisions,
        "hotspot_to_mean_ratio": hotspot_to_mean,
        "atomic_latency_ns": lat_ns,
        "global_atomic_rate_gops": rate_gops,
        "local_reduction_factor": r,
        "serial_hotspot_ns": serial_hotspot_ns,
        "global_throughput_ns": global_throughput_ns,
        "atomic_floor_ns": atomic_floor_ns,
        "atomic_floor_us_exact": atomic_floor_us_exact,
        "atomic_floor_us": float(atomic_floor_us_exact),
        "bottleneck": bottleneck,
        "reduced_max_bin_collisions": reduced_max_collisions,
        "reduced_total_atomics_lb": reduced_total_atomics_lb,
        "reduced_serial_hotspot_ns": reduced_serial_hotspot_ns,
        "reduced_global_throughput_ns": reduced_global_throughput_ns,
        "reduced_atomic_floor_ns": reduced_atomic_floor_ns,
        "reduced_atomic_floor_us_exact": reduced_atomic_floor_us_exact,
        "reduced_atomic_floor_us": float(reduced_atomic_floor_us_exact),
        "local_reduction_speedup_upper_bound": speedup_ub,
        "local_reduction_speedup_upper_bound_float": float(speedup_ub),
        "atomic_order_nondeterministic": mx > 1,
    }


def dcnv4_gather_and_atomic_bounds(
    batch: int,
    height: int,
    width: int,
    channels: int,
    kernel_points: int,
    *,
    elem_bytes: int = 2,
    unique_sectors_per_warp_fwd: int | Fraction | float,
    max_bin_collisions_bwd: int,
    hbm_bw_gbs: float | Fraction,
    peak_flops_tflops: float | Fraction,
    atomic_latency_ns: float | Fraction = 12.0,
    global_atomic_rate_gops: float | Fraction | None = None,
    warp_size: int = 32,
    sector_bytes: int = 32,
    elems_per_thread: int = 1,
    local_reduction_factor_bwd: int = 1,
    groups: int = 0,
    l2_bytes: int | None = None,
    l2_bw_gbs: float | Fraction | None = None,
) -> dict[str, Any]:
    """Combined forward irregular-gather and backward `col2im` atomic bounds for DCNv4.

    Forward per `(b, h, w, c, k)` point performs 4-tap bilinear interpolation (4 muls + 3 adds = 7)
    plus weighted accumulation (1 mul + 1 add = 2) = `9` FLOPs (plus optional `10 * groups`
    coordinate/weight FLOPs per spatial sample matching `work_models.json` `"deform"`), and gathers
    4 bilinear neighbor elements.

    Separates two cache-hierarchy tiers so L2-resident feature maps are never falsely billed
    as unconditional cold HBM traffic:
      - Tier 1 (`fwd_unconditional_floor_us`): `max(fwd_compute_floor_us, fwd_compulsory_hbm_floor_us)`
        using only compulsory cold HBM traffic (`input + output + offset_mask`), sound for ANY cache.
      - Tier 2 (`fwd_tiered_io_floor_us` when `l2_bytes` is provided): L2-aware HBM spill traffic
        plus L2 sector-amplified gather traffic (when `l2_bw_gbs` is provided).
      - `fwd_cold_nocache_io_floor_us`: explicit streaming/no-cache sector ceiling (never claimed as
        an unconditional HBM lower bound).
    """
    b = _require_int("batch", batch, min_value=1)
    h = _require_int("height", height, min_value=1)
    w = _require_int("width", width, min_value=1)
    c = _require_int("channels", channels, min_value=1)
    k = _require_int("kernel_points", kernel_points, min_value=1)
    eb = _require_int("elem_bytes", elem_bytes, min_value=1)
    g = _require_int("groups", groups, min_value=0)

    hbm_bw = _to_fraction(hbm_bw_gbs, "hbm_bw_gbs")
    peak_tf = _to_fraction(peak_flops_tflops, "peak_flops_tflops")
    if hbm_bw <= 0:
        raise ValueError(f"hbm_bw_gbs must be positive, got {hbm_bw_gbs}")
    if peak_tf <= 0:
        raise ValueError(f"peak_flops_tflops must be positive, got {peak_flops_tflops}")

    n_spatial_samples = b * h * w * k
    n_out_elems = b * h * w * c
    n_point_channel_samples = n_out_elems * k

    fwd_effective_flops = n_spatial_samples * (9 * c + 10 * g)
    bwd_effective_flops = 2 * fwd_effective_flops
    total_effective_flops = fwd_effective_flops + bwd_effective_flops

    fwd_input_bytes = n_out_elems * eb
    fwd_output_write_bytes = n_out_elems * eb
    fwd_offset_mask_bytes = n_spatial_samples * 3 * g * eb
    fwd_compulsory_hbm_bytes = (
        fwd_input_bytes + fwd_output_write_bytes + fwd_offset_mask_bytes
    )

    fwd_gather_elements = 4 * n_point_channel_samples
    fwd_gather = irregular_gather_io_bound(
        fwd_gather_elements,
        eb,
        sector_bytes=sector_bytes,
        warp_size=warp_size,
        elems_per_thread=elems_per_thread,
        unique_sectors_per_warp=unique_sectors_per_warp_fwd,
        hbm_bw_gbs=hbm_bw,
        l2_bw_gbs=l2_bw_gbs,
        working_set_bytes=fwd_input_bytes,
        l2_bytes=l2_bytes,
    )
    fwd_extra_compulsory_bytes = fwd_output_write_bytes + fwd_offset_mask_bytes
    fwd_ideal_io_bytes = fwd_gather["ideal_bytes"] + fwd_extra_compulsory_bytes
    fwd_cold_nocache_io_bytes_exact = (
        fwd_gather["sector_amplified_bytes_exact"]
        + Fraction(fwd_extra_compulsory_bytes, 1)
    )
    fwd_sector_amplified_io_bytes = (
        fwd_gather["sector_amplified_bytes"] + fwd_extra_compulsory_bytes
    )

    flops_per_us = peak_tf * 1_000_000
    bytes_per_us = hbm_bw * 1_000

    fwd_compute_floor_us_exact = Fraction(fwd_effective_flops, 1) / flops_per_us
    fwd_compulsory_hbm_floor_us_exact = (
        Fraction(fwd_compulsory_hbm_bytes, 1) / bytes_per_us
    )
    fwd_unconditional_floor_us_exact = max(
        fwd_compute_floor_us_exact, fwd_compulsory_hbm_floor_us_exact
    )

    fwd_ideal_io_floor_us_exact = Fraction(fwd_ideal_io_bytes, 1) / bytes_per_us
    fwd_cold_nocache_io_floor_us_exact = fwd_cold_nocache_io_bytes_exact / bytes_per_us

    fwd_tiered_hbm_bytes_exact: Fraction | None
    fwd_tiered_hbm_floor_us_exact: Fraction | None
    fwd_tiered_l2_floor_us_exact: Fraction | None
    fwd_tiered_io_floor_us_exact: Fraction | None
    if l2_bytes is not None:
        fwd_tiered_hbm_bytes_exact = (
            fwd_gather["hbm_traffic_bytes_exact"]
            + Fraction(fwd_extra_compulsory_bytes, 1)
        )
        fwd_tiered_hbm_floor_us_exact = fwd_tiered_hbm_bytes_exact / bytes_per_us
        fwd_tiered_l2_floor_us_exact = fwd_gather["l2_time_us_exact"]
        fwd_tiered_io_floor_us_exact = (
            max(fwd_tiered_hbm_floor_us_exact, fwd_tiered_l2_floor_us_exact)
            if fwd_tiered_l2_floor_us_exact is not None
            else fwd_tiered_hbm_floor_us_exact
        )
        fwd_io_floor_us_exact = fwd_tiered_io_floor_us_exact
        fwd_floor_us_exact = max(
            fwd_compute_floor_us_exact, fwd_tiered_io_floor_us_exact
        )
    else:
        fwd_tiered_hbm_bytes_exact = None
        fwd_tiered_hbm_floor_us_exact = None
        fwd_tiered_l2_floor_us_exact = fwd_gather["l2_time_us_exact"]
        fwd_tiered_io_floor_us_exact = None
        fwd_io_floor_us_exact = fwd_compulsory_hbm_floor_us_exact
        fwd_floor_us_exact = fwd_unconditional_floor_us_exact

    bwd_total_atomics = 4 * n_point_channel_samples
    bwd_atomic = atomic_contention_bounds(
        total_atomics=bwd_total_atomics,
        max_bin_collisions=max_bin_collisions_bwd,
        atomic_latency_ns=atomic_latency_ns,
        global_atomic_rate_gops=global_atomic_rate_gops,
        local_reduction_factor=local_reduction_factor_bwd,
    )
    bwd_compulsory_io_bytes = 3 * n_out_elems * eb
    bwd_compute_floor_us_exact = Fraction(bwd_effective_flops, 1) / flops_per_us
    bwd_compulsory_io_floor_us_exact = Fraction(bwd_compulsory_io_bytes, 1) / bytes_per_us
    bwd_atomic_floor_us_exact = bwd_atomic["atomic_floor_us_exact"]
    bwd_floor_us_exact = max(
        bwd_compute_floor_us_exact,
        bwd_compulsory_io_floor_us_exact,
        bwd_atomic_floor_us_exact,
    )

    combined_floor_us_exact = fwd_floor_us_exact + bwd_floor_us_exact

    return {
        "shape": {
            "batch": b,
            "height": h,
            "width": w,
            "channels": c,
            "kernel_points": k,
            "elem_bytes": eb,
            "groups": g,
        },
        "fwd_effective_flops": fwd_effective_flops,
        "bwd_effective_flops": bwd_effective_flops,
        "total_effective_flops": total_effective_flops,
        "fwd_gather_elements": fwd_gather_elements,
        "fwd_input_bytes": fwd_input_bytes,
        "fwd_output_write_bytes": fwd_output_write_bytes,
        "fwd_offset_mask_bytes": fwd_offset_mask_bytes,
        "fwd_compulsory_hbm_bytes": fwd_compulsory_hbm_bytes,
        "fwd_ideal_gather_bytes": fwd_gather["ideal_bytes"],
        "fwd_sector_amplified_gather_bytes": fwd_gather["sector_amplified_bytes"],
        "fwd_ideal_io_bytes": fwd_ideal_io_bytes,
        "fwd_sector_amplified_io_bytes": fwd_sector_amplified_io_bytes,
        "fwd_gather_amplification": fwd_gather["amplification_factor"],
        "fwd_compute_floor_us_exact": fwd_compute_floor_us_exact,
        "fwd_compute_floor_us": float(fwd_compute_floor_us_exact),
        "fwd_compulsory_hbm_floor_us_exact": fwd_compulsory_hbm_floor_us_exact,
        "fwd_compulsory_hbm_floor_us": float(fwd_compulsory_hbm_floor_us_exact),
        "fwd_unconditional_floor_us_exact": fwd_unconditional_floor_us_exact,
        "fwd_unconditional_floor_us": float(fwd_unconditional_floor_us_exact),
        "fwd_tiered_hbm_bytes_exact": fwd_tiered_hbm_bytes_exact,
        "fwd_tiered_hbm_floor_us_exact": fwd_tiered_hbm_floor_us_exact,
        "fwd_tiered_hbm_floor_us": (
            float(fwd_tiered_hbm_floor_us_exact)
            if fwd_tiered_hbm_floor_us_exact is not None
            else None
        ),
        "fwd_tiered_l2_floor_us_exact": fwd_tiered_l2_floor_us_exact,
        "fwd_tiered_l2_floor_us": (
            float(fwd_tiered_l2_floor_us_exact)
            if fwd_tiered_l2_floor_us_exact is not None
            else None
        ),
        "fwd_tiered_io_floor_us_exact": fwd_tiered_io_floor_us_exact,
        "fwd_tiered_io_floor_us": (
            float(fwd_tiered_io_floor_us_exact)
            if fwd_tiered_io_floor_us_exact is not None
            else None
        ),
        "fwd_cold_nocache_io_floor_us_exact": fwd_cold_nocache_io_floor_us_exact,
        "fwd_cold_nocache_io_floor_us": float(fwd_cold_nocache_io_floor_us_exact),
        "fwd_ideal_io_floor_us_exact": fwd_ideal_io_floor_us_exact,
        "fwd_ideal_io_floor_us": float(fwd_ideal_io_floor_us_exact),
        "fwd_io_floor_us_exact": fwd_io_floor_us_exact,
        "fwd_io_floor_us": float(fwd_io_floor_us_exact),
        "fwd_floor_us_exact": fwd_floor_us_exact,
        "fwd_floor_us": float(fwd_floor_us_exact),
        "fwd_io_dominates_compute": fwd_io_floor_us_exact > fwd_compute_floor_us_exact,
        "bwd_total_atomics": bwd_total_atomics,
        "bwd_compulsory_io_bytes": bwd_compulsory_io_bytes,
        "bwd_compute_floor_us_exact": bwd_compute_floor_us_exact,
        "bwd_compute_floor_us": float(bwd_compute_floor_us_exact),
        "bwd_compulsory_io_floor_us_exact": bwd_compulsory_io_floor_us_exact,
        "bwd_compulsory_io_floor_us": float(bwd_compulsory_io_floor_us_exact),
        "bwd_atomic_floor_us_exact": bwd_atomic_floor_us_exact,
        "bwd_atomic_floor_us": float(bwd_atomic_floor_us_exact),
        "bwd_floor_us_exact": bwd_floor_us_exact,
        "bwd_floor_us": float(bwd_floor_us_exact),
        "bwd_atomic_hotspot_dominates": (
            bwd_atomic_floor_us_exact
            > max(bwd_compute_floor_us_exact, bwd_compulsory_io_floor_us_exact)
        ),
        "combined_floor_us_exact": combined_floor_us_exact,
        "combined_floor_us": float(combined_floor_us_exact),
        "fwd_gather": fwd_gather,
        "bwd_atomic": bwd_atomic,
    }


def _wave_quantized_cta_lb_exact(
    work_desc: Sequence[Fraction], num_sms: int
) -> Fraction:
    """Exact pigeonhole wave-quantized makespan lower bound on `num_sms` SMs.

    Given CTA tasks sorted in descending order `w_0 >= w_1 >= ... >= w_{n-1}` where
    each SM executes assigned tasks additively (no overlap of same-SM compute):
      - `max_single`: `w_0`
      - `avg`: `sum(w) / P`
      - For every `k >= 1` with `k * P < n`, at least one SM runs `>= k + 1` of the top
        `k * P + 1` tasks -> `makespan >= (k + 1) * w[k*P]` and
        `makespan >= sum(w[k*P - k : k*P + 1])`.
      - Two-wave minimax over `m in (P, min(n, 2*P)]` when `P <= 2048`.
    """
    n = len(work_desc)
    if n == 0:
        return Fraction(0, 1)
    p = num_sms
    best = max(work_desc[0], sum(work_desc, Fraction(0, 1)) / p)
    k = 1
    while k * p < n:
        hi = k * p
        lo = hi - k
        thresh = (k + 1) * work_desc[hi]
        suffix = sum(work_desc[lo : hi + 1], Fraction(0, 1))
        if thresh > best:
            best = thresh
        if suffix > best:
            best = suffix
        k += 1

    if n > p and p <= 2048:
        m_hi = min(n, 2 * p)
        for m in range(p + 1, m_hi + 1):
            triple = (
                work_desc[m - 3] + work_desc[m - 2] + work_desc[m - 1]
                if m >= 3
                else None
            )
            for i in range(0, m - p):
                pair = work_desc[2 * p - m + i] + work_desc[m - 1 - i]
                cand = pair if triple is None else min(triple, pair)
                if cand > best:
                    best = cand
    return best


def block_sparse_attention_bounds(
    *,
    batch: int,
    n_heads: int,
    seq_q: int,
    seq_k: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    active_blocks_per_q_block: Sequence[int],
    num_sms: int,
    peak_flops_tflops: float | Fraction,
    hbm_bw_gbs: float | Fraction,
    sram_bytes: int | None = None,
    elem_bytes: int = 2,
    c_q: int | None = None,
    c_kv: int | None = None,
    l2_bytes: int | None = None,
    l2_bw_gbs: float | Fraction | None = None,
) -> dict[str, Any]:
    """Exact sparse-work and skewed CTA makespan lower bounds for block-sparse attention.

    Rejects dense overcharging by counting only active `(block_m, block_n)` blocks and
    models both static Q-block CTA straggler / wave-quantization makespan and Split-KV /
    persistent work-stealing makespan lower bounds on `num_sms` SMs. Uses compulsory
    unique-tensor HBM traffic for unconditional HBM floors (or L2-tiered spill + L2 BW
    when `l2_bytes`/`l2_bw_gbs` are provided), while reporting Q-outer no-L2-reuse HBM
    traffic separately under `q_outer_nocache_io_floor_us`.

    Lean 4 certificates (`proofs/IrregularSparseAtomicBounds.lean`):
      - `sparse_work_le_dense`, `sparse_dense_ratio_exact`
      - `graham_makespan_ge_max`, `graham_makespan_ge_avg`, `graham_makespan_ge_static_lb`
      - `skewed_cta_strictly_beats_balanced_lb`, `skewed_cta_strictly_beats_uniform_lb`
      - `split_kv_reduces_straggler`, `split_kv_strictly_reduces_straggler`
    """
    b = _require_int("batch", batch, min_value=1)
    h = _require_int("n_heads", n_heads, min_value=1)
    sq = _require_int("seq_q", seq_q, min_value=1)
    sk = _require_int("seq_k", seq_k, min_value=1)
    d = _require_int("head_dim", head_dim, min_value=1)
    bm = _require_int("block_m", block_m, min_value=1)
    bn = _require_int("block_n", block_n, min_value=1)
    p = _require_int("num_sms", num_sms, min_value=1)
    eb = _require_int("elem_bytes", elem_bytes, min_value=1)

    peak_tf = _to_fraction(peak_flops_tflops, "peak_flops_tflops")
    hbm_bw = _to_fraction(hbm_bw_gbs, "hbm_bw_gbs")
    if peak_tf <= 0:
        raise ValueError(f"peak_flops_tflops must be positive, got {peak_flops_tflops}")
    if hbm_bw <= 0:
        raise ValueError(f"hbm_bw_gbs must be positive, got {hbm_bw_gbs}")

    sram_cap: int | None = None
    if sram_bytes is not None:
        sram_cap = _require_int("sram_bytes", sram_bytes, min_value=1)

    l2_cap: int | None = None
    if l2_bytes is not None:
        l2_cap = _require_int("l2_bytes", l2_bytes, min_value=0)

    l2_bw: Fraction | None = None
    if l2_bw_gbs is not None:
        l2_bw = _to_fraction(l2_bw_gbs, "l2_bw_gbs")
        if l2_bw <= 0:
            raise ValueError(f"l2_bw_gbs must be positive, got {l2_bw_gbs}")

    c_q_eff = 2 * d * eb if c_q is None else _require_int("c_q", c_q, min_value=1)
    c_kv_eff = 2 * d * eb if c_kv is None else _require_int("c_kv", c_kv, min_value=1)

    total_q_blocks_per_head = _ceil_div(sq, bm)
    total_kv_blocks_per_head = _ceil_div(sk, bn)
    total_q_blocks_all = b * h * total_q_blocks_per_head

    raw_counts = [
        _require_int(
            f"active_blocks_per_q_block[{i}]",
            k_i,
            min_value=0,
            max_value=total_kv_blocks_per_head,
        )
        for i, k_i in enumerate(active_blocks_per_q_block)
    ]

    if len(raw_counts) == total_q_blocks_per_head:
        per_head_pattern = True
        tile_counts = raw_counts * (b * h)
    elif len(raw_counts) == total_q_blocks_all:
        per_head_pattern = False
        tile_counts = raw_counts
    else:
        raise ValueError(
            "active_blocks_per_q_block length must equal total_q_blocks_per_head "
            f"({total_q_blocks_per_head}) or batch*n_heads*total_q_blocks_per_head "
            f"({total_q_blocks_all}), got {len(raw_counts)}"
        )

    active_blocks_total = sum(tile_counts)
    dense_blocks_total = total_q_blocks_all * total_kv_blocks_per_head
    density = Fraction(active_blocks_total, dense_blocks_total)
    dense_overestimate_ratio = (
        Fraction(dense_blocks_total, active_blocks_total)
        if active_blocks_total > 0
        else None
    )

    flops_per_block = 4 * bm * bn * d
    effective_flops = active_blocks_total * flops_per_block
    dense_flops = dense_blocks_total * flops_per_block

    f_dev_per_us = peak_tf * 1_000_000
    f_sm_per_us = f_dev_per_us / p
    b_dev_per_us = hbm_bw * 1_000

    # Per-Q-block CTA costs:
    # - t_comp_i uses 1-SM peak compute F_dev / P (hard physical per-SM ceiling).
    # - t_io_i uses full-device HBM bandwidth B_dev on Q-outer traffic (conservative 1-CTA floor).
    q_o_bytes = bm * c_q_eff
    kv_block_bytes = bn * c_kv_eff

    t_comp_list: list[Fraction] = []
    t_io_list: list[Fraction] = []
    w_list: list[Fraction] = []
    total_io_bytes_exact = Fraction(0, 1)

    for k_i in tile_counts:
        flops_i = k_i * flops_per_block
        t_comp_i = Fraction(flops_i, 1) / f_sm_per_us

        base_io_i = Fraction(q_o_bytes + k_i * kv_block_bytes, 1)
        if sram_cap is not None and k_i > 0:
            pebble_io_i = Fraction(bm * k_i * bn * c_q_eff * c_kv_eff, sram_cap)
            io_i = max(base_io_i, pebble_io_i)
        else:
            io_i = base_io_i
        total_io_bytes_exact += io_i
        t_io_i = io_i / b_dev_per_us

        t_comp_list.append(t_comp_i)
        t_io_list.append(t_io_i)
        w_list.append(max(t_comp_i, t_io_i))

    # Compulsory unique-tensor HBM traffic (sound for any cache hierarchy):
    # every Q/O row plus at least max_i(k_i) distinct KV blocks per head.
    compulsory_qo_bytes = b * h * sq * c_q_eff
    compulsory_kv_bytes = 0
    for head_idx in range(b * h):
        head_slice = tile_counts[
            head_idx * total_q_blocks_per_head : (head_idx + 1) * total_q_blocks_per_head
        ]
        max_k_head = max(head_slice, default=0)
        compulsory_kv_bytes += min(sk, max_k_head * bn) * c_kv_eff
    compulsory_hbm_bytes = compulsory_qo_bytes + compulsory_kv_bytes
    working_set_bytes = b * h * (sq * c_q_eff + sk * c_kv_eff)

    device_compute_floor_us_exact = Fraction(effective_flops, 1) / f_dev_per_us
    compulsory_hbm_io_floor_us_exact = Fraction(compulsory_hbm_bytes, 1) / b_dev_per_us
    q_outer_nocache_io_floor_us_exact = total_io_bytes_exact / b_dev_per_us

    tiered_hbm_io_floor_us_exact: Fraction | None
    tiered_l2_io_floor_us_exact: Fraction | None
    if l2_cap is not None:
        if working_set_bytes > l2_cap and working_set_bytes > 0:
            excess_frac = Fraction(working_set_bytes - l2_cap, working_set_bytes)
            tiered_hbm_bytes_exact = max(
                Fraction(compulsory_hbm_bytes, 1), total_io_bytes_exact * excess_frac
            )
        else:
            tiered_hbm_bytes_exact = Fraction(compulsory_hbm_bytes, 1)
        tiered_hbm_io_floor_us_exact = tiered_hbm_bytes_exact / b_dev_per_us
        tiered_l2_io_floor_us_exact = (
            total_io_bytes_exact / (l2_bw * 1_000) if l2_bw is not None else None
        )
        device_io_floor_us_exact = (
            max(tiered_hbm_io_floor_us_exact, tiered_l2_io_floor_us_exact)
            if tiered_l2_io_floor_us_exact is not None
            else tiered_hbm_io_floor_us_exact
        )
    else:
        tiered_hbm_io_floor_us_exact = None
        tiered_l2_io_floor_us_exact = (
            total_io_bytes_exact / (l2_bw * 1_000) if l2_bw is not None else None
        )
        device_io_floor_us_exact = compulsory_hbm_io_floor_us_exact

    avg_work_floor_us_exact = max(
        device_compute_floor_us_exact, device_io_floor_us_exact
    )
    straggler_floor_us_exact = max(w_list) if w_list else Fraction(0, 1)

    single_block_comp_us_exact = Fraction(flops_per_block, 1) / f_sm_per_us
    if active_blocks_total > 0:
        single_block_base_io = Fraction(q_o_bytes + kv_block_bytes, 1)
        if sram_cap is not None:
            single_block_pebble_io = Fraction(bm * bn * c_q_eff * c_kv_eff, sram_cap)
            single_block_io_bytes = max(single_block_base_io, single_block_pebble_io)
        else:
            single_block_io_bytes = single_block_base_io
        single_block_io_us_exact = single_block_io_bytes / b_dev_per_us
        single_block_floor_us_exact = max(
            single_block_comp_us_exact, single_block_io_us_exact
        )
        integer_block_avg_comp_us_exact = (
            Fraction(_ceil_div(active_blocks_total, p), 1) * single_block_comp_us_exact
        )
    else:
        single_block_floor_us_exact = Fraction(0, 1)
        integer_block_avg_comp_us_exact = Fraction(0, 1)

    t_comp_desc = sorted(t_comp_list, reverse=True)
    wave_quantized_compute_us_exact = _wave_quantized_cta_lb_exact(t_comp_desc, p)

    static_makespan_floor_us_exact = max(
        avg_work_floor_us_exact,
        straggler_floor_us_exact,
        wave_quantized_compute_us_exact,
        integer_block_avg_comp_us_exact,
    )

    split_kv_makespan_floor_us_exact = max(
        avg_work_floor_us_exact,
        integer_block_avg_comp_us_exact,
        single_block_floor_us_exact,
    )

    skew_penalty_ratio = (
        static_makespan_floor_us_exact / avg_work_floor_us_exact
        if avg_work_floor_us_exact > 0
        else Fraction(1, 1)
    )
    work_stealing_speedup_ub = (
        static_makespan_floor_us_exact / split_kv_makespan_floor_us_exact
        if split_kv_makespan_floor_us_exact > 0
        else Fraction(1, 1)
    )

    dense_compute_floor_us_exact = Fraction(dense_flops, 1) / f_dev_per_us
    dense_io_bytes_exact = Fraction(
        total_q_blocks_all * q_o_bytes + dense_blocks_total * kv_block_bytes, 1
    )
    dense_io_floor_us_exact = dense_io_bytes_exact / b_dev_per_us

    max_k = max(tile_counts, default=0)
    min_k = min(tile_counts, default=0)
    mean_k = Fraction(active_blocks_total, total_q_blocks_all)

    return {
        "total_q_blocks_per_head": total_q_blocks_per_head,
        "total_kv_blocks_per_head": total_kv_blocks_per_head,
        "total_q_blocks_all": total_q_blocks_all,
        "per_head_pattern": per_head_pattern,
        "active_blocks_total": active_blocks_total,
        "dense_blocks_total": dense_blocks_total,
        "density": density,
        "density_float": float(density),
        "dense_overestimate_ratio": dense_overestimate_ratio,
        "dense_overestimate_ratio_float": (
            float(dense_overestimate_ratio)
            if dense_overestimate_ratio is not None
            else None
        ),
        "effective_flops": effective_flops,
        "dense_flops": dense_flops,
        "compulsory_hbm_bytes": compulsory_hbm_bytes,
        "working_set_bytes": working_set_bytes,
        "total_io_bytes_exact": total_io_bytes_exact,
        "total_io_bytes": (
            int(total_io_bytes_exact)
            if total_io_bytes_exact.denominator == 1
            else math.ceil(total_io_bytes_exact)
        ),
        "max_active_blocks_per_q_block": max_k,
        "min_active_blocks_per_q_block": min_k,
        "mean_active_blocks_per_q_block": mean_k,
        "device_compute_floor_us_exact": device_compute_floor_us_exact,
        "device_compute_floor_us": float(device_compute_floor_us_exact),
        "compulsory_hbm_io_floor_us_exact": compulsory_hbm_io_floor_us_exact,
        "compulsory_hbm_io_floor_us": float(compulsory_hbm_io_floor_us_exact),
        "q_outer_nocache_io_floor_us_exact": q_outer_nocache_io_floor_us_exact,
        "q_outer_nocache_io_floor_us": float(q_outer_nocache_io_floor_us_exact),
        "tiered_hbm_io_floor_us_exact": tiered_hbm_io_floor_us_exact,
        "tiered_hbm_io_floor_us": (
            float(tiered_hbm_io_floor_us_exact)
            if tiered_hbm_io_floor_us_exact is not None
            else None
        ),
        "tiered_l2_io_floor_us_exact": tiered_l2_io_floor_us_exact,
        "tiered_l2_io_floor_us": (
            float(tiered_l2_io_floor_us_exact)
            if tiered_l2_io_floor_us_exact is not None
            else None
        ),
        "device_io_floor_us_exact": device_io_floor_us_exact,
        "device_io_floor_us": float(device_io_floor_us_exact),
        "avg_work_floor_us_exact": avg_work_floor_us_exact,
        "avg_work_floor_us": float(avg_work_floor_us_exact),
        "straggler_floor_us_exact": straggler_floor_us_exact,
        "straggler_floor_us": float(straggler_floor_us_exact),
        "wave_quantized_compute_us_exact": wave_quantized_compute_us_exact,
        "wave_quantized_compute_us": float(wave_quantized_compute_us_exact),
        "static_makespan_floor_us_exact": static_makespan_floor_us_exact,
        "static_makespan_floor_us": float(static_makespan_floor_us_exact),
        "split_kv_makespan_floor_us_exact": split_kv_makespan_floor_us_exact,
        "split_kv_makespan_floor_us": float(split_kv_makespan_floor_us_exact),
        "skew_penalty_ratio": skew_penalty_ratio,
        "skew_penalty_ratio_float": float(skew_penalty_ratio),
        "work_stealing_speedup_upper_bound": work_stealing_speedup_ub,
        "work_stealing_speedup_upper_bound_float": float(work_stealing_speedup_ub),
        "dense_compute_floor_us_exact": dense_compute_floor_us_exact,
        "dense_compute_floor_us": float(dense_compute_floor_us_exact),
        "dense_io_floor_us_exact": dense_io_floor_us_exact,
        "dense_io_floor_us": float(dense_io_floor_us_exact),
        "num_sms": p,
        "sram_bytes": sram_cap,
        "l2_bytes": l2_cap,
        "c_q": c_q_eff,
        "c_kv": c_kv_eff,
    }


@dataclass(frozen=True, slots=True)
class CustomKernelWorkloadContract:
    """Unified semantic + data-distribution contract for custom irregular/sparse kernels."""

    kernel_name: str
    algorithm_family: str
    source_kind: SourceKind
    effective_flops: int
    ideal_io_bytes: int
    sector_amplified_bytes: int
    active_ratio: Fraction
    max_bin_collisions: int
    max_cta_work_units: int
    mean_cta_work_units: Fraction
    distribution_tag: str
    distribution_summary: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kernel_name, str) or not self.kernel_name.strip():
            raise ValueError("kernel_name must be a non-empty string")
        if (
            not isinstance(self.algorithm_family, str)
            or not self.algorithm_family.strip()
        ):
            raise ValueError("algorithm_family must be a non-empty string")
        if self.source_kind not in _VALID_SOURCE_KINDS:
            raise ValueError(
                f"source_kind must be one of {sorted(_VALID_SOURCE_KINDS)}, got {self.source_kind!r}"
            )
        _require_int("effective_flops", self.effective_flops, min_value=0)
        _require_int("ideal_io_bytes", self.ideal_io_bytes, min_value=0)
        _require_int(
            "sector_amplified_bytes",
            self.sector_amplified_bytes,
            min_value=self.ideal_io_bytes,
        )

        active = _to_fraction(self.active_ratio, "active_ratio")
        if active < 0 or active > 1:
            raise ValueError(f"active_ratio must be in [0, 1], got {self.active_ratio}")
        object.__setattr__(self, "active_ratio", active)

        _require_int("max_bin_collisions", self.max_bin_collisions, min_value=0)
        _require_int("max_cta_work_units", self.max_cta_work_units, min_value=0)

        mean_cta = _to_fraction(self.mean_cta_work_units, "mean_cta_work_units")
        if mean_cta < 0:
            raise ValueError(
                f"mean_cta_work_units must be >= 0, got {self.mean_cta_work_units}"
            )
        if mean_cta > Fraction(self.max_cta_work_units, 1):
            raise ValueError(
                f"mean_cta_work_units ({mean_cta}) cannot exceed max_cta_work_units ({self.max_cta_work_units})"
            )
        object.__setattr__(self, "mean_cta_work_units", mean_cta)

        if (
            not isinstance(self.distribution_tag, str)
            or not self.distribution_tag.strip()
        ):
            raise ValueError("distribution_tag must be a non-empty string")

        normalized_summary: list[tuple[str, str]] = []
        for item in self.distribution_summary:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("distribution_summary must contain (str, str) pairs")
            k_item, v_item = item
            if not isinstance(k_item, str) or not isinstance(v_item, str):
                raise TypeError("distribution_summary entries must be (str, str) pairs")
            normalized_summary.append((k_item, v_item))
        object.__setattr__(self, "distribution_summary", tuple(normalized_summary))


def contract_workload_revision(contract: CustomKernelWorkloadContract) -> str:
    """Canonical SHA-256 workload revision hashing all semantic + distribution fields.

    Guarantees that `smooth` vs `hotspot` and `uniform` vs `heavy_skew` workloads
    never share a `workload_revision`, while aligned implementations (`pytorch_ref`,
    `triton_kernel`, `cuda_kernel`) of the exact same workload contract do match.
    """
    payload = {
        "schema": "workload-irregular-v1",
        "algorithm_family": contract.algorithm_family,
        "effective_flops": contract.effective_flops,
        "ideal_io_bytes": contract.ideal_io_bytes,
        "sector_amplified_bytes": contract.sector_amplified_bytes,
        "active_ratio": _fraction_str(contract.active_ratio),
        "max_bin_collisions": contract.max_bin_collisions,
        "max_cta_work_units": contract.max_cta_work_units,
        "mean_cta_work_units": _fraction_str(contract.mean_cta_work_units),
        "distribution_tag": contract.distribution_tag,
        "distribution_summary": sorted(
            [k, v] for k, v in contract.distribution_summary
        ),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
    return f"workload-irregular-v1:{digest}"


def compare_ref_vs_kernel_contracts(
    ref_contract: CustomKernelWorkloadContract,
    kernel_contract: CustomKernelWorkloadContract,
    *,
    max_work_ratio: float | Fraction = 1.5,
) -> dict[str, Any]:
    """Audit whether reference and custom-kernel contracts share a comparable ruler.

    Catches misaligned rulers (such as dense-charged PyTorch references compared against
    outer-IO-guessed Triton kernels with `8.1x` or `30.6x` effective FLOP discrepancy)
    and distribution regime mismatches (`smooth` vs `hotspot`, `uniform` vs `heavy_skew`).
    """
    max_ratio = _to_fraction(max_work_ratio, "max_work_ratio")
    if max_ratio < 1:
        raise ValueError(f"max_work_ratio must be >= 1, got {max_work_ratio}")

    same_family = ref_contract.algorithm_family == kernel_contract.algorithm_family
    same_dist_tag = ref_contract.distribution_tag == kernel_contract.distribution_tag
    active_ratio_match = ref_contract.active_ratio == kernel_contract.active_ratio
    collision_match = (
        ref_contract.max_bin_collisions == kernel_contract.max_bin_collisions
    )
    cta_skew_match = (
        ref_contract.max_cta_work_units == kernel_contract.max_cta_work_units
        and ref_contract.mean_cta_work_units == kernel_contract.mean_cta_work_units
    )

    work_ratio = _positive_ratio(
        ref_contract.effective_flops, kernel_contract.effective_flops
    )
    work_comparable = work_ratio is not None and work_ratio <= max_ratio

    io_ratio = _positive_ratio(
        ref_contract.ideal_io_bytes, kernel_contract.ideal_io_bytes
    )
    sector_io_ratio = _positive_ratio(
        ref_contract.sector_amplified_bytes, kernel_contract.sector_amplified_bytes
    )

    ref_rev = contract_workload_revision(ref_contract)
    kernel_rev = contract_workload_revision(kernel_contract)
    revisions_match = ref_rev == kernel_rev

    reasons: list[str] = []
    if not same_family:
        reasons.append("algorithm_family_mismatch")
    if not work_comparable:
        reasons.append("effective_flops_misaligned")
    if not active_ratio_match:
        reasons.append("active_ratio_mismatch")
    if not same_dist_tag:
        reasons.append("distribution_tag_mismatch")
    if not collision_match:
        reasons.append("collision_regime_mismatch")
    if not cta_skew_match:
        reasons.append("cta_skew_mismatch")
    if io_ratio is None or io_ratio > max_ratio:
        reasons.append("ideal_io_misaligned")
    if sector_io_ratio is None or sector_io_ratio > max_ratio:
        reasons.append("sector_io_misaligned")

    comparable = (
        same_family
        and work_comparable
        and active_ratio_match
        and same_dist_tag
        and collision_match
        and cta_skew_match
    )
    ruler_misaligned = not comparable
    strictly_aligned = comparable and revisions_match

    work_ratio_float = float(work_ratio) if work_ratio is not None else math.inf
    if comparable:
        diagnostic = (
            f"aligned ({ref_contract.kernel_name} vs {kernel_contract.kernel_name}: "
            f"work_ratio={work_ratio_float:.3f}x <= {float(max_ratio):.3f}x)"
        )
    else:
        diagnostic = (
            f"misaligned ruler ({ref_contract.kernel_name} vs {kernel_contract.kernel_name}: "
            f"work_ratio={work_ratio_float:.3f}x, reasons={', '.join(reasons)})"
        )

    return {
        "comparable": comparable,
        "ruler_misaligned": ruler_misaligned,
        "strictly_aligned": strictly_aligned,
        "work_comparable": work_comparable,
        "work_ratio": work_ratio,
        "work_ratio_float": work_ratio_float,
        "max_work_ratio": max_ratio,
        "io_ratio": io_ratio,
        "io_ratio_float": float(io_ratio) if io_ratio is not None else math.inf,
        "sector_io_ratio": sector_io_ratio,
        "sector_io_ratio_float": (
            float(sector_io_ratio) if sector_io_ratio is not None else math.inf
        ),
        "same_algorithm_family": same_family,
        "same_distribution_tag": same_dist_tag,
        "active_ratio_match": active_ratio_match,
        "collision_match": collision_match,
        "cta_skew_match": cta_skew_match,
        "ref_workload_revision": ref_rev,
        "kernel_workload_revision": kernel_rev,
        "workload_revisions_match": revisions_match,
        "mismatch_reasons": tuple(reasons),
        "diagnostic": diagnostic,
    }
