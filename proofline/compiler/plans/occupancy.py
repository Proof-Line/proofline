"""Build a representative occupancy curve from a solved schedule."""

from __future__ import annotations

from typing import Any

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.schedules import selected_launches
from proofline.hardware.arch_specs import ArchCapability, compute_sm_occupancy
from proofline.hardware.devices import GPU


def occupancy_snapshot(
    cap: ArchCapability,
    device: GPU,
    kernel_schedules: list[dict[str, Any]],
    non_gemm_schedules: dict[str, Any] | None,
) -> dict[str, Any]:
    rep_sched_target: str | None = None
    rep_threads: int | None = None
    rep_smem_b: float | None = None
    rep_est_regs: int | None = None
    rep_next_cliff: int | None = None
    for target, row in selected_launches(kernel_schedules, non_gemm_schedules):
        # The physical allocator rounds at its own byte quantum. A display
        # conversion to hundredths of KiB can cross a real CTA boundary.
        rep_smem_b = _opt_finite_nonneg(row.get("shared_bytes"))
        if rep_smem_b is None:
            # Older reports carried just the presentation field.
            display: float | None = _opt_finite_nonneg(row.get("staged_smem_kb"))
            if display is None:
                continue
            rep_smem_b = round(display * 1024)
        warps: int = int(row.get("num_warps") or 4)
        rep_threads = int(row.get("block_threads") or warps * cap.warp_size)
        rep_est_regs = row.get("est_regs_per_thread")
        rep_next_cliff = row.get("next_reg_cliff_down")
        rep_sched_target = target
        break

    occ_curve_points: list[dict[str, Any]] = []
    if cap.occupancy_model_supported and rep_threads is not None and rep_smem_b is not None:
        for r_val in range(8, cap.max_regs_per_thread_hw + 1):
            o_res = compute_sm_occupancy(
                regs_per_thread=r_val,
                threads_per_cta=rep_threads,
                smem_bytes_per_cta=rep_smem_b,
                device=device,
            )
            occ_curve_points.append(
                {
                    "regs": r_val,
                    "occ_pct": round(float(o_res["occupancy_pct"]), 2),
                    "ctas": int(o_res["resident_ctas_per_sm"]),
                    "limiter": str(o_res["limiting_resource"]),
                }
            )

    return {
        "device": device.name,
        "arch": cap.arch,
        "occupancy_model_supported": bool(cap.occupancy_model_supported),
        "warp_size": cap.warp_size,
        "max_warps_per_sm": cap.max_warps_per_sm,
        "max_ctas_per_sm": cap.max_ctas_per_sm,
        "max_regs_per_thread_hw": cap.max_regs_per_thread_hw,
        "max_smem_per_cta_kb": cap.max_smem_per_cta_kb,
        "representative_target": rep_sched_target,
        "representative_threads": rep_threads,
        "representative_shared_bytes": rep_smem_b,
        "representative_smem_kb": round(rep_smem_b / 1024.0, 2)
        if (rep_threads is not None and rep_smem_b is not None)
        else None,
        "representative_est_regs": rep_est_regs,
        "representative_next_cliff": rep_next_cliff,
        "occupancy_curve_points": occ_curve_points,
    }
