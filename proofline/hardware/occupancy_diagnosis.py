"""Zero-dependency hardware occupancy roofline & L3 host-coupling diagnoser for GPU kernels.

Translates compiled Triton/CUDA kernel metadata (`n_regs`, `n_spills`, `shared_bytes`,
`num_warps`, `num_stages`) plus live timing decomposition (`end2end_ms`, `gpu_sum_ms`,
`cpu_dispatch_us`) and source AST signals into exact, low-token structural prescriptions:
  1. Active CTAs/SM occupancy breakdown with exact limiter (`spills` | `smem` | `regs` | `warps`)
     and the next residency tier threshold (e.g. `smem <= 48 KiB -> 2 CTAs/SM`).
  2. Dual-envelope efficiency against both datasheet spec and L0 measured steady-state envelope.
  3. L3 host-coupling / dispatch-tax attribution (e.g. runtime `@triton.autotune` 50-80 us tax,
     repeated per-call allocations, excessive tiny helper launches) with Amdahl GPU-only ceiling.
"""

from __future__ import annotations

import ast
import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SmResourceProfile:
    """Per-SM hardware resource limits + measured steady-state envelope (L0)."""

    name: str
    sm_arch: str
    num_sms: int
    regs_per_sm: int
    reg_alloc_unit: int  # register allocation granularity per warp (threads_per_warp * reg_granularity)
    max_regs_per_thread: int
    smem_per_sm_bytes: int
    max_warps_per_sm: int
    max_ctas_per_sm: int
    spec_bf16_tflops: float
    spec_hbm_bw_gbs: float
    l2_bytes: int
    l2_bw_gbs: float
    # L0 measured steady-state envelope (None -> fallback to spec)
    measured_bf16_tflops: float | None = None
    measured_hbm_bw_gbs: float | None = None

    @property
    def eff_bf16_tflops(self) -> float:
        return self.measured_bf16_tflops if self.measured_bf16_tflops is not None else self.spec_bf16_tflops

    @property
    def eff_hbm_bw_gbs(self) -> float:
        return self.measured_hbm_bw_gbs if self.measured_hbm_bw_gbs is not None else self.spec_hbm_bw_gbs


SM_PROFILES: dict[str, SmResourceProfile] = {
    "a100": SmResourceProfile(
        name="A100",
        sm_arch="sm_80",
        num_sms=108,
        regs_per_sm=65536,
        reg_alloc_unit=256,
        max_regs_per_thread=255,
        smem_per_sm_bytes=164 * 1024,
        max_warps_per_sm=64,
        max_ctas_per_sm=32,
        spec_bf16_tflops=312.0,
        spec_hbm_bw_gbs=1935.0,
        l2_bytes=40 * 1024 * 1024,
        l2_bw_gbs=4800.0,
    ),
    "h100": SmResourceProfile(
        name="H100",
        sm_arch="sm_90",
        num_sms=132,
        regs_per_sm=65536,
        reg_alloc_unit=256,
        max_regs_per_thread=255,
        smem_per_sm_bytes=228 * 1024,
        max_warps_per_sm=64,
        max_ctas_per_sm=32,
        spec_bf16_tflops=989.0,
        spec_hbm_bw_gbs=3350.0,
        l2_bytes=50 * 1024 * 1024,
        l2_bw_gbs=7000.0,
    ),
    "l4": SmResourceProfile(
        name="L4",
        sm_arch="sm_89",
        num_sms=58,
        regs_per_sm=65536,
        reg_alloc_unit=256,
        max_regs_per_thread=255,
        smem_per_sm_bytes=100 * 1024,
        max_warps_per_sm=48,
        max_ctas_per_sm=24,
        spec_bf16_tflops=121.0,
        spec_hbm_bw_gbs=300.0,
        l2_bytes=48 * 1024 * 1024,
        l2_bw_gbs=2000.0,
    ),
    "t4": SmResourceProfile(
        name="T4",
        sm_arch="sm_75",
        num_sms=40,
        regs_per_sm=65536,
        reg_alloc_unit=256,
        max_regs_per_thread=255,
        smem_per_sm_bytes=64 * 1024,
        max_warps_per_sm=32,
        max_ctas_per_sm=16,
        spec_bf16_tflops=65.0,
        spec_hbm_bw_gbs=300.0,
        l2_bytes=4 * 1024 * 1024,
        l2_bw_gbs=900.0,
    ),
    # RTX 5090 (SM 12.0 Blackwell consumer): L0 measured steady-state envelope from host_coupling_probe (P0 2835 MHz)
    "rtx5090": SmResourceProfile(
        name="RTX5090",
        sm_arch="sm_120",
        num_sms=170,
        regs_per_sm=65536,
        reg_alloc_unit=256,
        max_regs_per_thread=255,
        smem_per_sm_bytes=100 * 1024,
        max_warps_per_sm=48,
        max_ctas_per_sm=24,
        spec_bf16_tflops=209.5,
        spec_hbm_bw_gbs=1792.0,
        l2_bytes=96 * 1024 * 1024,
        l2_bw_gbs=5000.0,
        measured_bf16_tflops=211.2,
        measured_hbm_bw_gbs=1470.0,
    ),
}


def get_sm_profile(gpu_preset: str) -> SmResourceProfile:
    return SM_PROFILES.get(gpu_preset.lower(), SM_PROFILES["a100"])


def _align_up(val: int, gran: int) -> int:
    return ((val + gran - 1) // gran) * gran


@dataclass(frozen=True)
class KernelOccupancyReport:
    name: str
    n_regs: int
    n_spills: int
    shared_bytes: int
    num_warps: int
    num_stages: int | None
    ctas_by_regs: int
    ctas_by_smem: int
    ctas_by_warps: int
    active_ctas_per_sm: int
    warp_occupancy_pct: float
    limiter: str
    next_tier_hint: str | None


def diagnose_triton_occupancy(
    triton_meta: list[dict[str, Any]],
    gpu_preset: str,
) -> list[KernelOccupancyReport]:
    """Compute exact per-SM CTA residency, limiter, and next-tier thresholds for compiled Triton kernels."""
    prof = get_sm_profile(gpu_preset)
    reports: list[KernelOccupancyReport] = []
    for m in triton_meta or []:
        name = str(m.get("name", "kernel"))
        n_regs = int(m.get("n_regs") or 0)
        n_spills = int(m.get("n_spills") or 0)
        smem = int(m.get("shared_bytes") or 0)
        warps = max(1, int(m.get("num_warps") or 4))
        stages = m.get("num_stages")

        # CUDA SM register file is allocated in blocks of 256 regs per warp (32 threads * 8-reg granularity).
        regs_per_warp = _align_up(max(1, n_regs) * 32, prof.reg_alloc_unit)
        regs_per_cta = regs_per_warp * warps
        ctas_by_regs = max(0, prof.regs_per_sm // max(1, regs_per_cta))
        ctas_by_smem = prof.max_ctas_per_sm if smem <= 0 else max(0, prof.smem_per_sm_bytes // smem)
        ctas_by_warps = max(1, prof.max_warps_per_sm // warps)
        active_ctas = max(1, min(prof.max_ctas_per_sm, ctas_by_regs, ctas_by_smem, ctas_by_warps))
        occ_pct = round(100.0 * min(prof.max_warps_per_sm, active_ctas * warps) / prof.max_warps_per_sm, 1)

        if n_spills > 0:
            limiter = "spills"
        elif active_ctas == ctas_by_smem and ctas_by_smem < min(ctas_by_regs, ctas_by_warps):
            limiter = "smem"
        elif active_ctas == ctas_by_regs and ctas_by_regs < min(ctas_by_smem, ctas_by_warps):
            limiter = "regs"
        elif active_ctas == ctas_by_smem and active_ctas == ctas_by_regs:
            limiter = "smem+regs"
        else:
            limiter = "warps"

        next_hint: str | None = None
        target_ctas = active_ctas + 1
        if n_spills > 0:
            next_hint = (
                f"{name} spills={n_spills} (regs={n_regs}): local-memory spills kill throughput; "
                f"cut live regs (reduce tile/stages or num_warps=8 or maxnreg=128)."
            )
        elif active_ctas == 1 and target_ctas <= ctas_by_warps:
            smem_cap_kb = (prof.smem_per_sm_bytes // target_ctas) / 1024.0
            reg_cap = ((prof.regs_per_sm // (target_ctas * warps)) // prof.reg_alloc_unit) * (prof.reg_alloc_unit // 32)
            blockers: list[str] = []
            if ctas_by_smem < target_ctas:
                blockers.append(f"smem={smem/1024:.1f}KiB > {smem_cap_kb:.0f}KiB")
            if ctas_by_regs < target_ctas:
                blockers.append(f"regs={n_regs} > {reg_cap}")
            if blockers:
                next_hint = (
                    f"{name} residency=1 CTA/SM ({' & '.join(blockers)}); "
                    f"fitting within {smem_cap_kb:.0f}KiB SMEM & <={reg_cap} regs doubles occupancy to 2 CTAs/SM."
                )

        reports.append(
            KernelOccupancyReport(
                name=name,
                n_regs=n_regs,
                n_spills=n_spills,
                shared_bytes=smem,
                num_warps=warps,
                num_stages=int(stages) if stages is not None else None,
                ctas_by_regs=ctas_by_regs,
                ctas_by_smem=ctas_by_smem,
                ctas_by_warps=ctas_by_warps,
                active_ctas_per_sm=active_ctas,
                warp_occupancy_pct=occ_pct,
                limiter=limiter,
                next_tier_hint=next_hint,
            )
        )
    return reports


@dataclass(frozen=True)
class HostCouplingReport:
    end2end_ms: float
    gpu_sum_ms: float
    host_gap_ms: float
    host_gap_ratio_pct: float
    cpu_dispatch_us: float | None
    gpu_only_amdahl_ceiling_x: float
    host_bound_stop_gpu_tuning: bool
    has_runtime_autotune: bool
    alloc_calls_in_entry: int
    n_kernels: int | None
    causes: list[str]
    prescriptions: list[str]


def _inspect_host_path_ast(source_code: str) -> dict[str, Any]:
    """Static AST inspection of Python dispatch path for short-kernel L3 host taxes."""
    info = {
        "has_runtime_autotune": False,
        "alloc_calls": 0,
        "stream_query_calls": 0,
        "has_workspace_cache": False,
        "has_split_kv": False,
        "unconditional_split_grid": False,
        "n_triton_kernels": 0,
    }
    if not source_code:
        return info
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return info

    low = source_code.lower()
    info["has_workspace_cache"] = any(tok in low for tok in ("lru_cache", "_cache", "_workspace", "workspace_cache"))
    info["unconditional_split_grid"] = any(tok in low for tok in ("(rows, 4)", "(rows, 8)", "rows * splits"))

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_s = ast.unparse(dec)
                if "triton.jit" in dec_s or "gluon.jit" in dec_s:
                    info["n_triton_kernels"] += 1
                if "autotune" in dec_s:
                    info["has_runtime_autotune"] = True
        elif isinstance(node, ast.Call):
            fn_s = ast.unparse(node.func)
            if "triton.autotune" in fn_s or fn_s.endswith(".autotune"):
                info["has_runtime_autotune"] = True
            elif fn_s in ("torch.empty", "torch.zeros", "torch.empty_like", "torch.zeros_like", "torch.full"):
                info["alloc_calls"] += 1
            elif "current_stream" in fn_s or "is_current_stream_capturing" in fn_s:
                info["stream_query_calls"] += 1

    info["has_split_kv"] = info["n_triton_kernels"] >= 2 and any(
        tok in low for tok in ("split", "parts", "merge", "combine", "work_steal", "persistent")
    )
    return info


def diagnose_host_coupling(
    *,
    end2end_ms: float,
    gpu_sum_ms: float | None,
    cpu_dispatch_us: float | None,
    source_code: str,
    n_kernels: int | None,
) -> HostCouplingReport:
    """Attribute end-to-end vs GPU-sum gap to L3 host launch taxes and compute Amdahl ceiling."""
    ast_info = _inspect_host_path_ast(source_code)
    e2e = max(float(end2end_ms), 1e-6)
    gsum = float(gpu_sum_ms) if gpu_sum_ms is not None else e2e
    gap = max(0.0, e2e - gsum)
    gap_pct = round(100.0 * gap / e2e, 1)
    gpu_frac = min(1.0, max(0.0, gsum / e2e))
    # Even an infinitely fast GPU cannot beat (1 / (1 - gpu_frac)) if host gap stays fixed.
    amdahl_x = round(1.0 / max(1.0 - gpu_frac, 0.05), 2)
    stop_gpu = (gap_pct >= 30.0) or (gap >= 0.040 and e2e <= 0.35)

    causes: list[str] = []
    prescriptions: list[str] = []
    if ast_info["has_runtime_autotune"] and e2e <= 0.50:
        causes.append("runtime triton.autotune wrapper adds ~40-80us Python key-dispatch tax on sub-ms kernels")
        prescriptions.append(
            "REMOVE runtime @triton.autotune / triton.autotune(...); pass static num_warps/num_stages directly "
            "(Proofline's 0-token static tuner sweeps & bakes the optimal static config for you with ZERO dispatch tax)."
        )
    if ast_info["alloc_calls"] >= 3 and not ast_info["has_workspace_cache"]:
        causes.append(f"{ast_info['alloc_calls']} per-call tensor allocs without workspace reuse")
        prescriptions.append("Cache reusable scratch buffers (index/partial) in a tiny module dict keyed by (device, size).")
    if (n_kernels or 0) >= 3 and gap >= 0.030:
        causes.append(f"{n_kernels} separate kernel launches per call (~12-25us WDDM/eager dispatch each)")
        prescriptions.append(
            "Cut launch count: skip _merge on uniform/unsplit calls or fuse compact+schedule; "
            "avoid per-call `current_stream()`/`is_current_stream_capturing()` checks in hot path."
        )
    elif ast_info["stream_query_calls"] >= 1 and gap >= 0.025:
        causes.append("redundant CUDA stream/capture Python queries on hot launch path")
        prescriptions.append("Hoist/avoid `current_stream()` and `is_current_stream_capturing()` calls on the fast path.")

    return HostCouplingReport(
        end2end_ms=round(e2e, 4),
        gpu_sum_ms=round(gsum, 4),
        host_gap_ms=round(gap, 4),
        host_gap_ratio_pct=gap_pct,
        cpu_dispatch_us=round(cpu_dispatch_us, 1) if cpu_dispatch_us is not None else None,
        gpu_only_amdahl_ceiling_x=amdahl_x,
        host_bound_stop_gpu_tuning=stop_gpu,
        has_runtime_autotune=bool(ast_info["has_runtime_autotune"]),
        alloc_calls_in_entry=int(ast_info["alloc_calls"]),
        n_kernels=n_kernels,
        causes=causes,
        prescriptions=prescriptions,
    )


def format_v5_diagnosis(
    *,
    source_code: str,
    dev_geomean_ms: float,
    uniform_ms: float,
    bimodal_ms: float | None,
    uniform_floor_ms: float,
    skew_static_floor_ms: float,
    skew_split_floor_ms: float,
    gpu_preset: str,
    pub_info: dict[str, Any] | None = None,
    tune_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce structured v5 hardware diagnosis + concise prompt line (<170 tokens)."""
    pub = pub_info or {}
    occ_reports = diagnose_triton_occupancy(pub.get("triton_meta") or [], gpu_preset)
    host_rep = diagnose_host_coupling(
        end2end_ms=uniform_ms,
        gpu_sum_ms=pub.get("cuda_kernel_sum_ms"),
        cpu_dispatch_us=pub.get("cpu_dispatch_p50_us"),
        source_code=source_code,
        n_kernels=pub.get("cuda_kernel_count"),
    )
    ast_info = _inspect_host_path_ast(source_code)

    # Identify primary compute kernel (largest regs or name containing attn/attention/matmul/kernel)
    primary_occ = None
    if occ_reports:
        primary_occ = max(occ_reports, key=lambda r: (r.n_spills * 1000 + r.shared_bytes + r.n_regs * 100))

    gpu_ms = pub.get("cuda_kernel_sum_ms") or uniform_ms
    gpu_eff = min(100.0, 100.0 * uniform_floor_ms / max(gpu_ms, 1e-6))
    e2e_eff = min(100.0, 100.0 * uniform_floor_ms / max(uniform_ms, 1e-6))

    header_parts = [
        f"dev_geo={dev_geomean_ms:.4f}ms (unif={uniform_ms:.4f}" + (f", skew_dev={bimodal_ms:.4f})" if bimodal_ms is not None else ")"),
        f"gpu_eff={gpu_eff:.0f}% / e2e_eff={e2e_eff:.0f}% vs {uniform_floor_ms:.3f}ms floor",
    ]
    if pub.get("clock_mhz"):
        header_parts.append(f"clk={pub['clock_mhz']}MHz")
    if pub.get("cuda_kernel_sum_ms") is not None:
        disp_txt = f", cpu_disp={host_rep.cpu_dispatch_us:.0f}us" if host_rep.cpu_dispatch_us is not None else ""
        header_parts.append(
            f"gpu={host_rep.gpu_sum_ms:.4f}ms + host_gap={host_rep.host_gap_ms:.4f}ms ({host_rep.host_gap_ratio_pct:.0f}%{disp_txt}, k={host_rep.n_kernels})"
        )
    if primary_occ is not None:
        header_parts.append(
            f"occ({primary_occ.name})={primary_occ.active_ctas_per_sm} CTA/SM ({primary_occ.warp_occupancy_pct:.0f}% warps, "
            f"regs={primary_occ.n_regs}, spills={primary_occ.n_spills}, smem={primary_occ.shared_bytes//1024}KiB, lim={primary_occ.limiter})"
        )

    actions: list[str] = []
    # Priority 1: Register spills
    spillers = [r for r in occ_reports if r.n_spills > 0]
    for sp in spillers:
        if sp.next_tier_hint:
            actions.append(f"SPILL: {sp.next_tier_hint}")

    # Priority 2: Missing Split-KV on skewed workloads
    if not ast_info["has_split_kv"]:
        actions.append(
            f"SKEW-WALL: no Split-KV/merge detected (skew trapped >= {skew_static_floor_ms:.3f}ms vs {skew_split_floor_ms:.3f}ms floor). Add adaptive Split-KV for long rows."
        )

    # Priority 3: L3 Host-coupling stop-GPU-tuning signal (critical for sub-ms kernels!)
    if host_rep.host_bound_stop_gpu_tuning or host_rep.has_runtime_autotune:
        actions.append(
            f"HOST-TAX ({host_rep.host_gap_ratio_pct:.0f}% of latency, GPU-only Amdahl ceiling <= {host_rep.gpu_only_amdahl_ceiling_x}x): "
            + (" ".join(host_rep.prescriptions) if host_rep.prescriptions else "reduce Python dispatch / kernel launch count.")
        )

    # Priority 4: Occupancy tier jump (only when not dominated by spills)
    if not spillers and primary_occ is not None and primary_occ.next_tier_hint and gpu_eff < 85.0:
        actions.append(f"OCCUPANCY: {primary_occ.next_tier_hint}")

    # Priority 5: Idle-CTA waste or next algorithmic/pipeline tier
    if ast_info["has_split_kv"] and ast_info["unconditional_split_grid"]:
        actions.append(
            "IDLE-CTA: unconditional (rows, splits) launches mostly empty CTAs -> pack active tasks into a compact dynamic work queue and skip _merge when n_split==0."
        )
    elif not spillers and gpu_eff < 78.0 and not host_rep.host_bound_stop_gpu_tuning:
        actions.append(
            "PIPELINE-JUMP: inner GPU kernel still has headroom -> use tl.exp2 with pre-scaled log2_scale, tight 48KiB 3-stage async_copy/gluon.jit MMA pipeline (D=128), or split long-row tail waves."
        )

    tune_txt = ""
    if tune_summary and tune_summary.get("summary_line"):
        tune_txt = f" | 0-TOK SWEEP: {tune_summary['summary_line']}"

    line = (
        " | Proofline v5: "
        + "; ".join(header_parts)
        + tune_txt
        + (" | ACTION: " + " ".join(actions) if actions else "")
    )
    return {
        "line": line,
        "occupancy": [asdict(r) for r in occ_reports],
        "host_coupling": asdict(host_rep),
        "gpu_eff_pct": round(gpu_eff, 1),
        "e2e_eff_pct": round(e2e_eff, 1),
    }
