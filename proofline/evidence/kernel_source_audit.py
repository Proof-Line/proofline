"""Static cross-vendor micro-kernel source auditor (CUDA / HIP / Metal / Triton).

Inspects hand-written or agent-authored GPU kernel sources against a resolved
Proofline Constraint IR to surface concrete, falsifiable hardware bottlenecks
before burning GPU benchmarking hours:

1. Architecture / vendor ISA traps (e.g. wgmma/tcgen05 on sm120 RTX 5090,
   NVIDIA warp=32 0xffffffffu masks on AMD CDNA wave64, BF16 on sm70/sm75).
2. Single-buffered SMEM/LDS staging under idle on-chip memory headroom.
3. Dense inner-loop barrier counts (__syncthreads / s_barrier / threadgroup_barrier).
4. FMA-blocking explicit rounding intrinsics (__fmul_rn / __fadd_rn) in BF16/FP16 paths.
5. SFU congestion (ex2/lg2/rcp chains + small-u branches) paired with certified
   drop-in 0-SFU Estrin FMA replacement code from ``proofline.discovery.sfu_approx``.
6. Hardcoded tile constants (BM/BN/HD) compared against the target Constraint IR's
   derived squeeze plan from ``proofline.scheduling.microkernel``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.discovery.sfu_approx import emit_native_approx_expr
from proofline.hardware.arch_specs import (
    ArchCapability,
    device_smem_limit_kb,
    get_arch_capability,
)
from proofline.hardware.devices import GPU
from proofline.host.ir import physical
from proofline.scheduling.microkernel import (
    MICROKERNEL_FAMILIES,
    _cached_estrin_approx,
    plan_microkernel_squeeze,
)

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR


def _detect_language(source: str, filename: str | None) -> str:
    if filename:
        suf = Path(filename).suffix.lower()
        if suf in (".cu", ".cuh"):
            return "cuda"
        if suf in (".hip",):
            return "hip"
        if suf in (".metal", ".msl"):
            return "metal"
        if suf == ".py":
            return "triton"
    if "@triton.jit" in source or "tl.program_id" in source:
        return "triton"
    if "simdgroup_" in source or "threadgroup_barrier" in source or "metal::" in source:
        return "metal"
    if "v_mfma" in source or "__builtin_amdgcn_" in source or "hipLaunchKernelGGL" in source:
        return "hip"
    return "cuda"


def _infer_family(source: str) -> str | None:
    low = source.lower()
    if any(k in low for k in ("stick_breaking", "flash_sb", "log2_1mp", "log_1mp", "uscan")):
        return "stick_breaking"
    if any(k in low for k in ("flash_attn", "flash_attention", "scaled_dot_product", "lse_ptr")):
        return "flash_attention"
    if "mamba" in low or "ssd_chunk" in low:
        return "mamba2_ssd"
    if "gla" in low and "decay" in low:
        return "gla_decay"
    if any(k in low for k in ("rmsnorm", "layernorm", "cross_entropy")):
        return "fused_reduction"
    if any(k in low for k in ("gemm", "matmul", "mma.sync", "wgmma", "v_mfma")):
        return "gemm"
    return None


def _extract_int_const(source: str, names: tuple[str, ...]) -> int | None:
    for name in names:
        m = re.search(
            rf"\b{re.escape(name)}\s*=\s*(\d+)\b",
            source,
        )
        if m:
            return int(m.group(1))
    return None


def _strip_comments(source: str, lang: str) -> str:
    if lang == "triton":
        return re.sub(r"#.*", "", source)
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return re.sub(r"//.*", "", no_block)


def audit_microkernel_source(
    source_or_path: str | Path,
    target: GPU | ConstraintIR | str,
    *,
    dtype: str = "bf16",
    family: str | None = None,
    default_family: str | None = None,
    filename: str | None = None,
    batch: int = 4,
    num_heads: int = 12,
    q_len: int = 2048,
    kv_len: int | None = None,
    head_dim: int | None = None,
    causal: bool = True,
    causal_alignment: str = "bottom_right",
    op_kind: str | None = None,
    training: bool = True,
) -> dict[str, Any]:
    """Audit a CUDA, HIP, Metal, or Triton kernel source file against a Constraint IR target."""
    src_path: Path | None = None
    if isinstance(source_or_path, Path):
        src_path = source_or_path
        source = src_path.read_text(encoding="utf-8")
        filename = filename or str(src_path)
    else:
        s_str = str(source_or_path)
        maybe_path = Path(s_str)
        if "\n" not in s_str and len(s_str) < 260 and maybe_path.exists() and maybe_path.is_file():
            src_path = maybe_path
            source = src_path.read_text(encoding="utf-8")
            filename = filename or str(src_path)
        else:
            source = s_str

    lang = _detect_language(source, filename)
    clean = _strip_comments(source, lang)
    inferred_family = family.lower().strip() if family else (_infer_family(source) or default_family)
    if inferred_family is not None and inferred_family not in MICROKERNEL_FAMILIES:
        raise ValueError(
            f"Unknown family {family!r}; expected one of {MICROKERNEL_FAMILIES}"
        )

    d_str = str(dtype).strip().lower()
    with physical(target) as bound:
        dev: GPU = bound.gpu
        ir: ConstraintIR = bound.constraints
        cap: ArchCapability = get_arch_capability(ir)
        identity: dict[str, Any] = bound.identity()

    smem_cap_kb = float(device_smem_limit_kb(ir))

    # Extract static micro-architecture metrics from stripped code
    bm = _extract_int_const(clean, ("BM", "BLOCK_M"))
    bn = _extract_int_const(clean, ("BN", "BLOCK_N"))
    hd = _extract_int_const(clean, ("HD", "HEAD_DIM"))
    n_warps = _extract_int_const(clean, ("N_WARPS", "NUM_WARPS"))
    n_stages_declared = _extract_int_const(clean, ("NUM_STAGES", "STAGES", "N_STAGES"))

    n_kernels = len(
        re.findall(
            r"\b__global__\b|\bkernel\s+void\b|@triton\.jit\b",
            clean,
        )
    )
    n_syncthreads = len(
        re.findall(
            r"\b__syncthreads\s*\(|\b__builtin_amdgcn_s_barrier\s*\(|\bthreadgroup_barrier\s*\(",
            clean,
        )
    )
    n_cp_async = len(re.findall(r"cp\.async|cp_async_commit|buffer_load_dwordx4[^\n]*lds", clean))
    n_tma = len(re.findall(r"cp\.async\.bulk\.tensor|tma_load|cute::SM90_TMA", clean))
    n_wgmma = len(re.findall(r"wgmma\.mma_async", clean))
    n_tcgen05 = len(re.findall(r"tcgen05\.mma", clean))
    n_fma_blocked = len(re.findall(r"\b__f(?:mul|add)_rn\s*\(", clean))
    n_ex2 = len(re.findall(r"ex2\.approx|__exp2f|fast::exp2|tl\.exp2|tl\.exp\(", clean))
    n_lg2 = len(re.findall(r"lg2\.approx|__log2f|log2f\(|tl\.log2|tl\.log\(", clean))
    n_rcp = len(re.findall(r"rcp\.approx|__frcp_rn", clean))
    has_log2_1p_branch = bool(
        re.search(r"1\.0f?\s*\+\s*\w+", clean) and (n_lg2 > 0 or "log1p" in clean)
    )
    has_small_u_branch = bool(re.search(r"<\s*1e-[345]f?\b", clean))
    has_triton_assoc_scan = "tl.associative_scan" in clean
    has_warp32_mask = bool(
        re.search(
            r"\b0x[fF]{8}(?:[uU](?:[lL]{0,2})?)?(?![0-9a-fA-F])|\b(?:lane\s*&\s*31|tid\s*>>\s*5)\b",
            clean,
        )
    )
    if n_stages_declared is not None:
        has_multistage_ring = n_stages_declared >= 2
    else:
        has_multistage_ring = bool(
            re.search(
                r"\b(?:double_buf|ring_buf|stage_idx)\b|(?:smem_k|k_smem|smem_kv)\s*\[\s*(?:[2-9]|STAGES|NUM_STAGES)\s*\]\s*\[",
                clean,
                re.I,
            )
        )

    findings: list[dict[str, Any]] = []

    # 1. Hard ISA / vendor / precision legality traps
    if cap.arch == "sm120" and (n_wgmma > 0 or n_tcgen05 > 0):
        findings.append(
            {
                "id": "SM120_ILLEGAL_WGMMA_OR_TCGEN05",
                "severity": "error",
                "category": "isa_legality",
                "evidence": f"Found wgmma={n_wgmma}, tcgen05={n_tcgen05} targeting {cap.arch} ({dev.name}).",
                "impact": "Kernel fails to assemble or traps on consumer Blackwell (sm_120 has NO wgmma/tcgen05/TMEM).",
                "fix": "Use TMA (cp.async.bulk.tensor) + mma.sync.aligned.m16n8k16 (or block_scale.m16n8k64 for FP4).",
            }
        )
    if cap.vendor == "nvidia" and cap.arch in ("sm70", "sm75") and d_str == "bf16":
        findings.append(
            {
                "id": "PRE_AMPERE_NO_BF16_MMA",
                "severity": "error",
                "category": "isa_legality",
                "evidence": f"BF16 kernel audited against {cap.arch} ({dev.name}).",
                "impact": f"{cap.arch} lacks native BF16 Tensor Core MMA instructions.",
                "fix": "Switch to FP16 MMA (m16n8k8 on sm_75, m8n8k4 on sm_70) or FP32 fallback.",
            }
        )
    if cap.vendor == "amd" and cap.warp_size == 64 and has_warp32_mask:
        findings.append(
            {
                "id": "AMD_WAVE64_WARP32_ASSUMPTION",
                "severity": "error",
                "category": "vendor_portability",
                "evidence": "Detected 32-lane warp mask/shift (0xffffffffu / lane&31 / tid>>5) on AMD wave64 target.",
                "impact": "Silent corruption or halved throughput on CDNA3/CDNA4 wavefront=64 MFMA fragments.",
                "fix": "Replace 32-lane masks with 64-lane wave indexing and 16-lane MFMA ds_swizzle_b32 / v_permlane16 scans.",
            }
        )
    if lang == "triton" and has_triton_assoc_scan:
        findings.append(
            {
                "id": "TRITON_ASSOCIATIVE_SCAN_SPILL_WALL",
                "severity": "high",
                "category": "register_and_smem_wall",
                "evidence": "Found tl.associative_scan in Triton kernel.",
                "impact": "2-tuple tl.associative_scan lowers to SMEM barriers + high register pressure on sm_75..sm_120.",
                "fix": "For extreme throughput, move to vendor-native fragment scan (NVIDIA m16n8k16 width=4 __shfl or AMD wave64 ds_swizzle) via `proofline skill microkernel`.",
            }
        )

    # 2. Single-buffered SMEM/LDS with idle headroom
    if n_cp_async > 0 and not has_multistage_ring and smem_cap_kb >= 64.0:
        findings.append(
            {
                "id": "SINGLE_BUFFERED_ASYNC_PIPELINE",
                "severity": "high",
                "category": "memory_pipeline",
                "evidence": (
                    f"Async loads detected ({n_cp_async} sites) without multi-stage ring buffer "
                    f"on {cap.arch} ({smem_cap_kb:.0f} KiB/CTA SMEM cap)."
                ),
                "impact": "Next-tile K load cannot overlap with current AV/MMA epilogue; K fetch exposes HBM/L2 latency every iteration.",
                "fix": "Upgrade to a 2-stage (or 3-stage on sm_80/sm_90/cdna4) ring buffer to prefetch K_{t+1} during current MMA.",
            }
        )

    # 3. Missing TMA on Hopper / Blackwell
    if lang == "cuda" and cap.has_tma and n_cp_async > 0 and n_tma == 0:
        findings.append(
            {
                "id": "UNUSED_TMA_ON_TMA_CAPABLE_ARCH",
                "severity": "medium",
                "category": "generation_feature",
                "evidence": f"Uses legacy cp.async ({n_cp_async} sites) with 0 TMA bulk loads on {cap.arch}.",
                "impact": "Threads spend address-calculation/predication instructions per 16B copy instead of single-thread TMA descriptor issue.",
                "fix": "Consider cp.async.bulk.tensor + mbarrier ring on sm_90/sm_100/sm_120 to free ALU/register pressure.",
            }
        )

    # 4. Barrier density
    barriers_per_kernel = (n_syncthreads / max(1, n_kernels)) if n_syncthreads else 0.0
    if barriers_per_kernel >= 5.0:
        findings.append(
            {
                "id": "HIGH_SYNC_BARRIER_DENSITY",
                "severity": "medium",
                "category": "synchronization",
                "evidence": f"{n_syncthreads} block barriers across {max(1, n_kernels)} kernel(s) ({barriers_per_kernel:.1f}/kernel).",
                "impact": "Multiple __syncthreads() per inner K-tile serialize warp execution and amplify tail imbalance.",
                "fix": "Coalesce metadata/early-exit reductions and adopt a 2-stage ring buffer to drop per-tile barriers to <=2.",
            }
        )

    # 5. FMA-blocking rounding intrinsics in low-precision kernels
    if n_fma_blocked > 0 and d_str in ("bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2"):
        findings.append(
            {
                "id": "LOW_PREC_FMA_BLOCKED_BY_RN_INTRINSICS",
                "severity": "high",
                "category": "instruction_fusion",
                "evidence": f"Found {n_fma_blocked} explicit __fmul_rn/__fadd_rn calls in a {d_str} kernel.",
                "impact": "Prevents hardware FFMA fusion and pre-loop constant hoisting (e.g. qk*(scale*g) + (b+sb)), multiplying scalar pipe latency by 2-3x.",
                "fix": "Hoist scalar products outside K-loop and let hardware FFMA fuse linear transforms; verify parity with `proofline locate-error`.",
            }
        )

    # 6. SFU congestion + drop-in Estrin FMA synthesis
    total_sfu_sites = n_ex2 + n_lg2 + n_rcp
    if total_sfu_sites >= 3 and (has_log2_1p_branch or cap.sfu_fp32_ratio <= 0.125):
        offload_code: str | None = None
        offload_summary: dict[str, Any] | None = None
        if has_log2_1p_branch:
            tol = 5e-5 if d_str in ("bf16", "fp16") else 1e-6
            estrin = _cached_estrin_approx("log2_1p", (0.0, 1.0), float(tol), 7)
            if isinstance(estrin, dict) and bool(estrin.get("meets_eps", False)):
                emit_b = lang if lang in ("cuda", "hip", "metal", "triton") else "cuda"
                offload_code = emit_native_approx_expr(
                    estrin, backend=emit_b, var="u_sp", fn_name="proofline_estrin_log2_1p"
                )
                offload_summary = {
                    "function": "log2_1p",
                    "certified": True,
                    "fma_count": int(estrin["fma_ops"]),
                    "sfu_count": int(estrin["sfu_ops"]),
                    "max_abs_err": float(estrin["max_abs_err"]),
                }
        finding: dict[str, Any] = {
            "id": "SFU_INNER_LOOP_CONGESTION",
            "severity": "high" if cap.sfu_fp32_ratio <= 0.0625 else "medium",
            "category": "sfu_offload",
            "evidence": (
                f"Detected {total_sfu_sites} SFU sites (ex2={n_ex2}, lg2={n_lg2}, rcp={n_rcp}, "
                f"small_u_branch={has_small_u_branch}) on {cap.arch} (sfu_fp32_ratio={cap.sfu_fp32_ratio})."
            ),
            "impact": (
                "Special Function Units have 8x-25x lower throughput than FP32 FMA; "
                "small-u Taylor branches also serialize warps when logits span mixed magnitudes."
            ),
            "fix": (
                "Replace log2(1+u) + small-u branch with branch-free 0-SFU Estrin FMA polynomial "
                "to offload 33% of SFU traffic onto idle FP32 FMA pipes."
                if has_log2_1p_branch
                else "Evaluate 0-SFU Estrin FMA replacement via `proofline forge microkernel` for smooth scalar chains."
            ),
        }
        if offload_summary is not None and offload_code is not None:
            finding["suggested_offload"] = offload_summary
            finding["generated_code"] = offload_code
        findings.append(finding)

    # 7. Hardcoded tile vs Constraint IR squeeze plan comparison
    squeeze_plan: dict[str, Any] | None = None
    if inferred_family is not None:
        squeeze_plan = plan_microkernel_squeeze(
            ir,
            inferred_family,
            dtype=d_str,
            batch=batch,
            num_heads=num_heads,
            q_len=q_len,
            kv_len=kv_len,
            head_dim=head_dim if head_dim is not None else (hd or 64),
            causal=causal,
            causal_alignment=causal_alignment,
            op_kind=op_kind,
            training=training,
            emit_sfu_offload=True,
            top_k=3,
        )
        best = squeeze_plan.get("best_schedule")
        if isinstance(best, Mapping) and (bm is not None or bn is not None):
            if (bm is not None and bm != best["BM"]) or (bn is not None and bn != best["BN"]):
                findings.append(
                    {
                        "id": "HARDCODED_TILE_MISMATCH_VS_CONSTRAINT_IR",
                        "severity": "medium",
                        "category": "tile_geometry",
                        "evidence": (
                            f"Source hardcodes BM={bm}, BN={bn}, HD={hd}; Constraint IR for {dev.name} ({cap.arch}) "
                            f"ranks BM={best['BM']}, BN={best['BN']}, stages={best['num_stages']} first "
                            f"(SMEM={best['smem_kb']} KiB / {smem_cap_kb:.0f} KiB, Occ={best['occupancy_pct']}%)."
                        ),
                        "impact": (
                            "Single hardcoded geometry cannot simultaneously saturate sm_80 (164 KiB/64w), "
                            "sm_86/sm_120 (100 KiB/48w), sm_90 (228 KiB), and CDNA3/4; small BN also inflates 2-pass checkpoint HBM."
                        ),
                        "fix": "Template (BM, BN, HD, NUM_STAGES) and dispatch per Constraint IR target.",
                    }
                )

    sev_rank = {"error": 0, "high": 1, "medium": 2, "info": 3}
    findings.sort(key=lambda f: sev_rank.get(str(f["severity"]), 9))

    return {
        "kind": "microkernel_source_audit",
        "evidence_level": "STATIC_SOURCE_AUDIT",
        **identity,
        "device": dev.name,
        "vendor": cap.vendor,
        "arch": cap.arch,
        "dtype": d_str,
        "language": lang,
        "family": inferred_family,
        "source_file": filename,
        "extracted_metrics": {
            "lines": len(source.splitlines()),
            "kernels": n_kernels,
            "BM": bm,
            "BN": bn,
            "HD": hd,
            "N_WARPS": n_warps,
            "declared_stages": n_stages_declared,
            "has_multistage_ring": has_multistage_ring,
            "syncthreads_total": n_syncthreads,
            "cp_async_sites": n_cp_async,
            "tma_sites": n_tma,
            "wgmma_sites": n_wgmma,
            "tcgen05_sites": n_tcgen05,
            "fma_blocked_rn_sites": n_fma_blocked,
            "sfu_sites": {"ex2": n_ex2, "lg2": n_lg2, "rcp": n_rcp},
            "has_small_u_branch": has_small_u_branch,
            "has_triton_associative_scan": has_triton_assoc_scan,
        },
        "n_findings": len(findings),
        "severity_counts": {
            s: sum(1 for f in findings if f["severity"] == s)
            for s in ("error", "high", "medium", "info")
        },
        "findings": findings,
        "target_squeeze_plan": squeeze_plan,
    }


def format_microkernel_audit_report(report: Mapping[str, Any]) -> str:
    """Format a concise human-readable micro-kernel source audit report."""
    m = report["extracted_metrics"]
    lines = [
        f"[Microkernel Audit] {report.get('source_file') or '<inline>'} "
        f"({report['language']}, family={report['family'] or 'generic'}) -> "
        f"{report['device']} ({report['vendor']}/{report['arch']}, {report['dtype']})",
        f"  Extracted : lines={m['lines']} kernels={m['kernels']} BM={m['BM']} BN={m['BN']} HD={m['HD']} "
        f"stages={m['declared_stages'] or ('ring' if m['has_multistage_ring'] else 1)} "
        f"barriers={m['syncthreads_total']} fma_blocked_rn={m['fma_blocked_rn_sites']} "
        f"sfu={m['sfu_sites']}",
        f"  Findings  : {report['n_findings']} ({report['severity_counts']})",
    ]
    for f in report.get("findings", ()):
        lines.append(f"  - [{str(f['severity']).upper()}] {f['id']}: {f['evidence']}")
        lines.append(f"      Fix: {f['fix']}")
    return "\n".join(lines)
