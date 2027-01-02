"""0-LLM Deterministic Chunkwise Gated Linear Attention / Mamba-2 SSD Synthesizer.

Synthesizes Triton kernels for P6 (`gated_linear_attention`) with ZERO LLM tokens:
  - Exploits associative affine state-space chunking (FlashLinearAttention / Mamba-2 SSD):
      * `parallel_3stage`: saturates all SMs (`B*H*n_chunks` parallel CTAs) by splitting into
        (1) chunk local state `dH` (BF16 Tensor Core `tl.dot`),
        (2) L2-resident inter-chunk affine state recurrence scan `H <- H * exp(g_last) + dH`,
        (3) `B*H*n_chunks` parallel Tensor Core inter+intra chunk output!
      * `fused_1cta`: single-kernel chunkwise scan (zero intermediate state traffic, optimal for large `B*H`).
  - Log-space causal decay stability: `tl.where(i >= j, tl.exp(tl.minimum(G_i - G_j, 0.0)), 0.0)`
    is 100% immune to `g_t = -100.0` hard resets (zero `0/0` or `Inf*0` NaN).
  - Supports arbitrary non-multiple sequence length `S`, arbitrary non-contiguous strides,
    zero runtime `@triton.autotune`, and 0-GPU `ptxas -v` + Lean Pareto pruning.
"""

from __future__ import annotations

import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SsdSchedule:
    schedule_id: str
    family: str  # "parallel_3stage" | "fused_1cta"
    chunk_size: int
    num_warps: int
    num_stages: int


def enumerate_ssd_schedules() -> list[SsdSchedule]:
    out: list[SsdSchedule] = []
    for cs in (64,):
        for nw in (4, 8):
            for ns in (1, 2):
                out.append(SsdSchedule(f"ssd_p3_c{cs}_w{nw}_s{ns}", "parallel_3stage", cs, nw, ns))
        for nw in (4, 8):
            out.append(SsdSchedule(f"ssd_f1_c{cs}_w{nw}_s2", "fused_1cta", cs, nw, 2))
    return out


def synthesize_ssd_module(sched: SsdSchedule) -> str:
    """Emit standalone 0-LLM Triton module for `gated_linear_attention`."""
    if sched.family == "fused_1cta":
        return f'''"""0-LLM Synthesized Fused-1CTA Chunked Gated Linear Attention ({sched.schedule_id})."""
from __future__ import annotations
import math
import os
import torch
import triton
import triton.language as tl

SYNTH_SCHEDULE_ID = "{sched.schedule_id}"
SYNTH_CHUNK = {sched.chunk_size}
SYNTH_WARPS = {sched.num_warps}
SYNTH_STAGES = {sched.num_stages}

@triton.jit
def _ssd_fused_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, o_ptr,
    sq_bh, sq_s, sq_d,
    sk_bh, sk_s, sk_d,
    sv_bh, sv_s, sv_d,
    sg_bh, sg_s,
    so_bh, so_s, so_d,
    S, scale,
    C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, C)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)
    tril = offs_c[:, None] >= offs_c[None, :]

    state = tl.zeros((DK, DV), tl.float32)
    n_chunks = (S + C - 1) // C

    for ci in range(0, n_chunks):
        t_idx = ci * C + offs_c
        mask_t = t_idx < S
        g_c = tl.load(g_ptr + bh * sg_bh + t_idx * sg_s, mask=mask_t, other=0.0).to(tl.float32)
        G = tl.cumsum(g_c, axis=0)
        q_c = tl.load(q_ptr + bh * sq_bh + t_idx[:, None] * sq_s + offs_k[None, :] * sq_d, mask=mask_t[:, None], other=0.0).to(tl.float32) * scale
        k_c = tl.load(k_ptr + bh * sk_bh + t_idx[:, None] * sk_s + offs_k[None, :] * sk_d, mask=mask_t[:, None], other=0.0).to(tl.float32)
        v_c = tl.load(v_ptr + bh * sv_bh + t_idx[:, None] * sv_s + offs_v[None, :] * sv_d, mask=mask_t[:, None], other=0.0).to(tl.float32)

        q_scaled = (q_c * tl.exp(G)[:, None]).to(tl.bfloat16)
        inter = tl.dot(q_scaled, state.to(tl.bfloat16))

        diff = G[:, None] - G[None, :]
        decay = tl.where(tril, tl.exp(tl.minimum(diff, 0.0)), 0.0)
        qk = tl.dot(q_c.to(tl.bfloat16), tl.trans(k_c.to(tl.bfloat16))) * decay
        intra = tl.dot(qk.to(tl.bfloat16), v_c.to(tl.bfloat16))

        tl.store(o_ptr + bh * so_bh + t_idx[:, None] * so_s + offs_v[None, :] * so_d, inter + intra, mask=mask_t[:, None])

        g_last = tl.sum(g_c, axis=0)
        k_dec = (k_c * tl.exp(tl.minimum(g_last - G, 0.0))[:, None]).to(tl.bfloat16)
        state = state * tl.exp(g_last) + tl.dot(tl.trans(k_dec), v_c.to(tl.bfloat16))


def gated_linear_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, scale: float | None = None
) -> torch.Tensor:
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(DK)
    out = torch.empty((B, H, S, DV), device=q.device, dtype=q.dtype)
    if B * H * S == 0:
        return out
    q3 = q.reshape(B * H, S, DK) if q.stride(0) == H * q.stride(1) else q.contiguous().reshape(B * H, S, DK)
    k3 = k.reshape(B * H, S, DK) if k.stride(0) == H * k.stride(1) else k.contiguous().reshape(B * H, S, DK)
    v3 = v.reshape(B * H, S, DV) if v.stride(0) == H * v.stride(1) else v.contiguous().reshape(B * H, S, DV)
    g3 = g.reshape(B * H, S) if g.stride(0) == H * g.stride(1) else g.contiguous().reshape(B * H, S)
    o3 = out.reshape(B * H, S, DV)
    _ssd_fused_kernel[(B * H,)](
        q3, k3, v3, g3, o3,
        q3.stride(0), q3.stride(1), q3.stride(2),
        k3.stride(0), k3.stride(1), k3.stride(2),
        v3.stride(0), v3.stride(1), v3.stride(2),
        g3.stride(0), g3.stride(1),
        o3.stride(0), o3.stride(1), o3.stride(2),
        S, float(scale), C=SYNTH_CHUNK, DK=DK, DV=DV,
        num_warps=SYNTH_WARPS, num_stages=SYNTH_STAGES,
    )
    return out
'''

    # Parallel 3-stage SSD (saturates all SMs across B*H*n_chunks!)
    return f'''"""0-LLM Synthesized 3-Stage Parallel SSD Chunked Gated Linear Attention ({sched.schedule_id})."""
from __future__ import annotations
import math
import os
import torch
import triton
import triton.language as tl

SYNTH_SCHEDULE_ID = "{sched.schedule_id}"
SYNTH_CHUNK = {sched.chunk_size}
SYNTH_WARPS = {sched.num_warps}
SYNTH_STAGES = {sched.num_stages}

@triton.jit
def _ssd_stage1_local_state(
    k_ptr, v_ptr, g_ptr,
    G_ptr, glast_ptr, dH_ptr,
    sk_bh, sk_s, sk_d,
    sv_bh, sv_s, sv_d,
    sg_bh, sg_s,
    S, N_CHUNKS,
    C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    pid = tl.program_id(0).to(tl.int64)
    bh = pid // N_CHUNKS
    ci = pid % N_CHUNKS

    offs_c = tl.arange(0, C)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)
    t_idx = ci * C + offs_c
    mask_t = t_idx < S

    g_c = tl.load(g_ptr + bh * sg_bh + t_idx * sg_s, mask=mask_t, other=0.0).to(tl.float32)
    G = tl.cumsum(g_c, axis=0)
    g_last = tl.sum(g_c, axis=0)

    tl.store(G_ptr + pid * C + offs_c, G)
    tl.store(glast_ptr + pid, g_last)

    k_c = tl.load(k_ptr + bh * sk_bh + t_idx[:, None] * sk_s + offs_k[None, :] * sk_d, mask=mask_t[:, None], other=0.0).to(tl.float32)
    v_c = tl.load(v_ptr + bh * sv_bh + t_idx[:, None] * sv_s + offs_v[None, :] * sv_d, mask=mask_t[:, None], other=0.0).to(tl.bfloat16)
    k_dec = (k_c * tl.exp2(tl.minimum(g_last - G, 0.0) * LOG2E)[:, None]).to(tl.bfloat16)
    dh = tl.dot(tl.trans(k_dec), v_c)
    tl.store(dH_ptr + pid * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :], dh.to(tl.bfloat16))


@triton.jit
def _ssd_stage2_state_scan(
    glast_ptr, dH_ptr, Hin_ptr,
    N_CHUNKS,
    DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    bh = tl.program_id(0).to(tl.int64)
    v_blk = tl.program_id(1).to(tl.int64)
    offs_k = tl.arange(0, DK)
    offs_v = v_blk * BV + tl.arange(0, BV)
    state = tl.zeros((DK, BV), tl.float32)
    base_c = bh * N_CHUNKS

    for ci in range(0, N_CHUNKS):
        slot = base_c + ci
        ptrs = slot * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]
        tl.store(Hin_ptr + ptrs, state.to(tl.bfloat16))
        g_last = tl.load(glast_ptr + slot)
        dh = tl.load(dH_ptr + ptrs).to(tl.float32)
        state = state * tl.exp2(g_last * LOG2E) + dh


@triton.jit
def _ssd_stage3_output(
    q_ptr, k_ptr, v_ptr, G_ptr, Hin_ptr, o_ptr,
    sq_bh, sq_s, sq_d,
    sk_bh, sk_s, sk_d,
    sv_bh, sv_s, sv_d,
    so_bh, so_s, so_d,
    S, N_CHUNKS, scale,
    C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    pid = tl.program_id(0).to(tl.int64)
    bh = pid // N_CHUNKS
    ci = pid % N_CHUNKS

    offs_c = tl.arange(0, C)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)
    t_idx = ci * C + offs_c
    mask_t = t_idx < S
    tril = offs_c[:, None] >= offs_c[None, :]

    G = tl.load(G_ptr + pid * C + offs_c)
    q_c = tl.load(q_ptr + bh * sq_bh + t_idx[:, None] * sq_s + offs_k[None, :] * sq_d, mask=mask_t[:, None], other=0.0).to(tl.float32) * scale
    k_c = tl.load(k_ptr + bh * sk_bh + t_idx[:, None] * sk_s + offs_k[None, :] * sk_d, mask=mask_t[:, None], other=0.0).to(tl.bfloat16)
    v_c = tl.load(v_ptr + bh * sv_bh + t_idx[:, None] * sv_s + offs_v[None, :] * sv_d, mask=mask_t[:, None], other=0.0).to(tl.bfloat16)
    h_in = tl.load(Hin_ptr + pid * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]).to(tl.bfloat16)

    q_scaled = (q_c * tl.exp2(G * LOG2E)[:, None]).to(tl.bfloat16)
    inter = tl.dot(q_scaled, h_in)

    diff = G[:, None] - G[None, :]
    decay = tl.where(tril, tl.exp2(tl.minimum(diff, 0.0) * LOG2E), 0.0)
    qk = tl.dot(q_c.to(tl.bfloat16), tl.trans(k_c)) * decay
    intra = tl.dot(qk.to(tl.bfloat16), v_c)

    tl.store(o_ptr + bh * so_bh + t_idx[:, None] * so_s + offs_v[None, :] * so_d, inter + intra, mask=mask_t[:, None])


_SSD_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {{}}


def gated_linear_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, scale: float | None = None
) -> torch.Tensor:
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(DK)
    out = torch.empty((B, H, S, DV), device=q.device, dtype=q.dtype)
    if B * H * S == 0:
        return out

    q3 = q.reshape(B * H, S, DK) if q.stride(0) == H * q.stride(1) else q.contiguous().reshape(B * H, S, DK)
    k3 = k.reshape(B * H, S, DK) if k.stride(0) == H * k.stride(1) else k.contiguous().reshape(B * H, S, DK)
    v3 = v.reshape(B * H, S, DV) if v.stride(0) == H * v.stride(1) else v.contiguous().reshape(B * H, S, DV)
    g3 = g.reshape(B * H, S) if g.stride(0) == H * g.stride(1) else g.contiguous().reshape(B * H, S)
    o3 = out.reshape(B * H, S, DV)

    BH = B * H
    n_chunks = (S + SYNTH_CHUNK - 1) // SYNTH_CHUNK
    total_chunks = BH * n_chunks
    key = (BH, n_chunks, DK, DV, q.device)
    bufs = _SSD_CACHE.get(key)
    if bufs is None:
        G_buf = torch.empty((total_chunks, SYNTH_CHUNK), device=q.device, dtype=torch.float32)
        glast_buf = torch.empty((total_chunks,), device=q.device, dtype=torch.float32)
        dH_buf = torch.empty((total_chunks, DK, DV), device=q.device, dtype=torch.bfloat16)
        Hin_buf = torch.empty((total_chunks, DK, DV), device=q.device, dtype=torch.bfloat16)
        bufs = (G_buf, glast_buf, dH_buf, Hin_buf)
        _SSD_CACHE[key] = bufs
    G_buf, glast_buf, dH_buf, Hin_buf = bufs
    bv = 16 if DV >= 32 else DV

    _ssd_stage1_local_state[(total_chunks,)](
        k3, v3, g3, G_buf, glast_buf, dH_buf,
        k3.stride(0), k3.stride(1), k3.stride(2),
        v3.stride(0), v3.stride(1), v3.stride(2),
        g3.stride(0), g3.stride(1),
        S, n_chunks, C=SYNTH_CHUNK, DK=DK, DV=DV,
        num_warps=SYNTH_WARPS, num_stages=SYNTH_STAGES,
    )
    _ssd_stage2_state_scan[(BH, DV // bv)](
        glast_buf, dH_buf, Hin_buf, n_chunks, DK=DK, DV=DV, BV=bv,
        num_warps=2, num_stages=1,
    )
    _ssd_stage3_output[(total_chunks,)](
        q3, k3, v3, G_buf, Hin_buf, o3,
        q3.stride(0), q3.stride(1), q3.stride(2),
        k3.stride(0), k3.stride(1), k3.stride(2),
        v3.stride(0), v3.stride(1), v3.stride(2),
        o3.stride(0), o3.stride(1), o3.stride(2),
        S, n_chunks, float(scale), C=SYNTH_CHUNK, DK=DK, DV=DV,
        num_warps=SYNTH_WARPS, num_stages=SYNTH_STAGES,
    )
    return out
'''


def synthesize_ssd_zero_llm(
    *,
    dk: int = 64,
    dv: int = 64,
    gpu_preset: str = "rtx5090",
    max_survivors: int = 4,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """0-LLM, 0-GPU SSD Chunked Recurrence synthesis + `ptxas -v` + Lean Pareto selection."""
    from proofline.hardware.triton_offline_audit import (
        offline_compile_specs_in_clean_subprocess,
        pareto_prune_offline_configs,
    )

    t0 = time.perf_counter()
    cands = enumerate_ssd_schedules()
    work_dir = out_dir if out_dir is not None else Path(tempfile.mkdtemp(prefix="pl_synth_ssd_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = str(Path(__file__).resolve().parents[2])

    src_map = {c.schedule_id: synthesize_ssd_module(c) for c in cands}
    groups: dict[tuple[str, int], list[SsdSchedule]] = {}
    for c in cands:
        groups.setdefault((c.family, c.chunk_size), []).append(c)

    def _audit_grp(item: tuple[tuple[str, int], list[SsdSchedule]]) -> list[dict[str, Any]]:
        (fam, cs), grp = item
        mod_p = work_dir / f"{fam}_c{cs}.py"
        mod_p.write_text(src_map[grp[0].schedule_id], encoding="utf-8")
        if fam == "parallel_3stage":
            sig = {
                "q_ptr": "*bf16", "k_ptr": "*bf16", "v_ptr": "*bf16", "G_ptr": "*fp32", "Hin_ptr": "*bf16", "o_ptr": "*bf16",
                "sq_bh": "i64", "sq_s": "i64", "sq_d": "i64",
                "sk_bh": "i64", "sk_s": "i64", "sk_d": "i64",
                "sv_bh": "i64", "sv_s": "i64", "sv_d": "i64",
                "so_bh": "i64", "so_s": "i64", "so_d": "i64",
                "S": "i32", "N_CHUNKS": "i32", "scale": "fp32",
            }
            kname = "_ssd_stage3_output"
        else:
            sig = {
                "q_ptr": "*bf16", "k_ptr": "*bf16", "v_ptr": "*bf16", "g_ptr": "*fp32", "o_ptr": "*bf16",
                "sq_bh": "i64", "sq_s": "i64", "sq_d": "i64",
                "sk_bh": "i64", "sk_s": "i64", "sk_d": "i64",
                "sv_bh": "i64", "sv_s": "i64", "sv_d": "i64",
                "sg_bh": "i64", "sg_s": "i64",
                "so_bh": "i64", "so_s": "i64", "so_d": "i64",
                "S": "i32", "scale": "fp32",
            }
            kname = "_ssd_fused_kernel"
        specs = [
            {
                "name": kname,
                "signature": sig,
                "constexprs": {"C": cs, "DK": dk, "DV": dv},
                "options": {"num_warps": c.num_warps, "num_stages": c.num_stages},
            }
            for c in grp
        ]
        ocs = offline_compile_specs_in_clean_subprocess(mod_p, specs, gpu_preset=gpu_preset, repo_root=repo_root)
        return [
            {
                "schedule_id": c.schedule_id,
                "family": c.family,
                "chunk_size": c.chunk_size,
                "num_warps": c.num_warps,
                "num_stages": c.num_stages,
                "ok": bool(oc.get("ok")),
                "n_regs": oc.get("n_regs"),
                "n_spills": oc.get("n_spills"),
                "spill_bytes": oc.get("spill_bytes"),
                "shared_bytes": oc.get("shared_bytes"),
                "active_ctas_per_sm": oc.get("active_ctas_per_sm"),
                "warp_occupancy_pct": oc.get("warp_occupancy_pct"),
                "limiter": oc.get("limiter"),
                "error": oc.get("error"),
            }
            for c, oc in zip(grp, ocs)
        ]

    audited: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(2, len(groups))) as ex:
        for rows in ex.map(_audit_grp, list(groups.items())):
            audited.extend(rows)

    survivors: list[dict[str, Any]] = []
    inf_n = dom_n = 0
    for (fam, cs), grp in groups.items():
        gids = {c.schedule_id for c in grp}
        pr = pareto_prune_offline_configs([a for a in audited if a["schedule_id"] in gids], max_survivors=2)
        inf_n += int(pr.get("infeasible_count", 0))
        dom_n += int(pr.get("dominated_count", 0))
        survivors.extend(pr["survivors"])

    survivors.sort(key=lambda r: (0 if r["family"] == "parallel_3stage" else 1, int(r.get("n_spills") or 0), -(int(r.get("active_ctas_per_sm") or 0))))
    survivors = survivors[:max_survivors]
    for s in survivors:
        p = work_dir / f"{s['schedule_id']}.py"
        p.write_text(src_map[s["schedule_id"]], encoding="utf-8")
        s["path"] = str(p)

    return {
        "op_name": "gated_linear_attention",
        "gpu_preset": gpu_preset,
        "total_candidates": len(cands),
        "infeasible_pruned": inf_n,
        "dominated_pruned": dom_n,
        "survivors": survivors,
        "best_zero_gpu_candidate": survivors[0] if survivors else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
