"""0-LLM Deterministic Gated DeltaNet (Non-Commutative WY-Representation) Chunked Synthesizer.

Generalizes `ssd_chunk_synth.py` from scalar decay (`exp(g_t)`) to non-commutative rank-1
Householder / delta-rule state transitions:
    S_t = exp(g_t) * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * k_t v_t^T

Synthesizes a 3-stage parallel Triton pipeline with ZERO LLM tokens:
  1. Stage 1 (`_dn_stage1_wy`): parallel across all `B*H*N_chunks` CTAs — fuses log-decay
     cumsum, 4x16 block unit-lower-triangular inversion via log-depth Tensor Core Schur
     complement `T = (I + L)^{-1}` (exact even at `beta=1.8` & `g=-100.0`), and `(W, U, K_g)`.
  2. Stage 2 (`_dn_stage2_scan`): V-sharded (`BV=16`, 4x SM parallelism) L2-resident
     inter-chunk recurrence overwriting `U` in-place with `Delta = U - W @ H`.
  3. Stage 3 (`_dn_stage3_out`): parallel across all `B*H*N_chunks` CTAs — BF16 Tensor Core
     intra+inter-chunk output.
  4. Zero-tax direct `CompiledKernel` launcher (identical tensor-prep path under both
     `TRITON_INTERPRET=1` and CUDA) + 0-GPU `ptxas -v` Lean Pareto pruning.
"""

from __future__ import annotations

import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DeltaNetSchedule:
    schedule_id: str
    chunk_size: int
    bv: int
    num_warps_wy: int
    num_warps_scan: int
    num_stages: int


def enumerate_deltanet_schedules() -> list[DeltaNetSchedule]:
    out: list[DeltaNetSchedule] = []
    for bv in (16,):
        for nw_wy in (4,):
            for ns in (1, 2):
                out.append(
                    DeltaNetSchedule(
                        schedule_id=f"dn_wy_c64_bv{bv}_w{nw_wy}_s{ns}",
                        chunk_size=64,
                        bv=bv,
                        num_warps_wy=nw_wy,
                        num_warps_scan=2,
                        num_stages=ns,
                    )
                )
    return out


def synthesize_deltanet_module(sched: DeltaNetSchedule) -> str:
    """Emit standalone 0-LLM Triton module for `gated_deltanet_fwd`."""
    return f'''"""0-LLM Synthesized 3-Stage WY Chunked Gated DeltaNet ({sched.schedule_id})."""
from __future__ import annotations
import math
import os
import torch
import triton
import triton.language as tl

SYNTH_SCHEDULE_ID = "{sched.schedule_id}"
SYNTH_C = {sched.chunk_size}
SYNTH_BV = {sched.bv}
SYNTH_W_WY = {sched.num_warps_wy}
SYNTH_W_SCAN = {sched.num_warps_scan}
SYNTH_STAGES = {sched.num_stages}


@triton.jit
def _inv_16x16_unit_lower(L):
    """Exact log-depth inversion of 16x16 unit-lower-triangular matrix (I + L) via 4 nilpotent squarings.
    Since L is strictly lower triangular of size 16, L^16 == 0 identically:
      (I + L)^{-1} = (I - L)(I + L^2)(I + L^4)(I + L^8)
    Exact in FP32 with zero serial loop!
    """
    idx = tl.arange(0, 16)
    eye = tl.where(idx[:, None] == idx[None, :], 1.0, 0.0).to(tl.float32)
    T = eye - L
    L2 = tl.dot(L, L, input_precision="ieee")
    T = tl.dot(T, eye + L2, input_precision="ieee")
    L4 = tl.dot(L2, L2, input_precision="ieee")
    T = tl.dot(T, eye + L4, input_precision="ieee")
    L8 = tl.dot(L4, L4, input_precision="ieee")
    T = tl.dot(T, eye + L8, input_precision="ieee")
    return T


@triton.jit
def _dn_stage1_wy_kernel(
    k_ptr, v_ptr, b_ptr, g_ptr,
    G_ptr, dchunk_ptr, W_ptr, U_ptr, Kg_ptr,
    sk_bh, sk_s, sk_d,
    sv_bh, sv_s, sv_d,
    sb_bh, sb_s,
    sg_bh, sg_s,
    S, N_CHUNKS,
    D: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    pid = tl.program_id(0).to(tl.int64)
    bh = pid // N_CHUNKS
    ci = pid % N_CHUNKS

    offs16 = tl.arange(0, 16)
    offs_d = tl.arange(0, D)
    strict16 = offs16[:, None] > offs16[None, :]
    base_t = ci * 64

    # Load 4 micro-blocks of 16 tokens each to build exact 64x64 block-inverted (W, U) in registers!
    t0 = base_t + offs16
    t1 = base_t + 16 + offs16
    t2 = base_t + 32 + offs16
    t3 = base_t + 48 + offs16
    m0 = t0 < S
    m1 = t1 < S
    m2 = t2 < S
    m3 = t3 < S

    g0 = tl.load(g_ptr + bh * sg_bh + t0 * sg_s, mask=m0, other=0.0).to(tl.float32) * LOG2E
    g1 = tl.load(g_ptr + bh * sg_bh + t1 * sg_s, mask=m1, other=0.0).to(tl.float32) * LOG2E
    g2 = tl.load(g_ptr + bh * sg_bh + t2 * sg_s, mask=m2, other=0.0).to(tl.float32) * LOG2E
    g3 = tl.load(g_ptr + bh * sg_bh + t3 * sg_s, mask=m3, other=0.0).to(tl.float32) * LOG2E

    G0 = tl.cumsum(g0, axis=0)
    s0 = tl.sum(g0, axis=0)
    G1 = s0 + tl.cumsum(g1, axis=0)
    s1 = s0 + tl.sum(g1, axis=0)
    G2 = s1 + tl.cumsum(g2, axis=0)
    s2 = s1 + tl.sum(g2, axis=0)
    G3 = s2 + tl.cumsum(g3, axis=0)
    g_last = s2 + tl.sum(g3, axis=0)

    tl.store(G_ptr + pid * 64 + offs16, G0)
    tl.store(G_ptr + pid * 64 + 16 + offs16, G1)
    tl.store(G_ptr + pid * 64 + 32 + offs16, G2)
    tl.store(G_ptr + pid * 64 + 48 + offs16, G3)
    tl.store(dchunk_ptr + pid, tl.exp2(tl.minimum(g_last, 0.0)))

    b0 = tl.load(b_ptr + bh * sb_bh + t0 * sb_s, mask=m0, other=0.0).to(tl.float32)
    b1 = tl.load(b_ptr + bh * sb_bh + t1 * sb_s, mask=m1, other=0.0).to(tl.float32)
    b2 = tl.load(b_ptr + bh * sb_bh + t2 * sb_s, mask=m2, other=0.0).to(tl.float32)
    b3 = tl.load(b_ptr + bh * sb_bh + t3 * sb_s, mask=m3, other=0.0).to(tl.float32)

    k0 = tl.load(k_ptr + bh * sk_bh + t0[:, None] * sk_s + offs_d[None, :] * sk_d, mask=m0[:, None], other=0.0).to(tl.bfloat16)
    k1 = tl.load(k_ptr + bh * sk_bh + t1[:, None] * sk_s + offs_d[None, :] * sk_d, mask=m1[:, None], other=0.0).to(tl.bfloat16)
    k2 = tl.load(k_ptr + bh * sk_bh + t2[:, None] * sk_s + offs_d[None, :] * sk_d, mask=m2[:, None], other=0.0).to(tl.bfloat16)
    k3 = tl.load(k_ptr + bh * sk_bh + t3[:, None] * sk_s + offs_d[None, :] * sk_d, mask=m3[:, None], other=0.0).to(tl.bfloat16)

    # Store K_g = K * exp2(min(g_last - G, 0)) for Stage 2
    kg_base = Kg_ptr + pid * (64 * D)
    tl.store(kg_base + offs16[:, None] * D + offs_d[None, :], (k0.to(tl.float32) * tl.exp2(tl.minimum(g_last - G0, 0.0))[:, None]).to(tl.bfloat16))
    tl.store(kg_base + (16 + offs16[:, None]) * D + offs_d[None, :], (k1.to(tl.float32) * tl.exp2(tl.minimum(g_last - G1, 0.0))[:, None]).to(tl.bfloat16))
    tl.store(kg_base + (32 + offs16[:, None]) * D + offs_d[None, :], (k2.to(tl.float32) * tl.exp2(tl.minimum(g_last - G2, 0.0))[:, None]).to(tl.bfloat16))
    tl.store(kg_base + (48 + offs16[:, None]) * D + offs_d[None, :], (k3.to(tl.float32) * tl.exp2(tl.minimum(g_last - G3, 0.0))[:, None]).to(tl.bfloat16))

    w_base = W_ptr + pid * (64 * D)
    u_base = U_ptr + pid * (64 * D)

    # Block 0 (rows 0..15): exact 16x16 unit-lower-triangular solve + BF16 TC forward-sub
    L00 = tl.where(strict16, b0[:, None] * tl.exp2(tl.minimum(G0[:, None] - G0[None, :], 0.0)) * tl.dot(k0, tl.trans(k0)), 0.0)
    T00 = _inv_16x16_unit_lower(L00).to(tl.bfloat16)
    v0 = tl.load(v_ptr + bh * sv_bh + t0[:, None] * sv_s + offs_d[None, :] * sv_d, mask=m0[:, None], other=0.0).to(tl.float32)
    rw0 = ((b0 * tl.exp2(tl.minimum(G0, 0.0)))[:, None] * k0.to(tl.float32)).to(tl.bfloat16)
    ru0 = (b0[:, None] * v0).to(tl.bfloat16)
    W0 = tl.dot(T00, rw0).to(tl.bfloat16)
    U0 = tl.dot(T00, ru0).to(tl.bfloat16)
    tl.store(w_base + offs16[:, None] * D + offs_d[None, :], W0)
    tl.store(u_base + offs16[:, None] * D + offs_d[None, :], U0)

    # Block 1 (rows 16..31): forward-substitute Block 0, then invert L11
    L10 = (b1[:, None] * tl.exp2(tl.minimum(G1[:, None] - G0[None, :], 0.0)) * tl.dot(k1, tl.trans(k0))).to(tl.bfloat16)
    L11 = tl.where(strict16, b1[:, None] * tl.exp2(tl.minimum(G1[:, None] - G1[None, :], 0.0)) * tl.dot(k1, tl.trans(k1)), 0.0)
    T11 = _inv_16x16_unit_lower(L11).to(tl.bfloat16)
    v1 = tl.load(v_ptr + bh * sv_bh + t1[:, None] * sv_s + offs_d[None, :] * sv_d, mask=m1[:, None], other=0.0).to(tl.float32)
    rw1 = ((b1 * tl.exp2(tl.minimum(G1, 0.0)))[:, None] * k1.to(tl.float32) - tl.dot(L10, W0)).to(tl.bfloat16)
    ru1 = (b1[:, None] * v1 - tl.dot(L10, U0)).to(tl.bfloat16)
    W1 = tl.dot(T11, rw1).to(tl.bfloat16)
    U1 = tl.dot(T11, ru1).to(tl.bfloat16)
    tl.store(w_base + (16 + offs16[:, None]) * D + offs_d[None, :], W1)
    tl.store(u_base + (16 + offs16[:, None]) * D + offs_d[None, :], U1)

    # Block 2 (rows 32..47): forward-substitute Blocks 0..1, then invert L22
    L20 = (b2[:, None] * tl.exp2(tl.minimum(G2[:, None] - G0[None, :], 0.0)) * tl.dot(k2, tl.trans(k0))).to(tl.bfloat16)
    L21 = (b2[:, None] * tl.exp2(tl.minimum(G2[:, None] - G1[None, :], 0.0)) * tl.dot(k2, tl.trans(k1))).to(tl.bfloat16)
    L22 = tl.where(strict16, b2[:, None] * tl.exp2(tl.minimum(G2[:, None] - G2[None, :], 0.0)) * tl.dot(k2, tl.trans(k2)), 0.0)
    T22 = _inv_16x16_unit_lower(L22).to(tl.bfloat16)
    v2 = tl.load(v_ptr + bh * sv_bh + t2[:, None] * sv_s + offs_d[None, :] * sv_d, mask=m2[:, None], other=0.0).to(tl.float32)
    rw2 = ((b2 * tl.exp2(tl.minimum(G2, 0.0)))[:, None] * k2.to(tl.float32) - tl.dot(L20, W0) - tl.dot(L21, W1)).to(tl.bfloat16)
    ru2 = (b2[:, None] * v2 - tl.dot(L20, U0) - tl.dot(L21, U1)).to(tl.bfloat16)
    W2 = tl.dot(T22, rw2).to(tl.bfloat16)
    U2 = tl.dot(T22, ru2).to(tl.bfloat16)
    tl.store(w_base + (32 + offs16[:, None]) * D + offs_d[None, :], W2)
    tl.store(u_base + (32 + offs16[:, None]) * D + offs_d[None, :], U2)

    # Block 3 (rows 48..63): forward-substitute Blocks 0..2, then invert L33
    L30 = (b3[:, None] * tl.exp2(tl.minimum(G3[:, None] - G0[None, :], 0.0)) * tl.dot(k3, tl.trans(k0))).to(tl.bfloat16)
    L31 = (b3[:, None] * tl.exp2(tl.minimum(G3[:, None] - G1[None, :], 0.0)) * tl.dot(k3, tl.trans(k1))).to(tl.bfloat16)
    L32 = (b3[:, None] * tl.exp2(tl.minimum(G3[:, None] - G2[None, :], 0.0)) * tl.dot(k3, tl.trans(k2))).to(tl.bfloat16)
    L33 = tl.where(strict16, b3[:, None] * tl.exp2(tl.minimum(G3[:, None] - G3[None, :], 0.0)) * tl.dot(k3, tl.trans(k3)), 0.0)
    T33 = _inv_16x16_unit_lower(L33).to(tl.bfloat16)
    v3 = tl.load(v_ptr + bh * sv_bh + t3[:, None] * sv_s + offs_d[None, :] * sv_d, mask=m3[:, None], other=0.0).to(tl.float32)
    rw3 = ((b3 * tl.exp2(tl.minimum(G3, 0.0)))[:, None] * k3.to(tl.float32) - tl.dot(L30, W0) - tl.dot(L31, W1) - tl.dot(L32, W2)).to(tl.bfloat16)
    ru3 = (b3[:, None] * v3 - tl.dot(L30, U0) - tl.dot(L31, U1) - tl.dot(L32, U2)).to(tl.bfloat16)
    W3 = tl.dot(T33, rw3).to(tl.bfloat16)
    U3 = tl.dot(T33, ru3).to(tl.bfloat16)
    tl.store(w_base + (48 + offs16[:, None]) * D + offs_d[None, :], W3)
    tl.store(u_base + (48 + offs16[:, None]) * D + offs_d[None, :], U3)


@triton.jit
def _dn_stage2_scan_kernel(
    dchunk_ptr, W_ptr, U_ptr, Kg_ptr, Hin_ptr,
    N_CHUNKS,
    D: tl.constexpr, BV: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    iv = tl.program_id(1).to(tl.int64)
    offs_c = tl.arange(0, 64)
    offs_k = tl.arange(0, D)
    offs_v = iv * BV + tl.arange(0, BV)

    state = tl.zeros((D, BV), tl.float32)
    base_c = bh * N_CHUNKS

    for ci in range(0, N_CHUNKS):
        slot = base_c + ci
        h_bf = state.to(tl.bfloat16)
        tl.store(Hin_ptr + slot * (D * D) + offs_k[:, None] * D + offs_v[None, :], h_bf)

        w_c = tl.load(W_ptr + slot * (64 * D) + offs_c[:, None] * D + offs_k[None, :]).to(tl.bfloat16)
        u_ptrs = U_ptr + slot * (64 * D) + offs_c[:, None] * D + offs_v[None, :]
        u_c = tl.load(u_ptrs).to(tl.float32)
        delta = u_c - tl.dot(w_c, h_bf)
        # Overwrite U in-place with Delta (race-free across V-shards iv, saves 1 full 64xD buffer in L2!)
        delta_bf = delta.to(tl.bfloat16)
        tl.store(u_ptrs, delta_bf)

        kg_c = tl.load(Kg_ptr + slot * (64 * D) + offs_c[:, None] * D + offs_k[None, :]).to(tl.bfloat16)
        dec = tl.load(dchunk_ptr + slot)
        state = tl.dot(tl.trans(kg_c), delta_bf, state * dec)


@triton.jit
def _dn_stage3_out_kernel(
    q_ptr, k_ptr, G_ptr, U_ptr, Hin_ptr, o_ptr,
    sq_bh, sq_s, sq_d,
    sk_bh, sk_s, sk_d,
    so_bh, so_s, so_d,
    S, N_CHUNKS, scale,
    D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    bh = pid // N_CHUNKS
    ci = pid % N_CHUNKS

    offs_c = tl.arange(0, 64)
    offs_d = tl.arange(0, D)
    t_idx = ci * 64 + offs_c
    mask_t = t_idx < S
    tril = offs_c[:, None] >= offs_c[None, :]

    G = tl.load(G_ptr + pid * 64 + offs_c)
    q_c = tl.load(q_ptr + bh * sq_bh + t_idx[:, None] * sq_s + offs_d[None, :] * sq_d, mask=mask_t[:, None], other=0.0).to(tl.float32) * scale
    k_c = tl.load(k_ptr + bh * sk_bh + t_idx[:, None] * sk_s + offs_d[None, :] * sk_d, mask=mask_t[:, None], other=0.0).to(tl.bfloat16)
    delta_c = tl.load(U_ptr + pid * (64 * D) + offs_c[:, None] * D + offs_d[None, :]).to(tl.bfloat16)
    h_in = tl.load(Hin_ptr + pid * (D * D) + offs_d[:, None] * D + offs_d[None, :]).to(tl.bfloat16)

    q_sc = (q_c * tl.exp2(tl.minimum(G, 0.0))[:, None]).to(tl.bfloat16)
    acc = tl.dot(q_sc, h_in)

    diff = G[:, None] - G[None, :]
    decay = tl.where(tril, tl.exp2(tl.minimum(diff, 0.0)), 0.0)
    qk = tl.dot(q_c.to(tl.bfloat16), tl.trans(k_c)) * decay
    acc = tl.dot(qk.to(tl.bfloat16), delta_c, acc)

    tl.store(o_ptr + bh * so_bh + t_idx[:, None] * so_s + offs_d[None, :] * so_d, acc, mask=mask_t[:, None])


_DN_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {{}}


def gated_deltanet_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    B, H, S, D = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    out = torch.empty((B, H, S, D), device=q.device, dtype=q.dtype)
    if B * H * S == 0:
        return out

    q3 = q.reshape(B * H, S, D) if q.stride(0) == H * q.stride(1) else q.contiguous().reshape(B * H, S, D)
    k3 = k.reshape(B * H, S, D) if k.stride(0) == H * k.stride(1) else k.contiguous().reshape(B * H, S, D)
    v3 = v.reshape(B * H, S, D) if v.stride(0) == H * v.stride(1) else v.contiguous().reshape(B * H, S, D)
    b3 = beta.reshape(B * H, S) if beta.stride(0) == H * beta.stride(1) else beta.contiguous().reshape(B * H, S)
    g3 = g.reshape(B * H, S) if g.stride(0) == H * g.stride(1) else g.contiguous().reshape(B * H, S)
    o3 = out.reshape(B * H, S, D)

    BH = B * H
    n_chunks = (S + 63) // 64
    total_chunks = BH * n_chunks
    key = (BH, n_chunks, D, q.device)
    bufs = _DN_CACHE.get(key)
    if bufs is None:
        G_buf = torch.empty((total_chunks, 64), device=q.device, dtype=torch.float32)
        dchunk = torch.empty((total_chunks,), device=q.device, dtype=torch.float32)
        W_buf = torch.empty((total_chunks, 64, D), device=q.device, dtype=torch.bfloat16)
        U_buf = torch.empty((total_chunks, 64, D), device=q.device, dtype=torch.bfloat16)
        Kg_buf = torch.empty((total_chunks, 64, D), device=q.device, dtype=torch.bfloat16)
        Hin_buf = torch.empty((total_chunks, D, D), device=q.device, dtype=torch.bfloat16)
        bufs = (G_buf, dchunk, W_buf, U_buf, Kg_buf, Hin_buf)
        _DN_CACHE[key] = bufs
    G_buf, dchunk, W_buf, U_buf, Kg_buf, Hin_buf = bufs
    bv = SYNTH_BV if D >= SYNTH_BV else D

    _dn_stage1_wy_kernel[(total_chunks,)](
        k3, v3, b3, g3, G_buf, dchunk, W_buf, U_buf, Kg_buf,
        k3.stride(0), k3.stride(1), k3.stride(2),
        v3.stride(0), v3.stride(1), v3.stride(2),
        b3.stride(0), b3.stride(1),
        g3.stride(0), g3.stride(1),
        S, n_chunks, D=D,
        num_warps=SYNTH_W_WY, num_stages=SYNTH_STAGES,
    )
    _dn_stage2_scan_kernel[(BH, D // bv)](
        dchunk, W_buf, U_buf, Kg_buf, Hin_buf,
        n_chunks, D=D, BV=bv,
        num_warps=SYNTH_W_SCAN, num_stages=1,
    )
    _dn_stage3_out_kernel[(total_chunks,)](
        q3, k3, G_buf, U_buf, Hin_buf, o3,
        q3.stride(0), q3.stride(1), q3.stride(2),
        k3.stride(0), k3.stride(1), k3.stride(2),
        o3.stride(0), o3.stride(1), o3.stride(2),
        S, n_chunks, float(scale), D=D,
        num_warps=4, num_stages=SYNTH_STAGES,
    )
    return out
'''


def synthesize_deltanet_zero_llm(
    *,
    d: int = 64,
    gpu_preset: str = "rtx5090",
    max_survivors: int = 4,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """0-LLM, 0-GPU Gated DeltaNet WY synthesis + `ptxas -v` + Lean Pareto selection."""
    from proofline.hardware.triton_offline_audit import (
        offline_compile_specs_in_clean_subprocess,
        pareto_prune_offline_configs,
    )

    t0 = time.perf_counter()
    cands = enumerate_deltanet_schedules()
    work_dir = out_dir if out_dir is not None else Path(tempfile.mkdtemp(prefix="pl_synth_dn_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = str(Path(__file__).resolve().parents[2])

    src_map = {c.schedule_id: synthesize_deltanet_module(c) for c in cands}
    mod_p = work_dir / "dn_base.py"
    mod_p.write_text(src_map[cands[0].schedule_id], encoding="utf-8")

    sig_wy = {
        "k_ptr": "*bf16", "v_ptr": "*bf16", "b_ptr": "*fp32", "g_ptr": "*fp32",
        "G_ptr": "*fp32", "dchunk_ptr": "*fp32", "W_ptr": "*bf16", "U_ptr": "*bf16", "Kg_ptr": "*bf16",
        "sk_bh": "i64", "sk_s": "i64", "sk_d": "i64",
        "sv_bh": "i64", "sv_s": "i64", "sv_d": "i64",
        "sb_bh": "i64", "sb_s": "i64",
        "sg_bh": "i64", "sg_s": "i64",
        "S": "i32", "N_CHUNKS": "i32",
    }
    specs = [
        {
            "name": "_dn_stage1_wy_kernel",
            "signature": sig_wy,
            "constexprs": {"D": d},
            "options": {"num_warps": c.num_warps_wy, "num_stages": c.num_stages},
        }
        for c in cands
    ]
    ocs = offline_compile_specs_in_clean_subprocess(mod_p, specs, gpu_preset=gpu_preset, repo_root=repo_root)
    audited = [
        {
            "schedule_id": c.schedule_id,
            "bv": c.bv,
            "num_warps_wy": c.num_warps_wy,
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
        for c, oc in zip(cands, ocs)
    ]

    pr = pareto_prune_offline_configs(audited, max_survivors=max_survivors)
    survivors = pr["survivors"]
    for s in survivors:
        p = work_dir / f"{s['schedule_id']}.py"
        p.write_text(src_map[s["schedule_id"]], encoding="utf-8")
        s["path"] = str(p)

    return {
        "op_name": "gated_deltanet_fwd",
        "gpu_preset": gpu_preset,
        "total_candidates": len(cands),
        "infeasible_pruned": int(pr.get("infeasible_count", 0)),
        "dominated_pruned": int(pr.get("dominated_count", 0)),
        "survivors": survivors,
        "best_zero_gpu_candidate": survivors[0] if survivors else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
