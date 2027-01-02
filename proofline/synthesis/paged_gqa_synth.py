"""0-LLM Deterministic Paged KV-Cache GQA Decode Synthesizer (Broadcast Reuse + Split-KV Monoid Merge).

Synthesizes Triton kernels for P5 (`paged_gqa_decode`) with ZERO LLM tokens:
  - GQA KV-head broadcast reuse: 1 CTA processes all `G = H_q // H_kv` query heads together,
    reading `k_cache` and `v_cache` ONLY ONCE per KV head (eliminates 4x HBM amplification).
  - Adaptive Split-KV associative online-softmax monoid `(m, l, acc)` merge across `SPLIT_K`
    CTAs per `(b, h_kv)` to saturate all SMs under extreme context-length skew (e.g. 2x8192 + 4x0).
  - Strict poisoned block-table safety (`p < n_pages` guaranteed -> never reads `-999999`)
    and exact `0.0` output on `context_len == 0`.
  - Pruned on pure CPU via 0-GPU `triton.compile` + `ptxas -v` + Lean Pareto dominance.
"""

from __future__ import annotations

import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PagedGqaSchedule:
    schedule_id: str
    split_k: int
    num_warps: int
    num_stages: int
    use_dot: bool  # True -> BF16 tl.dot (G padded to 16), False -> FP32 elementwise broadcast


def enumerate_paged_gqa_schedules(*, max_len: int = 8192) -> list[PagedGqaSchedule]:
    splits = (4, 8, 16, 32) if max_len >= 4096 else (1, 4, 8)
    out: list[PagedGqaSchedule] = []
    for sp in splits:
        for nw in (2, 4):
            for ns in (1, 2):
                out.append(PagedGqaSchedule(f"gqa_dot_sp{sp}_w{nw}_s{ns}", split_k=sp, num_warps=nw, num_stages=ns, use_dot=True))
    # Also include 1-pass (no split) baseline for small/uniform batches
    out.append(PagedGqaSchedule("gqa_dot_sp1_w4_s2", split_k=1, num_warps=4, num_stages=2, use_dot=True))
    return out


def synthesize_paged_gqa_module(sched: PagedGqaSchedule) -> str:
    """Deterministically emit standalone Triton module for `paged_gqa_decode`."""
    return f'''"""0-LLM Synthesized Paged GQA Decode Kernel ({sched.schedule_id})."""
from __future__ import annotations
import math
import os
import torch
import triton
import triton.language as tl

SYNTH_SCHEDULE_ID = "{sched.schedule_id}"
SYNTH_SPLIT_K = {sched.split_k}
SYNTH_NUM_WARPS = {sched.num_warps}
SYNTH_NUM_STAGES = {sched.num_stages}

@triton.jit
def _paged_gqa_part_kernel(
    q_ptr, k_ptr, v_ptr, bt_ptr, cl_ptr,
    pm_ptr, pl_ptr, po_ptr,
    sq_b, sq_h, sq_d,
    sk_p, sk_h, sk_t, sk_d,
    sv_p, sv_h, sv_t, sv_d,
    sbt_b, sbt_p, scl_b,
    scale_log2,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    SPLIT_K: tl.constexpr,
    IS_CONTIG_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    b = pid // H_KV
    hkv = pid % H_KV

    L = tl.load(cl_ptr + b * scl_b).to(tl.int32)
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d = tl.arange(0, D)

    part_slot = (pid * SPLIT_K + sp) * G
    if L <= 0:
        tl.store(pm_ptr + part_slot + offs_g, tl.full((G_PAD,), -float("inf"), tl.float32), mask=mask_g)
        tl.store(pl_ptr + part_slot + offs_g, tl.zeros((G_PAD,), tl.float32), mask=mask_g)
        return

    n_pages = (L + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (n_pages + SPLIT_K - 1) // SPLIT_K
    p_start = sp * pages_per_split
    p_end = tl.minimum(n_pages, p_start + pages_per_split)

    if p_start >= p_end:
        tl.store(pm_ptr + part_slot + offs_g, tl.full((G_PAD,), -float("inf"), tl.float32), mask=mask_g)
        tl.store(pl_ptr + part_slot + offs_g, tl.zeros((G_PAD,), tl.float32), mask=mask_g)
        return

    # Load G query heads for this KV head ONCE into registers (G_PAD, D)
    hq_base = hkv * G
    q_d_off = offs_d[None, :] if IS_CONTIG_D else offs_d[None, :] * sq_d
    q_ptrs = q_ptr + b * sq_b + (hq_base + offs_g[:, None]) * sq_h + q_d_off
    q_tile = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0).to(tl.bfloat16)

    offs_p = tl.arange(0, PAGE_SIZE)
    m_i = tl.full((G_PAD,), -float("inf"), tl.float32)
    l_i = tl.zeros((G_PAD,), tl.float32)
    acc = tl.zeros((G_PAD, D), tl.float32)

    k_d_off = offs_d[None, :] if IS_CONTIG_D else offs_d[None, :] * sk_d
    v_d_off = offs_d[None, :] if IS_CONTIG_D else offs_d[None, :] * sv_d

    for p in range(p_start, p_end):
        phys = tl.load(bt_ptr + b * sbt_b + p * sbt_p).to(tl.int64)
        tok_idx = p * PAGE_SIZE + offs_p
        mask_t = tok_idx < L

        k_ptrs = k_ptr + phys * sk_p + hkv * sk_h + offs_p[:, None] * sk_t + k_d_off
        v_ptrs = v_ptr + phys * sv_p + hkv * sv_h + offs_p[:, None] * sv_t + v_d_off
        k_tile = tl.load(k_ptrs, mask=mask_t[:, None], other=0.0).to(tl.bfloat16)
        v_tile = tl.load(v_ptrs, mask=mask_t[:, None], other=0.0).to(tl.bfloat16)

        # GQA shared Tensor Core dot: (G_PAD, D) @ (D, PAGE_SIZE) -> (G_PAD, PAGE_SIZE)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
        scores = tl.where(mask_t[None, :], scores, -float("inf"))

        m_blk = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp2(m_i - m_new)
        p_exp = tl.where(mask_t[None, :], tl.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        acc = tl.dot(p_exp.to(tl.bfloat16), v_tile, acc * alpha[:, None])
        m_i = m_new

    tl.store(pm_ptr + part_slot + offs_g, m_i, mask=mask_g)
    tl.store(pl_ptr + part_slot + offs_g, l_i, mask=mask_g)
    po_ptrs = po_ptr + (part_slot + offs_g[:, None]) * D + offs_d[None, :]
    tl.store(po_ptrs, acc, mask=mask_g[:, None])


@triton.jit
def _paged_gqa_merge_kernel(
    pm_ptr, pl_ptr, po_ptr, cl_ptr, out_ptr,
    scl_b, so_b, so_h, so_d,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    SPLIT_K: tl.constexpr,
    IS_CONTIG_D: tl.constexpr,
):
    bhq = tl.program_id(0).to(tl.int64)
    b = bhq // (H_KV * G)
    hq = bhq % (H_KV * G)
    hkv = hq // G
    g_local = hq % G
    pid_kv = b * H_KV + hkv

    offs_d = tl.arange(0, D)
    o_d_off = offs_d if IS_CONTIG_D else offs_d * so_d
    out_ptrs = out_ptr + b * so_b + hq * so_h + o_d_off

    L = tl.load(cl_ptr + b * scl_b).to(tl.int32)
    if L <= 0:
        tl.store(out_ptrs, tl.zeros((D,), tl.float32))
        return

    m_acc = -float("inf")
    l_acc = 0.0
    o_acc = tl.zeros((D,), tl.float32)

    for sp in range(0, SPLIT_K):
        slot = (pid_kv * SPLIT_K + sp) * G + g_local
        m_s = tl.load(pm_ptr + slot)
        l_s = tl.load(pl_ptr + slot)
        if l_s > 0.0:
            o_s = tl.load(po_ptr + slot * D + offs_d)
            m_new = tl.maximum(m_acc, m_s)
            w_old = tl.exp2(m_acc - m_new)
            w_new = tl.exp2(m_s - m_new)
            l_acc = l_acc * w_old + l_s * w_new
            o_acc = o_acc * w_old + o_s * w_new
            m_acc = m_new

    out_val = tl.where(l_acc > 0.0, o_acc / l_acc, 0.0)
    tl.store(out_ptrs, out_val)


_PART_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {{}}


def paged_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    B, H_q, D = q.shape
    _, H_kv, page_size, _ = k_cache.shape
    G = H_q // H_kv
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    out = torch.empty((B, H_q, D), device=q.device, dtype=q.dtype)
    if B == 0:
        return out
    g_pad = max(16, triton.next_power_of_2(G))
    split_k = SYNTH_SPLIT_K
    key = (B, H_kv, G, D, split_k, q.device)
    bufs = _PART_CACHE.get(key)
    if bufs is None:
        pm = torch.empty((B * H_kv * split_k * G,), device=q.device, dtype=torch.float32)
        pl = torch.empty((B * H_kv * split_k * G,), device=q.device, dtype=torch.float32)
        po = torch.empty((B * H_kv * split_k * G, D), device=q.device, dtype=torch.float32)
        bufs = (pm, pl, po)
        _PART_CACHE[key] = bufs
    pm, pl, po = bufs
    is_contig_d = bool(q.stride(2) == 1 and k_cache.stride(3) == 1 and v_cache.stride(3) == 1 and out.stride(2) == 1)
    scale_log2 = float(scale) * 1.4426950408889634

    _paged_gqa_part_kernel[(B * H_kv, split_k)](
        q, k_cache, v_cache, block_tables, context_lens,
        pm, pl, po,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        block_tables.stride(0), block_tables.stride(1), context_lens.stride(0),
        scale_log2,
        H_KV=H_kv, G=G, G_PAD=g_pad, PAGE_SIZE=page_size, D=D, SPLIT_K=split_k, IS_CONTIG_D=is_contig_d,
        num_warps=SYNTH_NUM_WARPS, num_stages=SYNTH_NUM_STAGES,
    )
    _paged_gqa_merge_kernel[(B * H_q,)](
        pm, pl, po, context_lens, out,
        context_lens.stride(0), out.stride(0), out.stride(1), out.stride(2),
        H_KV=H_kv, G=G, D=D, SPLIT_K=split_k, IS_CONTIG_D=is_contig_d,
        num_warps=2, num_stages=1,
    )
    return out
'''


def synthesize_paged_gqa_zero_llm(
    *,
    h_kv: int = 8,
    group_size: int = 4,
    page_size: int = 16,
    head_dim: int = 128,
    max_len: int = 8192,
    gpu_preset: str = "rtx5090",
    max_survivors: int = 5,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """0-LLM, 0-GPU Paged GQA synthesis + `ptxas -v` + Lean Pareto selection."""
    from proofline.hardware.triton_offline_audit import (
        offline_compile_specs_in_clean_subprocess,
        pareto_prune_offline_configs,
    )

    t0 = time.perf_counter()
    cands = enumerate_paged_gqa_schedules(max_len=max_len)
    work_dir = out_dir if out_dir is not None else Path(tempfile.mkdtemp(prefix="pl_synth_gqa_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = str(Path(__file__).resolve().parents[2])
    g_pad = max(16, 1 << (group_size - 1).bit_length())

    groups: dict[int, list[PagedGqaSchedule]] = {}
    src_map: dict[str, str] = {}
    for c in cands:
        src_map[c.schedule_id] = synthesize_paged_gqa_module(c)
        groups.setdefault(c.split_k, []).append(c)

    def _audit_grp(item: tuple[int, list[PagedGqaSchedule]]) -> list[dict[str, Any]]:
        sp, grp = item
        mod_p = work_dir / f"gqa_sp{sp}.py"
        mod_p.write_text(src_map[grp[0].schedule_id], encoding="utf-8")
        sig = {
            "q_ptr": "*bf16", "k_ptr": "*bf16", "v_ptr": "*bf16", "bt_ptr": "*i32", "cl_ptr": "*i32",
            "pm_ptr": "*fp32", "pl_ptr": "*fp32", "po_ptr": "*fp32",
            "sq_b": "i64", "sq_h": "i64", "sq_d": "i64",
            "sk_p": "i64", "sk_h": "i64", "sk_t": "i64", "sk_d": "i64",
            "sv_p": "i64", "sv_h": "i64", "sv_t": "i64", "sv_d": "i64",
            "sbt_b": "i64", "sbt_p": "i64", "scl_b": "i64",
            "scale_log2": "fp32",
        }
        specs = [
            {
                "name": "_paged_gqa_part_kernel",
                "signature": sig,
                "constexprs": {
                    "H_KV": h_kv, "G": group_size, "G_PAD": g_pad,
                    "PAGE_SIZE": page_size, "D": head_dim, "SPLIT_K": sp, "IS_CONTIG_D": True,
                },
                "options": {"num_warps": c.num_warps, "num_stages": c.num_stages},
            }
            for c in grp
        ]
        ocs = offline_compile_specs_in_clean_subprocess(mod_p, specs, gpu_preset=gpu_preset, repo_root=repo_root)
        return [
            {
                "schedule_id": c.schedule_id,
                "split_k": c.split_k,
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
    with ThreadPoolExecutor(max_workers=min(4, len(groups))) as ex:
        for rows in ex.map(_audit_grp, list(groups.items())):
            audited.extend(rows)

    survivors: list[dict[str, Any]] = []
    inf_n = dom_n = 0
    for sp, grp in groups.items():
        gids = {c.schedule_id for c in grp}
        pr = pareto_prune_offline_configs([a for a in audited if a["schedule_id"] in gids], max_survivors=1)
        inf_n += int(pr.get("infeasible_count", 0))
        dom_n += int(pr.get("dominated_count", 0))
        survivors.extend(pr["survivors"])

    survivors.sort(key=lambda r: (int(r.get("n_spills") or 0), -(int(r.get("active_ctas_per_sm") or 0)), -int(r["split_k"])))
    survivors = survivors[:max_survivors]
    for s in survivors:
        p = work_dir / f"{s['schedule_id']}.py"
        p.write_text(src_map[s["schedule_id"]], encoding="utf-8")
        s["path"] = str(p)

    return {
        "op_name": "paged_gqa_decode",
        "gpu_preset": gpu_preset,
        "total_candidates": len(cands),
        "infeasible_pruned": inf_n,
        "dominated_pruned": dom_n,
        "survivors": survivors,
        "best_zero_gpu_candidate": survivors[0] if survivors else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
