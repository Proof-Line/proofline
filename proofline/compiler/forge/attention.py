"""Attention for kernel_forge."""

from __future__ import annotations

import math
from collections.abc import Mapping
from textwrap import indent
from typing import Any

from proofline._utils import ceil_div, strict_bool, strict_int
from proofline.compiler.forge.common import _register_option
from proofline.compiler.forge.launches import _emit_cuda_graph_wrapper
from proofline.config import effective_settings
from proofline.hardware.constraints import ConstraintIR
from proofline.scheduling.causal_tiles import _causal_qblock_kv_counts, attention_grid
from proofline.scheduling.defaults import INHERIT


def plan_attention_tiles(
    target: ConstraintIR,
    dtype: str | None,
    shape: Mapping[str, Any],
    max_registers: int,
    backend: str,
    top_k: int | None = None,
    max_workspace_bytes: int | None = None,
) -> dict[str, Any]:
    """Bind the head layout once for both the starter and its tuning moves."""
    from proofline.scheduling.attention import solve_attention_schedule

    defaults: Mapping[str, Any] = effective_settings("forge")

    def count(name: str) -> int:
        value: Any = shape.get(name)
        if value is None:
            value = defaults["heads" if name == "num_q_heads" else name]
        return strict_int(value, name, min_val=1)

    kv: Any = shape.get("num_kv_heads", defaults["kv_heads"])
    plan: dict[str, Any] = solve_attention_schedule(
        batch=count("batch"),
        num_q_heads=count("num_q_heads"),
        num_kv_heads=strict_int(kv, "num_kv_heads", min_val=1)
        if kv is not None
        else None,
        q_len=count("q_len"),
        kv_len=count("kv_len"),
        head_dim=count("head_dim"),
        # This emitter shares its D tile across dense Q, K and V.
        v_head_dim=None,
        mla_kv_lora_rank=None,
        paged_kv_block_size=None,
        causal=strict_bool(shape.get("causal", True), "causal"),
        causal_alignment=shape.get("causal_alignment", "bottom_right"),
        dtype=dtype,
        kv_dtype=None,
        device=target,
        max_regs_per_thread=max_registers,
        max_workspace_bytes=max_workspace_bytes,
        top_k=top_k if top_k is not None else INHERIT,
        backend="triton" if backend == "triton" else "model",
    )
    if backend == "triton":
        plan["problem"].update(
            padded_head_dim=plan["domain"]["padded_head_dim"],
            pack_decode=plan["phase"] == "decode",
        )
    return plan


def _attention_override(
    problem: Mapping[str, Any],
    selected: Mapping[str, Any],
    edits: Mapping[str, Any],
    warps: int,
) -> dict[str, Any]:
    """Only explicit starter edits may need template coordinates."""
    candidate: dict[str, Any] = dict(selected) or {
        "Br": 64,
        "Bc": 64,
        "num_warps": warps,
        "num_stages": 2,
        "split_kv": 1,
    }
    for key in ("Br", "Bc", "num_warps", "num_stages", "split_kv", "schedule_order"):
        if edits.get(key) is not None:
            candidate[key] = edits[key]
    if "Br" in edits or not selected:
        # A packed tile always belongs to one KV head. Recompute the packing
        # rather than reusing the original winner's head count after a resize.
        packed: int = max(1, int(candidate["Br"]) // problem["q_len"])
        candidate["gqa_packed_heads"] = (
            min(problem["gqa_group"], packed) if problem["pack_decode"] else 1
        )
    if edits.get("gqa_packed_heads") is not None:
        candidate["gqa_packed_heads"] = edits["gqa_packed_heads"]
    if int(candidate["split_kv"]) > 1:
        if edits.get("schedule_order") is None:
            candidate["schedule_order"] = "standard"
        candidate["schedule_kind"] = "flash_decoding_split_kv"
    else:
        candidate["schedule_kind"] = (
            "flash_attn_gqa_packed"
            if candidate["gqa_packed_heads"] > 1
            else "flash_attn_standard"
        )
    return candidate


def _attention_resources(
    plan: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, int] | None:
    """Recover a tuning move's own allocation from its correlated window."""
    domain: Mapping[str, Any] = plan["domain"]
    problem: Mapping[str, Any] = plan["problem"]
    split: int = int(candidate["split_kv"])
    stages: int = int(candidate["num_stages"])
    warps: int = int(candidate["num_warps"])
    if split not in domain["splits"] or stages < 1:
        return None
    if domain["stages"] != "derive" and stages not in domain["stages"]:
        return None
    visible, prune = attention_grid(
        problem["q_len"], problem["kv_len"], problem["causal"], problem["causal_alignment"]
    )
    if candidate.get("schedule_order") == "persistent_zigzag_causal" and (
        split > 1 or plan["phase"] == "decode" or not prune
    ):
        return None
    for window in domain["windows"]:
        if any(
            window[key] != candidate[key] for key in ("Br", "Bc", "gqa_packed_heads")
        ):
            continue
        panels: int = ceil_div(visible, window["Bc"])
        if (
            split > window["max_split_kv"]
            or warps not in window["warps"]
            or stages > min(window["max_stages"], ceil_div(panels, split))
        ):
            return None
        workspace: int = 0
        if split > 1:
            # Mutating either tile dimension changes the compact causal
            # prefixes. Use this trial's masked rows, not the winner's.
            rows: int = _causal_qblock_kv_counts(
                problem["q_len"],
                visible,
                window["Br"],
                window["Bc"],
                prune,
                split,
            )["merge_active_rows_shards"]
            workspace = (
                rows
                * problem["batch"]
                * problem["num_q_heads"]
                * 4
                * (problem["v_head_dim"] + 1)
            )
        return {
            "shared_bytes": math.ceil(
                window["fixed_shared_bytes"] + stages * window["stage_bytes"]
            ),
            "registers": window["registers"][window["warps"].index(warps)],
            "workspace_bytes": workspace,
        }
    return None


def _render_attention_triton(
    prob: Mapping[str, Any],
    bs: Mapping[str, Any],
    include_wrapper: bool,
    *,
    maxnreg: int | None = None,
    workspace_limit_bytes: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
) -> str:
    """Emit packed GQA, round-robin KV shards and paired causal query blocks."""
    ov: Mapping[str, Any] = config_overrides or {}
    fast: bool = bool(ov.get("fast_math_sfu", False))
    fp32_accum: bool = bool(ov.get("fp32_accum", True))
    allow_tf32: bool | None = ov.get("allow_tf32")
    acc_type: str = "tl.float32" if fp32_accum else "tl.float16"
    if prob["dtype"] == "fp64":
        acc_type = "tl.float64"
    dot_precision: str = ""
    if allow_tf32 is False or (allow_tf32 is None and prob["dtype"] == "fp32"):
        dot_precision = ", input_precision='ieee'"
    elif allow_tf32:
        dot_precision = ", input_precision='tf32'"
    br: int = int(bs["Br"])
    bc: int = int(bs["Bc"])
    warps: int = int(bs["num_warps"])
    stages: int = int(bs["num_stages"])
    register_flag: str = _register_option(maxnreg)
    splits: int = int(bs["split_kv"])
    packed: int = int(bs.get("gqa_packed_heads", 1))
    paired: bool = bs.get("schedule_order") == "persistent_zigzag_causal"
    d: int = int(prob["head_dim"])
    hd: int = int(prob["padded_head_dim"])
    causal: bool = bool(prob["causal"])
    top_left: bool = causal and prob["causal_alignment"] == "top_left"
    # The kernel can also be called with a different Q:K ratio; bind the
    # same block grid as attention_grid at each launch, before allocation.
    grid_setup: str = (
        "prune = Q <= KV\n    KV = min(Q, KV)" if top_left else f"prune = {causal}"
    )
    predicate: str = (
        "keep = keep & (n[None, :] <= row[:, None])" if top_left
        else "if CAUSAL:\n                keep = keep & (n[None, :] <= row[:, None] + kv_len - q_len)"
    )
    exp: str = "tl.exp2" if fast else "tl.exp"
    log: str = "tl.log2" if fast else "tl.log"
    scale: str = "sm_scale * 1.4426950408889634" if fast else "sm_scale"
    wrapper: str = (
        ("\n\n" + _emit_cuda_graph_wrapper("FlashAttnDecode", True))
        if include_wrapper
        else ""
    )
    merge: str = _merge_source(exp) if splits > 1 else ""
    parts: str = "parts" if splits > 1 else "1"
    issue: str = f"""    grid = (B * Hkv * triton.cdiv(group, packed) * tasks * {parts},)
    proofline_flash_attn_kernel[grid](
        q, k, v, o, partial, normalizer, slots,
        1.0 / math.sqrt(D), Hq, Q, KV, group,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(),
        BR={br}, BC={bc}, D_ACTUAL={d}, HEAD_DIM={hd}, CAUSAL=prune,
        PACKED=packed, SPLITS={parts}, PAIRED={paired}, num_warps={warps}, num_stages={stages}{register_flag},
    )"""
    launch: str = "    partial, normalizer, slots = o, o, 0\n" + issue
    store: str = """        out_pos = batch * stride_ob + head * stride_oh + row * stride_om
        tl.store(o_ptr + out_pos[:, None] + col[None, :] * stride_od, out, mask=q_mask)"""
    if splits > 1:
        # Skip exactly the empty causal prefixes counted by the scheduler.
        # Both stages address the same compact row-shard workspace.
        store = f"""        if SPLITS == 1:
{indent(store, "    ")}
        elif shard * BC < hi:
            prefix, first = _shard_offset(shard, q_len, kv_len, BR, BC, CAUSAL)
            slot = (batch * n_q_heads + head) * slots + prefix + row - first
            tl.store(partial + slot[:, None] * D_ACTUAL + col[None, :], out, mask=q_mask)
            lse = tl.where(l_i > 0.0, m_i + {log}(tl.maximum(l_i, 1.0)), -float('inf'))
            tl.store(normalizer + slot, lse, mask=valid)"""
        launch = f"""    # Retain the selected shard count when the live batch grows, reusing
    # one compact FP32 workspace for successive batch slices on this stream.
    slots = _workspace_rows(Q, KV, {br}, {bc}, {splits}, prune)
    bytes_per_sample = Hq * slots * (D + 1) * 4
    workspace_limit = {workspace_limit_bytes}
    chunk = B if workspace_limit is None else min(B, workspace_limit // bytes_per_sample)
    if chunk:
        parts = {splits}
        partial = torch.empty((chunk * Hq, slots, D), device=q.device, dtype=torch.float32)
        normalizer = torch.empty((chunk * Hq, slots), device=q.device, dtype=torch.float32)
    else:
        # A longer sequence or more heads can make one sample too large.
        # Give each query block one owner and store directly into the output.
        chunk, parts = B, 1
        partial, normalizer, slots = o, o, 0

    def launch_batch(q, k, v, o, B):
{indent(issue, "    ")}
        if parts > 1:
            proofline_flash_attn_merge[(B * Hq * blocks,)](
                partial, normalizer, o, slots, Hq, Q, KV, *o.stride(),
                BR={br}, BC={bc}, D_ACTUAL={d}, HEAD_DIM={hd}, CAUSAL=prune,
                SPLITS={splits}, MERGE_ROWS=min({br}, triton.next_power_of_2(Q)),
                num_warps={warps}, num_stages=1{register_flag},
            )

    if chunk == B:
        launch_batch(q, k, v, o, B)
    else:
        for start in range(0, B, chunk):
            stop = min(start + chunk, B)
            launch_batch(q[start:stop], k[start:stop], v[start:stop], o[start:stop], stop - start)"""
    return f'''"""Proofline Forge Attention (Br={br}, Bc={bc}, split_kv={splits}, packed_heads={packed},
warps={warps}, stages={stages}, causal={causal}, alignment={prob["causal_alignment"]}, paired={paired},
fp32_accum={fp32_accum}, fast_math_sfu={fast})."""
import math
import torch
import triton
import triton.language as tl
{merge}

@triton.jit
def proofline_flash_attn_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr, partial, normalizer, slots,
    sm_scale, n_q_heads, q_len, kv_len, gqa_group,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    BR: tl.constexpr, BC: tl.constexpr, D_ACTUAL: tl.constexpr, HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr, PACKED: tl.constexpr, SPLITS: tl.constexpr, PAIRED: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    shard = pid % SPLITS
    blocks = tl.cdiv(q_len, BR)
    empty = tl.maximum(0, q_len - kv_len) // BR if CAUSAL else 0
    tasks = empty + tl.cdiv(blocks - empty, 2) if PAIRED else blocks
    task = (pid // SPLITS) % tasks
    group = (pid // SPLITS) // tasks
    packs = tl.cdiv(gqa_group, PACKED)
    kv_heads = n_q_heads // gqa_group
    kv_head = (group // packs) % kv_heads
    batch = (group // packs) // kv_heads
    first_head = kv_head * gqa_group + (group % packs) * PACKED
    lane = tl.arange(0, BR)
    col = tl.max_contiguous(tl.arange(0, HEAD_DIM), HEAD_DIM)
    d_mask = col[None, :] < D_ACTUAL
    k_base = k_ptr + batch * stride_kb + kv_head * stride_kh
    v_base = v_ptr + batch * stride_vb + kv_head * stride_vh
    # Pair only nonempty blocks. A middle singleton and each all-zero
    # block have one pass, so every logical output row has a single writer.
    partner = blocks - 1 - (task - empty)
    passes = 1 + ((task >= empty) & (task < partner)).to(tl.int32) if PAIRED else 1
    for part in range(passes):
        block = tl.where(part == 0, task, partner) if PAIRED else task
        if PACKED > 1:
            segment = lane // q_len
            row = lane % q_len
            head = first_head + segment
            valid = (segment < PACKED) & (head < (kv_head + 1) * gqa_group)
        else:
            row = block * BR + lane
            head = first_head
            valid = row < q_len
        hi = tl.maximum(0, tl.minimum(kv_len, (block + 1) * BR + kv_len - q_len)) if CAUSAL else kv_len
        q_mask = valid[:, None] & d_mask
        q_pos = batch * stride_qb + head * stride_qh + row * stride_qm
        # A row bound keeps the load predicate vector-valued even when
        # the whole shard is empty. The output mask still covers every row.
        read_rows = tl.where(shard * BC < hi, q_len, 0)
        q = tl.load(q_ptr + q_pos[:, None] + col[None, :] * stride_qd,
                    mask=q_mask & (row[:, None] < read_rows), other=0.0)
        m_i = tl.full([BR], -float('inf'), dtype=tl.float32)
        l_i = tl.zeros([BR], dtype=tl.float32)
        acc = tl.zeros([BR, HEAD_DIM], dtype={acc_type})
        qk_scale = {scale}
        for start_n in range(shard * BC, hi, BC * SPLITS):
            n = start_n + tl.arange(0, BC)
            mask = (n[:, None] < kv_len) & d_mask
            k = tl.load(k_base + n[:, None] * stride_kn + col[None, :] * stride_kd, mask=mask, other=0.0)
            v = tl.load(v_base + n[:, None] * stride_vn + col[None, :] * stride_vd, mask=mask, other=0.0)
            qk = tl.dot(q, tl.trans(k), out_dtype={acc_type}{dot_precision}).to(tl.float32) * qk_scale
            keep = n[None, :] < kv_len
            {predicate}
            qk = tl.where(keep, qk, -float('inf'))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m_ij = tl.where(m_ij > -float('inf'), m_ij, 0.0)
            p = {exp}(qk - safe_m_ij[:, None])
            alpha = {exp}(m_i - safe_m_ij)
            acc = tl.dot(p.to(v.dtype), v, (acc * alpha[:, None]).to({acc_type}), out_dtype={acc_type}{dot_precision})
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_ij
        out = acc / tl.maximum(l_i[:, None], 1.0)
{store}


def launch_proofline_flash_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    B, Hq, Q, D = q.shape
    _, Hkv, KV, _ = k.shape
    if q.numel() == 0:
        return torch.empty_like(q)
    if D != {d} or k.shape != v.shape or k.shape[0] != B or k.shape[3] != D or not Hkv or Hq % Hkv:
        raise ValueError("Expected grouped dense Q/K/V with head width {d}")
    if not KV:
        return torch.zeros_like(q)
    o = torch.empty_like(q)
    group = Hq // Hkv
    packed = min({packed}, group, max(1, {br} // Q))
    blocks = triton.cdiv(Q, {br})
    {grid_setup}
    empty = max(0, Q - KV) // {br} if prune else 0
    tasks = empty + triton.cdiv(blocks - empty, 2) if {paired} else blocks
{launch}
    return o
{wrapper}'''


def _merge_source(exp: str) -> str:
    return f"""

def _workspace_rows(queries, keys, br, bc, splits, causal):
    # A shard owns only the rows whose query block can reach its first KV tile.
    count = min(splits, triton.cdiv(keys, bc))
    if not causal or queries <= br:
        return queries * count
    return sum(queries - max(0, queries - keys + s * bc) // br * br for s in range(count))


@triton.jit
def _shard_offset(s, queries, keys, BR: tl.constexpr, BC: tl.constexpr, CAUSAL: tl.constexpr):
    if not CAUSAL:
        return s * queries, tl.full((), 0, tl.int64)
    # Prefix of max(0, floor((Q-K+t*BC)/BR)) over t < s. Binary tiles are
    # nested, so the positive tail is an arithmetic series or a staircase.
    delta = queries - keys
    skip = tl.minimum(s, tl.maximum(0, BR - delta + BC - 1) // BC)
    count = s - skip
    base = tl.maximum(0, delta + skip * BC)
    if BC >= BR:
        omitted = count * (base // BR) + (BC // BR) * count * (count - 1) // 2
    else:
        steps: tl.constexpr = BR // BC
        a = base // BC
        b = a + count
        lo = a // steps
        hi = b // steps
        omitted = steps * (hi * (hi - 1) - lo * (lo - 1)) // 2 + hi * (b % steps) - lo * (a % steps)
    first = tl.maximum(0, delta + s * BC) // BR * BR
    return s * queries - omitted * BR, first


@triton.jit
def proofline_flash_attn_merge(
    partial, normalizer, o_ptr, slots, heads, queries, keys,
    stride_ob, stride_oh, stride_om, stride_od,
    BR: tl.constexpr, BC: tl.constexpr, D_ACTUAL: tl.constexpr, HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr, SPLITS: tl.constexpr, MERGE_ROWS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    blocks = tl.cdiv(queries, BR)
    bh = pid // blocks
    block = pid % blocks
    row = block * BR + tl.arange(0, MERGE_ROWS)
    col = tl.arange(0, HEAD_DIM)
    valid = row < queries
    mask = valid[:, None] & (col[None, :] < D_ACTUAL)
    high = tl.maximum(0, tl.minimum(keys, (block + 1) * BR + keys - queries)) if CAUSAL else keys
    count = tl.minimum(SPLITS, tl.cdiv(high, BC))
    m = tl.full([MERGE_ROWS], -float('inf'), dtype=tl.float32)
    total = tl.zeros([MERGE_ROWS], dtype=tl.float32)
    acc = tl.zeros([MERGE_ROWS, HEAD_DIM], dtype=tl.float32)
    prefix = bh * slots
    for s in range(count):
        first = tl.maximum(0, queries - keys + s * BC) // BR * BR if CAUSAL else 0
        slot = prefix + row - first
        lse = tl.load(normalizer + slot, mask=valid, other=-float('inf'))
        value = tl.load(partial + slot[:, None] * D_ACTUAL + col[None, :], mask=mask, other=0.0)
        next_m = tl.maximum(m, lse)
        safe = tl.where(next_m > -float('inf'), next_m, 0.0)
        left = {exp}(m - safe)
        right = {exp}(lse - safe)
        acc = acc * left[:, None] + value * right[:, None]
        total = total * left + right
        m = next_m
        prefix += queries - first
    out = acc / tl.maximum(total[:, None], 1.0)
    position = (bh // heads) * stride_ob + (bh % heads) * stride_oh + row * stride_om
    tl.store(o_ptr + position[:, None] + col[None, :] * stride_od, out, mask=mask)
"""
