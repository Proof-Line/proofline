"""Attention geometry selection, resource accounting and reporting."""

from __future__ import annotations

import sys
from typing import Any, get_args

from proofline._native import attention_search, codegen, nongemm, occupancy
from proofline._utils import ceil_div as _ceil_div
from proofline._utils import require_pos_int as _require_pos_int
from proofline.hardware.arch_specs import (
    ArchCapability,
    get_arch_capability,
    recommend_async_pipeline_note,
)
from proofline.hardware.constraints import ConstraintIR, _host_device
from proofline.hardware.devices import GPU
from proofline.host.operators import Attention as AttentionShape
from proofline.host.operators import activation_bytes, activation_spelling
from proofline.scheduling.attention_cost import (
    AttentionBatch,
    AttentionWork,
    LaunchDomain,
    Tile,
)
from proofline.scheduling.causal_tiles import (
    _exact_causal_active_pairs,
    attention_grid,
)
from proofline.scheduling.defaults import (
    INHERIT,
    Default,
    ScheduleDefaults,
    workspace_budget,
    workspace_domain,
)
from proofline.scheduling.layout_analyzer import (
    analyze_smem_bank_conflicts,
)
from proofline.scheduling.non_gemm_common import (
    _assert_finite_json,
    _cached_plan,
    _require_bool,
    _require_str,
    _safe_float,
    _safe_fsum,
    _strip_private,
    _validate_device_numbers,
    schedule_target,
)
from proofline.scheduling.nongemm_policy import Attention, explicit, resolve_policy
from proofline.scheduling.policies import DotBackend
from proofline.scheduling.tight_bounds import (
    mixed_precision_online_sdpa_io,
    sdpa_backward_online_io,
    sdpa_unified_spill_io,
    sram_split_bilinear_min_rate,
)


def _audit_smem_matrix_layout(rows: int, cols: int, elem_bytes: int, dev: GPU) -> dict[str, Any]:
    """Audit column-access SMEM bank layout and verify final padded/swizzled conflict-free status."""
    eb: int = max(1, int(elem_bytes))
    vec_b: int = eb
    for cand_v in (16, 8, 4, 2, 1):
        if cand_v >= eb and (cand_v % eb == 0) and (cand_v // eb) <= cols:
            vec_b = cand_v
            break
    base: dict[str, Any] = analyze_smem_bank_conflicts(
        rows,
        cols,
        eb,
        access_mode="col",
        vec_bytes=vec_b,
        device=dev,
    )
    swiz_fix: dict[str, Any] | None = base.get("xor_swizzle_fix")
    if isinstance(swiz_fix, dict) and bool(swiz_fix.get("conflict_free")):
        cp: dict[str, Any] = swiz_fix.get("cute_params") or {}
        return {
            "uses_swizzle": True,
            "pad_elems": 0,
            "conflict_free": True,
            "desc": f"Swizzle<{cp.get('B', 0)},{cp.get('M', 0)},{cp.get('S', 0)}>",
        }
    if bool(base.get("conflict_free")):
        return {
            "uses_swizzle": False,
            "pad_elems": 0,
            "conflict_free": True,
            "desc": "none",
        }
    pad_fix: dict[str, Any] | None = base.get("padding_fix")
    if isinstance(pad_fix, dict) and int(pad_fix.get("pad_elems") or 0) > 0:
        pad_elems: int = int(pad_fix["pad_elems"])
        return {
            "uses_swizzle": False,
            "pad_elems": pad_elems,
            "conflict_free": bool(pad_fix.get("conflict_free")),
            "desc": f"pad+{pad_elems}e",
        }
    return {
        "uses_swizzle": False,
        "pad_elems": 0,
        "conflict_free": False,
        "desc": "none",
    }


def solve_attention_schedule(
    *,
    batch: int | Default = INHERIT,
    num_q_heads: int | Default = INHERIT,
    q_len: int | Default = INHERIT,
    kv_len: int | Default = INHERIT,
    head_dim: int | Default = INHERIT,
    num_kv_heads: int | None | Default = INHERIT,
    v_head_dim: int | None | Default = INHERIT,
    causal: bool | Default = INHERIT,
    causal_alignment: str = "bottom_right",
    policy: str | Default = INHERIT,
    dtype: Any = None,
    kv_dtype: Any | None | Default = INHERIT,
    device: GPU | ConstraintIR | str | None = None,
    mla_kv_lora_rank: int | None | Default = INHERIT,
    mla_rope_dim: int | Default = INHERIT,
    paged_kv_block_size: int | None | Default = INHERIT,
    top_k: int | Default = INHERIT,
    max_regs_per_thread: int | Default = INHERIT,
    max_workspace_bytes: int | None = None,
    target_name: str = "attention",
    backend: DotBackend = "model",
) -> dict[str, Any]:
    """Competitively search FlashAttention / GQA / MLA / FlashDecoding tile & split-KV schedules."""
    defaults: ScheduleDefaults = ScheduleDefaults()
    if backend not in get_args(DotBackend):
        raise ValueError("attention backend must be 'model' or 'triton'")
    num_kv_heads = defaults.optional("kv_heads", num_kv_heads)
    v_head_dim = defaults.optional("v_head_dim", v_head_dim)
    mla_kv_lora_rank = defaults.optional("mla_rank", mla_kv_lora_rank)
    paged_kv_block_size = defaults.optional("paged_kv_block", paged_kv_block_size)
    if causal is INHERIT:
        causal = defaults.values["causal"]
    if kv_dtype is INHERIT:
        kv_dtype = defaults.values["kv_dtype"]
    b_i: int = defaults.count("batch", batch)
    hq_i: int = defaults.count("heads", num_q_heads, "num_q_heads")
    ql_i: int = defaults.count("q_len", q_len)
    kvl_i: int = defaults.count("kv_len", kv_len)
    d_qk_in: int = defaults.count("head_dim", head_dim)
    d_v_in: int = _require_pos_int(v_head_dim if v_head_dim is not None else d_qk_in, "v_head_dim")
    causal_b: bool = _require_bool(causal, "causal")
    top_k_i: int = defaults.count("top_k", top_k)
    max_regs_i: int = defaults.count("max_regs", max_regs_per_thread, "max_regs_per_thread")
    tgt_str: str = _require_str(target_name, "target_name")

    mla_rank_i: int | None
    if mla_kv_lora_rank is not None:
        mla_rank_i = _require_pos_int(mla_kv_lora_rank, "mla_kv_lora_rank")
        mla_rope_i: int = defaults.count("mla_rope_dim", mla_rope_dim)
        # Absorbed latent MLA contract: all Q heads share 1 compressed KV latent head of dim (r + d_rope), V dim = r
        hkv_i: int = 1
        d_qk: int = mla_rank_i + mla_rope_i
        d_v: int = mla_rank_i
    else:
        mla_rank_i = None
        mla_rope_i = 0
        hkv_i = _require_pos_int(num_kv_heads if num_kv_heads is not None else hq_i, "num_kv_heads")
        if hq_i % hkv_i != 0:
            raise ValueError(f"num_q_heads ({hq_i}) must be divisible by num_kv_heads ({hkv_i})")
        d_qk = d_qk_in
        d_v = d_v_in

    page_blk_i: int | None = (
        _require_pos_int(paged_kv_block_size, "paged_kv_block_size")
        if paged_kv_block_size is not None
        else None
    )

    spelling: str = str(defaults.dtype(dtype))
    ir: ConstraintIR = schedule_target(device, defaults, spelling)
    spelling = activation_spelling(ir, spelling)
    report: dict[str, Any] = _solve_attention_schedule_impl(
        resolve_policy(defaults.policy("attention", policy), Attention),
        AttentionShape(b_i, hq_i, hkv_i, ql_i, kvl_i, d_qk, d_v, causal_b, causal_alignment, mla_rank_i, mla_rope_i),
        page_blk_i,
        spelling,
        str(kv_dtype) if kv_dtype is not None else None,
        ir,
        top_k_i,
        max_regs_i,
        workspace_budget(max_workspace_bytes),
        tgt_str,
        backend,
    )
    # Equivalent constraint revisions may have distinct presentation names.
    report["device"] = ir.profile.name
    return report


@_cached_plan
def _solve_attention_schedule_impl(
    policy: Attention,
    shape: AttentionShape,
    page_blk_i: int | None,
    spelling: str,
    kv_dtype: str | None,
    ir: ConstraintIR,
    top_k_i: int,
    max_regs_i: int,
    max_workspace_bytes: int | None,
    tgt_str: str,
    backend: DotBackend,
) -> dict[str, Any]:
    b_i, hq_i, hkv_i = shape.batch, shape.num_q_heads, shape.num_kv_heads
    ql_i, kvl_i = shape.q_len, shape.kv_len
    d_qk, d_v = shape.head_dim, shape.v_head_dim
    causal_b, causal_alignment = shape.causal, shape.causal_alignment
    mla_rank_i, mla_rope_i = shape.mla_kv_lora_rank, shape.mla_rope_dim
    mla_contract: str | None = "absorbed_latent_attention(excludes_up_down_projections)" if mla_rank_i else None
    dev: GPU = _host_device(ir)
    cap: ArchCapability = get_arch_capability(dev)
    limits: occupancy.Limits = ir.limits
    dk: str = ir.canonical_format(spelling)
    kv_dk: str = ir.canonical_format(kv_dtype) if kv_dtype is not None else dk
    instruction: dict[str, Any] = ir.instruction(spelling)
    atom_k: int = instruction["atom"][2]
    emitted: tuple[int, int] | None = None
    restriction: str = ""
    if backend == "triton":
        if mla_rank_i or page_blk_i or d_qk != d_v or dk != kv_dk:
            raise ValueError("Triton attention requires dense Q, K and V with equal head widths and dtype")
        physical_bytes: int = attention_search.emitted_element_bytes(dk)
        if not physical_bytes:
            raise ValueError(f"No direct Triton attention pointer type for {dk}")
        restriction = codegen.fx_target_restriction(
            ir, dk, True, dk == "tf32", dk == "fp8" and ir.profile.vendor.lower() == "nvidia"
        )
        minimum: int = max(atom_k, 32 if physical_bytes == 1 else 16)
        emitted = (1 << (max(minimum, d_qk) - 1).bit_length(), physical_bytes)
    b_q: float = _safe_float(activation_bytes(ir, dk), "b_q")
    b_kv: float = _safe_float(activation_bytes(ir, kv_dk), "b_kv")
    if b_q < 1.0 or b_kv < 1.0:
        raise ValueError(
            f"Sub-byte packed attention dtype ({dk}/{kv_dk}) requires explicit dequant kernel modeling."
        )
    n_sm, f_tc, f_fp32, f_sfu, bw, tau_g_s, l2_b = _validate_device_numbers(dev, dk)

    gqa_group: int = hq_i // hkv_i
    machine: nongemm.Machine = nongemm.Machine(f_tc, f_fp32, f_sfu, bw, tau_g_s, n_sm)
    is_decode: bool = ql_i <= policy.decode_max_rows
    variant: str = (
        "mla"
        if mla_rank_i is not None
        else ("mqa" if hkv_i == 1 and hq_i > 1 else ("gqa" if gqa_group > 1 else "mha"))
    )

    logical_kv: int = kvl_i
    kvl_i, prune = attention_grid(ql_i, logical_kv, causal_b, causal_alignment)
    active_pairs, causal_row_imbalance_x = _exact_causal_active_pairs(
        ql_i, logical_kv, causal_b, causal_alignment
    )
    qk_flops: float = _safe_float(2 * b_i * hq_i * active_pairs * d_qk, "qk_flops")
    pv_flops: float = _safe_float(2 * b_i * hq_i * active_pairs * d_v, "pv_flops")
    total_mma_flops: float = _safe_float(qk_flops + pv_flops, "total_mma_flops")
    base_exp2_ops: float = _safe_float(b_i * hq_i * active_pairs, "base_exp2_ops")

    # Unify masked-Q reading contract across compulsory floor, non-split, and split-KV:
    # suffix-aligned leading empty rows never need to read Q from HBM,
    # while output O still accounts for writing the full output tensor.
    active_q_rows: int = min(ql_i, kvl_i) if prune else ql_i
    q_compulsory_bytes: float = (
        _safe_float(b_i * hq_i * active_q_rows * d_qk, "q_active_elems") * b_q
    )
    o_bytes: float = _safe_float(b_i * hq_i * ql_i * d_v, "o_elems") * b_q
    if mla_rank_i is not None:
        kv_bytes_per_pos: float = _safe_float(mla_rank_i + mla_rope_i, "mla_kv_dim") * b_kv
        kv_comp_bytes: float = _safe_float(b_i * kvl_i, "mla_kv_pos") * kv_bytes_per_pos
    else:
        kv_bytes_per_pos = _safe_float(d_qk + d_v, "kv_dim") * b_kv
        kv_comp_bytes = _safe_float(b_i * hkv_i * kvl_i, "kv_pos") * kv_bytes_per_pos
    q_comp_total: float = _safe_fsum([q_compulsory_bytes, kv_comp_bytes, o_bytes], "q_comp_total")
    t_lb_s: float = max(total_mma_flops / f_tc, base_exp2_ops / f_sfu, q_comp_total / bw, tau_g_s)

    async_copy: bool = cap.has_cp_async or cap.has_tma
    inputs: dict[str, tuple[int, ...]] = {
        "rows": explicit(policy.decode_rows if is_decode else policy.rows),
        "columns": explicit(policy.decode_columns if is_decode else policy.columns),
        "splits": explicit(policy.decode_splits if is_decode else policy.splits),
        "warps": explicit(policy.decode_warps if is_decode and not cap.has_wgmma else policy.warps),
        "stages": explicit(policy.async_stages if async_copy else policy.sync_stages),
    }
    can_overlap_sfu_hw: bool = bool(cap.has_wgmma or cap.has_tcgen05)
    batch: AttentionBatch = AttentionBatch(
        ql_i, kvl_i, d_qk, b_i * hq_i, b_i * hkv_i, gqa_group, n_sm, prune, is_decode, page_blk_i
    )
    launch: LaunchDomain = LaunchDomain(
        inputs["warps"],
        inputs["stages"],
        policy.async_barrier_bytes if async_copy else policy.sync_barrier_bytes,
        l2_b,
        max_regs_i,
        can_overlap_sfu_hw,
        atom_k,
        async_copy,
        not (inputs["rows"] and inputs["columns"] and inputs["splits"]),
        emitted,
        ir.profile.usable_vram_bytes(),
    )
    work: AttentionWork = AttentionWork(
        query_width=d_qk,
        value_width=d_v,
        query_bytes=b_q,
        kv_bytes=b_kv,
        mma_work=total_mma_flops,
        useful_pairs=base_exp2_ops,
        compulsory_kv=kv_comp_bytes,
        output_bytes=o_bytes,
        floor=t_lb_s,
        paged=page_blk_i is not None,
        latent=mla_rank_i is not None,
    )
    request: attention_search.Search = attention_search.Search(
        machine, limits, policy, launch, work, max_workspace_bytes
    )
    br_opts, bc_opts, minimum_bytes = request.axes(batch, inputs["rows"], inputs["columns"])
    if restriction:
        br_opts, bc_opts = [], []
    # The physical envelope bounds bank audits. Padded K/V storage then
    # determines the precise stage interval for each tile and KV shard.
    k_cols: int = emitted[0] if emitted else d_qk
    b_kv_i: int = emitted[1] if emitted else round(b_kv)
    k_bank_cache: dict[int, dict[str, Any]] = {}
    v_bank_cache: dict[int, dict[str, Any]] = {}
    for bc in bc_opts:
        k_bank_cache[bc] = _audit_smem_matrix_layout(bc, k_cols, b_kv_i, dev)
        if mla_rank_i is not None or d_v == d_qk:
            v_bank_cache[bc] = k_bank_cache[bc]
        else:
            v_bank_cache[bc] = _audit_smem_matrix_layout(bc, d_v, b_kv_i, dev)
    layouts: list[tuple[int, int, int, bool]] = [
        (
            bc,
            k_bank_cache[bc]["pad_elems"],
            v_bank_cache[bc]["pad_elems"],
            batch.page_aligned(bc),
        )
        for bc in bc_opts
    ]
    limit: int = min(top_k_i, sys.maxsize)

    def describe(shape: tuple[int, int, int, int]) -> Tile:
        return Tile(
            *shape, k_bank_cache[shape[1]]["pad_elems"], v_bank_cache[shape[1]]["pad_elems"]
        )

    result: tuple[list[tuple[int, int, int, int]], attention_search.Plan] | None = (
        request.schedule(batch, br_opts, inputs["splits"], layouts, policy, limit)
        if batch.fits_word()
        else None
    )
    if result is None:
        # Count blocks in the arbitrary-width input domain before projecting rates
        # to binary64: subtracting rounded lengths would lose the final active block.
        masked: int = max(0, ql_i - kvl_i) if prune else 0
        shapes: list[tuple[int, int, int, int]] = request.shapes(
            batch,
            [(br, _ceil_div(ql_i, br) - masked // br) for br in br_opts],
            inputs["splits"],
            layouts,
            policy,
        )
        facts: list[attention_search.Population] = [
            describe(shape).wide_population(batch) for shape in shapes
        ]
        plan: attention_search.Plan = request.search(facts, limit)
    else:
        shapes, plan = result
    attempted, n_feasible, histogram, failures, choices, domain = plan
    domain.update(
        backend=backend,
        derived=[name for name, axis in inputs.items() if not axis],
        rows=br_opts,
        columns=bc_opts,
        splits=list(dict.fromkeys(shape[2] for shape in shapes)),
        stages=list(inputs["stages"]) if inputs["stages"] else "derive",
        async_copy=async_copy,
        max_regs_per_thread=max_regs_i,
        max_split_waves=policy.max_split_waves,
        minimum_unpadded_shared_bytes=minimum_bytes,
        n_shapes=len(shapes),
        **workspace_domain(
            launch.workspace_bytes if launch.workspace_bytes > 0 else None, max_workspace_bytes
        ),
    )
    if emitted:
        domain.update(
            padded_head_dim=emitted[0],
            operand_bytes=emitted[1],
            triton_unavailable_reason=restriction,
        )

    buckets: tuple[str, ...] = (
        "register_cap_exceeded",
        "smem_cap_exceeded",
        "occupancy_infeasible",
    )
    rej_hist: dict[str, int] = {name: n for name, n in zip(buckets, histogram, strict=True) if n}
    rejected: list[dict[str, Any]] = []
    for reason_code, row in failures:
        if reason_code == 0:
            reason: str = f"Estimated {row['est_regs_per_thread']} regs/thread > cap {min(max_regs_i, cap.max_regs_per_thread_hw)}."
        elif reason_code == 1:
            reason = f"Staged SMEM {row['smem_bytes'] / 1024:.1f} KiB > {cap.max_smem_per_cta_kb:.0f} KiB/CTA on {cap.arch}."
        else:
            reason = f"0 resident CTAs/SM ({row['occupancy_limiter']})."
        rejected.append(
            {
                "bucket": buckets[reason_code],
                "tile": describe(shapes[row["index"]]).tag(row),
                "reason": reason,
            }
        )

    top_candidates: list[dict[str, Any]] = []
    for row in choices:
        tile: Tile = describe(shapes[row["index"]])
        top_candidates.append(
            tile.render(
                row,
                batch,
                base_exp2_ops,
                bw,
                mla_rank_i is not None,
                k_bank_cache[tile.bc],
                v_bank_cache[tile.bc],
                cap.max_smem_per_cta_kb,
            )
        )

    best: dict[str, Any] | None = top_candidates[0] if top_candidates else None
    t_lb_us: float = t_lb_s * 1e6

    alerts: list[str] = []
    if best is None and not rejected:
        available: int = domain["shared_bytes_per_cta"]
        if restriction:
            alerts.append(restriction)
        elif minimum_bytes > available:
            alerts.append(
                f"The minimum attention tile needs at least {minimum_bytes:g} B shared "
                f"before bank padding; the target provides {available} B per CTA."
            )
        elif not domain["warps"]:
            alerts.append(
                f"The selected warp teams exceed the {domain['max_warps_per_cta']}-warp CTA limit."
            )
        elif inputs["splits"] and 1 not in inputs["splits"] and domain["workspace_limit_bytes"] == 0:
            alerts.append("A zero-byte workspace requires the unsplit attention schedule (split_kv=1).")
        else:
            alerts.append(
                f"The selected tiles exhaust the launch domain with {max_regs_i} registers/thread "
                f"({policy.register_reserve} reserved) and {available} B shared per CTA."
            )
    if best is not None:
        if best["_raw_sfu_ratio"] >= policy.sfu_alert:
            alerts.append(
                f"SFU exp2 pressure is high (t_sfu/t_mma = {best['sfu_to_mma_ratio']:.2f}x on {cap.arch}); "
                + (
                    "overlap MMA with softmax via warp-specialized producer/consumer warpgroups."
                    if can_overlap_sfu_hw
                    else "SFU MUFU.EX2 partially serializes with MMA on non-warp-specialized warps."
                )
            )
        if prune and not is_decode and best["_raw_causal_imb"] > policy.imbalance_alert:
            if best.get("schedule_order") == "persistent_zigzag_causal":
                alerts.append(
                    f"Causal mask retains {best['cta_causal_imbalance_x']:.2f}x residual CTA-level KV-tile imbalance "
                    "even after persistent zig-zag pairing."
                )
            elif best.get("_can_try_zigzag"):
                alerts.append(
                    f"Causal mask retains {best['cta_causal_imbalance_x']:.2f}x CTA-level KV-tile imbalance; "
                    "persistent zig-zag pairing was evaluated but did not improve modeled stage-1 latency for this configuration."
                )
            else:
                alerts.append(
                    f"Causal mask creates {best['cta_causal_imbalance_x']:.2f}x split-KV shard imbalance across active CTAs; "
                    "consider dynamic tile work-stealing."
                )
        if page_blk_i is not None and not best["paged_kv_aligned"]:
            alerts.append(
                f"Paged KV block size ({page_blk_i}) does not divide Bc={best['Bc']}; align page block size."
            )
        if cap.has_tmem:
            alerts.append(
                "sm100 tcgen05 path uses Tensor Memory (TMEM) for accumulators; validate TMEM column budget separately."
            )
        if dk != kv_dk:
            alerts.append(
                f"Mixed Q({dk})/KV({kv_dk}) precision requires on-the-fly KV dequantization before MMA (extra ALU/register overhead)."
            )

    pipeline: str = recommend_async_pipeline_note(
        ir, best["num_stages"] if best else 2, op_family="attention"
    )
    isa: str = instruction["instruction_family"]

    # Machine-checked Lean 4 tight SDPA I/O & bilinear SRAM split bounds (CausalFlashAttentionIO.lean)
    sram_cap_b: float = float(domain.get("shared_bytes_per_cta") or 0)
    is_mla: bool = mla_rank_i is not None
    sdpa_fwd_online = mixed_precision_online_sdpa_io(
        b_i,
        hq_i,
        hkv_i,
        ql_i,
        logical_kv,
        d_qk,
        d_v,
        sram_cap_b,
        b_q=b_q,
        b_k=b_kv,
        b_v=b_kv,
        b_o=b_q,
        causal=causal_b,
        alignment=causal_alignment,
        mla=is_mla,
    )
    sdpa_fwd_unified = sdpa_unified_spill_io(
        b_i,
        hq_i,
        hkv_i,
        ql_i,
        logical_kv,
        d_qk,
        d_v,
        sram_cap_b,
        b_q=b_q,
        b_k=b_kv,
        b_v=b_kv,
        b_o=b_q,
        causal=causal_b,
        alignment=causal_alignment,
        mla=is_mla,
    )
    sdpa_bwd_online = sdpa_backward_online_io(
        b_i,
        hq_i,
        hkv_i,
        ql_i,
        logical_kv,
        d_qk,
        d_v,
        sram_cap_b,
        b_q=b_q,
        b_k=b_kv,
        b_v=b_kv,
        b_o=b_q,
        b_do=b_q,
        b_dq=b_q,
        b_dk=b_q,
        b_dv=b_q,
        causal=causal_b,
        alignment=causal_alignment,
        mla=is_mla,
        d_latent=mla_rank_i,
        d_rope=mla_rope_i,
    )
    sram_bilinear: dict[str, float] | None = None
    c_q_row: float = float(d_qk) * b_q + float(d_v) * b_q
    if sram_cap_b > 0.0 and c_q_row > 0.0 and kv_bytes_per_pos > 0.0:
        try:
            sram_bilinear = sram_split_bilinear_min_rate(
                c_q_row, kv_bytes_per_pos, 4.0, sram_cap_b, c_q_row, kv_bytes_per_pos
            )
        except ValueError:
            sram_bilinear = None

    def _finite_or_none(val: Any) -> float | None:
        try:
            fv = float(val)
        except (TypeError, ValueError, OverflowError):
            return None
        return fv if (fv == fv and abs(fv) != float("inf")) else None

    t_fwd_online_us = _finite_or_none(max(t_lb_s, sdpa_fwd_online["tight_io_bytes"] / bw) * 1e6)
    t_fwd_unified_us = _finite_or_none(max(t_lb_s, sdpa_fwd_unified["tight_io_bytes"] / bw) * 1e6)
    tight_io_bounds: dict[str, Any] = {
        "sram_cap_bytes": sram_cap_b,
        "online_sdpa_fwd": {
            "c_q_bytes": _finite_or_none(sdpa_fwd_online.get("c_q")),
            "c_k_bytes": _finite_or_none(sdpa_fwd_online.get("c_k")),
            "compulsory_bytes": _finite_or_none(sdpa_fwd_online.get("compulsory_bytes")),
            "hk_bytes": _finite_or_none(sdpa_fwd_online.get("hk_bytes")),
            "tight_io_bytes": _finite_or_none(sdpa_fwd_online.get("tight_io_bytes")),
            "floor_us": round(t_fwd_online_us, 3) if t_fwd_online_us is not None else None,
        },
        "unified_spill_fwd": {
            "hk_bytes": _finite_or_none(sdpa_fwd_unified.get("hk_bytes")),
            "tight_io_bytes": _finite_or_none(sdpa_fwd_unified.get("tight_io_bytes")),
            "m_materialization_crossover_bytes": _finite_or_none(
                sdpa_fwd_unified.get("m_materialization_crossover_bytes")
            ),
            "online_coeff_lt_mat_coeff": sdpa_fwd_unified.get("online_coeff_lt_mat_coeff"),
            "floor_us": round(t_fwd_unified_us, 3) if t_fwd_unified_us is not None else None,
        },
        "online_sdpa_bwd": {
            "best_partition": sdpa_bwd_online.get("best_partition"),
            "row_coeff": _finite_or_none(sdpa_bwd_online.get("row_coeff")),
            "bmin_collapsed_coeff": _finite_or_none(sdpa_bwd_online.get("bmin_collapsed_coeff")),
            "lift_vs_bmin_coeff": _finite_or_none(sdpa_bwd_online.get("lift_vs_bmin_coeff")),
            "compulsory_bytes": _finite_or_none(sdpa_bwd_online.get("compulsory_bytes")),
            "online_bwd_bytes": _finite_or_none(sdpa_bwd_online.get("online_bwd_bytes")),
            "tight_io_bytes": _finite_or_none(sdpa_bwd_online.get("tight_io_bytes")),
        },
        "sram_bilinear_split": (
            {k: _finite_or_none(v) for k, v in sram_bilinear.items()}
            if sram_bilinear is not None
            else None
        ),
    }

    report: dict[str, Any] = {
        "target": tgt_str,
        "op_family": "attention",
        "variant": variant,
        "phase": "decode" if is_decode else "prefill",
        "device": dev.name,
        "constraint_revision": ir.revision(),
        "arch": cap.arch,
        "problem": {
            "batch": b_i,
            "num_q_heads": hq_i,
            "num_kv_heads": hkv_i,
            "gqa_group": gqa_group,
            "q_len": ql_i,
            "kv_len": logical_kv,
            "causal_alignment": causal_alignment,
            "head_dim": d_qk,
            "v_head_dim": d_v,
            "causal": causal_b,
            "dtype": dk,
            "kv_dtype": kv_dk,
            "mla_kv_lora_rank": mla_rank_i,
            "mla_rope_dim": mla_rope_i if mla_rank_i is not None else None,
            "mla_contract": mla_contract,
            "paged_kv_block_size": page_blk_i,
            "sfu_execution_policy": "issued_tile_lanes(Br*Bc_per_active_tile_plus_tile_rescales)",
            "kv_hbm_bound_policy": "in_bounds_valid_positions_clamped_to_kv_len(empty_masked_qblocks_excluded)",
            "q_hbm_bound_policy": "compulsory_uses_active_q_rows;candidates_charge_tile_aligned_active_q_blocks",
        },
        "work_summary": {
            "active_qk_pairs_per_head": active_pairs,
            "causal_row_imbalance_x": round(causal_row_imbalance_x, 3),
            "W_mma_GFLOP": round(total_mma_flops / 1e9, 4),
            "base_exp2_MOPS": round(base_exp2_ops / 1e6, 4),
            "Q_compulsory_MB": round(q_comp_total / 1e6, 4),
            "kv_fits_l2": bool(kv_comp_bytes <= policy.kv_cache_fraction * l2_b),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "pipeline_isa_note": f"{isa}; {pipeline}" if pipeline and isa not in pipeline else pipeline or isa,
        "n_candidates_evaluated": attempted,
        "domain": domain,
        "n_feasible": n_feasible,
        "rejection_histogram": rej_hist,
        "best_schedule": _strip_private(best) if best else None,
        "top_candidates": [_strip_private(c) for c in top_candidates],
        "rejected_candidates": rejected[:8],
        "tight_io_bounds": tight_io_bounds,
        "alerts": alerts,
        "evidence": {
            "shapes_causal_pairs_flops_compulsory_hbm": "DERIVED",
            "cta_counts_smem_swizzle_workspace": "DERIVED",
            "register_pressure_occupancy_sfu_overlap_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)
