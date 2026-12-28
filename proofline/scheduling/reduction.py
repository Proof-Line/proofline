"""Persistent register, persistent shared and streaming reduction schedules."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from proofline._native import nongemm, occupancy, reduction_search
from proofline._utils import ceil_div as _ceil_div
from proofline.hardware.arch_specs import (
    ArchCapability,
    get_arch_capability,
)
from proofline.hardware.constraints import ConstraintIR, _host_device
from proofline.hardware.devices import GPU
from proofline.host.operators import Rows, activation_bytes, activation_spelling
from proofline.scheduling.defaults import (
    INHERIT,
    Default,
    ScheduleDefaults,
    workspace_budget,
    workspace_domain,
)
from proofline.scheduling.non_gemm_common import (
    _assert_finite_json,
    _cached_plan,
    _require_str,
    _safe_float,
    _sm_load_balance_eff,
    _validate_device_numbers,
    schedule_target,
)
from proofline.scheduling.nongemm_policy import (
    Reduction,
    RowOperation,
    resolve_policy,
    resolve_row_operation,
)
from proofline.scheduling.nongemm_policy import (
    row_operations as row_operations,  # noqa: PLC0414
)
from proofline.scheduling.policies import RowLowering

_Trial = tuple[int, int, int, int, int]
_OPEN: _Trial = (0, 0, 0, 0, 0)
_U64_MAX = (1 << 64) - 1


def _persistent_reg_elems_per_thread(
    h_chunk: int, threads: int, vec_elems: int
) -> tuple[int, int]:
    """Compute exact vectorized resident elements/thread and effective vector width for `persistent_register`."""
    raw_per_thr: int = _ceil_div(h_chunk, threads)
    # Only promote contiguous vector load width `v` when `raw_per_thr` is a multiple of `v` and `h_chunk % v == 0`,
    # guaranteeing exact register residency without inflating registers above capacity_limits!
    eff_vec: int = 1
    v: int = vec_elems
    while v > 1:
        if (raw_per_thr % v == 0) and (h_chunk % v == 0):
            eff_vec = v
            break
        v //= 2
    elems_per_thr: int = _ceil_div(h_chunk, threads * eff_vec) * eff_vec
    return elems_per_thr, eff_vec


def _vec_width_candidates(max_vec_elems: int) -> list[int]:
    """Return legal descending vector-element widths from `max_vec_elems` down to scalar 1."""
    out: list[int] = []
    if max_vec_elems > 1:
        out.append(max_vec_elems)
    v: int = 1 << (max(1, max_vec_elems).bit_length() - 1)
    while v >= 1:
        if v <= max_vec_elems and v not in out:
            out.append(v)
        v //= 2
    if 1 not in out:
        out.append(1)
    return out


def _compute_occupancy_verified_capacity_limits(
    limits: occupancy.Limits,
    warp_size: int,
    thread_opts: list[int],
    max_regs_eff: int,
    b_elem: float,
    policy: Reduction,
) -> tuple[int, int]:
    """Invert the same hardware admission function used in the tile loop."""
    max_registers: int = 0
    max_shared: int = 0
    threads: int
    for threads in thread_opts:
        scratch: int = max(
            policy.scratch_floor_bytes,
            (threads // warp_size) * 8 if threads > warp_size else 0,
        )
        regs, shared = nongemm.capacity(
            limits,
            threads,
            max_regs_eff,
            policy.register_reserve,
            policy.shared_reserve + 1,
            scratch,
            b_elem,
        )
        max_registers = max(max_registers, regs)
        max_shared = max(max_shared, shared)
    return max_registers, max_shared


def solve_fused_reduction_schedule(
    *,
    num_rows: int | Default = INHERIT,
    hidden_dim: int | Default = INHERIT,
    op_kind: str | Default = INHERIT,
    policy: str | Default = INHERIT,
    dtype: Any = None,
    device: GPU | ConstraintIR | str | None = None,
    top_k: int | Default = INHERIT,
    max_regs_per_thread: int | Default = INHERIT,
    target_name: str | None = None,
    lowering: RowLowering = "any",
    max_workspace_bytes: int | None = None,
    _trial: _Trial = _OPEN,
) -> dict[str, Any]:
    """Compare analytical strategies, a single-CTA loop or the executable Triton family."""
    defaults: ScheduleDefaults = ScheduleDefaults()
    op: str = defaults.values["op"] if op_kind is INHERIT else op_kind
    n_rows: int = defaults.count("rows", num_rows, "num_rows")
    h_dim: int = defaults.count("hidden", hidden_dim, "hidden_dim")
    kind: str
    operation: RowOperation
    kind, operation = resolve_row_operation(op)
    if operation.pattern == "paired_residual" and h_dim % 2:
        raise ValueError(
            f"{kind} requires an even hidden_dim for adjacent RoPE rotation pairs (2i, 2i+1), got {h_dim}"
        )
    top_k_i: int = defaults.count("top_k", top_k)
    max_regs_i: int = defaults.count(
        "max_regs", max_regs_per_thread, "max_regs_per_thread"
    )
    tgt_str: str = (
        _require_str(target_name, "target_name")
        if target_name is not None
        else f"{kind}({n_rows}x{h_dim})"
    )

    spelling: str = str(defaults.dtype(dtype))
    ir: ConstraintIR = schedule_target(device, defaults, spelling)
    spelling = activation_spelling(ir, spelling)
    report: dict[str, Any] = _solve_fused_reduction_schedule_impl(
        resolve_policy(defaults.policy("reduction", policy), Reduction),
        operation,
        Rows(n_rows, h_dim, kind),
        spelling,
        ir,
        top_k_i,
        max_regs_i,
        tgt_str,
        lowering,
        _trial,
        workspace_budget(max_workspace_bytes),
    )
    # Equivalent constraint revisions may have distinct presentation names.
    report["device"] = ir.profile.name
    return report


def resolve_reduction_trial(
    *,
    num_rows: int,
    hidden_dim: int,
    op_kind: str,
    dtype: Any,
    device: GPU | ConstraintIR | str,
    max_regs_per_thread: int,
    coordinates: Mapping[str, Any],
    policy: str | Default = INHERIT,
    max_workspace_bytes: int | None = None,
) -> dict[str, Any] | None:
    """Bind edits to the same physical domain, including unlisted vector variants."""
    fields: tuple[str, ...] = (
        "num_warps",
        "split_row",
        "iteration_elements",
        "vector_elems",
        "chunk_hidden_dim",
    )
    for field in fields:
        if field in coordinates:
            x: Any = coordinates[field]
            if not isinstance(x, int) or isinstance(x, bool) or not 1 <= x <= _U64_MAX:
                return None
    warps, split, tile, vector, chunk = (coordinates.get(key, 0) for key in fields)
    point: _Trial = (warps, split, tile, vector, chunk)
    result: dict[str, Any] = solve_fused_reduction_schedule(
        num_rows=num_rows,
        hidden_dim=hidden_dim,
        op_kind=op_kind,
        dtype=dtype,
        device=device,
        max_regs_per_thread=max_regs_per_thread,
        max_workspace_bytes=max_workspace_bytes,
        lowering="triton",
        policy=policy,
        top_k=1,
        _trial=point,
    )
    return result["best_schedule"]


def _wide_projection(
    request: reduction_search.Request,
    rows: int,
    width: int,
    element: int,
    sms: int,
    paired: bool,
) -> tuple[reduction_search.Plan, dict[tuple[int, int], int]]:
    """Preserve indivisible tasks for symbolic extents wider than native integers."""
    from proofline.scheduling.layout_analyzer import max_legal_vector_width

    _safe_float(rows * width, "row_elements")
    vector: int = max_legal_vector_width((rows, width), (width, 1), element)[
        "max_vec_elems"
    ]
    chunks: dict[tuple[int, int], int] = {}
    shards: list[tuple[int, int | None, int, nongemm.WaveShape, float]] = []
    split: int
    load: int
    for split, load in request.partitions(
        min(rows, _U64_MAX), min(width, _U64_MAX), vector
    ):
        chunk: int = _ceil_div(width, split)
        if split > 1:
            # At this scale an aligned shard is always smaller than the full row.
            align: int = math.lcm(load, 2) if paired else load
            chunk = _ceil_div(chunk, align) * align
        chunks[split, load] = chunk
        full: int = min(split, width // chunk)
        tail: int = width - full * chunk
        active: int = full + int(tail > 0 and full < split)
        waves, efficiency = _sm_load_balance_eff(rows * split, sms)
        geometry: nongemm.WaveShape = nongemm.WaveShape(
            _ceil_div(rows * full, sms),
            chunk,
            _ceil_div(rows * active, sms),
            tail,
            waves,
        )
        shards.append(
            (
                split,
                chunk if chunk <= _U64_MAX else None,
                load,
                geometry,
                max(1e-6, efficiency),
            )
        )
    return request.projected(rows, width, rows * width, vector, shards), chunks


@_cached_plan
def _solve_fused_reduction_schedule_impl(
    policy: Reduction,
    operation: RowOperation,
    shape: Rows,
    spelling: str,
    ir: ConstraintIR,
    top_k_i: int,
    max_regs_i: int,
    tgt_str: str,
    lowering: RowLowering = "any",
    trial: _Trial = _OPEN,
    max_workspace_bytes: int | None = None,
) -> dict[str, Any]:
    n_rows, h_dim, kind = shape.num_rows, shape.hidden_dim, shape.op_kind
    dev: GPU = _host_device(ir)
    cap: ArchCapability = get_arch_capability(dev)
    limits: occupancy.Limits = ir.limits
    dk: str = ir.canonical_format(spelling)
    b_elem: float = _safe_float(activation_bytes(ir, dk), "b_elem")
    n_sm, _f_tc, f_fp32, f_sfu, bw, tau_g_s, l2_b = _validate_device_numbers(dev, dk)

    is_scalar_out: bool = operation.pattern == "scalar_loss"
    paired: bool = operation.pattern == "paired_residual"
    exponential: bool = operation.pattern == "exponential"
    machine: nongemm.Machine = nongemm.Machine(_f_tc, f_fp32, f_sfu, bw, tau_g_s, n_sm)
    workspace: float = ir.profile.usable_vram_bytes()
    budget: dict[str, int | None] = workspace_domain(
        workspace if workspace > 0 else None, max_workspace_bytes
    )
    register_cap: int = min(max_regs_i, cap.max_regs_per_thread_hw)
    request: reduction_search.Request = reduction_search.Request(
        machine,
        limits,
        operation,
        policy,
        b_elem,
        l2_b,
        register_cap,
        min(top_k_i, _U64_MAX),
        lowering,
        dk,
        workspace,
        trial,
        max_workspace_bytes,
    )
    operand_bytes: float = request.operand_bytes
    if operand_bytes < 1.0:
        raise ValueError(
            f"Sub-byte packed reduction dtype ({dk}) is not supported directly."
        )
    b_elem_i: int = round(operand_bytes)
    plan: reduction_search.Plan
    chunks: dict[tuple[int, int], int] = {}
    if max(n_rows, h_dim) <= _U64_MAX:
        plan = request.search(n_rows, h_dim)
    else:
        plan, chunks = _wide_projection(request, n_rows, h_dim, b_elem_i, n_sm, paired)
    max_h_persistent_regs, max_h_persistent_smem = plan.capacity
    base_vec_elems: int = plan.vector
    base_vec_bytes: int = base_vec_elems * b_elem_i
    executable: bool = lowering != "any"
    partial_words: int = request.partial_words
    regime_keys: tuple[str, ...] = (
        (
            "persistent_register",
            "persistent_smem",
            "looped_online_one_pass",
            "split_row_online_merge",
        )
        if is_scalar_out
        else (
            "persistent_register",
            "persistent_smem",
            "looped_two_pass",
            "split_row_two_kernel",
        )
    )

    def render(c: reduction_search.Schedule) -> dict[str, Any]:
        split_r: int = c.split
        regime: str = regime_keys[c.strategy]
        threads: int = c.threads
        vector: int = c.vector
        alignment: int = (
            vector if split_r > 1 and policy.splits == "derive" else base_vec_elems
        )
        h_chunk: int = c.chunk or chunks[split_r, alignment]
        elems_per_thread: int = _ceil_div(h_chunk, threads * vector) * vector
        cta_count: int = n_rows * split_r
        active: int = _ceil_div(h_dim, h_chunk)
        waves, sm_wave_eff = _sm_load_balance_eff(cta_count, n_sm)
        resources: tuple[str, ...] = (
            "hbm_bandwidth_two_pass_split"
            if split_r > 1 and not is_scalar_out
            else "hbm_bandwidth",
            "sfu_transcendental",
            "fp32_alu",
            "launch_latency",
            "split_row_merge_hbm",
            "split_row_merge_alu",
            "split_row_merge_sfu",
            "split_row_merge_launch",
        )
        return {
            "schedule_kind": f"{regime}_split{split_r}" if split_r > 1 else regime,
            "regime": regime,
            "block_threads": threads,
            "num_warps": threads // cap.warp_size,
            "split_row": split_r,
            "chunk_hidden_dim": h_chunk,
            "workspace_bytes": cta_count * partial_words * 4 if split_r > 1 else 0,
            "vector_load_bytes": vector * b_elem_i,
            "vector_elems": vector,
            **(
                {
                    "iteration_elements": c.iteration_elements,
                    "register_grant": c.register_grant,
                    "estimated_seconds": c.seconds,
                }
                if executable
                else {}
            ),
            **(
                {
                    "split_alignment": max(2, vector) if paired else vector,
                    "active_shards": active,
                    "tail_hidden_dim": h_dim - (active - 1) * h_chunk,
                    "partial_words": partial_words if split_r > 1 else 0,
                    **budget,
                    "merge_iteration_elements": c.merge_iteration_elements,
                    "merge_cta_count": (n_rows if is_scalar_out else cta_count)
                    if split_r > 1
                    else 0,
                    "merge_order": "ascending_tiles_tree_within_tile"
                    if split_r > 1
                    else None,
                }
                if lowering == "triton"
                else {}
            ),
            "elems_per_thread": elems_per_thread,
            "resident_elems_per_thread": elems_per_thread
            if regime == "persistent_register"
            else vector,
            "scalar_avg_elems_per_thread": round(
                float(h_dim) / float(split_r * threads), 6
            ),
            "longest_shard_avg_elems_per_thread": round(
                float(h_chunk) / float(threads), 6
            ),
            "scalar_max_elems_per_thread": _ceil_div(h_chunk, threads),
            "warp_shuffle_steps": math.ceil(math.log2(max(2, cap.warp_size))),
            "hbm_read_passes": 2.0 if c.reread else 1.0,
            "second_pass_l2_resident_est": c.cache_hit,
            "cta_count": cta_count,
            "waves": waves,
            "wave_efficiency": round(sm_wave_eff, 4),
            "sm_fill_ratio": round(min(1.0, float(cta_count) / n_sm), 4),
            "shared_bytes": int(c.shared_bytes),
            "staged_smem_kb": round(c.shared_bytes / 1024.0, 2),
            "est_regs_per_thread": c.registers,
            "occupancy_pct": round(c.occupancy, 1)
            if cap.occupancy_model_supported
            else None,
            "active_ctas_per_sm": c.ctas if cap.occupancy_model_supported else None,
            "occupancy_limiter": c.limiter(limits),
            "next_reg_cliff_down": c.cliff or None,
            "est_effective_us": round(c.seconds * 1e6, 3),
            "binding": resources[c.binding],
        }

    top_candidates: list[dict[str, Any]] = [render(c) for c in plan.ranked]
    regime_best: dict[str, dict[str, Any] | None] = {
        name: render(c) if c else None
        for name, c in zip(regime_keys, plan.winners, strict=True)
    }
    t_lb_us: float = plan.floor_seconds * 1e6
    empty_reason: str = ""
    if not plan.feasible:
        if plan.rejections:
            empty_reason = ", ".join(
                f"{key}={value}" for key, value in plan.rejections.items()
            )
        elif not plan.domain["max_warps_per_cta"]:
            empty_reason = f"No CTA can accommodate one {limits.warp_size}-thread warp."
        else:
            available: int | None = ir.register_capacity(
                1, max_quantized_registers=register_cap if executable else None
            )
            ceiling: int = (
                register_cap if available is None else min(available, register_cap)
            )
            empty_reason = (
                f"No {lowering} row partition fits the selected policy and target: "
                f"register cap {register_cap}, at most {ceiling} registers/thread "
                f"after allocation, {plan.domain['shared_bytes_per_cta']} B shared/CTA."
            )
    report: dict[str, Any] = {
        "target": tgt_str,
        "op_family": "fused_reduction",
        "op_kind": kind,
        "device": dev.name,
        "constraint_revision": ir.revision(),
        "arch": cap.arch,
        "domain": {
            "lowering": lowering,
            "empty_reason": empty_reason,
            "derived": [
                axis
                for axis in ("threads", "splits")
                if getattr(policy, axis) == "derive"
            ],
            **plan.domain,
            **budget,
            **(
                {
                    "workspace_split_limit": request.workspace_split_limit(
                        min(n_rows, _U64_MAX)
                    )
                    if budget["workspace_limit_bytes"] is not None
                    else None,
                    "partial_words": partial_words,
                }
                if lowering != "streaming"
                else {}
            ),
        },
        "problem": {
            "num_rows": n_rows,
            "hidden_dim": h_dim,
            "dtype": dk,
            **(
                {"operand_bytes": operand_bytes, "traffic_operand_bytes": b_elem}
                if executable
                else {}
            ),
            **(
                {
                    "op_kind": kind,
                    "partial_words": partial_words,
                    "workspace_capacity_bytes": budget["workspace_capacity_bytes"],
                }
                if lowering == "triton"
                else {}
            ),
            "max_legal_vector_bytes": base_vec_bytes,
            "max_legal_vector_elems": base_vec_elems,
            "rope_pairing_layout": "adjacent_pairs_2i_2i_plus_1" if paired else None,
            "split_row_contract": (
                "stage1_writes_updated_residual_U_stage2_per_shard_cta_independent_stat_merge_reads_U_writes_Y"
                if paired
                else (
                    "online_sufficient_stats_merge_1cta_per_row"
                    if is_scalar_out
                    else "stage1_stats_stage2_per_shard_cta_independent_stat_merge_reread_X"
                )
            ),
            "sfu_accounting_note": (
                "Counts primary elementwise exp2 passes and split-row merge rescales; "
                "excludes kernel-implementation-specific intermediate per-chunk online rescale exps."
                if exponential or is_scalar_out
                else "Counts per-CTA rsqrt operations under the declared stage execution contract."
            ),
        },
        "capacity_limits": {
            "max_hidden_dim_persistent_regs": max_h_persistent_regs,
            "max_hidden_dim_persistent_smem": max_h_persistent_smem,
            "fits_persistent_regs": bool(h_dim <= max_h_persistent_regs),
            "fits_persistent_smem": bool(h_dim <= max_h_persistent_smem),
            "small_batch_underfills_sms": bool(n_rows < n_sm),
        },
        "crossover_thresholds": {
            "max_hidden_dim_persistent_regs": max_h_persistent_regs,
            "max_hidden_dim_persistent_smem": max_h_persistent_smem,
            "fits_persistent_regs": bool(h_dim <= max_h_persistent_regs),
            "fits_persistent_smem": bool(h_dim <= max_h_persistent_smem),
            "small_batch_underfills_sms": bool(n_rows < n_sm),
        },
        "work_summary": {
            "Q_1pass_MB": round(plan.traffic / 1e6, 4),
            "unfused_hbm_saved_MB": round(plan.avoided_bytes / 1e6, 4),
            "W_alu_GFLOP": round(plan.alu / 1e9, 5),
            "W_sfu_1pass_MOPS": round(plan.first_scalar / 1e6, 6),
            "W_sfu_2pass_MOPS": round(plan.second_scalar / 1e6, 6),
            "W_sfu_MOPS": round(plan.first_scalar / 1e6, 6),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "n_candidates_evaluated": plan.attempted,
        "n_feasible": plan.feasible,
        "rejection_histogram": plan.rejections,
        "best_schedule": dict(top_candidates[0]) if top_candidates else None,
        "top_candidates": top_candidates,
        "regime_comparison": regime_best,
        "evidence": {
            "vector_width_1pass_hbm": "DERIVED",
            "cta_counts_smem": "DERIVED",
            "capacity_limits_register_pressure_occupancy_l2_hit_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)
