"""Public schedule orchestration: lower a typed policy, select native rows and format reports."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from proofline._utils import require_pos_int
from proofline.config import current_config
from proofline.hardware.arch_specs import recommend_async_pipeline_note
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.operators import Product, product_storage
from proofline.scheduling.certificate import prove_schedule_z3 as prove_schedule_z3
from proofline.scheduling.defaults import (
    INHERIT,
    Default,
    ScheduleDefaults,
    workspace_budget,
)
from proofline.scheduling.gemm_domain import (
    Reference,
    Report,
    Search,
    enabled_modes,
    enumerate_gemm,
    ordered_epilogue,
    resolve_widths,
)
from proofline.scheduling.gemm_domain import (
    _simulate_l2_swizzle_reuse as _simulate_l2_swizzle_reuse,
)
from proofline.scheduling.gemm_domain import (
    _simulate_stream_k_partitions as _simulate_stream_k_partitions,
)
from proofline.scheduling.policies import (
    GEMM_MODES,
    GemmBackend,
    GemmPolicy,
    resolve_policy,
)
from proofline.scheduling.spatial import solve_2d_tile_pareto as solve_2d_tile_pareto


@dataclass(frozen=True)
class _Query:
    product: Product
    dtype: str
    constraints: ConstraintIR
    policy: GemmPolicy
    top_k: int
    split: bool
    stream: bool
    specialized: bool
    max_registers: int
    backend: GemmBackend
    max_workspace_bytes: int | None
    operand_widths: tuple[float, float, float] | None


def _search(q: _Query) -> Search:
    return enumerate_gemm(
        q.product.m,
        q.product.n,
        q.product.k,
        q.product.batch,
        q.dtype,
        q.constraints,
        allow_split_k=q.split,
        allow_stream_k=q.stream,
        allow_warp_spec=q.specialized,
        max_regs_per_thread=q.max_registers,
        exhaustive_for_proof=False,
        policy=q.policy,
        top_k=q.top_k,
        backend=q.backend,
        max_workspace_bytes=q.max_workspace_bytes,
        operand_widths=q.operand_widths,
    )


def _search_cache() -> Callable[[_Query], Search]:
    # A configuration owns its own solutions. In particular, changing the ISA
    # table can change feasibility without changing the model or the GPU row.
    return lru_cache(maxsize=256)(_search)


def _contract_cache() -> Callable[[ConstraintIR, GemmPolicy, str, int], Report]:
    return lru_cache(maxsize=256)(_contract)


def _contract(cap: ConstraintIR, policy: GemmPolicy, dk: str, k_i: int) -> Report:
    from proofline.evidence._fp_bounds import infer_fp_error_bound

    fp_dt = dk if dk in ("fp32", "bf16", "fp16", "fp8") else "bf16"
    fp32_accum_bound = infer_fp_error_bound(
        "gemm", dtype=fp_dt, accum_dtype="fp32", reduction_len=k_i
    )
    fp32_atol_raw = fp32_accum_bound.get("atol")
    fp32_rtol_raw = fp32_accum_bound.get("rtol")
    fp16_accum_contract: dict[str, Any] = {
        "supported_speedup_mult": cap.fp16_accum_peak_mult if dk == "fp16" else 1.0,
        "recommended_accum": "fp32",
        "reason": (
            "Preserve FP32 accumulation (BF16 dynamic range up to 65536+ exceeds FP16 max 65504; do not downcast BF16 accumulation to FP16)."
            if dk == "bf16"
            else "Preserve FP32 accumulation by default for numerical parity."
        ),
        "fp32_accum_atol": round(float(fp32_atol_raw), 6)
        if fp32_atol_raw is not None and math.isfinite(float(fp32_atol_raw))
        else None,
        "fp32_accum_rtol": round(float(fp32_rtol_raw), 6)
        if fp32_rtol_raw is not None and math.isfinite(float(fp32_rtol_raw))
        else None,
        "fp32_accum_may_overflow": fp32_accum_bound.get("may_overflow"),
    }
    # BF16 and FP16 differ in exponent range despite equal storage widths.
    if cap.fp16_accum_peak_mult > 1.0 and dk == "fp16":
        fp16_bound = infer_fp_error_bound(
            "gemm", dtype="fp16", accum_dtype="fp16", reduction_len=k_i
        )
        dom_valid = fp16_bound.get("domain_valid")
        may_ov = fp16_bound.get("may_overflow")
        fp16_atol_raw = fp16_bound.get("atol")
        fp16_atol: float | None = (
            float(fp16_atol_raw)
            if fp16_atol_raw is not None and math.isfinite(float(fp16_atol_raw))
            else None
        )
        fp16_safe_under_default_bound = bool(
            dom_valid is True
            and may_ov is False
            and fp16_atol is not None
            and fp16_atol < policy.fp16_max_atol
            and k_i <= policy.fp16_max_k
        )
        fp16_accum_contract = {
            "supported_speedup_mult": cap.fp16_accum_peak_mult,
            "recommended_accum": "fp16_requires_input_bound_validation"
            if fp16_safe_under_default_bound
            else "fp32",
            "fp16_accum_domain_valid": dom_valid,
            "fp16_accum_may_overflow": may_ov,
            "fp16_accum_atol_under_default_bound": round(fp16_atol, 6)
            if fp16_atol is not None
            else None,
            "fp32_accum_atol_under_default_bound": fp16_accum_contract[
                "fp32_accum_atol"
            ],
            "reason": (
                f"{cap.arch} offers up to {cap.fp16_accum_peak_mult:.1f}x FP16-accum Tensor Core peak for FP16 inputs "
                f"(K={k_i}, default [-6,6] bound: domain_valid={dom_valid}, may_overflow={may_ov}, atol={fp16_atol_raw}); "
                + (
                    "requires validating actual activation/weight range & downstream tolerance before enabling FP16 accum."
                    if fp16_safe_under_default_bound
                    else "inductive overflow/error risk favors preserving FP32 accumulation."
                )
            ),
        }

    return fp16_accum_contract


def _candidate(row: Report) -> Report:
    # Copy just the owned containers. Report dictionaries have scalar leaves;
    # caller mutations must never affect another call or the cached search.
    public: Report = row.copy()
    for key in ("_raw_smem_kb", "_raw_est_us", "_raw_occ_pct", "_raw_ws_alloc_b"):
        del public[key]
    for key in ("triton_config", "smem_bank_audit", "mma_atom"):
        if key in row:
            public[key] = row[key].copy()
    return public


def _rejections(domain: Search) -> list[Report]:
    rejected_summary: list[Report] = [
        {**r, "tile": r["tile"].copy()} for r in domain.rejected
    ]
    if domain.dominated_split is not None:
        data, split = domain.dominated_split
        best_zero_ws: Report = domain.rows[data]
        best_split_k: Report = domain.rows[split]
        rejected_summary.insert(
            0,
            {
                "schedule_kind": "split_k_two_stage",
                "tile": {
                    "BLOCK_M": best_split_k["BLOCK_M"],
                    "BLOCK_N": best_split_k["BLOCK_N"],
                    "BLOCK_K": best_split_k["BLOCK_K"],
                    "split_k": best_split_k["split_k"],
                },
                "bucket": "dominated_by_zero_workspace",
                "reason": (
                    f"Slower than zero-workspace {best_zero_ws['BLOCK_M']}x{best_zero_ws['BLOCK_N']} "
                    f"({best_zero_ws['est_effective_us']:.2f} us vs {best_split_k['est_effective_us']:.2f} us): "
                    f"Split-K={best_split_k['split_k']} allocates {best_split_k['split_k_workspace_mib']:.2f} MiB "
                    f"FP32 workspace ({best_split_k['workspace_vs_weights_pct']:.1f}% of weight size, "
                    f"{best_split_k['workspace_io_mib']:.2f} MiB R+W traffic) + reduction kernel."
                ),
            },
        )
    return rejected_summary


@dataclass(frozen=True)
class _Slice:
    bm: int
    bn: int
    bk: int
    warps: int
    mode: str
    split: int


def _probe(
    tile: Sequence[int] | None, mode: str | None, split: int | None
) -> _Slice | None:
    if tile is None:
        if mode is not None or split is not None:
            raise ValueError(
                "inspect_mode and inspect_split_k require inspect=(BM, BN, BK, warps)"
            )
        return None
    if not isinstance(tile, Sequence) or len(tile) != 4:
        raise ValueError("inspect requires (BM, BN, BK, warps)")
    if split is not None:
        split = require_pos_int(split, "inspect_split_k")
    if mode is None:
        mode = "split_k_two_stage" if split and split > 1 else "data_parallel"
    if not isinstance(mode, str) or mode not in GEMM_MODES:
        raise ValueError(f"inspect_mode must be one of {sorted(GEMM_MODES)}")
    if split is None:
        split = 2 if mode == "split_k_two_stage" else 1
    bm, bn, bk, warps = (
        require_pos_int(v, f"inspect[{i}]") for i, v in enumerate(tile)
    )
    return _Slice(bm, bn, bk, warps, mode, split)


def _representative(policy: GemmPolicy, domain: Search) -> _Slice:
    if domain.rows:
        row: Report = domain.rows[0]
        return _Slice(
            row["BLOCK_M"],
            row["BLOCK_N"],
            row["BLOCK_K"],
            row["num_warps"],
            row["schedule_kind"],
            row["split_k"],
        )
    # A probe for an empty domain is diagnostic, never a fallback candidate.
    m, n, k = domain.info["grain"]
    if policy.tiles != "derive":
        m, n = policy.tiles[0]
    if policy.block_k != "derive":
        k = policy.block_k[0]
    mode: str = policy.modes[0]
    specialized: bool = mode == "warp_specialized_persistent"
    teams = policy.specialized_warps if specialized else policy.warps
    warps: int = policy.producer_warps * 2 if specialized else 1
    if teams != "derive" and teams:
        warps = teams[0]
    split: int = 1
    if mode == "split_k_two_stage":
        split = (
            policy.split_k[0] if policy.split_k != "derive" and policy.split_k else 2
        )
    return _Slice(m, n, k, warps, mode, split)


def _describe_domain(
    q: _Query, domain: Search, key: str, probe: _Slice | None
) -> Report:
    target: ConstraintIR = q.constraints
    info: Report = domain.info
    chosen: _Slice = probe or _representative(q.policy, domain)
    window: Report = domain.inspect(
        chosen.bm, chosen.bn, chosen.bk, chosen.warps, chosen.mode, chosen.split
    )
    window.update(
        source="requested" if probe else "winner" if domain.rows else "representative",
        BLOCK_M=chosen.bm,
        BLOCK_N=chosen.bn,
        BLOCK_K=chosen.bk,
        num_warps=chosen.warps,
        schedule_kind=chosen.mode,
        split_k=chosen.split,
        physical_register_limit=target.register_capacity(chosen.warps),
    )
    limits = target.limits
    axes: Report = {
        name: getattr(q.policy, name)
        for name in (
            "tiles",
            "block_k",
            "sync_stages",
            "async_stages",
            "warps",
            "specialized_warps",
            "split_k",
        )
    }
    legacy: bool = q.backend == "model" and "derive" not in axes.values()
    limiters: list[str] = []
    if window["stages"]:
        last: int = max(window["stages"])
        if last == window["storage_stages"]:
            limiters.append("shared_memory")
        if axes[info["stage_axis"]] == "derive":
            if last == window["useful_stages"]:
                limiters.append("reduction_steps")
        elif last == max(axes[info["stage_axis"]]) or last < window["storage_stages"]:
            limiters.append("policy")
    elif window["status"] == "registers" and (
        window["physical_register_limit"] is None
        or window["registers"] <= window["physical_register_limit"]
    ):
        limiters.append("max_regs_per_thread")
    else:
        limiters.append(window["status"])
    window["limiters"] = limiters
    return {
        "policy": key,
        "backend": q.backend,
        "workspace_capacity_bytes": info["workspace_capacity_bytes"],
        "max_workspace_bytes": q.max_workspace_bytes,
        "workspace_limit_bytes": info["workspace_limit_bytes"],
        "source": "explicit_grid" if legacy else "derived",
        "geometry": "explicit_pairs"
        if axes["tiles"] != "derive"
        else "binary_doublings",
        "derived": [name for name, value in axes.items() if value == "derive"],
        "axes": axes,
        "traversal": {
            "scope": "per_output_grid",
            "group_m": q.policy.group_m
            if q.policy.group_m == "derive"
            else list(q.policy.group_m),
            "sample_waves": q.policy.sample_waves,
        },
        "stage_axis": info["stage_axis"],
        "instruction_status": info["instruction_status"],
        "instruction_family": info["instruction_family"],
        "unavailable_reason": info["unavailable_reason"],
        "triton_unavailable_reason": info["unavailable_reason"]
        if q.backend != "cuda"
        else None,
        "physical": {
            "occupancy_supported": info["occupancy_supported"],
            "warp_size": limits.warp_size,
            "warps_per_cta": info["warps_per_cta"],
            "shared_bytes_per_cta": info["shared_bytes_per_cta"],
            "shared_bytes_per_sm": limits.smem_per_sm,
            "shared_reservation_bytes": limits.smem_reservation,
            "shared_quantum_bytes": limits.smem_quantum,
            "register_quantum": limits.register_quantum,
            "tensor_memory_bytes": target.tensor_memory_bytes,
            "workspace_capacity_bytes": info["workspace_capacity_bytes"],
        },
        "query": {
            "max_regs_per_thread": q.max_registers,
            "max_workspace_bytes": q.max_workspace_bytes,
            "max_split_waves": q.policy.max_split_waves,
            "modes": list(enabled_modes(q.policy, q.split, q.stream, q.specialized)),
            "ranking": list(q.policy.ranking),
        },
        "grain": list(info["grain"]),
        "operand_bytes": info["operand_bytes"],
        "traffic_operand_bytes": target.profile.storage_bytes(
            target.canonical_format(q.dtype)
        ),
        "priced": domain.feasible if legacy else info["priced"],
        "price_bounds": info["price_bounds"],
        "panels": None if legacy else info["panels"],
        "windows": None if legacy else info["windows"],
        "max_stages": None if legacy else info["max_stages"],
        "max_warps": None if legacy else info["max_warps"],
        "max_split_k": None if legacy else info["max_split_k"],
        "slice": window,
    }


def solve_gemm_schedule(
    m: int | Default = INHERIT,
    n: int | Default = INHERIT,
    k: int | Default = INHERIT,
    *,
    batch: int | Default = INHERIT,
    dtype: Any = None,
    policy: str | Default = INHERIT,
    device: GPU | str | ConstraintIR | None = None,
    epilogue_ops: Sequence[str] = (),
    operand_widths: Sequence[float] | None = None,
    top_k: int | Default = INHERIT,
    allow_split_k: bool = True,
    allow_stream_k: bool = True,
    allow_warp_spec: bool = True,
    target_name: str = "gemm",
    backend: GemmBackend = "model",
    inspect: Sequence[int] | None = None,
    inspect_mode: str | None = None,
    inspect_split_k: int | None = None,
    max_regs_per_thread: int | Default = INHERIT,
    max_workspace_bytes: int | None = None,
) -> dict[str, Any]:
    """Rank the joint GEMM domain induced by shape, target, lowering and policy.

    Use backend="triton" for direct-pointer dot tiles or "cuda" for the FMA strip. Supply
    inspect=(BM, BN, BK, warps) to explain a particular family's pipeline
    depths in domain["slice"]; the ranking and certificate remain unchanged.
    max_workspace_bytes bounds the split domain before ranking; zero permits
    every mode that can execute this shape without temporary storage.
    """
    defaults: ScheduleDefaults = ScheduleDefaults()
    constraints: ConstraintIR = defaults.target(device)
    policy_key: str = defaults.policy("gemm", policy)
    probe: _Slice | None = _probe(inspect, inspect_mode, inspect_split_k)
    spelling, widths = product_storage(
        constraints, str(defaults.dtype(dtype)), resolve_widths(operand_widths)
    )
    q: _Query = _Query(
        defaults.product(m, n, k, batch),
        spelling,
        constraints,
        resolve_policy(policy_key, GemmPolicy),
        defaults.count("top_k", top_k),
        bool(allow_split_k) and backend != "cuda",
        bool(allow_stream_k) and backend == "model",
        bool(allow_warp_spec) and backend == "model",
        defaults.count("max_regs", max_regs_per_thread, "max_regs_per_thread"),
        backend,
        workspace_budget(max_workspace_bytes),
        widths,
    )
    ep_list: tuple[str, ...] = ordered_epilogue(epilogue_ops)
    return _schedule_product(q, ep_list, str(target_name), policy_key, probe)


def _schedule_product(
    q: _Query, ep_list: tuple[str, ...], target_name: str, policy_key: str,
    probe: _Slice | None,
) -> Report:
    domain: Search = current_config().memoize(_search_cache)(q)
    report: Report = _report(q, domain, ep_list, target_name)
    report["domain"] = _describe_domain(q, domain, policy_key, probe)
    if q.operand_widths is not None:
        left, right, output = q.operand_widths
        report["domain"]["traffic_operand_bytes"] = {"left": left, "right": right, "output": output}
        report["problem"]["operand_widths"] = list(q.operand_widths)
    return report


def _report(
    q: _Query,
    domain: Search,
    ep_list: tuple[str, ...],
    target_name: str,
) -> Report:
    ref: Reference = domain.reference
    cap: ConstraintIR = q.constraints
    policy: GemmPolicy = q.policy
    dk: str = cap.canonical_format(q.dtype)
    numerics: Report = current_config().memoize(_contract_cache)(cap, policy, dk, q.product.k)
    best: Report | None = domain.rows[0] if domain.rows else None
    signed_delta_us: float = (
        ref.duration_us - best["_raw_est_us"] if best is not None else 0.0
    )
    est_saved_vs_naive_us: float = max(0.0, signed_delta_us)
    rows: list[Report] = [_candidate(r) for r in domain.rows]
    top_candidates: list[Report] = rows[: domain.selected]
    alternatives: list[Report] = rows[domain.selected :]
    rejected_summary: list[Report] = _rejections(domain)
    # Native selection already guarantees distinct schedule/tile/split signatures.
    autotune_configs: list[Report] = [
        row["triton_config"]
        for row in rows[: policy.autotune_limit]
        if "triton_config" in row
    ]
    falsification_conditions: list[str] = [
        "Reject custom schedule if idle-GPU wall-clock latency regresses vs cuBLASLt (`F.linear` / `torch._scaled_mm`).",
        f"Reject if matched `ptxas --verbose` shows register spilling (`spill stores > 0`) or exceeds {cap.limits.smem_per_cta / 1024.0:.0f} KiB/CTA SMEM.",
        "If Split-K/Stream-K is selected, verify L2 residency of FP32 partials; if partials evict weights, prefer smaller zero-workspace `(BM, BN)`.",
        "Validate forward + backward numerical parity against FP32 reference whenever changing reduction order or accumulation precision.",
    ]

    # The target's preferred pipeline can describe warp specialization
    # even when this particular grid has no producer/consumer split.
    note: str = f"{cap.arch}: no feasible schedule"
    if best:
        note = (
            f"{cap.arch}: {best['schedule_kind']}, {best['num_stages']}-stage, "
            f"{best['num_warps']} warps, {best['mma_instruction']}"
        )
        if best["schedule_kind"] == "warp_specialized_persistent":
            note += "; " + recommend_async_pipeline_note(
                cap, best["num_stages"], op_family="gemm"
            )
    if domain.info["unavailable_reason"]:
        emitter: str = "CUDA" if q.backend == "cuda" else "Triton"
        note += f"; {emitter} unavailable: {domain.info['unavailable_reason']}"
        autotune_configs.clear()

    return {
        "target": target_name,
        "problem": {"batch": q.product.batch, "M": q.product.m, "N": q.product.n, "K": q.product.k, "dtype": dk},
        "device": cap.profile.name,
        "constraint_revision": cap.revision(),
        "arch": cap.arch,
        "pipeline_isa_note": note,
        "baseline_assumed_tile": {
            "BLOCK_M": ref.bm,
            "BLOCK_N": ref.bn,
            "cta_count": ref.ctas,
            "wave_efficiency": round(ref.wave, 4),
            "m_tail_utilization_pct": round(ref.m_utilization * 100.0, 1),
            "n_tail_utilization_pct": round(ref.n_utilization * 100.0, 1),
            "est_us": round(ref.duration_us, 3),
        },
        "n_candidates_evaluated": domain.attempted,
        "n_feasible": domain.feasible,
        "rejection_histogram": domain.histogram.copy(),
        "best_schedule": top_candidates[0].copy() if top_candidates else None,
        "top_candidates": top_candidates,
        "alternatives": alternatives,
        "rejected_candidates": rejected_summary[: policy.explain_limit],
        "est_delta_vs_naive_us": round(signed_delta_us, 3),
        "est_saved_vs_naive_us": round(est_saved_vs_naive_us, 3),
        "epilogue_fusion": {
            "ops": ep_list,
            "eliminated_hbm_mib": round(
                (ref.epilogue_bytes if ep_list else 0.0) / (1024.0**2), 4
            ),
            "eliminated_launches": int(bool(ep_list)),
            "est_saved_us": round(ref.epilogue_us, 3) if ep_list else 0.0,
            "recommended_backend": (
                "cuBLASLt epilogue / CUTLASS EVT / fused Triton epilogue"
                if ep_list
                else "none"
            ),
        },
        "numerical_contract": numerics.copy(),
        "triton_autotune_configs": autotune_configs,
        "falsification_conditions": falsification_conditions,
        "evidence": {
            "shape_and_mma_atom": "STATIC",
            "cta_count_tail_smem_workspace_swizzle": "DERIVED",
            "register_pressure_occupancy_l2_reuse_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
