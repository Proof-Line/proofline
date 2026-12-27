"""Bind hardware and request snapshots to the native GEMM planner.

The recommender and proof share a lowering. Certificates visit the full domain
and keep the best row for each tracked predicate signature. The low-level
feasibility() API still exposes every row, including objective ties.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any

from proofline._native import occupancy, schedule
from proofline.config import current_config
from proofline.hardware.arch_specs import _occupancy_report
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.hardware.devices import GPU
from proofline.scheduling.defaults import INHERIT, ScheduleDefaults, workspace_domain
from proofline.scheduling.layout_policy import LAYOUT
from proofline.scheduling.policies import GemmBackend, GemmPolicy, resolve_policy

if TYPE_CHECKING:
    from proofline._native import gemm_search

Report = dict[str, Any]
Strategy = tuple[str, int, int, int, float, float]


def ordered_epilogue(operations: Sequence[str]) -> tuple[str, ...]:
    """A single operation and a sequence use the same ordered reduction program."""
    names: Sequence[str] = (operations,) if isinstance(operations, str) else operations
    return tuple(name.strip() for name in names if name.strip())


@dataclass(frozen=True)
class Machine:
    limits: occupancy.Limits
    sms: int
    bandwidth: float
    dram_latency: float
    alu_rate: float
    launch: float


def machine(dev: GPU | ConstraintIR) -> Machine:
    return _machine(compile_constraints(dev))


@lru_cache(maxsize=128)
def _machine(target: ConstraintIR) -> Machine:
    return Machine(
        target.limits,
        int(target.device_facts()["sms"]),
        target.profile.bandwidth(),
        target.architecture_facts()["est_dram_latency_ns"] * 1e-9,
        target.profile.peak_flops("fp32"),
        target.profile.graph_seconds(),
    )


@dataclass(frozen=True)
class Gemm:
    m: int
    n: int
    k: int
    batch: int
    element_bytes: float
    mma_rate: float
    l2_rate: float
    l2_bytes: float
    tmem_per_sm: float
    has_tmem: bool


@dataclass(frozen=True)
class Axes:
    blocks: tuple[tuple[int, int, float, bool], ...]
    inner: tuple[tuple[int, int, float], ...]
    strategies: tuple[Strategy, ...]
    max_registers: int
    barrier_bytes: int
    exhaustive: bool
    reference: tuple[int, int]


@dataclass(frozen=True)
class Reference:
    ctas: int
    wave: float
    m_utilization: float
    n_utilization: float
    duration_us: float
    epilogue_bytes: float
    epilogue_us: float
    bm: int
    bn: int


@dataclass(frozen=True)
class Search:
    reference: Reference
    rows: list[Report]
    rejected: list[Report]
    attempted: int
    feasible: int
    selected: int
    histogram: dict[str, int]
    info: Report
    inspect: Callable[[int, int, int, int, str, int], Report]
    dominated_split: tuple[int, int] | None = None


def _prepare(
    constraints: ConstraintIR, spelling: str, policy: GemmPolicy
) -> gemm_search.GemmPlanner:
    from proofline._native import gemm_search

    return gemm_search.GemmPlanner(
        constraints, spelling, policy, LAYOUT["shared_memory"]
    )


def _planner_cache() -> Callable[
    [ConstraintIR, str, GemmPolicy], gemm_search.GemmPlanner
]:
    return lru_cache(maxsize=128)(_prepare)


def prepare_gemm_planner(
    dev: GPU | ConstraintIR, dtype: Any, policy: GemmPolicy | None = None
) -> gemm_search.GemmPlanner:
    """Bind the same typed planner for code generation, recommendations and proofs."""
    if policy is None:
        policy = resolve_policy(ScheduleDefaults().policy("gemm", INHERIT), GemmPolicy)
    if dtype is None:
        raise ValueError("MMA dtype must be explicitly specified (got None)")
    # ISA aliases distinguish instructions sharing a throughput channel.
    spelling: str = str(dtype).strip().lower().removeprefix("torch.")
    return current_config().memoize(_planner_cache)(
        compile_constraints(dev), spelling, policy
    )


def _simulate_l2_swizzle_reuse(
    tiles_m: int,
    tiles_n: int,
    bm: int,
    bn: int,
    k: int,
    b_elem: float,
    n_sm: int,
    l2_bytes: float,
) -> tuple[int, float]:
    return schedule.grouped_reuse(
        tiles_m,
        tiles_n,
        bm * (k * b_elem),
        bn * (k * b_elem),
        n_sm,
        l2_bytes,
        resolve_policy("gemm", GemmPolicy),
    )


def _simulate_stream_k_partitions(
    base_ctas: int, k_iters: int, persistent_ctas: int
) -> tuple[int, float, int]:
    return schedule.partitions(base_ctas, k_iters, max(1, persistent_ctas))


def triton_config(row: Report, policy: GemmPolicy) -> Report:
    """Render a single selected tile for both report and exact-domain witnesses."""
    bm, bn, bk = row["BLOCK_M"], row["BLOCK_N"], row["BLOCK_K"]
    ws: bool = row["schedule_kind"] == "warp_specialized_persistent"
    triton: Report = {
        "BLOCK_SIZE_M": bm,
        "BLOCK_SIZE_N": bn,
        "BLOCK_SIZE_K": bk,
        "GROUP_SIZE_M": row["group_m"],
        "SPLIT_K": row["split_k"],
        "num_stages": row["num_stages"],
        "num_warps": row["num_warps"],
        "schedule_kind": row["schedule_kind"],
    }
    if ws:
        triton.update(
            warp_specialized=True,
            producer_warps=policy.producer_warps,
            consumer_warps=row["num_warps"] - policy.producer_warps,
        )
    return triton


def _describe(
    row: Report,
    shape: tuple[int, int, int],
    weights: float,
    smem_limit_bytes: float,
    policy: GemmPolicy,
    mma: str,
    atom: tuple[int, int, int],
    audits: dict[int, Report],
) -> None:
    bm, bn, bk = row["BLOCK_M"], row["BLOCK_N"], row["BLOCK_K"]
    ws: bool = row["schedule_kind"] == "warp_specialized_persistent"
    audit: Report = audits[bk]
    workspace: float = row["_raw_ws_alloc_b"]
    dram: float = row.pop("_dram_bytes")
    shared_bytes: float = row.pop("_smem_bytes")
    smem_kb: float = shared_bytes / 1024.0
    cliff: int | None = row["next_reg_cliff_down"] or None
    m, n, k = shape

    def tail(size: int, tile: int) -> float:
        return round((size / (-(-size // tile) * tile)) * 100.0, 1)

    row.update(
        _raw_smem_kb=smem_kb,
        mma_instruction=mma
        if ws or (bm >= atom[0] and bn >= atom[1])
        else policy.fallback_instruction,
        mma_atom=list(atom),
        smem_swizzle=audit["recommended_mode"],
        smem_bank_audit=audit.copy(),
        m_tail_utilization_pct=tail(m, bm),
        n_tail_utilization_pct=tail(n, bn),
        k_tail_utilization_pct=tail(k, bk),
        staged_smem_kb=round(smem_kb, 2),
        shared_bytes=shared_bytes,
        smem_limit_per_cta_kb=round(smem_limit_bytes / 1024.0, 1),
        tmem_kb=round(row.pop("_tmem_bytes") / 1024.0, 2),
        occupancy_pct=round(row["_raw_occ_pct"], 1),
        next_reg_cliff_down=cliff if row["occupancy_limiter"] == "registers" else None,
        latency_hidden=None,
        est_l2_reuse_ratio=round(row.pop("_reuse"), 3),
        workspace_bytes=workspace,
        est_dram_traffic_bytes=dram,
        split_k_workspace_mib=round(workspace / 2**20, 3),
        workspace_io_mib=round(2 * workspace / 2**20, 3),
        workspace_vs_weights_pct=round(100.0 * workspace / max(weights, 1.0), 1),
        est_dram_traffic_mib=round(dram / 2**20, 3),
        est_reduce_us=round(row.pop("_reduction_us"), 3),
        est_effective_us=round(row["_raw_est_us"], 3),
    )


def enabled_modes(
    policy: GemmPolicy, split: bool, stream: bool, specialized: bool,
) -> tuple[str, ...]:
    """The displayed domain and its certificate use the same policy mask."""
    allowed: dict[str, bool] = {
        "data_parallel": True,
        "split_k_two_stage": split,
        "stream_k_persistent": stream,
        "warp_specialized_persistent": specialized,
    }
    return tuple(name for name in policy.modes if allowed[name])


def resolve_widths(
    widths: Sequence[float] | None,
) -> tuple[float, float, float] | None:
    """Normalize external operands into a hashable search identity."""
    if widths is None:
        return None
    from proofline._utils import strict_float

    if len(widths) != 3:
        raise ValueError("operand_widths must list left, right and output element bytes")
    left, right, output = (
        strict_float(value, "operand_widths", exclusive_min=0.0) for value in widths
    )
    return left, right, output


def enumerate_gemm(
    m: int,
    n: int,
    k: int,
    batch: int,
    dtype: str,
    constraints: ConstraintIR,
    *,
    policy: GemmPolicy,
    allow_split_k: bool = True,
    allow_stream_k: bool = True,
    allow_warp_spec: bool = True,
    max_regs_per_thread: int,
    exhaustive_for_proof: bool,
    top_k: int = 0,
    backend: GemmBackend = "model",
    max_workspace_bytes: int | None = None,
    operand_widths: tuple[float, float, float] | None = None,
) -> Search:
    from proofline._native.gemm_search import GemmRequest

    limits: occupancy.Limits = constraints.limits
    isa: Report = constraints.instruction(dtype)
    atom: tuple[int, int, int] = isa["atom"]
    mma: str = isa["instruction_family"]
    planner: gemm_search.GemmPlanner = prepare_gemm_planner(constraints, dtype, policy)
    request: GemmRequest = GemmRequest(
        m,
        n,
        k,
        batch,
        max_regs_per_thread,
        top_k,
        allow_split_k,
        allow_stream_k,
        allow_warp_spec,
        exhaustive_for_proof,
        backend,
        max_workspace_bytes,
    )
    result, bm, bn, witness, audits, info = planner.solve(request, operand_widths)
    info.update(workspace_domain(info["workspace_capacity_bytes"], max_workspace_bytes))
    if backend == "cuda":
        atom = (1, 1, 1)
        mma = "fma.rn.f32"
        info["instruction_status"] = (
            "unsupported" if info["unavailable_reason"] else "native"
        )
    else:
        info["instruction_status"] = isa["status"]
    info["instruction_family"] = mma
    facts: Report = constraints.architecture_facts()
    info["stage_axis"] = (
        "async_stages"
        if backend != "cuda" and (facts["has_cp_async"] or facts["has_tma"])
        else "sync_stages"
    )
    if backend == "triton":
        # Bank repair describes a possible staged layout. Triton itself
        # chooses the layout; its actual panel has no explicit row padding.
        for audit in audits.values():
            audit["scope"] = "analytical_alternative"
    elif backend == "cuda":
        for audit in audits.values():
            audit["scope"] = "right_operand_warp"
    rows, failures, histogram, attempted, feasible, selected, baseline = result
    weights: float = (
        batch
        * k
        * n
        * (operand_widths[1] if operand_widths else constraints.profile.storage_bytes(constraints.canonical_format(dtype)))
    )
    for row in rows:
        _describe(
            row, (m, n, k), weights, limits.smem_per_cta, policy, mma, atom, audits
        )
        if backend != "cuda":
            row["triton_config"] = triton_config(row, policy)
    rejected: list[Report] = []
    for kind, tile, regs, smem, bucket in failures[: policy.explain_limit]:
        if bucket == "tmem_limit":
            del tile["num_warps"]
            size: float = tile["BLOCK_M"] * tile["BLOCK_N"] * 4 / 1024.0
            reason: str = f"TMEM accumulator ({size:.1f} KiB) > {constraints.arch} TMEM limit ({constraints.tensor_memory_bytes / 1024.0:.0f} KiB)"
        elif bucket == "workspace_cap_exceeded":
            reason = f"{kind} exceeds the {info['workspace_limit_bytes']} B workspace limit"
        else:
            occ: Report = _occupancy_report(
                regs,
                tile["num_warps"] * limits.warp_size,
                smem,
                constraints.arch,
                limits,
            )
            reason = occ["infeasible_reason"] or (
                f"est regs/thread ({occ['quantized_regs_per_thread']}) > cap ({max_regs_per_thread})"
            )
        rejected.append(
            {"schedule_kind": kind, "tile": tile, "bucket": bucket, "reason": reason}
        )
    return Search(
        Reference(*baseline, bm, bn),
        rows,
        rejected,
        attempted,
        feasible,
        selected,
        histogram,
        info,
        partial(planner.inspect, request, operand_widths=operand_widths),
        witness,
    )
