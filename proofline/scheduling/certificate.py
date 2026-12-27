"""Z3 feasibility in the complete, unrounded schedule domain."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.hardware.devices import GPU
from proofline.scheduling.defaults import (
    INHERIT,
    Default,
    ScheduleDefaults,
    workspace_budget,
    workspace_domain,
)
from proofline.scheduling.gemm_domain import (
    enabled_modes,
    prepare_gemm_planner,
    resolve_widths,
    triton_config,
)
from proofline.scheduling.policies import GemmBackend, GemmPolicy, resolve_policy

if TYPE_CHECKING:
    from proofline._native.gemm_search import GemmDomain, GemmPlanner


def prove_schedule_z3(
    m: int | Default = INHERIT,
    n: int | Default = INHERIT,
    k: int | Default = INHERIT,
    device: GPU | str | ConstraintIR | None = None,
    *,
    batch: int | Default = INHERIT,
    dtype: Any = None,
    operand_widths: Sequence[float] | None = None,
    policy: str | Default = INHERIT,
    backend: GemmBackend = "model",
    target_us: float | None = None,
    allow_split_k: bool = True,
    allow_stream_k: bool = True,
    allow_warp_spec: bool = True,
    max_regs_per_thread: int | Default = INHERIT,
    max_workspace_bytes: int | None = None,
    min_occupancy_pct: float | Default = INHERIT,
) -> dict[str, Any]:
    """Check GEMM latency feasibility over all hardware-legal points of the policy.

    This certificate minimizes latency and then maximizes occupancy. The report's
    recommendation ranking is independent (e.g. minimum workspace first).
    Select backend="triton" or "cuda" for that emitter's parameter and allocation rules.

    The full search streams into one optimum per truth pattern of the tracked
    predicates. This preserves feasibility for every subset of those predicates
    (including unsat cores). Z3 compares exact ratios of the unrounded values;
    the native optimum is also available without the optional Z3 package.
    """
    defaults: ScheduleDefaults = ScheduleDefaults()
    policy_name: str = defaults.policy("gemm", policy)
    options: GemmPolicy = resolve_policy(policy_name, GemmPolicy)
    if not (allow_split_k and allow_stream_k and allow_warp_spec):
        modes: tuple[str, ...] = enabled_modes(options, allow_split_k, allow_stream_k, allow_warp_spec)
        options = replace(options, modes=modes)
    if min_occupancy_pct is INHERIT:
        min_occupancy_pct = options.proof_min_occupancy_pct
    m_i: int = defaults.count("m", m)
    n_i: int = defaults.count("n", n)
    k_i: int = defaults.count("k", k)
    b_i: int = defaults.count("batch", batch)
    max_regs_i: int = defaults.count("max_regs", max_regs_per_thread, "max_regs_per_thread")
    max_workspace_bytes = workspace_budget(max_workspace_bytes)
    if target_us is not None and (
        isinstance(target_us, bool)
        or not isinstance(target_us, (int, float))
        or not math.isfinite(float(target_us))
        or float(target_us) < 0.0
    ):
        raise ValueError(f"target_us must be finite and >= 0 or None, got {target_us!r}")
    if (
        isinstance(min_occupancy_pct, bool)
        or not isinstance(min_occupancy_pct, (int, float))
        or not math.isfinite(float(min_occupancy_pct))
        or float(min_occupancy_pct) < 0.0
    ):
        raise ValueError(f"min_occupancy_pct must be finite and >= 0, got {min_occupancy_pct!r}")

    cap: ConstraintIR = (
        device if isinstance(device, ConstraintIR) else compile_constraints(defaults.device(device))
    )
    dtype = defaults.dtype(dtype)
    dk: str = cap.canonical_format(str(dtype))
    b_elem: float = cap.profile.storage_bytes(dk)
    w_flops: float = 2.0 * float(b_i * m_i * n_i * k_i)
    widths: tuple[float, float, float] | None = resolve_widths(operand_widths)
    left, right, output = widths or (b_elem, b_elem, b_elem)
    q_comp: float = b_i * (m_i * k_i * left + k_i * n_i * right + m_i * n_i * output)
    compute_dtype: str = "fp32" if backend == "cuda" else dk
    compute_unit: str = "fp32_fma" if backend == "cuda" else "tensor_core"
    f_tc: float = max(cap.profile.peak_flops(compute_dtype), 1.0)
    bw: float = max(cap.profile.bandwidth(), 1.0)
    tau_g_us: float = cap.profile.graph_seconds() * 1e6
    roof_comp_us: float = (w_flops / f_tc) * 1e6
    roof_mem_us: float = (q_comp / bw) * 1e6
    walls: tuple[float, float, float] = roof_comp_us, roof_mem_us, tau_g_us

    planner: GemmPlanner = prepare_gemm_planner(cap, dtype, options)
    domain: GemmDomain = planner.certificate(
        m_i, n_i, k_i, b_i, max_regs_i, float(min_occupancy_pct), walls, target_us, backend,
        max_workspace_bytes, widths,
    )
    report: dict[str, Any] = {
        "constraint_revision": cap.revision(),
        "policy": policy_name,
        "backend": backend,
        **workspace_domain(cap.profile.usable_vram_bytes() or None, max_workspace_bytes),
        "domain_reduction": "exact_predicate_partition",
        "n_domain_attempted": domain.attempted,
        "rejection_histogram": domain.histogram,
        "n_domain_candidates": domain.feasible,
        "n_domain_representatives": len(domain),
        "abs_roofline_floor_us": round(max(walls), 3),
        "walls_us": {
            f"{compute_unit}_throughput_wall": roof_comp_us,
            "hbm_bandwidth_wall": roof_mem_us,
            "kernel_launch_wall": tau_g_us,
        },
        "min_occupancy_pct": min_occupancy_pct,
        "target_us": target_us,
        "witness_schedule": None,
        "witness_schedule_kind": None,
        "witness_est_us": None,
        "witness_est_us_exact": None,
        "unsat_core": [],
        "assumptions": [
            "finite_enumerated_gemm_domain",
            "cold_dram_operands_for_compulsory_io_wall",
            "explicit_idealized_roofline_and_microarch_priors",
        ],
        "evidence": "MODEL_DERIVED",
    }
    if widths:
        report["operand_widths"] = list(widths)
    if domain.feasible == 0:
        return {**report, "solver": "domain_check", "status": "EMPTY_SEARCH_SPACE"}

    points: list[tuple[float, float, int, float]] = domain.points()

    def witness(index: int, solver: str) -> dict[str, Any]:
        row: dict[str, Any]
        latency: float
        row, latency = domain.candidate(index)
        return {
            **report,
            "solver": solver,
            "status": "SAT",
            "optimality_proven_in_domain": True,
            "witness_schedule": triton_config(row, options),
            "witness_schedule_kind": row["schedule_kind"],
            "witness_est_us": round(latency, 3),
            "witness_est_us_exact": latency,
            "witness_occupancy_pct_exact": points[index][3],
        }

    try:
        import z3
    except ImportError:
        if domain.witness is not None:
            return witness(domain.witness, "static_fallback")
        diag: list[str] = []
        if target_us is not None:
            if float(target_us) < roof_comp_us:
                diag.append(f"{compute_unit}_wall({roof_comp_us:.3f}us > target {target_us}us)")
            if float(target_us) < roof_mem_us:
                diag.append(f"hbm_bandwidth_wall({roof_mem_us:.3f}us > target {target_us}us)")
            if float(target_us) < tau_g_us:
                diag.append(f"graph_launch_wall({tau_g_us:.3f}us > target {target_us}us)")
        if not diag:
            diag.append("no_enumerated_candidate_satisfies_joint_occupancy_and_target")
        return {
            **report,
            "solver": "static_fallback",
            "status": "UNSAT",
            "diagnostic_reasons": diag,
        }

    # Use a private Z3 context: concurrent device studies can finish the
    # native traversal at the same time and Z3 contexts are thread-affine.
    context: Any = z3.Context()

    def exact(value: float) -> Any:
        # Preserve one-ULP differences between the launch floor and the bound.
        numerator: int
        denominator: int
        numerator, denominator = value.as_integer_ratio()
        return z3.Q(numerator, denominator, ctx=context)

    solver: Any = z3.Solver(ctx=context)
    solver.set(unsat_core=True)
    index: Any = z3.Int("sched_idx", ctx=context)
    latency: Any = z3.Real("t_lat_us", ctx=context)
    shared: Any = z3.Real("smem_kb", ctx=context)
    registers: Any = z3.Int("regs_per_thread", ctx=context)
    occupancy: Any = z3.Real("occupancy_pct", ctx=context)

    # Keep every named predicate in sync with the native partition. A new
    # test can distinguish two points that used to have identical signatures.
    for label, floor in report["walls_us"].items():
        solver.assert_and_track(latency >= exact(floor), label)
    solver.assert_and_track(
        shared <= exact(cap.limits.smem_per_cta / 1024.0), f"smem_per_cta_limit_{cap.arch}"
    )
    solver.assert_and_track(
        registers <= min(cap.limits.max_registers_per_thread, max_regs_i), "register_file_limit"
    )
    solver.assert_and_track(
        occupancy >= exact(float(min_occupancy_pct)), "min_occupancy_requirement"
    )
    if target_us is not None:
        solver.assert_and_track(latency <= exact(float(target_us)), "requested_target_latency")

    rows: list[Any] = [
        z3.And(
            index == i,
            latency == exact(time),
            shared == exact(smem),
            registers == regs,
            occupancy == exact(occ),
        )
        for i, (time, smem, regs, occ) in enumerate(points)
    ]
    solver.assert_and_track(z3.Or(*rows), "enumerated_tile_schedule_domain")

    result: Any = solver.check()
    if result == z3.unknown:
        return {
            **report,
            "solver": "z3",
            "status": "UNKNOWN",
            "reason": solver.reason_unknown(),
        }
    if result == z3.sat:
        # Only the all-true class can satisfy the conjunction. Its real tile
        # already minimizes latency and then maximizes occupancy over the class.
        return witness(int(solver.model().eval(index).as_long()), "z3")

    return {
        **report,
        "solver": "z3",
        "status": "UNSAT",
        "unsat_core": sorted(str(a) for a in solver.unsat_core()),
    }
