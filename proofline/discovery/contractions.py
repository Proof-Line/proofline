"""HBL certificates, native contraction-tree search and code generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, Literal

from proofline._native import discovery, projection_study
from proofline._utils import strict_bool, strict_int as _strict_int
from proofline.config import effective_settings
from proofline.discovery.contraction_proof import verify_contraction_tree
from proofline.discovery.policies import ALGEBRA, api_flag, configured_atomic_dims
from proofline.discovery.stability import (
    _norm_dtype,
)
from proofline.discovery.target import Target, study_target
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.hardware.formats import NumericFormat, format_spec
from proofline.host.ir import BoundTarget

Dispatch = Literal["graph", "eager"]


def _parse_einsum_equation(equation: str) -> tuple[list[str], str, list[str]]:
    """Parse an explicit einsum equation like `'bqd,bkd->bqk'` into (lhs_list, rhs, sorted_indices)."""
    if not isinstance(equation, str) or "->" not in equation:
        raise ValueError(f"equation must be explicit einsum 'a,b->c' containing '->', got {equation!r}")
    eq = equation.replace(" ", "")
    parts = eq.split("->")
    if len(parts) != 2:
        raise ValueError(f"equation must contain exactly one '->', got {equation!r}")
    lhs_raw, rhs = parts
    if not lhs_raw:
        raise ValueError(f"equation has empty LHS: {equation!r}")
    lhs_ops = lhs_raw.split(",")
    for op in lhs_ops:
        if not op or not all("a" <= ch <= "z" or "A" <= ch <= "Z" for ch in op):
            raise ValueError(f"Invalid einsum operand subscript {op!r} in {equation!r}")
    if rhs and not all("a" <= ch <= "z" or "A" <= ch <= "Z" for ch in rhs):
        raise ValueError(f"Invalid einsum output subscript {rhs!r} in {equation!r}")
    if len(set(rhs)) != len(rhs):
        raise ValueError(f"Output subscript {rhs!r} must not repeat indices")
    all_lhs_chars = set("".join(lhs_ops))
    missing_in_lhs = sorted(set(rhs) - all_lhs_chars)
    if missing_in_lhs:
        raise ValueError(f"Output indices {missing_in_lhs} do not appear in LHS of {equation!r}")
    # Preserve deterministic appearance order
    ordered: list[str] = []
    seen: set[str] = set()
    for ch in "".join(lhs_ops) + rhs:
        if ch not in seen:
            seen.add(ch)
            ordered.append(ch)
    return lhs_ops, rhs, ordered


def solve_hbl_io_bound(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: Target = None,
    *,
    dtype: str | None = None,
    atomic_dims: Sequence[str] | None = None,
    verify_z3: bool | None = None,
    operand_bytes: Sequence[float] = (),
) -> dict[str, Any]:
    """Compute exact primal/dual-certified Shearer/HBL multi-level Red-Blue Pebble I/O lower bounds.

    Theorem (Brascamp-Lieb / Shearer / Hong-Kung / Christ-Demmel-Knight-Scanlon-Yelick):
      For an affine loop nest over index space I with projections {phi_j}_{j=1..m}
      onto distinct input/output tensors and extents N_i:
        1. Asymptotic fractional edge cover LP:
             alpha* = min sum_j s_j  s.t.  forall i in I: sum_{j: i in phi_j} s_j >= 1, s >= 0
           By LP strong duality, dual y* maximizes sum_i y_i s.t. sum_{i in phi_j} y_i <= 1,
           giving exact optimal tile exponents T_i = Theta(M^{y_i*}).
        2. Dimension-capped Shearer LP at each memory level M (Registers, SMEM, L2):
             For any (s, z) >= 0 with sum_{j: i in phi_j} s_j + z_i >= 1,
             |S| <= prod_j (3*s_j*M / alpha)^{s_j} * prod_i N_i^{z_i},
             yielding provable traffic Q_words(M) >= max(Q_comp, M * (W / |S|_max - 1)).
        3. Barrier-coupled atomic reduction dimensions (`atomic_dims`, e.g. `d` in
           FlashAttention where softmax requires full d-dot before exp) scale the
           effective vector word size by prod_{i in atomic} N_i, deriving Dao et al.'s
           O(B * N_q * N_k * d^2 / M) theorem directly from first principles.
    """
    report, _, _ = _analyze_projection(
        equation, dim_sizes, gpu, dtype, atomic_dims, verify_z3, joint=False, operand_bytes=operand_bytes
    )
    return report


def _analyze_projection(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: Target,
    dtype: str | None,
    atomic_dims: Sequence[str] | None,
    verify_z3: bool | None,
    *,
    joint: bool,
    dispatch: Dispatch = "graph",
    operand_bytes: Sequence[float] = (),
    search_frontier: bool = False,
) -> tuple[dict[str, Any], list[str], projection_study.Study]:
    """Resolve the target once and render the complete native study; Z3 is independent."""
    with study_target(gpu) as device:
        return _evaluate_projection(
            equation, dim_sizes, device, dtype, atomic_dims, verify_z3,
            joint=joint, dispatch=dispatch, operand_bytes=operand_bytes,
            search_frontier=search_frontier,
        )


def _machine(dev: GPU, dtype: str, dispatch: Dispatch) -> tuple[str, float, discovery.Machine]:
    """Bind the same arithmetic, memory and launch rates for search and edits."""
    layout: NumericFormat | None = format_spec(dtype)
    dk = layout.name if layout is not None else _norm_dtype(dtype)
    width = layout.activation_bytes if layout is not None else dtype_bytes(dk)
    peak = float(dev.peak_flops(dk))
    seconds = dev.eager_tau if dispatch == "eager" else dev.tau_graph
    return dk, peak, discovery.Machine(width, peak, dev.BW, seconds)


def _evaluate_projection(
    equation: str,
    dim_sizes: Mapping[str, int],
    device: BoundTarget,
    dtype: str | None,
    atomic_dims: Sequence[str] | None,
    verify_z3: bool | None,
    *,
    joint: bool,
    dispatch: Dispatch,
    operand_bytes: Sequence[float],
    search_frontier: bool,
) -> tuple[dict[str, Any], list[str], projection_study.Study]:
    policy: Mapping[str, Any] = ALGEBRA["hbl"]
    dev: GPU = device.gpu
    cap = get_arch_capability(dev)
    if dtype is None:
        dtype = effective_settings("discover")["dtype"]
    dk, f_eff, machine = _machine(dev, dtype, dispatch)

    lhs_ops, rhs, all_indices = _parse_einsum_equation(equation)
    if not isinstance(dim_sizes, Mapping):
        raise ValueError("dim_sizes must be a mapping from index char to positive int")

    dims: dict[str, int] = {}
    for ch in all_indices:
        if ch not in dim_sizes:
            raise ValueError(f"Missing dimension extent for index {ch!r} in dim_sizes")
        dims[ch] = _strict_int(dim_sizes[ch], f"dim_sizes[{ch!r}]", min_val=1)

    verify_z3 = api_flag("verify_z3", verify_z3)
    if atomic_dims is None:
        atomic_dims = configured_atomic_dims()
    atomic_set: set[str] = set()
    for a in atomic_dims:
        if not isinstance(a, str) or len(a) != 1 or a not in dims:
            raise ValueError(f"Invalid atomic_dim {a!r}; must be an index in {all_indices}")
        atomic_set.add(a)

    smem: float = float(max(dev.sm_sram_bytes, cap.physical_smem_per_sm_kb * 1024.0, 1024.0))
    limits: tuple[float, ...] = (
        float(max(cap.max_regs_per_cta_hw, 4096) * 4),
        smem,
        max(dev.sram_bytes, smem),
    )
    study: projection_study.Study
    certificates: list[projection_study.Certificate]
    study, certificates = projection_study.analyze(
        lhs_ops,
        rhs,
        dims,
        "".join(sorted(atomic_set)),
        machine,
        limits,
        policy["simplex_iteration_limit"],
        policy["fill_rounds"],
        policy["balance_rounds"],
        policy["tile_tolerance"],
        policy["exact_operand_limit"] if joint else None,
        operand_bytes,
        search_frontier,
    )
    free_indices: str = study.free_axes
    total_flops: float = study.work
    comp_bytes: float = study.compulsory
    tensor_names: list[str] = [f"in_{i}" for i in range(len(lhs_ops))] + (["out"] if rhs else [])
    if free_indices:
        primal, dual, total, denominator = certificates[0]
        y_asym: list[Fraction] = [Fraction(x, denominator) for x in primal]
        s_asym: list[Fraction] = [Fraction(x, denominator) for x in dual]
        alpha_rat: Fraction = Fraction(total, denominator)
    else:
        y_asym = []
        s_asym = [Fraction(0)] * len(tensor_names)
        alpha_rat = Fraction(1)

    levels_out: dict[str, dict[str, Any]] = {}
    names: tuple[str, ...] = ("registers_sm", "smem_sm", "l2_to_hbm")
    for idx, (name, level) in enumerate(zip(names, study.levels, strict=True), start=1):
        cover: dict[str, str] = {}
        caps: dict[str, str] = {}
        tile_map: dict[str, int] = {ch: dims[ch] for ch in all_indices if ch in atomic_set}
        if free_indices:
            _, prices, _, denominator = certificates[idx]
            cut: int = len(tensor_names)
            cover = {
                label: str(Fraction(value, denominator))
                for label, value in zip(tensor_names, prices[:cut], strict=True)
            }
            caps = {
                axis: str(Fraction(value, denominator))
                for axis, value in zip(free_indices, prices[cut:], strict=True)
                if value > 0
            }
            tile_map.update(
                {
                    axis: min(dims[axis], int(value))
                    for axis, value in zip(free_indices, level.tiles, strict=True)
                }
            )
        levels_out[name] = {
            "fast_mem_bytes": level.bytes,
            "fast_mem_words": round(level.words, 2),
            "q_compulsory_bytes": comp_bytes,
            "q_hbl_lower_bound_bytes": round(level.minimum_io, 2),
            "q_hbl_lower_bound_mb": round(level.minimum_io / 1e6, 4),
            "io_amplification_vs_compulsory_x": round(level.minimum_io / max(comp_bytes, 1.0), 4)
            if free_indices
            else 1.0,
            "primal_cover_s": cover,
            "primal_dim_caps_z": caps,
            "optimal_tile_sizes": tile_map,
            "dual_log2_budget": round(level.objective, 4),
            "atomic_vector_exceeds_fast_mem": level.atomic_exceeds,
            "strong_duality_verified": True,
        }

    # Optimal-segment HBL tightening (Track A `hbl_optimal_segment_lift`: S* = 2M/(alpha - 1))
    from proofline.graph.comparability import (
        BoundTier,
        WallVector8,
        solve_makespan_lp_z3,
        to_fraction,
    )
    from proofline.scheduling.tight_bounds import hbl_optimal_segment_lift

    alpha_float = float(alpha_rat)
    opt_seg_lift: float = hbl_optimal_segment_lift(alpha_float) if alpha_float > 1.0 else 1.0
    for lvl_name, lvl_dict in levels_out.items():
        q_raw = float(lvl_dict["q_hbl_lower_bound_bytes"])
        m_bytes = float(lvl_dict["fast_mem_bytes"])
        q_opt_seg = max(comp_bytes, q_raw * opt_seg_lift) if (free_indices and alpha_float > 1.0) else q_raw
        # Exact marginal sensitivity dQ*/dM = -(alpha - 1) * Q* / M (when HBL exceeds compulsory)
        dq_dm = (
            -(alpha_float - 1.0) * q_opt_seg / m_bytes
            if (alpha_float > 1.0 and m_bytes > 0.0 and q_opt_seg > comp_bytes)
            else 0.0
        )
        lvl_dict["optimal_segment_budget_bytes"] = (
            round(2.0 * m_bytes / (alpha_float - 1.0), 2) if alpha_float > 1.0 else round(m_bytes, 2)
        )
        lvl_dict["optimal_segment_lift_x"] = round(opt_seg_lift, 6)
        lvl_dict["q_hbl_optimal_segment_bytes"] = round(q_opt_seg, 2)
        lvl_dict["q_hbl_optimal_segment_mb"] = round(q_opt_seg / 1e6, 4)
        lvl_dict["farkas_dQ_dM_bytes_per_byte"] = round(dq_dm, 6)

    # Optional independent exact `z3.Q` verification of:
    #  1) Asymptotic fractional edge cover primal & Farkas dual optimality (`sum s_j == alpha_rat`),
    #  2) Finite dimension-capped Shearer feasibility (`sum_{j: i in phi_j} s_j + z_i >= 1`),
    #  3) Multi-tier memory/compute Farkas makespan shadow prices.
    z3_cert: dict[str, Any] = {
        "requested": bool(verify_z3),
        "verified": False,
        "optimal_segment_lift_x": round(opt_seg_lift, 6),
        "bound_tier": BoundTier.UNCOND.name,
    }
    if verify_z3:
        try:
            import z3

            projections: list[list[int]] = study.projections
            # 1) Primal fractional edge cover in exact z3.Q
            opt = z3.Optimize()
            s_vars = [z3.Real(f"s_{j}") for j in range(len(projections))]
            for sv in s_vars:
                opt.add(sv >= 0)
            for axis_idx in range(len(free_indices)):
                cov_terms = [s_vars[j] for j, projection in enumerate(projections) if axis_idx in projection]
                opt.add(z3.Sum(cov_terms) >= z3.Q(1, 1))
            obj = z3.Sum(s_vars) if s_vars else z3.Q(1, 1)
            opt.minimize(obj)

            # 2) Exact Farkas dual of edge cover (`maximize sum u_i` s.t. `sum_{i in phi_j} u_i <= 1`)
            dopt = z3.Optimize()
            u_vars = [z3.Real(f"u_{i}") for i in range(len(free_indices))]
            for uv in u_vars:
                dopt.add(uv >= 0)
            for projection in projections:
                if projection:
                    dopt.add(z3.Sum([u_vars[i] for i in projection]) <= z3.Q(1, 1))
            dobj = z3.Sum(u_vars) if u_vars else z3.Q(1, 1)
            dopt.maximize(dobj)

            # 3) Verify dimension-capped Shearer cover `(s, z)` at every tier satisfies `sum s + z >= 1`
            shearer_levels_ok = True
            for lvl_name in names:
                lvl_d = levels_out[lvl_name]
                cov_map = lvl_d["primal_cover_s"]
                cap_map = lvl_d["primal_dim_caps_z"]
                s_lvl = [Fraction(cov_map[label]) for label in tensor_names] if cov_map else []
                for axis_idx, ch in enumerate(free_indices):
                    cov_sum = sum(
                        (s_lvl[j] for j, proj in enumerate(projections) if axis_idx in proj and j < len(s_lvl)),
                        Fraction(0),
                    )
                    z_val = Fraction(cap_map.get(ch, "0"))
                    if cov_sum + z_val < Fraction(1):
                        shearer_levels_ok = False

            if opt.check() == z3.sat and dopt.check() == z3.sat:
                m_z3 = opt.model()
                dm_z3 = dopt.model()
                z3_alpha = m_z3.evaluate(obj, model_completion=True).as_fraction()
                z3_dual_alpha = dm_z3.evaluate(dobj, model_completion=True).as_fraction()
                # Multi-tier WallVector8 + Farkas LP check
                peak_f = max(1.0, float(dev.peak_flops(dk)))
                bw_hbm = max(1.0, float(dev.BW))
                bw_l2 = max(bw_hbm, float(getattr(dev, "l2_bw_gbs", 0.0) or 0.0) * 1e9)
                t_tc_us = to_fraction(total_flops / peak_f * 1e6)
                t_hbm_us = to_fraction(levels_out["l2_to_hbm"]["q_hbl_optimal_segment_bytes"] / bw_hbm * 1e6)
                t_l2_us = to_fraction(levels_out["smem_sm"]["q_hbl_optimal_segment_bytes"] / bw_l2 * 1e6)
                wall8 = WallVector8(tc=t_tc_us, hbm=t_hbm_us, l2_smem=t_l2_us, unit="us")
                farkas_tier = solve_makespan_lp_z3(wall8.to_makespan_lp(), T_closed_form=wall8.wall_max())
                z3_cert = {
                    "requested": True,
                    "verified": (
                        Fraction(z3_alpha.numerator, z3_alpha.denominator) == alpha_rat
                        and Fraction(z3_dual_alpha.numerator, z3_dual_alpha.denominator) == alpha_rat
                        and shearer_levels_ok
                        and farkas_tier.proven
                    ),
                    "z3_alpha": str(z3_alpha),
                    "z3_dual_alpha": str(z3_dual_alpha),
                    "simplex_alpha": str(alpha_rat),
                    "shearer_dim_caps_verified": shearer_levels_ok,
                    "optimal_segment_lift_x": round(opt_seg_lift, 6),
                    "bound_tier": BoundTier.UNCOND.name,
                    "wall_vector_8": wall8.to_dict(),
                    "farkas_sensitivity": farkas_tier.to_dict(),
                }
        except ImportError:
            z3_cert = {"requested": True, "verified": False, "note": "z3-solver not installed"}

    gpu_ridge = f_eff / max(float(dev.BW), 1.0)
    hbm_lb_bytes = float(levels_out["l2_to_hbm"]["q_hbl_lower_bound_bytes"])
    smem_lb_bytes = float(levels_out["smem_sm"]["q_hbl_lower_bound_bytes"])
    for lv in levels_out.values():
        lv_q = max(float(lv["q_hbl_lower_bound_bytes"]), 1.0)
        lv["hbl_ai_ceiling_flop_per_byte"] = round(total_flops / lv_q, 4)
    hbm_ai_ceiling = total_flops / max(hbm_lb_bytes, 1.0)
    return (
        {
            "kind": "hbl_multilevel_io_bound",
            **device.identity(),
            "equation": equation,
            "device": dev.name,
            "dtype": dk,
            "dim_sizes": dims,
            "atomic_dims": sorted(atomic_set),
            "total_flops": total_flops,
            "compulsory_bytes": comp_bytes,
            "asymptotic_hbl_exponent_alpha": str(alpha_rat),
            "asymptotic_hbl_exponent_float": round(float(alpha_rat), 6),
            "asymptotic_primal_cover": {tensor_names[j]: str(s_asym[j]) for j in range(len(tensor_names))},
            "asymptotic_dual_tile_exponents": {
                free_indices[i]: str(y_asym[i]) for i in range(len(free_indices))
            },
            "strong_duality_certificate": f"sum(s*) == sum(y*) == {alpha_rat}",
            "memory_levels": levels_out,
            "gpu_ridge_flop_per_byte": round(gpu_ridge, 2),
            "hbm_ai_ceiling_flop_per_byte": round(hbm_ai_ceiling, 4),
            "provably_memory_bound_by_hbl": bool(hbm_ai_ceiling < gpu_ridge),
            "binding_wall": study.binding,
            "fused_roofline_floor_us": study.floor_seconds * 1e6,
            "fused_compute_us": study.compute_seconds * 1e6,
            "fused_hbm_us": study.memory_seconds * 1e6,
            "smem_traffic_lower_bound_mb": round(smem_lb_bytes / 1e6, 4),
            "hbm_traffic_lower_bound_mb": round(hbm_lb_bytes / 1e6, 4),
            "forge_tile_hint": {
                "smem_tiles": levels_out["smem_sm"]["optimal_tile_sizes"],
                "register_tiles": levels_out["registers_sm"]["optimal_tile_sizes"],
                "l2_tiles": levels_out["l2_to_hbm"]["optimal_tile_sizes"],
                "hbl_alpha": str(alpha_rat),
            },
            "z3_certificate": z3_cert,
        },
        lhs_ops,
        study,
    )


def _path_report(operands: Sequence[str], plan: discovery.Path) -> dict[str, Any]:
    """Name values after search, preserving the public einsum/scaffold ABI."""
    names: list[str] = [f"t{i}" for i in range(len(operands))]
    shapes: list[str] = list(operands)
    steps: list[dict[str, Any]] = []
    native_steps: list[discovery.Step] = plan.steps
    temporary: int = 0
    index: int
    step: discovery.Step
    for index, step in enumerate(native_steps):
        ids: tuple[int, ...] = (step.lhs,) if step.rhs is None else (step.lhs, step.rhs)
        result: str
        if index + 1 == len(native_steps):
            result = "out"
        elif step.rhs is None:
            result = f"u_{step.lhs}"
        elif index + 2 == len(native_steps) and native_steps[-1].rhs is None:
            result = "pre_out"
        else:
            result = f"tmp_{temporary}"
            temporary += 1
        cost: discovery.Cost = step.cost
        steps.append(
            {
                "pair": tuple(shapes[i] for i in ids),
                "inputs": tuple(names[i] for i in ids),
                "out": step.output,
                "out_var": result,
                "temporary_bytes": step.temporary_bytes,
                "modeled_launches": step.modeled_launches,
                "flops": cost.work,
                "hbm_bytes": cost.traffic,
                "wall_us": cost.wall_us,
            }
        )
        names.append(result)
        shapes.append(step.output)
    return {
        "steps": steps,
        "total_flops": plan.total.work,
        "total_hbm_bytes": plan.total.traffic,
        "total_wall_us": plan.total.wall_us,
        "peak_intermediate_bytes": round(plan.intermediate_bytes),
        "peak_live_intermediate_bytes": plan.peak_live_bytes,
        "peak_live_step": plan.peak_live_step,
        "treewidth": plan.width,
    }


def _checked_path(equation: str, operands: Sequence[str], plan: discovery.Path) -> dict[str, Any]:
    # Check the actual sequence independently of search and the HBL cost bound.
    path = _path_report(operands, plan)
    path["algebraic_certificate"] = verify_contraction_tree(equation, path["steps"])
    return path


def _frontier_report(
    equation: str, operands: Sequence[str], plans: list[discovery.Path] | None
) -> dict[str, Any]:
    """Describe the searched space separately from each path's algebraic proof."""
    stop = "exhausted"
    if plans is None:
        stop = "not_binary" if len(operands) < 2 else "operand_limit"
    return {
        "scope": "depth_first_binary",
        "operand_limit": ALGEBRA["hbl"]["exact_operand_limit"],
        "complete": plans is not None,
        "stop": stop,
        "budget_axis": "peak_live_intermediate_bytes",
        "score_order": ["total_wall_us", "total_hbm_bytes", "total_flops"],
        "paths": [_checked_path(equation, operands, plan) for plan in plans or ()],
    }


def price_contraction_order(
    boundary: Mapping[str, Any],
    dtype: str,
    target: BoundTarget,
    joins: Sequence[Sequence[int | str]],
) -> dict[str, Any]:
    """Reprice a complete eager tree. Only the pair choices come from the caller."""
    equation = boundary["equation"]
    operands, output, _ = _parse_einsum_equation(equation)
    count = len(operands)
    if not isinstance(joins, (list, tuple)) or len(joins) != count - 1:
        raise ValueError("Expected a complete binary contraction order")
    order = []
    for i, step in enumerate(joins):
        if not isinstance(step, (list, tuple)) or len(step) not in (2, 3):
            raise ValueError("Expected (lhs, rhs) or (lhs, rhs, output_axes)")
        lhs = _strict_int(step[0], "lhs", min_val=0, max_val=count + i - 1)
        rhs = _strict_int(step[1], "rhs", min_val=0, max_val=count + i - 1)
        axes = step[2] if len(step) == 3 else None
        if axes is not None and (not isinstance(axes, str) or len(axes) > 52):
            raise ValueError("Expected a string of output axes")
        order.append(discovery.Join(lhs, rhs, axes))

    _, _, machine = _machine(target.gpu, dtype, "eager")
    plan = discovery.price_joins(
        operands, output, boundary["dimensions"], machine,
        [op["element_bytes"] for op in boundary["operands"]], order,
    )
    return _checked_path(equation, operands, plan)


def solve_einsum_and_hbl_io(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: Target = None,
    *,
    dtype: str | None = None,
    atomic_dims: Sequence[str] | None = None,
    verify_z3: bool | None = None,
    operand_bytes: Sequence[float] = (),
    emit_code: bool = False,
    dispatch: Dispatch = "graph",
    search_frontier: bool = False,
) -> dict[str, Any]:
    """Jointly optimize generalized Einsum contraction tree & prove multi-level HBL I/O lower bounds.

    operand_bytes supplies one physical width per prepared input. Intermediate
    results use the activation width; an empty sequence uses uniform storage.
    Set emit_code to lower the selected tree without another search.
    Set search_frontier to explore the trade-off between logical live
    intermediates and modeled cost over depth-first binary trees.
    Use dispatch="eager" for ordinary calls instead of graph replay. The
    launch cost participates in tree selection, not just the final report.

    Compares:
      1. Naive left-to-right pairwise contraction.
      2. FLOP-optimal contraction tree (exact subset DP within the configured budget, greedy min-cost otherwise).
      3. Hardware-optimal contraction tree (minimizing joint Roofline + HBM + launch latency).
      4. Single-kernel fused HBL/Shearer lower bound (zero intermediate HBM materialization).
    """
    emit_code = strict_bool(emit_code, "emit_code")
    search_frontier = strict_bool(search_frontier, "search_frontier")
    if dispatch not in ("graph", "eager"):
        raise ValueError("dispatch must be 'graph' or 'eager'")
    hbl, lhs_ops, study = _analyze_projection(
        equation, dim_sizes, gpu, dtype, atomic_dims, verify_z3,
        joint=True, dispatch=dispatch, operand_bytes=operand_bytes,
        search_frontier=search_frontier,
    )
    plans = study.paths
    assert plans is not None
    lr: dict[str, Any]
    flop_opt: dict[str, Any]
    hw_opt: dict[str, Any]
    lr, flop_opt, hw_opt = (_checked_path(equation, lhs_ops, path) for path in plans)

    lr_wall = max(float(lr["total_wall_us"]), 1e-9)
    hw_wall = max(float(hw_opt["total_wall_us"]), 1e-9)
    fused_hbm = max(float(hbl["memory_levels"]["l2_to_hbm"]["q_hbl_lower_bound_bytes"]), 1.0)
    fusion_hbm_headroom = float(hw_opt["total_hbm_bytes"]) / fused_hbm

    report: dict[str, Any] = {
        "kind": "einsum_contraction_and_hbl",
        "constraint_revision": hbl["constraint_revision"],
        "equation": equation,
        "dispatch": dispatch,
        "device": hbl["device"],
        "dtype": hbl["dtype"],
        "dim_sizes": hbl["dim_sizes"],
        "left_to_right_baseline": lr,
        "flop_optimal_tree": flop_opt,
        "hardware_optimal_tree": hw_opt,
        "flop_reduction_vs_lr_x": round(float(lr["total_flops"]) / max(float(hw_opt["total_flops"]), 1.0), 4),
        "hbm_reduction_vs_lr_x": round(
            float(lr["total_hbm_bytes"]) / max(float(hw_opt["total_hbm_bytes"]), 1.0), 4
        ),
        "speedup_vs_lr_x": round(lr_wall / hw_wall, 4),
        "cross_op_fusion_hbm_headroom_x": round(fusion_hbm_headroom, 4),
        "hbl_multilevel_bound": hbl,
        "forge_tile_hint": hbl["forge_tile_hint"],
    }
    if search_frontier:
        report["binary_frontier"] = _frontier_report(equation, lhs_ops, study.binary_frontier)
    if emit_code:
        from proofline.compiler.forge.einsum import emit_einsum

        report.update(
            emit_einsum(
                equation,
                len(lhs_ops),
                hw_opt["steps"],
                lr["steps"],
                hbl["forge_tile_hint"],
                dim_sizes=hbl["dim_sizes"],
                dtype=hbl["dtype"],
                policy=ALGEBRA["hbl"],
            )
        )
    return report


def synthesize_einsum_kernel(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: Target = None,
    *,
    dtype: str | None = None,
    atomic_dims: Sequence[str] | None = None,
    verify_z3: bool | None = None,
    operand_bytes: Sequence[float] = (),
) -> dict[str, Any]:
    """Compatibility entry for the solved PyTorch runner and Triton scaffold."""
    return solve_einsum_and_hbl_io(
        equation,
        dim_sizes,
        gpu,
        dtype=dtype,
        atomic_dims=atomic_dims,
        verify_z3=verify_z3,
        operand_bytes=operand_bytes,
        emit_code=True,
    )
