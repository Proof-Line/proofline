"""Public interface to algebraic discovery and formatted reports."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Mapping

from proofline.discovery.contractions import (
    solve_einsum_and_hbl_io,
    solve_hbl_io_bound,
    synthesize_einsum_kernel,
)
from proofline.discovery.egraph import (
    EClassMeta,
    ENode,
    TensorEGraph,
    discover_egraph_from_expr,
    discover_egraph_rewrites,
)
from proofline.discovery.fx import (
    detect_recurrence_semiring_in_module,
    discover_fx_rewrites,
)
from proofline.discovery.policies import TEMPLATES
from proofline.discovery.recurrence import (
    ONLINE_MONOID_OPS,
    SEMIRING_KINDS,
    analyze_semiring_and_recurrence,
)
from proofline.discovery.stability import check_algebraic_stability

if TYPE_CHECKING:
    EGRAPH_PRESETS: tuple[str, ...]

__all__ = [
    "EGRAPH_PRESETS", "ONLINE_MONOID_OPS", "SEMIRING_KINDS", "EClassMeta", "ENode",
    "TensorEGraph", "discover_egraph_from_expr", "discover_egraph_rewrites",
    "analyze_semiring_and_recurrence", "check_algebraic_stability",
    "detect_recurrence_semiring_in_module", "discover_fx_rewrites", "format_discover_report",
    "solve_einsum_and_hbl_io", "solve_hbl_io_bound", "synthesize_einsum_kernel",
]


def __getattr__(name: str) -> Any:
    if name == "EGRAPH_PRESETS":
        return tuple(TEMPLATES)
    raise AttributeError(name)


def format_discover_report(report: Mapping[str, Any]) -> str:
    """Format any `alg_discover` report (`egraph`, `einsum`, `semiring`, `fx`) concisely."""
    kind = str(report.get("kind", "discover"))
    lines: list[str] = []

    if kind == "finite_protocol_verification":
        lines.append(f"Proofline Discover [Protocol] | horizon={report['horizon']} | {report['status']}")
        for side in ("candidate", "reference"):
            data = report[side]
            detail = data.get("reason") or f"{data['transitions']} transitions"
            lines.append(f"  {side}: {data['status']} ({detail})")
        if report["total_variation"] is not None:
            lines.append(f"  Exact output TV: {report['total_variation']}")
        if report["counterexample"]:
            lines.append(f"  Differing prefix: {json.dumps(report['counterexample'])}")
        if report.get("reason"):
            lines.append(f"  {report['reason']}")
        return "\n".join(lines)

    if kind == "egraph_algebraic_discovery":
        b = report["baseline"]
        d = report["discovered"]
        st = report["egraph_stats"]
        lines.append(f"Proofline Discover [E-Graph] | preset={report['preset']} | gpu={report['device']} | dtype={report['dtype']}")
        lines.append(f"  Saturation : {st['eclasses']} e-classes, {st['enodes']} e-nodes, {st['rule_applications']} rewrites")
        if joint := st.get("joint_search"):
            lines.append(
                f"  Joint DAG  : {st['selection_source']} / {joint['stop']} ({joint['scored']} priced, "
                f"{joint['trials']} trials); saturation fixed point={st['saturation_fixed_point']}"
            )
        schedule = st.get("schedule_search")
        if schedule and schedule["max_trials"]:
            lines.append(
                f"  Placement  : {schedule['stop']} ({schedule['trials']} extra schedules); "
                f"rescheduled={schedule['selected_alternative']}"
            )
        lines.append(f"  Baseline   : {b['expression']} -> {b['wall_us']:.3f} us | {b['flops']/1e6:.2f} MFLOP | {b['hbm_bytes']/1e6:.2f} MB | {b['kernels']} kernels")
        lines.append(f"  Discovered : {d['expression']} -> {d['wall_us']:.3f} us | {d['flops']/1e6:.2f} MFLOP | {d['hbm_bytes']/1e6:.2f} MB | {d['kernels']} kernels")
        lines.append(f"  Gain       : {report['speedup_x']:.2f}x wall | {report['flop_reduction_x']:.2f}x FLOPs | {report['hbm_reduction_x']:.2f}x HBM | stable={d['stability']['stable']}")
        if report.get("rejected_candidates"):
            lines.append("  Rejected   :")
            for rc in report["rejected_candidates"][:4]:
                lines.append(f"    - {rc['op']} ({rc['reason']}): wall={rc['wall_us_if_used']} us, amp={rc['stability']['amplification_factor']}x")
        w = report.get("numerical_equivalence_witness") or {}
        if w.get("scope") == "preset_example":
            lines.append(f"  Example    : {w.get('witness', '')} verified={w['verified']}")
        sample = report.get("extraction_witness")
        if sample:
            outcome = sample["verified"]
            lines.append(f"  Sample     : selected DAG: verified={outcome if outcome is not None else 'unknown'}")
        elif w.get("verified") is not None:
            lines.append(f"  Witness    : verified={w['verified']} ({w.get('witness', '')})")
        return "\n".join(lines)

    if kind in ("einsum_contraction_and_hbl", "einsum_synthesized_kernel"):
        hbl = report["hbl_multilevel_bound"]
        lr = report["left_to_right_baseline"]
        hw = report["hardware_optimal_tree"]
        lines.append(f"Proofline Discover [Einsum + HBL I/O] | eq='{report['equation']}' | gpu={report['device']} | dtype={report['dtype']}")
        lines.append(f"  HBL Dual   : alpha={hbl['asymptotic_hbl_exponent_alpha']} ({hbl['strong_duality_certificate']}) | tile_exponents={hbl['asymptotic_dual_tile_exponents']}")
        lines.append(f"  LR Tree    : {lr['total_wall_us']:.3f} us | {lr['total_flops']/1e6:.2f} MFLOP | {lr['total_hbm_bytes']/1e6:.2f} MB | tw={lr['treewidth']}")
        lines.append(f"  HW Tree    : {hw['total_wall_us']:.3f} us | {hw['total_flops']/1e6:.2f} MFLOP | {hw['total_hbm_bytes']/1e6:.2f} MB | tw={hw['treewidth']} ({report['speedup_x'] if 'speedup_x' in report else report['speedup_vs_lr_x']:.2f}x vs LR)")
        if "binary_frontier" in report:
            frontier = report["binary_frontier"]
            lines.append(f"  Binary frontier: {frontier['stop']} (depth first, live factors only)")
            for path in frontier["paths"]:
                lines.append(
                    f"    {path['peak_live_intermediate_bytes']:g} B live | "
                    f"{path['total_wall_us']:.4f} us | {path['total_hbm_bytes']:g} B traffic | "
                    f"{path['total_flops']:g} FLOP"
                )
        for lv_name in ("registers_sm", "smem_sm", "l2_to_hbm"):
            lv = hbl["memory_levels"][lv_name]
            lines.append(f"  {lv_name:<12}: Q_HBL >= {lv['q_hbl_lower_bound_mb']:.3f} MB ({lv['io_amplification_vs_compulsory_x']:.2f}x comp) | opt_tiles={lv['optimal_tile_sizes']}")
        lines.append(f"  Fusion Gap : unfused HW tree HBM / fused HBL lower bound = {report['cross_op_fusion_hbm_headroom_x']:.2f}x")
        return "\n".join(lines)

    if kind in ("semiring_recurrence_analysis", "semiring_online_monoid", "fx_recurrence_semiring_detection"):
        lines.append(f"Proofline Discover [Semiring] | kind={report.get('recurrence_kind', report.get('op_kind', kind))} | gpu={report['device']} | dtype={report['dtype']}")
        lines.append(f"  Associative: {report['associative']} (err={report.get('associativity_witness_err', 'N/A')})")
        if kind == "semiring_online_monoid":
            lines.append(f"  Monoid     : {report['monoid_operator']}")
            lines.append(f"  Passes     : {report['naive_hbm_passes']} -> {report['online_hbm_passes']} HBM passes | {report['naive_wall_us']:.3f} -> {report['online_wall_us']:.3f} us ({report['speedup_x']:.2f}x)")
        elif "algorithms" not in report:
            fw = report.get("falsification_witness")
            if fw:
                lines.append(f"  Falsified  : {fw['nonlinearity']} (gap={fw['discrepancy']})")
            if report.get("first_blocking_op"):
                lines.append(f"  FX Blocker : {report['first_blocking_op']}")
            lines.append(f"  Exact Rec  : {report['recommended_exact_strategy']}")
        else:
            lines.append(f"  Semiring   : {report['semiring_operator']} | Blelloch depth drop={report['depth_reduction_blelloch_x']}x | opt_chunk C*={report['optimal_chunk_size']}")
            comparison = f"{report['speedup_vs_sequential_eager_x']:.2f}x vs eager"
            graph_gain = report["speedup_vs_sequential_graph_x"]
            if graph_gain is not None:
                comparison += f", {graph_gain:.2f}x vs CUDA Graph"
            lines.append(f"  Recommended: {report['recommended_algorithm']} ({comparison})")
            for alg in report["algorithms"]:
                status = "" if alg.get("feasible", True) else " (infeasible)"
                lines.append(
                    f"    - {alg['algorithm']:<34} depth={alg['depth']:<6} "
                    f"wall={alg['wall_us']:.3f} us  TC={alg['uses_tensor_cores']}{status}"
                )
        return "\n".join(lines)

    if kind == "fx_algebraic_discovery":
        b, a = report["before"], report["after"]
        p = report.get("numerical_parity") or {}
        lines.append(f"Proofline Discover [FX Lowering] | gpu={report['device']} | dtype={report['dtype']}")
        lines.append(f"  Rewrites   : {report['counts']}")
        lines.append(f"  Before     : {b['floor_us']:.3f} us | {b['flops']/1e6:.2f} MFLOP | {b['bytes_moved']/1e6:.2f} MB | {b['kernels']} kernels")
        lines.append(f"  After      : {a['floor_us']:.3f} us | {a['flops']/1e6:.2f} MFLOP | {a['bytes_moved']/1e6:.2f} MB | {a['kernels']} kernels")
        lines.append(f"  Gain       : {report['speedup_est_x']:.2f}x floor | {report['flop_reduction_x']:.2f}x FLOPs | {report['bytes_reduction_x']:.2f}x bytes")
        if p.get("checked"):
            absolute = p.get("max_abs_diff", p.get("max_abs_diff_fp32"))
            relative = p.get("max_rel_diff", p.get("max_rel_diff_fp32"))
            lines.append(f"  Sample     : passed={p['passed']} | max_abs={absolute} | max_rel={relative}")
        if report.get("kept_original_reason"):
            lines.append(f"  Kept eager : {report['kept_original_reason']}")
        return "\n".join(lines)

    return json.dumps(report, indent=2, ensure_ascii=False)
