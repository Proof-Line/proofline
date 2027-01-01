"""Bind analytical trials to complete, priced DAGs rather than rendered fragments."""

from __future__ import annotations

from typing import Any

from proofline._utils import strict_float
from proofline.compiler.tuning.recipes import recipe
from proofline.compiler.tuning.semantic import TuningQuery
from proofline.discovery.egraph import (
    discover_egraph_from_expr,
    discover_egraph_rewrites,
)

Record = dict[str, Any]


def _discover(query: TuningQuery, verify_numeric: bool, limit: float | None) -> Record:
    options = dict(query.operation.dimensions)
    pinned = options.pop("max_rel_error_budget", None)
    if pinned is not None:
        budget = strict_float(
            pinned, "max_rel_error_budget", min_val=0, exclusive_min=True
        )
        limit = budget if limit is None else min(budget, limit)
    if "expr" in options:
        return discover_egraph_from_expr(
            options["expr"],
            options["tensors"],
            query.target,
            dtype=query.dtype,
            eval_mode=options["eval_mode"],
            verify_numeric=verify_numeric,
            max_rel_error_budget=limit,
        )
    preset = options.pop("preset")
    return discover_egraph_rewrites(
        preset,
        query.target,
        dtype=query.dtype,
        verify_numeric=verify_numeric,
        max_rel_error_budget=limit,
        **options,
    )


def _actions(cost: Record) -> list[str]:
    return [step["action"] for step in cost["steps"]]


def _offer(report: Record, *, reference: bool) -> Record:
    dag = report["baseline_dag" if reference else "selected_dag"]
    cost = report["baseline" if reference else "discovered"]
    witness = report["extraction_witness"]
    reasons = []
    if not cost["kernels"]:
        reasons.append("NO_MODELED_KERNEL")
    if not reference:
        if witness["verified"] is False:
            reasons.append("IDENTITY_SAMPLE_FAILED")
        if dag == report["baseline_dag"] and _actions(cost) == _actions(report["baseline"]):
            reasons.append("DUPLICATE_CONFIG")
    basis = {
        "model": "uniform_dag_chain",
        "expression": cost["expression"],
        "storage": report["storage"],
        "stability_scope": report["stability_scope"],
        "source": "input" if reference else report["egraph_stats"]["selection_source"],
        **{
            key: cost[key]
            for key in (
                "flops",
                "hbm_bytes",
                "kernels",
                "steps",
                "modeled_kernel_us",
                "launch_overhead_us",
            )
        },
    }
    if not reference:
        basis["extraction_witness"] = witness
        basis["joint_search"] = report["egraph_stats"]["joint_search"]
        basis["schedule_search"] = report["egraph_stats"]["schedule_search"]
    return recipe(
        "egraph_baseline" if reference else "egraph_discovered_optimal",
        "baseline_expression" if reference else "egraph_extracted",
        cost["launch_mode"] or "no_launch",
        cost["wall_us"],
        cost["stability"],
        basis,
        coordinates={
            "dag": dag,
            "actions": _actions(cost),
            "eval_mode": report["eval_mode"],
            "path_revision": dag["revision"],
            "arithmetic_dtype": report["arithmetic_dtype"],
            "fp32_accum": cost["stability"]["fp32_accum"],
        },
        reasons=tuple(reasons),
    )


def _diagnostic(index: int, row: Record) -> Record:
    # A rejected class may not even be the output class. Its local time
    # cannot stand in for a full path, even if that subgraph is stable.
    reasons = ["NO_EXTRACTED_DAG", row["reason"]]
    if not row["stability"]["stable"]:
        reasons.append(f"NUMERICAL_UNSTABLE({row['stability']['mechanism']})")
    return {
        "candidate_id": f"egraph_alt_{index}_{row['op']}",
        "strategy": row["algorithm"],
        "diagnostic": row,
        "predicted_wall_us": None,
        "prune_reasons": reasons,
        "code": None,
    }


def graph_offers(
    query: TuningQuery,
    verify_numeric: bool,
    limit: float | None,
) -> tuple[Record, list[Record], list[Record]]:
    report = _discover(query, verify_numeric, limit)
    rows = [_offer(report, reference=True), _offer(report, reference=False)]
    excluded = [row for row in rows if row.get("prune_reasons")]
    excluded.extend(
        _diagnostic(i, row) for i, row in enumerate(report["rejected_candidates"])
    )
    return report, [row for row in rows if not row.get("prune_reasons")], excluded
