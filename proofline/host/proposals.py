"""Translate priced offers to portable candidates without re-solving or executing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from proofline.optimization.candidate import FrozenFacts, OptimizationCandidate
from proofline.optimization.problem import OptimizationProblem

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR

Record = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Shortlist:
    candidates: tuple[OptimizationCandidate, ...]
    search: FrozenFacts | None = None


def _estimate(row: Record) -> dict[str, Any]:
    """Static occupancy checks use model inputs, not assembler measurements."""
    basis = row.get("cost_basis") or {}
    return {
        "latency_us": row["predicted_wall_us"],
        "workspace_bytes": row.get("workspace_bytes"),
        "shared_kib": row.get("smem_kb"),
        "registers_per_thread": row.get("regs_per_thread"),
        "occupancy_pct": row.get("predicted_occupancy_pct"),
        "resource_basis": row.get("resource_basis", "schedule_model"),
        "estimate_scope": row.get("cuda", {}).get("estimate_scope", "schedule"),
        **basis,
    }


def bind_offer(
    problem: OptimizationProblem,
    workload_revision: str,
    boundary: FrozenFacts,
    row: Record,
    *,
    precision: str,
    derivation: FrozenFacts,
    conditions: tuple[str, ...],
    parents: tuple[str, ...] = (),
) -> OptimizationCandidate:
    """Keep model outputs and static diagnostics outside decision identities."""
    settings = dict(row["config"])
    entry = settings.pop("entry_point", None)
    source = row.get("code")
    questions = ["implementation_equivalence", "target_timing"]
    if not source or not entry:
        questions.append("bind_implementation")
    elif row["backend"] in ("triton", "cuda"):
        questions.append("compiled_resources")
    if (
        problem.limits.max_workspace_bytes is not None
        and row.get("workspace_bytes") is None
    ):
        questions.append("workspace_limit")
    if problem.limits.max_latency_us is not None:
        questions.append("latency_limit")

    candidate = OptimizationCandidate(
        problem=problem,
        workload_revision=workload_revision,
        boundary=boundary,
        precision=settings.get("dtype") or precision,
        origin=row["candidate_id"],
        derivation=derivation,
        backend=row["backend"],
        schedule=FrozenFacts(settings),
        entry_point=entry,
        source=source,
        parents=parents,
        conditions=conditions,
        open_questions=tuple(questions),
    )
    estimate = _estimate(row)
    candidate = candidate.record(
        "schedule",
        "cost",
        "estimate",
        estimate.get("model", "operator_portfolio"),
        estimate,
    )
    if candidate.implementation_revision is not None:
        audit = row.get("static_audit") or {}
        # A CUDA symbol is not a parsed Python function. Neither is an
        # executable checked against the requested numerical contract.
        if row["backend"] == "cuda":
            candidate = candidate.record(
                "implementation",
                "source_structure",
                "static",
                "cuda_emitter",
                {"symbol": entry, "implementation": row["cuda"]["implementation"]},
            )
        elif audit.get("ast_syntax_valid") is not None:
            candidate = candidate.record(
                "implementation",
                "source_structure",
                "static",
                "python_ast",
                {"syntax_valid": audit["ast_syntax_valid"], "entry_point": entry},
            )
    return candidate


def kernel_offers(
    problem: OptimizationProblem,
    report: Record,
) -> tuple[OptimizationCandidate, ...]:
    boundary = FrozenFacts(
        {
            "kind": report["scope"],
            "region": report["region"],
            "op": report["region_op"],
            "spec": report["spec"],
        }
    )
    return tuple(
        bind_offer(
            problem,
            report["workload_revision"],
            boundary,
            row,
            precision=report["dtype"],
            derivation=FrozenFacts(
                {
                    "family": report["spec"]["family"],
                    "strategy": row["strategy"],
                    "recipe": row.get("pareto_recipe_id"),
                }
            ),
            conditions=("standalone_site_operands", row["launch_mode"]),
        )
        for row in report["surviving_candidates"]
    )


def contraction_candidates(
    problem: OptimizationProblem,
    report: dict[str, Any],
    machine: ConstraintIR,
    limit: int,
) -> Shortlist:
    """The emitted ABI starts at prepared operands and ends before bias."""
    from proofline.compiler.tuning.einsum import solved_offers
    from proofline.compiler.tuning.portfolio import rank_offers
    from proofline.host.ir import physical

    with physical(machine) as target:
        offers, _ = solved_offers(report, target)
        eligible, blocked = [], []
        for row in offers:
            peak = row["cost_basis"]["peak_live_intermediate_bytes"]
            reason = problem.limits.live_intermediate_exclusion(peak)
            if reason:
                blocked.append({**row, "prune_reasons": [reason]})
            else:
                eligible.append(row)
        selected, rejected = rank_offers(eligible, target.gpu, limit)

    boundary = FrozenFacts(
        {
            "kind": "prepared_contraction",
            "equation": report["equation"],
            "dimensions": report["dim_sizes"],
            "operands": report["operands"],
            "sites": report["site_ids"],
            "external_sites": report["boundary_site_ids"],
            "external_bias": report["bias_epilogue"],
        }
    )
    candidates = tuple(
        _bind_contraction(
            problem, report["workload_revision"], boundary, report["dtype"], row
        )
        for row in selected
    )
    cap = problem.limits.max_live_intermediate_bytes
    frontier = report.get("binary_frontier")
    if frontier is None and cap is None:
        return Shortlist(candidates)
    summary = _frontier_summary(frontier, selected, rejected + blocked, candidates)
    summary["candidate_limit"] = limit
    if cap is not None:
        summary["max_live_intermediate_bytes"] = cap
        summary["storage_exclusions"] = [
            {
                "origin": row["candidate_id"],
                "path_revision": row["algebraic_certificate"]["tree_revision"],
                "peak_live_intermediate_bytes": row["cost_basis"][
                    "peak_live_intermediate_bytes"
                ],
                "exclusions": row["prune_reasons"],
            }
            for row in blocked
        ]
    return Shortlist(candidates, FrozenFacts(summary))


def _frontier_summary(
    frontier: Record | None,
    selected: Sequence[Record],
    rejected: Sequence[Record],
    candidates: Sequence[OptimizationCandidate],
) -> dict[str, Any]:
    """Keep solver coverage separate from the executable shortlist."""
    if frontier is None:
        return {"stop": "disabled", "complete": False, "paths": []}
    issued = {}
    for row, item in zip(selected, candidates, strict=True):
        if item.backend == "pytorch_eager":
            key = row["algebraic_certificate"]["tree_revision"]
            issued.setdefault(key, item.revision)
    exclusions = {
        row["algebraic_certificate"]["tree_revision"]: [
            "candidate_budget" if reason == "DOMINATED_OUTSIDE_TOP_K" else reason
            for reason in row["prune_reasons"]
        ]
        for row in rejected
        if row["backend"] == "pytorch_eager"
    }
    points = []
    for path in frontier["paths"]:
        key = path["algebraic_certificate"]["tree_revision"]
        points.append(
            {
                "path_revision": key,
                "peak_live_intermediate_bytes": path["peak_live_intermediate_bytes"],
                "candidate_id": issued.get(key),
                "exclusions": [] if key in issued else exclusions[key],
            }
        )
    return {**frontier, "paths": points}


def _bind_contraction(
    problem: OptimizationProblem,
    workload_revision: str,
    boundary: FrozenFacts,
    dtype: str,
    row: Record,
    *,
    parents: tuple[str, ...] = (),
) -> OptimizationCandidate:
    from proofline.discovery.contraction_proof import (
        logical_tree,
        verify_contraction_tree,
    )

    steps, order = logical_tree(row["cost_basis"]["steps"])
    certificate = verify_contraction_tree(boundary.to_dict()["equation"], steps)
    path = row["algebraic_certificate"]["tree_revision"]
    if path != certificate["tree_revision"]:
        # Preserve the IDs of paths already in logical order. Only the
        # schedule identifies which interleaving of the branches was priced.
        config = {**row["config"], "path_revision": path, "evaluation_order": order}
        row = {**row, "config": config}
    conditions = ("prepared_operands",)
    if row["backend"] == "triton":
        conditions += ("cuda_or_hip", "contiguous", "inference_mode", "no_autocast")
    candidate = bind_offer(
        problem,
        workload_revision,
        boundary,
        row,
        precision=dtype,
        derivation=FrozenFacts(
            {"tree_revision": certificate["tree_revision"], "steps": steps}
        ),
        conditions=conditions,
        parents=parents,
    )
    return candidate.record(
        "algorithm",
        "real_sum_product",
        "algebraic_proof",
        certificate["method"],
        certificate,
    )


def transform_contraction(
    parent: OptimizationCandidate,
    machine: ConstraintIR,
    joins: Sequence[Sequence[int | str]],
    offers: Mapping[str, OptimizationCandidate],
    limit: int,
) -> OptimizationCandidate:
    """Admit only a native-derived, independently checked, engine-lowered tree."""
    from proofline.compiler.tuning.einsum import prescribed_offer
    from proofline.compiler.tuning.portfolio import rank_offers
    from proofline.discovery.contractions import price_contraction_order
    from proofline.host.ir import physical

    boundary = parent.boundary.to_dict()
    if boundary["kind"] != "prepared_contraction":
        raise ValueError("Join edits require a prepared contraction")
    with physical(machine) as target:
        path = price_contraction_order(boundary, parent.precision, target, joins)
        peak = path["peak_live_intermediate_bytes"]
        reason = parent.problem.limits.live_intermediate_exclusion(peak)
        if reason:
            raise ValueError(f"Rejected contraction: {reason}")
        # One prepared boundary, one eager implementation per prescribed path.
        # An existing counterexample must not disappear under a new parent ID.
        tree_id = path["algebraic_certificate"]["tree_revision"]
        for item in offers.values():
            if item.backend != "pytorch_eager":
                continue
            path_id = item.schedule.to_dict().get("path_revision")
            if (path_id or item.derivation.to_dict()["tree_revision"]) == tree_id:
                return item
        if len(offers) >= limit:
            raise ValueError("Candidate budget exhausted")
        row = prescribed_offer(boundary, parent.precision, path)
        selected, rejected = rank_offers([row], target.gpu, 1)
        if not selected:
            raise ValueError(f"Rejected contraction: {rejected[0]['prune_reasons']}")
    return _bind_contraction(
        parent.problem,
        parent.workload_revision,
        parent.boundary,
        parent.precision,
        selected[0],
        parents=(parent.revision,),
    )
