"""Translate priced offers to portable candidates without re-solving or executing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline.optimization.candidate import FrozenFacts, OptimizationCandidate
from proofline.optimization.problem import OptimizationProblem

Record = Mapping[str, Any]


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
