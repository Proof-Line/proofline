"""Bind proposed experiments to the capabilities of actual issued entries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline._revision import revision
from proofline.compiler.forge.einsum import (
    BASELINE_ENTRY,
    FRONTIER_ENTRY,
    PRESCRIBED_ENTRY,
    TREE_ENTRY,
)
from proofline.optimization.candidate import OptimizationCandidate
from proofline.optimization.experiments import (
    LOCAL,
    Allowance,
    Experiment,
    TrialQuote,
    allocate,
)


def cpu_entry(candidate: OptimizationCandidate) -> bool:
    return candidate.entry_point in (
        BASELINE_ENTRY,
        TREE_ENTRY,
        PRESCRIBED_ENTRY,
        FRONTIER_ENTRY,
    )


def _questions(candidate: OptimizationCandidate) -> frozenset[str]:
    launch = candidate.schedule.to_dict().get("launch_mode")
    return frozenset(
        (
            f"numerics:{candidate.algorithm_revision}",
            f"dispatch:{candidate.backend}:{candidate.precision}:{launch}",
            f"latency:{candidate.implementation_revision}",
        )
    )


def plan_experiments(
    offers: Mapping[str, OptimizationCandidate],
    comparison: dict[str, Any],
    allowance: Allowance,
    limit: int,
    *,
    quotes: Mapping[str, TrialQuote] | None,
    gpu: bool,
    reserved: set[str],
) -> tuple[dict[str, Any], Allowance]:
    """Choose a batch in one domain. A target reservation never certifies a run."""
    local = quotes is None
    if quotes is not None:
        if not isinstance(quotes, Mapping):
            raise TypeError("Expected target quotes keyed by candidate ID")
        quotes = dict(quotes)
        for key, quote in quotes.items():
            if key not in offers:
                raise ValueError("Unknown candidate in target quotes")
            if not isinstance(quote, TrialQuote):
                raise TypeError("Expected a TrialQuote for each target experiment")
            if gpu and not quote.gpu_seconds:
                raise ValueError("A target GPU trial requires a positive GPU time cap")

    if not local:
        tested = reserved
    elif comparison["context_revision"] is not None:
        tested = {
            row["candidate_id"] for row in comparison["rows"] if row.get("timing_ids")
        }
    else:
        tested = {
            key
            for key, candidate in offers.items()
            if any(e.kind == "measured_cpu" for e in candidate.evidence)
        }
    covered = {question for key in tested for question in _questions(offers[key])}
    excluded = {
        row["candidate_id"]: row["exclusions"]
        for row in comparison["rows"]
        if row["exclusions"]
    }
    pool = []
    for key in comparison["ranked_ids"]:
        candidate = offers[key]
        if key in tested:
            excluded[key] = ["already_timed" if local else "already_reserved"]
        elif candidate.implementation_revision is None:
            excluded[key] = ["no_bound_entry"]
        elif local and not cpu_entry(candidate):
            excluded[key] = ["no_local_executor"]
        elif quotes is not None and key not in quotes:
            excluded[key] = ["no_target_quote"]
        else:
            quote = LOCAL if quotes is None else quotes[key]
            pool.append(Experiment(key, quote, _questions(candidate) - covered))

    proposed, rejected, remaining = allocate(pool, allowance, limit)
    report = {
        "comparison_id": comparison["decision_id"],
        "basis": comparison["basis"],
        "context_revision": comparison["context_revision"],
        "trial": comparison["trial"],
        "domain": "local_cpu" if local else "quoted_target",
        "proposed": proposed,
        "excluded": {**excluded, **rejected},
        "before": allowance.as_dict(),
        "after": remaining.as_dict(),
        "stop_reason": None
        if proposed
        else ("trial_budget" if allowance.trials == 0 else "no_eligible_experiment"),
    }
    return {"proposal_id": revision("experiments", report), **report}, remaining
