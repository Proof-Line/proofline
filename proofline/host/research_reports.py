"""Read costs from one research catalog. No measurement, solving or source loading."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from proofline._revision import revision
from proofline.optimization.candidate import (
    FrozenFacts,
    OptimizationCandidate,
    ScopedEvidence,
)
from proofline.optimization.objectives import EntryCost, rank_entries
from proofline.optimization.problem import OptimizationProblem

Record = dict[str, Any]


def _price(candidate: OptimizationCandidate) -> ScopedEvidence:
    (price,) = (
        item
        for item in candidate.evidence
        if item.stage == "schedule" and item.claim == "cost" and item.kind == "estimate"
    )
    return price


def assess_entry(
    candidate: OptimizationCandidate, cost: EntryCost, facts: Record | None = None
) -> Record:
    """Apply one structural constraint across otherwise separate price domains."""
    problem = candidate.problem
    if problem.limits.max_live_intermediate_bytes is None:
        return cost.assess(problem)
    if facts is None:
        facts = _price(candidate).details.to_dict()
    return cost.assess(
        problem, logical_peak_bytes=facts.get("peak_live_intermediate_bytes")
    )


def estimate(candidate: OptimizationCandidate, hourly_usd: float | None) -> Record:
    """The solver's own work and resource estimates, not facts about a built kernel."""
    evidence = _price(candidate)
    facts = evidence.details.to_dict()
    cost = EntryCost(
        latency_us=facts["latency_us"],
        workspace_bytes=facts["workspace_bytes"],
        hourly_usd=hourly_usd,
    )
    report = assess_entry(candidate, cost, facts)
    if facts["estimate_scope"] == "geometry_only":
        report["exclusions"].append("geometry_only")
    return {
        "candidate_id": candidate.revision,
        "basis": "estimate",
        "model": evidence.method,
        "evidence_id": evidence.revision,
        "scope": facts["estimate_scope"],
        **report,
        **{
            k: facts[k]
            for k in (
                "flops",
                "hbm_bytes",
                "peak_intermediate_bytes",
                "peak_live_intermediate_bytes",
                "peak_live_step",
            )
            if k in facts
        },
    }


def _serial_demands(
    steps: Sequence[Record], *, local: bool
) -> list[tuple[float, float, int]]:
    # Every generated Torch step calls einsum, even a zero-charge target view.
    return [
        (s["flops"], s["hbm_bytes"], 1 if local else s["modeled_launches"])
        for s in steps
    ]


def cpu_estimate(candidate: OptimizationCandidate, profile: FrozenFacts) -> Record:
    """Reuse the per-step demands, not the target's rates, price or workspace."""
    import torch

    from proofline._native import hardware
    from proofline._utils import strict_float
    from proofline.experiments.measurement.workload import _parse_bench_dtype_strict
    from proofline.host.experiment_plan import cpu_entry

    if not cpu_entry(candidate):
        raise ValueError("No local CPU model for this entry")
    dtype, key = _parse_bench_dtype_strict(candidate.precision)
    operands = candidate.boundary.to_dict()["operands"]
    width = torch.finfo(dtype).bits // 8
    if any(op["element_bytes"] != width for op in operands):
        raise ValueError("The target operand widths differ from the CPU sample")
    probe = profile.to_dict()
    rates = probe["rates"]
    throughput, bandwidth, launch = (
        strict_float(rates.get(field), field, exclusive_min=0.0)
        for field in (f"F_{key}", "BW", "tau_eager")
    )
    evidence = _price(candidate)
    facts = evidence.details.to_dict()
    demands = _serial_demands(facts["steps"], local=True)
    total, prices = hardware.price_sequence_us(demands, throughput, bandwidth, launch)
    terms = [
        {"step": index, "binding": binding, "us": us}
        for index, (us, binding) in enumerate(prices)
    ]
    cost = EntryCost(latency_us=total)
    result = {
        "candidate_id": candidate.revision,
        "profile_id": probe["profile_id"],
        "basis": "cpu_estimate",
        "model": "eager_contraction_roofline",
        "demand_evidence_id": evidence.revision,
        "rates": {
            "flops_per_s": throughput,
            "bytes_per_s": bandwidth,
            "dispatch_s": launch,
        },
        "steps": terms,
        **assess_entry(candidate, cost, facts),
    }
    return {"estimate_id": revision("cpu-estimate", result), **result}


def _checks(candidate: OptimizationCandidate) -> list[ScopedEvidence]:
    return [
        item
        for item in candidate.evidence
        if item.claim == "prepared_operands"
        and item.stage == "implementation"
        and item.kind in ("sample", "counterexample")
    ]


def _observed(candidate: OptimizationCandidate, context: str) -> Record:
    from proofline.experiments.measurement.statistics import (
        _quantile,
        _summarize_samples,
    )

    windows = [
        item
        for item in candidate.evidence
        if item.kind == "measured_cpu"
        and item.claim == "entry_latency"
        and item.matches(candidate, context_revision=context)
    ]
    times = [t for window in windows for t in window.details.to_dict()["samples_us"]]
    # The target price and workspace do not describe this CPU process.
    cost = EntryCost(
        latency_us=_summarize_samples(times)["median_us_raw"] if times else None,
        worst_us=max(times) if times else None,
    )
    report = assess_entry(candidate, cost)
    relative_iqr = None
    if not times:
        report["exclusions"].append("no_timing_in_context")
    elif cost.latency_us:
        times.sort()
        relative_iqr = (
            _quantile(times, 0.75) - _quantile(times, 0.25)
        ) / cost.latency_us
    return {
        "candidate_id": candidate.revision,
        "relative_iqr": relative_iqr,
        "timing_ids": [item.revision for item in windows],
        "timed_calls": len(times),
        **report,
    }


def compare(
    problem: OptimizationProblem,
    candidates: Sequence[OptimizationCandidate],
    hourly_usd: float | None,
    context_revision: str | None,
) -> Record:
    """Either the target model or one exact CPU context, never a mixture."""
    boundaries = {item.comparison_revision for item in candidates}
    if len(boundaries) > 1 or any(item.problem != problem for item in candidates):
        raise ValueError("Cannot compare different problems or work boundaries")
    context: Record = {}
    rows = []
    for candidate in candidates:
        checks = _checks(candidate)
        if context_revision is None:
            row = estimate(candidate, hourly_usd)
        else:
            row = _observed(candidate, context_revision)
            matches = [
                item for item in checks if item.context_revision == context_revision
            ]
            if matches:
                context = matches[0].details.to_dict()["context"]
            if not any(item.kind == "sample" for item in matches):
                row["exclusions"].append("no_passing_sample_in_context")
        # Quarantine a known counterexample across seeds. Keep its scope
        # visible: an error on CPU does not prove a target GPU would fail.
        failures = [item.revision for item in checks if item.kind == "counterexample"]
        if failures:
            row["exclusions"].append("counterexample_on_record")
            row["counterexample_ids"] = failures
        rows.append(row)
    if context_revision is not None and not context:
        raise ValueError("Unknown CPU trial context in this study")
    report = {
        "basis": "estimate" if context_revision is None else "measured_cpu",
        "problem_revision": problem.revision,
        "comparison_revision": next(iter(boundaries), None),
        "context_revision": context_revision,
        "environment": context.get("environment"),
        "trial": context.get("trial"),
        "profile_id": context.get("profile_id"),
        "deployment_authorized": False,
        **rank_entries(problem, rows),
    }
    return {"decision_id": revision("comparison-result", report), **report}
