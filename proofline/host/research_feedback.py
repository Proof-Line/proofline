"""Fit comparable CPU trials only; never revise a target or raw measurement."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from proofline._revision import revision
from proofline.experiments.optimization.residuals import OnlineResidualCalibrator
from proofline.host.experiment_plan import cpu_entry
from proofline.host.research_reports import assess_entry, cpu_estimate
from proofline.optimization.candidate import FrozenFacts, OptimizationCandidate
from proofline.optimization.objectives import EntryCost, rank_entries
from proofline.optimization.problem import OptimizationProblem

Record = dict[str, Any]
# Exploratory training screen, not an inference threshold or speedup test.
_MIN_CALLS = 5
_MAX_RELATIVE_IQR = 0.10


def _training_exclusions(observed: Record) -> list[str]:
    reasons = list(observed["exclusions"])
    if observed["timed_calls"] < _MIN_CALLS:
        reasons.append("insufficient_timing_calls")
    elif not observed["latency_us"]:
        reasons.append("invalid_latency")
    elif observed["relative_iqr"] > _MAX_RELATIVE_IQR:
        reasons.append("noisy_window")
    return reasons


def _fit(rows: list[Record], scope: Record) -> tuple[str, Record]:
    """At most one training pair per actual contraction path."""
    seen: set[str] = set()
    samples = []
    sources = []
    for row in rows:
        if row["training_exclusions"]:
            continue
        if row["algorithm_revision"] in seen:
            row["training_exclusions"].append("duplicate_path")
            continue
        seen.add(row["algorithm_revision"])
        samples.append(
            {
                "candidate_id": row["candidate_id"],
                "predicted_us": row["raw_us"],
                "measured_us": row["measured_us"],
            }
        )
        sources.append(
            {"estimate_id": row["estimate_id"], "timing_ids": row["timing_ids"]}
        )

    model = OnlineResidualCalibrator(samples)
    state = {"scope": scope, "sources": sources, "fit": model.to_dict()}
    model_id = revision("cpu-residual", state)
    # Use unrounded inputs, not the six-decimal display range in the fit summary.
    prices = [s["predicted_us"] for s in samples]
    bounds = (min(prices), max(prices)) if state["fit"]["improved"] else None
    for row in rows:
        raw = row["raw_us"]
        role = "raw"
        if bounds:
            if not bounds[0] <= raw <= bounds[1]:
                role = "outside_training_range"
            elif not row["training_exclusions"]:
                role = "in_sample"
            elif (
                row["measured_us"] is None
                and "counterexample_on_record" not in row["training_exclusions"]
            ):
                role = "forecast"
        adjusted = model.predict_us(raw) if role in ("in_sample", "forecast") else raw
        row.update(model_id=model_id, prediction_role=role, latency_us=adjusted)
    return model_id, state


def learn(
    problem: OptimizationProblem,
    offers: Mapping[str, OptimizationCandidate],
    profile: FrozenFacts,
    observed: Record,
) -> Record:
    """Rebuild a decision from current evidence, with one fit per binding sequence."""
    if observed["environment"] != profile.to_dict()["environment"]:
        raise ValueError("CPU profile and observation disagree")
    scope = {
        "comparison_revision": observed["comparison_revision"],
        "profile_id": observed["profile_id"],
        "context_revision": observed["context_revision"],
        "min_timing_calls": _MIN_CALLS,
        "max_relative_iqr": _MAX_RELATIVE_IQR,
    }
    groups: dict[tuple[str, ...], list[Record]] = defaultdict(list)
    rows = []
    for sample in observed["rows"]:
        key = sample["candidate_id"]
        candidate = offers[key]
        if not cpu_entry(candidate):
            rows.append({"candidate_id": key, "exclusions": ["no_local_executor"]})
            continue
        price = cpu_estimate(candidate, profile)
        bindings = tuple(step["binding"] for step in price["steps"])
        raw, measured = price["latency_us"], sample["latency_us"]
        row = {
            "candidate_id": key,
            "algorithm_revision": candidate.algorithm_revision,
            "estimate_id": price["estimate_id"],
            "timing_ids": sample["timing_ids"],
            "relative_iqr": sample["relative_iqr"],
            "raw_us": raw,
            "measured_us": measured,
            "residual_us": measured - raw if measured is not None else None,
            "training_exclusions": _training_exclusions(sample),
        }
        groups[bindings].append(row)
        rows.append(row)

    models = {}
    for bindings, group in groups.items():
        model_id, state = _fit(group, {**scope, "bindings": list(bindings)})
        models[model_id] = state
        for row in group:
            candidate = offers[row["candidate_id"]]
            row.update(assess_entry(candidate, EntryCost(latency_us=row["latency_us"])))
            # An optimistic forecast cannot clear an observed violation.
            for blocker in ("counterexample_on_record", "latency_above_limit"):
                if (
                    blocker in row["training_exclusions"]
                    and blocker not in row["exclusions"]
                ):
                    row["exclusions"].append(blocker)
    report = {
        **scope,
        "basis": "cpu_prediction",
        "observation_id": observed["decision_id"],
        "trial": observed["trial"],
        "models": models,
        "deployment_authorized": False,
        **rank_entries(problem, rows),
    }
    return {"decision_id": revision("cpu-predictions", report), **report}
