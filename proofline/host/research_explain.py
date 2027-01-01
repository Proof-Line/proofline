"""Small decision summaries with references to supporting records, not their payloads."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from proofline._native import hardware
from proofline._revision import revision
from proofline.compiler.forge.einsum import MATRIX_ENTRY
from proofline.host.experiment_plan import cpu_entry
from proofline.host.research_reports import _checks, _price
from proofline.optimization.candidate import OptimizationCandidate, ScopedEvidence

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR

Record = dict[str, Any]


def _sensitivity(
    candidate: OptimizationCandidate, machine: ConstraintIR, price: Record
) -> Record | None:
    """Stress one rate at a time, holding the issued plan and all other rates fixed."""
    evidence = _price(candidate)
    if evidence.method != "contraction_roofline":
        return None
    steps = evidence.details.to_dict()["steps"]
    local = price["basis"] == "cpu_estimate"
    if local:
        rates = price["rates"]
        peak, bandwidth, dispatch = (
            rates["flops_per_s"],
            rates["bytes_per_s"],
            rates["dispatch_s"],
        )
    else:
        profile = machine.profile
        peak = profile.peak_flops(candidate.precision)
        bandwidth, dispatch = profile.bandwidth(), profile.eager_seconds()

    def total_us(f: float, bw: float, launch: float) -> float:
        # A final permutation can be a zero-charge view in the native target
        # model. The local eager model charges every emitted Torch call.
        return sum(
            hardware.score(s["flops"], s["hbm_bytes"], 1, f, bw, launch) * 1e6
            for s in steps
            if local or s["flops"] or s["hbm_bytes"]
        )

    baseline = total_us(peak, bandwidth, dispatch)
    # Native contraction reports display totals to four decimal places.
    if not math.isclose(price["latency_us"], baseline, rel_tol=1e-12, abs_tol=0.00005):
        raise ValueError("Sensitivity assumptions do not reproduce the issued price")
    effects = {
        "compute": total_us(peak / 2, bandwidth, dispatch) - baseline,
        "bandwidth": total_us(peak, bandwidth / 2, dispatch) - baseline,
        "dispatch": total_us(peak, bandwidth, 2 * dispatch) - baseline,
    }
    largest = max(effects.values())
    return {
        "extra_us_if_twice_as_slow": effects,
        "most_sensitive": [
            key for key, value in effects.items() if value == largest and value > 0
        ],
    }


def _witness(
    candidate: OptimizationCandidate, profile_id: str | None
) -> ScopedEvidence | None:
    checks = _checks(candidate)
    # A known failure remains visible, even after passing a different input.
    for item in reversed(checks):
        if item.kind == "counterexample":
            return item
    for item in reversed(checks):
        if (
            profile_id is None
            or item.details.to_dict()["context"]["profile_id"] == profile_id
        ):
            return item
    return None


def explain(
    candidate: OptimizationCandidate,
    machine: ConstraintIR,
    price: Record,
    trials_left: int | None,
) -> Record:
    """Explain a price without turning a mathematical check into execution authority."""
    evidence = {"demand": _price(candidate).revision}
    check = _witness(candidate, price.get("profile_id"))
    if check is not None:
        evidence["implementation"] = check.revision
    for item in candidate.evidence:
        if item.kind == "algebraic_proof" and item.claim == "real_sum_product":
            evidence["algorithm"] = item.revision
        if item.kind == "compiled":
            evidence["build"] = item.revision
        if (
            item.kind == "measured_cpu"
            and check
            and item.context_revision == check.context_revision
        ):
            evidence["timing"] = item.revision

    exclusions = list(price["exclusions"])
    if check and check.kind == "counterexample":
        exclusions.append("counterexample_on_record")
        action = "inspect_counterexample"
    elif exclusions:
        action = "inspect_exclusions"
    elif check and "timing" in evidence:
        action = (
            "learn" if check.details.to_dict()["context"]["profile_id"] else "compare"
        )
    elif cpu_entry(candidate):
        action = "execute" if check else "verify"
        if trials_left == 0:
            action = "trial_budget_exhausted"
    elif (
        candidate.entry_point == MATRIX_ENTRY
        and machine.profile.vendor == "nvidia"
        and "build" not in evidence
    ):
        action = "inspect_build"
    else:
        action = (
            "target_trial_required"
            if candidate.implementation_revision
            else "bind_implementation"
        )

    card = {
        "candidate_id": candidate.revision,
        "origin": candidate.origin,
        "entry_point": candidate.entry_point,
        "boundary": candidate.boundary.to_dict()["kind"],
        "basis": price["basis"],
        "profile_id": price.get("profile_id"),
        "latency_us": price["latency_us"],
        "assumptions": _sensitivity(candidate, machine, price),
        "algorithm": "algebraic_proof" if "algorithm" in evidence else "unknown",
        "implementation": check.kind if check else "unknown",
        "sample_domain": "prepared_operands_cpu" if check else None,
        "context_revision": check.context_revision if check else None,
        "evidence": evidence,
        "exclusions": exclusions,
        "next": action,
        "deployment_authorized": False,
    }
    if "logical_storage" in price:
        card["peak_live_intermediate_bytes"] = price["logical_storage"]["peak_bytes"]
        card["max_live_intermediate_bytes"] = price["logical_storage"]["limit_bytes"]
    return {"explanation_id": revision("explanation", card), **card}
