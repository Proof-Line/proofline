"""Replay the measured trial ledger without rerunning search or executing worker code."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from proofline._native import tuning
from proofline._revision import json_digest
from proofline._utils import strict_int
from proofline.compiler.forge.refinement import review_fixed
from proofline.compiler.tuning.calibration import MultiFactorCalibrator
from proofline.compiler.tuning.execution import bind_measurement_domain, worker_revision
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _extract_physical_features,
)
from proofline.compiler.tuning.mutations import parity_failed
from proofline.compiler.tuning.observations import Measurement, _Catalog, key_fields
from proofline.compiler.tuning.semantic import TuningQuery, identity

Record = dict[str, Any]


def catalog_stop(candidates: Mapping[str, Any], status: str = "CONTINUE") -> str:
    return status if candidates else "NO_ELIGIBLE_CANDIDATES"


def trial_facts(state: Record, row: Measurement, item: tuning.Observation) -> Record:
    """The checked part of a trial, separate from the derived receipt and proposed edits."""
    cid = row.key.candidate_id
    candidate = state["candidates"][cid]
    facts = {
        **identity(state),
        "candidate_id": cid,
        "trial_key": key_fields(row.key),
        "claim": row.claim,
        "evidence_id": item.evidence_id,
        "predicted_wall_us": float(candidate["predicted_wall_us"]),
        "measured_us": row.measured_us,
        "parity_passed": item.parity_passed,
        "ptx_blocked": item.ptx_blocked,
        "max_abs_diff": row.max_abs_diff,
    }
    if row.execution is not None:
        facts["execution"] = row.execution
    if row.instance_us:
        facts["instance_us"] = dict(row.instance_us)
    if row.heldout_us:
        facts["heldout_us"] = dict(row.heldout_us)
    if row.ci_half_width_us > 0.0:
        facts["ci_half_width_us"] = row.ci_half_width_us
    if row.ref_median_us is not None:
        facts["ref_median_us"] = row.ref_median_us
    features = _extract_physical_features(candidate)
    if features is not None:
        _attach_physical_features(facts, *features)
    return facts


def project_candidate(candidate: Record, trial: Record | None) -> Record:
    """Rebuild the public candidate view, never retaining a stale measurement."""
    result = dict(candidate)
    result["status"] = "measured" if trial else "pending"
    for name in (
        "measured_us",
        "parity_passed",
        "noisy_skip",
        "instance_us",
        "heldout_us",
        "ref_median_us",
    ):
        if trial and name in trial:
            result[name] = trial[name]
        else:
            result.pop(name, None)
    return result


_RECEIPT_FIELDS = {
    "round",
    "promoted",
    "noisy_skip",
    "mutation_verdict",
    "applied_changes",
    "spawned_candidate_id",
}


class Snapshot(_Catalog):
    """Restore the native decision ledger before accepting a new worker batch."""

    def __init__(self, state: Record, query: TuningQuery) -> None:
        super().__init__(state)
        self.query = query
        self.heldout_names: frozenset[str] = frozenset(
            str(s["name"]).strip()
            for s in (state.get("heldout_shapes") or [])
            if isinstance(s, Mapping)
            and isinstance(s.get("name"), str)
            and s["name"].strip()
        )
        if any(cid != c["candidate_id"] for cid, c in state["candidates"].items()):
            raise ValueError("Candidate identity does not match its catalog slot")
        self.recorded: dict[str, dict[str, Any]] = {
            t["candidate_id"]: t for t in state["trials"]
        }
        candidates: list[tuning.Candidate] = [
            self.bind(row) for row in state["candidates"].values()
        ]
        source = state.get("bench_harness_code")
        if (
            not isinstance(source, str)
            or worker_revision(source, self.programs) != state["worker_revision"]
        ):
            raise ValueError("The saved worker or its issued programs are stale")
        self.session: tuning.TuningSession = tuning.TuningSession(
            self.session_id,
            # An empty catalog has no attainable price or ratios to fit.
            state["model_floor_us"] if candidates else 0.0,
            state["target_efficiency"],
            state["max_rounds"],
            state["patience"],
            MultiFactorCalibrator()._options(),
            candidates,
            [],
            float(state.get("max_rel_noise", 0.10)),
        )
        self.decisions = self.session.observe(
            [self._replay(t) for t in state["trials"]]
        )

    def read(self, row: Mapping[str, Any]) -> Measurement:
        return Measurement.read(
            row,
            heldout_names=self.heldout_names,
            attribution=self.query.identity,
            contract=self._state["parity_contract"],
            programs=self.programs,
        )

    def _replay(self, trial: Record) -> tuning.Observation:
        # The transport payload is retained, not reconstructed from the effective
        # verdict. A diagnostic can have vetoed a reported pass on ingestion.
        if not isinstance(trial.get("claim"), dict) or "execution" in trial["claim"]:
            raise ValueError("Expected the original report for each saved trial")
        claim = dict(trial["claim"])
        if "execution" in trial:
            claim["execution"] = trial["execution"]
        row = self.read(claim)
        if (
            row.key.candidate_id != trial["candidate_id"]
            or row.key.candidate_id not in self.keys
        ):
            raise ValueError("Unbound candidate in saved trial")
        passed = row.parity_passed
        blocked = False
        if row.evidence:
            decision, _ = review_fixed(
                self.query.target.constraints,
                measured_us=row.measured_us,
                **row.evidence,
            )
            blocked = decision.blocked_by_ptx
            passed = passed and not parity_failed(decision)
        item = row.native(passed, blocked)
        expected = trial_facts(self._state, row, item)
        # A legacy projection may omit interval and reference fields. Recover
        # them only from an intact, checked claim, never from a new retry.
        if (
            row.execution is None
            and row.ci_from_interval
            and row.ref_median_us is not None
            and "ref_median_us" not in trial
            and "ci_half_width_us" not in trial
            and trial["evidence_id"] == row.legacy_identity()
        ):
            for field in ("evidence_id", "ci_half_width_us", "ref_median_us"):
                if field in expected:
                    trial[field] = expected[field]
        recorded = {k: v for k, v in trial.items() if k not in _RECEIPT_FIELDS}
        if json_digest(recorded) != json_digest(expected):
            raise ValueError("Saved trial conflicts with the replayed observation")
        return item

    def project(self) -> None:
        """One authoritative projection for a new batch and a restored ledger."""
        progress: tuning.Progress = self.session.progress
        self._state.update(
            round=progress.round,
            rounds_without_improvement=progress.stagnant,
            best_candidate_id=progress.winner,
            best_measured_us=progress.best_us,
            best_efficiency=progress.efficiency,
            stop_status=catalog_stop(self._state["candidates"], progress.stop.name),
            calibration=calibration_report(self.session.calibration()),
            pareto_frontier=frontier_report(
                self.session.frontier(), self.session.merge_pairs()
            ),
        )

    def restore(self) -> None:
        """Discard cached winners, routes, prices and candidate measurement fields."""
        state = self._state
        state.pop("measurement_domain", None)
        for trial, receipt in zip(state["trials"], self.decisions, strict=True):
            if (
                receipt.replayed
                or strict_int(trial.get("round"), "round") != receipt.round
            ):
                raise ValueError("Invalid trial order or duplicate history row")
            bind_measurement_domain(state, trial.get("execution"))
            trial.update(promoted=receipt.promoted, noisy_skip=receipt.noisy_skip)
        state["candidates"] = {
            cid: project_candidate(candidate, self.recorded.get(cid))
            for cid, candidate in state["candidates"].items()
        }
        self.project()


def frontier_report(
    frontier: tuning.Frontier, pairs: Sequence[tuning.MergePair]
) -> dict[str, Any]:
    return {
        "per_instance": {
            item.instance: {
                "candidate_id": item.candidate_id,
                "best_us": item.best_us,
            }
            for item in frontier.per_instance
        },
        "pareto_ids": list(frontier.pareto_ids),
        "noisy_ids": list(frontier.noisy_ids),
        "merge_pairs": [
            {
                "left_id": pair.left_id,
                "right_id": pair.right_id,
                "ancestor_id": pair.ancestor_id,
                "left_wins": list(pair.left_wins),
                "right_wins": list(pair.right_wins),
            }
            for pair in pairs
        ],
    }


def calibration_report(fit: tuning.Calibration) -> dict[str, Any]:
    model: str = (
        "multi_factor_4"
        if fit.use_physical
        else ("scalar_median" if fit.ratios else "uncalibrated")
    )
    return {
        "model_type": model,
        "ratios": fit.ratios,
        "scale_factor": fit.scale,
        "factors": dict(
            zip(MultiFactorCalibrator.FACTOR_NAMES, fit.factors, strict=True)
        ),
        "loo_mape_pct": fit.physical_error_pct
        if fit.use_physical
        else fit.scalar_error_pct,
        "loo_mape_4factor_pct": fit.physical_error_pct,
        "loo_mape_scalar_pct": fit.scalar_error_pct,
    }
