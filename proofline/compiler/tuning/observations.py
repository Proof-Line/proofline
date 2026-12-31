"""Translate durable AutoOpt rows to a native snapshot and keyed worker observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from proofline._native import tuning
from proofline._revision import json_digest as _digest
from proofline._utils import strict_bool, strict_float
from proofline.compiler.tuning.calibration import MultiFactorCalibrator
from proofline.compiler.tuning.execution import (
    bind_measurement_domain,
    program_binding,
    read_execution,
)
from proofline.compiler.tuning.features import _extract_physical_features
from proofline.compiler.tuning.semantic import identity

_TEXT_EVIDENCE = ("ptx_source", "ptxas_log", "sass_dump", "ncu_csv")
_STRUCTURED_EVIDENCE = ("error_report", "bench_report", "schedule_hint")
_FIELDS = frozenset({
    "trial_key", "candidate_id", "measured_us", "parity_passed", "max_abs_diff",
    "ci_half_width_us", "measured_ci95_us", "instance_us", "heldout_us",
    "ref_median_us", "max_rel_diff", "speedup_vs_ref_x", "execution",
    *_TEXT_EVIDENCE, *_STRUCTURED_EVIDENCE,
})


def _check_tolerances(
    evidence: Mapping[str, Any], contract: Mapping[str, float]
) -> None:
    """A positive observation cannot relax an already issued requirement."""
    error = evidence.get("error_report", {})
    bench = evidence.get("bench_report", {})
    for section in (error.get("tolerances"), bench.get("parity")):
        if section is None:
            continue
        if not isinstance(section, Mapping):
            raise ValueError("Expected a mapping of parity settings")
        for name in ("atol", "rtol"):
            if name not in section:
                continue
            if strict_float(section[name], name, min_val=0) > contract[name]:
                raise ValueError(f"Reported {name} exceeds the pinned tolerance")


def key_fields(key: tuning.TrialKey) -> dict[str, str]:
    return {
        "session_id": key.session_id,
        "candidate_id": key.candidate_id,
        "revision": key.revision,
    }


def _key(row: Mapping[str, Any]) -> tuning.TrialKey:
    key: Any = row.get("trial_key")
    required = {"session_id", "candidate_id", "revision"}
    if not isinstance(key, Mapping) or key.keys() != required or any(
        not isinstance(value, str) or not value for value in key.values()
    ):
        raise ValueError(
            "trial_key requires session_id, candidate_id and revision from the proposal"
        )
    if row.get("candidate_id", key["candidate_id"]) != key["candidate_id"]:
        raise ValueError("candidate_id conflicts with trial_key")
    return tuning.TrialKey(key["session_id"], key["candidate_id"], key["revision"])


def _parse_timing_map(raw: Any, field_name: str) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_name} must be a mapping of instance name -> positive latency_us")
    out: dict[str, float] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field_name} keys must be nonempty strings")
        out[key.strip()] = strict_float(
            val, f"{field_name}[{key!r}]", min_val=0.0, exclusive_min=True
        )
    return out


def _ci_half_width(row: Mapping[str, Any], measured: float) -> tuple[float, bool]:
    ci_raw: Any = row.get("ci_half_width_us")
    if ci_raw is not None:
        if row.get("measured_ci95_us") is not None:
            raise ValueError("Supply either ci_half_width_us or measured_ci95_us")
        return strict_float(ci_raw, "ci_half_width_us", min_val=0.0), False
    ci95_raw: Any = row.get("measured_ci95_us")
    if ci95_raw is None:
        return 0.0, False
    if (
        not isinstance(ci95_raw, Sequence)
        or isinstance(ci95_raw, (str, bytes))
        or len(ci95_raw) != 2
    ):
        raise ValueError("measured_ci95_us must be a 2-element [lo, hi] sequence")
    lo: float = strict_float(ci95_raw[0], "measured_ci95_us[0]", min_val=0.0)
    hi: float = strict_float(ci95_raw[1], "measured_ci95_us[1]", min_val=0.0)
    if lo > hi:
        raise ValueError(
            f"measured_ci95_us lower bound {lo} exceeds upper bound {hi}"
        )
    return max(0.5 * (hi - lo), hi - measured), True


@dataclass(frozen=True, slots=True)
class Measurement:
    key: tuning.TrialKey
    measured_us: float
    parity_passed: bool
    max_abs_diff: float | None
    evidence: dict[str, Any]
    instance_us: dict[str, float]
    ci_half_width_us: float
    heldout_us: dict[str, float]
    ref_median_us: float | None = None
    ci_from_interval: bool = False
    execution: dict[str, Any] | None = None

    @classmethod
    def read(
        cls,
        row: Mapping[str, Any],
        *,
        heldout_names: frozenset[str] = frozenset(),
        attribution: Mapping[str, Any] | None = None,
        contract: Mapping[str, float] | None = None,
        programs: Mapping[str, dict[str, Any]] | None = None,
    ) -> Measurement:
        if not isinstance(row, Mapping):
            raise TypeError("Expected a mapping per observation")
        key: tuning.TrialKey = _key(row)
        execution = read_execution(row, (programs or {}).get(key.candidate_id))
        # A misspelled or unrecognized diagnostic must not silently disappear.
        pinned = attribution or {}
        for name in row:
            if name in pinned:
                if row[name] != pinned[name]:
                    raise ValueError(f"Observation {name} conflicts with the pinned operator")
            elif name not in _FIELDS:
                raise ValueError(f"Unsupported observation field: {name!r}")
        measured: float = strict_float(
            row.get("measured_us"), "measured_us", min_val=0.0, exclusive_min=True
        )
        passed: bool = strict_bool(row.get("parity_passed"), "parity_passed")
        diff: Any = row.get("max_abs_diff")
        if diff is not None:
            diff = strict_float(diff, "max_abs_diff", min_val=0.0)
        ci_half_width, ci_from_interval = _ci_half_width(row, measured)
        ref_raw: Any = row.get("ref_median_us")
        ref_median: float | None = (
            strict_float(ref_raw, "ref_median_us", min_val=0.0, exclusive_min=True)
            if ref_raw is not None
            else None
        )
        raw_inst: dict[str, float] = _parse_timing_map(
            row.get("instance_us"), "instance_us"
        )
        heldout: dict[str, float] = _parse_timing_map(
            row.get("heldout_us"), "heldout_us"
        )
        # Enforce strict held-out isolation: any held-out shape reported inside
        # instance_us is quarantined into heldout_us and never enters tuning Pareto.
        inst: dict[str, float] = {}
        for k, v in raw_inst.items():
            if k in heldout_names:
                heldout.setdefault(k, v)
            else:
                inst[k] = v
        evidence: dict[str, Any] = {}
        for name in (*_TEXT_EVIDENCE, *_STRUCTURED_EVIDENCE):
            field: Any = row.get(name)
            if field is None:
                continue
            if name in _STRUCTURED_EVIDENCE:
                if not isinstance(field, Mapping):
                    raise ValueError(f"{name} must be a mapping")
                field = dict(field)
            elif not isinstance(field, str):
                raise ValueError(f"{name} must be a string")
            evidence[name] = field
        if passed and contract is not None:
            _check_tolerances(evidence, contract)
            if contract["rtol"] == 0 and diff is not None and diff > contract["atol"]:
                raise ValueError("max_abs_diff exceeds the pinned absolute tolerance")
        return cls(
            key,
            measured,
            passed,
            diff,
            evidence,
            inst,
            ci_half_width,
            heldout,
            ref_median,
            ci_from_interval,
            execution,
        )

    def legacy_identity(self) -> str:
        """Identity produced before measured_ci95_us and ref_median_us were digested."""
        ci_hw: float = 0.0 if self.ci_from_interval else self.ci_half_width_us
        if not self.instance_us and ci_hw == 0.0 and not self.heldout_us:
            return _digest((self.parity_passed, self.max_abs_diff, self.evidence))
        return _digest(
            (
                self.parity_passed,
                self.max_abs_diff,
                self.evidence,
                sorted(self.instance_us.items()),
                ci_hw,
                sorted(self.heldout_us.items()),
            )
        )

    def identity(self) -> str:
        if (
            not self.instance_us
            and self.ci_half_width_us == 0.0
            and not self.heldout_us
            and self.ref_median_us is None
        ):
            return _digest((self.parity_passed, self.max_abs_diff, self.evidence))
        payload: tuple[Any, ...] = (
            self.parity_passed,
            self.max_abs_diff,
            self.evidence,
            sorted(self.instance_us.items()),
            self.ci_half_width_us,
            sorted(self.heldout_us.items()),
        )
        if self.ref_median_us is not None:
            payload = (*payload, self.ref_median_us)
        if self.execution is not None:
            payload = (*payload, self.execution)
        return _digest(payload)


class _Catalog:
    """Bind the identity of emitted code and configuration, independently of timing estimates."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.session_id: str = state["session_id"]
        self._state = state
        self.programs: dict[str, dict[str, Any]] = {}
        # A semantic trial additionally binds the region and its two IR
        # revisions, even for equal kernel shapes.
        domain: tuple[Any, ...] = (
            state.get("trial_spec", state["spec"]),
            state.get("gpu_dict", state["gpu"]),
            state["dtype"],
        )
        if "parity_contract" in state:
            domain = (*domain, state["parity_contract"])
        if "worker_protocol" in state:
            domain = (*domain, state["worker_protocol"], state.get("evidence_version"))
        if "semantic_revision" in state:
            domain = (*domain, identity(state))
            if "binding_revision" not in state:
                domain = (*domain, state["semantic_options"])
        self.domain: str = _digest(domain)
        self.keys: dict[str, tuning.TrialKey] = {}

    def bind(
        self, row: Mapping[str, Any], prior: Mapping[str, Any] | None = None
    ) -> tuning.Candidate:
        cid: str = row["candidate_id"]
        previous: Mapping[str, Any] = prior or {}
        estimate: float = float(
            previous.get("predicted_wall_us", row["predicted_wall_us"])
        )
        features: tuple[float, float, float, float] | None = _extract_physical_features(
            previous
        ) or _extract_physical_features(row)
        revision: str = _digest(
            (self.domain, row.get("backend"), row.get("config"), row.get("code"))
        )
        self.keys[cid] = tuning.TrialKey(self.session_id, cid, revision)
        program = program_binding(self._state, row, key_fields(self.keys[cid]))
        if program is not None:
            self.programs[cid] = program
        parent_id: str = str(row.get("parent_id") or "")
        return tuning.Candidate(cid, revision, estimate, features, parent_id)


class Pending(_Catalog):
    """Read only the ranked work queue and the committed forecast on proposal."""

    def __init__(self, state: dict[str, Any]) -> None:
        super().__init__(state)
        report: dict[str, Any] = state["calibration"]
        factors: list[float] | None = None
        if report.get("model_type") == "multi_factor_4" and isinstance(
            report.get("factors"), Mapping
        ):
            factors = [
                report["factors"].get(name, 1.0)
                for name in MultiFactorCalibrator.FACTOR_NAMES
            ]
        self.forecast: tuning.Forecast = tuning.Forecast(
            report.get("scale_factor", 1.0), factors
        )
        self.window: tuning.ProposalWindow = tuning.ProposalWindow(
            self.session_id,
            state["round"],
            state["max_rounds"],
            state["stop_status"] == "CONTINUE",
            state.get("best_candidate_id") is not None,
            self.forecast,
        )
        self.candidates: list[tuning.Candidate] = [
            self.bind(row)
            for row in state["candidates"].values()
            if row.get("status") == "pending"
        ]

    def rank(self, size: int, preview: bool) -> tuning.Batch:
        return self.window.rank(self.candidates, size, preview)


class Snapshot(_Catalog):
    """Restore the native decision ledger before accepting a new worker batch."""

    def __init__(self, state: dict[str, Any]) -> None:
        super().__init__(state)
        if any(cid != c["candidate_id"] for cid, c in state["candidates"].items()):
            raise ValueError("Candidate identity does not match its catalog slot")
        self.recorded: dict[str, dict[str, Any]] = {
            t["candidate_id"]: t for t in state["trials"]
        }
        candidates: list[tuning.Candidate] = [
            self.bind(row, self.recorded.get(row["candidate_id"]))
            for row in state["candidates"].values()
        ]
        observations: list[tuning.Observation] = [
            tuning.Observation(
                _key(row),
                strict_float(row["measured_us"], "measured_us", exclusive_min=0.0),
                strict_bool(row["parity_passed"], "parity_passed"),
                strict_bool(row["ptx_blocked"], "ptx_blocked"),
                row["evidence_id"],
                sorted(
                    (str(k), float(v))
                    for k, v in (row.get("instance_us") or {}).items()
                ),
                float(row.get("ci_half_width_us") or 0.0),
                float(row.get("max_abs_diff") or 0.0),
            )
            for row in state["trials"]
        ]
        self.session: tuning.TuningSession = tuning.TuningSession(
            self.session_id,
            state["model_floor_us"],
            state["target_efficiency"],
            state["max_rounds"],
            state["patience"],
            MultiFactorCalibrator()._options(),
            candidates,
            [],
            float(state.get("max_rel_noise", 0.10)),
        )
        self.decisions = self.session.observe(observations)

    def project(self) -> None:
        """One authoritative projection for a new batch and a restored ledger."""
        progress: tuning.Progress = self.session.progress
        self._state.update(
            round=progress.round,
            rounds_without_improvement=progress.stagnant,
            best_candidate_id=progress.winner,
            best_measured_us=progress.best_us,
            best_efficiency=progress.efficiency,
            stop_status=progress.stop.name,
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
            if receipt.replayed or trial["round"] != receipt.round:
                raise ValueError("Invalid trial order or duplicate history row")
            bind_measurement_domain(state, trial.get("execution"))
            trial.update(promoted=receipt.promoted, noisy_skip=receipt.noisy_skip)
        for cid, candidate in state["candidates"].items():
            trial = self.recorded.get(cid)
            candidate["status"] = "measured" if trial else "pending"
            for name in (
                "measured_us", "parity_passed", "noisy_skip",
                "instance_us", "heldout_us", "ref_median_us",
            ):
                if trial and name in trial:
                    candidate[name] = trial[name]
                else:
                    candidate.pop(name, None)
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
