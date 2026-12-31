"""Translate durable AutoOpt rows to a native snapshot and keyed worker observations."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from proofline._native import tuning
from proofline._utils import strict_bool, strict_float, strict_int
from proofline.compiler.tuning.calibration import MultiFactorCalibrator
from proofline.compiler.tuning.features import _extract_physical_features
from proofline.compiler.tuning.harness import WORKER_PROTOCOL, worker_defaults
from proofline.compiler.tuning.semantic import TuningQuery, identity


def _digest(value: object) -> str:
    payload: str = json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def key_fields(key: tuning.TrialKey) -> dict[str, str]:
    return {
        "session_id": key.session_id,
        "candidate_id": key.candidate_id,
        "revision": key.revision,
    }


def _key(row: Mapping[str, Any]) -> tuning.TrialKey:
    key: Any = row.get("trial_key")
    if not isinstance(key, Mapping) or any(
        not isinstance(key.get(k), str) or not key[k]
        for k in ("session_id", "candidate_id", "revision")
    ):
        raise ValueError(
            "trial_key requires session_id, candidate_id and revision from the proposal"
        )
    for name in ("session_id", "candidate_id", "revision"):
        if name in row and row[name] != key[name]:
            raise ValueError(f"{name} conflicts with trial_key")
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
        if key.strip() in out:
            raise ValueError(f"Duplicate normalized {field_name} key: {key!r}")
        out[key.strip()] = strict_float(
            val, f"{field_name}[{key!r}]", min_val=0.0, exclusive_min=True
        )
    return out


_PROTOCOL_FIELDS = (
    "worker_protocol", "worker_spec", "worker_dtype", "timed_pairs",
    "parity_checks", "ref_median_us", "speedup_vs_ref_x",
)
_WORKER_FIELDS = (
    *_PROTOCOL_FIELDS,
    "measurement_device", "measurement_device_name", "measurement_dtype",
    "parity_status", "parity_checked", "parity", "speedup_valid",
    "rtol", "atol", "max_rel_diff", "max_norm_violation", "failure",
)


def _check_errors(row: Mapping[str, Any], rtol: float, atol: float) -> None:
    """Check necessary bounds, not elementwise equality of unrelated maxima."""
    absolute, relative = row.get("max_abs_diff"), row.get("max_rel_diff")
    norm = row.get("max_norm_violation")
    if "worker_protocol" in row and (absolute is None or relative is None):
        raise ValueError("Incomplete AutoOpt worker error evidence")
    if absolute is not None:
        absolute = strict_float(absolute, "max_abs_diff", min_val=0.0)
    if "max_rel_diff" in row:
        relative = strict_float(relative, "max_rel_diff", min_val=0.0)
    if "max_norm_violation" in row:
        norm = strict_float(norm, "max_norm_violation", min_val=0.0, max_val=1.0)

    # As in worker._compare: E = |got - ref|, X = |ref|. For every
    # element E <= N * (atol + rtol * X), N <= 1. A lightweight
    # assertion need not supply N; the pass bit still implies the latter bound.
    limit = 1.0 if norm is None else norm
    if absolute is not None:
        if not rtol and absolute > atol:
            raise ValueError("max_abs_diff exceeds the absolute-only parity tolerance")
        if relative is not None and not absolute / sys.float_info.max <= relative <= absolute / 1e-8:
            raise ValueError("max_rel_diff conflicts with max_abs_diff")
        if norm is not None:
            if (absolute == 0) != (norm == 0):
                raise ValueError("max_norm_violation conflicts with max_abs_diff")
            if atol and (norm > absolute / atol or (not rtol and norm != absolute / atol)):
                raise ValueError("max_norm_violation conflicts with the absolute tolerance")
    if relative is not None:
        # Dividing by max(X, 1e-8) bounds even the error at X = 0.
        # Allow binary64 rounding at an allclose boundary, not a fixed epsilon.
        bound = limit * (rtol + atol / 1e-8)
        if relative > bound and not math.isclose(relative, bound, rel_tol=1e-15):
            raise ValueError("max_rel_diff exceeds the worker parity bound")
        if norm is not None and rtol and atol:
            # For X >= 1e-8, N <= max_rel_diff / rtol. Below the
            # denominator floor use the absolute term instead.
            upper = max(relative / rtol, relative * 1e-8 / atol)
            if norm > upper and not math.isclose(norm, upper, rel_tol=1e-15):
                raise ValueError("max_norm_violation conflicts with max_rel_diff")


def _check_output_witness(source: Mapping[str, Any], rtol: float, atol: float) -> None:
    """Check the displayed element, never pair maxima from different elements."""
    import re
    from fractions import Fraction

    from proofline.experiments.errors.scalars import _exact_fraction_tol_check_complex

    # The locator has no denominator floor. At zero reference a nonzero
    # absolute error can legitimately have a null relative diagnostic.
    if source.get("max_rel_diff") is not None:
        relative = strict_float(source["max_rel_diff"], "max_rel_diff", min_val=0.0)
        if not atol and relative > rtol and not math.isclose(relative, rtol, rel_tol=1e-15):
            raise ValueError("error_report witness exceeds the relative-only tolerance")
    ref, cand = source.get("ref_value"), source.get("cand_value")
    if ref is None and cand is None:
        return  # empty tensor, matching boolean tensor or summary

    def number(value: Any) -> Fraction:
        # Wide integers and decimal scalars use strings. Bound the exponent
        # before constructing a rational; reject abbreviated/nonfinite values.
        if isinstance(value, str) and len(value) <= 4300 and re.fullmatch(
            r"[+-]?[0-9]+(?:/[1-9][0-9]*|(?:\.[0-9]*)?(?:[eE][+-]?[0-9]{1,4})?)", value,
        ):
            return Fraction(value)
        if type(value) is int or (type(value) is float and math.isfinite(value)):
            return Fraction(value)
        raise ValueError("Invalid value in error_report witness")

    def parts(value: Any) -> tuple[Fraction, Fraction]:
        if isinstance(value, Mapping):
            return number(value.get("real")), number(value.get("imag"))
        return number(value), Fraction(0)

    if source.get("kind") in ("bool_scalar", "bool_tensor") or isinstance(ref, bool) or isinstance(cand, bool):
        if not isinstance(ref, bool) or ref is not cand:
            raise ValueError("Boolean error_report witness must match exactly")
        failed, absolute, relative, norm = False, 0.0, 0.0, 0.0
    else:
        failed, absolute, relative, norm = _exact_fraction_tol_check_complex(
            *parts(ref), *parts(cand), Fraction(atol), Fraction(rtol),
        )
    if failed:
        raise ValueError("error_report witness exceeds its declared tolerances")
    for key, value in (
        ("max_abs_diff", absolute), ("max_rel_diff", relative),
        ("max_norm_violation", norm), ("worst_abs_diff", absolute),
    ):
        if key not in source or (key == "max_rel_diff" and source[key] is None):
            continue
        limit = strict_float(source[key], key, min_val=0.0)
        if value <= limit and key != "worst_abs_diff":
            continue
        if not math.isclose(value, limit, rel_tol=1e-15):
            raise ValueError(f"error_report witness conflicts with {key}")


def _diagnostic_tolerances(report: Mapping[str, Any], dtype: str) -> dict[str, float] | None:
    """Bind a successful error localization independently of worker tolerances."""
    from proofline.compiler.forge.refinement import diagnostic_witnesses
    from proofline.hardware.formats import _dtype_key

    if "dtype" in report and _dtype_key(report["dtype"]) != _dtype_key(dtype):
        raise ValueError("error_report dtype conflicts with the pinned operator")
    summary = report.get("summary", {})
    witnesses = diagnostic_witnesses(report)
    if witnesses is None:
        raise ValueError("Malformed error_report output witnesses")
    if "fp32_promotion_max_abs_diff" in summary:
        witnesses.append({"max_abs_diff": summary["fp32_promotion_max_abs_diff"]})
    if witnesses and "tolerances" not in report:
        raise ValueError("Missing error_report tolerances")
    sources = [report, summary, *witnesses]
    fields = ("rtol", "atol")
    declared = [source["tolerances"] for source in sources if "tolerances" in source]
    if "fp32_promotion_tolerances" in summary:
        declared.append(summary["fp32_promotion_tolerances"])
    declared.extend(source for source in sources if any(k in source for k in fields))
    if not declared:
        numeric = {"max_abs_diff", "max_rel_diff", "max_norm_violation", "ref_value", "cand_value"}
        if any(numeric.intersection(s) for s in sources):
            raise ValueError("Missing error_report tolerances")
        return None  # legacy pass label, not a numerical witness
    tolerances = None
    for item in declared:
        if not isinstance(item, Mapping) or not all(k in item for k in fields):
            raise ValueError("Malformed error_report tolerances")
        pair = {k: strict_float(item.get(k), k, min_val=0.0) for k in fields}
        if tolerances is not None and pair != tolerances:
            raise ValueError("Conflicting error_report tolerances")
        tolerances = pair
    assert tolerances is not None
    # Unlike the worker, locate-error can report a null relative error at
    # zero. Only the absolute and normalized metrics share its convention.
    for source in sources:
        _check_output_witness(source, **tolerances)
        _check_errors(
            {k: source[k] for k in ("max_abs_diff", "max_norm_violation") if k in source},
            **tolerances,
        )
    return tolerances


def _check_worker_header(state: Mapping[str, Any], row: Mapping[str, Any]) -> None:
    """A fragment of either measurement protocol is not a standalone assertion."""
    from proofline.hardware.formats import _dtype_key

    parity = row.get("parity")
    if isinstance(parity, Mapping) and any(
        isinstance(v, (Mapping, list, tuple)) for v in parity.values()
    ):
        # Only a complete report can replay the producer's coverage, reference
        # precision and per-leaf error conventions. A flat assertion is separate.
        raise ValueError("Attach structured parity checks in a complete bench_report")
    if not any(k in row for k in _PROTOCOL_FIELDS):
        return
    if type(row.get("worker_protocol")) is not int or row["worker_protocol"] != WORKER_PROTOCOL:
        raise ValueError("Worker protocol mismatch; regenerate the harness")
    if _digest(row.get("worker_spec")) != _digest(state["spec"]):
        raise ValueError("Worker specification mismatch; regenerate the harness")
    if not row.get("worker_dtype") or _dtype_key(row["worker_dtype"]) != _dtype_key(state["dtype"]):
        raise ValueError("Worker target dtype mismatch")
    pairs = strict_int(row.get("timed_pairs"), "timed_pairs", min_val=3, max_val=5000)
    strict_int(row.get("parity_checks"), "parity_checks", min_val=pairs + 2)
    if any(k not in row for k in (
        "measurement_device", "measured_ci95_us", "parity_status", "speedup_valid",
        "rtol", "atol", "max_abs_diff", "max_rel_diff", "max_norm_violation",
    )):
        raise ValueError("Incomplete AutoOpt worker evidence")
    baseline = strict_float(row.get("ref_median_us"), "ref_median_us", exclusive_min=0.0)
    speedup = strict_float(row.get("speedup_vs_ref_x"), "speedup_vs_ref_x", exclusive_min=0.0)
    measured = strict_float(row.get("measured_us"), "measured_us", exclusive_min=0.0)
    _confidence(row, measured)
    if not math.isclose(baseline / measured, speedup, rel_tol=1e-12):
        raise ValueError("Worker speedup conflicts with measured_us")


def check_parity_evidence(state: Mapping[str, Any], rows: Iterable[Mapping[str, Any]]) -> None:
    """Apply the same session limits before observation and on ledger replay."""
    from proofline.compiler.forge.refinement import benchmark_blocked

    limits = None
    metrics = ("rtol", "atol", "max_rel_diff", "max_norm_violation", "parity", "worker_protocol")
    for row in rows:
        _check_worker_header(state, row)
        if row["parity_passed"] and benchmark_blocked(row):
            raise ValueError("Passed trial conflicts with failed parity evidence")
        diagnostic = row.get("diagnostic_tolerances")
        if "diagnostic_tolerances" in row and (
            not isinstance(diagnostic, Mapping) or diagnostic.keys() != {"rtol", "atol"}
        ):
            raise ValueError("Malformed error_report tolerances in measurement ledger")
        paired = row.get("paired_tolerances")
        if (
            row["parity_passed"] and row.get("evidence_kind") == "paired_report"
            and (not isinstance(paired, Mapping) or paired.keys() != {"rtol", "atol"})
        ):
            raise ValueError("Missing paired report tolerances; remeasure in a new session")
        if not paired and not diagnostic and row.get("max_abs_diff") is None and not any(k in row for k in metrics):
            continue
        if limits is None:
            limits = worker_defaults(state)
        for source in (row, row.get("parity"), paired, diagnostic):
            if not isinstance(source, Mapping):
                continue
            tolerances = {}
            for name in ("rtol", "atol"):
                ceiling = strict_float(limits.get(name), name, min_val=0.0)
                value = strict_float(source.get(name, row.get(name, ceiling)), name, min_val=0.0)
                if value > ceiling:
                    raise ValueError(f"Worker {name} exceeds the pinned tolerance")
                tolerances[name] = value
            if row["parity_passed"]:
                _check_errors(source, **tolerances)


def _worker_evidence(
    row: Mapping[str, Any], query: TuningQuery, key: tuning.TrialKey, measured: float, passed: bool,
) -> dict[str, Any]:
    """Validate supplied evidence independently of the worker's pass assertion."""
    from proofline.compiler.forge.refinement import (
        benchmark_blocked,
        diagnostic_failure,
    )
    from proofline.hardware.formats import _dtype_key

    details = {k: row[k] for k in _WORKER_FIELDS if k in row}
    expected = {**query.identity, **key_fields(key)}
    for source in (row, row.get("bench_report"), row.get("error_report")):
        if not isinstance(source, Mapping):
            continue
        for name, value in expected.items():
            if name in source and source[name] != value:
                raise ValueError(f"Observation {name} conflicts with the pinned operator")
        if source is not row and "trial_key" in source and key_fields(_key(source)) != key_fields(key):
            raise ValueError("Conflicting trial_key in attached evidence")

    if passed and benchmark_blocked(row):
        raise ValueError("parity_passed conflicts with unchecked or failed worker evidence")
    for name in ("rtol", "atol", "max_rel_diff"):
        if name in row:
            strict_float(row[name], name, min_val=0.0)

    device = query.target.gpu
    expected_device = "cpu" if device.vendor == "cpu" else device.name
    if any(k in row for k in ("measurement_device", "measurement_device_name", "measurement_dtype")):
        from proofline.experiments.measurement.device import _gpu_devices_match

        backend = str(row.get("measurement_device")).split(":")[0]
        if (backend != ("cpu" if device.vendor == "cpu" else "cuda")
                or not _gpu_devices_match(expected_device, row.get("measurement_device_name"))
                or not row.get("measurement_dtype")
                or _dtype_key(row["measurement_dtype"]) != _dtype_key(query.dtype)):
            raise ValueError("Worker measurement device or dtype conflicts with the pinned operator")

    diagnostic = row.get("error_report")
    if passed and isinstance(diagnostic, Mapping) and diagnostic_failure(diagnostic) is None:
        pinned = _diagnostic_tolerances(diagnostic, query.dtype)
        if pinned is not None:
            details["diagnostic_tolerances"] = pinned

    report = row.get("bench_report")
    if passed and isinstance(report, Mapping):
        from proofline.experiments.measurement.validation import validate_bench_report

        ok, tier, reason = validate_bench_report(
            dict(report), expected_device=expected_device, expected_dtype=query.dtype
        )
        if not ok or tier != "MEASURED":
            raise ValueError(f"Unverified or contradictory bench_report: {reason}")
        if benchmark_blocked(report):
            raise ValueError("bench_report conflicts with pure operator parity")
        if "trial_key" not in report:
            raise ValueError("bench_report must carry the proposal trial_key")
        if report["label_candidate"] != f"{key.candidate_id}@{key.revision}":
            raise ValueError("bench_report candidate label conflicts with the trial revision")
        if report["candidate_us"]["median_us_raw"] != measured:
            raise ValueError("bench_report candidate median conflicts with measured_us")
        details["paired_tolerances"] = {k: report["parity"][k] for k in ("rtol", "atol")}
    return details


def _confidence(row: Mapping[str, Any], measured: float) -> tuple[float, dict[str, Any]]:
    """Reduce asymmetric median bounds conservatively, retaining the actual interval."""
    supplied = row.get("ci_half_width_us")
    width = strict_float(supplied, "ci_half_width_us", min_val=0.0) if supplied is not None else None
    if "measured_ci95_us" not in row:
        return width or 0.0, {}
    raw = row["measured_ci95_us"]
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("measured_ci95_us requires two endpoints")
    lo, hi = (strict_float(x, "measured_ci95_us", min_val=0.0) for x in raw)
    if not lo <= measured <= hi:
        raise ValueError("measured_ci95_us must bracket measured_us")
    conservative = max(measured - lo, hi - measured)
    if width is not None and not math.isclose(width, conservative, rel_tol=1e-12):
        raise ValueError("ci_half_width_us conflicts with measured_ci95_us")
    return conservative, {"measured_ci95_us": [lo, hi]}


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
    details: dict[str, Any]

    @classmethod
    def read(
        cls,
        row: Mapping[str, Any],
        *,
        query: TuningQuery,
        heldout_names: frozenset[str] = frozenset(),
    ) -> Measurement:
        if not isinstance(row, Mapping):
            raise TypeError("Expected a mapping per observation")
        key: tuning.TrialKey = _key(row)
        measured: float = strict_float(
            row.get("measured_us"), "measured_us", min_val=0.0, exclusive_min=True
        )
        passed: bool = strict_bool(row.get("parity_passed"), "parity_passed")
        diff: Any = row.get("max_abs_diff")
        if diff is not None:
            diff = strict_float(diff, "max_abs_diff", min_val=0.0)
        details = _worker_evidence(row, query, key, measured, passed)
        report = row.get("bench_report")
        if passed and isinstance(report, Mapping):
            # The paired report's speedup ratio and delta intervals are not
            # intervals on candidate latency. Use the replayed samples instead.
            from proofline.compiler.tuning.worker import _bootstrap_ci95

            interval = _bootstrap_ci95(report["raw_samples_us"]["candidate"])
            if "measured_ci95_us" not in row:
                if "worker_protocol" in row:
                    raise ValueError("Incomplete AutoOpt worker evidence")
                row = {**row, "measured_ci95_us": interval}
        else:
            interval = None
        ci_half_width, bounds = _confidence(row, measured)
        if interval is not None and bounds["measured_ci95_us"] != interval:
            raise ValueError("measured_ci95_us conflicts with bench_report samples")
        details.update(bounds)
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
                if heldout.setdefault(k, v) != v:
                    raise ValueError(f"Conflicting held-out timing for {k!r}")
            else:
                inst[k] = v
        evidence: dict[str, Any] = {}
        for name in (
            "ptx_source",
            "ptxas_log",
            "sass_dump",
            "ncu_csv",
            "error_report",
            "bench_report",
        ):
            field: Any = row.get(name)
            if field is None:
                continue
            if name in ("error_report", "bench_report"):
                if not isinstance(field, Mapping):
                    raise ValueError(f"{name} must be a mapping")
                field = dict(field)
            elif not isinstance(field, str):
                raise ValueError(f"{name} must be a string")
            evidence[name] = field
        return cls(key, measured, passed, diff, evidence, inst, ci_half_width, heldout, details)

    @property
    def kind(self) -> str:
        if "bench_report" in self.evidence:
            return "paired_report"
        if "parity_checks" in self.details:
            return "worker_checks"
        return "worker_assertion"

    def identity(self) -> str:
        return _digest((
            key_fields(self.key), self.measured_us, self.parity_passed, self.max_abs_diff,
            self.evidence, self.instance_us, self.ci_half_width_us, self.heldout_us, self.details,
        ))


class _Catalog:
    """Bind the identity of emitted code and configuration, independently of timing estimates."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.session_id: str = state["session_id"]
        # Legacy worker keys are durable. A semantic trial additionally binds
        # the region and its two IR revisions, even for equal kernel shapes.
        domain: tuple[Any, ...] = (
            state.get("trial_spec", state["spec"]),
            state.get("gpu_dict", state["gpu"]),
            state["dtype"],
        )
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
                float(row["measured_us"]),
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
            observations,
            float(state.get("max_rel_noise", 0.10)),
        )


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
