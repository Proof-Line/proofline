"""Binding between a planned serving workload and an independently logged run."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from proofline._utils import strict_int

CONTEXT_LABELS = ("engine", "engine_version", "weights_revision", "window_id")
CONTEXT_COUNTS = ("concurrency", "expected_requests")
PREDICTION_KEYS = (
    "model",
    "device",
    "world_size",
    "quant_label",
    "semantic_kind",
    "semantic_revision",
    "binding_revision",
    "constraint_revision",
    "system_revision",
    "traffic_revision",
    "deployment_revision",
)


def revision(scope: str, payload: object) -> str:
    data = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return f"{scope}-v1:" + hashlib.sha256(data.encode()).hexdigest()


def run_context(
    value: Mapping[str, Any] | None, arrival_qps: float | None
) -> dict[str, Any]:
    if value is None:
        return {}
    if arrival_qps is None:
        raise ValueError("serving_context requires an explicit arrival_qps")
    if not isinstance(value, Mapping) or set(value) != set(
        CONTEXT_LABELS + CONTEXT_COUNTS
    ):
        raise ValueError(
            f"serving_context requires exactly {CONTEXT_LABELS + CONTEXT_COUNTS}"
        )
    result: dict[str, Any] = {}
    for key in CONTEXT_LABELS:
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"serving_context.{key} must be a nonempty string")
        result[key] = value[key].strip()
    for key in CONTEXT_COUNTS:
        result[key] = strict_int(value[key], f"serving_context.{key}", min_val=1)
    return result


def expected_identity(report: Mapping[str, Any]) -> dict[str, Any]:
    """Flat keys usable in a JSON run header or repeated on CSV/JSONL records."""
    selected = report["selected"]
    identity = {k: report.get(k) for k in PREDICTION_KEYS}
    identity.update(report["serving_context"])
    identity.update(
        arrival_qps=report["workload"]["arrival_qps"],
        prefix_router=report["workload"]["prefix_router"],
        chunked_prefill=report["workload"]["chunked_prefill"],
        mode=selected["mode"],
    )
    if selected["feasible"]:
        for phase in ("prefill", "decode"):
            layout = selected.get(phase + "_layout", selected)
            identity[phase + "_tp"] = layout["tp"]
            identity[phase + "_ep"] = layout["ep"]
            identity[phase + "_replicas"] = selected.get(
                phase + "_replicas", selected.get("replicas")
            )
        identity["batch_per_replica"] = selected.get(
            "decode_batch_per_replica", selected.get("batch_per_replica")
        )
    return identity


def prediction_revision(report: Mapping[str, Any]) -> str:
    # Preserve the scored estimates as well as their input identity. This
    # detects accidental edits, not a producer intentionally forging a report.
    return revision(
        "cluster-prediction",
        {k: v for k, v in report.items() if k != "prediction_revision"},
    )


# P99 coverage policy, not a confidence or independence guarantee.
MIN_REQUESTS = 100
_COUNTS = (
    *CONTEXT_COUNTS,
    "world_size",
    "batch_per_replica",
    "prefill_tp",
    "prefill_ep",
    "prefill_replicas",
    "decode_tp",
    "decode_ep",
    "decode_replicas",
)
_FIELDS = frozenset(
    (
        *PREDICTION_KEYS,
        *CONTEXT_LABELS,
        *_COUNTS,
        "mode",
        "prefix_router",
        "chunked_prefill",
        "arrival_qps",
        "evidence_kind",
    )
)


def _value(key: str, raw: Any) -> str | int | bool | float | None:
    # CSV carries the same fields as strings. Don't let True equal 1.
    if isinstance(raw, str):
        raw = raw.strip()
    if key in _COUNTS:
        if isinstance(raw, str) and raw.isdecimal() and len(raw) < 32:
            raw = int(raw)
        return raw if type(raw) is int and raw > 0 else None
    if key == "arrival_qps":
        if type(raw) not in (int, float, str):
            return None
        try:
            rate = float(raw)
        except (ValueError, OverflowError):
            return None
        return rate if math.isfinite(rate) and rate > 0 else None
    if key == "chunked_prefill":
        if isinstance(raw, str):
            return {"true": True, "false": False}.get(raw.lower())
        return raw if isinstance(raw, bool) else None
    return raw if isinstance(raw, str) and raw else None


def observed_identity(
    header: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Only log-supplied fields. Neither forecasts nor other rows fill missing labels."""
    conflicts: set[str] = set()
    missing: set[str] = set()

    def labels(entry: Mapping[str, Any]) -> dict[str, Any]:
        nested = entry.get("identity", {})
        if not isinstance(nested, Mapping):
            raise ValueError("telemetry identity must be an object")
        result: dict[str, Any] = {}
        for record in (entry, nested):
            if str(record.get("provenance", "")).lower() in {
                "synthetic",
                "estimated",
                "model_only",
            } or str(record.get("synthetic", "")).lower() in {"true", "1"}:
                conflicts.add("evidence_kind")
            for key in _FIELDS:
                if key not in record:
                    continue
                val = _value(key, record[key])
                if val is None or (key in result and val != result[key]):
                    conflicts.add(key)
                result[key] = val
        return result

    common = labels(header)
    seen = common.copy()
    ids: set[str] = set()
    for row in rows:
        own = labels(row)
        for key, value in own.items():
            if key in seen and seen[key] != value:
                conflicts.add(key)
            seen[key] = value
        missing.update(k for k in _FIELDS if k not in common and k not in own)
        request = row.get("request_id")
        if type(request) in (str, int) and str(request).strip():
            ids.add(str(request).strip())
    missing.update(k for k in _FIELDS if k not in seen)
    excluded = conflicts | missing
    return {
        "observed_identity": {k: v for k, v in seen.items() if k not in excluded},
        "identity_conflicts": sorted(conflicts),
        "identity_missing": sorted(missing),
        "unique_request_ids": len(ids),
    }


def check_window(
    prediction: Mapping[str, Any] | None, log: Mapping[str, Any]
) -> dict[str, Any]:
    """Fail closed on incomplete, mixed, synthetic or unbound request windows."""
    actual = log["observed_identity"]
    conflicts = set(log["identity_conflicts"])
    missing = set(log["identity_missing"])
    expected = (prediction or {}).get("serving_identity")
    if (
        not prediction
        or prediction.get("kind") != "cluster_inference"
        or not isinstance(expected, Mapping)
    ):
        missing.add("prediction_identity")
    else:
        if prediction.get("prediction_revision") != prediction_revision(prediction):
            conflicts.add("prediction_revision")
        elif expected != expected_identity(prediction):
            conflicts.add("serving_identity")
        if not prediction.get("selected", {}).get("feasible"):
            missing.add("feasible_placement")
        if not all(
            prediction["selected"].get(k) is not None
            for k in ("TTFT_p99_ms", "TPOT_p99_ms")
        ):
            missing.add("latency_prediction")
        for key in _FIELDS - {"evidence_kind"}:
            if expected.get(key) is None:
                missing.add("expected." + key)
            elif key in actual and actual[key] != expected[key]:
                conflicts.add(key)
    binding = "mismatched" if conflicts else "incomplete" if missing else "matched"
    n = log["num_requests"]
    expected_n = (
        expected.get("expected_requests") if isinstance(expected, Mapping) else None
    )
    covered = (
        n >= MIN_REQUESTS
        and n == expected_n == log["n_paired"] == log["unique_request_ids"]
    )
    declared = actual.get("evidence_kind") == "observed"
    return {
        "identity_status": binding,
        "conflicts": sorted(conflicts),
        "missing": sorted(missing),
        "min_requests": MIN_REQUESTS,
        "expected_requests": expected_n,
        "coverage_complete": covered,
        "declared_observed": declared,
        "eligible": binding == "matched" and covered and declared,
    }
