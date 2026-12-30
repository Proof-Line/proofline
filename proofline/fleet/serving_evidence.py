"""Binding between a planned serving workload and an independently logged run."""

from __future__ import annotations

import hashlib
import json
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
