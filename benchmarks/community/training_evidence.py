"""Training benchmark provenance. No device imports: offline checks use the saved run."""

from __future__ import annotations

import hashlib
import json
from typing import Any

Record = dict[str, Any]


def _digest(fields: Record) -> str:
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _conditions(report: Record) -> Record:
    env = dict(report["environment"])
    env.pop("started_utc", None)
    return {
        **{k: report[k] for k in ("version", "cpu", "seed", "rounds")},
        "environment": env,
    }


def run_id(report: Record) -> str:
    return _digest({**_conditions(report), "nonce": report["nonce"]})


def case_id(run: str, key: str, case: Record) -> str:
    # Exclude planning durations and mutable timing / parity fields.
    return _digest({
        "run": run,
        "model": key,
        "trees": {k: s["tree"] for k, s in case["sources"].items()},
        **{k: case[k] for k in ("identity", "aliases", "input_shape", "regional_budget_bytes")},
    })


def validate_resume(prior: Record, current: Record) -> None:
    try:
        run = run_id(prior)
        if (
            prior["run_id"] == run
            and _digest(_conditions(prior)) == _digest(_conditions(current))
            and all(
                case["case_id"] == case_id(run, key, case)
                for key, case in prior["cases"].items()
            )
        ):
            return
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    raise ValueError("Use a new --output for a different workload or environment, revision or unbound case")


def check_attachment(row: Record, case: Record, label: str) -> Record:
    if not case.get("case_id") or row.get("case_id") != case["case_id"] or row.get("route") != label:
        raise ValueError(f"Unbound or mismatched training evidence for {label}")
    return row


def validate_probes(report: Record, published: Record, data: Record) -> None:
    """The derivative check is GPU-only and uses a separate, fixed seed offset."""
    validate_resume(report, report)
    stories = report["cases"].get("stories")
    if report["cpu"] or not stories or published.get("case_id") != stories["case_id"]:
        raise ValueError("No matching published GPU Stories case")
    if case_id(report["run_id"], "stories", published) != stories["case_id"]:
        raise ValueError("Published Stories source or inputs changed")
    for label, row in data.items():
        check_attachment(row, stories, label)
        if label not in stories["aliases"] or row.get("seed") != report["seed"] + 100_000:
            raise ValueError(f"Mismatched derivative route or seed for {label}")
