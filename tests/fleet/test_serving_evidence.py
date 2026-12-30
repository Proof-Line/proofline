"""Synthetic log fixtures test binding, not production performance."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.fleet.cluster_scale import format_cluster_report

Record = dict[str, Any]


@pytest.fixture
def prediction() -> Record:
    return pl.Engine("h100").cluster(
        "llama3-8b",
        world_size=8,
        mode="colocated",
        arrival_qps=2,
        serving_context={
            "engine": "test",
            "engine_version": "1.1",
            "weights_revision": "test-weights-123",
            "concurrency": 8,
            "expected_requests": 100,
            "window_id": "trial-1",
        },
    )


@pytest.fixture
def log(prediction: Record) -> Record:
    selected = prediction["selected"]
    # Exercise the caller-attested path with a synthetic fixture.
    return {
        "identity": {**prediction["serving_identity"], "evidence_kind": "observed"},
        "requests": [
            {
                "request_id": i,
                "ttft_ms": selected["TTFT_p99_ms"],
                "tpot_ms": selected["TPOT_p99_ms"],
            }
            for i in range(100)
        ],
    }


def check(prediction: Record, source: Any) -> Record:
    return pl.reconcile_cluster_evidence(
        prediction, serving_log=source, tolerance_pct=10
    )


def unverified(report: Record) -> None:
    assert report["overall_status"] == "UNVERIFIED"
    assert all(c["status"] == "UNVERIFIED" for c in report["checks"])
    assert report["suggested_calibration_scale"] is None
    assert not report["serving_window"]["eligible"]
    assert "aligns" not in format_cluster_report(report)


def test_window_replays_across_transports(
    prediction: Record, log: Record, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    matched = check(prediction, log)
    assert matched["overall_status"] == "CONFIRMED"
    assert matched["suggested_calibration_scale"] == 1
    assert matched["serving_window"]["eligible"]
    assert (
        matched["parsed_evidence"]["serving_log"]["observed_identity"]
        == log["identity"]
    )
    assert "paired=100/100" in format_cluster_report(matched)
    rows = [{**log["identity"], **r} for r in log["requests"]]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    assert (
        matched
        == check(prediction, out.getvalue())
        == check(prediction, "\n".join(map(json.dumps, rows)))
    )
    for evidence in (log, {**log, "device": "wrong"}):
        p, f = tmp_path / "p.json", tmp_path / "log.json"
        p.write_text(json.dumps(prediction))
        f.write_text(json.dumps(evidence))
        main(
            [
                "cluster",
                "reconcile",
                "--prediction",
                str(p),
                "--serving-log",
                str(f),
                "--tolerance-pct",
                "10",
                "--json",
            ]
        )
        actual = json.loads(capsys.readouterr().out)
        opts = {"serving_log": evidence, "tolerance_pct": 10}
        assert actual == check(prediction, evidence)
        assert actual == pl.Engine("h100").cluster(
            prediction, action="reconcile", **opts
        )
        assert actual == dispatch(
            "proofline_cluster",
            {"prediction": prediction, "action": "reconcile", **opts},
        )


def test_every_identity_field_is_bound(prediction: Record, log: Record) -> None:
    for key, value in log["identity"].items():
        altered = (
            not value
            if isinstance(value, bool)
            else value + 1
            if isinstance(value, (int, float))
            else value + "-stale"
        )
        unverified(
            check(prediction, {**log, "identity": {**log["identity"], key: altered}})
        )
        unverified(
            check(
                prediction,
                {
                    **log,
                    "identity": {k: v for k, v in log["identity"].items() if k != key},
                },
            )
        )
    unverified(check(prediction, {**log, "model": "other"}))
    log["requests"][17]["world_size"] = 1
    result = check(prediction, log)
    assert result["serving_window"]["conflicts"] == ["world_size"]
    unverified(result)
    unverified(check(prediction, log["requests"]))


def test_drift_unplanned_runs_and_synthetic_sources(
    prediction: Record, log: Record
) -> None:
    changed = {
        **prediction,
        "selected": {**prediction["selected"], "TPOT_p99_ms": 0.01},
    }
    unverified(check(changed, log))
    bare = pl.Engine("h100").cluster(
        "llama3-8b", world_size=8, mode="colocated", arrival_qps=2
    )
    unverified(check(bare, log))
    unverified(check(prediction, {**log, "provenance": "SYNTHETIC"}))
    log["identity"]["evidence_kind"] = "synthetic"
    unverified(check(prediction, log))


def test_partial_or_invalid_evidence_is_not_a_paired_window(
    prediction: Record, log: Record
) -> None:
    rows = log["requests"]
    for invalid in (
        {"tpot_ms": True},
        {"ttft_ms": float("nan")},
        {"ttft_ms": -1},
        {"TPOT_ms": 21},
        {"request_id": 7},
    ):
        unverified(
            check(prediction, {**log, "requests": [{**rows[0], **invalid}, *rows[1:]]})
        )
    for small in (rows[:99], rows + rows, [], [{}], [{"ttft_ms": 1}, {"tpot_ms": 2}]):
        unverified(check(prediction, {**log, "requests": small}))
    for r in rows[1:]:
        r.pop("ttft_ms")
    rows[0].pop("tpot_ms")
    result = check(prediction, log)
    unverified(result)
    stats = result["parsed_evidence"]["serving_log"]
    assert (stats["n_valid_ttft"], stats["n_valid_tpot"], stats["n_paired"]) == (
        1,
        99,
        0,
    )
    assert stats["paired_coverage"] == 0
    assert all(c["numeric_status"] == "CONFIRMED" for c in result["checks"])
    with pytest.raises(ValueError, match="row"):
        check(prediction, {**log, "requests": [*rows, None]})


@pytest.mark.parametrize(("scale", "status"), [(1.15, "WARN"), (2, "REFUTED")])
def test_mismatch_has_no_alignment_or_permission_to_calibrate(
    prediction: Record, log: Record, scale: float, status: str
) -> None:
    for r in log["requests"]:
        r["ttft_ms"] *= scale
    result = check(prediction, log)
    assert result["overall_status"] == status
    assert result["suggested_calibration_scale"] is None
    assert "aligns" not in format_cluster_report(result)
    assert "agree" not in format_cluster_report(result)
    unverified(check(prediction, {**log, "world_size": 4}))
