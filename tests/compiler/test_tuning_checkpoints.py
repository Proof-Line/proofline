"""Only replayable trials can determine a winner, route or calibration."""

from __future__ import annotations

import json
import pickle
import runpy
from pathlib import Path

import pytest

import proofline as pl


def _study(path: Path, machine: str = "cpu_avx512") -> pl.OperatorOptSession:
    return pl.OperatorOptSession.create(
        path,
        {
            "mode": "einsum",
            "equation": "ab,bc->ac",
            "dim_sizes": {"a": 3, "b": 5, "c": 7},
        },
        machine,
        dtype="fp32",
        max_rel_noise=0,
    )


def _measure(session: pl.OperatorOptSession, trial: dict) -> dict:
    worker = session.state_path.with_name("worker.py")
    worker.write_text(session.worker_source(), encoding="utf-8")
    measure = runpy.run_path(str(worker))[trial["worker_entry"]]
    return measure(trial["trial_key"], seed=0, warmup=1, iters=3)


@pytest.mark.parametrize(
    "missing",
    [
        "worker_protocol",
        "worker_revision",
        "evidence_version",
        "parity_contract",
        "claim",
    ],
)
def test_retirement_removes_all_decisions_until_remeasurement(
    tmp_path: Path, missing: str
):
    path = tmp_path / "session.json"
    with pl.use_config({"defaults": {"autoopt": {"atol": 0, "rtol": 0}}}):
        session = _study(path)
    trial = session.next_batch(1)[0]
    row = _measure(session, trial)
    assert session.observe([row])["receipts"][0]["promoted"]
    assert session.export_dispatch_table()["routes"]["default"]
    old = json.loads(path.read_text())
    if missing == "claim":
        del old["trials"][0]["claim"]
    else:
        del old[missing]
    # Neither the old worker nor old source may become a fresh issued program.
    old["bench_harness_code"] = "raise RuntimeError('retired harness')"
    old["candidates"][trial["candidate_id"]]["code"] = (
        "raise RuntimeError('retired code')"
    )
    path.write_text(json.dumps(old))
    before = path.read_bytes()

    resumed = pl.OperatorOptSession.load(path)
    status = resumed.status()
    assert status["stop_status"] == "REISSUE_REQUIRED"
    assert status["quarantined_trials"] == 1 and status["n_trials"] == 0
    assert status["best_candidate_id"] is None and not status["winning_code_available"]
    assert not status["calibration"]["ratios"]
    assert not status["pareto_frontier"]["merge_pairs"]
    dispatch = resumed.export_dispatch_table()
    assert not dispatch["routes"] and dispatch["fallback"] is None
    with pytest.raises(ValueError, match="No .*winning candidate"):
        resumed.export_winner(tmp_path / "stale.py")
    with pytest.raises(ValueError, match="quarantined"):
        resumed.worker_source()
    with pytest.raises(ValueError, match="quarantined"):
        resumed.observe([row])
    assert path.read_bytes() == before

    with pl.use_config({"defaults": {"autoopt": {"atol": 0.2, "rtol": 0.3}}}):
        fresh = resumed.next_batch(1)[0]
    assert fresh["trial_key"]["session_id"] != trial["trial_key"]["session_id"]
    assert fresh["trial_key"]["candidate_id"] == trial["candidate_id"]
    if missing != "parity_contract":
        assert fresh["parity_contract"] == {"atol": 0, "rtol": 0}
    current = pl.OperatorOptSession.load(path)
    assert current.state["quarantine"] == old
    assert (
        current.status()["n_trials"] == 0
        and current.status()["quarantined_trials"] == 1
    )
    with pytest.raises(ValueError, match="issued program"):
        current.observe([row])
    script = tmp_path / "worker.py"
    script.write_text(current.worker_source())
    assert "retired code" not in script.read_text()
    measure = runpy.run_path(str(script))[fresh["worker_entry"]]
    measured = measure(fresh["trial_key"], seed=0, warmup=1, iters=3)
    assert measured["parity_passed"]
    assert current.observe([measured])["receipts"][0]["promoted"]
    winner = pl.OperatorOptSession.load(path).export_winner(tmp_path / "new.py")
    assert winner["entry_point"] == fresh["config"]["entry_point"]
    assert Path(winner["path"]).read_text() == fresh["code"]


@pytest.mark.parametrize("version", [1, 2])
def test_historical_reports_without_worker_binding_require_new_evidence(
    tmp_path: Path, version: int
):
    path = tmp_path / "session.json"
    session = _study(path, "h100")
    trial = session.next_batch(1)[0]
    assert trial["worker_entry"] is None
    result = session.record_trial(
        trial["candidate_id"], 1, parity_passed=True, instance_us={"short": 2}
    )
    assert result["promoted"] and session.export_dispatch_table()["routes"]["short"]
    assert result["measurement_domain"] == {"kind": "reported"}
    assert not result["deployment_authorized"]
    old = json.loads(path.read_text())
    old["evidence_version"] = version
    del old["worker_revision"]
    if version == 1:
        del old["trials"][0]["claim"]
    path.write_text(json.dumps(old))
    resumed = pl.OperatorOptSession.load(path)
    assert resumed.status()["stop_status"] == "REISSUE_REQUIRED"
    assert resumed.state["quarantine"] == old
    assert not resumed.export_dispatch_table()["routes"]


def test_cached_decisions_cannot_overrule_the_native_ledger(tmp_path: Path):
    path = tmp_path / "session.json"
    # Instance timings are a manual research domain, not issued CPU samples.
    session = _study(path, "h100")
    a, b = session.next_batch(2)
    assert a["worker_entry"] is b["worker_entry"] is None
    session.observe(
        [
            {
                "trial_key": a["trial_key"],
                "measured_us": 4,
                "parity_passed": True,
                "instance_us": {"short": 4},
            },
            {
                "trial_key": b["trial_key"],
                "measured_us": 1,
                "parity_passed": False,
                "instance_us": {"short": 1},
            },
        ]
    )
    correct = session.status()
    dispatch = session.export_dispatch_table()
    assert dispatch["routes"]["short"]["candidate_id"] == a["candidate_id"]
    saved = json.loads(path.read_text())
    # Edit only denormalized projections, not the trials.
    saved.update(
        round=0,
        stop_status="REISSUE_REQUIRED",
        best_candidate_id=b["candidate_id"],
        best_measured_us=1,
        calibration={"ratios": [999]},
        measurement_domain={"kind": "unearned"},
    )
    saved["trials"][1]["promoted"] = True
    saved["candidates"][a["candidate_id"]]["status"] = "pending"
    saved["candidates"][a["candidate_id"]]["measured_us"] = 0.01
    saved["pareto_frontier"]["per_instance"]["short"] = {
        "candidate_id": b["candidate_id"],
        "best_us": 1,
    }
    path.write_text(json.dumps(saved))
    before = path.read_bytes()
    loaded = pl.OperatorOptSession.load(path)
    assert loaded.status() == correct
    assert not loaded.state["trials"][1]["promoted"]
    assert loaded.export_dispatch_table() == dispatch
    assert loaded.next_batch(2, explore_neighbors=False) == []
    assert path.read_bytes() == before
    loaded.state["best_candidate_id"] = b["candidate_id"]
    restored = pickle.loads(pickle.dumps(loaded))
    assert restored.status() == correct
    winner = loaded.export_winner(tmp_path / "best.py")
    assert winner["candidate_id"] == a["candidate_id"] and winner["measured_us"] == 4


def test_changed_measured_implementation_cannot_be_exported(tmp_path: Path):
    path = tmp_path / "session.json"
    session = _study(path)
    trial = session.next_batch(1)[0]
    assert session.observe([_measure(session, trial)])["accepted"] == 1
    session.state["candidates"][trial["candidate_id"]]["code"] = "# not measured"
    out = tmp_path / "best.py"
    with pytest.raises(ValueError, match="stale"):
        session.export_winner(out)
    assert not out.exists()
    path.write_text(json.dumps(session.state))
    with pytest.raises(ValueError, match="stale"):
        pl.OperatorOptSession.load(path)


def test_diagnostic_veto_is_replayed_from_the_original_claim(tmp_path: Path):
    path = tmp_path / "session.json"
    # PTX diagnostics require a GPU profile. These are reported samples, not GPU timings.
    session = _study(path, "h100")
    a, b = session.next_batch(2)
    report = {"summary": {"primary_root_cause": "TF32_MANTISSA_TRUNCATION"}}
    rows = [
        {
            "trial_key": a["trial_key"],
            "measured_us": 2,
            "parity_passed": True,
            "error_report": report,
        },
        {
            "trial_key": b["trial_key"],
            "measured_us": 1,
            "parity_passed": True,
            "ptx_source": "this is not a kernel",
        },
    ]
    assert session.observe(rows)["accepted"] == 2
    restored = pl.OperatorOptSession.load(path)
    assert restored.observe(rows)["accepted"] == 0
    assert restored.export_dispatch_table()["fallback"] is None
    assert not restored.status()["calibration"]["ratios"]
    assert restored.state["trials"][0]["claim"]["parity_passed"]
    assert not restored.state["trials"][0]["parity_passed"]
    assert restored.state["trials"][1]["ptx_blocked"]

    original = path.read_bytes()
    for i, name, value in (
        (0, "parity_passed", True),
        (1, "ptx_blocked", False),
        (1, "measured_us", 0.5),
        (1, "error_report", {"passed": False}),
    ):
        edited = json.loads(original)
        edited["trials"][i][name] = value
        path.write_text(json.dumps(edited))
        with pytest.raises(ValueError, match="conflicts"):
            pl.OperatorOptSession.load(path)


def test_replay_is_atomic_for_out_of_order_or_duplicate_trials(tmp_path: Path):
    path = tmp_path / "session.json"
    session = _study(path)
    session.observe([_measure(session, trial) for trial in session.next_batch(2)])
    saved = path.read_bytes()
    a, b = session.state["trials"]
    for invalid in ([b, a], [a, a]):
        session.state["trials"] = invalid
        invalid[0]["promoted"] = "unreviewed"
        for action in (session.save, session.export_dispatch_table, session.status):
            with pytest.raises(ValueError, match="order or duplicate"):
                action()
            assert invalid[0]["promoted"] == "unreviewed"
            assert path.read_bytes() == saved


def test_reload_replays_raw_worker_checks_not_just_ids(tmp_path: Path):
    path = tmp_path / "session.json"
    session = _study(path)
    trial = session.next_batch(1)[0]
    worker = tmp_path / "worker.py"
    worker.write_text(session.worker_source())
    row = runpy.run_path(str(worker))["benchmark_trial"](
        trial["trial_key"], seed=8, warmup=2, iters=3
    )
    assert session.observe([row])["accepted"] == 1
    saved = json.loads(path.read_text())
    trial = saved["trials"][0]
    execution = trial.pop("execution")
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Missing execution record"):
        pl.OperatorOptSession.load(path)
    trial["execution"] = execution
    saved["trials"][0]["execution"]["window"]["checks"] -= 1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Incomplete parity window"):
        pl.OperatorOptSession.load(path)


@pytest.mark.parametrize("field", ["worker_protocol", "evidence_version"])
def test_unknown_newer_protocol_is_not_downgraded(tmp_path: Path, field: str):
    path = tmp_path / "session.json"
    _study(path)
    saved = json.loads(path.read_text())
    saved[field] += 1
    path.write_text(json.dumps(saved))
    before = path.read_bytes()
    with pytest.raises(ValueError, match=field):
        pl.OperatorOptSession.load(path)
    assert path.read_bytes() == before
