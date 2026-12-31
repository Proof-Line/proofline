"""No legacy checkpoint can silently promote or route old worker observations."""

from __future__ import annotations

import json
import pickle
import runpy
from pathlib import Path

import pytest

import proofline as pl


def _study(path: Path) -> pl.OperatorOptSession:
    return pl.OperatorOptSession.create(
        path,
        {
            "mode": "einsum",
            "equation": "ab,bc->ac",
            "dim_sizes": {"a": 3, "b": 5, "c": 7},
        },
        "cpu_avx512",
        dtype="fp32",
        max_rel_noise=0,
    )


@pytest.mark.parametrize(
    "missing", ["worker_protocol", "evidence_version", "parity_contract"]
)
def test_retirement_removes_all_decisions_until_remeasurement(
    tmp_path: Path, missing: str
):
    path = tmp_path / "session.json"
    with pl.use_config({"defaults": {"autoopt": {"atol": 0, "rtol": 0}}}):
        session = _study(path)
    trial = session.next_batch(1)[0]
    row = {
        "trial_key": trial["trial_key"],
        "measured_us": 1,
        "parity_passed": True,
        "instance_us": {"short": 2},
    }
    assert session.observe([row])["receipts"][0]["promoted"]
    assert session.export_dispatch_table()["routes"]["short"]
    old = json.loads(path.read_text())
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
    with pytest.raises(ValueError, match="another tuning session"):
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


def test_cached_decisions_cannot_overrule_the_native_ledger(tmp_path: Path):
    path = tmp_path / "session.json"
    session = _study(path)
    a, b = session.next_batch(2)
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
    session.record_trial(trial["candidate_id"], 2, parity_passed=True)
    session.state["candidates"][trial["candidate_id"]]["code"] = "# not measured"
    out = tmp_path / "best.py"
    with pytest.raises(ValueError, match="stale"):
        session.export_winner(out)
    assert not out.exists()
    path.write_text(json.dumps(session.state))
    with pytest.raises(ValueError, match="stale"):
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
