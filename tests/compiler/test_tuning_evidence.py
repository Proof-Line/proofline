"""Worker claims cannot silently discard contradicting evidence."""

from __future__ import annotations

from pathlib import Path

import pytest

import proofline as pl


def _session(tmp_path: Path) -> pl.OperatorOptSession:
    return pl.OperatorOptSession.create(
        tmp_path / "study.json",
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        dtype="bf16",
        max_rounds=3,
    )


def test_session_pins_comparison_settings_before_issuing_trials(tmp_path: Path) -> None:
    with pl.use_config({"defaults": {"autoopt": {"rtol": 0, "atol": 0.001}}}):
        session = _session(tmp_path)
        trial = session.next_batch(1)[0]
    assert trial["parity_contract"] == {"atol": 0.001, "rtol": 0}
    row = {"trial_key": trial["trial_key"], "measured_us": 1, "parity_passed": True}
    saved = session.state_path.read_bytes()
    with pl.use_config({"defaults": {"autoopt": {"rtol": 0.1, "atol": 1}}}):
        session = pl.OperatorOptSession.load(session.state_path)
        assert session.next_batch(1)[0]["trial_key"] == row["trial_key"]
        with pytest.raises(ValueError, match="absolute tolerance"):
            session.observe([{**row, "max_abs_diff": 0.01}])
        with pytest.raises(ValueError, match="rtol"):
            session.observe([{**row, "bench_report": {"parity": {"rtol": 0.01}}}])
        with pytest.raises(ValueError, match="atol"):
            session.record_trial(
                trial["candidate_id"],
                1,
                parity_passed=True,
                error_report={"passed": True, "tolerances": {"atol": 1}},
            )
        assert session.state_path.read_bytes() == saved

    session.state["parity_contract"]["atol"] = 0.002
    with pytest.raises(ValueError, match="stale"):
        session.observe([row])
    assert session.state_path.read_bytes() == saved


@pytest.mark.parametrize(
    "extra",
    [
        {"parity": {"passed": False}},
        {"n_fail_finite": 1},
        {"measured_ci95_us": [0.1, 3.0], "ci_half_width_us": 0},
        {"worker_protocol": "unknown"},
    ],
)
def test_unrecognized_or_ambiguous_reports_reject_the_entire_batch(
    tmp_path: Path, extra
) -> None:
    session = _session(tmp_path)
    a, b = session.next_batch(2)
    good = {"trial_key": a["trial_key"], "measured_us": 12, "parity_passed": True}
    saved = session.state_path.read_bytes()
    with pytest.raises(ValueError):
        session.observe([good, {**good, "trial_key": b["trial_key"], **extra}])
    assert session.state_path.read_bytes() == saved
    assert session.status()["n_trials"] == 0
    assert session.observe([good])["accepted"] == 1


def test_locator_witnesses_and_bench_subchecks_have_authority(tmp_path: Path) -> None:
    import copy
    import torch

    # These are genuine CPU diagnostics, not evidence of a GPU timing.
    model = torch.nn.Identity()
    inputs = torch.ones(4)
    diagnosis = pl.locate_operator_error(
        model, model, inputs, dtype="fp32", backend="cpu"
    )
    paired = pl.benchmark_pair(
        model, model, inputs, dtype="fp32", backend="cpu", warmup=1, iters=3
    )
    assert diagnosis["passed"] and paired["parity_passed"]
    passing = pl.forge_iterate(
        10,
        "h100",
        measured_us=11,
        current_launch_mode="cuda_graph_capture",
        error_report=diagnosis,
        bench_report=paired,
    )
    assert passing["verdict"] == "STOP_NEAR_MODEL_FLOOR"

    incorrect = copy.deepcopy(diagnosis)
    incorrect["output_leaf_witnesses"][0]["n_fail_finite"] = 1
    alias = copy.deepcopy(paired)
    alias["parity"]["timing_output_parity"]["output_storage_alias_consistent"] = False
    for evidence in (
        {"error_report": incorrect},
        {"bench_report": alias},
        {
            "error_report": {
                "passed": True,
                "summary": {
                    "primary_root_cause": "NONE_PASSED",
                    "vs_same_dtype": {"passed": False},
                },
            }
        },
        {"bench_report": {"parity_passed": True, "parity": {"checked": False}}},
        {"ptx_source": "not a PTX entry"},
    ):
        session = _session(tmp_path)
        trial = session.next_batch(1)[0]
        row = {
            "trial_key": trial["trial_key"],
            "parity_passed": True,
            "measured_us": 1,
            "instance_us": {"small": 1},
            **evidence,
        }
        receipt = session.observe([row])["receipts"][0]
        assert not receipt["promoted"]
        resumed = pl.OperatorOptSession.load(session.state_path)
        assert resumed.observe([row])["accepted"] == 0
        assert not resumed.state["best_candidate_id"]
        assert not resumed.state["calibration"]["ratios"]
        assert not resumed.state["pareto_frontier"]["pareto_ids"]
        dispatch = resumed.export_dispatch_table()
        assert not dispatch["routes"] and dispatch["fallback"] is None
        out = tmp_path / "winner.py"
        with pytest.raises(ValueError, match="No .*winning candidate"):
            resumed.export_winner(out)
        assert not out.exists()
