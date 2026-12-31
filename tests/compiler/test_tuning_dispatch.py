"""A worker can resume and retry a measured batch through the SDK, CLI or MCP."""

from __future__ import annotations

import io
import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline import OperatorOptSession
from proofline.commands.mcp.registry import dispatch
from proofline.commands.verbs.autoopt import _cmd_autoopt
from proofline.config import use_config


def _create(path: Path) -> OperatorOptSession:
    return OperatorOptSession.create(
        path,
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        max_rounds=2,
        target_efficiency=0.99,
    )


@pytest.mark.parametrize("reopen", [False, True])
def test_session_follows_its_open_path_not_cwd(tmp_path: Path, monkeypatch, reopen: bool) -> None:
    first, other = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    other.mkdir()
    monkeypatch.chdir(first)
    sibling = first / "run.json.tmp"
    sibling.write_bytes(b"not a session")
    session = _create(Path("run.json"))
    if reopen:
        link = first / "link.json"
        link.symlink_to("run.json")
        session = OperatorOptSession.load(link.name)
    assert session.state_path == first / "run.json"
    key = session.next_batch(1)[0]["trial_key"]
    row = {"trial_key": key, "measured_us": 50.0, "parity_passed": True}
    monkeypatch.chdir(other)
    for name in ("run.json", "link.json"):
        (other / name).write_bytes(b"untouched")
    assert session.observe([row])["accepted"] == 1
    assert session.observe([row])["accepted"] == 0
    assert OperatorOptSession.load(first / "run.json").status()["round"] == 1
    assert all(p.read_bytes() == b"untouched" for p in other.iterdir())
    assert sibling.read_bytes() == b"not a session"
    if reopen:
        assert link.is_symlink()


def test_session_replace_failure_leaves_both_snapshots_intact(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "run.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    before = path.read_bytes()

    def fail(src, dst):
        assert Path(src).parent == tmp_path and Path(dst) == path
        assert json.loads(Path(src).read_bytes())["round"] == 1
        raise OSError("replace failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="replace failed"):
            session.observe([{"trial_key": key, "measured_us": 50, "parity_passed": True}])
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before and session.status()["round"] == 0
    assert session.record_trial(key["candidate_id"], 50, parity_passed=True)["promoted"]


def test_record_requires_explicit_parity_in_all_transports(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    cid = next(iter(session.state["candidates"]))
    before = path.read_bytes()
    with pytest.raises(TypeError, match="parity_passed"):
        session.record_trial(cid, 1.0)  # type: ignore[call-arg]
    args = dict(action="record", candidate_id=cid, state_path=str(path), measured_us=1.0)
    for extra in ({}, {"parity_passed": 1}, {"parity_passed": "true"}):
        with pytest.raises(ValueError, match="parity_passed"):
            dispatch("proofline_autoopt", {**args, **extra})
    assert path.read_bytes() == before
    _cmd_autoopt(["record", "--state", str(path), "--candidate-id", cid,
                  "--measured-us", "1", "--parity-failed", "--json"])
    resumed = OperatorOptSession.load(path)
    assert resumed.status()["best_candidate_id"] is None
    assert resumed.export_dispatch_table()["fallback"] is None
    with pytest.raises(ValueError, match="No parity-verified"):
        resumed.export_winner(tmp_path / "unsafe.py")


def test_one_batch_survives_reload_across_transports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path: Path = tmp_path / "session.json"
    initial: OperatorOptSession = _create(path)
    _cmd_autoopt(["next", "--state", str(path), "--batch-size", "8", "--json"])
    trials: list[dict[str, Any]] = json.loads(capsys.readouterr().out)[
        "proposed_candidates"
    ]
    assert len(trials) == 2
    assert trials == OperatorOptSession.load(path).next_batch(8)
    floor: float = initial.state["model_floor_us"]
    batch: list[dict[str, Any]] = [
        {
            "trial_key": trial["trial_key"],
            "measured_us": floor * (2 + i),
            "parity_passed": bool(i),
        }
        for i, trial in enumerate(trials)
    ]
    batch[0]["max_abs_diff"] = 0.1
    args: dict[str, Any] = {
        "state_path": str(path),
        "action": "observe",
        "observations": [*batch, batch[0]],
    }
    response: dict[str, Any] = dispatch("proofline_autoopt", args)
    assert response["accepted"] == 2
    assert [r["round"] for r in response["receipts"]] == [1, 2, 1]
    assert response["receipts"][-1]["replayed"]
    assert response["status"]["best_candidate_id"] == trials[1]["candidate_id"]
    assert response["status"]["stop_status"] == "STOP_BUDGET_REACHED"

    committed: bytes = path.read_bytes()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(batch[::-1])))
    _cmd_autoopt(["observe", "--state", str(path), "--observations", "-", "--json"])
    replay: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert replay["accepted"] == 0
    assert [r["round"] for r in replay["receipts"]] == [2, 1]
    assert replay["status"] == response["status"]
    assert OperatorOptSession.load(path).next_batch() == []
    assert path.read_bytes() == committed


def test_rejected_batch_keeps_candidates_and_observations_atomic(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "session.json"
    session: OperatorOptSession = _create(path)
    first, second = session.next_batch(2)
    row: dict[str, Any] = {
        "trial_key": first["trial_key"],
        "measured_us": 30.0,
        "parity_passed": True,
    }
    other: dict[str, str] = _create(tmp_path / "other.json").next_batch(1)[0][
        "trial_key"
    ]
    before: bytes = path.read_bytes()
    for conflict in (
        {**row, "trial_key": {**second["trial_key"], "revision": "stale"}},
        {**row, "trial_key": other},
        {**row, "measured_us": 32.0},
        {**row, "max_abs_diff": 0.02},
    ):
        with pytest.raises(ValueError):
            session.observe([row, conflict])
        assert path.read_bytes() == before
        assert session.state["round"] == 0
        assert session.state["candidates"][first["candidate_id"]]["status"] == "pending"

    session.state["candidates"][first["candidate_id"]]["code"] = (
        "# different implementation"
    )
    with pytest.raises(ValueError, match="stale"):
        session.observe([row])


def test_legacy_state_replay_and_search_policy_pin(tmp_path: Path) -> None:
    path: Path = tmp_path / "session.json"
    session: OperatorOptSession = _create(path)
    cid: str = next(iter(session.state["candidates"]))
    session.record_trial(cid, session.state["model_floor_us"] * 2.0, parity_passed=True)
    state: dict[str, Any] = json.loads(path.read_text())
    del state["tuning_policy"], state["session_id"], state["evidence_version"], state["ledger_id"]
    del state["trials"][0]["trial_key"], state["trials"][0]["evidence_id"]
    path.write_text(json.dumps(state))
    with use_config(
        {"catalogs": {"tuning": {"default": {"factor_bounds": [0.2, 0.4]}}}}
    ):
        legacy: OperatorOptSession = OperatorOptSession.load(path)
        assert legacy.status()["n_unverified_trials"] == 1
        assert legacy.status()["best_candidate_id"] is None
        assert legacy.status()["calibration"]["ratios"] == []
        assert legacy.export_dispatch_table()["fallback"] is None
        with pytest.raises(ValueError, match="No parity-verified"):
            legacy.export_winner(tmp_path / "unverified.py")
        keys = legacy.next_batch(16, explore_neighbors=False)
    assert len(keys) == 2
    resumed = OperatorOptSession.load(path)
    assert keys == resumed.next_batch(16, explore_neighbors=False)
    best_us = state["best_measured_us"]
    result = resumed.observe([
        {"trial_key": trial["trial_key"], "parity_passed": True, "measured_us": best_us * (1 + i * 0.5)}
        for i, trial in enumerate(keys)
    ])
    assert result["status"]["n_trials"] == 2
    assert result["status"]["best_measured_us"] == best_us
    assert max(result["status"]["calibration"]["factors"].values()) <= 0.4


def test_replay_and_export_guard_the_measured_implementation(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    candidate = next(c for c in session.state["candidates"].values() if c.get("code"))
    cid = candidate["candidate_id"]
    trial = session.record_trial(cid, 80, parity_passed=True, instance_us={"test": 80})
    assert trial["trial"]["evidence_kind"] == "worker_assertion"
    original = path.read_text()
    out = tmp_path / "winner.py"
    OperatorOptSession.load(path).export_winner(out)
    assert out.read_text() == candidate["code"]
    for change in (
        lambda s: s["candidates"][cid].update(code="# different"),
        lambda s: s["trials"][0].update(parity_passed=False),
        lambda s: s["trials"][0].update(measured_us=1),
        lambda s: s["trials"][0].update(evidence_id="stale"),
        lambda s: s.update(best_candidate_id="wrong"),
        lambda s: s["pareto_frontier"]["per_instance"]["test"].update(candidate_id="wrong"),
        lambda s: s["calibration"].update(scale_factor=0.1),
    ):
        state = json.loads(original)
        change(state)
        path.write_text(json.dumps(state))
        with pytest.raises(ValueError, match="ledger"):
            OperatorOptSession.load(path)
        change(session.state)
        with pytest.raises(ValueError, match="ledger"):
            session.export_winner(out)
        with pytest.raises(ValueError, match="ledger"):
            session.export_dispatch_table()
        with pytest.raises(ValueError, match="ledger"):
            session.next_batch(1)
        assert out.read_text() == candidate["code"]
        path.write_text(original)
        session = OperatorOptSession.load(path)


def test_diagnostic_parity_has_authority_over_worker_claim(tmp_path: Path) -> None:
    session: OperatorOptSession = _create(tmp_path / "session.json")
    key: dict[str, str] = session.next_batch(1)[0]["trial_key"]
    item: dict[str, Any] = {
        "trial_key": key,
        "measured_us": 1.0,
        "parity_passed": True,
        "error_report": {"summary": {"primary_root_cause": "TF32_MANTISSA_TRUNCATION"}},
    }
    receipt: dict[str, Any] = session.observe([item])
    assert receipt["status"]["best_candidate_id"] is None
    assert receipt["status"]["calibration"]["model_type"] == "uncalibrated"
    assert session.observe([item])["accepted"] == 0
    with pytest.raises(ValueError, match="Conflicting"):
        session.observe([{**item, "parity_passed": False}])


@pytest.mark.parametrize("conflicting", [
    {"passed": True, "summary": {"primary_root_cause": "NONDETERMINISM_OR_RACE"}},
    {"passed": True, "checked": False},
])
def test_worker_claims_do_not_override_negative_or_mismatched_evidence(tmp_path: Path, conflicting) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    item = dict(trial_key=key, measured_us=10, parity_passed=True)
    before = path.read_bytes()
    for bad in (
        {"passed": False}, {"parity_status": "SKIPPED"}, {"parity_checks": 1}, {"failure": "exception"},
        {"speedup_valid": False}, {"parity": {"checked": False, "passed": None}},
        {"rtol": 0, "atol": 1e-5, "max_abs_diff": 1.0},
        {"measurement_device": "cpu", "measurement_device_name": "cpu", "measurement_dtype": "bf16"},
        {"measurement_device": "cuda:0", "measurement_device_name": "H100", "measurement_dtype": "fp32"},
        {"bench_report": {"ok": True}}, {"bench_report": {"parity": {"passed": False}}},
        {"error_report": {"trial_key": {**key, "revision": "wrong"}}},
        {"session_id": "wrong"}, {"revision": "wrong"},
    ):
        with pytest.raises(ValueError):
            session.observe([{**item, **bad}])
        assert before == path.read_bytes()
    report = session.observe([{**item, "error_report": conflicting}])
    assert not report["receipts"][0]["promoted"]
    assert report["status"]["calibration"]["ratios"] == []


@pytest.mark.parametrize("contradiction", [
    {"root_cause": "SEMANTIC_OR_FORMULA_BUG"},
    {"root_cause_classification": "NONDETERMINISM_OR_RACE"},
    {"summary": {"vs_fp32_ref": {"passed": False}}},
    {"summary": {"vs_same_dtype": {"passed": False}}},
    {"summary": {"vs_same_dtype": {}}},
    {"summary": {"vs_fp32_ref": {"passed": True, "max_norm_violation": 1.5}}},
    {"summary": {"fp32_promotion_passed": False}},
    {"summary": {"deterministic": False}},
    {"summary": {"baseline_low_deterministic": None}},
    {"summary": {"parity_checked": False}},
    {"summary": {"candidate_stateful_across_calls": True}},
    {"summary": {"shared_nonfinite_detected": True}},
    {"output_leaf_witnesses": [{"passed": True}, {"passed": False}]},
    {"worst_output_witness": {"passed": True, "kind": "structural_mismatch"}},
    {"same_dtype_worst_output_witness": {"passed": False}},
])
def test_diagnostic_checks_cannot_be_hidden_by_a_positive_header(tmp_path: Path, contradiction) -> None:
    from proofline.kernel_forge import forge_iterate

    report = {"passed": True, **contradiction}
    report["summary"] = {"primary_root_cause": "NONE_PASSED", **report.get("summary", {})}
    feedback = forge_iterate(10.0, "h100", measured_us=10.0, error_report=report)
    assert feedback["verdict"] == "FIX_CORRECTNESS_FIRST"
    if "root_cause" in report:
        assert any(report["root_cause"] in b for b in feedback["blockers"])

    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    row = {"trial_key": key, "measured_us": 1.0, "parity_passed": True, "error_report": report}
    result = session.observe([row])
    assert not result["receipts"][0]["promoted"]
    assert not session.state["trials"][0]["parity_passed"]
    assert not session.state["calibration"]["ratios"]
    restored = OperatorOptSession.load(path)
    assert restored.observe([row])["accepted"] == 0
    assert restored.export_dispatch_table()["fallback"] is None
    with pytest.raises(ValueError, match="No parity-verified"):
        restored.export_winner(tmp_path / "blocked.py")


@pytest.mark.parametrize("field", [
    "nonfinite_mismatch_count", "nan_count", "inf_count", "ref_nan_count", "ref_inf_count",
    "n_fail_finite", "ref_finite_cand_nonfinite_count", "fraction_failing",
])
def test_positive_diagnostic_cannot_hide_failed_elements(tmp_path: Path, field: str) -> None:
    from proofline.kernel_forge import forge_iterate

    witness = {"passed": True, field: 0.25 if field == "fraction_failing" else 1}
    report: dict[str, Any] = {"passed": True, "tolerances": {"atol": 0.001, "rtol": 0.001}}
    if field in {"nonfinite_mismatch_count", "nan_count", "inf_count"}:
        report["summary"] = {"vs_fp32_ref": witness}
    else:
        report["output_leaf_witnesses"] = [witness]
    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    result = session.record_trial(key["candidate_id"], 1.0, parity_passed=True, error_report=report)
    assert not result["promoted"] and not result["trial"]["parity_passed"]
    assert not session.state["calibration"]["ratios"]
    assert OperatorOptSession.load(path).export_dispatch_table()["fallback"] is None
    assert forge_iterate(10.0, "h100", measured_us=10.0, error_report=report)["verdict"] == "FIX_CORRECTNESS_FIRST"


def test_positive_parity_cannot_hide_failed_checks(tmp_path: Path) -> None:
    from proofline.compiler.tuning.session import _ledger_id

    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    row = {"trial_key": key, "measured_us": 1.0, "parity_passed": True}
    parity = {"checked": True, "passed": True}
    before = path.read_bytes()
    for bad in (
        {"nonfinite_mismatch_count": 1}, {"n_fail_finite": 1}, {"fraction_failing": 0.25},
        {"output_alias_consistent": False}, {"output_storage_alias_consistent": False},
        {"has_nan_or_inf": True}, {"diff_overflow": True}, {"failure": "bad result"},
        {"candidate_mutates_input": True}, {"baseline_mutates_input": True}, {"parity_checked": False},
    ):
        for fields in (bad, {"parity": {**parity, **bad}}):
            with pytest.raises(ValueError):
                session.observe([{**row, **fields}])
    for name in ("same_dtype", "post_warmup_parity", "timing_output_parity", "input_side_effect_parity"):
        with pytest.raises(ValueError):
            session.observe([{**row, "parity": {**parity, name: {"passed": False}}}])
    assert path.read_bytes() == before and not session.state["calibration"]["ratios"]
    assert session.observe([{**row, "parity": parity}])["receipts"][0]["promoted"]
    session.state["trials"][0]["parity"]["n_fail_finite"] = 1
    session.state["ledger_id"] = _ledger_id(session.state)
    path.write_text(json.dumps(session.state))
    with pytest.raises(ValueError):
        OperatorOptSession.load(path)
    with pytest.raises(ValueError):
        session.export_winner(tmp_path / "blocked.py")


@pytest.mark.parametrize("complex_value", [False, True])
def test_passing_diagnostic_must_agree_with_displayed_tensor_values(tmp_path: Path, complex_value: bool) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    witness = {
        "kind": "tensor", "passed": True, "max_abs_diff": 1.0, "max_norm_violation": 0.5,
        "ref_value": {"real": 0.0, "imag": 0.0} if complex_value else 0.0,
        "cand_value": {"real": 0.0, "imag": 1.0} if complex_value else 1.0,
    }
    report = {
        "passed": True, "tolerances": {"atol": 0.0, "rtol": 0.01},
        "worst_output_witness": witness,
    }
    before = path.read_bytes()
    with pytest.raises(ValueError, match="witness"):
        session.record_trial(key["candidate_id"], 1.0, parity_passed=True, error_report=report)
    assert path.read_bytes() == before
    witness["ref_value"] = {"real": 0.0, "imag": 200.0} if complex_value else 200.0
    witness["cand_value"] = {"real": 0.0, "imag": 201.0} if complex_value else 201.0
    assert session.record_trial(key["candidate_id"], 1.0, parity_passed=True, error_report=report)["promoted"]


@pytest.mark.parametrize(("kind", "ref", "wrong"), [
    ("int_tensor", 0, 1), ("bool_tensor", False, True), ("bool_scalar", True, False),
    ("int_scalar", "9007199254740993", "9007199254740994"),
    ("scalar", 1.0, 3.0), ("complex_scalar", 0.0, {"real": 0.0, "imag": 1.0}),
    ("decimal_scalar", "0.10000000000000001", "0.1"), ("ndarray", 2, 3),
])
def test_diagnostic_output_values_are_checked_across_kinds(tmp_path: Path, kind, ref, wrong) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    witness = {"kind": kind, "passed": True, "ref_value": ref, "cand_value": wrong}
    report = {"passed": True, "tolerances": {"rtol": 0, "atol": 0}, "output_leaf_witnesses": [witness]}
    row = {"trial_key": key, "measured_us": 1.0, "parity_passed": True, "error_report": report}
    before = path.read_bytes()
    with pytest.raises(ValueError, match="witness"):
        session.observe([row])
    assert before == path.read_bytes() and not session.state["calibration"]["ratios"]
    assert session.export_dispatch_table()["fallback"] is None
    witness["cand_value"] = ref
    assert session.observe([row])["receipts"][0]["promoted"]
    assert OperatorOptSession.load(path).status()["best_candidate_id"] == key["candidate_id"]


@pytest.mark.parametrize("bad", [
    {"max_rel_diff": 1.0}, {"worst_abs_diff": 0.1}, {"max_norm_violation": 0.01},
])
def test_diagnostic_display_cannot_exceed_its_own_metrics(tmp_path: Path, bad) -> None:
    session = _create(tmp_path / "session.json")
    key = session.next_batch(1)[0]["trial_key"]
    witness = {
        "kind": "tensor", "passed": True, "ref_value": 200.0, "cand_value": 201.0,
        "max_abs_diff": 1.0, "max_norm_violation": 0.5, "max_rel_diff": 0.005, "worst_abs_diff": 1.0,
    }
    report = {"passed": True, "tolerances": {"rtol": 0.01, "atol": 0}, "worst_output_witness": {**witness, **bad}}
    with pytest.raises(ValueError):
        session.record_trial(key["candidate_id"], 1.0, parity_passed=True, error_report=report)
    report["worst_output_witness"] = witness
    assert session.record_trial(key["candidate_id"], 1.0, parity_passed=True, error_report=report)["promoted"]


def test_error_report_cannot_relax_pinned_tolerances(tmp_path: Path) -> None:
    import torch

    from proofline import locate_operator_error
    from proofline.compiler.tuning.session import _ledger_id

    class Shift(torch.nn.Module):
        def forward(self, x):
            return x + 1

    def diagnostic(candidate, atol):
        return locate_operator_error(
            torch.nn.Identity(), candidate, torch.zeros(4), dtype="bf16",
            backend="cpu", rtol=0.0, atol=atol,
        )

    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    row = {"trial_key": key, "measured_us": 1.0, "parity_passed": True}
    loose = diagnostic(Shift(), 2.0)
    assert loose["passed"] and not diagnostic(Shift(), 0.01)["passed"]
    before = path.read_bytes()
    with pytest.raises(ValueError, match="atol"):
        session.record_trial(key["candidate_id"], 1.0, parity_passed=True, error_report=loose)
    with pytest.raises(ValueError, match="atol"):
        dispatch("proofline_autoopt", {
            "action": "observe", "state_path": str(path), "observations": [{**row, "error_report": loose}],
        })
    data = tmp_path / "loose.json"
    data.write_text(json.dumps([{**row, "error_report": loose}]))
    with pytest.raises(ValueError, match="atol"):
        _cmd_autoopt(["observe", "--state", str(path), "--observations", str(data), "--json"])

    good = diagnostic(torch.nn.Identity(), 0.001)
    for invalid in (
        {**good, "dtype": "fp32"},
        {**good, "tolerances": None},
        {**good, "tolerances": {"atol": 0}},
        {k: v for k, v in good.items() if k != "tolerances"},
        {**good, "summary": {**good["summary"], "fp32_promotion_tolerances": loose["tolerances"]}},
        {**good, "worst_output_witness": loose["worst_output_witness"]},
        {**loose, "tolerances": good["tolerances"],
         "summary": {**loose["summary"], "fp32_promotion_tolerances": good["tolerances"]}},
        {"passed": True, "rtol": 0.0, "atol": 0.0, "max_abs_diff": 1.0},
    ):
        with pytest.raises(ValueError):
            session.observe([{**row, "error_report": invalid}])
    assert path.read_bytes() == before and not session.state["calibration"]["ratios"]
    assert session.export_dispatch_table()["fallback"] is None
    valid = {**row, "error_report": good}
    assert session.observe([valid])["receipts"][0]["promoted"]
    restored = OperatorOptSession.load(path)
    assert not restored.observe([valid])["accepted"]
    current = restored.state["bench_harness_code"]
    assert "atol=0.01" in current
    restored.state["bench_harness_code"] = current.replace("atol=0.01", "atol=2.0")
    with pytest.raises(ValueError, match="ledger"):
        restored.export_dispatch_table()
    restored.state["bench_harness_code"] = current
    trial = restored.state["trials"][0]
    assert trial["diagnostic_tolerances"] == good["tolerances"]
    trial["diagnostic_tolerances"]["atol"] = 2.0
    restored.state["ledger_id"] = _ledger_id(restored.state)
    path.write_text(json.dumps(restored.state))
    with pytest.raises(ValueError, match="atol"):
        OperatorOptSession.load(path)
    with pytest.raises(ValueError, match="atol"):
        restored.export_winner(tmp_path / "blocked.py")


@pytest.mark.parametrize("version", [2, 3, 4, 5, 6, 7])
def test_previous_ledger_without_diagnostic_provenance_is_quarantined(tmp_path: Path, version: int) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    observation = {"trial_key": key, "measured_us": 1.0, "parity_passed": True}
    assert session.observe([observation])["receipts"][0]["promoted"]
    state = json.loads(path.read_text())
    state["evidence_version"] = version  # prior diagnostics or snapshots were incomplete
    path.write_text(json.dumps(state))
    legacy = OperatorOptSession.load(path)
    assert legacy.state["evidence_version"] == 8
    assert legacy.state["unverified_trials"] == state["trials"]
    assert not legacy.state["trials"] and legacy.status()["best_candidate_id"] is None
    assert not legacy.state["calibration"]["ratios"]
    assert legacy.export_dispatch_table()["fallback"] is None
    with pytest.raises(ValueError, match="No parity-verified"):
        legacy.export_winner(tmp_path / "blocked.py")
    proposal = legacy.next_batch(1)[0]
    assert proposal["trial_key"]["session_id"] != key["session_id"]
    with pytest.raises(ValueError, match="another tuning session"):
        legacy.observe([observation])
    assert legacy.observe([{**observation, "trial_key": proposal["trial_key"]}])["receipts"][0]["promoted"]


@pytest.mark.parametrize("fragment", [
    {"worker_spec": {}}, {"worker_dtype": "fp32"}, {"timed_pairs": 0}, {"speedup_vs_ref_x": -1},
    {"parity": {"same_dtype": {"passed": True, "max_norm_violation": 2}}},
    {"parity": {"fp32_reference": {"passed": True, "status": "FAILED"}}},
    {"parity": {"timing_output_parity": {"passed": True, "n_iters_checked": 0}}},
    {"parity": {"baseline_low_vs_fp32": {"passed": False}}},
])
def test_detached_checks_are_not_worker_assertions(tmp_path: Path, fragment) -> None:
    from proofline.compiler.tuning.session import _ledger_id

    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    row = {"trial_key": key, "measured_us": 1.0, "parity_passed": True}
    if "parity" in fragment:
        fragment = {"parity": {"checked": True, "passed": True, **fragment["parity"]}}
    before = path.read_bytes()
    with pytest.raises(ValueError):
        session.observe([{**row, **fragment}])
    assert path.read_bytes() == before and not session.state["calibration"]["ratios"]
    assert session.export_dispatch_table()["fallback"] is None

    # A worker assertion without producer-specific fragments remains valid.
    assert session.observe([row])["receipts"][0]["promoted"]
    session.state["trials"][0].update(fragment)
    session.state["ledger_id"] = _ledger_id(session.state)
    path.write_text(json.dumps(session.state))
    with pytest.raises(ValueError):
        OperatorOptSession.load(path)
    with pytest.raises(ValueError):
        session.export_winner(tmp_path / "blocked.py")


@pytest.mark.parametrize(("version", "protocol"), [(5, 2), (6, 3), (7, 4)])
def test_legacy_worker_cannot_finish_a_pending_batch(tmp_path: Path, version: int, protocol: int) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    state = json.loads(path.read_text())
    state["evidence_version"] = version
    state["bench_harness_code"] = state["bench_harness_code"].replace("worker_protocol=5", f"worker_protocol={protocol}")
    path.write_text(json.dumps(state))
    resumed = OperatorOptSession.load(path)
    new_key = resumed.next_batch(1)[0]["trial_key"]
    assert key["session_id"] != new_key["session_id"]
    assert "worker_protocol=5" in resumed.state["bench_harness_code"]
    before = path.read_bytes()
    with pytest.raises(ValueError, match="another tuning session"):
        resumed.observe([{"trial_key": key, "measured_us": 1., "parity_passed": True}])
    assert path.read_bytes() == before
    assert OperatorOptSession.load(path).next_batch(1)[0]["trial_key"] == new_key


@pytest.mark.parametrize("protocol", [2, 3, 4])
def test_old_worker_checks_are_not_current_even_with_a_current_key(tmp_path: Path, protocol: int) -> None:
    from proofline.compiler.tuning.session import _ledger_id

    path = tmp_path / "session.json"
    session = _create(path)
    row = {**_worker_row(session), "max_rel_diff": 1e-4, "max_norm_violation": 1.}
    before = path.read_bytes()
    with pytest.raises(ValueError, match="protocol"):
        session.observe([{**row, "worker_protocol": protocol}])
    assert path.read_bytes() == before
    assert session.observe([row])["receipts"][0]["promoted"]
    session.state["trials"][0]["worker_protocol"] = protocol
    session.state["ledger_id"] = _ledger_id(session.state)
    path.write_text(json.dumps(session.state))
    with pytest.raises(ValueError, match="protocol"):
        OperatorOptSession.load(path)
    with pytest.raises(ValueError, match="protocol"):
        session.export_dispatch_table()


def _worker_row(session: OperatorOptSession) -> dict[str, Any]:
    trial = session.next_batch(1)[0]
    return {
        "trial_key": trial["trial_key"], "worker_protocol": 5, "worker_spec": session.state["spec"],
        "worker_dtype": session.state["dtype"], "timed_pairs": 3, "parity_checks": 5,
        "measurement_device": "cuda:0", "measurement_device_name": session.state["gpu_dict"]["name"],
        "measurement_dtype": session.state["dtype"], "measured_us": 1.0, "measured_ci95_us": [1, 1],
        "ref_median_us": 2.0, "speedup_vs_ref_x": 2.0, "speedup_valid": True,
        "parity_status": "PASSED", "parity_passed": True, "rtol": 1e-4, "atol": 0,
        "max_abs_diff": 1.0, "max_rel_diff": 1.0, "max_norm_violation": 1.0,
    }


def test_impossible_worker_errors_never_enter_the_ledger(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    bad = _worker_row(session)
    before = path.read_bytes()
    for change in (
        {}, {"max_rel_diff": 1.1e-4}, {"max_abs_diff": None},
        {"atol": 1e-10, "max_rel_diff": 0.02},  # exceeds rtol + atol / 1e-8
        {"atol": 1e-3, "max_abs_diff": 0}, {"max_rel_diff": 0},
        {"atol": 1e-3, "max_abs_diff": 1e-12, "max_rel_diff": 1.0},
        {"max_abs_diff": 0, "max_rel_diff": 0, "max_norm_violation": 2},
        {"max_rel_diff": 1e-4, "max_norm_violation": 0.1},
        {"max_rel_diff": 1e-5, "atol": 1e-3, "max_norm_violation": 0.9},
        {"max_rel_diff": 1e-5, "parity": {"checked": True, "passed": True, "max_rel_diff": 1}},
    ):
        with pytest.raises(ValueError):
            session.observe([{**bad, **change}])
        assert path.read_bytes() == before
    with pytest.raises(ValueError, match="max_rel_diff"):
        dispatch("proofline_autoopt", {"action": "observe", "state_path": str(path), "observations": [bad]})
    rows = tmp_path / "observations.json"
    rows.write_text(json.dumps([bad]))
    with pytest.raises(ValueError, match="max_rel_diff"):
        _cmd_autoopt(["observe", "--state", str(path), "--observations", str(rows), "--json"])
    assert path.read_bytes() == before and session.status()["round"] == 0
    assert session.state["calibration"]["ratios"] == []
    assert session.export_dispatch_table()["fallback"] is None
    with pytest.raises(ValueError, match="No parity-verified"):
        OperatorOptSession.load(path).export_winner(tmp_path / "blocked.py")
    # A large absolute error is consistent with a large reference. Do not
    # require the maxima from different elements to pass both tests alone.
    accepted = session.observe([{**bad, "max_rel_diff": 1e-4}])
    assert accepted["receipts"][0]["promoted"]


def test_old_consistent_fingerprint_cannot_restore_contradictory_parity(tmp_path: Path) -> None:
    from proofline.compiler.tuning.session import _ledger_id

    path = tmp_path / "session.json"
    session = _create(path)
    row = _worker_row(session)
    session.observe([{**row, "max_rel_diff": 1e-5}])
    session.state["trials"][0]["max_rel_diff"] = 1.0
    session.state["ledger_id"] = _ledger_id(session.state)
    path.write_text(json.dumps(session.state))
    with pytest.raises(ValueError, match="max_rel_diff"):
        OperatorOptSession.load(path)
    with pytest.raises(ValueError, match="max_rel_diff"):
        session.export_dispatch_table()
    with pytest.raises(ValueError, match="max_rel_diff"):
        session.export_winner(tmp_path / "blocked.py")


def test_worker_mixed_tolerance_is_elementwise_even_at_zero(tmp_path: Path) -> None:
    import torch

    path = tmp_path / "run.json"
    session = OperatorOptSession.create(
        path, {"mode": "einsum", "equation": "ij,jk->ik", "dim_sizes": {"i": 1, "j": 2, "k": 2}},
        "cpu_avx512", dtype="fp32",
    )
    harness = tmp_path / "measure.py"
    harness.write_text(session.state["bench_harness_code"], encoding="utf-8")
    bench = runpy.run_path(str(harness))["benchmark_candidate"]
    args = torch.tensor([[10000., 0.]]), torch.eye(2)
    key = session.next_batch(1)[0]["trial_key"]
    delta = torch.tensor([[1., 2**-11]])

    def approx(x, weight):
        return x @ weight + delta

    # The first element determines the absolute error, the second the
    # clamped relative error. Neither maximum alone is a mixed tolerance test.
    row = bench(torch.mm, approx, args, rtol=1e-4, atol=2**-10, trial_key=key, warmup=0, iters=3)
    assert row["parity_passed"] and row["max_abs_diff"] == 1
    assert row["max_rel_diff"] == pytest.approx(2**-11 / 1e-8)
    assert row["max_norm_violation"] == pytest.approx(1 / (1 + 2**-10))
    for norm in (0.1, 1.001, float("nan"), True):
        with pytest.raises(ValueError):
            session.observe([{**row, "max_norm_violation": norm}])
    assert session.observe([row])["accepted"] == 1
    assert OperatorOptSession.load(path).observe([row])["accepted"] == 0
    failed = bench(torch.mm, approx, args, rtol=1e-4, atol=0, warmup=0, iters=3)
    assert not failed["parity_passed"] and failed["measured_us"] is None
    exact = bench(torch.mm, torch.mm, args, rtol=0, atol=0, warmup=0, iters=3)
    assert exact["parity_passed"] and exact["max_norm_violation"] == 0


def test_matching_input_writes_are_not_pure_operator_evidence(tmp_path: Path) -> None:
    import torch

    from proofline.experiments.bench import benchmark_pair
    from proofline.experiments.measurement.validation import validate_bench_report

    class Writer(torch.nn.Module):
        def forward(self, x, y):
            result = x @ y
            x.add_(1)
            return result

    path = tmp_path / "session.json"
    session = OperatorOptSession.create(
        path, {"mode": "einsum", "equation": "ij,jk->ik", "dim_sizes": {"i": 8, "j": 4, "k": 8}},
        "cpu_avx512", dtype="fp32",
    )
    key = session.next_batch(1)[0]["trial_key"]
    x = torch.ones(8, 4)
    report = benchmark_pair(
        Writer(), Writer(), (x, torch.ones(4, 8)), backend="cpu", dtype="fp32", warmup=3,
        iters=40, flush_l2=False, label_candidate=f"{key['candidate_id']}@{key['revision']}",
    )
    # The general benchmark can compare equivalent stateful functions.
    assert validate_bench_report(report, expected_device="cpu", expected_dtype="fp32")[:2] == (True, "MEASURED")
    assert report["parity"]["candidate_mutates_input"] and report["parity"]["baseline_mutates_input"]
    assert x._version == 0
    before = path.read_bytes()
    with pytest.raises(ValueError, match="bench_report"):
        session.record_trial(key["candidate_id"], report["candidate_us"]["median_us_raw"],
                             parity_passed=True, bench_report={**report, "trial_key": key})
    assert path.read_bytes() == before and not session.state["calibration"]["ratios"]


def test_paired_evidence_must_replay_and_identify_the_trial(tmp_path: Path) -> None:
    import torch

    from proofline.compiler.tuning.session import _ledger_id
    from proofline.experiments.bench import benchmark_pair

    class Product(torch.nn.Module):
        def forward(self, x, y):
            return x @ y

    path = tmp_path / "run.json"
    session = OperatorOptSession.create(
        path, {"mode": "einsum", "equation": "ij,jk->ik", "dim_sizes": {"i": 8, "j": 4, "k": 8}},
        "cpu_avx512", dtype="fp32",
    )
    key = session.next_batch(1)[0]["trial_key"]
    cid = key["candidate_id"]

    def pair(check, **tolerances):
        return benchmark_pair(
            Product(), Product(), (torch.ones(8, 4), torch.ones(4, 8)),
            backend="cpu", dtype="fp32", warmup=3, iters=40, flush_l2=False,
            check_parity=check, label_candidate=f"{cid}@{key['revision']}", **tolerances,
        )

    before = path.read_bytes()
    unchecked = pair(False)
    with pytest.raises(ValueError, match="Unverified"):
        session.record_trial(cid, unchecked["candidate_us"]["median_us_raw"],
                             parity_passed=True, bench_report={**unchecked, "trial_key": key})
    for tolerance in ("rtol", "atol"):
        relaxed = pair(True, **{tolerance: 1.0})
        with pytest.raises(ValueError, match="pinned tolerance"):
            session.record_trial(cid, relaxed["candidate_us"]["median_us_raw"],
                                 parity_passed=True, bench_report={**relaxed, "trial_key": key})
    report = pair(True)
    measured = report["candidate_us"]["median_us_raw"]
    evidence = {**report, "trial_key": key}
    for bad, time in (
        (report, measured), ({**evidence, "speedup_valid": False}, measured),
        ({**evidence, "label_candidate": "unrelated"}, measured),
        ({**evidence, "trial_key": {**key, "session_id": "another"}}, measured),
        (evidence, 2 * measured),
    ):
        with pytest.raises(ValueError):
            session.record_trial(cid, time, parity_passed=True, bench_report=bad)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="conflicts"):
        session.record_trial(cid, measured, parity_passed=True, bench_report=evidence,
                             measured_ci95_us=[0, measured * 1e6])
    result = session.record_trial(cid, measured, parity_passed=True, bench_report=evidence)
    assert result["trial"]["paired_tolerances"] == {k: report["parity"][k] for k in ("rtol", "atol")}
    lo, hi = result["trial"]["measured_ci95_us"]
    assert 0 < lo <= measured <= hi
    noisy = max(measured - lo, hi - measured) / measured > session.state["max_rel_noise"]
    assert result["noisy_skip"] == noisy
    assert result["promoted"] == (not noisy)
    assert OperatorOptSession.load(path).status()["best_candidate_id"] == (None if noisy else cid)
    del session.state["trials"][0]["paired_tolerances"]
    session.state["ledger_id"] = _ledger_id(session.state)
    with pytest.raises(ValueError, match="Missing paired"):
        session.export_dispatch_table()


def test_confidence_is_evidence_not_display_metadata(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    key = session.next_batch(1)[0]["trial_key"]
    item = dict(trial_key=key, measured_us=10, parity_passed=True, measured_ci95_us=[2, 18])
    before = path.read_bytes()
    for bad in ([1], [11, 12], [8, True], [-1, 12], [1, float("inf")], None):
        with pytest.raises(ValueError, match="measured_ci95_us"):
            session.observe([{**item, "measured_ci95_us": bad}])
    with pytest.raises(ValueError, match="conflicts"):
        session.observe([{**item, "ci_half_width_us": 0}])
    assert before == path.read_bytes()
    report = dispatch("proofline_autoopt", dict(action="observe", state_path=str(path), observations=[item]))
    assert report["receipts"][0]["noisy_skip"]
    resumed = OperatorOptSession.load(path)
    assert resumed.state["trials"][0]["ci_half_width_us"] == 8
    assert resumed.state["calibration"]["ratios"] == []
    assert resumed.export_dispatch_table()["fallback"] is None
    assert resumed.observe([item])["accepted"] == 0
    with pytest.raises(ValueError, match="Conflicting"):
        resumed.observe([{**item, "measured_ci95_us": [2, 17]}])  # same conservative width


def test_record_and_observe_share_asymmetric_interval_policy(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    session = _create(path)
    first, second = list(session.state["candidates"])[:2]
    _cmd_autoopt(["record", "--state", str(path), "--candidate-id", first,
                  "--measured-us", "100", "--parity-passed", "--measured-ci95-us", "97", "120", "--json"])
    assert OperatorOptSession.load(path).state["trials"][0]["noisy_skip"]
    out = dispatch("proofline_autoopt", dict(action="record", state_path=str(path),
                   candidate_id=second, parity_passed=True, measured_us=100, measured_ci95_us=[99, 102]))
    assert out["promoted"] and out["trial"]["ci_half_width_us"] == 2


def test_dispatch_compares_both_sides_of_interval(tmp_path: Path) -> None:
    session = _create(tmp_path / "session.json")
    first, second = list(session.state["candidates"])[:2]
    session.record_trial(first, 100, parity_passed=True, ci_half_width_us=6,
                         instance_us={"small": 100, "large": 100})
    session.record_trial(second, 110, parity_passed=True,
                         instance_us={"small": 95, "large": 90})
    routes = session.export_dispatch_table()["routes"]
    assert routes["small"]["candidate_id"] == first
    assert routes["large"]["candidate_id"] == second


def test_generated_harness_round_trip_on_cpu(tmp_path: Path) -> None:
    import torch

    session: OperatorOptSession = OperatorOptSession.create(
        tmp_path / "experiment.json",
        {
            "mode": "einsum",
            "equation": "ijk,jr,kr->ir",
            "dim_sizes": {"i": 8, "j": 32, "k": 4, "r": 16},
        },
        "cpu_avx512",
        dtype="fp32",
    )
    trial: dict[str, Any] = next(
        trial
        for trial in session.next_batch(12)
        if trial["candidate_id"] == "einsum_left_to_right_baseline"
    )
    harness: Path = tmp_path / "measure.py"
    harness.write_text(session.state["bench_harness_code"], encoding="utf-8")
    runner: dict[str, Any] = runpy.run_path(str(harness))

    def reference(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ijk,jr,kr->ir", x, y, z)

    def left_to_right(
        x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        return torch.einsum("ikr,kr->ir", torch.einsum("ijk,jr->ikr", x, y), z)

    generator: torch.Generator = torch.Generator().manual_seed(7)
    operands: tuple[torch.Tensor, ...] = tuple(
        torch.rand(shape, generator=generator)
        for shape in ((8, 32, 4), (32, 16), (4, 16))
    )
    observation: dict[str, Any] = runner["benchmark_candidate"](
        reference,
        left_to_right,
        operands,
        trial_key=trial["trial_key"],
        warmup=1,
        iters=3,
    )
    assert observation["parity_passed"] and observation["measured_us"] > 0
    for change in (
        {"worker_spec": {}}, {"worker_dtype": "bf16"}, {"speedup_vs_ref_x": 0},
        {"rtol": 1e6}, {"atol": 1e6}, {"timed_pairs": 2},
    ):
        with pytest.raises(ValueError):
            session.observe([{**observation, **change}])
    assert observation["worker_protocol"] == 5
    for required in ("measured_ci95_us", "max_norm_violation"):
        with pytest.raises(ValueError, match="Incomplete"):
            session.observe([{k: v for k, v in observation.items() if k != required}])
    result: dict[str, Any] = session.observe([observation])
    # CPU clock jitter is not deterministic. The decision must follow the
    # actual interval, not silently promote a noisy result.
    lo, hi = observation["measured_ci95_us"]
    median = observation["measured_us"]
    noisy = max(median - lo, hi - median) / median > session.state["max_rel_noise"]
    assert result["receipts"][0]["noisy_skip"] == noisy
    assert result["status"]["best_candidate_id"] == (None if noisy else trial["candidate_id"])
    assert session.observe([observation])["accepted"] == 0
    with pytest.raises(ValueError, match="Conflicting"):
        session.observe([{**observation, "parity_checks": observation["parity_checks"] + 1}])


def test_wave_tail_cannot_restore_racing_atomic_split() -> None:
    from proofline import mutate_kernel_from_evidence

    result: dict[str, Any] = mutate_kernel_from_evidence(
        {"mode": "family", "family": "gemm"},
        {"split_k": 4},
        "h100",
        floor_us=8.0,
        measured_us=12.0,
        schedule_hint={"wave_efficiency": 0.2},
        error_report={"summary": {"primary_root_cause": "NONDETERMINISM_OR_RACE"}},
    )
    assert result["verdict"] == "FIX_CORRECTNESS_FIRST"
    assert result["mutated_config"]["split_k"] == 1
