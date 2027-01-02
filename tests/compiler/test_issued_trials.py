"""Run session-issued modules rather than associating a key with any callable."""

from __future__ import annotations

import hashlib
import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest
import torch

import proofline as pl

SPEC = {
    "mode": "einsum",
    "equation": "ab,bc,cd->ad",
    "dim_sizes": {"a": 9, "b": 11, "c": 13, "d": 5},
}


def _issue(directory: Path, device="cpu_avx512"):
    session = pl.OperatorOptSession.create(
        directory / "study.json", SPEC, device, dtype="fp32", max_rel_noise=0
    )
    batch = session.request_batch(2)
    worker = directory / "measure.py"
    worker.write_text(batch["bench_harness_code"], encoding="utf-8")
    return session, batch["proposed_candidates"], runpy.run_path(str(worker))


def _measure(worker, trial, seed=27):
    measure = worker[trial["worker_entry"]]
    row = measure(trial["trial_key"], seed=seed, warmup=1, iters=3)
    return json.loads(json.dumps(row, allow_nan=False))


def test_worker_uses_the_actual_session_entry_and_checks_all_pairs(tmp_path: Path):
    with pl.use_config({"defaults": {"autoopt": {"atol": 1e-4, "rtol": 0}}}):
        session, trials, worker = _issue(tmp_path)
    rng = torch.get_rng_state()
    with torch.inference_mode(), torch.autocast("cpu"):
        rows = [_measure(worker, trial) for trial in trials]
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(rows) == 2
    for row, trial in zip(rows, trials, strict=True):
        assert row["parity_passed"] and row["measured_us"] > 0
        report = row["execution"]
        binding = report["binding"]
        assert (
            binding["source_sha256"]
            == hashlib.sha256(trial["code"].encode()).hexdigest()
        )
        assert binding["entry_point"] == trial["config"]["entry_point"]
        assert binding["tolerances"] == {"atol": 1e-4, "rtol": 0}
        assert binding["shapes"] == [[9, 11], [11, 13], [13, 5]]
        assert report["window"]["checks"] == 5
        assert len(report["window"]["candidate_us"]) == 3
    # Exercise two actual calibrations independent of the host's jitter.
    # A slightly faster second row with an overlapping interval would be
    # correctly skipped even with max_rel_noise=0 (tested in pareto_merge).
    rows.sort(key=lambda row: row["measured_us"])
    first, second = [r["execution"] for r in rows]
    assert first["context"] == second["context"]
    assert first["binding"]["entry_point"] != second["binding"]["entry_point"]
    assert first["binding"]["source_sha256"] == second["binding"]["source_sha256"]

    assert session.observe(rows)["accepted"] == 2
    saved = pl.OperatorOptSession.load(session.state_path)
    assert saved.observe(rows)["accepted"] == 0
    assert [r["execution"] for r in saved.state["trials"]] == [first, second]
    assert not any(r["noisy_skip"] for r in saved.state["trials"])
    assert saved.state["best_candidate_id"] == rows[0]["trial_key"]["candidate_id"]
    assert len(saved.state["calibration"]["ratios"]) == 2
    dispatch = saved.export_dispatch_table()
    winner = saved.export_winner(tmp_path / "winner.py")
    assert winner["entry_point"] == dispatch["fallback"]["config"]["entry_point"]
    for result in (saved.status(), dispatch, winner):
        assert not result["deployment_authorized"]
        assert result["measurement_domain"] == {
            "kind": "generated_cpu_einsum",
            "context": first["context"],
        }

    generator = torch.Generator().manual_seed(27)
    args = [
        torch.randn(shape, generator=generator) for shape in first["binding"]["shapes"]
    ]
    entry = runpy.run_path(winner["path"])[winner["entry_point"]]
    torch.testing.assert_close(
        entry(*args), torch.einsum(SPEC["equation"], *args), atol=1e-4, rtol=0
    )


def test_equal_outputs_and_correct_keys_do_not_bind_an_external_callable(
    tmp_path: Path,
):
    session, (trial, _), worker = _issue(tmp_path)
    key = trial["trial_key"]
    row = worker["benchmark_candidate"](
        torch.neg,
        torch.neg,
        (torch.ones(8),),
        trial_key=key,
        warmup=1,
        iters=3,
        atol=10,
    )
    assert row["parity_passed"] and row["execution"]["tolerances"]["atol"] == 10
    before = session.state_path.read_bytes()
    with pytest.raises(ValueError, match="External callable"):
        session.observe([row])
    del row["execution"]
    with pytest.raises(ValueError, match="regenerate"):
        session.observe([row])
    with pytest.raises(ValueError, match="Trial key"):
        worker["benchmark_trial"]({**key, "session_id": "elsewhere"})
    with pytest.raises(TypeError):
        worker["benchmark_trial"](key, atol=10)
    assert session.state_path.read_bytes() == before
    assert not session.export_dispatch_table()["routes"]
    assert not session.state["calibration"]["ratios"]


def test_issued_key_cannot_start_a_reported_session_without_a_worker_result(
    tmp_path: Path,
):
    session, (trial, _), worker = _issue(tmp_path)
    row = _measure(worker, trial)
    # Even keeping the actual timing and correct parity is not enough. Test
    # the first observation so there is no prior domain to reject a downgrade.
    summary = {
        name: row[name] for name in ("trial_key", "measured_us", "parity_passed")
    }
    before = session.state_path.read_bytes()
    with pytest.raises(ValueError, match="Missing execution record"):
        session.observe([summary])
    with pytest.raises(ValueError, match="Missing execution record"):
        session.record_trial(
            trial["candidate_id"], row["measured_us"], parity_passed=True
        )
    assert session.state_path.read_bytes() == before
    restored = pl.OperatorOptSession.load(session.state_path)
    assert restored.status()["measurement_domain"] is None
    assert not restored.status()["calibration"]["ratios"]
    assert not restored.export_dispatch_table()["routes"]
    with pytest.raises(ValueError, match="No .*winning candidate"):
        restored.export_winner(tmp_path / "unmeasured.py")
    assert not (tmp_path / "unmeasured.py").exists()
    assert restored.observe([row])["receipts"][0]["promoted"]


@pytest.mark.parametrize("change", ["harness", "source", "entry"])
def test_issued_worker_stays_bound_to_every_pending_program(
    tmp_path: Path, change: str
):
    session, (_, trial), _worker = _issue(tmp_path)
    before = session.state_path.read_bytes()
    candidate = session.state["candidates"][trial["candidate_id"]]
    if change == "harness":
        session.state["bench_harness_code"] += "\n# stale worker"
    elif change == "source":
        candidate["code"] += "\n# not issued"
    else:
        candidate["config"]["entry_point"] = "unrelated"
    for read in (session.worker_source, session.request_batch, session.save):
        with pytest.raises(ValueError, match="stale"):
            read()
        assert session.state_path.read_bytes() == before
    session.state_path.write_text(json.dumps(session.state))
    with pytest.raises(ValueError, match="stale"):
        pl.OperatorOptSession.load(session.state_path)


def test_ambiguous_or_incompatible_worker_results_cannot_update_a_batch(tmp_path: Path):
    session, (a, b), worker = _issue(tmp_path)
    first, second = _measure(worker, a), _measure(worker, b)
    before = session.state_path.read_bytes()
    wrong_sample = _measure(worker, b, seed=28)
    manual = {"trial_key": b["trial_key"], "measured_us": 1, "parity_passed": True}
    for extra in (
        wrong_sample,
        manual,
        {**second, "trial_key": a["trial_key"]},
        {**second, "measured_us": second["measured_us"] * 2},
        {**second, "instance_us": {"other": 1}},
    ):
        with pytest.raises(ValueError):
            session.observe([first, extra])
    for section, key, value in (
        ("binding", "entry_point", first["execution"]["binding"]["entry_point"]),
        ("binding", "source_sha256", "0" * 64),
        ("binding", "tolerances", {"rtol": 1, "atol": 1}),
        ("context", "inputs_sha256", []),
        ("window", "checks", 1),
        ("window", "max_norm_violation", 1.01),
        ("window", "candidate_us", [0.1]),
        ("window", "failure", "late error"),
    ):
        inconsistent = deepcopy(second)
        inconsistent["execution"][section][key] = value
        with pytest.raises(ValueError):
            session.observe([first, inconsistent])
    assert session.state_path.read_bytes() == before
    assert session.observe([first])["accepted"] == 1
    loaded = pl.OperatorOptSession.load(session.state_path)
    with pytest.raises(ValueError, match="domains"):
        loaded.observe([manual])
    assert loaded.observe([second])["accepted"] == 1


def test_worker_maxima_require_attaining_pairs_in_the_issued_domain(tmp_path: Path):
    with pl.use_config({"defaults": {"autoopt": {"atol": 1e-4, "rtol": 1e-4}}}):
        session, (trial, _), worker = _issue(tmp_path)
    row = _measure(worker, trial)
    before = session.state_path.read_bytes()
    # Even mutually consistent summaries cannot establish a passing comparison.
    forged = deepcopy(row)
    window = forged["execution"]["window"]
    for field in ("max_abs_diff", "max_rel_diff"):
        forged[field] = window[field] = 100.0
    window["max_norm_violation"] = 0.0
    with pytest.raises(ValueError, match="witness"):
        session.observe([forged])
    for name, value in (
        ("check", 6),
        ("index", 45),
        ("reference", 1.0 + 2**-40),
        ("candidate", 1e10),
    ):
        forged = deepcopy(row)
        forged["execution"]["window"]["witnesses"]["max_abs_diff"][name] = value
        with pytest.raises(ValueError):
            session.observe([forged])
    assert session.state_path.read_bytes() == before
    assert session.observe([row])["accepted"] == 1


def test_three_error_extrema_can_have_different_witnesses():
    from proofline.compiler.tuning.execution import _check_witnesses
    from proofline.compiler.tuning.worker import _compare

    tolerances = {"rtol": 0.01, "atol": 0.25}
    binding = {"output_shape": [3], "dtype": "torch.float32", "tolerances": tolerances}
    window = {"checks": 2, "witnesses": {}}
    ref = torch.tensor([1024.0, 0.0, 1.0])
    first = torch.tensor([1025.0, 0.03125, 1.0])
    second = torch.tensor([1024.0, 0.0, 1.25])
    for i, actual in enumerate((first, second), start=1):
        reason, _, _ = _compare(ref, actual, **tolerances, window=window, check=i)
        assert reason is None
    witnesses = window["witnesses"]
    assert witnesses["max_abs_diff"]["index"] == 0
    assert witnesses["max_rel_diff"]["index"] == 1
    assert witnesses["max_norm_violation"]["index"] == 2
    assert witnesses["max_norm_violation"]["check"] == 2
    _check_witnesses(window, binding)
    # A pair attaining one metric cannot exceed any other claimed maximum.
    window["max_abs_diff"] = 0.03125
    witnesses["max_abs_diff"] = witnesses["max_rel_diff"]
    with pytest.raises(ValueError, match="max_abs_diff"):
        _check_witnesses(window, binding)


def test_cpu_execution_does_not_measure_a_gpu_plan(tmp_path: Path):
    _, trials, worker = _issue(tmp_path, "h100")
    assert all(t["worker_entry"] is None for t in trials)
    with pytest.raises(ValueError, match="No generated trial"):
        worker["benchmark_trial"](trials[0]["trial_key"])
