"""AutoOpt can price complete DAG hypotheses, not rejection diagnostics."""

from __future__ import annotations

import json

import pytest

import proofline as pl
from proofline.config import use_config


def test_both_offers_identify_the_priced_dag_and_launch_regime(tmp_path):
    spec = {"mode": "egraph", "preset": "mla_decode"}
    with use_config({"defaults": {"discover": {"batch_tokens": 9}}}):
        report = pl.discover_egraph_rewrites("mla_decode", "h100", dtype="bf16")
        plan = pl.auto_optimize_operator(spec, "h100", dtype="bf16")
        session = pl.OperatorOptSession.create(
            tmp_path / "s.json", spec, "h100", dtype="bf16"
        )
    assert report["rejected_candidates"]
    trials = session.next_batch(8)
    assert len(trials) == plan["n_surviving"] == 2
    assert plan["spec"]["batch_tokens"] == 9 and plan["spec"]["eval_mode"] is True
    rejected = [
        r
        for r in plan["pruned_candidates"]
        if r["candidate_id"].startswith("egraph_alt_")
    ]
    assert len(rejected) == len(report["rejected_candidates"])
    for row in rejected:
        assert "NO_EXTRACTED_DAG" in row["prune_reasons"]
        assert row["predicted_wall_us"] is None
        assert row["candidate_id"] not in plan["bench_harness_code"]
    assert len({r["config"]["path_revision"] for r in trials}) == 2
    for row in trials:
        reference = row["candidate_id"] == "egraph_baseline"
        expected = report["baseline" if reference else "discovered"]
        assert (
            row["config"]["dag"]
            == report["baseline_dag" if reference else "selected_dag"]
        )
        assert row["backend"] == "model" and row["requires_external_implementation"]
        assert (
            row["worker_entry"] is row["code"] is row["predicted_occupancy_pct"] is None
        )
        assert row["launch_mode"] == expected["launch_mode"]
        assert row["predicted_wall_us"] == expected["wall_us"]
        assert row["stability"] == expected["stability"]
        assert row["cost_basis"]["kernels"] == expected["kernels"]
        assert row["cost_basis"]["steps"] == expected["steps"]
        assert row["config"]["actions"] == [s["action"] for s in expected["steps"]]
        assert row["config"]["path_revision"] == row["config"]["dag"]["revision"]
        if not reference:
            sample = row["cost_basis"]["extraction_witness"]
            assert sample == report["extraction_witness"]
            assert sample["selected_revision"] == row["config"]["path_revision"]
    assert (
        plan["discovery_summary"]["joint_search"]
        == report["egraph_stats"]["joint_search"]
    )
    assert (
        plan["discovery_summary"]["numerical_equivalence_witness"]
        == report["numerical_equivalence_witness"]
    )
    cid = trials[0]["candidate_id"]
    assert session.record_trial(cid, 10, parity_passed=True)["promoted"]
    resumed = pl.OperatorOptSession.load(session.state_path)
    assert resumed.status()["best_speedup_baseline_source"] == "modeled_input_dag"
    assert not resumed.status()["winning_code_available"]
    with pytest.raises(ValueError, match="no generated"):
        resumed.export_winner(tmp_path / "winner.py")
    route = resumed.export_dispatch_table()["routes"]["default"]
    assert route["config"]["dag"] == trials[0]["config"]["dag"]
    assert route["config"]["requires_external_implementation"]
    old = json.loads(session.state_path.read_text())
    old["candidates"][cid]["backend"] = "triton"
    session.state_path.write_text(json.dumps(old))
    assert (
        pl.OperatorOptSession.load(session.state_path).status()["stop_status"]
        == "REISSUE_REQUIRED"
    )


def test_standalone_bias_is_an_experiment_not_a_zero_launch_view():
    spec = {
        "mode": "egraph",
        "expr": "X + b",
        "tensors": {
            "X": {"shape": [64, 64]},
            "b": {"shape": [64], "const": True},
        },
    }
    plan = pl.auto_optimize_operator(spec, "h100", dtype="w4a16")
    (row,) = plan["surviving_candidates"]
    assert row["cost_basis"]["kernels"] == 1
    assert row["cost_basis"]["hbm_bytes"] == 16416
    assert plan["model_floor_us"] == row["predicted_wall_us"] > 0
    assert row["requires_external_implementation"] and row["code"] is None


def test_a_saved_dag_without_its_schedule_must_be_reissued(tmp_path):
    spec = {
        "mode": "egraph",
        "expr": "X @ W + b",
        "tensors": {
            "X": {"shape": [2, 4]},
            "W": {"shape": [4, 8]},
            "b": {"shape": [8], "const": True},
        },
    }
    path = tmp_path / "share.json"
    session = pl.OperatorOptSession.create(path, spec, "h100")
    (row,) = session.next_batch()
    assert row["config"]["actions"][-1] == "epilogue"
    session.record_trial(row["candidate_id"], 10, parity_passed=True)
    saved = json.loads(path.read_text())
    del saved["candidates"][row["candidate_id"]]["config"]["actions"]
    path.write_text(json.dumps(saved))
    restored = pl.OperatorOptSession.load(path)
    assert restored.status()["stop_status"] == "REISSUE_REQUIRED"
    assert restored.status()["n_trials"] == 0
    assert restored.next_batch()[0]["config"]["actions"] == row["config"]["actions"]


def test_two_schedules_of_one_dag_have_distinct_trial_bindings(tmp_path):
    spec = {
        "mode": "egraph",
        "expr": "(X @ W + b) + (X @ W + c)",
        "tensors": {
            "X": {"shape": [64, 64]},
            "W": {"shape": [64, 64], "const": True},
            "b": {"shape": [64], "const": True},
            "c": {"shape": [64], "const": True},
        },
    }
    with use_config({"catalogs": {"algebra": {"egraph": {"max_schedule_trials": 3}}}}):
        plan = pl.auto_optimize_operator(spec, "h100", dtype="bf16")
        session = pl.OperatorOptSession.create(
            tmp_path / "same.json", spec, "h100", dtype="bf16"
        )
    assert plan["discovery_summary"]["schedule_search"]["complete"]
    fast, base = session.next_batch(8)
    assert fast["config"]["dag"] == base["config"]["dag"]
    assert fast["config"]["actions"].count("epilogue") == 2
    assert base["config"]["actions"].count("epilogue") == 0
    assert fast["config_signature"] != base["config_signature"]
    assert fast["predicted_wall_us"] < base["predicted_wall_us"]
    assert fast["cost_basis"]["flops"] > base["cost_basis"]["flops"]
    assert session.record_trial(fast["candidate_id"], 100, parity_passed=True)[
        "promoted"
    ]
    restored = pl.OperatorOptSession.load(session.state_path)
    route = restored.export_dispatch_table()["routes"]["default"]
    assert route["config"] == fast["config"]


def test_same_dag_is_not_a_second_trial_and_labels_are_not_operator_ids():
    spec = {
        "mode": "egraph",
        "expr": "X @ W + X @ W",
        "tensors": {k: {"shape": [8, 8], "label": "same"} for k in ("X", "W")},
    }
    with use_config({"catalogs": {"algebra": {"egraph": {"enabled_rules": []}}}}):
        plan = pl.auto_optimize_operator(spec, "h100")
    (row,) = plan["surviving_candidates"]
    assert row["cost_basis"]["kernels"] == 2
    terms = row["config"]["dag"]["terms"]
    assert [t["symbol"] for t in terms[:2]] == ["X", "W"]
    assert terms[-1]["inputs"] == [2, 2]
    assert "DUPLICATE_CONFIG" in plan["pruned_candidates"][0]["prune_reasons"]


def test_failed_identity_check_cannot_supply_a_floor_or_trial(monkeypatch):
    from proofline.discovery import egraph

    monkeypatch.setattr(egraph, "check_extraction", lambda *args: {"verified": False})
    spec = {
        "mode": "egraph",
        "expr": "(X @ A) @ B",
        "tensors": {
            "X": {"shape": [256, 16]},
            "A": {"shape": [16, 256]},
            "B": {"shape": [256, 16]},
        },
    }
    without = pl.auto_optimize_operator(spec, "h100", verify_numeric=False)
    assert without["predicted_max_speedup_x"] > 1
    assert (
        without["discovery_summary"]["numerical_equivalence_witness"]["verified"]
        is None
    )
    plan = pl.auto_optimize_operator(
        spec, "h100", verify_numeric=True, max_candidates=1
    )
    (row,) = plan["surviving_candidates"]
    assert row["candidate_id"] == "egraph_baseline"
    assert (
        plan["model_floor_us"]
        == plan["predicted_best_wall_us"]
        == plan["baseline_wall_us"]
    )
    assert any(
        "IDENTITY_SAMPLE_FAILED" in x["prune_reasons"]
        for x in plan["pruned_candidates"]
    )


def test_a_passing_preset_example_cannot_rescue_the_extraction(monkeypatch):
    from proofline.discovery import egraph

    monkeypatch.setattr(egraph, "check_extraction", lambda *args: {"verified": False})
    plan = pl.auto_optimize_operator({"mode": "egraph", "preset": "mla_decode"}, "h100")
    assert plan["discovery_summary"]["numerical_equivalence_witness"]["verified"]
    assert plan["discovery_summary"]["extraction_witness"]["verified"] is False
    assert [c["candidate_id"] for c in plan["surviving_candidates"]] == [
        "egraph_baseline"
    ]


def test_missing_operands_do_not_turn_into_an_unrelated_preset(tmp_path):
    for key, value in (("expr", "A @ B"), ("tensors", {"A": {"shape": [4, 4]}})):
        with pytest.raises(ValueError, match="expr.*tensors"):
            pl.auto_optimize_operator({"mode": "egraph", key: value}, "h100")
    spec = {"mode": "egraph", "expr": "X.T", "tensors": {"X": {"shape": [5, 4]}}}
    plan = pl.auto_optimize_operator(spec, "h100")
    assert not plan["surviving_candidates"] and plan["predicted_best_wall_us"] is None
    assert plan["predicted_max_speedup_x"] is plan["model_floor_us"] is None
    session = pl.OperatorOptSession.create(tmp_path / "empty.json", spec, "h100")
    assert session.request_batch()["stop_status"] == "NO_ELIGIBLE_CANDIDATES"
    status = pl.OperatorOptSession.load(session.state_path).status()
    assert status["model_floor_us"] is None and status["n_trials"] == 0
    assert "NO_ELIGIBLE_CANDIDATES" in pl.format_autoopt_report(status)
    assert "no eligible" in pl.format_autoopt_report(plan)
    with pytest.raises(ValueError, match="eval_mode"):
        pl.auto_optimize_operator({**spec, "eval_mode": "false"}, "h100")
    with pytest.raises(ValueError, match="const"):
        pl.auto_optimize_operator(
            {**spec, "tensors": {"X": {"shape": [5, 4], "const": "false"}}}, "h100"
        )
    limited = pl.auto_optimize_operator(
        {"mode": "egraph", "preset": "lora_linear"}, "h100", max_rel_error=1e-10
    )
    assert not limited["surviving_candidates"]
    assert all(x["prune_reasons"] for x in limited["pruned_candidates"])
