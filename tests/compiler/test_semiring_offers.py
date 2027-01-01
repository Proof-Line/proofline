"""A scan cost recipe, a generated prototype and a measured implementation differ."""

from __future__ import annotations

import json

import pytest

import proofline as pl
from proofline.config import use_config


def _spec(kind="mamba2", **kw):
    return {"mode": "semiring", "kind": kind, **kw}


def test_infeasible_scan_does_not_use_the_only_candidate_slot(tmp_path):
    spec = _spec(seq_len=2)
    with use_config(
        {
            "catalogs": {
                "recurrence_costs": {
                    "chunked": {
                        "work": 0,
                        "traffic": 0,
                        "overhead_us": 0,
                        "scratch": 1e14,
                    },
                    "blelloch": {
                        "work": 0,
                        "traffic": 0,
                        "overhead_us": 0,
                        "scratch": 1e14,
                    },
                }
            }
        }
    ):
        scan = pl.analyze_semiring_and_recurrence("mamba2", "h100", seq_len=2)
        plan = pl.auto_optimize_operator(spec, "h100", max_candidates=1)
        session = pl.OperatorOptSession.create(tmp_path / "scan.json", spec, "h100")

    (winner,) = plan["surviving_candidates"]
    assert (
        winner["strategy"]
        == scan["recommended_algorithm"]
        == "sequential_persistent_megakernel"
    )
    assert winner["predicted_wall_us"] == plan["model_floor_us"] > 0
    impossible = {r["algorithm"] for r in scan["algorithms"] if not r["feasible"]}
    rejected = [
        row for row in plan["pruned_candidates"] if row["strategy"] in impossible
    ]
    assert len(rejected) == len(impossible) == 2
    assert all("INFEASIBLE_SCAN" in r["prune_reasons"] for r in rejected)
    assert all(r["cost_basis"]["scratch_bytes"] == 1e14 for r in rejected)
    batch = session.request_batch(8)
    assert {r["strategy"] for r in batch["proposed_candidates"]}.isdisjoint(impossible)
    assert all(r["candidate_id"] not in batch["bench_harness_code"] for r in rejected)


def test_scan_catalog_tracks_actual_regimes_and_only_modeled_resources():
    with use_config(
        {"catalogs": {"recurrence_costs": {"sequential": {"scratch": 1e9}}}}
    ):
        for device in ("cpu_avx512", "h100"):
            kw = dict(seq_len=32, hidden_dim=128, state_dim=16)
            scan = pl.analyze_semiring_and_recurrence(
                "mamba2", device, dtype="fp32", **kw
            )
            plan = pl.auto_optimize_operator(_spec(**kw), device, dtype="fp32")
            expected = {r["algorithm"]: r for r in scan["algorithms"] if r["feasible"]}
            offers = {r["strategy"]: r for r in plan["surviving_candidates"]}
            assert offers.keys() == expected.keys()
            assert ("sequential_cuda_graph" in offers) == (device == "h100")
            for strategy, row in offers.items():
                price = expected[strategy]
                assert row["predicted_wall_us"] == price["wall_us"]
                assert row["launch_mode"] == (price["launch_mode"] or price["scheme"])
                assert row["cost_basis"]["scratch_bytes"] == price["scratch_bytes"]
                assert (
                    row["regs_per_thread"] is None
                    and row["predicted_occupancy_pct"] is None
                )
                assert "physical_features" not in row
            assert "user-supplied" in pl.format_autoopt_report(plan)


def test_failed_affine_witness_is_not_a_nonlinear_workload():
    with use_config(
        {"catalogs": {"algebra": {"recurrence": {"associativity_tolerance": 1e-30}}}}
    ):
        plan = pl.auto_optimize_operator(_spec(), "h100")
    assert all(
        r["strategy"].startswith("sequential_") for r in plan["surviving_candidates"]
    )
    assert plan["predicted_best_wall_us"] == plan["model_floor_us"]
    rejected = plan["pruned_candidates"]
    assert len(rejected) == 2
    assert all("ASSOCIATIVITY_SAMPLE_FAILED" in r["prune_reasons"] for r in rejected)


def test_serial_plan_does_not_substitute_a_different_recurrent_kernel():
    # This chain cannot fuse under the nonlinear scratch policy.
    kw = dict(seq_len=385, hidden_dim=8192, batch=12)
    report = pl.analyze_semiring_and_recurrence(
        "nonlinear_recurrence", "h100", dtype="bf16", **kw
    )
    launch = report["launch_plan"]
    assert launch["recommended_regime"] != "persistent_megakernel"
    plan = pl.auto_optimize_operator(
        _spec("nonlinear_recurrence", **kw), "h100", dtype="bf16"
    )
    best = plan["surviving_candidates"][0]
    assert best["strategy"] == best["launch_mode"] == launch["recommended_regime"]
    assert best["predicted_wall_us"] == launch["recommended_wall_us"]
    assert best["code"] is None and best["cost_basis"]["depth"] == 385


@pytest.mark.parametrize("kind", ["mamba2", "nonlinear_recurrence", "online_monoid"])
def test_reported_recipes_cannot_export_unrelated_source(tmp_path, kind):
    path = tmp_path / "study.json"
    with use_config(
        {"defaults": {"discover": {"seq_len": 385, "semiring_hidden": 128}}}
    ):
        session = pl.OperatorOptSession.create(path, _spec(kind), "h100")
    rows = session.next_batch(8)
    assert len(rows) >= 2
    for row in rows:
        assert row["requires_external_implementation"] and row["backend"] == "model"
        assert row["worker_entry"] is row["code"] is None
        assert not row.get("ast_valid") and not row["config"].get("entry_point")
    cid = rows[0]["candidate_id"]
    result = session.record_trial(cid, 500.0, parity_passed=True)
    assert result["promoted"] and result["measurement_domain"] == {"kind": "reported"}
    restored = pl.OperatorOptSession.load(path)
    assert restored.state["spec"]["seq_len"] == 385
    assert restored.state["spec"]["hidden_dim"] == 128
    assert restored.status()["best_candidate_id"] == cid
    assert not restored.status()["winning_code_available"]
    assert restored.export_dispatch_table()["fallback"]["config"][
        "requires_external_implementation"
    ]
    with pytest.raises(ValueError, match="no generated"):
        restored.export_winner(tmp_path / "winner.py")

    # Legacy v3 scan sessions could export an arbitrary scaffold with this status.
    old = json.loads(path.read_text())
    old["candidates"][cid]["code"] = "raise RuntimeError('never execute saved code')"
    path.write_text(json.dumps(old))
    retired = pl.OperatorOptSession.load(path)
    assert retired.status()["stop_status"] == "REISSUE_REQUIRED"
    assert not retired.export_dispatch_table()["routes"]
    assert retired.status()["calibration"]["ratios"] == []
    assert retired.state["quarantine"] == old
    assert retired.next_batch(1)[0]["trial_key"]["session_id"] != old["session_id"]
