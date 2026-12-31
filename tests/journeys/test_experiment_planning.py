"""An experiment proposal is not a measurement, and a preview spends nothing."""

from pathlib import Path

import pytest

import proofline as pl
from proofline.source import compile_files


def _run(**limits):
    subject = pl.SemanticInput(
        compile_files(
            Path(__file__).resolve().parents[2] / "examples/physical/model.py"
        ),
        entry="Projection",
        inputs=["x=129,17:fp16", "weight=17,67:fp16"],
    )
    study = pl.Engine("h100").study(subject, region=0, budget=pl.SearchBudget(**limits))
    return study.research(via="einsum")


def test_coverage_accounts_for_repeated_questions_and_local_capabilities():
    run = _run(max_trials=2, gpu_seconds=0, cost_usd=0)
    a, b, matrix = run.ids
    plan = run.propose(2)
    assert run.propose(2) == plan
    assert plan["domain"] == "local_cpu"
    assert [x["candidate_id"] for x in plan["proposed"]] == [a, b]
    assert len(plan["proposed"][0]["new_questions"]) == 3
    # For a single matrix both trees have the same arithmetic and dispatch.
    assert len(plan["proposed"][1]["new_questions"]) == 1
    assert plan["excluded"][matrix] == ["no_local_executor"]
    assert plan["before"]["trials"] == 2 and plan["after"]["trials"] == 0
    assert run.trials_used == 0

    run.execute(a, seed=27, warmup=1, iters=3)
    next_step = run.propose(2)
    assert next_step["excluded"][a] == ["already_timed"]
    assert next_step["proposed"][0]["candidate_id"] == b
    run.verify(b)
    assert run.propose()["stop_reason"] == "trial_budget"
    assert run.trials_used == 2


def test_exact_aggregate_reservations_cover_more_than_one_backend():
    run = _run(max_trials=3, gpu_seconds=0.3, cost_usd=0.03)
    a, b, matrix = run.ids
    quotes = {
        a: pl.TrialQuote(gpu_seconds=0.1, cost_usd=0.01),
        b: pl.TrialQuote(gpu_seconds=0.1, cost_usd=0.01),
        matrix: pl.TrialQuote(gpu_seconds=0.2, cost_usd=0.02),
    }
    preview = run.propose(2, quotes=quotes)
    # The model ties all three. A different backend adds a dispatch question.
    assert [row["candidate_id"] for row in preview["proposed"]] == [a, matrix]
    assert not preview["reserved"]
    booked = run.propose(2, quotes=quotes, reserve=True)
    assert booked["proposal_id"] == preview["proposal_id"] and booked["reserved"]
    assert booked["after"] == {"trials": 1, "gpu_seconds": 0, "cost_usd": 0}
    more = run.propose(quotes=quotes, reserve=True)
    assert not more["proposed"] and not more["reserved"]
    assert more["before"] == more["after"] == booked["after"]
    assert more["excluded"][matrix] == ["already_reserved"]
    assert more["excluded"][b] == ["gpu_seconds_budget", "cost_usd_budget"]
    assert not run.trials_used
    assert not any(e.kind.startswith("measured") for e in run.inspect(a).evidence)
    run.execute(a, warmup=0, iters=2)
    with pytest.raises(ValueError, match="Trial budget"):
        run.verify(b)


def test_scarce_resource_changes_batch_and_rejected_quotes_spend_nothing():
    run = _run(max_trials=4, gpu_seconds=1, cost_usd=0.05)
    a, b, matrix = run.ids
    small = pl.TrialQuote(gpu_seconds=0.25, cost_usd=0.02)
    large = pl.TrialQuote(gpu_seconds=1, cost_usd=0.05)
    quotes = {a: large, b: small, matrix: small}
    plan = run.propose(2, quotes=quotes)
    assert [row["candidate_id"] for row in plan["proposed"]] == [b, matrix]
    assert plan["excluded"][a] == ["gpu_seconds_budget", "cost_usd_budget"]
    assert plan["after"]["cost_usd"] == 0.01
    for kw in (
        {},
        {"quotes": {a: small, "unknown": small}},
        {"quotes": quotes, "limit": 0},
        {"quotes": {b: pl.TrialQuote(gpu_seconds=0, cost_usd=0)}},
    ):
        with pytest.raises(ValueError):
            run.propose(reserve=True, **kw)
    with pytest.raises(TypeError):
        run.propose(quotes={a: small, matrix: {}}, reserve=True)
    assert run.propose(2, quotes=quotes) == plan


@pytest.mark.parametrize("value", [True, -1, float("inf"), float("nan")])
def test_invalid_quote_is_never_an_unlimited_resource(value):
    with pytest.raises(ValueError):
        pl.TrialQuote(gpu_seconds=value, cost_usd=0)
    with pytest.raises(ValueError):
        pl.TrialQuote(gpu_seconds=1, cost_usd=value)
