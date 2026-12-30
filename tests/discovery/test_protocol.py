"""Execute finite protocols without models, a solver or an accelerator."""

import random
from copy import deepcopy
from fractions import Fraction
from typing import Any

import pytest

import proofline as pl
from proofline.discovery import run_protocol


def transaction() -> dict[str, Any]:
    # Keep one candidate, discard its suffix, and resample conditioned on the
    # committed value. Each four-symbol execution goes around the loop twice.
    return {
        "entry": "loop",
        "blocks": {
            "loop": {
                "op": "branch",
                "field": "remaining",
                "equals": 0,
                "yes": "done",
                "no": "choose",
            },
            "choose": {"op": "draw", "choices": {"b": "2/3", "a": "1/3"}},
            "a": {"op": "propose", "value": "a", "next": "tail"},
            "b": {"op": "propose", "value": "b", "next": "tail"},
            "tail": {"op": "propose", "value": "never", "next": "test"},
            "test": {"op": "verify", "count": 1, "next": "apply"},
            "apply": {"op": "commit", "next": "discard"},
            "discard": {"op": "rollback", "next": "read"},
            "read": {
                "op": "branch",
                "field": "last",
                "equals": "a",
                "yes": "red",
                "no": "blue",
            },
            "red": {"op": "emit", "value": "r", "next": "loop"},
            "blue": {"op": "emit", "value": "s", "next": "loop"},
            "done": {"op": "halt"},
        },
    }


def test_replay_prefix_commit_and_rollback_without_rewinding_randomness() -> None:
    original = transaction()
    machine = deepcopy(original)
    before = random.getstate()
    results = set()
    for seed in range(24):
        trace = run_protocol(machine, seed=seed, horizon=4)
        assert (
            trace["status"] == "HALTED"
            and trace["pending"] == []
            and not trace["approved"]
        )
        assert (
            trace["trace"].count("apply")
            == trace["trace"].count("discard")
            == trace["draws"]
            == 2
        )
        rng = random.Random(seed)
        expected = "".join("ar" if rng.randrange(3) == 0 else "bs" for _ in range(2))
        assert trace["output"] == list(expected)
        results.add(expected)
        reordered = transaction()
        reordered["blocks"]["choose"]["choices"] = {"a": Fraction(1, 3), "b": "4/6"}
        assert pl.run_protocol(reordered, seed=seed, horizon=4) == trace
    assert machine == original and random.getstate() == before and len(results) == 4
    assert run_protocol(machine, horizon=0)["trace"] == ["loop", "done"]
    short = run_protocol(machine, horizon=4, max_steps=6)
    assert short["status"] == "INCONCLUSIVE" and short["output"] == ["b"]
    assert short["pending"] == ["never"] and short["approved"] == 0
    assert run_protocol(machine, horizon=1)["status"] == "INVALID"


@pytest.mark.parametrize(
    ("label", "patch", "message"),
    [
        ("tail", {"next": "apply"}, "live verification"),
        ("test", {"count": 3}, "sufficient length"),
        ("test", {"next": "test"}, "unverified"),
        ("test", {"next": "discard"}, "live verification"),
        ("test", {"next": "tail"}, "extend"),
        ("apply", {"next": "read"}, "clean state"),
        ("apply", {"next": "done"}, "clean state"),
        ("test", {"count": 2}, "tentative state"),
    ],
)
def test_state_violations_are_not_successes(
    label: str, patch: dict, message: str
) -> None:
    machine = transaction()
    machine["blocks"][label].update(patch)
    if patch.get("next") == "discard":
        machine["blocks"]["discard"]["next"] = (
            "apply"  # old authorization is stale after rollback
        )
    result = run_protocol(machine, horizon=4)
    assert result["status"] == "INVALID" and message in result["reason"]
    assert result["pc"] == result["trace"][-1]


@pytest.mark.parametrize(
    "invalid", [0.5, True, "-1/2", "1/0", "NaN", "0.5", "1/4", "2/3"]
)
def test_draws_must_be_exact_and_conserve_mass(invalid: object) -> None:
    machine = transaction()
    machine["blocks"]["choose"]["choices"]["a"] = invalid
    with pytest.raises(ValueError, match="probabilit"):
        run_protocol(machine, horizon=4)


def test_reject_invalid_control_flow_even_when_unreachable() -> None:
    for block in [
        {"op": "commit", "next": "unknown"},
        {"op": "halt", "extra": "silent"},
        {"op": "draw", "choices": {"done": 1, "unknown": 0}},
        {"op": "branch", "field": "future", "equals": 2, "yes": "done", "no": "done"},
        {"op": "verify", "count": True, "next": "done"},
        {"op": "call", "name": "execute"},
    ]:
        machine = transaction()
        machine["blocks"]["bad"] = block
        with pytest.raises(ValueError):
            run_protocol(machine, horizon=0)
    for kwargs in (
        {"horizon": -1},
        {"horizon": True},
        {"horizon": 0, "max_steps": 0},
        {"horizon": 0, "seed": -1},
    ):
        with pytest.raises(ValueError):
            run_protocol(transaction(), **kwargs)
