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


def serial() -> dict[str, Any]:
    # No proposals or transactions: a direct reference with the same two-symbol dependencies.
    blocks = transaction()["blocks"]
    return {
        "entry": "loop",
        "blocks": {
            "loop": blocks["loop"],
            "choose": blocks["choose"],
            "a": {"op": "emit", "value": "a", "next": "red"},
            "b": {"op": "emit", "value": "b", "next": "blue"},
            "red": blocks["red"],
            "blue": blocks["blue"],
            "done": blocks["done"],
        },
    }


def test_exact_law_and_conservation_against_independent_serial_paths() -> None:
    result = pl.verify_protocol(transaction(), serial(), horizon=4, include_laws=True)
    assert result["status"] == "MATCH" and result["equivalent"] is True
    assert result["total_variation"] == "0" and result["counterexample"] is None
    candidate = result["candidate"]
    assert candidate["status"] == "COMPLETE" and candidate["support"] == 4
    assert (
        candidate["program_revision"]
        == run_protocol(transaction(), horizon=4)["program_revision"]
    )
    assert candidate["program_revision"] != result["reference"]["program_revision"]
    assert candidate["peak_pending"] == 2 and result["reference"]["peak_pending"] == 0
    assert candidate["expected_visits"]["discard"] == "2"
    assert candidate["expected_visits"]["red"] == "2/3"
    assert candidate["expected_symbols"] == {
        "proposed": "4",
        "committed": "2",
        "discarded": "2",
        "direct": "2",
    }
    assert (
        candidate["law"]
        == result["reference"]["law"]
        == [
            {"output": list(word), "mass": mass}
            for word, mass in [
                ("arar", "1/9"),
                ("arbs", "2/9"),
                ("bsar", "2/9"),
                ("bsbs", "4/9"),
            ]
        ]
    )
    assert (
        pl.verify_protocol(transaction(), serial(), horizon=0, max_steps=2)[
            "equivalent"
        ]
        is True
    )


def test_identical_per_position_marginals_can_have_disjoint_support() -> None:
    ref = serial()
    blocks = ref["blocks"]
    blocks["choose"]["choices"] = {"a": "1/2", "b": "1/2"}
    blocks["red"]["value"], blocks["blue"]["value"] = "a", "b"
    wrong = deepcopy(ref)
    wrong["blocks"]["red"]["value"], wrong["blocks"]["blue"]["value"] = "b", "a"
    result = pl.verify_protocol(wrong, ref, horizon=4)
    assert result["status"] == "MISMATCH" and result["equivalent"] is False
    assert result["total_variation"] == "1"
    assert result["counterexample"] == {
        "prefix": ["a", "a"],
        "candidate_mass": "0",
        "reference_mass": "1/2",
    }


def test_a_single_rare_bad_state_blocks_equivalence_and_reports_a_path() -> None:
    bad = transaction()
    bad["blocks"]["choose"]["choices"] = {
        "a": "1/100000000000000000",
        "b": "99999999999999999/100000000000000000",
    }
    bad["blocks"]["a"]["next"] = "apply"
    assert run_protocol(bad, horizon=2)["status"] == "HALTED"
    result = pl.verify_protocol(bad, serial(), horizon=2)
    assert result["status"] == "INVALID"
    assert result["equivalent"] is result["total_variation"] is None
    fault = result["candidate"]
    assert fault["trace"] == ["loop", "choose", "a", "apply"]
    assert fault["state_mass"] == "1/100000000000000000"
    assert fault["state"]["pending"] == ["a"] and fault["state"]["approved"] == 0
    assert "law" not in fault and "expected_symbols" not in fault
    assert (
        pl.verify_protocol(serial(), bad, horizon=2)["reference"]["status"] == "INVALID"
    )
    bad["blocks"]["choose"]["choices"] = {"a": 0, "b": 1}
    assert pl.verify_protocol(bad, serial(), horizon=2)["status"] == "MISMATCH"


def test_frontier_merges_require_equal_authorizations_and_pending_symbols() -> None:
    x = transaction()
    blocks = x["blocks"]
    blocks["tail"]["next"] = "split"
    blocks["split"] = {"op": "draw", "choices": {"test": "1/2", "skip": "1/2"}}
    blocks["skip"] = {
        "op": "branch",
        "field": "first_pending",
        "equals": "a",
        "yes": "apply",
        "no": "test",
    }
    report = pl.verify_protocol(x, serial(), horizon=2)
    assert report["candidate"]["state_mass"] == "1/6"
    assert report["candidate"]["state"]["pending"] == ["a", "never"]
    assert report["candidate"]["trace"][-2:] == ["skip", "apply"]


def test_partial_termination_cannot_be_normalized_as_success() -> None:
    immediate = {"entry": "done", "blocks": {"done": {"op": "halt"}}}
    mixed = {
        "entry": "draw",
        "blocks": {
            "draw": {"op": "draw", "choices": {"done": "1/2", "loop": "1/2"}},
            "loop": {"op": "draw", "choices": {"loop": 1}},
            "done": {"op": "halt"},
        },
    }
    for kwargs, reason in [
        ({"max_steps": 8}, "step_limit"),
        ({"max_transitions": 3}, "transition_limit"),
    ]:
        result = pl.verify_protocol(
            mixed, immediate, horizon=0, include_laws=True, **kwargs
        )
        assert result["status"] == result["candidate"]["status"] == "INCONCLUSIVE"
        assert result["equivalent"] is None and result["total_variation"] is None
        assert (
            result["candidate"]["reason"] == reason and "law" not in result["candidate"]
        )
    # Nearly sure termination is not a certificate under these finite limits.
    mixed["blocks"]["loop"]["choices"] = {
        "done": "99999999999999999/100000000000000000",
        "loop": "1/100000000000000000",
    }
    limit = pl.verify_protocol(immediate, mixed, horizon=0)
    assert (
        limit["reference"]["reason"] == "rational_limit" and limit["equivalent"] is None
    )
    mixed["blocks"]["loop"]["choices"] = {"done": 1}
    result = pl.verify_protocol(
        mixed, immediate, horizon=0, include_laws=True, max_steps=3, max_transitions=5
    )
    assert result["candidate"]["law"] == [{"output": [], "mass": "1"}]
    assert result["candidate"]["transitions"] == 5 and result["equivalent"] is True
    for kwargs in (
        {"max_transitions": True},
        {"max_transitions": 0},
        {"include_laws": 1},
    ):
        with pytest.raises(ValueError):
            pl.verify_protocol(mixed, immediate, horizon=0, **kwargs)


def test_direct_redraw_is_biased_even_with_identical_acceptance_and_no_state_faults() -> (
    None
):
    from examples.protocols import single

    correct = pl.verify_protocol(**single(), include_laws=True)
    wrong = pl.verify_protocol(**single(redraw=True), include_laws=True)
    assert correct["status"] == "MATCH" and wrong["status"] == "MISMATCH"
    assert (
        wrong["candidate"]["expected_symbols"]
        == correct["candidate"]["expected_symbols"]
    )
    assert wrong["candidate"]["expected_symbols"]["committed"] == "3/5"
    assert wrong["candidate"]["law"] == [
        {"output": ["A"], "mass": "11/25"},
        {"output": ["B"], "mass": "21/50"},
        {"output": ["C"], "mass": "7/50"},
    ]
    assert wrong["counterexample"] == {
        "prefix": ["A"],
        "candidate_mass": "11/25",
        "reference_mass": "3/5",
    }
    assert wrong["total_variation"] == "4/25"


def test_joint_and_sequential_checks_have_different_commit_structures() -> None:
    from examples.protocols import two_drafts

    sequential, joint = [
        pl.verify_protocol(**two_drafts(joint=mode), include_laws=True)
        for mode in (False, True)
    ]
    assert sequential["status"] == joint["status"] == "MATCH"
    assert sequential["reference"] == joint["reference"]
    assert (
        sequential["candidate"]["program_revision"]
        != joint["candidate"]["program_revision"]
    )
    assert sequential["candidate"]["expected_symbols"]["committed"] == "7/8"
    assert joint["candidate"]["expected_symbols"]["committed"] == "1"
    assert sequential["candidate"]["expected_visits"]["drop0"] == "1/8"
    assert joint["candidate"]["expected_visits"]["finish_commit"] == "1/2"
    # Recompute all paths directly from the three independent conditional tables.
    for report in (sequential, joint):
        law = report["candidate"]["law"]
        assert len(law) == 8
        for row in law:
            a, b, c = map(int, row["output"])
            first = (1, 3)[a]
            second = ((1, 3), (2, 2))[a][b]
            third = ((1, 4), (3, 2))[b][c]
            assert Fraction(row["mass"]) == Fraction(first * second * third, 4 * 4 * 5)

    # Disjoint support: both guesses are always discarded, even if a later
    # conditional row would have a perfect match. No division by zero.
    for mode in (False, True):
        request = two_drafts(joint=mode, first=Fraction(1), draft=Fraction(0))
        report = pl.verify_protocol(**request)
        assert (
            report["equivalent"]
            and report["candidate"]["expected_symbols"]["discarded"] == "2"
        )
