"""Synthetic counts and a no-payload GGUF: no measured latency or acceptance."""

import math
import struct

import pytest

from proofline import advise_gguf_graph, analyze_gguf_generation


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "synthetic.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    return path


def test_equivalent_acceptance_units_and_sources(model):
    # Exactly 625 * (3/5)**j prefixes survive to depth j.
    counts = [0] * 250 + [1] * 150 + [2] * 90 + [3] * 54 + [4] * 81
    drafts = sum(counts) / len(counts)
    opts = dict(spec_tokens=4, gen_len=16)
    for metric, value in (
        ("accepted_drafts_per_round", counts),
        ("accepted_draft_tokens_per_cycle", drafts),
        ("accepted_over_drafted", drafts / 4),
        ("conditional_step_acceptance", 0.6),
        ("emitted_tokens_per_cycle", drafts + 1),
    ):
        acceptance = dict(spec_tokens=4, metric=metric, value=value, window="fixture")
        raw = analyze_gguf_generation(model, acceptance=acceptance, **opts)[
            "speculative"
        ]
        advice = advise_gguf_graph(model, acceptance=acceptance, **opts)
        assert raw == advice["speculative"]
        assert not raw["has_empirical_acceptance"]
        assert raw["expected_accept_tokens"] == pytest.approx(2.3056)
        assert raw["acceptance"]["accepted_draft_tokens_per_cycle"] == pytest.approx(
            1.3056
        )
        assert raw["acceptance"]["cycles"] == (625 if isinstance(value, list) else None)
        assert raw["acceptance"]["window"] == "fixture"
        assert advice["window_model"]["inferred_step_alpha"] == pytest.approx(0.6)
    policy = analyze_gguf_generation(model, **opts)["speculative"]
    assert policy["expected_accept_tokens"] == pytest.approx(3.4)
    assert policy["acceptance"]["conditional_step_acceptance"] is None
    assert policy["acceptance"]["source"] == "POLICY_ASSUMED"


@pytest.mark.parametrize(("mean", "alpha"), [(1, 0), (3.4, None), (5, 1)])
def test_scalar_is_an_assumption_in_both_surfaces(model, mean, alpha):
    report = analyze_gguf_generation(model, spec_tokens=4, expected_accept_tokens=mean)
    advice = advise_gguf_graph(model, spec_tokens=4, mean_accept_len=mean)
    for spec in (report["speculative"], advice["speculative"]):
        assert spec["acceptance"]["source"] == "USER_ASSUMED"
        assert spec["expected_accept_tokens"] == mean
        assert spec["has_empirical_acceptance"] is False
    if alpha is not None:
        assert advice["window_model"]["inferred_step_alpha"] == alpha


@pytest.mark.parametrize(
    "invalid", [math.nan, math.inf, -math.inf, -1, 0, 0.9, 5.1, False, True, "2"]
)
def test_invalid_means_cannot_become_full_acceptance(model, invalid):
    with pytest.raises(ValueError):
        analyze_gguf_generation(model, spec_tokens=4, expected_accept_tokens=invalid)
    with pytest.raises(ValueError):
        advise_gguf_graph(model, spec_tokens=4, mean_accept_len=invalid)


def test_units_and_window_must_be_unambiguous(model):
    entry = dict(spec_tokens=4, metric="accepted_drafts_per_round", value=[0, 4])
    for bad in (
        {"spec_tokens": 3},
        {"value": []},
        {"value": [5]},
        {"value": [True]},
        {"metric": "acceptance"},
        {"unknown": False},
        {"window": 4},
    ):
        with pytest.raises(ValueError):
            analyze_gguf_generation(model, spec_tokens=4, acceptance=entry | bad)
    with pytest.raises(ValueError):
        advise_gguf_graph(model, spec_tokens=4, acceptance=entry, mean_accept_len=3)
    for opts in (
        {"spec_tokens": 0, "acceptance": entry},
        {"spec_tokens": -1},
        {"spec_tokens": 4, "gen_len": 4},
        {"spec_tokens": True},
    ):
        with pytest.raises(ValueError):
            analyze_gguf_generation(model, **opts)
    with pytest.raises(ValueError):
        advise_gguf_graph(model, spec_tokens=4, measured_cycle_ms=math.nan)
