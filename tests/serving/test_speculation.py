"""Cross-check the stationary model against an independent finite sweep."""

from fractions import Fraction

import pytest

from proofline._native import inference
from proofline.scheduling.tight_bounds import speculative_decoding_exact_bounds
from proofline.serving.certificates import (
    _speculative_exact_bound,
    prove_llm_trajectory_z3,
)
from proofline.serving.models import resolve_llm_config


@pytest.mark.parametrize("cap", [0, 3, 6, 32, 64, 113, 256])
@pytest.mark.parametrize("a, d, c", [(0, 1, 0), (50, 40, 10), (80, 10, 0), (99, 1, 0)])
def test_direct_native_and_trajectory_agree_with_sweep(cap, a, d, c):
    a, d, c = Fraction(a, 100), Fraction(d, 10), Fraction(c, 10)
    v = Fraction(10)
    costs = [(v + g * (d + c)) * (1 - a) / (1 - a ** (g + 1)) for g in range(cap + 2)]
    best = min(range(cap + 1), key=costs.__getitem__)
    truncated = costs[-1] < costs[best]
    direct = speculative_decoding_exact_bounds(a, v, d, c, max_gamma=cap)
    native = inference.speculative_decoding_bounds(
        float(a), 10, float(d), float(c), cap
    )
    model = _speculative_exact_bound(a, v, d, c, cap)
    assert direct["gamma_star"] == best == native.gamma_star == model["optimal_gamma"]
    assert native.max_gamma == model["max_gamma"] == cap
    assert (
        native.search_truncated
        == direct["search_truncated"]
        == model["search_truncated"]
        == truncated
    )
    assert direct["optimal_expected_latency"] == costs[best]
    assert native.optimal_expected_latency == pytest.approx(float(costs[best]))
    assert native.expected_output_tokens == pytest.approx(
        float(direct["expected_output_tokens"])
    )
    assert model["expected_output_tokens"] == pytest.approx(
        native.expected_output_tokens
    )


def test_stationary_answer_and_finite_horizon_are_distinct():
    pytest.importorskip("z3")
    args = dict(
        prompt_len=32, spec_alpha=0.99, spec_draft_ratio=0.01, spec_max_gamma=256
    )
    assert speculative_decoding_exact_bounds(0.99, 10, 0.1)["gamma_star"] == 113
    assert inference.speculative_decoding_bounds(0.99, 10, 0.1).search_truncated
    for n in (0, 1, 4):
        cert = prove_llm_trajectory_z3(
            resolve_llm_config("llama3-8b"), gen_len=n, **args
        )
        spec = cert["speculative_bound"]
        if not n:
            assert spec is None
        else:
            assert spec["optimal_gamma"] == n - 1 and spec["steady_state_gamma"] == 113
            assert (
                spec["horizon_limited"]
                and spec["latency_unit"] == "ps_per_output_token"
            )
            assert spec["expected_output_tokens"] <= n


@pytest.mark.parametrize("value", [True, -0.1, 0, float("nan"), float("inf")])
def test_invalid_draft_costs_fail_before_pricing(value):
    pytest.importorskip("z3")
    with pytest.raises(ValueError, match="spec_draft_ratio"):
        prove_llm_trajectory_z3(
            resolve_llm_config("llama3-8b"), spec_alpha=0.8, spec_draft_ratio=value
        )
    with pytest.raises(ValueError):
        speculative_decoding_exact_bounds(0.8, 10, value)
