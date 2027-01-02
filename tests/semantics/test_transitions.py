"""The finite-state checker must work without protocol instructions or Torch."""

from fractions import Fraction
from itertools import product
from math import comb

import pytest

from proofline.optimization.transitions import (
    MAX_RATIONAL_BITS,
    TransitionFault,
    explore_law,
)


def test_counting_loop_merges_equal_states_not_equal_control_positions() -> None:
    # n draws without building all 2**n histories. The machine needs the
    # count as state, but a caller can choose to observe only the parity.
    n = 24
    half = Fraction(1, 2)

    def draw(state):
        i, count = state
        if i == n:
            return ()
        return ((half, (i + 1, count)), (half, (i + 1, count + 1)))

    options = {"max_steps": n + 1, "max_transitions": (n + 1) ** 2}
    flow = explore_law((0, 0), draw, lambda state: state[1], **options)
    assert flow.law == {k: Fraction(comb(n, k), 2**n) for k in range(n + 1)}
    assert flow.transitions == options["max_transitions"]
    parity = explore_law((0, 0), draw, lambda state: state[1] % 2, **options)
    assert parity.law == {0: half, 1: half}


def test_observable_history_distinguishes_equal_terminal_states() -> None:
    def step(state):
        counter, writes = state
        if len(writes) == 3:
            return ()
        return tuple(
            (Fraction(1, 2), (counter + x, writes + (counter + x,))) for x in (-1, 1)
        )

    result = explore_law(
        (0, ()), step, lambda state: state[1], max_steps=4, max_transitions=22
    )
    expected = {
        (x, x + y, x + y + z): Fraction(1, 8) for x, y, z in product((-1, 1), repeat=3)
    }
    assert result.status == "COMPLETE" and result.law == expected
    with pytest.raises(TypeError):
        result.law[()] = Fraction(1)


def test_reconverging_fault_retains_one_path_and_all_incoming_mass() -> None:
    def step(pc):
        if pc == 0:
            return ((Fraction(1, 4), 1), (Fraction(1, 4), 2), (Fraction(1, 2), 3))
        if pc in (1, 2):
            return ((Fraction(1), 4),)
        if pc == 4:
            raise TransitionFault("invalid read")
        return ()

    flow = explore_law(0, step, str, max_steps=3, max_transitions=7)
    assert flow.status == "INVALID" and flow.law is None
    assert flow.witness == (0, 1, 4) and flow.state_mass == Fraction(1, 2)
    assert flow.reason == "invalid read"


@pytest.mark.parametrize("bad", [True, 1.0, -1, Fraction(-1), Fraction(1, 2)])
def test_invalid_mass_is_not_a_stochastic_transition(bad) -> None:
    flow = explore_law(0, lambda _: [(bad, 1)], str, max_steps=2, max_transitions=2)
    assert flow.status == "INVALID" and flow.law is None


def test_no_renormalization_after_a_limit() -> None:
    for tiny, reason in (
        (Fraction(1, 3), "step_limit"),
        (Fraction(1, 1 << MAX_RATIONAL_BITS), "rational_limit"),
    ):

        def step(state):
            return () if state == 1 else ((1 - tiny, 1), (tiny, 0))

        flow = explore_law(0, step, str, max_steps=5, max_transitions=20)
        assert flow.status == "INCONCLUSIVE" and flow.law is None
        assert flow.reason == reason
