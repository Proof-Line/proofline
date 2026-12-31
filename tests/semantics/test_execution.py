"""Live execution waves respect the native order including non-data effects."""

from itertools import permutations

import pytest

from proofline.semantics import (
    Effect,
    Instruction,
    Region,
    StorageLifetime,
    plan_execution,
)


def test_alias_lifetime_follows_the_chosen_order_through_the_last_reader() -> None:
    region = Region(
        [
            Instruction(9, "x", ()),
            Instruction(1, "view", (9,), alias=9),
            Instruction(4, "dead", (1,), alias=1),
            Instruction(3, "independent", ()),
            Instruction(5, "join", (1, 3)),
        ],
        [5],
    )
    earliest = plan_execution(region)
    assert earliest.waves == ((9, 3), (1,), (5,))
    assert earliest.lifetimes == (
        StorageLifetime(9, 0, 2, False),
        StorageLifetime(3, 0, 2, False),
        StorageLifetime(5, 2, 3, True),
    )
    delayed = plan_execution(region, [[3], [9], [1], [5]])
    assert delayed.lifetimes[1] == StorageLifetime(9, 1, 3, False)
    assert plan_execution(Region([], [])).waves == ()


def test_fence_orders_independent_work_and_holds_external_references() -> None:
    region = Region(
        [
            Instruction(9, "x", ()),
            Instruction(4, "y", ()),
            Instruction(3, "send", (9,), Effect.OPAQUE),
            Instruction(8, "a", (4,)),
            Instruction(2, "b", (4,)),
        ],
        [2, 8],
    )
    plan = plan_execution(region)
    assert plan.waves == ((9, 4), (3,), (8, 2))
    assert plan.lifetimes[0] == StorageLifetime(9, 0, 3, True)
    assert plan.lifetimes[1] == StorageLifetime(4, 0, 2, False)
    for order in permutations(region.live()):
        if set(order[:2]) == {9, 4} and order[2] == 3:
            plan_execution(region, [[op] for op in order])
        else:
            with pytest.raises(ValueError, match="must follow"):
                plan_execution(region, [[op] for op in order])


@pytest.mark.parametrize(
    "waves",
    [
        [[0], [2]],  # cannot drop an unused random draw
        [[0, 1], [2]],
        [[0], [1, 2]],
        [[0], [1], [2, 2]],
        [[0], [0], [1], [2]],
        [[0], [], [1], [2]],
        [[0], [1], [2], [3]],
        [[False], [1], [2]],
    ],
)
def test_an_illegal_wavefront_never_yields_lifetimes(waves) -> None:
    region = Region(
        [
            Instruction(0, "x", ()),
            Instruction(1, "draw", (), uses_rng=True),
            Instruction(2, "relu", (0,)),
        ],
        [2],
    )
    assert plan_execution(region).waves == ((0,), (1,), (2,))
    with pytest.raises(ValueError):
        plan_execution(region, waves)
