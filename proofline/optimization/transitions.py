"""Exact probability flow for bounded, discrete transition systems.

The state must encode everything that can influence the next step, including
control position and any visible history. Only terminal observations are
projected; two intermediate states with the same output may behave differently.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Generic, Literal, TypeVar

from proofline._utils import strict_int

State = TypeVar("State", bound=Hashable)
Observation = TypeVar("Observation", bound=Hashable)
MAX_RATIONAL_BITS = 2048


class TransitionFault(ValueError):
    """A reachable state violates the machine's contract."""


class FlowLimit(Exception):
    """A resource limit stopped a calculation, not a counterexample."""


def bounded(value: Fraction) -> Fraction:
    if (
        max(value.numerator.bit_length(), value.denominator.bit_length())
        > MAX_RATIONAL_BITS
    ):
        raise FlowLimit("rational_limit")
    return value


def bounded_sum(values: Iterable[Fraction]) -> Fraction:
    total = Fraction(0)
    for value in values:
        total = bounded(total + value)
    return total


@dataclass(frozen=True, slots=True)
class Flow(Generic[State, Observation]):
    status: Literal["COMPLETE", "INCONCLUSIVE", "INVALID"]
    steps: int
    transitions: int
    law: Mapping[Observation, Fraction] | None = None
    reason: str | None = None
    witness: tuple[State, ...] = ()
    state_mass: Fraction | None = None


@dataclass(slots=True)
class _Path(Generic[State]):
    """One representative path, shared by all immediate successors."""

    state: State
    parent: _Path[State] | None

    def states(self) -> tuple[State, ...]:
        path: _Path[State] | None = self
        result = []
        while path:
            result.append(path.state)
            path = path.parent
        return tuple(reversed(result))


def _check_edges(edges: Sequence[tuple[Fraction, State]]) -> None:
    total = Fraction(0)
    for probability, _ in edges:
        if type(probability) is not Fraction or probability < 0:
            raise TransitionFault("expected nonnegative Fraction probabilities")
        total = bounded(total + bounded(probability))
    if total != 1:
        raise TransitionFault("outgoing probabilities must sum to one")


def explore_law(
    start: State,
    step: Callable[[State], Sequence[tuple[Fraction, State]]],
    observe: Callable[[State], Observation],
    *,
    max_steps: int,
    max_transitions: int,
    visit: Callable[[State, Fraction], None] | None = None,
) -> Flow[State, Observation]:
    """Enumerate a pure transition relation. Empty successors mean halt.

    The budgets count layers and outgoing edges (one for a halt or fault).
    The optional accounting hook sees incoming mass, including partial runs.
    Only COMPLETE results have a law. A witness is one path to the invalid
    state, whose mass can include several paths at the same depth.
    """
    max_steps = strict_int(max_steps, "max_steps", min_val=1)
    max_transitions = strict_int(max_transitions, "max_transitions", min_val=1)
    transitions = 0
    law: dict[Observation, Fraction] = {}
    frontier: dict[State, tuple[Fraction, _Path[State] | None]] = {
        start: (Fraction(1), None)
    }
    try:
        for depth in range(1, max_steps + 1):
            following: dict[State, tuple[Fraction, _Path[State] | None]] = {}
            for state, (mass, parent) in frontier.items():
                path = _Path(state, parent)
                if visit is not None:
                    visit(state, mass)
                if transitions >= max_transitions:
                    raise FlowLimit("transition_limit")
                try:
                    edges = step(state)
                except TransitionFault:
                    transitions += 1
                    raise
                cost = max(1, len(edges))
                if transitions + cost > max_transitions:
                    raise FlowLimit("transition_limit")
                transitions += cost
                if not edges:
                    key = observe(state)
                    law[key] = bounded(law.get(key, 0) + mass)
                    continue
                _check_edges(edges)
                for probability, target in edges:
                    if not probability:
                        continue
                    amount = bounded(mass * probability)
                    if target in following:
                        previous, witness = following[target]
                        following[target] = (bounded(previous + amount), witness)
                    else:
                        following[target] = (amount, path)
            if not following:
                if bounded_sum(law.values()) != 1:
                    raise ArithmeticError("probability conservation failed")
                return Flow("COMPLETE", depth, transitions, MappingProxyType(law))
            frontier = following
        raise FlowLimit("step_limit")
    except FlowLimit as exc:
        return Flow("INCONCLUSIVE", depth, transitions, reason=str(exc))
    except TransitionFault as exc:
        return Flow(
            "INVALID",
            depth,
            transitions,
            reason=str(exc),
            witness=path.states(),
            state_mass=mass,
        )
