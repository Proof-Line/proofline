"""Schedule the live part of a captured region without crossing effect fences."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from proofline._native.region import Effect, Region
from proofline._utils import strict_int


@dataclass(frozen=True, slots=True)
class StorageLifetime:
    """Inclusive interval of wave indices. An escaping value is live at exit."""

    storage: int
    first_wave: int
    last_wave: int
    escapes: bool


@dataclass(frozen=True, slots=True)
class RegionExecution:
    """Operations in a wave may overlap. Complete each wave before the next."""

    region: Region
    waves: tuple[tuple[int, ...], ...]
    lifetimes: tuple[StorageLifetime, ...]


def _earliest(predecessors: dict[int, list[int]]) -> list[list[int]]:
    # Native dependencies follow program order, even when IDs do not.
    ready: dict[int, int] = {}
    waves: list[list[int]] = []
    for node, parents in predecessors.items():
        index = max((ready[parent] for parent in parents), default=0)
        if index == len(waves):
            waves.append([])
        waves[index].append(node)
        ready[node] = index + 1
    return waves


def _check_order(
    waves: tuple[tuple[int, ...], ...], predecessors: dict[int, list[int]]
) -> None:
    seen: set[int] = set()
    for wave in waves:
        if not wave:
            raise ValueError("Empty execution wave")
        active: set[int] = set()
        for node in wave:
            if node not in predecessors:
                raise ValueError(f"Operation {node} is not live in the region")
            if node in seen or node in active:
                raise ValueError(f"Duplicate operation {node}")
            for parent in predecessors[node]:
                if parent not in seen:
                    raise ValueError(f"Operation {node} must follow {parent}")
            active.add(node)
        seen.update(active)
    if len(seen) != len(predecessors):
        raise ValueError(
            f"Missing live operations: {sorted(predecessors.keys() - seen)}"
        )


def plan_execution(
    region: Region, waves: Sequence[Sequence[int]] | None = None
) -> RegionExecution:
    """Check an order or find earliest waves under the captured dependencies.

    This is a partial order, not a prediction of overlap on a specific device.
    A may-alias set has one lifetime, through the last use of any live member.
    """
    live = region.live()
    predecessors = dict(zip(live, region.dependencies(live), strict=True))
    if waves is None:
        waves = _earliest(predecessors)
    order = tuple(tuple(strict_int(i, "operation") for i in wave) for wave in waves)
    _check_order(order, predecessors)

    first: dict[int, int] = {}
    last: dict[int, int] = {}
    escapes: set[int] = set()
    for index, wave in enumerate(order):
        for node in wave:
            op = region.at(node)
            storage = op.storage
            first.setdefault(storage, index)
            last[storage] = index
            if op.observable:
                escapes.add(storage)
            # Unknown callees may retain inputs, including aliases that
            # are not returned directly. Do not recycle them after the call.
            retains = op.host_sync or op.effect in (Effect.OPAQUE, Effect.STATE)
            for parent in op.parents:
                source = region.at(parent).storage
                last[source] = index
                if retains:
                    escapes.add(source)

    intervals = tuple(
        StorageLifetime(
            key, start, len(order) if key in escapes else last[key], key in escapes
        )
        for key, start in first.items()
    )
    return RegionExecution(region, order, intervals)
