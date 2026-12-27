"""Immutable scheduling policy decoded once per configuration snapshot."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, get_type_hints

from proofline.config import Catalog

Axis = tuple[int, ...]
Pairs = tuple[tuple[int, int], ...]
# Empty split and specialized-warp lists disable their modes. Keep these
# explicit restrictions distinct from delegating an axis to the generator.
GemmBackend = Literal["model", "triton"]
Derived = Literal["derive"]
Domain = Axis | Derived
Tiles = Pairs | Derived
Efficiency = tuple[tuple[int, float], ...]
Order = tuple[str, ...]


def is_triton(backend: GemmBackend) -> bool:
    if backend not in ("model", "triton"):
        raise ValueError(f"GEMM backend must be 'model' or 'triton', got {backend!r}")
    return backend == "triton"


@dataclass(frozen=True)
class GemmPolicy:
    proof_min_occupancy_pct: float
    modes: Order
    tiles: Tiles
    block_k: Domain
    sync_stages: Domain
    async_stages: Domain
    warps: Domain
    specialized_warps: Domain
    producer_warps: int
    split_k: Domain
    max_split_waves: int
    oversize_floor: int
    oversize_multiple: int
    specialize_min_stages: int
    specialize_n_cap: int
    pipeline_min_stages: int
    async_efficiency: float
    group_mma_shallow_efficiency: float
    group_mma_deep_efficiency: float
    issue_efficiency_by_area: Efficiency
    loop_efficiency_by_row_bytes: Efficiency
    base_registers: int
    specialized_registers: int
    tmem_registers: int
    specialized_tmem_registers: int
    fragment_k: int
    barrier_bytes: int
    group_m: Axis
    sample_waves: int
    fallback_group_m: int
    l2_capacity_fraction: float
    l2_workspace_fraction: float
    l2_reuse_cap: float
    group_bonus: float
    fallback_l2_bw_ratio: float
    bandwidth_floor: float
    reference_m: Pairs
    reference_n: Pairs
    reference_m_default: int
    reference_n_default: int
    fallback_instruction: str
    ranking: Order
    autotune_limit: int
    sample_limit: int
    explain_limit: int
    dominance_epsilon_us: float
    fp16_max_k: int
    fp16_max_atol: float


@dataclass(frozen=True)
class SpatialPolicy:
    max_regs_per_thread: int
    tiles: Tiles
    channels: Domain
    warps: Domain
    bandwidth_floor: float
    occupancy_floor: float
    saturation_pct: float
    sample_limit: int
    alternatives: int


Policy = GemmPolicy | SpatialPolicy
_P = TypeVar("_P", bound=Policy)
_ZERO_ALLOWED: frozenset[str] = frozenset(
    {
        "proof_min_occupancy_pct",
        "max_split_waves",
        "base_registers",
        "specialized_registers",
        "barrier_bytes",
        "l2_capacity_fraction",
        "l2_workspace_fraction",
        "l2_reuse_cap",
        "group_bonus",
        "dominance_epsilon_us",
        "sample_limit",
        "explain_limit",
        "alternatives",
        "fp16_max_atol",
    }
)
_OBJECTIVES: frozenset[str] = frozenset({"latency", "workspace", "occupancy", "wave"})
GEMM_MODES: frozenset[str] = frozenset(
    {
        "data_parallel",
        "split_k_two_stage",
        "stream_k_persistent",
        "warp_specialized_persistent",
    }
)


def _number(name: str, value: Any, numeric: type[int] | type[float]) -> int | float:
    if numeric is int:
        if type(value) is not int:
            raise ValueError(f"{name} requires an integer")
    elif type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} requires a finite number")
    if value < 0 or (value == 0 and name not in _ZERO_ALLOWED):
        raise ValueError(f"{name} outside its range: {value}")
    if (
        name.endswith(("_efficiency", "_fraction", "_floor", "_cap"))
        and numeric is float
        and value > 1
    ):
        raise ValueError(f"{name} exceeds one: {value}")
    return numeric(value)


def _decode(key: str, row: Mapping[str, Any]) -> Policy:
    kind: str = row["kind"]
    if kind not in ("gemm", "spatial") or (key in ("gemm", "spatial") and key != kind):
        raise ValueError(f"invalid search kind {kind!r} for {key}")
    cls: type[Policy] = GemmPolicy if kind == "gemm" else SpatialPolicy
    schema: dict[str, Any] = get_type_hints(cls)
    mismatch: set[str] = row.keys() ^ (schema.keys() | {"kind"})
    if mismatch:
        raise ValueError(f"missing or unexpected scheduling fields: {sorted(mismatch)}")

    params: dict[str, Any] = {}
    name: str
    annotation: Any
    for name, annotation in schema.items():
        value: Any = row[name]
        if annotation in (Tiles, Domain) and value == "derive":
            params[name] = value
        elif annotation in (int, float):
            params[name] = _number(name, value, annotation)
        elif annotation is str:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} requires a nonempty string")
            params[name] = value
        elif not isinstance(value, (tuple, list)) or (
            not value
            and name
            in {
                "tiles",
                "ranking",
                "modes",
                "channels",
                "warps",
                "group_m",
                "block_k",
                "async_stages",
                "sync_stages",
            }
        ):
            raise ValueError(
                f"{name} requires an ordered array with a valid search domain"
            )
        elif annotation == Order:
            choices: frozenset[str] = GEMM_MODES if name == "modes" else _OBJECTIVES
            if any(not isinstance(item, str) or item not in choices for item in value):
                raise ValueError(f"{name} requires entries from {sorted(choices)}")
            params[name] = tuple(dict.fromkeys(value))
        elif annotation in (Axis, Domain):
            params[name] = tuple(dict.fromkeys(_number(name, x, int) for x in value))
        else:
            pairs: list[tuple[int, float | int]] = []
            for item in value:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise ValueError(f"{name} requires pairs, got {item!r}")
                limit: int = int(_number(name, item[0], int))
                coefficient: float | int = _number(
                    name, item[1], float if annotation == Efficiency else int
                )
                if annotation == Efficiency and coefficient > 1:
                    raise ValueError(f"{name} efficiency exceeds one")
                if name != "tiles" and pairs and pairs[-1][0] >= limit:
                    raise ValueError(f"{name} requires strictly increasing thresholds")
                pairs.append((limit, coefficient))
            params[name] = tuple(dict.fromkeys(pairs))
    policy: Policy = cls(**params)
    if isinstance(policy, GemmPolicy):
        if policy.specialized_warps != "derive" and any(
            n <= policy.producer_warps for n in policy.specialized_warps
        ):
            raise ValueError(
                "specialized_warps must leave room for consumers after producer_warps"
            )
        if policy.split_k != "derive" and any(n < 2 for n in policy.split_k):
            raise ValueError("split_k factors must be at least 2")
    elif policy.saturation_pct > 100:
        raise ValueError("saturation_pct must be at most 100")
    return policy


SCHEDULES: Catalog[Policy] = Catalog("schedules", _decode)


def resolve_policy(key: str, family: type[_P]) -> _P:
    try:
        policy: Policy = SCHEDULES[key]
    except KeyError as exc:
        raise ValueError(f"unknown schedule policy {key!r}") from exc
    if not isinstance(policy, family):
        raise ValueError(f"schedules.{key}: expected {family.__name__}")
    return policy
