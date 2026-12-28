"""Editable numeric storage layouts and throughput policy.

The same physical layout can have different names in ATen, launchers, and
calibration data. Normalize only for performance modeling: an ISA backend can
still distinguish, for example, E4M3 from E5M2.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from proofline._native.profile import FormatPolicy, ResourceProfile
from proofline.config import Catalog, current_config, settings

if TYPE_CHECKING:
    from proofline._native.constraints import ConstraintIR
    from proofline.hardware.devices import GPU

_RATE_FIELDS = ("F", "F_fp32", "F_tf32", "F_fp8", "F_fp4", "F_int8", "F_sfu")
_FLAGS = ("supports_bf16", "supports_fp8", "supports_fp4")
# A captured tensor has a concrete framework type. Its printed name is
# independent of the spellings a target accepts in a user request.
TRACE_TYPES: dict[str, str] = {
    "fp16": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "fp64": "float64",
}
_TRACE_KEYS: dict[str, str] = {name: key for key, name in TRACE_TYPES.items()}
_MULTIPLIERS = (
    "fp16_accum_multiplier",
    "sfu_approx_multiplier",
    "sparse_24_multiplier",
)


@dataclass(frozen=True)
class Rate:
    source: str
    scale: float = 1.0
    requires: str = ""
    multiplier: str = ""
    floor_at_base: bool = False


@dataclass(frozen=True)
class NumericFormat:
    name: str
    aliases: tuple[str, ...]
    storage_bytes: float
    activation_bytes: float
    trace_dtype: str
    packed: bool
    sparse: bool
    rates: tuple[Rate, ...]


def _positive(value: Any, key: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{key} must be finite and positive, got {value!r}")
    return float(value)


def _rate(row: Mapping[str, Any]) -> Rate:
    if not isinstance(row, Mapping):
        raise ValueError("each rate must be a table")
    try:
        rate: Rate = Rate(**row)
    except TypeError as exc:
        raise ValueError(f"invalid rate: {exc}") from exc
    if rate.source not in _RATE_FIELDS:
        raise ValueError(f"unknown rate source {rate.source!r}, expected one of {_RATE_FIELDS}")
    if rate.requires not in ("", *_FLAGS) or rate.multiplier not in ("", *_MULTIPLIERS):
        raise ValueError(f"unknown rate condition or multiplier in {rate}")
    if not isinstance(rate.floor_at_base, bool):
        raise ValueError("floor_at_base must be a boolean")
    _positive(rate.scale, "rate.scale")
    return rate


def _decode(name: str, row: Mapping[str, Any]) -> NumericFormat:
    unknown: set[str] = set(row) - {
        "aliases",
        "storage_bytes",
        "activation_bytes",
        "trace_dtype",
        "packed",
        "sparse",
        "rates",
    }
    if unknown:
        raise ValueError(f"unknown fields for format {name!r}: {sorted(unknown)}")
    if name != _token(name):
        raise ValueError(f"use lowercase canonical format name {_token(name)!r}")
    aliases: tuple[str, ...] = row.get("aliases", ())
    if not isinstance(aliases, (tuple, list)) or not all(
        isinstance(a, str) and a.strip() for a in aliases
    ):
        raise ValueError("aliases must be an array of names")
    size: float = _positive(row.get("storage_bytes"), "storage_bytes")
    act: float = _positive(row.get("activation_bytes", size), "activation_bytes")
    trace: str = row.get("trace_dtype", "fp16")
    if not isinstance(trace, str) or trace not in TRACE_TYPES:
        raise ValueError(f"unsupported trace_dtype: {trace!r}")
    packed: bool = row.get("packed", "trace_dtype" not in row)
    sparse: bool = row.get("sparse", True)
    if not isinstance(packed, bool) or not isinstance(sparse, bool):
        raise ValueError("packed and sparse must be booleans")
    rates: tuple[Mapping[str, Any], ...] = row.get("rates", ())
    if not isinstance(rates, (tuple, list)):
        raise ValueError("rates must be an array of rate tables")
    return NumericFormat(
        name, tuple(aliases), size, act, trace, packed, sparse, tuple(map(_rate, rates))
    )


FORMATS: Catalog[NumericFormat] = Catalog("formats", _decode)


def trace_format(dtype: str) -> str:
    """Translate a framework tensor name, never a caller's format alias."""
    name: str = dtype.strip().lower().removeprefix("torch.")
    return _TRACE_KEYS.get(name, name)


def _token(dtype: Any) -> str:
    if dtype is None:
        return "bf16"
    if isinstance(dtype, str):
        return dtype.strip().lower().removeprefix("torch.")
    return trace_format(str(dtype))


def _aliases() -> dict[str, NumericFormat]:
    result: dict[str, NumericFormat] = {}
    for spec in FORMATS.values():
        for alias in (spec.name, *spec.aliases):
            key: str = _token(alias)
            if key in result and result[key] != spec:
                # An extension that inherits the entire alias set keeps the
                # original spellings bound to their existing format.
                if key != spec.name and result[key].aliases == spec.aliases:
                    continue
                raise ValueError(f"ambiguous format {key!r}: {spec.name} and {result[key].name}")
            result[key] = spec
    return result


def _format_aliases() -> dict[str, str]:
    """Canonical spellings shared by rate and instruction projections."""
    return {key: spec.name for key, spec in current_config().memoize(_aliases).items()}


def format_spec(dtype: Any) -> NumericFormat | None:
    """Return one normalized layout, or None for an unregistered dtype."""
    aliases: dict[str, NumericFormat] = current_config().memoize(_aliases)
    if isinstance(dtype, str) and dtype in aliases:
        return aliases[dtype]
    return aliases.get(_token(dtype))


def _dtype_key(dtype: Any) -> str:
    spec: NumericFormat | None = format_spec(dtype)
    return spec.name if spec is not None else _token(dtype)


def dtype_bytes(dtype: Any) -> float:
    spec: NumericFormat | None = format_spec(dtype)
    return spec.storage_bytes if spec is not None else 2.0


def validate_catalogs() -> None:
    dtype: str = settings("analysis")["dtype"]
    if format_spec(dtype) is None:
        raise ValueError(f"defaults.analysis.dtype: unknown format {dtype!r}")


@dataclass(frozen=True, slots=True)
class _Clocks:
    bandwidth: float
    graph_seconds: float
    dispatch_seconds: float

    def step(self, graph: bool) -> float:
        return self.graph_seconds if graph else self.dispatch_seconds


@dataclass(frozen=True, slots=True)
class _Rates(_Clocks):
    # Freeze references as one entry so concurrent lookups never see mixed profiles.
    device: GPU | ConstraintIR
    profile: ResourceProfile
    dense: dict[str, float]
    sparse: dict[str, float]
    aliases: dict[str, str]

    @classmethod
    def from_profile(
        cls, device: GPU | ConstraintIR, profile: ResourceProfile,
        target: ConstraintIR | None = None,
    ) -> _Rates:
        dense: dict[str, float]
        sparse: dict[str, float]
        dense, sparse = profile.rate_tables()
        # A native caller may attach a vocabulary to an existing measurement.
        # Those aliases need not be duplicated in the profile's rate table.
        aliases: dict[str, str] = target.aliases if target is not None else {}
        return cls(
            profile.bandwidth(), profile.graph_seconds(), profile.dispatch_seconds(),
            device, profile, dense, sparse, aliases,
        )

    def key(self, dtype: Any) -> str:
        token: str = _token(dtype)
        key: str = self.aliases.get(token, token)
        if key not in self.dense and isinstance(dtype, str) and dtype in self.dense:
            return dtype
        return key

    def peak(self, dtype: Any, sparse: bool = False) -> float:
        table: dict[str, float] = self.sparse if sparse else self.dense
        if isinstance(dtype, str) and dtype in table and dtype not in self.aliases:
            return table[dtype]
        key: str = self.key(dtype)
        return table[key] if key in table else self.profile.peak_flops(key, sparse)


def _format_policy() -> FormatPolicy:
    from proofline._native import hardware

    policies: dict[str, list[hardware.RateRule]] = {
        spec.name: [
            hardware.RateRule(r.source, r.scale, r.requires, r.multiplier, r.floor_at_base)
            for r in spec.rates
        ]
        for spec in FORMATS.values()
    }
    return FormatPolicy(
        hardware.RatePlan(policies),
        {spec.name: (spec.storage_bytes, spec.sparse) for spec in FORMATS.values()},
        current_config().memoize(_format_aliases),
    )


def _compile_rates() -> Callable[[GPU | ConstraintIR], _Rates]:
    """Resolve one compact projection per device and physical vocabulary."""
    from proofline._native.constraints import ConstraintIR

    @lru_cache(maxsize=256)
    def resolve(device: GPU, source: str) -> _Rates:
        policy: FormatPolicy = current_config().memoize(_format_policy)
        channels: dict[str, float] = {
            k: getattr(device, k)
            for k in (*_RATE_FIELDS, *_FLAGS, *_MULTIPLIERS)
            if getattr(device, k) is not None
        }
        profile: ResourceProfile = policy.resolve(device, source, channels)
        return _Rates.from_profile(device, profile)

    # Pinned images do not consult the worker's format policy. Key by the
    # actual profile too: physical equality can ignore labels and provenance.
    pinned = lru_cache(maxsize=256)(_Rates.from_profile)

    # Avoid hashing a large device record at every occurrence of an operator.
    recent: _Rates | None = None

    def lookup(device: GPU | ConstraintIR) -> _Rates:
        nonlocal recent
        entry: _Rates | None = recent
        if entry is None or entry.device is not device:
            if isinstance(device, ConstraintIR):
                entry = pinned(device, device.profile, device)
            else:
                bound: ConstraintIR | None = getattr(device, "_bound_constraints", None)
                if bound is not None:
                    entry = pinned(device, bound.profile, bound)
                else:
                    entry = resolve(device, getattr(device, "_resource_source", "supplied"))
            recent = entry
        return entry

    return lookup


def rates_for(device: GPU | ConstraintIR) -> _Rates:
    """Shared clock and throughput projection for compact operator queries."""
    return current_config().memoize(_compile_rates)(device)


def resource_profile(device: GPU | ConstraintIR) -> ResourceProfile:
    """Snapshot effective rates and capacities under the current format policy."""
    return rates_for(device).profile


def peak_flops(device: GPU | ConstraintIR, dtype: Any, sparse_24: bool) -> float:
    return rates_for(device).peak(dtype, sparse_24)
