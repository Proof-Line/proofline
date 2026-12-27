"""Bind immutable named cases and optional machine profiles to numeric frames."""

from __future__ import annotations

import keyword
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._native.resource_study import MachineSample
from proofline.config import ConfigError, Configuration, current_config, use_config
from proofline.config.documents import Rows, inherit_rows, read_table, table

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import BoundTarget
    from proofline.hardware.formats import NumericFormat

Table: TypeAlias = Mapping[str, Any]
ProgramSource: TypeAlias = Table | str | Path | None
Number: TypeAlias = float | int
Inputs: TypeAlias = Mapping[str, Number | Sequence[Number]]
Axis: TypeAlias = tuple[float, ...]


def read_program(
    source: ProgramSource, snapshot: Configuration
) -> tuple[Table, Configuration]:
    """A standalone program and a complete configuration share the same compiler."""
    data: Table | None = snapshot.program
    if source is not None:
        raw: Table = (
            read_table(Path(source).expanduser())
            if isinstance(source, (str, Path))
            else table(source, "program")
        )
        if "program" in raw:
            with use_config(snapshot), use_config(raw) as layered:
                snapshot = layered
            data = snapshot.program
        else:
            data = raw
    if data is None:
        raise ConfigError(
            "provide a program file or a [program] table in the current configuration"
        )
    return data, snapshot


def identifier(name: Any, path: str) -> str:
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ConfigError(f"{path}: expected an identifier, got {name!r}")
    return name


def _number(value: Any, path: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{path}: expected a finite number, got {value!r}")
    try:
        number: float = float(value)
    except OverflowError as exc:
        raise ConfigError(f"{path}: value outside binary64 range") from exc
    if not math.isfinite(number):
        raise ConfigError(f"{path}: expected a finite number, got {value!r}")
    return number


def axis(name: str, values: Any) -> Axis:
    if isinstance(values, (int, float)):
        values = (values,)
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or not values
    ):
        raise ConfigError(
            f"inputs.{name}: expected a number or a nonempty array of numbers"
        )
    return tuple(_number(value, f"inputs.{name}") for value in values)


def _selectors(name: str, values: Any) -> tuple[str, ...]:
    if isinstance(values, str):
        values = (values,)
    if (
        not isinstance(values, Sequence)
        or not values
        or not all(isinstance(s, str) and s.strip() for s in values)
    ):
        raise ConfigError(f"program.{name}: expected a nonempty name or list of names")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class Samples:
    machine_fields: tuple[str, ...] = ()
    machines: tuple[MachineSample, ...] = ()
    case_fields: tuple[str, ...] = ()
    cases: tuple[tuple[str, Axis], ...] = ()
    revisions: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class Environment:
    """Bind the physical snapshot and machine-specific semantic demand together."""

    constraints: ConstraintIR | None = None
    num_gpus: int | None = None
    hourly_usd: float | None = None
    project: Callable[[BoundTarget, NumericFormat], dict[str, float]] | None = None

    @property
    def explicit(self) -> bool:
        return any(v is not None for v in (self.constraints, self.num_gpus, self.hourly_usd, self.project))



def _fields(target: BoundTarget, precision: NumericFormat) -> dict[str, float]:
    # Rates are per device. The model, not the kernel, decides which resources
    # scale with replicas and whether the link becomes a bottleneck.
    gpu = target.gpu
    return {
        "devices": float(target.count),
        "peak_flops": gpu.peak_flops(precision.name),
        "bandwidth": gpu.BW,
        "tau_graph": gpu.tau_graph,
        "tau_eager": gpu.eager_tau,
        "element_bytes": precision.storage_bytes,
        "activation_bytes": precision.activation_bytes,
        "vram_bytes": gpu.vram_bytes(),
        "usable_vram_bytes": gpu.usable_vram_bytes(),
        "sram_bytes": gpu.sram_bytes,
        "sm_sram_bytes": gpu.sm_sram_bytes,
        "sm_count": float(gpu.sm_count),
        "host_bandwidth": gpu.host_bw_gbs * 1e9,
        "interconnect_bandwidth": gpu.interconnect_bw_gbs * 1e9,
        "hourly_usd": target.hourly_usd,
    }


def _machines(data: Table, environment: Environment) -> Samples:
    from proofline.hardware.formats import format_spec
    from proofline.host.ir import physical

    defaults: Table = current_config().settings("analysis")
    devices: tuple[str, ...] = (
        (environment.constraints.profile.name,)
        if environment.constraints is not None
        else _selectors("device", data.get("device", defaults["gpu"]))
    )
    dtypes: tuple[str, ...] = _selectors("dtype", data.get("dtype", defaults["dtype"]))
    contexts: list[MachineSample] = []
    fields: dict[str, float] = {}
    revisions: dict[str, str] = {}
    name: str
    for name in devices:
        try:
            with physical(
                environment.constraints or name, num_gpus=environment.num_gpus,
                hourly_usd=environment.hourly_usd,
            ) as target:
                if environment.explicit:
                    revisions[name] = target.revision
                for dtype in dtypes:
                    precision: NumericFormat | None = format_spec(dtype)
                    if precision is None:
                        raise ConfigError(f"program.dtype: unknown numeric format {dtype!r}")
                    fields = _fields(target, precision)
                    if environment.project is not None:
                        fields.update(environment.project(target, precision))
                    contexts.append(MachineSample(name, precision.name, tuple(fields.values())))
        except (KeyError, ValueError, OSError) as exc:
            raise ConfigError(f"program.device {name!r}: {exc}") from exc
    return Samples(tuple(fields), tuple(contexts), revisions=tuple(revisions.items()))


def contexts(data: Table, environment: Environment = Environment()) -> Samples:
    """Correlated values share a row. Independent sweeps use input axes instead."""
    if "cases" not in data:
        return _machines(data, environment)

    raw: Rows = table(data["cases"], "program.cases")
    if not raw:
        raise ConfigError("program.cases: expected at least one named case")
    for name in raw:
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"program.cases: expected a nonempty label, got {name!r}")
    rows: Rows = inherit_rows("program.cases", raw)
    fields: tuple[str, ...] = tuple(next(iter(rows.values())))
    key: str
    for key in fields:
        identifier(key, "program.cases")

    # A study may have no tensor hardware at all. In that case even a machine
    # selected by the surrounding application is irrelevant to its formulas.
    hardware: Samples = Samples()
    if environment.explicit or "device" in data or "dtype" in data:
        hardware = _machines(data, environment)
        duplicates: set[str] = set(fields).intersection(hardware.machine_fields)
        if duplicates:
            raise ConfigError(
                f"program.cases: device already supplies {sorted(duplicates)}"
            )

    values: dict[str, Axis] = {}
    expected: set[str] = set(fields)
    row: Table
    for name, row in rows.items():
        path: str = f"program.cases.{name}"
        if row.keys() != expected:
            raise ConfigError(
                f"{path}: all cases need the same fields; "
                f"missing {sorted(expected - row.keys())}, extra {sorted(row.keys() - expected)}"
            )
        values[name] = tuple(_number(row[k], f"{path}.{k}") for k in fields)
    return Samples(
        hardware.machine_fields, hardware.machines, fields, tuple(values.items()), hardware.revisions
    )
