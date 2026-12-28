"""Resolve a scheduling request before caching, with the same keys as CLI/MCP."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

from proofline._utils import require_pos_int, resolve_gpu, strict_int
from proofline.config import effective_settings
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.operators import Product


class Default(Enum):
    """Distinguish omitted fields from explicit None (e.g. ordinary attention)."""

    SCHEDULE = "schedule"


INHERIT = Default.SCHEDULE


def workspace_budget(value: int | None) -> int | None:
    """Keep an open query distinct from an explicit zero-byte budget."""
    return None if value is None else strict_int(value, "max_workspace_bytes", min_val=0)


def workspace_domain(
    physical: float | None, max_workspace_bytes: int | None
) -> dict[str, int | None]:
    """Expose hardware supply and caller allowance separately in the report."""
    capacity: int | None = int(physical) if physical is not None else None
    bounds: list[int] = [v for v in (capacity, max_workspace_bytes) if v is not None]
    return {
        "workspace_capacity_bytes": capacity,
        "max_workspace_bytes": max_workspace_bytes,
        "workspace_limit_bytes": min(bounds, default=None),
    }


def kernel_target(
    device: GPU | str | ConstraintIR, *, caller: str, type_error_on_other: bool = False
) -> ConstraintIR:
    """Resolve the caller's device once, before any implementation decision."""
    if isinstance(device, ConstraintIR):
        return device
    return resolve_gpu(
        device, single_only=True, caller=caller, type_error_on_other=type_error_on_other
    ).constraint_ir()


class ScheduleDefaults:
    """The command and Python interfaces share one overlay and device convention."""

    __slots__ = ("values",)

    def __init__(self) -> None:
        self.values: Mapping[str, Any] = effective_settings("schedule")

    def count(self, key: str, supplied: int | Default, parameter: str | None = None) -> int:
        value: int = self.values[key] if supplied is INHERIT else supplied
        return require_pos_int(value, parameter or key)

    def optional(self, key: str, supplied: int | None | Default) -> int | None:
        return self.values[key] if supplied is INHERIT else supplied

    def policy(self, family: str, supplied: str | Default) -> str:
        return (self.values[f"{family}_policy"] or family) if supplied is INHERIT else supplied

    def product(
        self, m: int | Default, n: int | Default, k: int | Default, batch: int | Default
    ) -> Product:
        return Product(
            self.count("m", m), self.count("n", n), self.count("k", k), self.count("batch", batch)
        )

    def target(self, device: GPU | str | ConstraintIR | None) -> ConstraintIR:
        return kernel_target(
            self.values["gpu"] if device is None else device, caller="schedule", type_error_on_other=True
        )

    def dtype(self, supplied: Any) -> Any:
        return self.values["dtype"] if supplied is None else supplied
