"""One physical vocabulary for all projections of a discovery query."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypeAlias

from proofline.config import effective_settings
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.ir import BoundTarget, physical

Target: TypeAlias = str | GPU | ConstraintIR | BoundTarget | None


@contextmanager
def study_target(target: Target, section: str = "discover") -> Iterator[BoundTarget]:
    """Reuse an enclosing study, or resolve the public selector exactly once."""
    selected: str | GPU | ConstraintIR | BoundTarget = (
        effective_settings(section)["gpu"] if target is None else target
    )
    if not isinstance(selected, (str, GPU, ConstraintIR, BoundTarget)):
        raise ValueError(f"Expected a GPU, ConstraintIR or preset/profile string, got {target!r}")
    with physical(selected) as bound:
        if bound.count != 1:
            raise ValueError(f"{section} requires a single GPU, got multi-GPU spec {target!r}")
        yield bound


@contextmanager
def reduction_target(target: Target, dtype: str | None) -> Iterator[tuple[BoundTarget, str]]:
    """An indexed reduction acts on numeric values after any weight unpacking."""
    from proofline.evidence.formats import ALIASES
    from proofline.hardware.formats import NumericFormat, format_spec

    with study_target(target) as device:
        key: str = effective_settings("discover")["dtype"] if dtype is None else dtype
        if not isinstance(key, str):
            raise ValueError("Expected a GPU and a dtype name")
        layout: NumericFormat | None = format_spec(key)
        if layout is not None:
            key = layout.name if layout.name in ALIASES else layout.trace_dtype
        yield device, key
