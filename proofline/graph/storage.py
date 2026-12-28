"""Map a captured arithmetic dtype to requested device storage exactly once."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from proofline.hardware.formats import (
    NumericFormat,
    _dtype_key,
    _token,
    dtype_bytes,
    format_spec,
)

from .ir import ComputeDAG


@dataclass(frozen=True, slots=True)
class StorageLayout:
    dtype: str
    key: str
    weight_bytes: float
    activation_bytes: float
    weight_scale: float
    activation_scale: float

    def parameter_reads(self, dag: ComputeDAG) -> list[float]:
        if self.weight_scale == self.activation_scale:
            return []
        return [
            sum(node.attrs["param_root_bytes"].values())
            if "param_root_bytes" in node.attrs
            else node.attrs.get("param_bytes", 0.0)
            for node in dag.nodes
        ]


def storage_layout(requested: Any, trace_dtype: str, width: int) -> StorageLayout:
    spec: NumericFormat | None = format_spec(requested)
    if spec is None:
        storage: float = dtype_bytes(requested)
        return StorageLayout(
            trace_dtype, _dtype_key(requested), storage, storage, 1.0, 1.0
        )
    native_name: bool = not spec.packed and spec.name == spec.trace_dtype
    return StorageLayout(
        trace_dtype if native_name else spec.name,
        spec.name,
        spec.storage_bytes,
        spec.activation_bytes,
        spec.storage_bytes / width,
        spec.activation_bytes / width,
    )


def projected_format(dag: ComputeDAG, requested: Any) -> bool:
    """A detached alias stays local to the graph that resolved it."""
    return _token(requested) in dag.notes.get("physical_formats", ())


def dag_layout(
    dag: ComputeDAG, requested: Any, trace_dtype: str, width: int
) -> StorageLayout:
    """Trace captures need scaling; a semantic projection already has physical bytes."""
    physical: tuple[float, float] | None = dag.notes.get("physical_storage")
    if physical is not None and projected_format(dag, requested):
        return StorageLayout(
            dag.notes["physical_dtype"], dag.notes["dtype_key"], *physical, 1.0, 1.0
        )
    layout: StorageLayout = storage_layout(requested, trace_dtype, width)
    if physical is None:
        return layout
    if tuple(physical) != (layout.weight_bytes, layout.activation_bytes):
        raise ValueError(
            f"{dag.name}: reproject the SemanticInput with dtype={requested!r} for this storage layout"
        )
    return replace(layout, weight_scale=1.0, activation_scale=1.0)


def price_stages(
    original: Mapping[str, Any],
    ledger: Mapping[str, Any],
    weight_scale: float,
    activation_scale: float,
    unfused_bytes: float | None = None,
) -> dict[str, Any]:
    """Bind the same captured stage cuts to independent storage widths."""

    def project(traffic: float, raw_weights: float, fixed_bytes: float) -> float:
        return (
            raw_weights * weight_scale
            + fixed_bytes
            + max(0.0, traffic - raw_weights - fixed_bytes) * activation_scale
        )

    stages: list[tuple[float, float]] = []
    peak: float = 0.0
    for index, (work, traffic) in enumerate(original["stages"]):
        raw_weights: float = ledger["stage_weights"][index]
        storage: float = project(traffic, raw_weights, ledger["stage_fixed"][index])
        stages.append((work, storage))
        peak = max(peak, storage - raw_weights * weight_scale)
    unique: float = original["unique_param_bytes"]
    if unfused_bytes is None:
        unfused_bytes = project(
            sum(row["bytes"] for row in original["rec"].values()),
            ledger["unfused_weights"],
            ledger["unfused_fixed"],
        )
    return {
        **original,
        "stages": stages,
        "stage_parameter_bytes": [n * weight_scale for n in ledger["stage_weights"]],
        "unfused_bytes": unfused_bytes,
        "stage_l2_hits": [n * weight_scale for n in original["stage_l2_hits"]],
        "unique_param_bytes": unique * weight_scale,
        "max_stage_act_bytes": peak,
        "Q_min_io_bytes": project(
            original["Q_min_io_bytes"],
            unique,
            ledger["boundary_fixed"],
        ),
    }
