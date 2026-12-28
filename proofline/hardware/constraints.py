"""Lower a hardware selector to a portable, target-only compiler input."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeAlias

from proofline._native.constraints import ConstraintIR, resolve
from proofline._native.occupancy import Limits
from proofline.config import Configuration, current_config, use_config
from proofline.config.documents import Source
from proofline.hardware.arch_specs import (
    ArchCapability,
    _architecture,
    _ResolvedArchitecture,
)
from proofline.hardware.devices import GPU, GPU_PRESETS, DeviceSelection
from proofline.hardware.formats import FORMATS, _format_aliases
from proofline.hardware.profiles import decode_memory_tiers, decode_profile
from proofline.host.documents import read_json

__all__ = ["ConstraintIR", "compile_constraints", "load_constraints"]

_Lower: TypeAlias = Callable[[GPU], ConstraintIR]


def _compiler() -> _Lower:
    aliases: dict[str, str] = current_config().memoize(_format_aliases)
    layouts: dict[str, tuple[float, str, bool, bool]] = {
        spec.name: (spec.activation_bytes, spec.trace_dtype, spec.packed, spec.sparse)
        for spec in FORMATS.values()
    }

    # Cache only immutable parsed devices. Replacing a profile on disk must
    # affect the next read, even when the path and display name stay the same.
    @lru_cache(maxsize=256)
    def lower(device: GPU, source: str) -> ConstraintIR:
        arch: _ResolvedArchitecture = _architecture(device)
        return resolve(device.resource_profile(), arch.native, arch.record, aliases, layouts)

    # A kernel search typically asks about the same target at every site.
    # Keep one atomic pair rather than hashing all capacities for every query.
    last: tuple[GPU, ConstraintIR] | None = None

    def lookup(device: GPU) -> ConstraintIR:
        nonlocal last
        entry: tuple[GPU, ConstraintIR] | None = last
        if entry is None or entry[0] is not device:
            entry = last = (device, lower(device, getattr(device, "_resource_source", "supplied")))
        return entry[1]

    return lookup


def _lower_device(device: GPU) -> ConstraintIR:
    return current_config().memoize(_compiler)(device)


def _presets() -> dict[str, ConstraintIR]:
    # Only catalog keys are immutable inside a Configuration. A measured
    # profile at an existing path may have been replaced between calls.
    return {}


def compile_constraints(
    gpu: str
    | Path
    | Mapping[str, Any]
    | GPU
    | DeviceSelection
    | ConstraintIR
    | None = None,
    *,
    config: Configuration | Source | None = None,
) -> ConstraintIR:
    """Pin one device, its effective ISA and its format policy for compilation.

    The selector defaults to defaults.analysis.gpu. Pass a preset, a measured
    device file, in-memory measurement, serialized Constraint IR or an
    existing device. A config path or mapping overlays the
    current configuration; a Configuration supplies the complete snapshot.
    An already compiled ConstraintIR is independent of every catalog.
    """
    if isinstance(gpu, ConstraintIR):
        return gpu
    if isinstance(gpu, Mapping) and str(gpu.get("schema", "")).startswith(
        "proofline.constraints."
    ):
        return ConstraintIR.from_dict(dict(gpu))
    if config is not None:
        with use_config(config):
            return compile_constraints(gpu)
    if gpu is None:
        gpu = current_config().settings("analysis")["gpu"]
    if isinstance(gpu, Mapping):
        return decode_profile(gpu, source="<measurement>")[0].constraint_ir()
    if isinstance(gpu, GPU):
        return gpu.constraint_ir()
    if isinstance(gpu, str):
        presets: dict[str, ConstraintIR] = current_config().memoize(_presets)
        if gpu in presets:
            return presets[gpu]
        if gpu in GPU_PRESETS:
            return presets.setdefault(gpu, GPU_PRESETS[gpu].constraint_ir())
    try:
        selection: DeviceSelection = DeviceSelection.resolve(
            str(gpu) if isinstance(gpu, Path) else gpu
        )
    except KeyError as exc:
        raise ValueError(exc.args[0]) from exc
    if selection.count != 1:
        raise ValueError(
            f"Constraint IR expects a single target device, got {selection.selector!r}"
        )
    return selection.gpu.constraint_ir()


def load_constraints(path: str | Path) -> ConstraintIR:
    """Open a compiled physical environment without resolving its original preset."""
    document: object = read_json(Path(path))
    if not isinstance(document, dict):
        raise TypeError(f"{path}: expected a Constraint IR JSON object")
    try:
        return ConstraintIR.from_dict(document)
    except (KeyError, TypeError, ValueError, OverflowError, RuntimeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


class _HostDevice(GPU):
    """Compatibility view for live framework adapters that still consume GPU.

    The pin is intentionally outside the GPU dataclass schema. A data export
    keeps the established keys; dataclasses.replace creates a fresh scenario
    whose changed fields are resolved through the active catalogs.
    """

    _bound_constraints: ConstraintIR | None = None

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _HostDevice)
            and self._bound_constraints == other._bound_constraints
            and super().__eq__(other)
        )

    def __hash__(self) -> int:
        return hash((super().__hash__(), self._bound_constraints))

    def constraint_ir(self) -> ConstraintIR:
        return self._bound_constraints or super().constraint_ir()


def _host_device(ir: ConstraintIR, *, hourly_usd: float = 0.0) -> GPU:
    """Project SI quantities once, only when adapting a detached IR to a live host."""
    # Detached images carry no tariff, even under a priced host configuration.
    # Physical equality deliberately excludes these acquisition details.
    # Keep them distinct when adapting equal images for human-facing reports.
    return _device_view(
        ir,
        ir.profile.name,
        ir.profile.source,
        ir.format_overrides,
        hourly_usd,
    )


@lru_cache(maxsize=128)
def _device_view(
    ir: ConstraintIR,
    name: str,
    source: str,
    overrides: tuple[tuple[str, float], ...],
    hourly_usd: float,
) -> GPU:
    data: dict[str, Any] = ir.device_facts()
    channels: dict[str, float] = data["channels"]
    gib: int = 1024**3
    available: float | None = data["available_bytes"]
    device: _HostDevice = _HostDevice(
        name=name,
        arch=data["architecture"],
        vendor=data["vendor"],
        F=channels["F"],
        F_fp32=channels.get("F_fp32"),
        F_tf32=channels.get("F_tf32"),
        F_fp8=channels.get("F_fp8"),
        F_int8=channels.get("F_int8"),
        F_fp4=channels.get("F_fp4"),
        F_sfu=channels.get("F_sfu"),
        supports_bf16=ir.profile.supports("supports_bf16"),
        supports_fp8=ir.profile.supports("supports_fp8"),
        supports_fp4=ir.profile.supports("supports_fp4"),
        sparse_24_multiplier=channels.get("sparse_24_multiplier", 1.0),
        fp16_accum_multiplier=channels.get("fp16_accum_multiplier", 1.0),
        sfu_approx_multiplier=channels.get("sfu_approx_multiplier", 1.0),
        BW=data["bandwidth"],
        t=data["dispatch_seconds"],
        tau_graph=data["graph_seconds"],
        tau_eager=data["eager_seconds"],
        sram_bytes=data["cache_capacity"],
        l2_bw_gbs=data["cache_bandwidth"] / 1e9,
        vram_gb=data["vram_bytes"] / gib,
        usable_vram_gb=available / gib if available is not None else None,
        host_bw_gbs=data["host_bandwidth"] / 1e9,
        interconnect_bw_gbs=data["interconnect_bandwidth"] / 1e9,
        unified_memory=data["unified_memory"],
        sm_count=int(data["sms"]),
        cluster_max_sms=int(data["cluster_size"]),
        mxu_dim=int(data["array_width"]),
        sm_sram_bytes=data["sm_sram_bytes"],
        smem_per_sm_kb=data["shared_bytes"] / 1024,
        regfile_per_sm_kb=data["register_file_bytes"] / 1024,
        tmem_per_sm_kb=data["tensor_memory_bytes"] / 1024,
        tau_grid_sync_us=data["grid_sync_seconds"] * 1e6,
        tau_cluster_sync_us=data["cluster_sync_seconds"] * 1e6,
        unified_l1_smem_per_sm_kb=data["unified_l1_smem_bytes"] / 1024 or None,
        q_half_bytes=data["q_half_bytes"],
        format_rates=overrides,
        hourly_usd=hourly_usd,
        memory_tiers=decode_memory_tiers(data["memory_tiers"]) or None,
    )
    object.__setattr__(device, "_bound_constraints", ir)
    object.__setattr__(device, "_resource_source", source)
    return device


@lru_cache(maxsize=128)
def _host_architecture(ir: ConstraintIR) -> _ResolvedArchitecture:
    """Translate the resolved allocation units for pre-IR host consumers."""
    data: dict[str, Any] = ir.architecture_facts()
    isa: dict[str, Any] = data.pop("isa")
    data.pop("carveout")
    limits: Limits = ir.limits
    cap: ArchCapability = ArchCapability(
        **data,
        warp_size=limits.warp_size,
        max_warps_per_sm=limits.max_warps,
        max_ctas_per_sm=limits.max_ctas,
        max_threads_per_cta=limits.max_threads,
        max_regs_per_thread_hw=limits.max_registers_per_thread,
        max_regs_per_cta_hw=limits.max_registers_per_cta,
        sm_subpartitions=limits.partitions,
        reg_alloc_granularity_per_warp=limits.register_quantum,
        smem_alloc_granularity_bytes=limits.smem_quantum,
        smem_reserved_per_cta_bytes=limits.smem_reservation,
        physical_smem_per_sm_kb=limits.smem_per_sm / 1024,
        max_smem_per_cta_kb=limits.smem_per_cta / 1024,
        occupancy_model_supported=limits.supported,
        mma_atoms=MappingProxyType(ir.architecture.mma_atoms),
        mma_aliases=MappingProxyType(isa["aliases"]),
        dequant_order=MappingProxyType(
            {k: tuple(values) for k, values in isa["dequant_order"].items()}
        ),
    )
    object.__setattr__(cap, "_bound_constraints", ir)
    return _ResolvedArchitecture(cap, ir.architecture)


def _host_configurations() -> Callable[[ConstraintIR], Configuration]:
    parent: Configuration = current_config()
    spellings: dict[str, str] = parent.memoize(_format_aliases)
    aliases: dict[str, str] = {
        key: name for key, name in spellings.items() if key != name
    }

    @lru_cache(maxsize=32)
    def bind(ir: ConstraintIR) -> Configuration:
        # A trace needs a concrete tensor dtype before any target-specific
        # lowering. Restore the complete storage/activation convention under
        # which the physical image was built, retaining the caller's policies.
        rows: dict[str, dict[str, Any]] = ir.layouts
        # A pinned view may be passed into another operation. Reuse the
        # caller's snapshot only if its entire vocabulary agrees; comparing
        # the active dtype would leak private aliases across a device sweep.
        if aliases == ir.aliases and rows.keys() == FORMATS.keys() and all(
            layout["trace_dtype"] == FORMATS[key].trace_dtype
            and layout["packed"] == FORMATS[key].packed
            and layout["sparse"] == FORMATS[key].sparse
            and layout["activation_bytes"] == FORMATS[key].activation_bytes
            and ir.profile.storage_bytes(key) == FORMATS[key].storage_bytes
            for key, layout in rows.items()
        ):
            return parent
        for key, layout in rows.items():
            layout["storage_bytes"] = ir.profile.storage_bytes(key)
            layout["aliases"] = []
            # Only other devices in a sweep need the caller's rate rules.
            # The pinned device has already resolved its complete rate table.
            layout["rates"] = parent.catalog("formats").get(key, {}).get("rates", ())
        for spelling, canonical in ir.aliases.items():
            if canonical in rows:
                rows[canonical]["aliases"].append(spelling)
        return parent.bind_catalog("formats", rows, source=ir.revision())

    return bind


def host_configuration(
    target: str | GPU | DeviceSelection | ConstraintIR | None,
) -> Configuration:
    """Bind detached formats for live traces; keep presets on the existing snapshot."""
    config: Configuration = current_config()
    if isinstance(target, DeviceSelection):
        target = target.gpu
    if isinstance(target, _HostDevice):
        target = target._bound_constraints
    if isinstance(target, ConstraintIR):
        return config.memoize(_host_configurations)(target)
    return config
