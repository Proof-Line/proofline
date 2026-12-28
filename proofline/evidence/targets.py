"""One physical binding for a complete artifact query, including nested parsers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.host.ir import physical


@contextmanager
def artifact_device(device: GPU | ConstraintIR | str | None) -> Iterator[GPU | None]:
    """Bind the physical vocabulary for all nested parsers when a device is known."""
    if device is None:
        yield None
    else:
        with physical(device) as target:
            yield target.gpu


def catalog_device(label: str) -> GPU | None:
    """Resolve an old, unversioned report's display name or preset selector."""
    for key, gpu in GPU_PRESETS.items():
        if key.lower() == label.lower() or gpu.name == label:
            return gpu
    return None


def architecture_device(arch: str) -> GPU | None:
    """Find a profile from the module ISA when no matching device was supplied."""
    from proofline.evidence.ptx_policy import preferred_device

    key: str | None = preferred_device(arch)
    if key and key in GPU_PRESETS:
        return GPU_PRESETS[key]
    for gpu in GPU_PRESETS.values():
        if gpu.arch.lower() == arch:
            return gpu
    return None


def pinned_catalog_device(device: GPU | None) -> GPU | None:
    """Pin resolved rates for execution, keeping the selector's historical object identity."""
    if device is None:
        return None
    with physical(device) as target:
        return target.gpu
