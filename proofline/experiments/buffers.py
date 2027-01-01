"""Borrow PEP 3118 float64 buffers for the lifetime of a native call."""

from __future__ import annotations

import array

import torch


def _double_buffer(flat: torch.Tensor) -> memoryview:
    """Expose aligned native doubles without changing the observed storage."""
    flat = flat.resolve_neg().resolve_conj()
    data: torch.Tensor = torch.view_as_real(flat) if flat.is_complex() else flat
    values: torch.Tensor = data.reshape(-1).contiguous()
    # numpy() permanently disables resizing on the entire shared allocation.
    # An external buffer can already be non-resizable but still need a copy
    # if its byte offset is not legal for a native double*.
    if values.untyped_storage().resizable() or values.data_ptr() % values.element_size():
        values = values.clone()
    try:
        return memoryview(values.numpy())
    except (RuntimeError, ImportError):
        return memoryview(array.array("d", values.tolist()))
