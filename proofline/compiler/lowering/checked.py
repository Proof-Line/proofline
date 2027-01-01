"""Portable per-call selection for the read-only, lifted tensor dialect.

The compiler bundles this file and its two Torch-only dependencies. The
linked Torch expression is authoritative. Only private copies enter the
candidate. A decision describes a result, not proof of kernel coverage.
"""

from collections import OrderedDict
from importlib import import_module

import torch

from proofline.experiments.measurement.operands import (
    ReadOnlyInputs,
    _owner,
    _sample_inputs,
    _UnsupportedSample,
)
from proofline.experiments.measurement.values import pointwise_errors


def _fresh_result(value, operands):
    """A single independent dense output, not a view or caller-owned storage."""
    if _owner(value) is not value or value.device != operands[0].device:
        return False
    # Different storage objects may cover overlapping external byte ranges.
    start = value.data_ptr()
    end = start + value.untyped_storage().nbytes()
    for x in operands:
        storage = x.untyped_storage()
        if start < storage.data_ptr() + storage.nbytes() and storage.data_ptr() < end:
            return False
    return True


def _layout(value):
    storage = value.untyped_storage()
    return (
        value.stride(),
        value._version,
        storage.resizable(),
        value.is_pinned(),
        storage.data_ptr() % 64,
    )


def _checked_result(entry, expected, inputs, private, names, kernels, atol, rtol):
    # _sample_inputs copied args and lifted state as one graph, including ties.
    count = len(private) - len(names)
    state = dict(zip(names, private[count:], strict=True))
    before = ReadOnlyInputs(private)
    routes = {}
    try:
        actual = entry(state, *private[:count], _routes=routes)
    except Exception:
        # This boundary covers candidate execution only. Do not hide errors
        # in the reference, verifier, or random-state restoration.
        return expected, "reference:execution_failed"
    writes, draws = before.changes()
    if (
        writes
        or draws
        or tuple(state) != names
        or any(
            state[name] is not tensor
            for name, tensor in zip(names, private[count:], strict=True)
        )
    ):
        return expected, "reference:effects"
    if any(routes.get(key) != "triton" for key in kernels):
        return expected, "reference:incomplete_dispatch"
    independent = _fresh_result(actual, private + inputs + (expected,))
    if not independent or _layout(actual) != _layout(expected):
        return expected, "reference:output_contract"
    reason, _ = pointwise_errors(expected, actual, rtol, atol)
    if reason:
        return expected, "reference:values"
    return actual, "checked:generated"


def select_result(
    expected,
    model,
    args,
    *,
    package,
    guard,
    signature,
    vendor,
    names,
    kernels,
    atol,
    rtol,
):
    """Choose this invocation's result. Never replay a previous pass by shape."""
    if not signature or not package or torch.is_inference_mode_enabled():
        return expected, "reference:runtime"
    # The reference has already done its own attribute accesses. Do not
    # repeat user mapping lookups or invoke a module descriptor a second time.
    if names and (
        (type(model) is not dict and type(model) is not OrderedDict)
        or any(type(key) is not str for key in model)
    ):
        return expected, "reference:state"
    inputs = args + tuple(model[name] for name in names)
    shapes, dtypes = zip(*signature, strict=True)
    if len(set(dtypes)) != 1 or not guard(shapes, dtypes, vendor, *inputs):
        return expected, "reference:domain"
    device = inputs[0].device
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return expected, "reference:capture"

    try:
        private = _sample_inputs(inputs)
        if not _fresh_result(expected, inputs):
            return expected, "reference:output_contract"
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            try:
                entry = import_module("._triton", package).run_fused_module
            except (AttributeError, ImportError, OSError, SyntaxError):
                return expected, "reference:unavailable"
            return _checked_result(
                entry, expected, inputs, private, names, kernels, atol, rtol
            )
    except _UnsupportedSample:
        return expected, "reference:unsupported"
