"""Private call frames for differential verification and FX capture.

The oracle does not move, cast, or reset state between calls. A CPU FP32
projection defines a separate experiment, never the original sample.
Trusted local code must keep mutable state in the frame, not globals.
"""

from __future__ import annotations

import copy
from typing import Any, TypeVar

import torch
from torch import fx

from .inputs import (
    _clone_graph,
    _validate_supported_input_graph,
    _verify_input_clone_disjoint,
    snapshot_sources,
    tensor_copy_memo,
)
from .type_inspection import (
    _has_custom_copy_protocol,
    _has_custom_metaclass_getattribute,
    _static_cls_attr,
)

_Target = TypeVar("_Target")
_Arguments = TypeVar("_Arguments")


@torch.inference_mode(False)
def snapshot_arguments(inputs: _Arguments) -> _Arguments:
    """Do not let ambient inference mode hide forward AD or drop counters."""
    _validate_supported_input_graph(inputs)
    return _clone_graph(inputs)


def _state(target: Any) -> Any:
    if _has_custom_metaclass_getattribute(type(target)):
        raise ValueError("Cannot snapshot a custom metaclass")
    if isinstance(target, fx.GraphModule):
        # An FX graph has its own deepcopy protocol and references shared
        # operator definitions. Only its runtime bindings are call state.
        if (
            _static_cls_attr(type(target), "__deepcopy__")
            is not fx.GraphModule.__deepcopy__
        ):
            raise ValueError("Cannot snapshot custom graph copy behavior")
        return target._modules, target._parameters, target._buffers
    return target


@torch.inference_mode(False)
def snapshot_call(target: _Target, inputs: _Arguments) -> tuple[_Target, _Arguments]:
    """Copy one side as a unit: an argument can be a view of module state."""
    return _copy_call(target, inputs, cpu_fp32=False)


@torch.inference_mode(False)
def project_cpu_fp32(target: _Target, inputs: _Arguments) -> tuple[_Target, _Arguments]:
    """Build a CPU simulation frame, not evidence of the original precision."""
    return _copy_call(target, inputs, cpu_fp32=True)


def _copy_call(
    target: _Target, inputs: _Arguments, *, cpu_fp32: bool
) -> tuple[_Target, _Arguments]:
    state = _state(target)
    if _has_custom_copy_protocol(state):
        raise ValueError("Cannot snapshot custom copy behavior or unsupported state")
    _validate_supported_input_graph(inputs)
    frame = (state, inputs)
    memo = tensor_copy_memo(snapshot_sources(frame), cpu_fp32=cpu_fp32)
    module, arguments = copy.deepcopy((target, inputs), memo)
    if isinstance(target, torch.nn.Module):
        if not _verify_input_clone_disjoint(frame, (_state(module), arguments)):
            raise ValueError("Cannot snapshot shared mutable module state")
    return module, arguments
