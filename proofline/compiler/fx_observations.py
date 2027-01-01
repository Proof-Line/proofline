"""Observe the tensor-to-Python boundary independently of FX tracing."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import torch
from torch import fx, nn
from torch.overrides import TorchFunctionMode

from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _static_named_modules,
)
from proofline.experiments.measurement.mutation import _input_mutated
from proofline.experiments.measurement.oracle import snapshot_call
from proofline.experiments.measurement.oracle_effects import bindings
from proofline.experiments.measurement.runtime import preserve_rng
from proofline.experiments.measurement.snapshots import _snapshot_input_state


@dataclass(frozen=True, slots=True)
class _Observation:
    events: tuple[Any, ...]
    returned: Any
    host_reads: int


class _CallTrace(TorchFunctionMode):
    """Compare dataflow even when a special value masks a different operation.

    Only counts go into the public report. Use weak references for temporaries:
    retaining every intermediate could exhaust memory or change its lifetime.
    """

    def __init__(self, model: nn.Module, args: tuple[Any, ...]) -> None:
        super().__init__()
        self.events: list[Any] = []
        self.host_reads = 0
        self._names: dict[int, str] = {}
        for name, tensor in bindings(model).items():
            self._names.setdefault(id(tensor), name)
        self._values: dict[int, tuple[weakref.ReferenceType, int]] = {}
        self._next = 0
        self._token(args)  # Input ordinals must not depend on first use.

    def _token(self, obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            if id(obj) in self._names:
                return "state", self._names[id(obj)]
            previous = self._values.get(id(obj))
            if previous is None or previous[0]() is not obj:
                self._values[id(obj)] = weakref.ref(obj), self._next
                self._next += 1
            return "value", self._values[id(obj)][1]
        if isinstance(obj, tuple):
            return tuple, tuple(self._token(v) for v in tuple.__iter__(obj))
        if isinstance(obj, list):
            return list, tuple(self._token(v) for v in list.__iter__(obj))
        if isinstance(obj, dict):
            return dict, tuple(
                (self._token(k), self._token(v)) for k, v in dict.items(obj)
            )
        if isinstance(obj, slice):
            return slice, self._token((obj.start, obj.stop, obj.step))
        if type(obj) is float:
            return float, obj.hex()
        if type(obj) in (
            str,
            bool,
            int,
            complex,
            torch.dtype,
            torch.device,
            torch.memory_format,
        ):
            return type(obj), obj
        # Never compare arbitrary user values, arrays or physical addresses.
        return type(obj)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        operands = self._token((args, kwargs or {}))
        result = func(*args, **(kwargs or {}))
        if not isinstance(result, torch.Tensor):
            self.host_reads += 1
        # Pointer values, for example, need not match across private copies.
        output = (
            self._token(result)
            if isinstance(result, (torch.Tensor, tuple, list))
            else type(result)
        )
        self.events.append((func, operands, output))
        return result

    def finish(self, output: Any) -> _Observation:
        return _Observation(tuple(self.events), self._token(output), self.host_reads)


def _attributes(model: nn.Module) -> dict[tuple[str, str], Any]:
    # FX keeps leaf modules intact. For inlined modules only parameters
    # and buffers have a state transition checked by the tensor oracle.
    tracer = fx.Tracer()
    result = {}
    for path, module in _static_named_modules(model):
        if isinstance(module, fx.GraphModule) or (
            path and tracer.is_leaf_module(module, path)
        ):
            continue
        for name, value in _iter_instance_attr_items(module, skip_nn_internal=True):
            result[path, name] = value
    return result


@preserve_rng()
@torch.no_grad()
def host_observations(
    model: nn.Module, inputs: tuple[Any, ...], calls: int
) -> list[_Observation] | None:
    """Replay separately: the instrumented run cannot serve as value evidence.

    A missing host read can hide a future branch even when today's two
    results agree. Matching observations do not prove all Python control
    flow was captured. In particular, this mode only sees Torch overrides.
    """
    private, args = snapshot_call(model, inputs)
    private.eval()
    attributes = _attributes(private)
    before = _snapshot_input_state(tuple(attributes.values()))
    observations = []
    for _ in range(calls):
        with _CallTrace(private, args) as trace:
            output = private(*args)
        current = _attributes(private)
        if attributes.keys() != current.keys() or _input_mutated(
            before, tuple(current[key] for key in attributes)
        ):
            return None
        observations.append(trace.finish(output))
    return observations
