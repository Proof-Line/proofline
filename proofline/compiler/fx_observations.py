"""Observe the tensor-to-Python boundary independently of FX tracing."""

from __future__ import annotations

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
from proofline.experiments.measurement.runtime import preserve_rng
from proofline.experiments.measurement.snapshots import _snapshot_input_state


class _HostResults(TorchFunctionMode):
    """Record the ordered non-Tensor results, not their potentially private values."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[Any, type]] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if not isinstance(result, torch.Tensor):
            self.events.append((func, type(result)))
        return result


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
) -> list[list[tuple[Any, type]]] | None:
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
        with _HostResults() as host:
            private(*args)
        current = _attributes(private)
        if attributes.keys() != current.keys() or _input_mutated(
            before, tuple(current[key] for key in attributes)
        ):
            return None
        observations.append(host.events)
    return observations
