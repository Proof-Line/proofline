"""Isolate ordinary dense tensor state. Also embedded in standalone workers."""

import copy
from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

import torch
from torch import nn

_Module = TypeVar("_Module", bound=nn.Module)


def _storage_key(tensor: torch.Tensor) -> Any:
    try:
        return tensor.untyped_storage()
    except (RuntimeError, NotImplementedError):
        # Sparse/wrapper tensors can be storage-less; preserve object ties.
        return id(tensor)


def _state_tensors(model: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    for path, mod in model.named_modules():
        for bindings in (mod._parameters, mod._buffers, vars(mod)):
            for name, value in bindings.items():
                if isinstance(value, torch.Tensor):
                    yield f"{path}.{name}" if path else name, value


def _state_owners(model: nn.Module) -> set[Any]:
    owners: set[Any] = set()
    for mod in model.modules():
        owners.update(map(id, (mod, vars(mod), mod._parameters, mod._buffers, mod._modules)))
    for _, tensor in _state_tensors(model):
        owners.add(_storage_key(tensor))
    return owners


def _parameter_memo(tensors: Iterable[Any]) -> dict[int, Any]:
    # Parameter.__deepcopy__ clones values individually. Seed a shared
    # storage memo for ordinary parameters and their buffer/input views.
    memo: dict[int, Any] = {}
    for p in tensors:
        if type(p) is nn.Parameter and p.layout == torch.strided and id(p) not in memo:
            value = copy.deepcopy(p.detach(), memo)
            memo[id(p)] = nn.Parameter(value, requires_grad=p.requires_grad)
    return memo


def _copy_module(model: _Module, *, error: type[Exception] = ValueError) -> _Module:
    snapshot = copy.deepcopy(model, _parameter_memo(model.parameters()))
    # A custom __deepcopy__ can share a child, registry or detached view.
    # Check before changing modes or making the first call.
    if not _state_owners(model).isdisjoint(_state_owners(snapshot)):
        raise error("Module snapshot shares module or tensor state with its source")
    return snapshot


def _copy_operands(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Copy flat operands as a group, keeping ties but not caller storage."""
    private = copy.deepcopy(inputs, _parameter_memo(inputs))
    original = {_storage_key(t) for t in inputs if isinstance(t, torch.Tensor)}
    if any(isinstance(t, torch.Tensor) and _storage_key(t) in original for t in private):
        raise ValueError("Operand snapshot shares tensor state with its source")
    return private
