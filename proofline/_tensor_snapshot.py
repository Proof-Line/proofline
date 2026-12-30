"""Isolate ordinary dense tensor state. Also embedded in standalone workers."""

import collections
import copy
import functools
import types
from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

import torch
from torch import nn

_Module = TypeVar("_Module", bound=nn.Module)


_NN_INTERNAL_DICT_KEYS = frozenset(
    {
        "_modules",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_is_full_backward_hook",
        "training",
        "_version",
    }
)

_INTERNAL_MEMBER_DESCRIPTOR_CLASSES = (
    complex,  # real/imag are numeric payload, not user slots on NumPy complex128.
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
    types.CodeType,
    types.FrameType,
    types.TracebackType,
    functools.partial,
    collections.defaultdict,
)


def _static_instance_dict(obj: Any) -> dict[str, Any] | None:
    """Read an object's `__dict__` statically via C descriptor without triggering user `__getattribute__` or user `__dict__` properties."""
    for cls in type(obj).__mro__:
        cls_d = type.__getattribute__(cls, "__dict__")
        if "__dict__" in cls_d:
            desc = cls_d["__dict__"]
            if isinstance(desc, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                try:
                    d = desc.__get__(obj, type(obj))
                    return d if isinstance(d, dict) else None
                except Exception:  # noqa: BLE001 - opaque extension descriptors may fail arbitrarily
                    return None
            # User-defined descriptor (e.g., @property) overriding `__dict__`: never execute getter.
            return None
    return None


def _iter_instance_attr_items(obj: Any, *, skip_nn_internal: bool = False):
    """Yield `(attr_key, val)` from `__dict__` AND ALL `MemberDescriptorType` slots across MRO (including mangled private & shadowed inherited slots.) without invoking user methods."""
    d = _static_instance_dict(obj)
    if isinstance(d, dict):
        for k, v in _static_dict_items(d):
            if skip_nn_internal and k in _NN_INTERNAL_DICT_KEYS:
                continue
            yield k, v
    seen_descs: set[int] = set()
    seen_slot_names: set[str] = set()
    for cls in type(obj).__mro__:
        if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        for attr_name, desc in cls.__dict__.items():
            if not isinstance(desc, types.MemberDescriptorType):
                continue
            did = id(desc)
            if did in seen_descs:
                continue
            seen_descs.add(did)
            if attr_name in ("__dict__", "__weakref__"):
                continue
            if skip_nn_internal and attr_name in _NN_INTERNAL_DICT_KEYS:
                continue
            try:
                val = desc.__get__(obj, type(obj))
            except AttributeError:
                continue
            key_out = (
                attr_name
                if attr_name not in seen_slot_names
                else f"{cls.__module__}.{cls.__qualname__}.{attr_name}"
            )
            seen_slot_names.add(attr_name)
            yield key_out, val


def _static_dict_items(reg: Any):
    """Iterate a dict/OrderedDict/OrderedDict-subclass registry statically without invoking user-overridden `.items()` methods."""
    if type(reg) is dict:
        return dict.items(reg)
    if isinstance(reg, collections.OrderedDict):
        return collections.OrderedDict.items(reg)
    if isinstance(reg, dict):
        return dict.items(reg)
    return ()


def _static_seq_iter(obj: Any):
    """Iterate built-in sequence/set containers via C base-type iterators without invoking overridden subclass `__iter__`."""
    cls = type(obj)
    if cls is tuple:
        return tuple.__iter__(obj)
    if cls is list:
        return list.__iter__(obj)
    if cls is set:
        return set.__iter__(obj)
    if cls is frozenset:
        return frozenset.__iter__(obj)
    if cls is collections.deque:
        return collections.deque.__iter__(obj)
    if isinstance(obj, tuple):
        return tuple.__iter__(obj)
    if isinstance(obj, list):
        return list.__iter__(obj)
    if isinstance(obj, set):
        return set.__iter__(obj)
    if isinstance(obj, frozenset):
        return frozenset.__iter__(obj)
    if isinstance(obj, collections.deque):
        return collections.deque.__iter__(obj)
    return ()


def _has_inspectable_python_state(obj: Any) -> bool:
    """Return True iff `obj` is a pure-Python instance whose entire state resides in `__dict__`/`__slots__` (no opaque C extension base)."""
    for base in type(obj).__mro__:
        if base is object:
            continue
        if not bool(base.__flags__ & (1 << 9)):  # Py_TPFLAGS_HEAPTYPE
            return False
    return True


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
