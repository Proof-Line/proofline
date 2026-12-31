"""Isolate ordinary dense tensor state. Also embedded in standalone workers."""

import collections
import copy
import functools
import random
import types
import warnings
from collections.abc import Iterable, Iterator
from decimal import Decimal
from enum import Enum, EnumMeta
from fractions import Fraction
from itertools import pairwise
from typing import Any, TypeVar

import torch
from torch import nn

_Callable = TypeVar("_Callable", bound=collections.abc.Callable)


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


_EXACT_IMMUTABLE_SCALAR_TYPES = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        range,
        type(Ellipsis),
        type(NotImplemented),
        Fraction,
        Decimal,
        torch.dtype,
        torch.device,
        torch.layout,
        torch.memory_format,
    }
)


def _is_exact_immutable_scalar(val: Any) -> bool:
    """Exact-class scalar allowlist rejecting primitive subclasses like `StatefulInt(int)` via identity-only `is` checks."""
    t = type(val)
    return any(t is allowed for allowed in _EXACT_IMMUTABLE_SCALAR_TYPES)


_SEQUENCES = (list, tuple, set, frozenset, collections.deque)
_CONTAINERS = (dict, *_SEQUENCES, bytearray, collections.OrderedDict)
_STATE_TYPES = (nn.Module, *_CONTAINERS, types.SimpleNamespace, functools.partial)


def _members(obj: Any) -> Iterator[tuple[str, Any]]:
    """Ordered edges, including keys. Never ask user objects for equality or repr."""
    if isinstance(obj, torch.Tensor):
        yield from _static_dict_items(_static_instance_dict(obj))
        return
    if isinstance(obj, functools.partial):
        for name in ("func", "args", "keywords"):
            yield name, vars(functools.partial)[name].__get__(obj)
    if isinstance(obj, collections.defaultdict):
        yield "default_factory", collections.defaultdict.default_factory.__get__(obj)
    if isinstance(obj, dict):
        for key, value in _static_dict_items(obj):
            yield "<key>", key
            yield key if type(key) is str else "<value>", value
    elif isinstance(obj, _SEQUENCES):
        for idx, value in enumerate(_static_seq_iter(obj)):
            yield str(idx), value
    elif isinstance(obj, bytearray):
        for byte in bytearray.__iter__(obj):
            yield str(byte), None
    if type(obj) not in _CONTAINERS:
        for key, value in _iter_instance_attr_items(obj):
            yield key if type(key) is str else "<attr>", value


def _view_chain(t: torch.Tensor) -> Iterator[torch.Tensor]:
    cur: Any = t
    seen: set[int] = set()
    while torch.is_tensor(cur) and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur._base


def _grad_dtype_override(t: torch.Tensor) -> tuple[torch.dtype | None, ...]:
    # Both None and the tensor's own dtype can be explicit overrides.
    return (t.grad_dtype,) if t.is_leaf and getattr(t, "_has_grad_dtype_override", False) else ()


def _snapshot_issue(t: torch.Tensor, *, capture_grad_dtype: bool = False) -> str | None:
    """State outside Tensor.__dict__ that a private copy cannot reproduce."""
    for cur in _view_chain(t):
        # Reject dispatch wrappers before touching storage or asking for
        # addresses. Functional and zero tensors may have no readable
        # backing bytes; mutable data_ptr() materializes a lazy clone.
        if type(cur) is not torch.Tensor and type(cur) is not nn.Parameter:
            return "a custom tensor subclass"
        if torch.is_inference(cur):
            return "an inference tensor"
        if torch._is_functional_tensor(cur):
            return "a functional tensor"
        if torch._C._functorch.is_functorch_wrapped_tensor(cur):
            return "a functorch transform wrapper"
        if torch._is_zerotensor(cur):
            return "an unmaterialized zero tensor"
        if cur.layout == torch.strided and hasattr(torch._C, "_is_cow_tensor") and torch._C._is_cow_tensor(cur):
            return "a copy-on-write tensor"
        # A plain Tensor and a byte-identical copy can still differ on
        # attributes of the storage shared by every one of its views.
        storage = _storage_key(cur)
        if isinstance(storage, torch.UntypedStorage):
            attrs = _static_instance_dict(storage)
            if attrs is not None and dict.__len__(attrs):
                return "custom storage attributes"
        # Inference mode can hide even an existing tangent from unpack_dual.
        # Probe the original, including its view base, before detach or cast.
        with torch.inference_mode(False), torch.no_grad():
            if torch.autograd.forward_ad.unpack_dual(cur).tangent is not None:
                return "a forward AD tangent"
        for name in ("_backward_hooks", "_post_accumulate_grad_hooks"):
            hooks = getattr(cur, name, None)
            # Deserialization and handle.remove() can leave an empty
            # registry. Allow arithmetic on it, but not registry reads.
            if hooks is not None and (type(hooks) not in (dict, collections.OrderedDict) or hooks):
                return f"registered tensor hooks ({name})"
        if not (capture_grad_dtype and cur is t) and _grad_dtype_override(cur):
            return "a grad_dtype override"
    return None


def _tensor_attributes(t: torch.Tensor, error: type[Exception] = ValueError) -> bool | None:
    """Parameter reconstruction and detach need not preserve Python payloads."""
    if issue := _snapshot_issue(t):
        raise error(f"Cannot snapshot {issue}")
    persistent = None
    for cur in _view_chain(t):
        attrs = _static_instance_dict(cur)
        if not attrs:
            continue
        # nn.Buffer is a plain tensor with two registration flags.
        if len(attrs) != 2 or attrs.get("_is_buffer") is not True or type(attrs.get("persistent")) is not bool:
            raise error("Cannot snapshot custom tensor attributes")
        if cur is t:
            persistent = attrs["persistent"]
    return persistent


def _tensor_or_base_has_grad(t: torch.Tensor) -> bool:
    """Check before detach or deepcopy, which can drop accumulated gradients."""
    for cur in _view_chain(t):
        if cur.is_leaf or cur.retains_grad:
            grad = cur.grad
        else:
            # A non-leaf can still have a manually assigned grad. Torch
            # warns when inspecting this slot if it is empty.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", r"The \.grad attribute of a Tensor that is not a leaf Tensor", UserWarning,
                )
                grad = cur.grad
        if grad is not None:
            return True
    return False


_SNAPSHOT_HISTORY = frozenset({
    "_version", "is_leaf", "grad_fn", "_grad_fn", "retains_grad", "output_nr", "grad_dtype", "_has_grad_dtype_override",
    "_backward_hooks", "_post_accumulate_grad_hooks", "register_hook", "register_post_accumulate_grad_hook",
})
_DETACHED_READS = _SNAPSHOT_HISTORY | {"_base", "_is_view"}


_ALLOCATION_READS = frozenset({"is_shared", "is_pinned", "untyped_storage", "storage", "_typed_storage"})


def _ordinary_allocation(t: torch.Tensor) -> bool:
    # A raw storage handle exposes backing-file, pinning, sharing and
    # resizability flags. A private clone only reproduces the ordinary case.
    return (
        t.device.type == "cpu" and t.layout == torch.strided
        and not t.is_shared() and not t.is_pinned() and t.untyped_storage().resizable()
    )


class _SnapshotReads(torch.overrides.TorchFunctionMode):
    """Reject observations that could differ on both copies of a probe.

    A path guarded by torch.is_tensor(x) won't consult an FX proxy.
    Intercept actual eager reads during validation, never in timed regions.
    The paired runner reconstructs view bases; detached FX/worker copies
    preserve storage aliasing but not the autograd view chain.
    """

    def __init__(
        self, error: type[Exception] = ValueError, *, detached: bool = True,
        storage_sources: collections.abc.Callable[[], Iterable[torch.Tensor]] | None = None,
    ) -> None:
        super().__init__()
        self.error = error
        self.storage_sources = storage_sources
        self.unsupported = _DETACHED_READS if detached else _SNAPSHOT_HISTORY

    def __torch_function__(self, func: Any, types: Any, args: tuple = (), kwargs: Any = None) -> Any:
        name = getattr(func, "__name__", "")
        if name in ("__get__", "__set__"):
            name = getattr(func.__self__, "__name__", "")
        # Check originals only if an operator asks for raw allocation
        # details. Ordinary math on a shared or borrowed input is fine.
        if name in self.unsupported or (
            name in _ALLOCATION_READS and (
                self.storage_sources is None or not all(map(_ordinary_allocation, self.storage_sources()))
            )
        ):
            raise self.error(f"Cannot preserve tensor.{name} during snapshot validation")
        return func(*args, **(kwargs or {}))


def _immutable_type(cls: type) -> bool:
    # CPython Py_TPFLAGS_IMMUTABLETYPE. A user class is itself a writable
    # object, even when all its current attributes are plain scalars.
    return bool(type.__getattribute__(cls, "__flags__") & (1 << 8))


def _check_class_defaults(cls: type, error: type[Exception]) -> None:
    """Class data and function defaults are shared, not deep-copied."""
    seen: set[int] = set()
    for name, default in type.__getattribute__(cls, "__dict__").items():
        # Class construction metadata and FX's generated call wrapper
        # aren't instance data. Don't bind methods or invoke descriptors.
        if name in {
            "__annotations__", "__slots__", "__slotnames__", "__constants__", "__jit_unused_properties__",
            "__orig_bases__", "__parameters__", "__type_params__", "__dataclass_fields__",
            "__dataclass_params__", "__new__",
        }:
            continue
        if (cls is nn.Module and name == "T_destination") or (
            name == "_wrapped_call" and issubclass(cls, torch.fx.GraphModule)
        ):
            continue
        todo = [default]
        while todo:
            value = todo.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            kind = type(value)
            if issubclass(kind, (Enum, EnumMeta)):
                raise error(f"Cannot isolate shared Enum class default: {name}")
            if _is_exact_immutable_scalar(value):
                continue
            if kind is tuple or kind is frozenset or kind is torch.Size:
                todo.extend(_static_seq_iter(value))
            elif kind is types.FunctionType:
                todo.extend(value.__defaults__ or ())
                todo.extend((value.__kwdefaults__ or {}).values())
            elif kind in (staticmethod, classmethod):
                todo.append(value.__func__)
            elif kind is property:
                todo.extend((value.fget, value.fset, value.fdel))
            elif kind in (
                types.MemberDescriptorType, types.GetSetDescriptorType, types.MethodDescriptorType,
                types.ClassMethodDescriptorType, types.WrapperDescriptorType,
            ):
                continue
            elif kind is types.BuiltinFunctionType and (
                value.__self__ is None or isinstance(value.__self__, types.ModuleType)
            ):
                continue
            elif issubclass(kind, type) and _immutable_type(value):
                continue
            else:
                raise error(f"Cannot isolate mutable class default: {name}")


class _ModuleState:
    """Retain immediate references at every reachable ordinary state object.

    An outer dict can be unchanged while its child list changes. Visiting each
    owner once handles both cycles and shared children. Retaining the references
    also prevents object id reuse from hiding a replacement.
    """

    def __init__(self, root: Any, *, error: type[Exception] = ValueError) -> None:
        self.tensors: dict[int, tuple[str, torch.Tensor]] = {}
        self.tensor_edges: list[tuple[str, torch.Tensor]] = []
        self.owners: set[Any] = set()
        self.bindings: list[tuple[str, Any, tuple[tuple[str, Any], ...]]] = []
        self.structure: list[tuple[Any, ...]] = []
        seen: dict[int, int] = {}
        checked_classes: set[int] = set()
        todo: list[tuple[str, Any]] = [("", root)]
        while todo:
            path, obj = todo.pop()
            if isinstance(obj, torch.Tensor):
                if id(obj) not in self.tensors:
                    _tensor_attributes(obj, error)
                    if _tensor_or_base_has_grad(obj):
                        raise error(f"Cannot snapshot accumulated .grad at {path}")
                    self.bindings.append((path, obj, tuple(_members(obj))))
                self.tensor_edges.append((path, obj))
                self.tensors.setdefault(id(obj), (path, obj))
                self.owners.add(_storage_key(obj))
                continue
            # Record the original structure without calling user equality
            # or repr. A custom copy can reset a scalar, swap a submodule
            # or split shared configuration without changing tensor layout.
            if _is_exact_immutable_scalar(obj):
                value = obj.hex() if type(obj) is float else obj
                self.structure.append((path, type(obj), value))
                continue
            # Enum members are process-wide singletons. Even a member
            # with a scalar value and no custom fields can acquire state
            # on its first call. A post-call check is already too late.
            if issubclass(type(obj), (Enum, EnumMeta)):
                raise error(f"Cannot isolate shared Enum state at {path or '<root>'}")
            if isinstance(obj, (type, types.FunctionType, types.BuiltinFunctionType)):
                self.structure.append((path, id(obj)))
            # GraphModule regenerates a fresh Python class for each copy.
            kind = torch.fx.GraphModule if isinstance(obj, torch.fx.GraphModule) else type(obj)
            count = len(seen)
            index = seen.setdefault(id(obj), count)
            self.structure.append((path, id(kind), index))
            if index < count:
                continue
            # deepcopy treats a built-in method as atomic, even when its
            # receiver is a mutable list or tensor. Follow the receiver on
            # both sides of the copy so the overlap check sees that edge.
            if isinstance(obj, (types.BuiltinFunctionType, types.MethodType, types.MethodWrapperType)):
                if isinstance(obj, types.MethodType):
                    todo.append((f"{path}.__func__", obj.__func__))
                receiver = obj.__self__
                if not isinstance(receiver, types.ModuleType):
                    todo.append((f"{path}.__self__", receiver))
                continue
            if isinstance(obj, types.FunctionType):
                # Functions held as state are shared too. Even a closure
                # containing only an int can rebind its nonlocal cell.
                self.owners.update(id(cell) for cell in obj.__closure__ or ())
                if obj.__dict__:
                    todo.append((f"{path}.__dict__", obj.__dict__))
                todo.append((f"{path}.__defaults__", obj.__defaults__))
                todo.append((f"{path}.__kwdefaults__", obj.__kwdefaults__))
                continue
            if isinstance(obj, type):
                # FX records the tracer implementation as code metadata.
                if not _immutable_type(obj) and not (
                    path.rsplit(".", 1)[-1] == "_tracer_cls" and issubclass(obj, torch.fx.Tracer)
                ):
                    raise error(f"Cannot isolate shared class object at {path}")
                continue
            if isinstance(obj, torch.fx.Graph):
                continue
            if isinstance(obj, slice):
                todo.extend((path, item) for item in (obj.start, obj.stop, obj.step))
                continue
            # A private cursor or RNG can advance without changing any of
            # its Python fields. A successful deepcopy doesn't make that
            # transition visible in an FX graph or a pure-operator check.
            if isinstance(obj, (Iterator, random.Random, torch.Generator)) or not (
                isinstance(obj, _STATE_TYPES) or _has_inspectable_python_state(obj)
            ):
                raise error(f"Cannot isolate opaque module state at {path}: {type(obj).__name__}")
            # A class default is reachable via self just like an
            # instance field, but is absent from the instance dictionary.
            if type(obj) not in _CONTAINERS:
                for cls in type(obj).__mro__:
                    if id(cls) in checked_classes:
                        continue
                    checked_classes.add(id(cls))
                    _check_class_defaults(cls, error)
            members = tuple(_members(obj))
            if type(obj) not in (tuple, frozenset, torch.Size):
                self.owners.add(id(obj))
                attrs = _static_instance_dict(obj)
                if attrs is not None:
                    self.owners.add(id(attrs))
                self.bindings.append((path, obj, members))
            todo.extend((f"{path}.{key}" if path else key, value) for key, value in members)

    def check_inputs(self, inputs: tuple[Any, ...], *, error: type[Exception] = ValueError) -> None:
        # The model and the input group are copied independently. That is
        # only sound when no caller allocation crosses the boundary.
        if inputs:
            arguments = {_storage_key(t) for _, t in _operand_tensors(inputs, error=error)}
            if not self.owners.isdisjoint(arguments):
                raise error("Input tensor aliases module state")
            _check_overlap(self.owners | arguments, error)

    def changed(self, *, ignore_root: set[str] | None = None) -> str | None:
        for path, obj, before in self.bindings:
            after = tuple(_members(obj))
            if not path and ignore_root:
                after = tuple(pair for pair in after if pair[0] not in ignore_root)
            for (name, old), (key, new) in zip(before, after, strict=False):
                if name != key or old is not new:
                    return f"{path}.{name}" if path else name
            if len(before) != len(after):
                return path or "<module>"
        return None


def _storage_bytes(storage: torch.UntypedStorage) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage)


def _stamp(t: torch.Tensor) -> tuple[Any, ...]:
    attributes = _tensor_attributes(t)
    return (
        t._version, id(t.untyped_storage()), t.data_ptr(), t.shape, t.stride(), t.storage_offset(),
        t.dtype, t.device, t.requires_grad, _tensor_or_base_has_grad(t), attributes,
        t.is_conj(), t.is_neg(),
    )


class _CallState:
    """Check one private call, including writes outside a tensor's logical view."""

    def __init__(self, owner: Any, inputs: tuple[Any, ...]) -> None:
        self.module = _ModuleState(owner)
        tensors = {id(t): t for t in inputs if torch.is_tensor(t)}
        tensors.update((key, t) for key, (_, t) in self.module.tensors.items())
        # Hold each allocation and its bytes once, not a logical clone per
        # view. A .data write can bypass _version, and -0. compares equal
        # to +0. despite changing subsequent computations.
        self.stores = {
            s: _storage_bytes(s).clone() for s in {t.untyped_storage() for t in tensors.values()}
        }
        self.stamps = [(t, _stamp(t)) for t in tensors.values()]

    def unchanged(self) -> bool:
        return (
            self.module.changed() is None
            and all(_stamp(t) == stamp for t, stamp in self.stamps)
            and all(torch.equal(_storage_bytes(s), data) for s, data in self.stores.items())
        )


def _check_views(
    original: Iterable[tuple[str, torch.Tensor]],
    private: Iterable[tuple[str, torch.Tensor]],
    *,
    error: type[Exception] = ValueError,
    converted: bool = False,
) -> None:
    """A copy or device/dtype conversion must preserve object and storage ties."""
    stores: set[Any] = set()

    def signature(items: Iterable[tuple[str, torch.Tensor]]) -> tuple[list[tuple[Any, ...]], list[Any]]:
        objects: dict[int, int] = {}
        groups: dict[Any, int] = {}
        result = []
        for name, t in items:
            storage = _storage_key(t)
            stores.add(storage)
            layout = (tuple(t.stride()), t.storage_offset()) if t.layout == torch.strided else ()
            result.append((
                name, objects.setdefault(id(t), len(objects)), groups.setdefault(storage, len(groups)),
                type(t), _tensor_attributes(t, error), None if converted else (t.device, t.dtype),
                t.requires_grad, t.layout, tuple(t.shape), layout,
                t.is_conj(), t.is_neg(),
            ))
        return result, list(groups)

    before, sources = signature(original)
    after, copies = signature(private)
    if before != after:
        raise error("Tensor snapshot changed aliases, flags or view layout")
    _check_overlap(stores, error)
    if not converted:
        # Check each dense allocation once, before any conversion. Byte
        # equality preserves signed zero, NaN payloads and lazy view bits.
        for src, dst in zip(sources, copies, strict=True):
            if not isinstance(src, torch.UntypedStorage) or src.device.type not in ("cpu", "cuda"):
                continue
            if not isinstance(dst, torch.UntypedStorage) or not torch.equal(_storage_bytes(src), _storage_bytes(dst)):
                raise error("Tensor snapshot changed storage contents")


def _check_overlap(stores: set[Any], error: type[Exception]) -> None:
    # Separate frombuffer/from_numpy wrappers may cover the same bytes.
    # deepcopy keys by storage identity and cannot reproduce this overlap.
    ranges = []
    for store in stores:
        if isinstance(store, torch.UntypedStorage) and store.device.type in ("cpu", "cuda") and store.nbytes():
            start = store.data_ptr()
            ranges.append((str(store.device), start, start + store.nbytes()))
    ranges.sort()
    for (device, _, end), (other, start, _) in pairwise(ranges):
        if device == other and start < end:
            raise error("Tensor snapshot has overlapping storage allocations")


def _toggle_views(value: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    if template.is_conj():
        value = value.conj()
    if template.is_neg():
        value = torch._neg_view(value)
    return value


def _tensor_memo(tensors: Iterable[Any]) -> dict[int, Any]:
    # Parameter.__deepcopy__ clones each value separately. Tensor.__deepcopy__
    # materializes conjugate/negative bits *after* copying storage. Instead
    # copy the physical view into the common memo, then restore the bits.
    memo: dict[int, Any] = {}
    for t in tensors:
        if type(t) not in (torch.Tensor, nn.Parameter) or t.layout != torch.strided or id(t) in memo:
            continue
        if type(t) is not nn.Parameter and not (t.is_conj() or t.is_neg()):
            continue
        physical = _toggle_views(t.detach(), t)
        value = _toggle_views(copy.deepcopy(physical, memo), t)
        if type(t) is nn.Parameter:
            value = nn.Parameter(value, requires_grad=t.requires_grad)
        else:
            value.requires_grad_(t.requires_grad)
        memo[id(t)] = value
    return memo


def _copy_callable(
    model: _Callable, *, error: type[Exception] = ValueError, inputs: tuple[Any, ...] = (),
) -> _Callable:
    source = _ModuleState(model, error=error)
    source.check_inputs(inputs, error=error)
    snapshot = copy.deepcopy(model, _tensor_memo(value for _, value in source.tensors.values()))
    # Even a new top-level object may retain a child, container or tensor view.
    # Check before changing modes or making the first call.
    private = _ModuleState(snapshot, error=error)
    private.check_inputs(inputs, error=error)
    if not source.owners.isdisjoint(private.owners):
        raise error("Module snapshot shares module or tensor state with its source")
    _check_views(source.tensor_edges, private.tensor_edges, error=error)
    if source.structure != private.structure:
        raise error("Module snapshot changed Python state or object ties")
    return snapshot


def _copy_operands(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Copy flat operands as a group, keeping ties but not caller storage."""
    tensors = list(_operand_tensors(inputs))
    original = {_storage_key(t) for _, t in tensors}
    private = copy.deepcopy(inputs, _tensor_memo(inputs))
    if any(isinstance(t, torch.Tensor) and _storage_key(t) in original for t in private):
        raise ValueError("Operand snapshot shares tensor state with its source")
    _check_views(tensors, _operand_tensors(private))
    return private


def _operand_tensors(
    args: tuple[Any, ...], *, error: type[Exception] = ValueError,
) -> Iterator[tuple[str, torch.Tensor]]:
    for i, t in enumerate(args):
        if isinstance(t, torch.Tensor):
            _tensor_attributes(t, error)
            if _tensor_or_base_has_grad(t):
                raise error(f"Cannot snapshot accumulated .grad at input {i}")
            yield str(i), t
