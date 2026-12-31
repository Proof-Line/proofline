"""Capture FX facts once and materialize an ordered native rewrite plan."""

from __future__ import annotations

import operator
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import GetSetDescriptorType
from typing import Any, NoReturn, TypeVar

import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from proofline._native import rewrites
from proofline._native.rewrites import Action, Kind
from proofline._tensor_snapshot import (
    _check_views,
    _copy_callable,
    _copy_operands,
    _DETACHED_READS,
    _ModuleState,
    _operand_tensors,
    _SnapshotReads,
    _tensor_attributes,
    _tensor_or_base_has_grad,
)
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy
from proofline.compiler.source_plans import native_policy
from proofline.graph.aten import _iter_tensors
from proofline.semantics import Effect, Region, capture_fx
from proofline.semantics.fx import (
    _AUGMENTED,
    _RANDOM_FUNCTIONS,
    _bind_input_storages,
    _has_custom_call,
)
from proofline.semantics.overload import overload_effects


@dataclass(frozen=True, slots=True)
class RewriteDecision:
    """One edit using source FX node names, including the original root.

    The first member anchors the replacement. Product steps use the same
    append-only slot convention as plan_matrix_chain. Work and writes describe
    matrix products only and use the selected contraction formula.
    """

    action: str
    members: tuple[str, ...]
    operands: tuple[str, ...]
    steps: tuple[tuple[int, int], ...]
    original_work: float
    replacement_work: float
    original_elements: float
    replacement_elements: float
    materialized_outputs: tuple[str, ...]


_FUNCTIONS: dict[Any, Kind] = {
    torch.zeros: Kind.ZEROS,
    torch.zeros_like: Kind.ZEROS,
    torch.ones: Kind.ONES,
    torch.ones_like: Kind.ONES,
    operator.add: Kind.ADD,
    torch.add: Kind.ADD,
    operator.sub: Kind.SUBTRACT,
    torch.sub: Kind.SUBTRACT,
    operator.mul: Kind.MULTIPLY,
    torch.mul: Kind.MULTIPLY,
    operator.truediv: Kind.DIVIDE,
    torch.div: Kind.DIVIDE,
    operator.matmul: Kind.PRODUCT,
    torch.matmul: Kind.PRODUCT,
    torch.mm: Kind.PRODUCT,
}
_METHODS: dict[str, Kind] = {"mm": Kind.PRODUCT, "matmul": Kind.PRODUCT}


def _skeleton(value: Any) -> Any:
    """The Region already carries input occurrences; intern only the call's literal structure."""
    if isinstance(value, fx.Node):
        return fx.Node
    if isinstance(value, (tuple, list)):
        return type(value), tuple(_skeleton(v) for v in value)
    if isinstance(value, dict):
        return type(value), tuple((k, _skeleton(v)) for k, v in value.items())
    if isinstance(value, slice):
        return slice, _skeleton((value.start, value.stop, value.step))
    if isinstance(value, float):
        return float, value.hex()
    return type(value), value


def _facts(
    node: fx.Node,
    gm: fx.GraphModule,
    policy: RewritePolicy,
    signatures: dict[Any, int],
    placements: dict[tuple[torch.device, torch.dtype, bool], int],
) -> rewrites.Traits:
    if node.op not in ("call_module", "call_function", "call_method"):
        return rewrites.Traits(Kind.OTHER)
    name: str = str(getattr(node.target, "__name__", node.target))
    if node.op == "call_method" and name in {"stride", "is_contiguous", "storage_offset"}:
        return rewrites.Traits(Kind.OBSERVE_LAYOUT)
    signature: int = 0
    if name not in policy.impure:
        key: Any = (node.op, node.target, _skeleton(node.args), _skeleton(node.kwargs))
        try:
            signature = signatures.setdefault(key, len(signatures) + 1)
        except TypeError:
            # Unknown literal semantics: preserve the operation as an independent call.
            pass
    if node.op == "call_module" and len(node.args) == 1 and not node.kwargs:
        mod: nn.Module = gm.get_submodule(str(node.target))
        if isinstance(mod, nn.Linear):
            trainable: bool = mod.weight.requires_grad or (
                mod.bias is not None and mod.bias.requires_grad
            )
            placement: int = placements.setdefault(
                (mod.weight.device, mod.weight.dtype, trainable), len(placements)
            )
            return rewrites.Traits(
                Kind.LINEAR,
                signature,
                placement,
                mod.in_features,
                mod.out_features,
                mod.bias is not None,
            )
        if isinstance(mod, nn.modules.conv._ConvNd) and not mod.transposed:
            return rewrites.Traits(Kind.CONVOLUTION, signature, out_features=mod.out_channels)
        if (
            isinstance(mod, nn.modules.batchnorm._BatchNorm)
            and not mod.training
            and mod.track_running_stats
        ):
            return rewrites.Traits(Kind.BATCH_NORM, signature, in_features=mod.num_features)
    kind: Kind = (
        _METHODS.get(name, Kind.OTHER)
        if node.op == "call_method"
        else _FUNCTIONS.get(node.target, Kind.OTHER)
    )
    if kind in (Kind.ZEROS, Kind.ONES):
        return rewrites.Traits(kind, signature)
    if len(node.args) != 2 or node.kwargs.keys() - {"alpha"}:
        return rewrites.Traits(Kind.OTHER, signature)
    alpha: Any = node.kwargs.get("alpha", 1.0)
    if not isinstance(alpha, (float, int)):
        return rewrites.Traits(Kind.OTHER, signature)
    left, right = node.args
    scalar: Any = right if isinstance(left, fx.Node) else left
    if isinstance(scalar, (float, int)):
        return rewrites.Traits(
            kind,
            signature,
            scalar=float(scalar),
            scalar_first=not isinstance(left, fx.Node),
            alpha=float(alpha),
        )
    if isinstance(left, fx.Node) and isinstance(right, fx.Node):
        return rewrites.Traits(kind, signature, alpha=float(alpha))
    return rewrites.Traits(Kind.OTHER, signature)


def _plan(gm: fx.GraphModule, policy: RewritePolicy, semantics: str) -> rewrites.Plan:
    region: Region = capture_fx(gm)
    signatures: dict[Any, int] = {}
    placements: dict[tuple[torch.device, torch.dtype, bool], int] = {}
    traits: list[rewrites.Traits] = [
        _facts(node, gm, policy, signatures, placements) for node in gm.graph.nodes
    ]
    return rewrites.plan(region, traits, native_policy(policy, semantics))


def plan_fx_rewrites(
    gm: fx.GraphModule, *, semantics: str = "exact", rewrite_policy: str | None = None
) -> tuple[RewriteDecision, ...]:
    """Inspect one captured FX graph without running or mutating it.

    Shape-dependent transforms use existing tensor metadata. The default
    exact contract allows only pure, storage-transparent reuse. Algebraic
    mode permits finite-value identities and changes in rounding order.
    """
    plan: rewrites.Plan = _plan(gm, resolve_rewrite_policy(rewrite_policy), semantics)
    names: list[str] = [node.name for node in gm.graph.nodes]
    return tuple(
        RewriteDecision(
            edit.action.name.lower(),
            tuple(names[i] for i in edit.members),
            tuple(names[i] for i in edit.operands),
            tuple(edit.steps),
            edit.original_work,
            edit.replacement_work,
            edit.original_elements,
            edit.replacement_elements,
            tuple(names[i] for i in edit.materialized_outputs),
        )
        for edit in plan.edits
    )


def _module_call(gm: fx.GraphModule, name: str, mod: nn.Module, source: fx.Node) -> fx.Node:
    # Preserve user modules that already occupy a generated helper name.
    while hasattr(gm, name):
        name += "_"
    gm.add_submodule(name, mod)
    with gm.graph.inserting_before(source):
        return gm.graph.call_module(name, source.args, source.kwargs)


def _pack(gm: fx.GraphModule, calls: list[fx.Node], number: int) -> list[fx.Node]:
    layers: list[nn.Linear] = []
    for call in calls:
        layer: nn.Module = gm.get_submodule(str(call.target))
        assert isinstance(layer, nn.Linear)
        layers.append(layer)
    first: nn.Linear = layers[0]
    sizes: list[int] = [layer.out_features for layer in layers]
    bias: bool = any(layer.bias is not None for layer in layers)
    # This API returns a detached evaluation snapshot, whereas source export
    # retains original state and builds a differentiable pack at execution.
    fused: nn.Linear = nn.Linear(
        first.in_features, sum(sizes), bias=bias, device="meta", dtype=first.weight.dtype
    )
    fused.weight = nn.Parameter(
        torch.cat([layer.weight.detach() for layer in layers]),
        requires_grad=any(layer.weight.requires_grad for layer in layers),
    )
    if bias:
        fused.bias = nn.Parameter(
            torch.cat(
                [
                    layer.bias.detach()
                    if layer.bias is not None
                    else layer.weight.new_zeros(layer.out_features)
                    for layer in layers
                ]
            ),
            requires_grad=any(
                layer.bias is not None and layer.bias.requires_grad for layer in layers
            ),
        )
    call: fx.Node = _module_call(gm, f"_proofline_fused_linear_{number}", fused.eval(), calls[0])
    with gm.graph.inserting_before(calls[0]):
        split: fx.Node = gm.graph.call_function(torch.split, (call, sizes), {"dim": -1})
        return [gm.graph.call_function(operator.getitem, (split, i)) for i in range(len(sizes))]


def _materialize(gm: fx.GraphModule, plan: rewrites.Plan) -> dict[str, int]:
    values: list[fx.Node] = list(gm.graph.nodes)
    effects: set[fx.Node] = {values[i] for i in plan.effects}
    counter: dict[Action, str] = {
        Action.FOLD: "eval_bn_folded",
        Action.SUBSTITUTE: "zero_identity_eliminated",
        Action.ZERO: "zero_identity_eliminated",
        Action.REUSE: "cse_eliminated",
        Action.REASSOCIATE: "reassociated_matmul_chains",
        Action.PACK: "fused_shared_input_linear_groups",
    }
    stats: dict[str, int] = dict.fromkeys(counter.values(), 0)
    for edit in plan.edits:
        key: str = counter[edit.action]
        number: int = stats[key]
        stats[key] += 1
        members: list[int] = edit.members
        root: fx.Node = values[members[0]]
        operands: list[fx.Node] = [values[idx] for idx in edit.operands]
        replacement: fx.Node
        if edit.action == Action.FOLD:
            producer: fx.Node = values[members[1]]
            norm: nn.Module = gm.get_submodule(str(root.target))
            affine: nn.Module = gm.get_submodule(str(producer.target))
            assert isinstance(norm, nn.modules.batchnorm._BatchNorm)
            if isinstance(affine, nn.Linear):
                folded: nn.Module = fuse_linear_bn_eval(affine, norm)
                prefix: str = "linear"
            else:
                assert isinstance(affine, nn.modules.conv._ConvNd)
                folded = fuse_conv_bn_eval(affine, norm)
                prefix = "conv"
            replacement = _module_call(
                gm, f"_proofline_folded_{prefix}_bn_{number}", folded, producer
            )
        elif edit.action == Action.PACK:
            outputs: list[fx.Node] = _pack(gm, [values[i] for i in members], number)
            copies: set[int] = set(edit.materialized_outputs)
            for index, output in zip(members, outputs, strict=True):
                if index in copies:
                    with gm.graph.inserting_before(root):
                        output = gm.graph.call_method(
                            "clone", (output,), {"memory_format": torch.contiguous_format}
                        )
                values[index].replace_all_uses_with(output)
                values[index] = output
            continue
        elif edit.action == Action.ZERO:
            meta: Any = root.meta["tensor_meta"]
            with gm.graph.inserting_before(root):
                if len(root.args) == 2 and root.args[0] is root.args[1]:
                    replacement = gm.graph.call_function(
                        torch.zeros_like, (operands[0],), {"dtype": meta.dtype}
                    )
                else:
                    replacement = gm.graph.call_method(
                        "new_zeros", (operands[0], tuple(meta.shape)), {"dtype": meta.dtype}
                    )
        elif edit.action == Action.REASSOCIATE:
            with gm.graph.inserting_before(root):
                for left, right in edit.steps:
                    operands.append(
                        gm.graph.call_function(torch.matmul, (operands[left], operands[right]))
                    )
            replacement = operands[-1]
        else:
            replacement = operands[0]
        root.replace_all_uses_with(replacement)
        values[members[0]] = replacement

    # FX's default DCE lacks a general effect model. Region barriers preserve
    # in-place methods and side effects even with zero explicit data users.
    for node in reversed(list(gm.graph.nodes)):
        if not node.users and node.op not in ("output", "placeholder") and node not in effects:
            gm.graph.erase_node(node)
    gm.graph.lint()
    gm.recompile()
    return stats


_Module = TypeVar("_Module", bound=nn.Module)


def _copy_state(model: _Module, *, inputs: tuple[Any, ...] = ()) -> _Module:
    # FX traces the class forward directly. Root hooks disappear, whereas
    # child hooks can run on a probe with a closure shared by the caller.
    if any(_has_custom_call(mod) for mod in model.modules()):
        raise fx.proxy.TraceError("Cannot isolate FX capture of custom module calls or hooks")
    return _copy_callable(model, error=fx.proxy.TraceError, inputs=inputs)


def _cpu_state(model: _Module, inputs: tuple[Any, ...], *, fp32: bool) -> _Module:
    """Moving registered tensors one at a time can silently split views."""
    private = _copy_state(model, inputs=inputs).cpu()
    if fp32:
        private.float()
    _check_views(
        _ModuleState(model).tensor_edges, _ModuleState(private).tensor_edges,
        error=fx.proxy.TraceError, converted=True,
    )
    return private


def _detach_inputs(
    inputs: tuple[Any, ...], *, cpu: bool = False, fp32: bool = False,
) -> tuple[Any, ...]:
    # Repeated arguments must still be the same object, not just views
    # pointing to the same storage. Callers copy the group before use.
    memo: dict[int, torch.Tensor] = {}
    tensors = list(_operand_tensors(inputs, error=fx.proxy.TraceError))
    for _, t in tensors:
        if id(t) in memo:
            continue
        value = t.detach()
        if cpu:
            value = value.cpu()
        if fp32 and value.is_floating_point():
            value = value.float()
        # Detach autograd history, not the observable registration. A
        # Python isinstance branch can distinguish a Parameter from its data.
        value.requires_grad_(t.requires_grad)
        if type(t) is nn.Parameter:
            value = nn.Parameter(value, requires_grad=t.requires_grad)
        elif (persistent := _tensor_attributes(t)) is not None and hasattr(nn, "Buffer"):
            value = nn.Buffer(value, persistent=persistent)
        memo[id(t)] = value
    result = tuple(memo.get(id(t), t) for t in inputs)
    _check_views(
        tensors, _operand_tensors(result, error=fx.proxy.TraceError),
        error=fx.proxy.TraceError, converted=True,
    )
    return result


class _CaptureRegistry(dict):
    """Keep FX get_attr/call_module targets stable, even for temporary rebindings."""

    def __init__(self, registry: dict, path: str) -> None:
        super().__init__(registry)
        self.path = path

    def _reject(self, name: Any = "*", *args: Any, **kwargs: Any) -> NoReturn:
        key = name if isinstance(name, str) else "*"
        raise fx.proxy.TraceError(f"Cannot rebind module state during FX capture: {self.path}{key}")

    __setitem__ = __delitem__ = __ior__ = _reject
    clear = pop = popitem = setdefault = update = _reject


@contextmanager
def _fixed_bindings(root: nn.Module, tracer: fx.Tracer) -> Iterator[_ModuleState]:
    # Intercept even temporary registered rebindings; separately check
    # persistent changes anywhere inside the snapshot's Python state.
    saved = []
    try:
        for path, mod in root.named_modules():
            attrs = vars(mod)
            for key in ("_buffers", "_parameters", "_modules"):
                saved.append((attrs, key, attrs[key]))
                attrs[key] = _CaptureRegistry(attrs[key], f"{path}." if path else "")
        original = set(vars(root))
        state = _ModuleState(root, error=fx.proxy.TraceError)
        yield state
        # Only FX's new non-tensor literal slots are permitted. A private
        # tensor slot could persist across calls and is absent on live models.
        added = (vars(root).keys() - original).intersection(tracer.tensor_attrs.values())
        for key in added:
            if isinstance(vars(root)[key], torch.Tensor):
                raise fx.proxy.TraceError(
                    f"FX capture found an unbound tensor ({key}); register it as a buffer"
                )
        if (path := state.changed(ignore_root=added)) is not None:
            raise fx.proxy.TraceError(f"Uncaptured attribute change during FX capture: {path}")
    finally:
        for attrs, key, original_table in saved:
            attrs[key] = original_table


class _ValueProxy(fx.Proxy):
    def __getattr__(self, name: str) -> Any:
        if name in _DETACHED_READS or name in {"grad", "_grad"}:
            # Copies don't carry the autograd graph or version counter.
            # A Proxy for an absent grad would also fail an 'is None' test.
            raise fx.proxy.TraceError(f"Cannot preserve tensor.{name} during FX capture")
        # FX normally delays getattr until the result is used, in case it
        # becomes a method call. A property read cannot move past a write.
        if isinstance(getattr(torch.Tensor, name, None), (property, GetSetDescriptorType)):
            return self.tracer.create_proxy("call_function", getattr, (self, name), {})
        return super().__getattr__(name)

    def __setattr__(self, name: str, value: Any) -> None:
        # Assigning to e.g. weight.data modifies the proxy, not the tensor;
        # FX does not generate a runtime assignment.
        if name not in {"node", "tracer"} or name in vars(self):
            raise fx.proxy.TraceError(f"Cannot assign tensor.{name} during FX capture")
        super().__setattr__(name, value)


class _TensorProxy(_ValueProxy):
    """Tensor arithmetic has in-place methods; immutable dimensions do not."""

    def __setitem__(self, index: Any, value: Any) -> NoReturn:
        # x[i] += y also assigns the result back to the index. Recording
        # only the view update would lose a scatter or a version change.
        raise fx.proxy.TraceError("Cannot capture tensor item assignment")


def _inplace_method(name: str) -> Any:
    # FX's operator.iadd codegen rebinds the *source* local, even if it
    # holds an immutable size. Record a Tensor method for tensor updates
    # and leave Python's ordinary arithmetic fallback intact for sizes.
    def update(self: _TensorProxy, *args: Any, **kwargs: Any) -> fx.Proxy:
        self.tracer.create_proxy("call_method", name, (self, *args), kwargs)
        # Return the identical object. The write stays live without users.
        return self

    return update


for _method in _AUGMENTED | {
    "add_", "sub_", "mul_", "div_", "floor_divide_", "remainder_", "pow_",
    "bitwise_and_", "bitwise_or_", "bitwise_xor_", "bitwise_left_shift_", "bitwise_right_shift_",
}:
    setattr(_TensorProxy, _method, _inplace_method(_method))


class _BufferProxy(_TensorProxy):
    """Only snapshot geometry is concrete; buffer data and writes stay in FX."""

    def __init__(self, node: fx.Node, tracer: _BufferTracer, shape: torch.Size) -> None:
        super().__init__(node, tracer)
        object.__setattr__(self, "_shape", shape)
        object.__setattr__(self, "_specialized", tracer.specialized)

    @property
    def shape(self) -> torch.Size:
        self._specialized.add(self.node)
        return self._shape

    def size(self, dim: int | None = None) -> torch.Size | int:
        return self.shape if dim is None else self.shape[dim]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def dim(self) -> int:
        return self.ndim

    def numel(self) -> int:
        return self.shape.numel()


_FACTORIES = _RANDOM_FUNCTIONS | {
    torch.zeros, torch.ones, torch.full, torch.arange, torch.eye,
    torch.linspace, torch.logspace, torch.tensor, torch.as_tensor,
}


class _TraceFactories(TorchFunctionMode):
    """Fresh allocations and draws must run on each call, even with no Proxy operands."""

    def __init__(self, tracer: fx.Tracer, effects: _ConcreteEffects) -> None:
        super().__init__()
        self.tracer = tracer
        self.effects = effects

    def __torch_function__(self, func: Any, types: Any, args: tuple = (), kwargs: Any = None) -> Any:
        kw = kwargs or {}
        if args and id(args[0]) in self.effects.state and getattr(func, "__name__", "") in {
            "__set__", "__delete__", "requires_grad_",
        }:
            raise fx.proxy.TraceError("Cannot change concrete tensor attributes during FX capture")
        if func in _FACTORIES:
            if kw.get("generator") is not None:
                raise fx.proxy.TraceError("Cannot capture a private random generator")
            return self.tracer.create_proxy("call_function", func, args, kw)
        # Metadata queries such as size() may never reach ATen. Mixed
        # symbolic operations, on the other hand, will be recorded by FX.
        if not any(issubclass(t, fx.Proxy) for t in types):
            self.effects.check_state(func, args, kw)
        return func(*args, **kw)


class _ConcreteEffects(TorchDispatchMode):
    """Dispatched kernels would run just once, before the first invocation."""

    def __init__(self, state: _ModuleState) -> None:
        super().__init__()
        self.state = {token: name for token, (name, _) in state.tensors.items()}

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: Any = None) -> Any:
        if overload_effects(func).seeded:
            raise fx.proxy.TraceError(f"Cannot execute a concrete random operation during FX capture: {func}")
        self.check_state(func, args, kwargs)
        return func(*args, **(kwargs or {}))

    def check_state(self, func: Any, args: tuple, kwargs: Any) -> None:
        # Iterating buffers()/parameters() bypasses FX attribute proxies.
        # Even a concrete *read* can freeze a value that changes next call.
        for tensor in _iter_tensors((args, kwargs)):
            if (name := self.state.get(id(tensor))) is not None:
                reader = getattr(func, "__name__", type(func).__name__)
                if reader == "__get__":
                    reader = getattr(func.__self__, "__name__", reader)
                raise fx.proxy.TraceError(f"Concrete access to {name} during FX capture: {reader}")


class _BufferTracer(fx.Tracer):
    proxy_buffer_attributes = True

    def __init__(self) -> None:
        super().__init__()
        # FX also instantiates this tracer when deserializing generated code.
        self.buffer_shapes: dict[str, torch.Size] = {}
        self.specialized: set[fx.Node] = set()
        self.immutable: set[fx.Node] = set()
        self.ties: tuple[int, ...] = ()
        self.arguments: list[fx.Proxy] = []

    def trace(self, root: Any, concrete_args: dict[str, Any] | None = None) -> fx.Graph:
        # Deserialization retraces generated Python, so apply the same policy there.
        cpu_state, py_state = torch.get_rng_state(), random.getstate()
        try:
            with _fixed_bindings(root, self) as state:
                effects = _ConcreteEffects(state)
                with _TraceFactories(self, effects), effects:
                    graph = super().trace(root, concrete_args)
        finally:
            # Generator resets and Python random calls bypass tensor dispatch.
            cpu_changed = not torch.equal(cpu_state, torch.get_rng_state())
            py_changed = py_state != random.getstate()
            if cpu_changed:
                torch.set_rng_state(cpu_state)
            if py_changed:
                random.setstate(py_state)
        if cpu_changed or py_changed:
            raise fx.proxy.TraceError("Uncaptured random state change during FX tracing")
        _check_metadata_reads(graph)
        return graph

    def proxy(self, node: fx.Node) -> fx.Proxy:
        if node.op == "get_attr" and str(node.target) in self.buffer_shapes:
            return _BufferProxy(node, self, self.buffer_shapes[str(node.target)])
        if (
            (node.op == "call_method" and node.target in {"size", "stride", "dim", "numel", "storage_offset", "item"})
            or node.target is torch.numel
            or (node.target is getattr and node.args[1] in {"shape", "ndim"})
            or (getattr(node.target, "__module__", None) == "_operator"
                and node.all_input_nodes and self.immutable.issuperset(node.all_input_nodes))
        ):
            self.immutable.add(node)
            return _ValueProxy(node, self)
        value = _TensorProxy(node, self)
        if self.ties and node.op == "placeholder" and len(self.arguments) < len(self.ties):
            if str(node.target).startswith("*"):
                raise fx.proxy.TraceError("Cannot check repeated input identity through variadic placeholders")
            index = len(self.arguments)
            self.arguments.append(value)
            return self.arguments[self.ties[index]]
        return value


def _check_metadata_reads(graph: fx.Graph) -> None:
    # Python can consume a Proxy without emitting a node. In particular
    # 'x.dtype is torch.float32' silently evaluates to False. Do not let
    # DCE erase the only evidence of that read. Normal symbolic uses
    # (e.g. a dtype passed to a factory) have a consumer and stay legal.
    for node in graph.nodes:
        if node.users or node.op not in {"call_function", "call_method"}:
            continue
        if node.target is getattr:
            name = node.args[1]
        else:
            name = getattr(node.target, "__name__", node.target)
        if isinstance(name, str) and (name.startswith("is_") or name in {
            "requires_grad", "dtype", "device", "layout", "shape", "ndim",
            "dim", "size", "stride", "numel", "storage_offset",
        }):
            raise fx.proxy.TraceError(f"Unconsumed tensor metadata during FX capture: {name}")


_RESHAPES = frozenset({
    "resize_", "resize_as_", "resize_as_sparse_", "sparse_resize_", "sparse_resize_and_clear_",
    "_resize_output_", "set_", "as_strided_", "squeeze_", "unsqueeze_", "t_", "transpose_",
    "swapdims_", "swapaxes_",
})


def _shape_destinations(node: fx.Node) -> Iterator[Any]:
    """A method receiver, or an output that Torch may implicitly resize."""
    if node.op not in ("call_function", "call_method"):
        return
    target = node.target
    name = str(getattr(target, "__name__", target)).split(".")[0]
    overload = isinstance(target, torch._ops.OpOverload)
    if name in _RESHAPES or (overload and getattr(torch.Tag, "inplace_view", None) in target.tags):
        yield node.args[0] if node.args else node.kwargs.get("self", node.kwargs.get("input"))
    if "out" in node.kwargs:
        yield node.kwargs["out"]
    if overload:
        # Multi-output overloads can have named destinations other than out.
        for i, key in overload_effects(target).writes:
            if key != "out" and getattr(target._schema.arguments[i], "is_out", False):
                yield node.args[i] if i < len(node.args) else node.kwargs.get(key)


def _check_specialized_shapes(gm: fx.GraphModule, specialized: set[fx.Node]) -> None:
    if not specialized:
        return
    nodes = list(gm.graph.nodes)
    destinations = [arg for node in nodes for arg in _shape_destinations(node)]
    if not destinations:
        return
    # A write can be many calls away from get_attr: zero_ returns self,
    # contiguous may return self, and an identity module need not allocate.
    # Use the same may-alias roots as the native optimizer. Opaque
    # returns and aggregate writes (e.g. a list from _foreach_zero_)
    # can expose individual inputs without a single known return alias.
    ops = capture_fx(gm).operations
    roots = {node: op.storage for node, op in zip(nodes, ops, strict=True)}
    protected = {roots[buffer]: buffer.target for buffer in specialized}
    for op in ops:
        if op.effect == Effect.OPAQUE or (op.effect == Effect.WRITE and op.storage == op.id):
            for parent in op.parents:
                source = ops[parent].storage
                if source in protected:
                    protected[op.storage] = protected[source]
                    break

    def check(dest: fx.Node) -> fx.Node:
        if roots[dest] in protected:
            raise fx.proxy.TraceError(f"Cannot specialize mutable buffer shape: {protected[roots[dest]]}")
        return dest

    fx.map_arg(destinations, check)


def _input_program(graph: fx.Graph, ties: tuple[int, ...]) -> list[Any]:
    """Compare every operation, including effects, modulo the example's ties."""
    refs: dict[fx.Node, tuple[type[fx.Node], int]] = {}
    result = []
    for i, node in enumerate(graph.nodes):
        # Tag references so argument positions cannot collide with integer literals.
        refs[node] = (fx.Node, ties[i] if i < len(ties) else i)
        args = fx.map_arg((node.args, node.kwargs), refs.__getitem__)
        result.append((node.op, node.target, _skeleton(args)))
    return result


def _check_input_identity(
    snapshot: nn.Module, inputs: tuple[Any, ...], graph: fx.Graph, tracer: _BufferTracer,
) -> None:
    # Python 'is' cannot be overloaded by a Proxy. Replay only when the
    # example actually repeats an object, not merely a value or storage.
    first: dict[int, int] = {}
    ties = tuple(first.setdefault(id(x), i) if torch.is_tensor(x) else i for i, x in enumerate(inputs))
    if all(i == key for i, key in enumerate(ties)):
        return
    replay = _BufferTracer()
    replay.ties = ties
    replay.buffer_shapes = tracer.buffer_shapes
    tied = replay.trace(_copy_state(snapshot))
    if len(replay.arguments) != len(ties) or _input_program(graph, ties) != _input_program(tied, ties):
        raise fx.proxy.TraceError("FX program depends on repeated input identity")
    # Keep the original independent slots. Substituting the tied graph
    # would silently discard operands on later calls with distinct tensors.


def _trace_snapshot(
    model: nn.Module, *, evaluate: bool = True, inputs: tuple[Any, ...] = (),
) -> fx.GraphModule:
    snapshot = _copy_state(model, inputs=inputs)
    if evaluate:
        snapshot.eval()
    tracer = _BufferTracer()
    tracer.buffer_shapes = {k: t.shape for k, t in snapshot.named_buffers()}
    # Never retry with concrete buffers: that would execute mutations once
    # during tracing and silently omit them from all future invocations.
    graph = tracer.trace(snapshot)
    _check_input_identity(snapshot, inputs, graph, tracer)
    _bind_input_storages(graph, inputs)
    gm = fx.GraphModule(snapshot, graph)
    _check_specialized_shapes(gm, tracer.specialized)
    return gm


@contextmanager
def _isolated_rng(devices: tuple[int, ...] = ()) -> Iterator[None]:
    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(state)


def _check_capture(
    model: nn.Module, gm: fx.GraphModule, inputs: tuple[Any, ...],
    *, evaluate: bool = True, devices: tuple[int, ...] = (),
) -> None:
    """Replay before rewriting: e.g. torch.is_tensor(x) bypasses FX dispatch."""
    def run(traced: bool) -> tuple[Any, list[tuple[str, torch.Tensor]]]:
        with _isolated_rng(devices), torch.inference_mode(False), torch.no_grad():
            private = _copy_state(model)
            if evaluate:
                private.eval()
            args = _copy_operands(inputs)
            state = _ModuleState(private)
            tensors = [*_operand_tensors(args), *state.tensor_edges]
            initial = [(t._version, t.untyped_storage()) for _, t in tensors]
            # Execute the generated forward on the same *set of bindings*:
            # GraphModule itself omits unused attributes, including state
            # that a missed write can leave entirely absent from the graph.
            with _SnapshotReads(fx.proxy.TraceError):
                output = type(gm).forward(private, *args) if traced else private(*args)
            if (path := state.changed()) is not None:
                raise fx.proxy.TraceError(f"Uncaptured Python state effects at {path}")
            effects = [
                (t._version - version, t.untyped_storage() is storage, _tensor_or_base_has_grad(t))
                for (_, t), (version, storage) in zip(tensors, initial, strict=True)
            ]
            # Keep output ties to inputs and state in the same comparison.
            tree = fx.node.map_aggregate(output, lambda v: torch.Tensor if torch.is_tensor(v) else v)
            tensors.extend(("output", t) for t in _iter_tensors(output))
            tensors.append(("cpu_rng", torch.get_rng_state()))
            tensors.extend(("cuda_rng", torch.cuda.get_rng_state(device)) for device in devices)
            return (effects, random.getstate(), _skeleton(tree)), tensors

    expected, left = run(False)
    observed, right = run(True)
    if expected != observed:
        raise fx.proxy.TraceError("FX capture changed source effects or output structure")
    try:
        _check_views(left, right)
    except ValueError as exc:
        raise fx.proxy.TraceError(f"FX capture changed source effects or output: {exc}") from exc


def _propagate_shapes(gm: fx.GraphModule, inputs: tuple[Any, ...]) -> None:
    # Even eval-mode parameters can be written (e.g. embedding max_norm).
    # Transplant only metadata; the probe must not advance executable state.
    probe = _copy_state(gm)
    ShapeProp(probe).propagate(*_copy_operands(inputs))
    for node, observed in zip(gm.graph.nodes, probe.graph.nodes, strict=True):
        if "tensor_meta" in observed.meta:
            node.meta["tensor_meta"] = observed.meta["tensor_meta"]


def optimize_fx_module(
    model: nn.Module,
    example_input: Any,
    *,
    rewrite_policy: str | None = None,
    semantics: str = "algebraic",
) -> tuple[fx.GraphModule, dict[str, int]]:
    """Return a detached evaluation snapshot and per-pass rewrite counts.

    Algebraic identities assume ordinary finite tensors. Shape-dependent
    choices specialize to the supplied example, as in the original FX API.
    Use semantics="exact" for pure expression reuse alone.
    """
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    supplied: tuple[Any, ...] = (
        tuple(example_input) if isinstance(example_input, (tuple, list)) else (example_input,)
    )
    devices = tuple(sorted({
        tensor.get_device()
        for tensor in (*supplied, *model.parameters(), *model.buffers())
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda
    }))
    with _isolated_rng(devices):
        gm: fx.GraphModule = _trace_snapshot(model, inputs=supplied)
        if supplied and all(torch.is_tensor(x) for x in supplied):
            inputs = _detach_inputs(supplied)
        else:
            inputs = (torch.zeros(*example_input, dtype=torch.float32),)
        _check_capture(model, gm, inputs, devices=devices)
        if semantics != "exact" and policy.enabled.intersection(
            {"identities", "matrix_chain", "eval_batch_norm"}
        ):
            _propagate_shapes(gm, inputs)
    return gm, _materialize(gm, _plan(gm, policy, semantics))
