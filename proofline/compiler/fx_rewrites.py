"""Capture FX facts once and materialize an ordered native rewrite plan."""

from __future__ import annotations

import dis
import operator
from dataclasses import dataclass
from typing import Any

import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval

from proofline._native import rewrites
from proofline._native.rewrites import Action, Kind
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy
from proofline.compiler.source_plans import native_policy
from proofline.experiments.measurement.inputs import _validate_supported_input_graph
from proofline.experiments.measurement.oracle import snapshot_call
from proofline.experiments.measurement.runtime import preserve_rng
from proofline.semantics import Effect, Region, capture_fx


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
_OBSERVE_LAYOUT_NAMES: frozenset[str] = frozenset(
    {
        "stride",
        "is_contiguous",
        "storage_offset",
        "view",
        "view_as",
        "view_as_complex",
        "as_strided",
    }
)
_OBSERVE_IDENTITY_NAMES: frozenset[str] = frozenset(
    {
        "data_ptr",
        "numpy",
        "storage",
        "untyped_storage",
        "_typed_storage",
        "is_set_to",
        "is_",
        "is_not",
        "as_strided",
        "storage_offset",
    }
)
_CONTIGUOUS_OUTPUT_FUNCTIONS: frozenset[Any] = frozenset(
    {
        torch.zeros,
        torch.ones,
        torch.empty,
        torch.full,
        torch.arange,
        torch.linspace,
        torch.nn.functional.linear,
    }
)
_PRESERVE_FORMAT_LIKE_FUNCTIONS: frozenset[Any] = frozenset(
    {
        torch.zeros_like,
        torch.ones_like,
        torch.empty_like,
        torch.full_like,
    }
)


def _op_name(target: Any) -> str:
    if isinstance(target, torch._ops.OpOverload):
        return target._schema.name.removeprefix("aten::")
    return str(getattr(target, "__name__", target))


def _is_contiguous_output(node: fx.Node, gm: fx.GraphModule, name: str) -> bool:
    if node.op == "call_module":
        mod = gm.get_submodule(str(node.target))
        return isinstance(mod, nn.Linear)
    if node.op == "call_method":
        # Note: `x.contiguous()` is a no-op view when `x` is already contiguous with a
        # non-zero `storage_offset`, so it does NOT guarantee a fresh zero-offset tensor.
        if name == "clone":
            return node.kwargs.get("memory_format") == torch.contiguous_format
        if name in {"new_zeros", "new_ones", "new_empty", "new_full"}:
            return True
        return False
    if node.op == "call_function":
        if node.target in _CONTIGUOUS_OUTPUT_FUNCTIONS:
            fmt = node.kwargs.get("memory_format", torch.contiguous_format)
            return fmt == torch.contiguous_format
        if node.target in _PRESERVE_FORMAT_LIKE_FUNCTIONS:
            return node.kwargs.get("memory_format") == torch.contiguous_format
        if name == "clone":
            return node.kwargs.get("memory_format") == torch.contiguous_format
    return False


def _make_traits(
    kind: Kind,
    signature: int = 0,
    placement: int = 0,
    in_features: int = 0,
    out_features: int = 0,
    bias: bool = False,
    scalar: float | None = None,
    scalar_first: bool = False,
    alpha: float = 1.0,
    *,
    observes_identity: bool = False,
    observes_layout: bool = False,
    contiguous_output: bool = False,
    spatial_dims: int = 0,
) -> rewrites.Traits:
    return rewrites.Traits(
        kind,
        signature,
        placement,
        in_features,
        out_features,
        bias,
        scalar,
        scalar_first,
        alpha,
        observes_identity,
        observes_layout,
        contiguous_output,
        spatial_dims,
    )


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


def _tensor_storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    try:
        return ("storage", int(tensor.untyped_storage().data_ptr()))
    except (RuntimeError, NotImplementedError):
        return ("id", id(tensor))


def _resolve_attr(gm: fx.GraphModule, target: str) -> Any:
    value: Any = gm
    for part in target.split("."):
        value = getattr(value, part)
    return value


def _mutated_state_keys(gm: fx.GraphModule, region: Region) -> set[tuple[str, int]]:
    """Collect underlying storage keys of parameters/buffers written anywhere in the graph."""
    storage_to_keys: dict[int, set[tuple[str, int]]] = {}
    ops = region.operations
    nodes = list(gm.graph.nodes)
    for node, op in zip(nodes, ops, strict=True):
        if node.op == "get_attr":
            val = _resolve_attr(gm, str(node.target))
            if isinstance(val, torch.Tensor):
                storage_to_keys.setdefault(op.storage, set()).add(_tensor_storage_key(val))
    op_by_id = {op.id: op for op in ops}
    mutated_storages: set[int] = set()
    for op in ops:
        if op.effect in (Effect.WRITE, Effect.STATE):
            mutated_storages.add(op.storage)
            for parent in op.parents:
                # For in-place writes through alias/get_attr or destinations, conservatively mark
                # parent storages when they carry state attributes.
                if parent in op_by_id:
                    mutated_storages.add(op_by_id[parent].storage)
        elif op.effect == Effect.OPAQUE:
            mutated_storages.add(op.storage)
            for parent in op.parents:
                if parent in op_by_id:
                    mutated_storages.add(op_by_id[parent].storage)
    keys: set[tuple[str, int]] = set()
    for st in mutated_storages:
        keys.update(storage_to_keys.get(st, ()))
    return keys


def _module_reads_mutated_state(mod: nn.Module, mutated_keys: set[tuple[str, int]]) -> bool:
    if not mutated_keys:
        return False
    for tensor in (*mod.parameters(), *mod.buffers()):
        if _tensor_storage_key(tensor) in mutated_keys:
            return True
    return False


def _bn_spatial_dims(mod: nn.modules.batchnorm._BatchNorm) -> int:
    if isinstance(mod, nn.BatchNorm1d):
        return 1
    if isinstance(mod, nn.BatchNorm2d):
        return 2
    if isinstance(mod, nn.BatchNorm3d):
        return 3
    return 0


def _facts(
    node: fx.Node,
    gm: fx.GraphModule,
    policy: RewritePolicy,
    signatures: dict[Any, int],
    placements: dict[tuple[torch.device, torch.dtype, bool], int],
    mutated_state_keys: set[tuple[str, int]],
) -> rewrites.Traits:
    if node.op not in ("call_module", "call_function", "call_method"):
        return _make_traits(Kind.OTHER)
    name: str = _op_name(node.target)
    obs_identity: bool = name in _OBSERVE_IDENTITY_NAMES or node.target in (
        operator.is_,
        operator.is_not,
    )
    obs_layout: bool = name in _OBSERVE_LAYOUT_NAMES
    contig_out: bool = _is_contiguous_output(node, gm, name)
    if obs_layout and not obs_identity:
        return _make_traits(
            Kind.OBSERVE_LAYOUT,
            observes_layout=True,
            contiguous_output=contig_out,
        )
    if obs_identity:
        return _make_traits(
            Kind.OTHER,
            observes_identity=True,
            observes_layout=obs_layout,
            contiguous_output=contig_out,
        )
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
        # If any parameter or buffer of this module is mutated in-graph, compile-time
        # weight packing / BN folding / CSE would freeze stale state.
        if _module_reads_mutated_state(mod, mutated_state_keys):
            return _make_traits(Kind.OTHER, signature=0, contiguous_output=contig_out)
        if isinstance(mod, nn.Linear):
            trainable: bool = mod.weight.requires_grad or (
                mod.bias is not None and mod.bias.requires_grad
            )
            placement: int = placements.setdefault(
                (mod.weight.device, mod.weight.dtype, trainable), len(placements)
            )
            return _make_traits(
                Kind.LINEAR,
                signature,
                placement,
                mod.in_features,
                mod.out_features,
                mod.bias is not None,
                contiguous_output=True,
            )
        if isinstance(mod, nn.modules.conv._ConvNd) and not mod.transposed:
            return _make_traits(
                Kind.CONVOLUTION,
                signature,
                out_features=mod.out_channels,
                contiguous_output=contig_out,
                spatial_dims=len(mod.kernel_size),
            )
        if (
            isinstance(mod, nn.modules.batchnorm._BatchNorm)
            and not mod.training
            and mod.track_running_stats
        ):
            return _make_traits(
                Kind.BATCH_NORM,
                signature,
                in_features=mod.num_features,
                contiguous_output=contig_out,
                spatial_dims=_bn_spatial_dims(mod),
            )
    kind: Kind = (
        _METHODS.get(name, Kind.OTHER)
        if node.op == "call_method"
        else _FUNCTIONS.get(node.target, Kind.OTHER)
    )
    if kind in (Kind.ZEROS, Kind.ONES):
        return _make_traits(kind, signature, contiguous_output=contig_out)
    if len(node.args) != 2 or node.kwargs.keys() - {"alpha"}:
        return _make_traits(Kind.OTHER, signature, contiguous_output=contig_out)
    alpha: Any = node.kwargs.get("alpha", 1.0)
    if not isinstance(alpha, (float, int)):
        return _make_traits(Kind.OTHER, signature, contiguous_output=contig_out)
    left, right = node.args
    scalar: Any = right if isinstance(left, fx.Node) else left
    if isinstance(scalar, (float, int)):
        return _make_traits(
            kind,
            signature,
            scalar=float(scalar),
            scalar_first=not isinstance(left, fx.Node),
            alpha=float(alpha),
            contiguous_output=contig_out,
        )
    if isinstance(left, fx.Node) and isinstance(right, fx.Node):
        return _make_traits(
            kind,
            signature,
            alpha=float(alpha),
            contiguous_output=contig_out,
        )
    return _make_traits(Kind.OTHER, signature, contiguous_output=contig_out)


def _plan(gm: fx.GraphModule, policy: RewritePolicy, semantics: str) -> rewrites.Plan:
    region: Region = capture_fx(gm)
    mutated_keys: set[tuple[str, int]] = _mutated_state_keys(gm, region)
    signatures: dict[Any, int] = {}
    placements: dict[tuple[torch.device, torch.dtype, bool], int] = {}
    traits: list[rewrites.Traits] = [
        _facts(node, gm, policy, signatures, placements, mutated_keys)
        for node in gm.graph.nodes
    ]
    native_pol = native_policy(policy, semantics)
    plan: rewrites.Plan = rewrites.plan(region, traits, native_pol)
    report = rewrites.verify(region, traits, native_pol, plan)
    if not report.valid:
        issue = report.issues[0]
        raise RuntimeError(
            f"Proofline rewrite translation validator rejected unsound plan "
            f"({issue.invariant} on op {issue.operation}: {issue.detail})"
        )
    return plan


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
    fused._proofline_packed_tags = tuple(str(c.target) for c in calls)  # type: ignore[attr-defined]
    call: fx.Node = _module_call(gm, f"_proofline_fused_linear_{number}", fused.eval(), calls[0])
    with gm.graph.inserting_before(calls[0]):
        split: fx.Node = gm.graph.call_function(torch.split, (call, sizes), {"dim": -1})
        items: list[fx.Node] = [gm.graph.call_function(operator.getitem, (split, i)) for i in range(len(sizes))]
        for item, orig_call in zip(items, calls, strict=True):
            item.meta["proofline_split_tag"] = str(orig_call.target)
        return items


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


_SKIP_IDENTITY_SCAN_ROOTS: frozenset[str] = frozenset(
    {
        "torch",
        "builtins",
        "typing",
        "collections",
        "functools",
        "itertools",
        "math",
        "operator",
        "dataclasses",
        "enum",
        "abc",
        "inspect",
        "types",
        "warnings",
        "contextlib",
        "copy",
        "dis",
        "sys",
        "os",
        "re",
        "json",
    }
)


def _is_skippable_module(mod_name: str | None) -> bool:
    if not mod_name:
        return False
    return mod_name.split(".", 1)[0] in _SKIP_IDENTITY_SCAN_ROOTS


def _reject_untraceable_identity_ops(model: nn.Module) -> None:
    """Reject Python `is` / `is not` checks between non-None values before FX tracing.

    `torch.fx.symbolic_trace` evaluates `x is y` eagerly on distinct `Proxy` objects
    and folds it to a constant `False`, breaking runtime object-identity semantics.
    Recursively walks nested code objects and reachable user-defined helper callables
    (module globals, closure freevars, and helper methods on submodules).
    """
    visited_codes: set[Any] = set()
    queue: list[tuple[Any, dict[str, Any], dict[str, Any], Any, str]] = []

    def _enqueue_callable(obj: Any, owner_mod: Any, label: str) -> None:
        if isinstance(obj, (staticmethod, classmethod)):
            obj = obj.__func__
        func = getattr(obj, "__func__", obj)
        code = getattr(func, "__code__", None)
        if code is None:
            call_fn = getattr(type(obj), "__call__", None)
            if call_fn is not None and not _is_skippable_module(getattr(type(obj), "__module__", None)):
                func = call_fn
                code = getattr(func, "__code__", None)
                owner_mod = obj
        if code is None or code in visited_codes:
            return
        if _is_skippable_module(getattr(func, "__module__", None)):
            return
        globs = getattr(func, "__globals__", None)
        globs_dict = globs if isinstance(globs, dict) else {}
        closure_map: dict[str, Any] = {}
        closure = getattr(func, "__closure__", None)
        if closure and code.co_freevars:
            for name, cell in zip(code.co_freevars, closure):
                try:
                    closure_map[name] = cell.cell_contents
                except ValueError:
                    pass
        queue.append((code, globs_dict, closure_map, owner_mod, label))

    for mod in model.modules():
        if type(mod).__module__.startswith("torch.nn.modules.") and "forward" not in vars(mod):
            continue
        fwd = getattr(mod, "forward", None)
        if fwd is not None:
            _enqueue_callable(fwd, mod, f"{type(mod).__name__}.forward")

    while queue:
        code, globs, closure_map, owner_mod, label = queue.pop()
        if code in visited_codes:
            continue
        visited_codes.add(code)
        insns = list(dis.get_instructions(code))
        for idx, ins in enumerate(insns):
            if ins.opname == "IS_OP":
                prev1 = insns[idx - 1] if idx >= 1 else None
                prev2 = insns[idx - 2] if idx >= 2 else None
                is_none_rhs = (
                    prev1 is not None and prev1.opname == "LOAD_CONST" and prev1.argval is None
                )
                is_none_lhs = (
                    prev2 is not None
                    and prev2.opname == "LOAD_CONST"
                    and prev2.argval is None
                    and prev1 is not None
                    and prev1.opname in ("LOAD_FAST", "LOAD_DEREF", "LOAD_GLOBAL", "LOAD_CONST")
                )
                if not (is_none_rhs or is_none_lhs):
                    raise fx.proxy.TraceError(
                        f"Cannot symbolically trace object-identity comparison (`is` / `is not`) "
                        f"in {label}; FX proxies fold `x is y` to constant False"
                    )
            elif ins.opname == "LOAD_GLOBAL" and isinstance(ins.argval, str):
                target_obj = globs.get(ins.argval)
                if callable(target_obj):
                    _enqueue_callable(target_obj, None, f"{label}->{ins.argval}")
            elif ins.opname == "LOAD_DEREF" and isinstance(ins.argval, str):
                target_obj = closure_map.get(ins.argval)
                if callable(target_obj):
                    _enqueue_callable(target_obj, None, f"{label}->{ins.argval}")
            elif ins.opname in ("LOAD_ATTR", "LOAD_METHOD") and isinstance(ins.argval, str):
                if owner_mod is not None and hasattr(owner_mod, ins.argval):
                    try:
                        attr_obj = getattr(owner_mod, ins.argval)
                    except Exception:
                        attr_obj = None
                    if callable(attr_obj) and not isinstance(attr_obj, nn.Module):
                        _enqueue_callable(attr_obj, owner_mod, f"{label}.{ins.argval}")
                prev1 = insns[idx - 1] if idx >= 1 else None
                if prev1 is not None and prev1.opname == "LOAD_GLOBAL" and isinstance(prev1.argval, str):
                    mod_obj = globs.get(prev1.argval)
                    if mod_obj is not None and not _is_skippable_module(getattr(mod_obj, "__name__", None)):
                        attr_obj = getattr(mod_obj, ins.argval, None)
                        if callable(attr_obj):
                            _enqueue_callable(attr_obj, None, f"{label}->{prev1.argval}.{ins.argval}")

        for const in code.co_consts:
            if hasattr(const, "co_code") and const not in visited_codes:
                queue.append((const, globs, closure_map, owner_mod, f"{label}.<nested>"))


def _evaluation_copy(model: nn.Module) -> nn.Module:
    private, _ = snapshot_call(model, ())
    return private.eval()


def _trace_snapshot(model: nn.Module) -> fx.GraphModule:
    snapshot = _evaluation_copy(model)
    _reject_untraceable_identity_ops(snapshot)
    if next(snapshot.buffers(), None) is None:
        return fx.symbolic_trace(snapshot)
    # FX normally reads buffers as constants. Keep buffer operations in
    # the graph: rand_like(buffer) and buffer writes belong to each call.
    tracer: fx.Tracer = fx.Tracer()
    tracer.proxy_buffer_attributes = True
    try:
        graph: fx.Graph = tracer.trace(snapshot)
    except fx.proxy.TraceError:
        # A Python branch on a constant buffer shape can still be handled
        # by the legacy tracer. Restart with an untouched evaluation copy.
        return fx.symbolic_trace(_evaluation_copy(model))
    return fx.GraphModule(snapshot, graph)


def _propagate_shapes(gm: fx.GraphModule, inputs: tuple[torch.Tensor, ...]) -> None:
    # A shape probe must NEVER mutate any parameter or buffer of `gm`
    # (for example, nn.Embedding(max_norm=...) renormalizes weight in place).
    # Always run ShapeProp on a completely isolated deep copy and assert
    # zero in-place state version drift on the live module.
    state_before: dict[str, int] = {
        f"param:{name}": param._version for name, param in gm.named_parameters()
    }
    state_before.update(
        {f"buffer:{name}": buf._version for name, buf in gm.named_buffers()}
    )
    probe, examples = snapshot_call(gm, inputs)
    ShapeProp(probe).propagate(*examples)
    for name, param in gm.named_parameters():
        if param._version != state_before[f"param:{name}"]:
            raise RuntimeError(
                f"Proofline shape probe violated zero-mutation invariant on parameter '{name}'"
            )
    for name, buf in gm.named_buffers():
        if buf._version != state_before[f"buffer:{name}"]:
            raise RuntimeError(
                f"Proofline shape probe violated zero-mutation invariant on buffer '{name}'"
            )
    for node, observed in zip(gm.graph.nodes, probe.graph.nodes, strict=True):
        if "tensor_meta" in observed.meta:
            node.meta["tensor_meta"] = observed.meta["tensor_meta"]


def _input_contiguity_flags(supplied: tuple[Any, ...], placeholder_count: int) -> list[bool] | None:
    if supplied and all(isinstance(x, int) and not isinstance(x, bool) for x in supplied):
        return [True] * placeholder_count
    if supplied and all(torch.is_tensor(x) for x in supplied) and len(supplied) == placeholder_count:
        return [bool(x.is_contiguous()) for x in supplied]
    return None


@torch.inference_mode(False)
@preserve_rng()
def optimize_fx_module(
    model: nn.Module,
    example_input: Any,
    *,
    rewrite_policy: str | None = None,
    semantics: str = "algebraic",
    verify: bool = False,
    tcb: str = "auto",
) -> tuple[fx.GraphModule, dict[str, int]]:
    """Return a detached evaluation snapshot and per-pass rewrite counts.

    Algebraic identities assume ordinary finite tensors. Shape-dependent
    choices specialize to the supplied example, as in the original FX API.
    Use semantics="exact" for pure expression reuse alone.
    Pass `verify=True` to run the dynamic multi-call differential oracle
    automatically and fall back `algebraic -> exact -> untouched` on drift.
    `tcb` controls the Lean 4 DAG TCB static gate (`"auto"`, `"required"`, `"off"`).
    """
    if tcb not in ("auto", "required", "off"):
        raise ValueError(f"Unsupported tcb mode: {tcb!r} (expected 'auto', 'required', or 'off')")
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    supplied: tuple[Any, ...] = (
        tuple(example_input) if isinstance(example_input, (tuple, list)) else (example_input,)
    )
    _validate_supported_input_graph(supplied)
    gm: fx.GraphModule = _trace_snapshot(model)
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    if supplied and all(isinstance(x, int) for x in supplied):
        for ph in placeholders:
            ph.meta["proofline_input_pure"] = True
    else:
        for ph, arg in zip(placeholders, supplied):
            ph.meta["proofline_input_pure"] = isinstance(arg, (torch.Tensor, tuple, list))
    if semantics != "exact" and policy.enabled.intersection(
        {"identities", "matrix_chain", "eval_batch_norm"}
    ):
        inputs: tuple[torch.Tensor, ...]
        if supplied and all(torch.is_tensor(x) for x in supplied):
            inputs = supplied
        else:
            inputs = (torch.zeros(*example_input, dtype=torch.float32),)
        _propagate_shapes(gm, inputs)
    orig_tcb_snapshot: tuple[str, str, str] | None = None
    in_contig = _input_contiguity_flags(supplied, len(placeholders))
    if tcb != "off":
        from proofline.tcb.fx_extractor import extract_fx_dag

        try:
            orig_tcb_snapshot = extract_fx_dag(gm, input_contig=in_contig)
        except ValueError:
            orig_tcb_snapshot = None

    plan: rewrites.Plan = _plan(gm, policy, semantics)
    has_zero_action: bool = any(e.action == Action.ZERO for e in plan.edits)
    stats = _materialize(gm, plan)

    tcb_rejected: bool = False
    tcb_verified_flag: int | None = None
    if tcb != "off":
        covered_edits = (
            stats.get("zero_identity_eliminated", 0)
            + stats.get("cse_eliminated", 0)
            + stats.get("fused_shared_input_linear_groups", 0)
        )
        outside_edits = (
            stats.get("eval_bn_folded", 0)
            + stats.get("reassociated_matmul_chains", 0)
            + (1 if has_zero_action else 0)
        )
        if orig_tcb_snapshot is not None and outside_edits == 0 and (covered_edits > 0 or tcb == "required"):
            from proofline.tcb.client import check_tcb_request
            from proofline.tcb.fx_extractor import extract_fx_dag

            orig_has_opaque = ":opaque_" in orig_tcb_snapshot[0]
            if not orig_has_opaque or tcb == "required":
                try:
                    opt_nodes, opt_outs, _ = extract_fx_dag(gm, input_contig=in_contig)
                    kind = "linpack_dag" if stats.get("fused_shared_input_linear_groups", 0) > 0 else "fx_dag"
                    req = f"{kind}|{orig_tcb_snapshot[0]}|{orig_tcb_snapshot[1]}|{opt_nodes}|{opt_outs}|{orig_tcb_snapshot[2]}"
                    verdict = check_tcb_request(req, mode=tcb)  # type: ignore[arg-type]
                    if verdict.status == "verified":
                        tcb_verified_flag = 1
                    elif verdict.status == "unavailable":
                        tcb_verified_flag = 0
                        if tcb == "required":
                            tcb_rejected = True
                    else:
                        tcb_verified_flag = 0
                        tcb_rejected = True
                except ValueError:
                    tcb_verified_flag = 0
                    if tcb == "required":
                        tcb_rejected = True
        elif tcb == "required":
            tcb_verified_flag = 0
            tcb_rejected = True

    if tcb_rejected:
        if semantics != "exact":
            gm_exact, stats_exact = optimize_fx_module(
                model,
                example_input,
                rewrite_policy=rewrite_policy,
                semantics="exact",
                verify=verify,
                tcb=tcb,
            )
            stats_exact["tcb_fallback"] = max(1, int(stats_exact.get("tcb_fallback", 0)))
            return gm_exact, stats_exact
        untouched = _evaluation_copy(model)
        zero_stats = dict.fromkeys(stats, 0)
        zero_stats["tcb_verified"] = 0
        zero_stats["tcb_fallback"] = 2
        if verify:
            zero_stats["verification_passed"] = 1
            zero_stats["verification_fallback"] = 2
        return untouched, zero_stats

    if (verify or tcb == "required") and tcb_verified_flag is not None:
        stats["tcb_verified"] = tcb_verified_flag

    if verify:
        from proofline.compiler.op_contract_probe import verify_model_equivalence

        verify_inputs: Any
        if supplied and all(torch.is_tensor(x) for x in supplied):
            verify_inputs = supplied
        elif supplied and all(isinstance(x, int) and not isinstance(x, bool) for x in supplied):
            gen = torch.Generator().manual_seed(0)
            verify_inputs = (torch.randn(*supplied, generator=gen, dtype=torch.float32),)
        else:
            verify_inputs = example_input

        rep = verify_model_equivalence(
            model,
            gm,
            verify_inputs,
            num_calls=2,
            check_strides=True,
            check_data_ptr_independence=True,
            check_state_parity=True,
            eval_mode=True,
        )
        if rep.passed:
            stats["verification_passed"] = 1
            stats["verification_fallback"] = 0
        elif semantics != "exact":
            gm_exact, stats_exact = optimize_fx_module(
                model,
                example_input,
                rewrite_policy=rewrite_policy,
                semantics="exact",
                verify=True,
                tcb=tcb,
            )
            stats_exact["verification_fallback"] = max(1, int(stats_exact.get("verification_fallback", 0)))
            return gm_exact, stats_exact
        else:
            # Conservative fallback: return an untraced deep copy of the original model
            # (never re-tracing a potentially divergent FX graph) and verify it too.
            untouched = _evaluation_copy(model)
            fb_rep = verify_model_equivalence(
                model,
                untouched,
                verify_inputs,
                num_calls=2,
                check_strides=True,
                check_data_ptr_independence=True,
                check_state_parity=True,
                eval_mode=True,
            )
            zero_stats = dict.fromkeys(stats, 0)
            zero_stats["verification_passed"] = 1 if fb_rep.passed else 0
            zero_stats["verification_fallback"] = 2
            return untouched, zero_stats
    return gm, stats
