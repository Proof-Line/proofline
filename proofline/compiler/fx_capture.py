"""Build and probe a detached FX snapshot before planning any rewrites."""

from __future__ import annotations

import dis
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp

from proofline._revision import revision
from proofline.compiler.fx_observations import host_observations
from proofline.experiments.measurement.code_inspection import _class_has_unisolated_state
from proofline.experiments.measurement.copy_policy import (
    _HOOK_DICT_ATTRS,
    _has_global_nn_module_hooks,
)
from proofline.experiments.measurement.inputs import _validate_supported_input_graph
from proofline.experiments.measurement.inspection import (
    _static_module_registry,
    _static_named_modules,
)
from proofline.experiments.measurement.oracle import snapshot_call
from proofline.experiments.measurement.runtime import preserve_rng
from proofline.experiments.measurement.type_inspection import (
    _has_custom_metaclass_getattribute,
    _static_cls_attr,
)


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


def _check_scope(model: nn.Module) -> None:
    """Only inspect trusted, already constructed modules with local state."""
    if _has_global_nn_module_hooks():
        raise ValueError("Cannot isolate global module hooks for FX")
    for _, sub in _static_named_modules(model):
        if _has_custom_metaclass_getattribute(type(sub)) or (
            _static_cls_attr(type(sub), "__getattribute__") is not object.__getattribute__
        ):
            raise ValueError("Cannot isolate custom attribute lookup for FX")
        for name in _HOOK_DICT_ATTRS:
            hooks = _static_module_registry(sub, name)
            if not isinstance(hooks, dict) or dict.__len__(hooks):
                raise ValueError("Cannot isolate module hooks for FX")
        if not isinstance(sub, fx.GraphModule) and _class_has_unisolated_state(
            type(sub), is_root_module=sub is model, inspect_constructor=False
        ):
            raise ValueError("Cannot isolate non-local Python state for FX")


def _evaluation_copy(model: nn.Module) -> nn.Module:
    _check_scope(model)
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


@dataclass(frozen=True, slots=True)
class Capture:
    """A failed capture has no graph for a solver or code generator to use."""

    kind: Literal["refuted", "unknown", "sampled"]
    checked_calls: int
    reason: str
    graph: fx.GraphModule | None = None

    def require_graph(self) -> fx.GraphModule:
        if self.graph is None:
            raise ValueError(f"Eager-to-FX capture {self.kind}: {self.reason}")
        return self.graph


@torch.inference_mode(False)
@torch.no_grad()
@preserve_rng()
def check_capture(model: nn.Module, inputs: tuple[Any, ...]) -> Capture:
    """Compare eager with the untouched graph, before even a no-op plan.

    This is a two-call observation on the supplied bindings, not a proof
    for different values, layouts, states or for a lowered implementation.
    """
    from proofline.compiler.op_contract_probe import verify_model_equivalence

    _validate_supported_input_graph(inputs)
    with preserve_rng():
        gm = _trace_snapshot(model)
    report = verify_model_equivalence(model, gm, inputs, num_calls=2, rtol=0, atol=0)
    count = report.checked_calls
    if not report.passed and report.verdict != "ALL_CALLS_RAISED":
        return Capture("refuted", count, report.failures[0].detail)
    if report.verdict == "ALL_CALLS_RAISED":
        return Capture("unknown", count, "exception_only")
    if not report.complete_sample:
        return Capture("unknown", count, "incomplete or non-finite sample")

    eager = host_observations(model, inputs, count)
    if eager is None:
        return Capture("unknown", count, "Python state changed outside registered bindings")
    if eager != host_observations(gm, inputs, count):
        return Capture("unknown", count, "different Torch calls, operands or host reads")

    gm.meta["proofline_capture"] = {
        "scope": "eager_to_fx",
        "kind": "sampled",
        "initial_code_revision": revision("fx-forward", gm.code),
        "host_events_per_call": [call.host_reads for call in eager],
        "torch_events_per_call": [len(call.events) for call in eager],
        "checked_calls": count,
        "mode": "eval_no_grad",
        "input_dtypes": [str(x.dtype) if torch.is_tensor(x) else None for x in inputs],
        "input_devices": [str(x.device) if torch.is_tensor(x) else None for x in inputs],
        "rtol": 0,
        "atol": 0,
        "deployment_authorized": False,
    }
    return Capture("sampled", count, "matched", gm)


def capture_for_analysis(model: nn.Module, inputs: tuple[Any, ...]) -> fx.GraphModule:
    """Require an executable graph before deriving any live analysis facts."""
    gm = check_capture(model, inputs).require_graph()
    _propagate_shapes(gm, inputs)
    return gm


class _SampleShapeProp(ShapeProp):
    """Record view ownership, which ShapeProp's tensor metadata omits."""

    def run_node(self, n: fx.Node) -> Any:
        result = super().run_node(n)
        if type(result) in (torch.Tensor, nn.Parameter):
            n.meta["proofline_is_view"] = result._base is not None
        return result


@torch.inference_mode(False)
@torch.no_grad()
@preserve_rng()
def _propagate_shapes(gm: fx.GraphModule, inputs: tuple[Any, ...]) -> None:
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
    _SampleShapeProp(probe).propagate(*examples)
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
        for key in ("tensor_meta", "proofline_is_view"):
            if key in observed.meta:
                node.meta[key] = observed.meta[key]
