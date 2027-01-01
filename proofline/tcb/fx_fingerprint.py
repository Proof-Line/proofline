"""Open-world PyTorch tensor, module, hook, and callable fingerprinting helpers.

Isolated from `proofline/tcb/core_ir.py` so the closed-world canonical IR remains
strictly stdlib-only and <500 LOC, while lossless open-world hashing (bytecode,
closures, globals, recursive submodules, tensor storage bytes, hooks, and stale
GraphModule code detection) lives cleanly here.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.fx as fx
from torch import nn

from proofline.tcb.core_ir import hash_tag

# PyTorch nn.Module internal registry dicts explicitly hashed separately in `_opaque_node_tag`.
# ALL other attributes (including user private attrs like `self._scale`) are hashed!
_PYTORCH_INTERNAL_MOD_ATTRS: frozenset[str] = frozenset(
    {
        "_parameters",
        "_buffers",
        "_modules",
        "_forward_hooks",
        "_forward_pre_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_pre_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_is_full_backward_hook",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_non_persistent_buffers_set",
    }
)


def _bind_signature(
    args: tuple[Any, ...],
    kw: Mapping[str, Any],
    pos_names: tuple[str, ...],
    kwonly_names: tuple[str, ...],
    defaults: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Strict positional + keyword-only binder (works on C++ builtins where `inspect.signature` fails)."""
    if len(args) > len(pos_names):
        return None
    bound: dict[str, Any] = {}
    for name, val in zip(pos_names, args):
        bound[name] = val
    allowed = set(pos_names) | set(kwonly_names)
    for k, v in kw.items():
        if k not in allowed or k in bound:
            return None
        bound[k] = v
    for name in (*pos_names, *kwonly_names):
        if name not in bound:
            if name in defaults:
                bound[name] = defaults[name]
            else:
                return None
    return bound


def _canonical_atom(val: Any) -> str | None:
    """Losslessly serialize an immutable primitive/structural literal, or return None."""
    if val is None:
        return "N"
    if isinstance(val, bool):
        return "B1" if val else "B0"
    if isinstance(val, int):
        return f"I({val})"
    if isinstance(val, float):
        if math.isnan(val):
            return "F(nan)"
        return f"F({val.hex()})"
    if isinstance(val, str):
        return f"S({len(val)}:{val})"
    if isinstance(val, bytes):
        return f"BY({len(val)}:{val.hex()})"
    if isinstance(val, torch.dtype):
        return f"DT({val})"
    if isinstance(val, torch.device):
        return f"DV({val})"
    if isinstance(val, torch.memory_format):
        return f"MF({val})"
    if isinstance(val, torch.layout):
        return f"LY({val})"
    if val is Ellipsis:
        return "ELL"
    if isinstance(val, slice):
        s0 = _canonical_atom(val.start)
        s1 = _canonical_atom(val.stop)
        s2 = _canonical_atom(val.step)
        if s0 is None or s1 is None or s2 is None:
            return None
        return f"SL({s0},{s1},{s2})"
    if isinstance(val, tuple):
        parts = [_canonical_atom(x) for x in val]
        if any(p is None for p in parts):
            return None
        return f"T({len(parts)}:{','.join(p for p in parts if p is not None)})"
    if isinstance(val, list):
        parts = [_canonical_atom(x) for x in val]
        if any(p is None for p in parts):
            return None
        return f"L({len(parts)}:{','.join(p for p in parts if p is not None)})"
    return None


def _tensor_names(t: torch.Tensor) -> tuple[str | None, ...]:
    """Return non-trivial dimension names if supported by this PyTorch build."""
    try:
        raw = getattr(t, "names", None)
    except Exception:
        return ()
    if not raw or not any(n is not None for n in raw):
        return ()
    return tuple(raw)


def _contains_meta_tensor(obj: Any, *, _seen: set[int] | None = None) -> bool:
    """Return True if `obj` (or any nested container element) is a PyTorch `meta` tensor."""
    if isinstance(obj, torch.Tensor):
        return obj.device.type == "meta"
    if isinstance(obj, (tuple, list)):
        seen = _seen if _seen is not None else set()
        oid = id(obj)
        if oid in seen:
            return False
        seen.add(oid)
        try:
            return any(_contains_meta_tensor(item, _seen=seen) for item in obj)
        finally:
            seen.discard(oid)
    if isinstance(obj, dict):
        seen = _seen if _seen is not None else set()
        oid = id(obj)
        if oid in seen:
            return False
        seen.add(oid)
        try:
            return any(
                _contains_meta_tensor(k, _seen=seen) or _contains_meta_tensor(v, _seen=seen)
                for k, v in obj.items()
            )
        finally:
            seen.discard(oid)
    return False


def _module_has_meta_tensor(submod: nn.Module) -> bool:
    """Return True if any direct parameter or buffer of `submod` lives on `meta` device."""
    for t in (*submod.parameters(recurse=False), *submod.buffers(recurse=False)):
        if t.device.type == "meta":
            return True
    return False


def _tensor_fingerprint(
    t: torch.Tensor | None,
    *,
    include_layout: bool = True,
    include_autograd: bool = True,
    include_storage_meta: bool = False,
) -> str:
    """Zero-NumPy SHA-256 content fingerprint of a tensor's full observable semantics.

    Captures: shape, dtype, layout, device, lazy `conj`/`neg` resolved logical bytes,
    quantization parameters (`qscheme`, scale, zero_point), raw uncoalesced sparse
    indices/values + `_nnz()`, stride + storage_offset (when `include_layout=True`),
    `requires_grad` (when `include_autograd=True`), and full underlying storage bytes +
    `_version` + `is_leaf` (when `include_storage_meta=True` on `get_attr` buffers).
    `meta` tensors include `id(t)` so two distinct dataless meta tensors never collide.
    """
    if t is None:
        return "none"
    if t.device.type == "meta":
        return (
            f"meta(shape={tuple(t.shape)}|dtype={t.dtype}|layout={t.layout}|"
            f"rg={t.requires_grad}@{id(t)})"
        )
    parts = [
        f"shape={tuple(t.shape)}",
        f"dtype={t.dtype}",
        f"layout={t.layout}",
        f"device={t.device}",
        f"names={_tensor_names(t)}",
        f"conj={t.is_conj()}",
        f"neg={t.is_neg()}",
        f"q={t.is_quantized}",
    ]
    if include_layout and t.layout == torch.strided:
        parts.append(f"stride={tuple(t.stride())}")
        parts.append(f"off={t.storage_offset()}")
    if include_autograd:
        parts.append(f"rg={t.requires_grad}")
        thooks = getattr(t, "_backward_hooks", None)
        if thooks:
            parts.append(f"thk={_fingerprint_hooks(thooks, {})}")
    if include_storage_meta:
        parts.append(f"ver={t._version}")
        parts.append(f"leaf={t.is_leaf}")
        if t.grad_fn is not None:
            parts.append(f"gfn={type(t.grad_fn).__qualname__}@{id(t.grad_fn)}")

    h = hashlib.sha256()
    if t.is_quantized:
        parts.append(f"qscheme={t.qscheme()}")
        if t.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
            parts.append(f"qs={float(t.q_scale()).hex()}")
            parts.append(f"qz={int(t.q_zero_point())}")
        else:
            parts.append(f"qax={t.q_per_channel_axis()}")
            parts.append(
                f"qscales={_tensor_fingerprint(t.q_per_channel_scales(), include_layout=False, include_autograd=False)}"
            )
            parts.append(
                f"qzps={_tensor_fingerprint(t.q_per_channel_zero_points(), include_layout=False, include_autograd=False)}"
            )
        if include_storage_meta:
            full_qstor = bytes(t.detach().cpu().untyped_storage())
            parts.append(f"qstor_nbytes={len(full_qstor)}")
            parts.append(f"qstor_sha={hashlib.sha256(full_qstor).hexdigest()[:16]}")
        c = t.int_repr().detach().cpu().contiguous()
        start_b = c.storage_offset() * c.element_size()
        end_b = start_b + c.numel() * c.element_size()
        raw = bytes(c.untyped_storage()[start_b:end_b])
        h.update("|".join(parts).encode("utf-8"))
        h.update(b"|")
        h.update(raw)
        return h.hexdigest()[:24]

    if t.layout != torch.strided:
        if t.layout == torch.sparse_coo:
            # Do NOT call `.coalesce()` before fingerprinting: preserves `_nnz()` & `is_coalesced()`!
            st = t.detach().cpu()
            parts.append(f"coal={st.is_coalesced()}")
            parts.append(f"nnz={st._nnz()}")
            parts.append(
                f"idx={_tensor_fingerprint(st._indices(), include_layout=False, include_autograd=False)}"
            )
            parts.append(
                f"val={_tensor_fingerprint(st._values(), include_layout=False, include_autograd=False)}"
            )
        else:
            parts.append(f"non_strided@{id(t)}")
        h.update("|".join(parts).encode("utf-8"))
        return h.hexdigest()[:24]

    c = t.resolve_conj().resolve_neg().detach().cpu().contiguous()
    start_b = c.storage_offset() * c.element_size()
    end_b = start_b + c.numel() * c.element_size()
    raw = bytes(c.untyped_storage()[start_b:end_b])
    if include_storage_meta:
        # Also hash full underlying untyped storage bytes (catches `as_strided` reading outside slice!)
        cpu_orig = t.detach().cpu()
        full_stor = bytes(cpu_orig.untyped_storage())
        parts.append(f"stor_nbytes={len(full_stor)}")
        parts.append(f"stor_sha={hashlib.sha256(full_stor).hexdigest()[:16]}")
    h.update("|".join(parts).encode("utf-8"))
    h.update(b"|")
    h.update(raw)
    return h.hexdigest()[:24]


def _linear_slice_fingerprint(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    allow_zero_bias_collapse: bool = True,
) -> str:
    """Content-addressed Linear weight+bias fingerprint.

    Only collapses an all-zero bias with `bias=None` when `allow_zero_bias_collapse=True`
    (i.e. `linpack_dag` mixed-bias eval packing) AND `weight` already requires grad or
    `bias` does not require grad. In `fx_dag`, `bias=None` and `bias=zeros` stay strictly
    distinct (`MmBackward0` vs `AddmmBackward0`).
    """
    w_fp = _tensor_fingerprint(weight, include_layout=False, include_autograd=True)
    if bias is None:
        if not allow_zero_bias_collapse:
            b_fp = "NO_BIAS"
        elif weight.device.type == "meta":
            b_fp = f"zero_meta({weight.shape[0]},{weight.dtype}@{id(weight)})"
        else:
            zero_bytes = bytes(weight.shape[0] * weight.element_size())
            zero_meta = (
                f"shape={(weight.shape[0],)}|dtype={weight.dtype}|layout={weight.layout}|"
                f"device={weight.device}|names=()|conj=False|neg=False|q=False"
            )
            b_fp = hashlib.sha256(zero_meta.encode("utf-8") + b"|" + zero_bytes).hexdigest()[:24]
    else:
        is_all_zero = (
            allow_zero_bias_collapse
            and bias.device.type != "meta"
            and bias.layout == torch.strided
            and not bias.is_quantized
            and not _tensor_names(bias)
            and not getattr(bias, "_backward_hooks", None)
            and bool(torch.count_nonzero(bias.detach()).item() == 0)
        )
        can_match_none = is_all_zero and (not bias.requires_grad or weight.requires_grad)
        b_fp = _tensor_fingerprint(bias, include_layout=False, include_autograd=not can_match_none)
    return hash_tag("lin", f"w={w_fp}|b={b_fp}")


def _resolve_dotted_attr(obj: Any, target: str) -> Any:
    cur = obj
    for part in target.split("."):
        cur = getattr(cur, part)
    return cur


def _canonical_callable(
    fn: Any,
    id_map: Mapping[fx.Node, int],
    seen: set[int],
) -> str:
    """Losslessly fingerprint a callable including Python bytecode and closure cells!"""
    fid = id(fn)
    if fid in seen:
        return f"CYC({fid})"
    seen.add(fid)
    try:
        mod = getattr(fn, "__module__", "")
        qual = getattr(fn, "__qualname__", getattr(fn, "__name__", repr(fn)))
        parts = [f"fn={type(fn).__qualname__}:{mod}.{qual}"]
        if hasattr(fn, "__self__") and getattr(fn, "__self__", None) is not None:
            parts.append(f"self={_canonical_fx_tree(fn.__self__, id_map, [0], seen)}")
        code = getattr(fn, "__code__", None)
        if code is not None:
            parts.append(f"code={hashlib.sha256(code.co_code).hexdigest()[:16]}")
            parts.append(f"names={code.co_names!r}")
            parts.append(f"free={code.co_freevars!r}")
            consts = [_canonical_fx_tree(c, id_map, [0], seen) for c in code.co_consts]
            parts.append(f"consts=({','.join(consts)})")
            defs = getattr(fn, "__defaults__", None)
            if defs is not None:
                parts.append(f"defs={_canonical_fx_tree(defs, id_map, [0], seen)}")
            kwdefs = getattr(fn, "__kwdefaults__", None)
            if kwdefs is not None:
                parts.append(f"kwdefs={_canonical_fx_tree(kwdefs, id_map, [0], seen)}")
            closure = getattr(fn, "__closure__", None)
            if closure:
                cvals: list[str] = []
                for cell in closure:
                    try:
                        cvals.append(_canonical_fx_tree(cell.cell_contents, id_map, [0], seen))
                    except ValueError:
                        cvals.append("EMPTY_CELL")
                parts.append(f"closure=({','.join(cvals)})")
            # Capture globals referenced by `co_names` (catches `exec("def f(x): return x+k", ns)`!)
            globs = getattr(fn, "__globals__", None)
            if isinstance(globs, dict) and code.co_names:
                gvals: list[str] = []
                for gname in code.co_names:
                    if gname in globs:
                        gv = globs[gname]
                        if isinstance(gv, type) or hasattr(gv, "__file__"):
                            gvals.append(
                                f"{gname}=MODORCLS({getattr(gv, '__name__', type(gv).__name__)})"
                            )
                        else:
                            gvals.append(f"{gname}={_canonical_fx_tree(gv, id_map, [0], seen)}")
                if gvals:
                    parts.append(f"globs=({','.join(gvals)})")
        return "|".join(parts)
    finally:
        seen.discard(fid)


def _canonical_fx_tree(
    val: Any,
    id_map: Mapping[fx.Node, int],
    dep_counter: list[int],
    seen: set[int] | None = None,
) -> str:
    """Losslessly serialize any FX arg/kwarg tree using dep-slot ordinals (`DEP(k)`).

    Preserves dict insertion order and typed keys; hashes tensor bytes + layout;
    fingerprints Python callables + closures; embeds `id(val)` for unknown objects.
    """
    if seen is None:
        seen = set()
    if isinstance(val, fx.Node):
        if val in id_map:
            slot = dep_counter[0]
            dep_counter[0] += 1
            return f"DEP({slot})"
        return f"UNBOUND_NODE({val.name}@{id(val)})"
    if isinstance(val, torch.Tensor):
        return f"TENSOR({_tensor_fingerprint(val, include_layout=True, include_autograd=True)})"
    atom = _canonical_atom(val)
    if atom is not None:
        return atom
    if callable(val) and not isinstance(val, type):
        return f"CALL({_canonical_callable(val, id_map, seen)})"
    if isinstance(val, tuple):
        return "T(" + ",".join(_canonical_fx_tree(x, id_map, dep_counter, seen) for x in val) + ")"
    if isinstance(val, list):
        return "L(" + ",".join(_canonical_fx_tree(x, id_map, dep_counter, seen) for x in val) + ")"
    if isinstance(val, dict):
        # Preserve EXACT insertion order and typed key serialization!
        entries = [
            f"{_canonical_fx_tree(k, id_map, [0], seen)}=>{_canonical_fx_tree(v, id_map, dep_counter, seen)}"
            for k, v in val.items()
        ]
        return "D(" + ",".join(entries) + ")"
    return f"OBJ({type(val).__qualname__}@{id(val)})"


def _fingerprint_hooks(
    hooks: Mapping[Any, Any],
    id_map: Mapping[fx.Node, int],
    *,
    with_kwargs: Mapping[Any, Any] | set[Any] | None = None,
    always_called: Mapping[Any, Any] | set[Any] | None = None,
) -> str:
    if not hooks:
        return ""
    wk = with_kwargs or ()
    ac = always_called or ()
    return ",".join(
        f"wk={int(hid in wk)}|ac={int(hid in ac)}|{_canonical_callable(h, id_map, set())}"
        for hid, h in hooks.items()
    )


def _fingerprint_module_recursive(
    submod: nn.Module,
    id_map: Mapping[fx.Node, int],
    mod_inst_ids: dict[int, int] | None,
    seen_mods: set[int] | None = None,
) -> str:
    """Recursively fingerprint an opaque nn.Module (class, forward closure, params, buffers,
    hooks with with_kwargs/always_called, private/public attrs, instance identity, and
    EXACT ordered child submodules!)."""
    if seen_mods is None:
        seen_mods = set()
    mid = id(submod)
    if mid in seen_mods:
        return f"MOD_CYC({mid})"
    seen_mods.add(mid)
    try:
        parts: list[str] = [
            f"cls={type(submod).__module__}.{type(submod).__qualname__}",
            f"fwd={_canonical_callable(type(submod).forward, id_map, set())}",
        ]
        if mod_inst_ids is not None:
            if mid not in mod_inst_ids:
                mod_inst_ids[mid] = len(mod_inst_ids)
            parts.append(f"inst={mod_inst_ids[mid]}")
        for pname, p in submod._parameters.items():
            parts.append(
                f"p:{pname}={_tensor_fingerprint(p, include_layout=True, include_autograd=True)}"
            )
        for bname, b in submod._buffers.items():
            parts.append(
                f"b:{bname}={_tensor_fingerprint(b, include_layout=True, include_autograd=True)}"
            )
        for hlabel, hdict, wk, ac in (
            (
                "fh",
                submod._forward_hooks,
                submod._forward_hooks_with_kwargs,
                submod._forward_hooks_always_called,
            ),
            ("fph", submod._forward_pre_hooks, submod._forward_pre_hooks_with_kwargs, None),
            ("bh", submod._backward_hooks, None, None),
            ("bph", submod._backward_pre_hooks, None, None),
        ):
            fp_h = _fingerprint_hooks(hdict, id_map, with_kwargs=wk, always_called=ac)
            if fp_h:
                parts.append(f"{hlabel}={fp_h}")
        # Preserve EXACT registration order of child submodules (catches Sequential order & child configs!)
        for mname, child in submod._modules.items():
            if child is None:
                parts.append(f"child:{mname}=None")
            else:
                parts.append(
                    f"child:{mname}=({_fingerprint_module_recursive(child, id_map, mod_inst_ids, seen_mods)})"
                )
        cfg: list[str] = []
        for k, v in sorted(submod.__dict__.items()):
            if k in _PYTORCH_INTERNAL_MOD_ATTRS:
                continue
            cfg.append(f"{k}={_canonical_fx_tree(v, id_map, [0])}")
        parts.append(f"cfg={','.join(cfg)}")
        return "|".join(parts)
    finally:
        seen_mods.discard(mid)


def _has_active_global_hooks() -> bool:
    mod_ns = torch.nn.modules.module
    return bool(
        getattr(mod_ns, "_global_forward_hooks", None)
        or getattr(mod_ns, "_global_forward_pre_hooks", None)
        or getattr(mod_ns, "_global_backward_hooks", None)
        or getattr(mod_ns, "_global_backward_pre_hooks", None)
    )


def _inspect_root_module_meta(gm: fx.GraphModule) -> tuple[str, tuple[str, ...]]:
    """Inspect root GraphModule hooks/state, custom FX codegen, and stale `gm._code`.

    Returns `(wire_tag, issues)` where `wire_tag` matches `_root_module_meta_fingerprint`.
    """
    parts: list[str] = []
    issues: list[str] = []
    has_root_hooks = False
    for hlabel, hdict, wk, ac in (
        ("rfh", gm._forward_hooks, gm._forward_hooks_with_kwargs, gm._forward_hooks_always_called),
        ("rfph", gm._forward_pre_hooks, gm._forward_pre_hooks_with_kwargs, None),
        ("rbh", gm._backward_hooks, None, None),
        ("rbph", gm._backward_pre_hooks, None, None),
    ):
        fp_h = _fingerprint_hooks(hdict, {}, with_kwargs=wk, always_called=ac)
        if fp_h:
            has_root_hooks = True
            parts.append(f"{hlabel}={fp_h}")
    if has_root_hooks:
        issues.append("root_hooks_active")
        # Root hooks can inspect `gm.training` and arbitrary root attributes!
        parts.append(f"rtr={gm.training}")
        rcfg = [
            f"{k}={_canonical_fx_tree(v, {}, [0])}"
            for k, v in sorted(gm.__dict__.items())
            if k not in _PYTORCH_INTERNAL_MOD_ATTRS and k not in ("_graph", "_code", "graph")
        ]
        if rcfg:
            parts.append(f"rcfg={','.join(rcfg)}")
    # Verify GraphModule's compiled Python `gm.code` is NOT stale relative to `gm.graph`!
    try:
        cur_code = getattr(gm, "_code", None)
        expected_code = gm.graph.python_code("self").src
        if isinstance(cur_code, str) and cur_code.strip() != expected_code.strip():
            issues.append("stale_graphmodule_code")
            parts.append(f"STALE_CODE={hashlib.sha256(cur_code.encode('utf-8')).hexdigest()[:16]}")
    except Exception:
        issues.append("graphmodule_code_error")
        parts.append(f"CODE_ERR@{id(gm)}")
    cg = getattr(gm.graph, "_codegen", None)
    if cg is not None and type(cg) is not fx.graph.CodeGen:
        issues.append(f"custom_fx_codegen:{type(cg).__qualname__}")
        pytree_info = getattr(cg, "pytree_info", None)
        if pytree_info is not None:
            parts.append(
                f"cg={type(cg).__qualname__}|orig={getattr(pytree_info, 'orig_args', None)!r}|"
                f"in={getattr(pytree_info, 'in_spec', None)!r}|out={getattr(pytree_info, 'out_spec', None)!r}"
            )
        else:
            parts.append(f"cg={type(cg).__qualname__}@{id(cg)}")
    if not parts:
        return "", tuple(issues)
    return hash_tag("rm", "|".join(parts)), tuple(issues)


def _root_module_meta_fingerprint(gm: fx.GraphModule) -> str:
    """Fingerprint root GraphModule hooks/state, custom codegen, and stale-code status."""
    tag, _ = _inspect_root_module_meta(gm)
    return tag


def _opaque_node_tag(
    prefix: str,
    node: fx.Node,
    id_map: Mapping[fx.Node, int],
    *,
    gm: fx.GraphModule | None = None,
    attr_storage_groups: dict[int, int] | None = None,
    attr_obj_ids: dict[int, int] | None = None,
    mod_inst_ids: dict[int, int] | None = None,
) -> str:
    """Full lossless fingerprint for ANY opaque node (closures, globals, recursive children,
    private attrs, hooks+with_kwargs, dict order, buffers+full storage+obj identity)."""
    target = node.target
    if callable(target):
        t_ident = _canonical_callable(target, id_map, set())
    else:
        t_ident = str(target)
    dep_counter = [0]
    args_str = _canonical_fx_tree(node.args, id_map, dep_counter)
    kwargs_str = _canonical_fx_tree(node.kwargs, id_map, dep_counter)
    parts = [
        f"op={node.op}",
        f"target={t_ident}",
        f"args={args_str}",
        f"kwargs={kwargs_str}",
    ]
    sg_prefix = ""
    if gm is not None and node.op == "call_module":
        submod = gm.get_submodule(str(node.target))
        parts.append(f"mod={_fingerprint_module_recursive(submod, id_map, mod_inst_ids)}")
    elif gm is not None and node.op == "get_attr":
        try:
            attr_val = _resolve_dotted_attr(gm, str(node.target))
            if isinstance(attr_val, torch.Tensor):
                parts.append(
                    f"val=TENSOR({_tensor_fingerprint(attr_val, include_layout=True, include_autograd=True, include_storage_meta=True)})"
                )
                if attr_obj_ids is not None:
                    oid = id(attr_val)
                    if oid not in attr_obj_ids:
                        attr_obj_ids[oid] = len(attr_obj_ids)
                    parts.append(f"obj={attr_obj_ids[oid]}")
                if (
                    attr_storage_groups is not None
                    and attr_val.device.type != "meta"
                    and attr_val.layout == torch.strided
                ):
                    ptr = int(attr_val.untyped_storage().data_ptr())
                    if ptr not in attr_storage_groups:
                        attr_storage_groups[ptr] = len(attr_storage_groups)
                    gid = attr_storage_groups[ptr]
                    off = int(attr_val.storage_offset())
                    sg_prefix = f"sg{gid}.{off}."
            else:
                parts.append(f"val={_canonical_fx_tree(attr_val, id_map, [0])}")
        except AttributeError:
            parts.append(f"val=MISSING@{id(node)}")
    return f"{sg_prefix}{hash_tag(prefix, '|'.join(parts))}"


def _is_pristine_leaf_module(mod: nn.Module) -> bool:
    """True iff `mod` has no module hooks, no tensor-level param hooks, no child submodules/parametrizations,
    and no overridden `forward`."""
    if (
        mod._forward_hooks
        or mod._forward_pre_hooks
        or mod._backward_hooks
        or mod._backward_pre_hooks
        or mod._modules
        or "forward" in mod.__dict__
    ):
        return False
    for p in mod.parameters(recurse=False):
        if getattr(p, "_backward_hooks", None):
            return False
    return True
