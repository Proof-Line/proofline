"""Zero-drop, closed-world frontend extractors for Proofline's Lean 4 TCB.

Hard security & fidelity invariants (extractor is part of the TCB):
  1. ZERO SILENT PARAMETER DROPPING: every modeled op enforces PyTorch 2.10's exact
     positional vs keyword-only signature and losslessly hashes ALL non-tensor args,
     kwargs, closures, private module attributes, and dict insertion order via SHA-256.
  2. COMPLETE TENSOR & WEIGHT BINDING (NO TRUSTED METADATA):
     - Tensors fingerprint logical bytes (resolving lazy `conj`/`neg`), shape, dtype,
       device, layout, quantization params, stride/offset, and `requires_grad`; `meta`
       tensors are never treated as having equal content.
     - `nn.Linear` packing preserves BOTH the full producer weight/bias hash + width
       AND every `(start, stop, slice_hash)` interval (blocking full-output tampering,
       forged metadata, negative split-index drops, and equal-row offset swaps).
     - `get_attr` nodes carry per-graph storage-group IDs + offsets into Lean so
       shared vs distinct parameter/buffer storages are modeled faithfully.
  3. STRICT DTYPE & OVERLOAD SAFETY: conflicts between `tensor_meta` and explicit
     `input_dtypes` fail closed; `add_zero`/`mul_one` only fire on verified supported
     dense dtypes (blocking `int64 + 0.0`, `bool + 0`, `float8 * 1`, `alpha=1.0` on
     int64, and untyped `operator.add` list concatenation).
  4. WIRE INTEGRITY: output container skeletons (`<ids>@<skel>`) and placeholder
     callable targets are passed directly into Lean; request builders strictly reject
     malformed op identifiers or comma-smuggled guard strings.
"""

from __future__ import annotations

import hashlib
import math
import operator
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch import nn

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_.+-]")
_STRICT_IDENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_FORBIDDEN_GUARD_CHARS: frozenset[str] = frozenset({",", "|", ";", "\n", "\r"})

# Exact PyTorch 2.10 positional vs keyword-only parameter splits
_SDPA_POS_PARAMS: tuple[str, ...] = (
    "query",
    "key",
    "value",
    "attn_mask",
    "dropout_p",
    "is_causal",
)
_SDPA_KWONLY_PARAMS: tuple[str, ...] = ("scale", "enable_gqa")
_SDPA_DEFAULTS: dict[str, Any] = {
    "attn_mask": None,
    "dropout_p": 0.0,
    "is_causal": False,
    "scale": None,
    "enable_gqa": False,
}
_GELU_POS_PARAMS: tuple[str, ...] = ("input",)
_GELU_KWONLY_PARAMS: tuple[str, ...] = ("approximate",)
_GELU_DEFAULTS: dict[str, Any] = {"approximate": "none"}
_SPLIT_POS_PARAMS: tuple[str, ...] = ("tensor", "split_size_or_sections", "dim")
_SPLIT_KWONLY_PARAMS: tuple[str, ...] = ()
_SPLIT_DEFAULTS: dict[str, Any] = {"dim": 0}

_SUPPORTED_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    }
)
_SUPPORTED_INT_DTYPES: frozenset[torch.dtype] = frozenset(
    {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
)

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


def _validate_ident(raw: str, *, field: str = "identifier") -> str:
    """Strictly validate wire identifier (NEVER silently mangle `add?zero` into `add_zero`)."""
    if not isinstance(raw, str) or not raw or not _STRICT_IDENT_RE.fullmatch(raw):
        raise ValueError(f"Invalid TCB {field}: {raw!r} (must match {_STRICT_IDENT_RE.pattern})")
    return raw


def _validate_guard(raw: str) -> str:
    """Strictly validate a single guard token (blocks comma-smuggling multiple guards)."""
    if not isinstance(raw, str) or not raw or any(ch in _FORBIDDEN_GUARD_CHARS for ch in raw):
        raise ValueError(f"Invalid TCB guard token: {raw!r}")
    return raw


def _sanitize_ident(raw: str) -> str:
    cleaned = _SAFE_TAG_RE.sub("_", str(raw))
    if len(cleaned) <= 48:
        return cleaned
    digest = hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:20]
    return f"{cleaned[:24]}_{digest}"


def _hash_tag(prefix: str, payload: str) -> str:
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}_{digest}"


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
            parts.append(f"idx={_tensor_fingerprint(st._indices(), include_layout=False, include_autograd=False)}")
            parts.append(f"val={_tensor_fingerprint(st._values(), include_layout=False, include_autograd=False)}")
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
    return _hash_tag("lin", f"w={w_fp}|b={b_fp}")


def _is_literal_number(val: Any, target: float) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == target


def _node_dtype(
    node: fx.Node,
    dtype_env: Mapping[fx.Node, torch.dtype | None],
    conflicted_nodes: set[fx.Node],
) -> torch.dtype | None:
    if node in conflicted_nodes:
        return None
    tm = node.meta.get("tensor_meta")
    tm_dt = tm.dtype if (tm is not None and hasattr(tm, "dtype")) else None
    env_dt = dtype_env.get(node)
    if tm_dt is not None and env_dt is not None and tm_dt != env_dt:
        return None
    return env_dt if env_dt is not None else tm_dt


def _identity_preserves_dtype(
    src_node: fx.Node,
    out_node: fx.Node,
    literal_val: int | float,
    dtype_env: Mapping[fx.Node, torch.dtype | None],
    conflicted_nodes: set[fx.Node],
) -> bool:
    """Verify `x + 0` / `x * 1` preserves dtype AND is supported on dense standard dtypes."""
    if src_node in conflicted_nodes or out_node in conflicted_nodes:
        return False
    # Reject non-strided / quantized metadata if present
    for nd in (src_node, out_node):
        tm = nd.meta.get("tensor_meta")
        if tm is not None and getattr(tm, "is_quantized", False):
            return False
    src_dt = _node_dtype(src_node, dtype_env, conflicted_nodes)
    out_dt = _node_dtype(out_node, dtype_env, conflicted_nodes)
    if src_dt is None:
        return False
    if out_dt is not None and src_dt != out_dt:
        return False
    if isinstance(literal_val, float):
        return src_dt in _SUPPORTED_FLOAT_DTYPES
    return src_dt in _SUPPORTED_FLOAT_DTYPES or src_dt in _SUPPORTED_INT_DTYPES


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
                            gvals.append(f"{gname}=MODORCLS({getattr(gv, '__name__', type(gv).__name__)})")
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
            parts.append(f"p:{pname}={_tensor_fingerprint(p, include_layout=True, include_autograd=True)}")
        for bname, b in submod._buffers.items():
            parts.append(f"b:{bname}={_tensor_fingerprint(b, include_layout=True, include_autograd=True)}")
        for hlabel, hdict, wk, ac in (
            ("fh", submod._forward_hooks, submod._forward_hooks_with_kwargs, submod._forward_hooks_always_called),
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
                parts.append(f"child:{mname}=({_fingerprint_module_recursive(child, id_map, mod_inst_ids, seen_mods)})")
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


def _root_module_meta_fingerprint(gm: fx.GraphModule) -> str:
    """Fingerprint root GraphModule hooks (plus root training/state when hooks exist),
    custom FX codegen (`_PyTreeCodeGen`), and verify `gm.code` matches `gm.graph` (blocks
    stale un-recompiled `GraphModule.forward`!)."""
    parts: list[str] = []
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
            parts.append(f"STALE_CODE={hashlib.sha256(cur_code.encode('utf-8')).hexdigest()[:16]}")
    except Exception:
        parts.append(f"CODE_ERR@{id(gm)}")
    cg = getattr(gm.graph, "_codegen", None)
    if cg is not None and type(cg) is not fx.graph.CodeGen:
        pytree_info = getattr(cg, "pytree_info", None)
        if pytree_info is not None:
            parts.append(
                f"cg={type(cg).__qualname__}|orig={getattr(pytree_info, 'orig_args', None)!r}|"
                f"in={getattr(pytree_info, 'in_spec', None)!r}|out={getattr(pytree_info, 'out_spec', None)!r}"
            )
        else:
            parts.append(f"cg={type(cg).__qualname__}@{id(cg)}")
    if not parts:
        return ""
    return _hash_tag("rm", "|".join(parts))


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
                if attr_storage_groups is not None and attr_val.device.type != "meta" and attr_val.layout == torch.strided:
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
    return f"{sg_prefix}{_hash_tag(prefix, '|'.join(parts))}"


def _extract_tensor_args(node: fx.Node, id_map: Mapping[fx.Node, int]) -> list[int]:
    return [id_map[a] for a in node.args if isinstance(a, fx.Node) and a in id_map]


def _extract_all_node_deps(node: fx.Node, id_map: Mapping[fx.Node, int]) -> list[int]:
    """Collect every fx.Node dependency across BOTH args and kwargs in exact `_canonical_fx_tree` order."""
    deps: list[int] = []

    def _visit(obj: Any) -> None:
        if isinstance(obj, fx.Node) and obj in id_map:
            deps.append(id_map[obj])
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                _visit(item)
        elif isinstance(obj, dict):
            # Exact insertion order matching `_canonical_fx_tree`!
            for v in obj.values():
                _visit(v)

    _visit(node.args)
    _visit(node.kwargs)
    return deps


def _normalize_view_shape(raw_args: tuple[Any, ...]) -> tuple[int, ...] | None:
    if len(raw_args) == 1 and isinstance(raw_args[0], (tuple, list)):
        dims = raw_args[0]
    else:
        dims = raw_args
    if not dims:
        return None
    out: list[int] = []
    for d in dims:
        if type(d) is not int:
            return None
        out.append(d)
    return tuple(out)


def _is_basic_view_index(key: Any) -> bool:
    """Return True iff `key` triggers PyTorch basic (zero-copy view) indexing.

    Rejects `list` (`x[[0, 2]]` allocates fresh!), `bool` (`x[True]`), and `Tensor` (`x[idx]`).
    """
    def _is_basic_elem(e: Any) -> bool:
        if e is None or e is Ellipsis:
            return True
        if type(e) is int:
            return True
        if isinstance(e, slice):
            return all((v is None or type(v) is int) for v in (e.start, e.stop, e.step))
        return False

    if isinstance(key, tuple):
        return all(_is_basic_elem(e) for e in key)
    return _is_basic_elem(key)


def _match_last_dim_column_slice(
    key: Any,
    out_features: int,
) -> tuple[int, int] | None:
    """Match ONLY rank-independent `[..., a:b]` last-dim column slicing (step None or int 1).

    Never relies on unguarded example-input `tensor_meta.shape` for `[:, a:b]`, and uses
    strict `type(step) is int` so float step `1.0` (which raises TypeError!) is rejected.
    """
    if not isinstance(key, tuple) or len(key) != 2 or key[0] is not Ellipsis:
        return None
    last = key[1]
    if not isinstance(last, slice):
        return None
    if last.step is not None and not (type(last.step) is int and last.step == 1):
        return None
    start = 0 if last.start is None else last.start
    stop = out_features if last.stop is None else last.stop
    if type(start) is not int or type(stop) is not int:
        return None
    if start < 0:
        start += out_features
    if stop < 0:
        stop += out_features
    if 0 <= start < stop <= out_features:
        return start, stop
    return None


def _alpha_is_unit_safe(alpha: Any) -> bool:
    """Only exact integer `alpha=1` is unconditionally equivalent to omitted `alpha` across all dtypes."""
    return type(alpha) is int and alpha == 1


def _classify_call_function(
    node: fx.Node,
    id_map: Mapping[fx.Node, int],
    dtype_env: Mapping[fx.Node, torch.dtype | None],
    conflicted_nodes: set[fx.Node],
    split_origin: Mapping[fx.Node, tuple[int, tuple[str, ...]]],
    linear_modules: Mapping[fx.Node, tuple[int, nn.Linear]],
    packed_slice_registry: dict[int, list[str]],
) -> tuple[str, str, list[int]]:
    fn = node.target
    kw = node.kwargs or {}
    t_args = _extract_tensor_args(node, id_map)
    all_deps = _extract_all_node_deps(node, id_map)

    if kw.get("out") is not None or kw.get("inplace", False):
        return "opaque_inplace_or_out", _opaque_node_tag("opq_inpl", node, id_map), all_deps

    # --- Separate Python `operator.add` (no kwargs, list/int add on untyped!) from `torch.add` ---
    if fn is operator.add:
        if kw or len(node.args) != 2:
            return "opaque_op_add", _opaque_node_tag("opq_oadd", node, id_map), all_deps
        if len(t_args) == 1:
            is_lhs_tensor = isinstance(node.args[0], fx.Node)
            src_node = node.args[0] if is_lhs_tensor else node.args[1]
            other = node.args[1] if is_lhs_tensor else node.args[0]
            if isinstance(src_node, fx.Node) and _node_dtype(src_node, dtype_env, conflicted_nodes) is not None:
                if _is_literal_number(other, 0.0):
                    if _identity_preserves_dtype(src_node, node, other, dtype_env, conflicted_nodes):
                        return "add_zero", "", t_args
                    side = "rhs" if is_lhs_tensor else "lhs"
                    return "add", _hash_tag("add_s", f"{side}={_canonical_atom(other)}"), t_args
                atom_other = _canonical_atom(other)
                if atom_other is not None and isinstance(other, (int, float)) and not isinstance(other, bool):
                    side = "rhs" if is_lhs_tensor else "lhs"
                    return "add", _hash_tag("add_s", f"{side}={atom_other}"), t_args
            # Untyped `operator.add(x, 2)` returns Python `int` on `x=3`, whereas `torch.add` returns Tensor!
            return "opaque_py_add", _opaque_node_tag("opq_pyadd", node, id_map), all_deps
        if len(t_args) == 2 and isinstance(node.args[0], fx.Node) and isinstance(node.args[1], fx.Node):
            dt0 = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
            dt1 = _node_dtype(node.args[1], dtype_env, conflicted_nodes)
            if dt0 is not None and dt1 is not None:
                return "add", "", t_args
            return "opaque_py_add", _opaque_node_tag("opq_pyadd", node, id_map), all_deps
        return "opaque_op_add", _opaque_node_tag("opq_oadd", node, id_map), all_deps

    if fn is torch.add:
        alpha = kw.get("alpha", 1)
        if set(kw.keys()) - {"alpha"} or not _alpha_is_unit_safe(alpha):
            return "opaque_add_kw", _opaque_node_tag("opq_add", node, id_map), all_deps
        if len(node.args) == 2 and len(t_args) == 1:
            is_lhs_tensor = isinstance(node.args[0], fx.Node)
            src_node = node.args[0] if is_lhs_tensor else node.args[1]
            other = node.args[1] if is_lhs_tensor else node.args[0]
            if isinstance(src_node, fx.Node) and _is_literal_number(other, 0.0):
                if _identity_preserves_dtype(src_node, node, other, dtype_env, conflicted_nodes):
                    return "add_zero", "", t_args
                side = "rhs" if is_lhs_tensor else "lhs"
                return "add", _hash_tag("add_s", f"{side}={_canonical_atom(other)}"), t_args
            atom_other = _canonical_atom(other)
            if isinstance(src_node, fx.Node) and atom_other is not None and isinstance(other, (int, float)) and not isinstance(other, bool):
                side = "rhs" if is_lhs_tensor else "lhs"
                return "add", _hash_tag("add_s", f"{side}={atom_other}"), t_args
        if len(node.args) == 2 and len(t_args) == 2:
            return "add", "", t_args
        return "opaque_add", _opaque_node_tag("opq_add", node, id_map), all_deps

    if fn is operator.mul:
        if kw or len(node.args) != 2:
            return "opaque_op_mul", _opaque_node_tag("opq_omul", node, id_map), all_deps
        if len(t_args) == 1:
            is_lhs_tensor = isinstance(node.args[0], fx.Node)
            src_node = node.args[0] if is_lhs_tensor else node.args[1]
            other = node.args[1] if is_lhs_tensor else node.args[0]
            if isinstance(src_node, fx.Node) and _node_dtype(src_node, dtype_env, conflicted_nodes) is not None:
                if _is_literal_number(other, 1.0):
                    if _identity_preserves_dtype(src_node, node, other, dtype_env, conflicted_nodes):
                        return "mul_one", "", t_args
                    side = "rhs" if is_lhs_tensor else "lhs"
                    return "mul", _hash_tag("mul_s", f"{side}={_canonical_atom(other)}"), t_args
                atom_other = _canonical_atom(other)
                if atom_other is not None and isinstance(other, (int, float)) and not isinstance(other, bool):
                    side = "rhs" if is_lhs_tensor else "lhs"
                    return "mul", _hash_tag("mul_s", f"{side}={atom_other}"), t_args
            # Untyped `operator.mul(x, 2)` may repeat a Python list `[3]*2`: keep distinct from `torch.mul`!
            return "opaque_py_mul", _opaque_node_tag("opq_pymul", node, id_map), all_deps
        if len(t_args) == 2 and isinstance(node.args[0], fx.Node) and isinstance(node.args[1], fx.Node):
            dt0 = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
            dt1 = _node_dtype(node.args[1], dtype_env, conflicted_nodes)
            if dt0 is not None and dt1 is not None:
                return "mul", "", t_args
            return "opaque_py_mul", _opaque_node_tag("opq_pymul", node, id_map), all_deps
        return "opaque_op_mul", _opaque_node_tag("opq_omul", node, id_map), all_deps

    if fn is torch.mul:
        if kw:
            return "opaque_mul_kw", _opaque_node_tag("opq_mul", node, id_map), all_deps
        if len(node.args) == 2 and len(t_args) == 1:
            is_lhs_tensor = isinstance(node.args[0], fx.Node)
            src_node = node.args[0] if is_lhs_tensor else node.args[1]
            other = node.args[1] if is_lhs_tensor else node.args[0]
            if isinstance(src_node, fx.Node) and _is_literal_number(other, 1.0):
                if _identity_preserves_dtype(src_node, node, other, dtype_env, conflicted_nodes):
                    return "mul_one", "", t_args
                side = "rhs" if is_lhs_tensor else "lhs"
                return "mul", _hash_tag("mul_s", f"{side}={_canonical_atom(other)}"), t_args
            atom_other = _canonical_atom(other)
            if isinstance(src_node, fx.Node) and atom_other is not None and isinstance(other, (int, float)) and not isinstance(other, bool):
                side = "rhs" if is_lhs_tensor else "lhs"
                return "mul", _hash_tag("mul_s", f"{side}={atom_other}"), t_args
        if len(node.args) == 2 and len(t_args) == 2:
            return "mul", "", t_args
        return "opaque_mul", _opaque_node_tag("opq_mul", node, id_map), all_deps

    if fn is operator.sub:
        if not kw and len(node.args) == 2 and len(t_args) == 2:
            dt0 = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
            dt1 = _node_dtype(node.args[1], dtype_env, conflicted_nodes)
            if dt0 is not None and dt1 is not None:
                return "sub", "", t_args
        return "opaque_op_sub", _opaque_node_tag("opq_osub", node, id_map), all_deps

    if fn is torch.sub:
        alpha = kw.get("alpha", 1)
        if len(node.args) == 2 and len(t_args) == 2 and not (set(kw.keys()) - {"alpha"}) and _alpha_is_unit_safe(alpha):
            return "sub", "", t_args
        return "opaque_sub", _opaque_node_tag("opq_sub", node, id_map), all_deps

    if fn is operator.neg:
        if len(node.args) == 1 and len(t_args) == 1 and not kw and isinstance(node.args[0], fx.Node):
            if _node_dtype(node.args[0], dtype_env, conflicted_nodes) is not None:
                return "neg", "", t_args
        # Untyped `operator.neg(3)` works on Python ints where `torch.neg(3)` raises TypeError!
        return "opaque_py_neg", _opaque_node_tag("opq_pyneg", node, id_map), all_deps

    if fn is torch.neg and len(node.args) == 1 and len(t_args) == 1 and not kw:
        return "neg", "", t_args

    if fn is torch.relu and len(node.args) == 1 and len(t_args) == 1 and not kw:
        return "relu", "", t_args

    if fn is F.relu and len(node.args) == 1 and len(t_args) == 1 and not (set(kw.keys()) - {"inplace"}):
        return "relu", "", t_args

    if fn is F.silu and len(node.args) == 1 and len(t_args) == 1 and not (set(kw.keys()) - {"inplace"}):
        return "silu", "", t_args

    if fn is F.gelu:
        bound_g = _bind_signature(node.args, kw, _GELU_POS_PARAMS, _GELU_KWONLY_PARAMS, _GELU_DEFAULTS)
        if bound_g is None:
            return "opaque_gelu_sig", _opaque_node_tag("opq_gelu", node, id_map), all_deps
        inp = bound_g["input"]
        approx = bound_g["approximate"]
        if isinstance(inp, fx.Node) and inp in id_map and approx in ("none", "tanh"):
            return "gelu", _hash_tag("gelu", f"approx={approx}"), [id_map[inp]]
        return "opaque_gelu_arg", _opaque_node_tag("opq_gelu", node, id_map), all_deps

    if fn in (torch.sigmoid, F.sigmoid) and len(node.args) == 1 and len(t_args) == 1 and not kw:
        return "sigmoid", "", t_args

    if fn in (torch.tanh, F.tanh) and len(node.args) == 1 and len(t_args) == 1 and not kw:
        return "tanh", "", t_args

    if fn is torch.matmul and len(node.args) == 2 and len(t_args) == 2 and not kw:
        return "matmul", "", t_args

    if fn is operator.matmul:
        if len(node.args) == 2 and len(t_args) == 2 and not kw:
            dt0 = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
            dt1 = _node_dtype(node.args[1], dtype_env, conflicted_nodes)
            if dt0 is not None and dt1 is not None:
                return "matmul", "", t_args
        # Untyped `operator.matmul` works on NumPy arrays where `torch.matmul` raises TypeError!
        return "opaque_py_matmul", _opaque_node_tag("opq_pymm", node, id_map), all_deps

    if fn is F.scaled_dot_product_attention:
        args_d = _bind_signature(node.args, kw, _SDPA_POS_PARAMS, _SDPA_KWONLY_PARAMS, _SDPA_DEFAULTS)
        if args_d is None:
            return "opaque_sdpa_sig", _opaque_node_tag("opq_sdpa", node, id_map), all_deps
        q, k, v = args_d["query"], args_d["key"], args_d["value"]
        if not (isinstance(q, fx.Node) and isinstance(k, fx.Node) and isinstance(v, fx.Node)):
            return "opaque_sdpa_qkv", _opaque_node_tag("opq_sdpa", node, id_map), all_deps
        if not (q in id_map and k in id_map and v in id_map):
            return "opaque_sdpa_qkv", _opaque_node_tag("opq_sdpa", node, id_map), all_deps
        dp = args_d["dropout_p"]
        if not _is_literal_number(dp, 0.0):
            return "opaque_sdpa_dropout", _opaque_node_tag("opq_sdpa_dp", node, id_map), all_deps
        sdpa_args = [id_map[q], id_map[k], id_map[v]]
        mask = args_d["attn_mask"]
        if mask is None:
            has_mask = "0"
        elif isinstance(mask, fx.Node) and mask in id_map:
            sdpa_args.append(id_map[mask])
            has_mask = "1"
        else:
            return "opaque_sdpa_mask", _opaque_node_tag("opq_sdpa_m", node, id_map), all_deps
        extra_parts: list[str] = [f"has_mask={has_mask}"]
        for param_name in ("enable_gqa", "is_causal", "scale"):
            atom = _canonical_atom(args_d[param_name])
            if atom is None:
                return f"opaque_sdpa_{param_name}", _opaque_node_tag("opq_sdpa", node, id_map), all_deps
            extra_parts.append(f"{param_name}={atom}")
        return "sdpa", _hash_tag("sdpa", "|".join(extra_parts)), sdpa_args

    if fn is torch.transpose and len(node.args) == 3 and len(t_args) == 1 and not kw:
        d0, d1 = node.args[1], node.args[2]
        if type(d0) is int and type(d1) is int:
            return "transpose", _hash_tag("tr", f"{d0},{d1}"), t_args
        return "opaque_transpose", _opaque_node_tag("opq_tr", node, id_map), all_deps

    if fn is operator.getitem and len(node.args) == 2 and not kw:
        src = node.args[0]
        key = node.args[1]
        # Case A: `operator.getitem(torch.split(packed_linear, sizes, dim=-1), idx)` (incl. negative idx!)
        if isinstance(src, fx.Node) and src in split_origin and type(key) is int:
            packed_id, slice_specs = split_origin[src]
            norm_idx = key if key >= 0 else len(slice_specs) + key
            if 0 <= norm_idx < len(slice_specs):
                return "split_slice", slice_specs[norm_idx], [packed_id]
            return "opaque_getitem_oob", _opaque_node_tag("opq_gi", node, id_map), all_deps
        # Case B: direct rank-independent column slice `packed_linear(x)[..., start:stop]`
        if isinstance(src, fx.Node) and src in linear_modules:
            packed_id, lin_mod = linear_modules[src]
            actual_out = int(lin_mod.weight.shape[0])
            bounds = _match_last_dim_column_slice(key, actual_out)
            if bounds is not None:
                s0, s1 = bounds
                w_slice = lin_mod.weight[s0:s1]
                b_slice = lin_mod.bias[s0:s1] if lin_mod.bias is not None else None
                slice_fp = _linear_slice_fingerprint(w_slice, b_slice)
                slice_spec = f"sl.{s0}.{s1}.{slice_fp}"
                reg = packed_slice_registry.setdefault(packed_id, [])
                if slice_spec not in reg:
                    reg.append(slice_spec)
                return "split_slice", slice_spec, [packed_id]
        # Case C: general strided indexing (ONLY basic zero-copy view indices — NO list/bool/tensor fancy indexing!)
        if isinstance(src, fx.Node) and src in id_map and _is_basic_view_index(key):
            canon_key = _canonical_atom(key)
            if canon_key is not None:
                return "slice_strided", _hash_tag("sl", canon_key), [id_map[src]]
        return "opaque_fancy_index", _opaque_node_tag("opq_idx", node, id_map), all_deps

    return "opaque_fn", _opaque_node_tag("opq_fn", node, id_map), all_deps


def _classify_call_method(
    node: fx.Node,
    id_map: Mapping[fx.Node, int],
    dtype_env: Mapping[fx.Node, torch.dtype | None],
    conflicted_nodes: set[fx.Node],
) -> tuple[str, str, list[int]]:
    meth = str(node.target)
    kw = node.kwargs or {}
    t_args = _extract_tensor_args(node, id_map)
    all_deps = _extract_all_node_deps(node, id_map)

    if meth.endswith("_") or kw.get("out") is not None or kw.get("inplace", False):
        return "opaque_inplace_method", _opaque_node_tag("opq_inplm", node, id_map), all_deps

    if meth == "view":
        if kw or len(t_args) != 1 or not isinstance(node.args[0], fx.Node):
            return "opaque_view", _opaque_node_tag("opq_view", node, id_map), all_deps
        shape = _normalize_view_shape(node.args[1:])
        if shape is None:
            return "opaque_dtype_or_dyn_view", _opaque_node_tag("opq_dview", node, id_map), all_deps
        return "view", _hash_tag("view", ",".join(str(d) for d in shape)), [id_map[node.args[0]]]

    if meth == "stride":
        if kw or len(t_args) != 1 or not isinstance(node.args[0], fx.Node):
            return "opaque_stride", _opaque_node_tag("opq_str", node, id_map), all_deps
        if len(node.args) == 1:
            return "stride_read", "all", [id_map[node.args[0]]]
        if len(node.args) == 2 and type(node.args[1]) is int:
            return "stride_read", _hash_tag("dim", str(node.args[1])), [id_map[node.args[0]]]
        return "opaque_stride_arg", _opaque_node_tag("opq_str", node, id_map), all_deps

    if meth == "data_ptr" and len(node.args) == 1 and len(t_args) == 1 and not kw:
        return "data_ptr", "", t_args

    if meth == "contiguous" and len(node.args) == 1 and len(t_args) == 1:
        mf = kw.get("memory_format", torch.contiguous_format)
        if not (set(kw.keys()) - {"memory_format"}) and mf is torch.contiguous_format:
            return "contiguous", "", t_args
        return "opaque_contiguous_fmt", _opaque_node_tag("opq_ctg", node, id_map), all_deps

    if meth == "clone" and len(node.args) == 1 and len(t_args) == 1:
        mf = kw.get("memory_format", torch.preserve_format)
        if set(kw.keys()) - {"memory_format"}:
            return "opaque_clone_kw", _opaque_node_tag("opq_cln", node, id_map), all_deps
        if mf is torch.preserve_format:
            return "clone", "", t_args
        if mf is torch.contiguous_format:
            return "clone_contiguous", "", t_args
        return "opaque_clone_fmt", _opaque_node_tag("opq_cln", node, id_map), all_deps

    if meth == "t" and len(node.args) == 1 and len(t_args) == 1 and not kw:
        return "transpose", "t", t_args

    if meth == "transpose" and len(node.args) == 3 and len(t_args) == 1 and not kw:
        d0, d1 = node.args[1], node.args[2]
        if type(d0) is int and type(d1) is int:
            return "transpose", _hash_tag("tr", f"{d0},{d1}"), t_args
        return "opaque_transpose", _opaque_node_tag("opq_tr", node, id_map), all_deps

    if meth == "relu" and len(node.args) == 1 and len(t_args) == 1 and not kw:
        return "relu", "", t_args

    if meth == "add" and len(node.args) == 2 and len(t_args) == 1 and isinstance(node.args[0], fx.Node):
        alpha = kw.get("alpha", 1)
        if not (set(kw.keys()) - {"alpha"}) and _alpha_is_unit_safe(alpha):
            other = node.args[1]
            if _is_literal_number(other, 0.0):
                if _identity_preserves_dtype(node.args[0], node, other, dtype_env, conflicted_nodes):
                    return "add_zero", "", t_args
                return "add", _hash_tag("add_s", f"rhs={_canonical_atom(other)}"), t_args
        return "opaque_method_add", _opaque_node_tag("opq_madd", node, id_map), all_deps

    if meth == "mul" and len(node.args) == 2 and len(t_args) == 1 and not kw and isinstance(node.args[0], fx.Node):
        other = node.args[1]
        if _is_literal_number(other, 1.0):
            if _identity_preserves_dtype(node.args[0], node, other, dtype_env, conflicted_nodes):
                return "mul_one", "", t_args
            return "mul", _hash_tag("mul_s", f"rhs={_canonical_atom(other)}"), t_args
        return "opaque_method_mul", _opaque_node_tag("opq_mmul", node, id_map), all_deps

    return "opaque_method", _opaque_node_tag("opq_meth", node, id_map), all_deps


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


def _classify_call_module(
    gm: fx.GraphModule,
    node: fx.Node,
    id_map: Mapping[fx.Node, int],
    dtype_env: Mapping[fx.Node, torch.dtype | None],
    conflicted_nodes: set[fx.Node],
    *,
    global_hooks_active: bool,
    shared_storage_ptrs: set[int],
    param_storage_groups: dict[int, int],
    mod_inst_ids: dict[int, int],
    bind_param_inst: bool,
) -> tuple[str, str, list[int], nn.Linear | None, torch.dtype | None]:
    all_deps = _extract_all_node_deps(node, id_map)
    if node.kwargs or len(node.args) != 1 or not isinstance(node.args[0], fx.Node) or node.args[0] not in id_map:
        return "opaque_module_args", _opaque_node_tag("opq_mod", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), all_deps, None, None
    submod = gm.get_submodule(str(node.target))

    if global_hooks_active or not _is_pristine_leaf_module(submod):
        return "opaque_hooked_module", _opaque_node_tag("opq_hkmod", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), all_deps, None, None

    # Check if ANY parameter/buffer of this module shares storage with ANOTHER module or a `get_attr` in the same graph!
    # Blocks BOTH `b = m.weight.detach(); b.add_(1); m(x)` AND tied `Embedding(max_norm=1.)` -> `Embedding()`!
    tied_gids: list[int] = []
    for p in (*submod.parameters(recurse=False), *submod.buffers(recurse=False)):
        if p.device.type != "meta" and p.layout == torch.strided:
            ptr = int(p.untyped_storage().data_ptr())
            if ptr in shared_storage_ptrs:
                if ptr not in param_storage_groups:
                    param_storage_groups[ptr] = len(param_storage_groups)
                tied_gids.append(param_storage_groups[ptr])
    if tied_gids:
        base_tag = _opaque_node_tag("opq_tied", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids)
        return "opaque_tied_param_mod", _hash_tag("tied", f"g={tied_gids}|{base_tag}"), all_deps, None, None

    in_dt = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
    cls = type(submod)
    arg_ids = [id_map[node.args[0]]]

    # In `fx_dag` (`bind_param_inst=True`), bind per-graph module instance ID directly into parameter-owning
    # module tags so `m.a(x)+m.a(x)+m.b(-x)` and `m.a(x)+m.b(x)+m.a(-x)` cannot swap parameter gradients!
    inst_suffix = ""
    if bind_param_inst:
        mid = id(submod)
        if mid not in mod_inst_ids:
            mod_inst_ids[mid] = len(mod_inst_ids)
        inst_suffix = f"_m{mod_inst_ids[mid]}"

    if cls is nn.Linear:
        if (
            submod.weight.ndim != 2
            or int(submod.weight.shape[0]) != submod.out_features
            or int(submod.weight.shape[1]) != submod.in_features
            or (submod.bias is not None and tuple(submod.bias.shape) != (submod.out_features,))
        ):
            return "opaque_linear_corrupt", _opaque_node_tag("opq_linc", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), arg_ids, None, None
        lin_fp = _linear_slice_fingerprint(
            submod.weight, submod.bias, allow_zero_bias_collapse=not bind_param_inst
        )
        return "linear", f"{lin_fp}{inst_suffix}", arg_ids, submod, submod.weight.dtype

    if cls is nn.Embedding:
        if submod.max_norm is not None:
            return "embedding_max_norm", _opaque_node_tag("emb_mn", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), arg_ids, None, submod.weight.dtype
        fp = _hash_tag(
            "emb",
            f"pad={submod.padding_idx}|sg={submod.scale_grad_by_freq}|sp={submod.sparse}|"
            f"w={_tensor_fingerprint(submod.weight, include_layout=True, include_autograd=True)}",
        )
        return "embedding_pure", f"{fp}{inst_suffix}", arg_ids, None, submod.weight.dtype

    if isinstance(submod, nn.modules.batchnorm._BatchNorm):
        return "batchnorm", _opaque_node_tag("bn", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), arg_ids, None, None

    if cls is nn.LayerNorm:
        fp = _hash_tag(
            "ln",
            f"ns={tuple(submod.normalized_shape)}|eps={float(submod.eps).hex()}|"
            f"aff={submod.elementwise_affine}|"
            f"w={_tensor_fingerprint(submod.weight, include_layout=True, include_autograd=True)}|"
            f"b={_tensor_fingerprint(submod.bias, include_layout=True, include_autograd=True)}",
        )
        out_dt = submod.weight.dtype if submod.weight is not None else in_dt
        return "layernorm", f"{fp}{inst_suffix}", arg_ids, None, out_dt

    if hasattr(nn, "RMSNorm") and cls is nn.RMSNorm:
        eps_s = "None" if submod.eps is None else float(submod.eps).hex()
        fp = _hash_tag(
            "rms",
            f"ns={tuple(submod.normalized_shape)}|eps={eps_s}|"
            f"w={_tensor_fingerprint(submod.weight, include_layout=True, include_autograd=True)}",
        )
        out_dt = submod.weight.dtype if submod.weight is not None else in_dt
        return "rmsnorm", f"{fp}{inst_suffix}", arg_ids, None, out_dt

    if cls is nn.Conv2d:
        fp = _hash_tag(
            "conv2d",
            f"s={submod.stride}|p={submod.padding}|rp={getattr(submod, '_reversed_padding_repeated_twice', None)}|"
            f"d={submod.dilation}|g={submod.groups}|pm={submod.padding_mode}|"
            f"w={_tensor_fingerprint(submod.weight, include_layout=True, include_autograd=True)}|"
            f"b={_tensor_fingerprint(submod.bias, include_layout=True, include_autograd=True)}",
        )
        return "conv2d", f"{fp}{inst_suffix}", arg_ids, None, submod.weight.dtype

    if cls is nn.ReLU:
        if submod.inplace:
            return "opaque_inplace_relu", _opaque_node_tag("opq_relu", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), arg_ids, None, None
        return "relu", "", arg_ids, None, in_dt
    if cls is nn.SiLU:
        if submod.inplace:
            return "opaque_inplace_silu", _opaque_node_tag("opq_silu", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), arg_ids, None, None
        return "silu", "", arg_ids, None, in_dt
    if cls is nn.GELU:
        if submod.approximate in ("none", "tanh"):
            return "gelu", _hash_tag("gelu", f"approx={submod.approximate}"), arg_ids, None, in_dt
        return "opaque_gelu_mod", _opaque_node_tag("opq_gelu", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), arg_ids, None, None
    if cls is nn.Sigmoid:
        out_dt = in_dt if (in_dt in _SUPPORTED_FLOAT_DTYPES) else (torch.float32 if in_dt is not None else None)
        return "sigmoid", "", arg_ids, None, out_dt
    if cls is nn.Tanh:
        out_dt = in_dt if (in_dt in _SUPPORTED_FLOAT_DTYPES) else (torch.float32 if in_dt is not None else None)
        return "tanh", "", arg_ids, None, out_dt
    if cls in (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d):
        if submod.inplace:
            return "opaque_inplace_dropout", _opaque_node_tag("opq_drop", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), arg_ids, None, None
        fp = _hash_tag(
            "drop",
            f"cls={cls.__qualname__}|p={float(submod.p).hex()}|tr={submod.training}|inpl=False",
        )
        return "dropout", fp, arg_ids, None, in_dt

    return "opaque_module", _opaque_node_tag("opq_mod", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids), arg_ids, None, None


def _flatten_outputs_with_skeleton(obj: Any, id_map: Mapping[fx.Node, int], out: list[int]) -> str:
    if isinstance(obj, fx.Node):
        out.append(id_map[obj])
        return "N"
    # Require EXACT `tuple` or `list`/`fx.immutable_collections.immutable_list`
    # (blocks `namedtuple` subclasses from colliding with plain tuples!)
    if type(obj) is tuple:
        return "T(" + ",".join(_flatten_outputs_with_skeleton(item, id_map, out) for item in obj) + ")"
    if type(obj) in (list, fx.immutable_collections.immutable_list):
        return "L(" + ",".join(_flatten_outputs_with_skeleton(item, id_map, out) for item in obj) + ")"
    raise ValueError(f"Unsupported non-node FX output element: {type(obj).__name__}")


def _extract_split_sizes(node: fx.Node, out_features: int) -> tuple[str, list[int]] | None:
    """Validate `torch.split(packed, sizes, dim=-1)` (strict int dim) and return `(overload_kind, sizes)`.

    Distinguishes int `split_size` (`sp_i`, `SplitBackward0`) from sequence `sections` (`sp_l`,
    `SplitWithSizesBackward0`).
    """
    bound = _bind_signature(node.args, node.kwargs or {}, _SPLIT_POS_PARAMS, _SPLIT_KWONLY_PARAMS, _SPLIT_DEFAULTS)
    if bound is None or not (type(bound["dim"]) is int and bound["dim"] == -1):
        return None
    sizes_arg = bound["split_size_or_sections"]
    if type(sizes_arg) is int and sizes_arg > 0:
        full, rem = divmod(out_features, sizes_arg)
        return "sp_i", [sizes_arg] * full + ([rem] if rem else [])
    if isinstance(sizes_arg, (tuple, list)) and all(type(s) is int and s > 0 for s in sizes_arg):
        if sum(sizes_arg) == out_features:
            return "sp_l", list(sizes_arg)
    return None


def _all_users_are_valid_getitem(node: fx.Node, num_splits: int) -> bool:
    """True iff every user of `split` is an in-bounds integer `operator.getitem` (positive or negative)."""
    if not node.users or num_splits <= 0:
        return False
    for u in node.users:
        if not (
            u.op == "call_function"
            and u.target is operator.getitem
            and not u.kwargs
            and len(u.args) == 2
            and u.args[0] is node
            and type(u.args[1]) is int
            and -num_splits <= u.args[1] < num_splits
        ):
            return False
    return True


def extract_fx_dag_with_skeleton(
    gm: fx.GraphModule,
    *,
    input_contig: Sequence[bool] | None = None,
    input_dtypes: Sequence[torch.dtype | None] | None = None,
    include_param_sharing: bool = False,
) -> tuple[str, str, str, str]:
    """Serialize a real `torch.fx.GraphModule` into `(nodes, outs_with_skel, contig, out_skeleton)`."""
    id_map: dict[fx.Node, int] = {}
    dtype_env: dict[fx.Node, torch.dtype | None] = {}
    conflicted_nodes: set[fx.Node] = set()
    linear_modules: dict[fx.Node, tuple[int, nn.Linear]] = {}
    split_origin: dict[fx.Node, tuple[int, tuple[str, ...]]] = {}
    packed_slice_registry: dict[int, list[str]] = {}
    attr_storage_groups: dict[int, int] = {}
    attr_obj_ids: dict[int, int] = {}
    mod_inst_ids: dict[int, int] = {}
    param_storage_groups: dict[int, int] = {}
    # Pre-scan storage pointers across ALL `get_attr` nodes AND ALL `call_module` parameters/buffers
    # to detect ANY cross-module tied weights (e.g. `Embedding(max_norm)` sharing weight with `Embedding`)
    # OR `get_attr` buffer aliasing a module parameter (`b = m.weight.detach(); b.add_(1)`)!
    storage_owners: dict[int, set[tuple[str, int]]] = {}
    for n in gm.graph.nodes:
        if n.op == "get_attr":
            try:
                av = _resolve_dotted_attr(gm, str(n.target))
                if isinstance(av, torch.Tensor) and av.device.type != "meta" and av.layout == torch.strided:
                    storage_owners.setdefault(int(av.untyped_storage().data_ptr()), set()).add(("attr", id(av)))
            except AttributeError:
                pass
        elif n.op == "call_module":
            try:
                sm = gm.get_submodule(str(n.target))
                for p in (*sm.parameters(recurse=True), *sm.buffers(recurse=True)):
                    if p.device.type != "meta" and p.layout == torch.strided:
                        storage_owners.setdefault(int(p.untyped_storage().data_ptr()), set()).add(("mod", id(sm)))
            except AttributeError:
                pass
    shared_storage_ptrs: set[int] = {ptr for ptr, owners in storage_owners.items() if len(owners) >= 2}
    global_hooks_active = _has_active_global_hooks()
    emitted: list[list[Any]] = []
    contig_tokens: list[str] = []
    out_ids: list[int] = []
    out_skeleton: str = ""
    ph_idx = 0

    for node in gm.graph.nodes:
        if node.op == "output":
            out_skeleton = _flatten_outputs_with_skeleton(node.args[0], id_map, out_ids)
            continue

        # Fold `torch.split(packed_linear, sizes, dim=-1)` ONLY if ALL users are in-bounds int getitems!
        if (
            node.op == "call_function"
            and node.target is torch.split
            and node.args
            and isinstance(node.args[0], fx.Node)
            and node.args[0] in linear_modules
        ):
            packed_id, lin_mod = linear_modules[node.args[0]]
            actual_out = int(lin_mod.weight.shape[0])
            split_parsed = _extract_split_sizes(node, actual_out)
            if split_parsed is not None:
                sp_kind, sizes = split_parsed
                if _all_users_are_valid_getitem(node, len(sizes)):
                    slice_specs: list[str] = []
                    offset = 0
                    for sz in sizes:
                        w_slice = lin_mod.weight[offset : offset + sz]
                        b_slice = lin_mod.bias[offset : offset + sz] if lin_mod.bias is not None else None
                        slice_fp = _linear_slice_fingerprint(w_slice, b_slice, allow_zero_bias_collapse=True)
                        slice_specs.append(f"{sp_kind}.{offset}.{offset + sz}.{slice_fp}")
                        offset += sz
                    reg = packed_slice_registry.setdefault(packed_id, [])
                    for spec in slice_specs:
                        if spec not in reg:
                            reg.append(spec)
                    split_origin[node] = (packed_id, tuple(slice_specs))
                    continue

        nid = len(emitted)
        id_map[node] = nid
        if node.op == "placeholder":
            is_c = bool(input_contig[ph_idx]) if (input_contig is not None and ph_idx < len(input_contig)) else False
            dt = input_dtypes[ph_idx] if (input_dtypes is not None and ph_idx < len(input_dtypes)) else None
            tm = node.meta.get("tensor_meta")
            tm_dt = tm.dtype if (tm is not None and hasattr(tm, "dtype")) else None
            if dt is not None and tm_dt is not None and dt != tm_dt:
                conflicted_nodes.add(node)
            elif dt is not None:
                dtype_env[node] = dt
            elif tm_dt is not None:
                dtype_env[node] = tm_dt
            ph_idx += 1
            target_str = str(node.target)
            if target_str == node.name and not node.args and _STRICT_IDENT_RE.fullmatch(target_str) and len(target_str) <= 48:
                ph_tag = target_str
            else:
                ph_tag = _hash_tag(
                    "ph",
                    f"target={target_str}|name={node.name}|def={_canonical_fx_tree(node.args, id_map, [0])}",
                )
            emitted.append([nid, "input", ph_tag, []])
            contig_tokens.append(f"{nid}={'1' if is_c else '0'}")
        elif node.op == "call_function":
            op, tag, args = _classify_call_function(
                node, id_map, dtype_env, conflicted_nodes, split_origin, linear_modules, packed_slice_registry
            )
            emitted.append([nid, op, tag, args])
            if op in ("add_zero", "mul_one", "relu", "silu", "gelu", "neg", "transpose", "slice_strided", "split_slice", "sdpa"):
                t_node = next((a for a in node.args if isinstance(a, fx.Node)), None)
                if t_node is not None:
                    dt_t = _node_dtype(t_node, dtype_env, conflicted_nodes)
                    if dt_t is not None:
                        dtype_env[node] = dt_t
            elif op in ("sigmoid", "tanh"):
                if node.args and isinstance(node.args[0], fx.Node):
                    dt_t = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
                    if dt_t is not None:
                        dtype_env[node] = dt_t if dt_t in _SUPPORTED_FLOAT_DTYPES else torch.float32
            elif op in ("add", "sub", "mul", "matmul") and len(node.args) == 2:
                a0, a1 = node.args[0], node.args[1]
                if isinstance(a0, fx.Node) and isinstance(a1, fx.Node):
                    dt0 = _node_dtype(a0, dtype_env, conflicted_nodes)
                    dt1 = _node_dtype(a1, dtype_env, conflicted_nodes)
                    if dt0 is not None and dt0 == dt1:
                        dtype_env[node] = dt0
                elif op in ("add", "mul"):
                    t_nd = a0 if isinstance(a0, fx.Node) else (a1 if isinstance(a1, fx.Node) else None)
                    sc = a1 if isinstance(a0, fx.Node) else a0
                    if t_nd is not None and isinstance(sc, (int, float)) and not isinstance(sc, bool):
                        dt_t = _node_dtype(t_nd, dtype_env, conflicted_nodes)
                        if dt_t is not None:
                            if isinstance(sc, float):
                                dtype_env[node] = dt_t if dt_t in _SUPPORTED_FLOAT_DTYPES else torch.float32
                            elif dt_t is torch.bool:
                                dtype_env[node] = torch.int64
                            else:
                                dtype_env[node] = dt_t
        elif node.op == "call_method":
            op, tag, args = _classify_call_method(node, id_map, dtype_env, conflicted_nodes)
            emitted.append([nid, op, tag, args])
            if op in ("add_zero", "mul_one", "relu", "contiguous", "clone", "clone_contiguous", "view", "transpose"):
                if node.args and isinstance(node.args[0], fx.Node):
                    dt_t = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
                    if dt_t is not None:
                        dtype_env[node] = dt_t
        elif node.op == "call_module":
            op, tag, args, lin_mod, out_dt = _classify_call_module(
                gm,
                node,
                id_map,
                dtype_env,
                conflicted_nodes,
                global_hooks_active=global_hooks_active,
                shared_storage_ptrs=shared_storage_ptrs,
                param_storage_groups=param_storage_groups,
                mod_inst_ids=mod_inst_ids,
                bind_param_inst=include_param_sharing,
            )
            emitted.append([nid, op, tag, args])
            if lin_mod is not None:
                linear_modules[node] = (nid, lin_mod)
            if out_dt is not None:
                dtype_env[node] = out_dt
        else:
            all_deps = _extract_all_node_deps(node, id_map)
            op_name = f"opaque_{_sanitize_ident(node.op)}"
            tag_val = _opaque_node_tag(
                "opq_node",
                node,
                id_map,
                gm=gm,
                attr_storage_groups=attr_storage_groups,
                attr_obj_ids=attr_obj_ids,
                mod_inst_ids=mod_inst_ids,
            )
            emitted.append([nid, op_name, tag_val, all_deps])
            if node.op == "get_attr":
                try:
                    attr_val = _resolve_dotted_attr(gm, str(node.target))
                    if isinstance(attr_val, torch.Tensor):
                        dtype_env[node] = attr_val.dtype
                except AttributeError:
                    pass

    # Upgrade packed Linears while PRESERVING the full producer weight/bias hash + actual weight width!
    for packed_id, slice_specs in packed_slice_registry.items():
        full_fp = str(emitted[packed_id][2])
        lin_mod = next(lm for pid, lm in linear_modules.values() if pid == packed_id)
        emitted[packed_id][1] = "linear_packed"
        emitted[packed_id][2] = f"{full_fp}~{int(lin_mod.weight.shape[0])}~{'+'.join(slice_specs)}"

    node_tokens = [
        f"{nid}:{op}:{tag}:{','.join(str(a) for a in args)}"
        for nid, op, tag, args in emitted
    ]
    # Append root module metadata (root hooks, root state, stale-code check, and PyTree codegen)
    skel_ext = out_skeleton
    root_meta = _root_module_meta_fingerprint(gm)
    if root_meta:
        skel_ext = f"{skel_ext}#{root_meta}"
    outs_with_skel = f"{','.join(str(o) for o in out_ids)}@{skel_ext}"
    return ";".join(node_tokens), outs_with_skel, ",".join(contig_tokens), skel_ext


def extract_fx_dag(
    gm: fx.GraphModule,
    *,
    input_contig: Sequence[bool] | None = None,
    input_dtypes: Sequence[torch.dtype | None] | None = None,
) -> tuple[str, str, str]:
    """Serialize a real `torch.fx.GraphModule` into Lean 4 TCB `(nodes, outs@skel, contig)` strings."""
    nodes_s, outs_with_skel, contig_s, _ = extract_fx_dag_with_skeleton(
        gm, input_contig=input_contig, input_dtypes=input_dtypes, include_param_sharing=False
    )
    return nodes_s, outs_with_skel, contig_s


def build_fx_rewrite_request(
    orig_gm: fx.GraphModule,
    opt_gm: fx.GraphModule,
    *,
    kind: str = "fx_dag",
    input_contig: Sequence[bool] | None = None,
    input_dtypes: Sequence[torch.dtype | None] | None = None,
) -> str:
    if kind not in ("fx_dag", "linpack_dag"):
        raise ValueError(f"Unsupported FX TCB request kind: {kind!r}")
    track_sharing = kind == "fx_dag"
    on, oo, ic, _ = extract_fx_dag_with_skeleton(
        orig_gm, input_contig=input_contig, input_dtypes=input_dtypes, include_param_sharing=track_sharing
    )
    pn, po, _, _ = extract_fx_dag_with_skeleton(
        opt_gm, input_contig=input_contig, input_dtypes=input_dtypes, include_param_sharing=track_sharing
    )
    return f"{kind}|{on}|{oo}|{pn}|{po}|{ic}"


def build_checkpoint_request(
    slots: Sequence[nn.Module],
    spans: Sequence[tuple[int, int]],
    emitted_guards: Sequence[str],
    *,
    pure_block_types: tuple[type[nn.Module], ...] = (),
) -> str:
    """Closed-world exact-class slot classifier for activation checkpointing plans."""
    slot_names: list[str] = []
    for mod in slots:
        cls = type(mod)
        if not _is_pristine_leaf_module(mod) and not (pure_block_types and cls in pure_block_types):
            slot_names.append(f"opaque_{_sanitize_ident(cls.__name__)}")
        elif cls is nn.Linear:
            slot_names.append("linear")
        elif cls is nn.LayerNorm:
            slot_names.append("layernorm")
        elif hasattr(nn, "RMSNorm") and cls is nn.RMSNorm:
            slot_names.append("rmsnorm")
        elif cls is nn.ReLU and not mod.inplace:
            slot_names.append("relu")
        elif isinstance(mod, nn.modules.batchnorm._BatchNorm):
            slot_names.append("batchnorm")
        elif cls is nn.Embedding:
            slot_names.append("embedding_max_norm" if mod.max_norm is not None else "embedding_pure")
        elif cls in (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d):
            slot_names.append("dropout")
        elif pure_block_types and cls in pure_block_types:
            slot_names.append("block")
        else:
            slot_names.append(f"opaque_{_sanitize_ident(cls.__name__)}")
    spans_str = ",".join(f"{int(s)}-{int(e)}" for s, e in spans)
    guards_str = ",".join(_validate_guard(g) for g in emitted_guards)
    return f"replay|{','.join(slot_names)}|{spans_str}|{guards_str}"


def build_epilogue_request(
    split_k: int,
    cta_ops: Sequence[str],
    host_ops: Sequence[str],
    orig_ops: Sequence[str],
    *,
    c_is_fp32: bool,
) -> str:
    return (
        f"epilogue|{int(split_k)}|"
        f"{','.join(_validate_ident(o, field='epilogue_op') for o in cta_ops)}|"
        f"{','.join(_validate_ident(o, field='epilogue_op') for o in host_ops)}|"
        f"{','.join(_validate_ident(o, field='epilogue_op') for o in orig_ops)}|"
        f"{1 if c_is_fp32 else 0}"
    )


def build_matrix_chain_request(
    dims: Sequence[int],
    orig_rpn: Sequence[str | int],
    opt_rpn: Sequence[str | int],
) -> str:
    """Build a Lean 4 TCB `matrix_chain` verification request."""
    dims_s = ",".join(str(int(d)) for d in dims)
    orig_s = ",".join(_validate_ident(str(t), field="rpn_token") if str(t) != "*" else "*" for t in orig_rpn)
    opt_s = ",".join(_validate_ident(str(t), field="rpn_token") if str(t) != "*" else "*" for t in opt_rpn)
    return f"matrix_chain|{dims_s}|{orig_s}|{opt_s}"


def build_revolve_window_request(
    horizon: int,
    budget: int,
    checkpoints: Sequence[int],
    step_op: str,
    emitted_guards: Sequence[str],
) -> str:
    """Build a Lean 4 TCB `revolve_window` verification request for recurrent checkpointing."""
    ckpts_s = ",".join(str(int(c)) for c in checkpoints)
    guards_s = ",".join(_validate_guard(g) for g in emitted_guards)
    return f"revolve_window|{int(horizon)}|{int(budget)}|{ckpts_s}|{_validate_ident(step_op, field='step_op')}|{guards_s}"
