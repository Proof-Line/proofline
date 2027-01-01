"""Thin PyTorch FX graph translator emitting `ClosedWorldDag` via `core_ir.py`.

Preserves 100% of the zero-drop, dtype-strict, signature-strict extraction rules
while adding explicit closed-world scope entry points (`extract_closed_world_fx`,
`build_closed_world_rewrite_request`) that surface structured `OutOfScopeReason`
diagnostics whenever a graph leaves Lean 4's closed-world operator subset.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch import nn

from proofline.tcb.core_ir import (
    STRICT_IDENT_RE,
    ClosedWorldDag,
    ClosedWorldNode,
    ExtractionOutcome,
    OutOfScopeReason,
    audit_closed_world_dag,
    build_checkpoint_wire,
    build_epilogue_request,
    build_fx_dag_wire,
    build_matrix_chain_request,
    build_revolve_window_request,
    hash_tag,
    sanitize_ident,
    serialize_closed_world_dag,
)
from proofline.tcb.fx_fingerprint import (
    _bind_signature,
    _canonical_atom,
    _canonical_fx_tree,
    _contains_meta_tensor,
    _has_active_global_hooks,
    _inspect_root_module_meta,
    _is_pristine_leaf_module,
    _linear_slice_fingerprint,
    _module_has_meta_tensor,
    _opaque_node_tag,
    _resolve_dotted_attr,
    _tensor_fingerprint,
)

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
    """Match ONLY rank-independent `[..., a:b]` last-dim column slicing (step None or int 1)."""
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


def _node_meta_has_meta_device(node: fx.Node) -> bool:
    for key in ("tensor_meta", "val"):
        val = node.meta.get(key)
        if val is None:
            continue
        dev = getattr(val, "device", None)
        if isinstance(dev, torch.device) and dev.type == "meta":
            return True
        if isinstance(val, torch.Tensor) and val.device.type == "meta":
            return True
    return False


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
                    return "add", hash_tag("add_s", f"{side}={_canonical_atom(other)}"), t_args
                atom_other = _canonical_atom(other)
                if atom_other is not None and isinstance(other, (int, float)) and not isinstance(other, bool):
                    side = "rhs" if is_lhs_tensor else "lhs"
                    return "add", hash_tag("add_s", f"{side}={atom_other}"), t_args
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
                return "add", hash_tag("add_s", f"{side}={_canonical_atom(other)}"), t_args
            atom_other = _canonical_atom(other)
            if (
                isinstance(src_node, fx.Node)
                and atom_other is not None
                and isinstance(other, (int, float))
                and not isinstance(other, bool)
            ):
                side = "rhs" if is_lhs_tensor else "lhs"
                return "add", hash_tag("add_s", f"{side}={atom_other}"), t_args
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
                    return "mul", hash_tag("mul_s", f"{side}={_canonical_atom(other)}"), t_args
                atom_other = _canonical_atom(other)
                if atom_other is not None and isinstance(other, (int, float)) and not isinstance(other, bool):
                    side = "rhs" if is_lhs_tensor else "lhs"
                    return "mul", hash_tag("mul_s", f"{side}={atom_other}"), t_args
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
                return "mul", hash_tag("mul_s", f"{side}={_canonical_atom(other)}"), t_args
            atom_other = _canonical_atom(other)
            if (
                isinstance(src_node, fx.Node)
                and atom_other is not None
                and isinstance(other, (int, float))
                and not isinstance(other, bool)
            ):
                side = "rhs" if is_lhs_tensor else "lhs"
                return "mul", hash_tag("mul_s", f"{side}={atom_other}"), t_args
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
        if (
            len(node.args) == 2
            and len(t_args) == 2
            and not (set(kw.keys()) - {"alpha"})
            and _alpha_is_unit_safe(alpha)
        ):
            return "sub", "", t_args
        return "opaque_sub", _opaque_node_tag("opq_sub", node, id_map), all_deps

    if fn is operator.neg:
        if len(node.args) == 1 and len(t_args) == 1 and not kw and isinstance(node.args[0], fx.Node):
            if _node_dtype(node.args[0], dtype_env, conflicted_nodes) is not None:
                return "neg", "", t_args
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
            return "gelu", hash_tag("gelu", f"approx={approx}"), [id_map[inp]]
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
        return "sdpa", hash_tag("sdpa", "|".join(extra_parts)), sdpa_args

    if fn is torch.transpose and len(node.args) == 3 and len(t_args) == 1 and not kw:
        d0, d1 = node.args[1], node.args[2]
        if type(d0) is int and type(d1) is int:
            return "transpose", hash_tag("tr", f"{d0},{d1}"), t_args
        return "opaque_transpose", _opaque_node_tag("opq_tr", node, id_map), all_deps

    if fn is operator.getitem and len(node.args) == 2 and not kw:
        src = node.args[0]
        key = node.args[1]
        if isinstance(src, fx.Node) and src in split_origin and type(key) is int:
            packed_id, slice_specs = split_origin[src]
            norm_idx = key if key >= 0 else len(slice_specs) + key
            if 0 <= norm_idx < len(slice_specs):
                return "split_slice", slice_specs[norm_idx], [packed_id]
            return "opaque_getitem_oob", _opaque_node_tag("opq_gi", node, id_map), all_deps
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
        if isinstance(src, fx.Node) and src in id_map and _is_basic_view_index(key):
            canon_key = _canonical_atom(key)
            if canon_key is not None:
                return "slice_strided", hash_tag("sl", canon_key), [id_map[src]]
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
        return "view", hash_tag("view", ",".join(str(d) for d in shape)), [id_map[node.args[0]]]

    if meth == "stride":
        if kw or len(t_args) != 1 or not isinstance(node.args[0], fx.Node):
            return "opaque_stride", _opaque_node_tag("opq_str", node, id_map), all_deps
        if len(node.args) == 1:
            return "stride_read", "all", [id_map[node.args[0]]]
        if len(node.args) == 2 and type(node.args[1]) is int:
            return "stride_read", hash_tag("dim", str(node.args[1])), [id_map[node.args[0]]]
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
            return "transpose", hash_tag("tr", f"{d0},{d1}"), t_args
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
                return "add", hash_tag("add_s", f"rhs={_canonical_atom(other)}"), t_args
        return "opaque_method_add", _opaque_node_tag("opq_madd", node, id_map), all_deps

    if meth == "mul" and len(node.args) == 2 and len(t_args) == 1 and not kw and isinstance(node.args[0], fx.Node):
        other = node.args[1]
        if _is_literal_number(other, 1.0):
            if _identity_preserves_dtype(node.args[0], node, other, dtype_env, conflicted_nodes):
                return "mul_one", "", t_args
            return "mul", hash_tag("mul_s", f"rhs={_canonical_atom(other)}"), t_args
        return "opaque_method_mul", _opaque_node_tag("opq_mmul", node, id_map), all_deps

    return "opaque_method", _opaque_node_tag("opq_meth", node, id_map), all_deps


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
        return (
            "opaque_module_args",
            _opaque_node_tag("opq_mod", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
            all_deps,
            None,
            None,
        )
    submod = gm.get_submodule(str(node.target))

    if global_hooks_active or not _is_pristine_leaf_module(submod):
        return (
            "opaque_hooked_module",
            _opaque_node_tag("opq_hkmod", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
            all_deps,
            None,
            None,
        )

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
        return "opaque_tied_param_mod", hash_tag("tied", f"g={tied_gids}|{base_tag}"), all_deps, None, None

    in_dt = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
    cls = type(submod)
    arg_ids = [id_map[node.args[0]]]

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
            return (
                "opaque_linear_corrupt",
                _opaque_node_tag("opq_linc", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
                arg_ids,
                None,
                None,
            )
        lin_fp = _linear_slice_fingerprint(
            submod.weight, submod.bias, allow_zero_bias_collapse=not bind_param_inst
        )
        return "linear", f"{lin_fp}{inst_suffix}", arg_ids, submod, submod.weight.dtype

    if cls is nn.Embedding:
        if submod.max_norm is not None:
            return (
                "embedding_max_norm",
                _opaque_node_tag("emb_mn", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
                arg_ids,
                None,
                submod.weight.dtype,
            )
        fp = hash_tag(
            "emb",
            f"pad={submod.padding_idx}|sg={submod.scale_grad_by_freq}|sp={submod.sparse}|"
            f"w={_tensor_fingerprint(submod.weight, include_layout=True, include_autograd=True)}",
        )
        return "embedding_pure", f"{fp}{inst_suffix}", arg_ids, None, submod.weight.dtype

    if isinstance(submod, nn.modules.batchnorm._BatchNorm):
        return (
            "batchnorm",
            _opaque_node_tag("bn", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
            arg_ids,
            None,
            None,
        )

    if cls is nn.LayerNorm:
        fp = hash_tag(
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
        fp = hash_tag(
            "rms",
            f"ns={tuple(submod.normalized_shape)}|eps={eps_s}|"
            f"w={_tensor_fingerprint(submod.weight, include_layout=True, include_autograd=True)}",
        )
        out_dt = submod.weight.dtype if submod.weight is not None else in_dt
        return "rmsnorm", f"{fp}{inst_suffix}", arg_ids, None, out_dt

    if cls is nn.Conv2d:
        fp = hash_tag(
            "conv2d",
            f"s={submod.stride}|p={submod.padding}|rp={getattr(submod, '_reversed_padding_repeated_twice', None)}|"
            f"d={submod.dilation}|g={submod.groups}|pm={submod.padding_mode}|"
            f"w={_tensor_fingerprint(submod.weight, include_layout=True, include_autograd=True)}|"
            f"b={_tensor_fingerprint(submod.bias, include_layout=True, include_autograd=True)}",
        )
        return "conv2d", f"{fp}{inst_suffix}", arg_ids, None, submod.weight.dtype

    if cls is nn.ReLU:
        if submod.inplace:
            return (
                "opaque_inplace_relu",
                _opaque_node_tag("opq_relu", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
                arg_ids,
                None,
                None,
            )
        return "relu", "", arg_ids, None, in_dt
    if cls is nn.SiLU:
        if submod.inplace:
            return (
                "opaque_inplace_silu",
                _opaque_node_tag("opq_silu", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
                arg_ids,
                None,
                None,
            )
        return "silu", "", arg_ids, None, in_dt
    if cls is nn.GELU:
        if submod.approximate in ("none", "tanh"):
            return "gelu", hash_tag("gelu", f"approx={submod.approximate}"), arg_ids, None, in_dt
        return (
            "opaque_gelu_mod",
            _opaque_node_tag("opq_gelu", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
            arg_ids,
            None,
            None,
        )
    if cls is nn.Sigmoid:
        out_dt = in_dt if (in_dt in _SUPPORTED_FLOAT_DTYPES) else (torch.float32 if in_dt is not None else None)
        return "sigmoid", "", arg_ids, None, out_dt
    if cls is nn.Tanh:
        out_dt = in_dt if (in_dt in _SUPPORTED_FLOAT_DTYPES) else (torch.float32 if in_dt is not None else None)
        return "tanh", "", arg_ids, None, out_dt
    if cls in (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d):
        if submod.inplace:
            return (
                "opaque_inplace_dropout",
                _opaque_node_tag("opq_drop", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
                arg_ids,
                None,
                None,
            )
        fp = hash_tag(
            "drop",
            f"cls={cls.__qualname__}|p={float(submod.p).hex()}|tr={submod.training}|inpl=False",
        )
        return "dropout", fp, arg_ids, None, in_dt

    return (
        "opaque_module",
        _opaque_node_tag("opq_mod", node, id_map, gm=gm, mod_inst_ids=mod_inst_ids),
        arg_ids,
        None,
        None,
    )


def _flatten_outputs_with_skeleton(obj: Any, id_map: Mapping[fx.Node, int], out: list[int]) -> str:
    if isinstance(obj, fx.Node):
        out.append(id_map[obj])
        return "N"
    if type(obj) is tuple:
        return "T(" + ",".join(_flatten_outputs_with_skeleton(item, id_map, out) for item in obj) + ")"
    if type(obj) in (list, fx.immutable_collections.immutable_list):
        return "L(" + ",".join(_flatten_outputs_with_skeleton(item, id_map, out) for item in obj) + ")"
    raise ValueError(f"Unsupported non-node FX output element: {type(obj).__name__}")


def _extract_split_sizes(node: fx.Node, out_features: int) -> tuple[str, list[int]] | None:
    """Validate `torch.split(packed, sizes, dim=-1)` (strict int dim) and return `(overload_kind, sizes)`."""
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


def extract_fx_ir(
    gm: fx.GraphModule,
    *,
    input_contig: Sequence[bool] | None = None,
    input_dtypes: Sequence[torch.dtype | None] | None = None,
    include_param_sharing: bool = False,
) -> ClosedWorldDag:
    """Translate a real `torch.fx.GraphModule` into a canonical `ClosedWorldDag`."""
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
    # Each entry: [nid, op, tag, args_list, scope_flags_list]
    emitted: list[list[Any]] = []
    contig_pairs: list[tuple[int, bool]] = []
    out_ids: list[int] = []
    out_skeleton: str = ""
    ph_idx = 0

    for node in gm.graph.nodes:
        if node.op == "output":
            out_skeleton = _flatten_outputs_with_skeleton(node.args[0], id_map, out_ids)
            continue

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
        node_flags: list[str] = []
        if _node_meta_has_meta_device(node) or _contains_meta_tensor(node.args) or _contains_meta_tensor(node.kwargs):
            node_flags.append("meta_tensor")

        if node.op == "placeholder":
            is_c = bool(input_contig[ph_idx]) if (input_contig is not None and ph_idx < len(input_contig)) else False
            dt = input_dtypes[ph_idx] if (input_dtypes is not None and ph_idx < len(input_dtypes)) else None
            tm = node.meta.get("tensor_meta")
            tm_dt = tm.dtype if (tm is not None and hasattr(tm, "dtype")) else None
            if dt is not None and tm_dt is not None and dt != tm_dt:
                conflicted_nodes.add(node)
                node_flags.append("tensor_meta_dtype_conflict")
            elif dt is not None:
                dtype_env[node] = dt
            elif tm_dt is not None:
                dtype_env[node] = tm_dt
            ph_idx += 1
            target_str = str(node.target)
            if target_str == node.name and not node.args and STRICT_IDENT_RE.fullmatch(target_str) and len(target_str) <= 48:
                ph_tag = target_str
            else:
                ph_tag = hash_tag(
                    "ph",
                    f"target={target_str}|name={node.name}|def={_canonical_fx_tree(node.args, id_map, [0])}",
                )
            emitted.append([nid, "input", ph_tag, [], node_flags])
            contig_pairs.append((nid, is_c))
        elif node.op == "call_function":
            op, tag, args = _classify_call_function(
                node, id_map, dtype_env, conflicted_nodes, split_origin, linear_modules, packed_slice_registry
            )
            emitted.append([nid, op, tag, args, node_flags])
            if op in (
                "add_zero",
                "mul_one",
                "relu",
                "silu",
                "gelu",
                "neg",
                "transpose",
                "slice_strided",
                "split_slice",
                "sdpa",
            ):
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
            emitted.append([nid, op, tag, args, node_flags])
            if op in ("add_zero", "mul_one", "relu", "contiguous", "clone", "clone_contiguous", "view", "transpose"):
                if node.args and isinstance(node.args[0], fx.Node):
                    dt_t = _node_dtype(node.args[0], dtype_env, conflicted_nodes)
                    if dt_t is not None:
                        dtype_env[node] = dt_t
        elif node.op == "call_module":
            submod = gm.get_submodule(str(node.target))
            if _module_has_meta_tensor(submod) and "meta_tensor" not in node_flags:
                node_flags.append("meta_tensor")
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
            emitted.append([nid, op, tag, args, node_flags])
            if lin_mod is not None:
                linear_modules[node] = (nid, lin_mod)
            if out_dt is not None:
                dtype_env[node] = out_dt
        else:
            all_deps = _extract_all_node_deps(node, id_map)
            op_name = f"opaque_{sanitize_ident(node.op)}"
            tag_val = _opaque_node_tag(
                "opq_node",
                node,
                id_map,
                gm=gm,
                attr_storage_groups=attr_storage_groups,
                attr_obj_ids=attr_obj_ids,
                mod_inst_ids=mod_inst_ids,
            )
            emitted.append([nid, op_name, tag_val, all_deps, node_flags])
            if node.op == "get_attr":
                try:
                    attr_val = _resolve_dotted_attr(gm, str(node.target))
                    if isinstance(attr_val, torch.Tensor):
                        dtype_env[node] = attr_val.dtype
                except AttributeError:
                    pass

    for packed_id, slice_specs in packed_slice_registry.items():
        full_fp = str(emitted[packed_id][2])
        lin_mod = next(lm for pid, lm in linear_modules.values() if pid == packed_id)
        emitted[packed_id][1] = "linear_packed"
        emitted[packed_id][2] = f"{full_fp}~{int(lin_mod.weight.shape[0])}~{'+'.join(slice_specs)}"

    root_meta_tag, root_issues_tuple = _inspect_root_module_meta(gm)
    root_issues = list(root_issues_tuple)
    if global_hooks_active:
        root_issues.append("global_hooks_active")

    cw_nodes = tuple(
        ClosedWorldNode(
            id=int(nid),
            op=str(op),
            tag=str(tag),
            args=tuple(int(a) for a in args),
            scope_flags=tuple(flags),
        )
        for nid, op, tag, args, flags in emitted
    )
    return ClosedWorldDag(
        nodes=cw_nodes,
        outputs=tuple(out_ids),
        skeleton=out_skeleton,
        input_contig=tuple(contig_pairs),
        root_meta_tag=root_meta_tag,
        root_meta_issues=tuple(root_issues),
    )


def extract_closed_world_fx(
    gm: fx.GraphModule,
    *,
    input_contig: Sequence[bool] | None = None,
    input_dtypes: Sequence[torch.dtype | None] | None = None,
    include_param_sharing: bool = False,
) -> ExtractionOutcome:
    """Extract an FX `GraphModule` and audit whether it lies cleanly inside Lean 4 closed-world scope.

    Returns `in_scope=True` with canonical `ClosedWorldDag` iff every node and root
    metadata field is strictly inside `CLOSED_WORLD_OPS` with zero taint markers;
    otherwise returns `in_scope=False` with explicit `out_of_scope_reasons`.
    """
    try:
        dag = extract_fx_ir(
            gm,
            input_contig=input_contig,
            input_dtypes=input_dtypes,
            include_param_sharing=include_param_sharing,
        )
    except ValueError as exc:
        return ExtractionOutcome(
            in_scope=False,
            dag=None,
            out_of_scope_reasons=(OutOfScopeReason(node_id=None, op="output", reason=str(exc)),),
        )
    reasons = audit_closed_world_dag(dag)
    return ExtractionOutcome(
        in_scope=len(reasons) == 0,
        dag=dag,
        out_of_scope_reasons=reasons,
    )


def build_closed_world_rewrite_request(
    orig_gm: fx.GraphModule,
    opt_gm: fx.GraphModule,
    *,
    kind: str = "fx_dag",
    input_contig: Sequence[bool] | None = None,
    input_dtypes: Sequence[torch.dtype | None] | None = None,
) -> tuple[str | None, tuple[OutOfScopeReason, ...]]:
    """Build a Lean 4 TCB request iff BOTH graphs lie strictly inside the closed world.

    Returns `(request_str, ())` when both graphs are in scope, or `(None, reasons)`
    when either graph falls outside closed-world scope.
    """
    if kind not in ("fx_dag", "linpack_dag"):
        raise ValueError(f"Unsupported FX TCB request kind: {kind!r}")
    track_sharing = kind == "fx_dag"
    orig_out = extract_closed_world_fx(
        orig_gm,
        input_contig=input_contig,
        input_dtypes=input_dtypes,
        include_param_sharing=track_sharing,
    )
    opt_out = extract_closed_world_fx(
        opt_gm,
        input_contig=input_contig,
        input_dtypes=input_dtypes,
        include_param_sharing=track_sharing,
    )
    reasons: list[OutOfScopeReason] = []
    if not orig_out.in_scope or orig_out.dag is None:
        for r in orig_out.out_of_scope_reasons:
            reasons.append(OutOfScopeReason(r.node_id, r.op, f"orig: {r.reason}"))
    if not opt_out.in_scope or opt_out.dag is None:
        for r in opt_out.out_of_scope_reasons:
            reasons.append(OutOfScopeReason(r.node_id, r.op, f"opt: {r.reason}"))
    if reasons or orig_out.dag is None or opt_out.dag is None:
        return None, tuple(reasons)
    return build_fx_dag_wire(orig_out.dag, opt_out.dag, kind=kind), ()


def extract_fx_dag_with_skeleton(
    gm: fx.GraphModule,
    *,
    input_contig: Sequence[bool] | None = None,
    input_dtypes: Sequence[torch.dtype | None] | None = None,
    include_param_sharing: bool = False,
) -> tuple[str, str, str, str]:
    """Serialize a real `torch.fx.GraphModule` into `(nodes, outs_with_skel, contig, out_skeleton)`."""
    dag = extract_fx_ir(
        gm,
        input_contig=input_contig,
        input_dtypes=input_dtypes,
        include_param_sharing=include_param_sharing,
    )
    return serialize_closed_world_dag(dag)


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
    orig_dag = extract_fx_ir(
        orig_gm,
        input_contig=input_contig,
        input_dtypes=input_dtypes,
        include_param_sharing=track_sharing,
    )
    opt_dag = extract_fx_ir(
        opt_gm,
        input_contig=input_contig,
        input_dtypes=input_dtypes,
        include_param_sharing=track_sharing,
    )
    return build_fx_dag_wire(orig_dag, opt_dag, kind=kind)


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
            slot_names.append(f"opaque_{sanitize_ident(cls.__name__)}")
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
            slot_names.append(f"opaque_{sanitize_ident(cls.__name__)}")
    return build_checkpoint_wire(slot_names, spans, emitted_guards)


__all__ = [
    "build_checkpoint_request",
    "build_closed_world_rewrite_request",
    "build_epilogue_request",
    "build_fx_rewrite_request",
    "build_matrix_chain_request",
    "build_revolve_window_request",
    "extract_closed_world_fx",
    "extract_fx_dag",
    "extract_fx_dag_with_skeleton",
    "extract_fx_ir",
]
