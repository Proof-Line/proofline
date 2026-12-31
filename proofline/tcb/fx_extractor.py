"""Ultra-thin (<300 LOC) closed-world frontend extractors for Proofline's Lean 4 TCB.

Design invariants at the untrusted-to-TCB boundary:
  - Every unrecognized PyTorch function, method, inplace op (`*_`), or `nn.Module`
    subclass maps conservatively to `opaque_*` (impure, non-contiguous, observes
    layout & storage identity -> Lean 4 TCB deterministically REJECTS rewrites).
  - Unspecified placeholder contiguity defaults to `False` (conservative).
  - Wire delimiters (`|`, `;`, `:`, `,`, `\\n`, `\\r`) are sanitized so module or
    node names can never smuggle protocol fields.
  - Understands Proofline's real `fx_rewrites._pack` pattern (`linear_packed` ->
    `torch.split` -> `operator.getitem` -> optional `.clone(memory_format=contiguous)`).
"""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch import nn

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_.+-]")


def _sanitize_tag(raw: str) -> str:
    return _SAFE_TAG_RE.sub("_", str(raw))[:64]


def _is_literal_number(val: Any, target: float) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == target


def _extract_tensor_args(node: fx.Node, id_map: Mapping[fx.Node, int]) -> list[int]:
    out: list[int] = []
    for a in node.args:
        if isinstance(a, fx.Node) and a in id_map:
            out.append(id_map[a])
    return out


def _classify_call_function(
    node: fx.Node,
    id_map: Mapping[fx.Node, int],
    split_origin: Mapping[fx.Node, tuple[int, tuple[str, ...]]],
) -> tuple[str, str, list[int]]:
    fn = node.target
    kw = node.kwargs or {}
    t_args = _extract_tensor_args(node, id_map)
    if kw.get("out") is not None or kw.get("inplace", False):
        return "opaque_inplace_or_out", _sanitize_tag(getattr(fn, "__name__", str(fn))), t_args

    if fn in (operator.add, torch.add):
        if len(node.args) == 2 and len(t_args) == 1:
            other = node.args[1] if isinstance(node.args[0], fx.Node) else node.args[0]
            if _is_literal_number(other, 0.0) and not kw:
                return "add_zero", "", t_args
        if len(t_args) == 2 and not kw:
            return "add", "", t_args
        return "opaque_add", "", t_args

    if fn in (operator.mul, torch.mul):
        if len(node.args) == 2 and len(t_args) == 1:
            other = node.args[1] if isinstance(node.args[0], fx.Node) else node.args[0]
            if _is_literal_number(other, 1.0) and not kw:
                return "mul_one", "", t_args
        if len(t_args) == 2 and not kw:
            return "mul", "", t_args
        return "opaque_mul", "", t_args

    if fn in (operator.sub, torch.sub) and len(t_args) == 2 and not kw:
        return "sub", "", t_args
    if fn in (operator.neg, torch.neg) and len(t_args) == 1 and not kw:
        return "neg", "", t_args
    if fn in (torch.relu, F.relu) and len(t_args) == 1:
        return "relu", "", t_args
    if fn is F.silu and len(t_args) == 1:
        return "silu", "", t_args
    if fn is F.gelu and len(t_args) == 1:
        return "gelu", "", t_args
    if fn in (torch.sigmoid, F.sigmoid) and len(t_args) == 1:
        return "sigmoid", "", t_args
    if fn in (torch.tanh, F.tanh) and len(t_args) == 1:
        return "tanh", "", t_args
    if fn in (torch.matmul, operator.matmul) and len(t_args) == 2 and not kw:
        return "matmul", "", t_args
    if fn is F.scaled_dot_product_attention and len(t_args) >= 3:
        return "sdpa", "", t_args[:3]
    if fn is torch.transpose and len(t_args) == 1:
        return "transpose", "", t_args

    if fn is operator.getitem:
        src = node.args[0] if node.args else None
        if isinstance(src, fx.Node) and src in split_origin and len(node.args) == 2 and isinstance(node.args[1], int):
            packed_id, tags = split_origin[src]
            idx = node.args[1]
            if 0 <= idx < len(tags):
                return "split_slice", _sanitize_tag(tags[idx]), [packed_id]
        branch_tag = node.meta.get("proofline_split_tag")
        if isinstance(branch_tag, str) and branch_tag and len(t_args) == 1:
            return "split_slice", _sanitize_tag(branch_tag), t_args
        if len(t_args) == 1:
            return "slice_strided", "", t_args

    return "opaque_fn", _sanitize_tag(getattr(fn, "__name__", str(fn))), t_args


def _classify_call_method(node: fx.Node, id_map: Mapping[fx.Node, int]) -> tuple[str, str, list[int]]:
    meth = str(node.target)
    kw = node.kwargs or {}
    t_args = _extract_tensor_args(node, id_map)
    if meth.endswith("_") or kw.get("out") is not None or kw.get("inplace", False):
        return "opaque_inplace_method", _sanitize_tag(meth), t_args
    if meth == "view" and len(t_args) == 1:
        return "view", "", t_args
    if meth == "stride" and len(t_args) == 1:
        return "stride_read", "", t_args
    if meth == "data_ptr" and len(t_args) == 1:
        return "data_ptr", "", t_args
    if meth == "contiguous" and len(t_args) == 1 and not kw:
        return "contiguous", "", t_args
    if meth == "clone" and len(t_args) == 1:
        mf = kw.get("memory_format")
        if not kw or mf is torch.preserve_format:
            return "clone", "", t_args
        if mf is torch.contiguous_format and len(kw) == 1:
            return "clone_contiguous", "", t_args
        return "opaque_clone", "", t_args
    if meth in ("transpose", "t") and len(t_args) == 1:
        return "transpose", "", t_args
    if meth == "relu" and len(t_args) == 1:
        return "relu", "", t_args
    if meth == "add" and len(node.args) == 2 and len(t_args) == 1 and _is_literal_number(node.args[1], 0.0) and not kw:
        return "add_zero", "", t_args
    if meth == "mul" and len(node.args) == 2 and len(t_args) == 1 and _is_literal_number(node.args[1], 1.0) and not kw:
        return "mul_one", "", t_args
    return "opaque_method", _sanitize_tag(meth), t_args


def _classify_call_module(
    gm: fx.GraphModule, node: fx.Node, id_map: Mapping[fx.Node, int]
) -> tuple[str, str, list[int], tuple[str, ...] | None]:
    t_args = _extract_tensor_args(node, id_map)
    submod = gm.get_submodule(str(node.target))
    tag = _sanitize_tag(str(node.target))

    if isinstance(submod, nn.Linear):
        packed_tags = getattr(submod, "_proofline_packed_tags", None)
        if packed_tags:
            clean_tags = tuple(_sanitize_tag(t) for t in packed_tags)
            return "linear_packed", "+".join(clean_tags), t_args, clean_tags
        logical_tag = getattr(submod, "_proofline_weight_tag", tag)
        return "linear", _sanitize_tag(str(logical_tag)), t_args, None

    if isinstance(submod, nn.Embedding):
        op = "embedding_max_norm" if submod.max_norm is not None else "embedding_pure"
        return op, tag, t_args, None
    if isinstance(submod, nn.modules.batchnorm._BatchNorm):
        return "batchnorm", tag, t_args, None
    if isinstance(submod, nn.LayerNorm):
        return "layernorm", tag, t_args, None
    if hasattr(nn, "RMSNorm") and isinstance(submod, nn.RMSNorm):
        return "rmsnorm", tag, t_args, None
    if isinstance(submod, nn.Conv2d):
        return "conv2d", tag, t_args, None
    if isinstance(submod, nn.ReLU):
        return ("opaque_inplace_relu" if submod.inplace else "relu"), (tag if submod.inplace else ""), t_args, None
    if isinstance(submod, nn.SiLU):
        return ("opaque_inplace_silu" if submod.inplace else "silu"), (tag if submod.inplace else ""), t_args, None
    if isinstance(submod, nn.GELU):
        return "gelu", "", t_args, None
    if isinstance(submod, nn.Sigmoid):
        return "sigmoid", "", t_args, None
    if isinstance(submod, nn.Tanh):
        return "tanh", "", t_args, None

    return "opaque_module", _sanitize_tag(type(submod).__name__), t_args, None


def _flatten_outputs(obj: Any, id_map: Mapping[fx.Node, int], out: list[int]) -> None:
    if isinstance(obj, fx.Node):
        out.append(id_map[obj])
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _flatten_outputs(item, id_map, out)
    else:
        raise ValueError(f"Unsupported non-node FX output element: {type(obj).__name__}")


def extract_fx_dag(
    gm: fx.GraphModule,
    *,
    input_contig: Sequence[bool] | None = None,
) -> tuple[str, str, str]:
    """Serialize a real `torch.fx.GraphModule` into Lean 4 TCB `(nodes, outs, contig)` strings."""
    id_map: dict[fx.Node, int] = {}
    packed_meta: dict[fx.Node, tuple[int, tuple[str, ...]]] = {}
    split_origin: dict[fx.Node, tuple[int, tuple[str, ...]]] = {}
    node_tokens: list[str] = []
    contig_tokens: list[str] = []
    out_ids: list[int] = []
    ph_idx = 0

    for node in gm.graph.nodes:
        if node.op == "output":
            _flatten_outputs(node.args[0], id_map, out_ids)
            continue
        # Fold `torch.split(linear_packed, sizes, dim=-1)` tuple node into `split_origin`
        # so downstream `operator.getitem(split, i)` maps directly to `split_slice`.
        if (
            node.op == "call_function"
            and node.target is torch.split
            and node.args
            and isinstance(node.args[0], fx.Node)
            and node.args[0] in packed_meta
        ):
            split_origin[node] = packed_meta[node.args[0]]
            continue

        nid = len(node_tokens)
        id_map[node] = nid
        if node.op == "placeholder":
            is_c = bool(input_contig[ph_idx]) if (input_contig is not None and ph_idx < len(input_contig)) else False
            ph_idx += 1
            node_tokens.append(f"{nid}:input:{_sanitize_tag(node.name)}:")
            contig_tokens.append(f"{nid}={'1' if is_c else '0'}")
        elif node.op == "call_function":
            op, tag, args = _classify_call_function(node, id_map, split_origin)
            node_tokens.append(f"{nid}:{op}:{tag}:{','.join(str(a) for a in args)}")
        elif node.op == "call_method":
            op, tag, args = _classify_call_method(node, id_map)
            node_tokens.append(f"{nid}:{op}:{tag}:{','.join(str(a) for a in args)}")
        elif node.op == "call_module":
            op, tag, args, ptags = _classify_call_module(gm, node, id_map)
            node_tokens.append(f"{nid}:{op}:{tag}:{','.join(str(a) for a in args)}")
            if ptags is not None:
                packed_meta[node] = (nid, ptags)
        else:
            t_args = _extract_tensor_args(node, id_map)
            node_tokens.append(
                f"{nid}:opaque_{_sanitize_tag(node.op)}:{_sanitize_tag(node.name)}:{','.join(str(a) for a in t_args)}"
            )

    return ";".join(node_tokens), ",".join(str(o) for o in out_ids), ",".join(contig_tokens)


def build_fx_rewrite_request(
    orig_gm: fx.GraphModule,
    opt_gm: fx.GraphModule,
    *,
    kind: str = "fx_dag",
    input_contig: Sequence[bool] | None = None,
) -> str:
    on, oo, ic = extract_fx_dag(orig_gm, input_contig=input_contig)
    pn, po, _ = extract_fx_dag(opt_gm, input_contig=input_contig)
    return f"{kind}|{on}|{oo}|{pn}|{po}|{ic}"


def build_checkpoint_request(
    slots: Sequence[nn.Module],
    spans: Sequence[tuple[int, int]],
    emitted_guards: Sequence[str],
    *,
    pure_block_types: tuple[type[nn.Module], ...] = (),
) -> str:
    """Closed-world slot classifier for activation checkpointing plans."""
    slot_names: list[str] = []
    for mod in slots:
        if isinstance(mod, nn.Linear):
            slot_names.append("linear")
        elif isinstance(mod, nn.LayerNorm):
            slot_names.append("layernorm")
        elif isinstance(mod, nn.ReLU) and not mod.inplace:
            slot_names.append("relu")
        elif isinstance(mod, nn.modules.batchnorm._BatchNorm):
            slot_names.append("batchnorm")
        elif isinstance(mod, nn.Embedding):
            slot_names.append("embedding_max_norm" if mod.max_norm is not None else "embedding_pure")
        elif pure_block_types and type(mod) in pure_block_types:
            slot_names.append("block")
        else:
            slot_names.append(f"opaque_{_sanitize_tag(type(mod).__name__)}")
    spans_str = ",".join(f"{s}-{e}" for s, e in spans)
    guards_str = ",".join(g for g in emitted_guards)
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
        f"{','.join(_sanitize_tag(o) for o in cta_ops)}|"
        f"{','.join(_sanitize_tag(o) for o in host_ops)}|"
        f"{','.join(_sanitize_tag(o) for o in orig_ops)}|"
        f"{1 if c_is_fp32 else 0}"
    )


def build_matrix_chain_request(
    dims: Sequence[int],
    orig_rpn: Sequence[str | int],
    opt_rpn: Sequence[str | int],
) -> str:
    """Build a Lean 4 TCB `matrix_chain` verification request.

    `dims` has length `k + 1` for `k` matrices (`M_i` has shape `(dims[i], dims[i+1])`).
    `orig_rpn` / `opt_rpn` encode binary parenthesizations in postfix RPN, e.g.
    `[0, 1, "*", 2, "*"]` for `(M0 @ M1) @ M2` and `[0, 1, 2, "*", "*"]` for `M0 @ (M1 @ M2)`.
    """
    dims_s = ",".join(str(int(d)) for d in dims)
    orig_s = ",".join(str(t) for t in orig_rpn)
    opt_s = ",".join(str(t) for t in opt_rpn)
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
    guards_s = ",".join(g for g in emitted_guards)
    return f"revolve_window|{int(horizon)}|{int(budget)}|{ckpts_s}|{_sanitize_tag(step_op)}|{guards_s}"
