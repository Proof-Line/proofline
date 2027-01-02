"""Patterns for fx_triton_codegen."""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from proofline.compiler.lowering.types import _VIEW_METHOD_NAMES, _prod


def _broadcast_kind(
    ext_shape: tuple[int, ...], target_shape: tuple[int, ...]
) -> str | None:
    if not target_shape:
        return None
    if ext_shape == target_shape:
        return "same"
    if len(ext_shape) == 0 or _prod(ext_shape) == 1:
        return "scalar"
    last_dim = int(target_shape[-1])
    if ext_shape == (last_dim,) or (
        len(ext_shape) <= len(target_shape)
        and int(ext_shape[-1]) == last_dim
        and all(int(d) == 1 for d in ext_shape[:-1])
    ):
        return "last_dim"
    if (
        len(ext_shape) == len(target_shape)
        and int(ext_shape[-1]) == 1
        and tuple(int(d) for d in ext_shape[:-1])
        == tuple(int(d) for d in target_shape[:-1])
    ):
        return "row"
    return None


def _is_scalar_number(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _format_py_literal(val: Any) -> str:
    if val is None or isinstance(val, (bool, int, str)):
        return repr(val)
    if isinstance(val, float):
        if math.isfinite(val):
            return repr(val)
        if val > 0:
            return "float('inf')"
        if val < 0:
            return "float('-inf')"
        return "float('nan')"
    if isinstance(val, tuple):
        if len(val) == 1:
            return f"({_format_py_literal(val[0])},)"
        return "(" + ", ".join(_format_py_literal(v) for v in val) + ")"
    if isinstance(val, list):
        return "[" + ", ".join(_format_py_literal(v) for v in val) + "]"
    if isinstance(val, slice):
        return f"slice({_format_py_literal(val.start)}, {_format_py_literal(val.stop)}, {_format_py_literal(val.step)})"
    s = str(val)
    if s.startswith("torch."):
        return s
    return repr(val)


def _extract_sample_args(sample_input: Any) -> tuple[Any, ...]:
    import torch

    if torch.is_tensor(sample_input):
        return (sample_input,)
    if isinstance(sample_input, (tuple, list)) and len(sample_input) > 0:
        if all(torch.is_tensor(t) for t in sample_input):
            return tuple(sample_input)
        if all(
            not isinstance(d, bool) and isinstance(d, int) and d > 0
            for d in sample_input
        ):
            g = torch.Generator(device="cpu")
            g.manual_seed(0)
            return (
                torch.randn(
                    tuple(int(d) for d in sample_input),
                    generator=g,
                    device="cpu",
                    dtype=torch.float32,
                ),
            )
    raise ValueError(
        "sample_input must be a torch.Tensor, a non-empty tuple/list of torch.Tensors, "
        f"or a positive integer shape tuple; got {type(sample_input).__name__}"
    )


def _node_tensor_meta(node: Any) -> tuple[tuple[int, ...] | None, Any]:
    tm = node.meta.get("tensor_meta")
    if tm is None:
        return None, None
    if hasattr(tm, "shape") and hasattr(tm, "dtype"):
        return tuple(int(d) for d in tm.shape), tm.dtype
    return None, None


def _is_view_or_meta_node(node: Any) -> bool:
    import torch

    if node.op == "call_function" and node.target in (
        operator.getitem,
        getattr,
        torch.chunk,
        torch.split,
        torch.reshape,
        torch.transpose,
        torch.permute,
        torch.unsqueeze,
        torch.squeeze,
        torch.flatten,
    ):
        return True
    if node.op == "call_method" and str(node.target) in _VIEW_METHOD_NAMES:
        return True
    return False


@dataclass(frozen=True, slots=True)
class Expression:
    """Opcode and optional lifted state; operands retain graph identity for replay."""

    opcode: str
    source: str | None = None
    module: Any = None


def expression(node: Any, modules: Mapping[str, Any]) -> Expression:
    if node.op == "call_module":
        key: str = str(node.target)
        module: Any = modules[key]
        kind: str = type(module).__name__
        return Expression(
            {"RMSNorm": "rms_norm", "LayerNorm": "layer_norm"}.get(kind, kind.lower()),
            key,
            module,
        )
    if node.op not in ("call_method", "call_function") or getattr(
        node, "is_view", False
    ):
        return Expression("")
    target: Any = node.target
    if isinstance(target, str):
        opcode: str = target.removeprefix("F.")
    else:
        # A custom function called "add" need not implement torch.add.
        if (
            getattr(target, "__module__", "")
            not in ("torch", "torch.nn.functional", "torch._C._nn", "_operator")
            and target is not abs
        ):
            return Expression("")
        opcode = getattr(target, "__name__", "")
    return Expression(
        {"truediv": "div", "true_divide": "div", "mm": "matmul", "clip": "clamp"}.get(
            opcode, opcode
        ),
        getattr(node, "source", None),
    )


def _is_value(arg: Any) -> bool:
    return hasattr(arg, "meta") and hasattr(arg, "op")


def describe(node: Any, expr: Expression) -> dict[str, Any] | None:
    """One launcher ABI for calls with either bound module state or explicit tensor inputs."""
    shape, dtype = _node_tensor_meta(node)
    if shape is None or not node.args or not expr.opcode:
        return None
    args: tuple[Any, ...] = node.args
    op: str = expr.opcode
    module: Any = expr.module
    common: dict[str, Any] = {"module_name": expr.source}

    def option(key: str, position: int, default: Any = None) -> Any:
        if module is not None:
            return getattr(module, key, default)
        return args[position] if position < len(args) else node.kwargs.get(key, default)

    if op in ("add", "sub", "mul", "div", "maximum", "minimum"):
        if len(args) != 2 or not all(
            _is_value(x) or _is_scalar_number(x) for x in args
        ):
            return None
        alpha: Any = node.kwargs.get("alpha", 1.0)
        if not _is_scalar_number(alpha) or node.kwargs.get("rounding_mode") is not None:
            return None
        return dict(
            common, op=op, kind="binary", lhs=args[0], rhs=args[1], alpha=float(alpha)
        )

    x: Any = args[0]
    if not _is_value(x):
        return None
    if op in ("linear", "matmul", "addmm"):
        if len(shape) < 2:
            return None
        if op == "addmm":
            if len(args) != 3 or any(
                node.kwargs.get(k, 1) != 1 for k in ("alpha", "beta")
            ):
                return None
            bias, x, weight = args
        else:
            weight = option("weight" if op == "linear" else "other", 1)
            bias = option("bias", 2)
        if not _is_value(x) or (module is None and not _is_value(weight)):
            return None
        xs, _ = _node_tensor_meta(x)
        ws: tuple[int, ...] | None = (
            tuple(weight.shape) if module is not None else _node_tensor_meta(weight)[0]
        )
        if xs is None or ws is None or len(xs) < 2 or len(ws) != 2:
            return None
        k, n = ws[::-1] if op == "linear" else ws
        if xs[-1] != k:
            return None
        if (
            bias is not None
            and module is None
            and (not _is_value(bias) or _node_tensor_meta(bias)[0] != (n,))
        ):
            return None
        return dict(
            common,
            kind="f_linear" if op == "linear" and module is None else op,
            node=node,
            a_node=x,
            b_kind="module_weight" if module is not None else "node",
            b_target=f"{expr.source}.weight" if module is not None else None,
            b_node=None if module is not None else weight,
            transpose_b=op == "linear",
            bias_kind=None
            if bias is None
            else "module_bias"
            if module is not None
            else "node",
            bias_target=f"{expr.source}.bias"
            if module is not None and bias is not None
            else None,
            bias_node=None if module is not None else bias,
            m=_prod(xs[:-1]),
            n=n,
            k=k,
            batch_shape=xs[:-1],
            out_shape=shape,
        )
    if op in ("layer_norm", "rms_norm", "softmax") and shape:
        weight = bias = None
        if op == "softmax":
            if option("dim", 1) not in (-1, len(shape) - 1):
                return None
            eps: float = 0.0
        else:
            normalized: Any = option("normalized_shape", 1)
            if isinstance(normalized, int):
                normalized = (normalized,)
            if (
                not isinstance(normalized, (tuple, list))
                or tuple(normalized) != shape[-1:]
            ):
                return None
            weight = option("weight", 2)
            if op == "layer_norm":
                bias = option("bias", 3)
                eps = float(option("eps", 4, 1e-5))
            else:
                raw: Any = option("eps", 3)
                # PyTorch RMSNorm defaults to opmath epsilon, not the
                # storage type's epsilon. The distinction dominates small rows.
                opmath: float = 2**-52 if str(dtype) == "torch.float64" else 2**-23
                eps = float(raw) if raw is not None else opmath
        if module is None and any(
            t is not None and not _is_value(t) for t in (weight, bias)
        ):
            return None
        slot: str = "module_attr" if module is not None else "node"
        return dict(
            common,
            red_kind=op.replace("_", ""),
            core_nodes=[node],
            x_node=x,
            out_node=node,
            weight_kind=slot if weight is not None else None,
            weight_target=f"{expr.source}.weight"
            if module is not None and weight is not None
            else None,
            weight_node=None if module is not None else weight,
            bias_kind=slot if bias is not None else None,
            bias_target=f"{expr.source}.bias"
            if module is not None and bias is not None
            else None,
            bias_node=None if module is not None else bias,
            eps=eps,
            rows=_prod(shape[:-1]),
            hidden_dim=shape[-1],
            shape=shape,
            decomposed=False,
        )
    if op in ("relu6", "hardtanh", "clamp"):
        if op == "relu6":
            lo, hi = 0.0, 6.0
        elif op == "hardtanh":
            lo, hi = option("min_val", 1, -1.0), option("max_val", 2, 1.0)
        else:
            lo, hi = option("min", 1), option("max", 2)
        if any(v is not None and not _is_scalar_number(v) for v in (lo, hi)):
            return None
        return dict(common, op="clamp", kind="clamp", x=x, min_val=lo, max_val=hi)
    if op == "dropout":
        if option("training", 2, True) and option("p", 1, 0.5):
            return None
        op = "identity"
    if op == "gelu":
        return dict(
            common,
            op=op,
            kind="unary",
            x=x,
            approximate=option("approximate", 1, "none"),
        )
    if op == "pow" and len(args) == 2 and _is_scalar_number(args[1]):
        return dict(common, op=op, kind="unary", x=x, exponent=float(args[1]))
    if op in (
        "silu",
        "relu",
        "sigmoid",
        "tanh",
        "exp",
        "log",
        "sqrt",
        "rsqrt",
        "square",
        "neg",
        "abs",
        "identity",
    ):
        return dict(common, op=op, kind="unary", x=x)
    return None


def _match_decomposed_rmsnorm_cores(
    nodes: Sequence[Any], expressions: Mapping[Any, Expression]
) -> list[dict[str, Any]]:
    """Recognize x * rsqrt(mean(x²) + eps) [* w] or x / sqrt(...) across either graph."""
    matched: list[dict[str, Any]] = []
    used_nodes: set[Any] = set()
    if not any(expr.opcode == "mean" for expr in expressions.values()):
        return matched
    users: dict[Any, set[Any]] = {n: set() for n in nodes}
    for node in nodes:
        for parent in node.all_input_nodes:
            users[parent].add(node)

    def opcode(n: Any) -> str:
        return expressions[n].opcode

    def _is_last_dim_mean(n: Any) -> Any | None:
        if opcode(n) != "mean" or not n.args or not _is_value(n.args[0]):
            return None
        in_shape, _ = _node_tensor_meta(n.args[0])
        if not in_shape:
            return None
        dim: Any = n.kwargs.get("dim", n.args[1] if len(n.args) > 1 else None)
        keepdim: bool = n.kwargs.get("keepdim", n.args[2] if len(n.args) > 2 else False)
        if isinstance(dim, (tuple, list)) and len(dim) == 1:
            dim = dim[0]
        return n.args[0] if keepdim and dim in (-1, len(in_shape) - 1) else None

    def _match_square_input(n: Any) -> Any | None:
        if not n.args or not _is_value(n.args[0]):
            return None
        if opcode(n) == "square":
            return n.args[0]
        if len(n.args) == 2 and (
            (opcode(n) == "pow" and n.args[1] == 2)
            or (opcode(n) == "mul" and n.args[0] is n.args[1])
        ):
            return n.args[0]
        return None

    for mean_node in nodes:
        if mean_node in used_nodes:
            continue
        sq_node = _is_last_dim_mean(mean_node)
        if sq_node is None or sq_node in used_nodes or len(users[sq_node]) != 1:
            continue
        x_node = _match_square_input(sq_node)
        if x_node is None:
            continue
        x_shape, _ = _node_tensor_meta(x_node)
        if x_shape is None or len(x_shape) < 1:
            continue

        # Follow mean_node -> optional add(eps) -> rsqrt / sqrt
        if len(users[mean_node]) != 1:
            continue
        cur = next(iter(users[mean_node]))
        eps_val = 0.0
        core: list[Any] = [sq_node, mean_node]
        if (
            opcode(cur) == "add"
            and cur.kwargs.get("alpha", 1) == 1
            and len(cur.args) == 2
        ):
            a0, a1 = cur.args[0], cur.args[1]
            if a0 is mean_node and _is_scalar_number(a1) and float(a1) >= 0.0:
                eps_val = float(a1)
            elif a1 is mean_node and _is_scalar_number(a0) and float(a0) >= 0.0:
                eps_val = float(a0)
            else:
                continue
            if len(users[cur]) != 1:
                continue
            core.append(cur)
            cur = next(iter(users[cur]))

        is_rsqrt: bool = opcode(cur) == "rsqrt"
        is_sqrt: bool = opcode(cur) == "sqrt"
        if not (is_rsqrt or is_sqrt) or len(users[cur]) != 1:
            continue
        inv_node = cur
        core.append(inv_node)
        norm_node = next(iter(users[inv_node]))

        if is_rsqrt:
            if not (opcode(norm_node) == "mul" and len(norm_node.args) == 2):
                continue
            if not (
                (norm_node.args[0] is x_node and norm_node.args[1] is inv_node)
                or (norm_node.args[1] is x_node and norm_node.args[0] is inv_node)
            ):
                continue
        else:
            if not (
                opcode(norm_node) == "div"
                and norm_node.kwargs.get("rounding_mode") is None
                and len(norm_node.args) == 2
            ):
                continue
            if not (norm_node.args[0] is x_node and norm_node.args[1] is inv_node):
                continue
        core.append(norm_node)
        out_node = norm_node

        # Optional unwrap of `.float()` -> `norm_node.type_as(orig_x)` / `.to(orig_x.dtype)`
        orig_x = x_node
        if (
            x_node.op == "call_method"
            and str(x_node.target) == "float"
            and len(x_node.args) == 1
            and _is_value(x_node.args[0])
        ):
            # Check that x_node is only used by sq_node and norm_node
            if set(users[x_node]) <= {sq_node, norm_node} and len(users[out_node]) == 1:
                cast_u = next(iter(users[out_node]))
                if (
                    cast_u.op == "call_method"
                    and str(cast_u.target) == "type_as"
                    and len(cast_u.args) == 2
                    and cast_u.args[1] is x_node.args[0]
                ):
                    core.insert(0, x_node)
                    core.append(cast_u)
                    orig_x = x_node.args[0]
                    out_node = cast_u

        # Optional trailing 1D affine weight multiply `out_node * w`
        w_node: Any = None
        if len(users[out_node]) == 1:
            cand_w = next(iter(users[out_node]))
            if opcode(cand_w) == "mul" and len(cand_w.args) == 2:
                other = (
                    cand_w.args[1]
                    if cand_w.args[0] is out_node
                    else (cand_w.args[0] if cand_w.args[1] is out_node else None)
                )
                if _is_value(other) and other not in core:
                    w_shape, _ = _node_tensor_meta(other)
                    if (
                        w_shape is not None
                        and _broadcast_kind(w_shape, x_shape) == "last_dim"
                    ):
                        w_node = other
                        core.append(cand_w)
                        out_node = cand_w

        if any(n in used_nodes for n in core):
            continue
        used_nodes.update(core)
        hidden_dim = int(x_shape[-1])
        rows = _prod(x_shape[:-1]) if len(x_shape) > 1 else 1
        matched.append(
            {
                "red_kind": "rmsnorm",
                "core_nodes": core,
                "x_node": orig_x,
                "out_node": out_node,
                "weight_kind": "node" if w_node is not None else None,
                "weight_target": None,
                "weight_node": w_node,
                "bias_kind": None,
                "bias_target": None,
                "bias_node": None,
                "eps": eps_val,
                "rows": rows,
                "hidden_dim": hidden_dim,
                "shape": x_shape,
                "module_name": None,
                "decomposed": True,
            }
        )
    return matched
