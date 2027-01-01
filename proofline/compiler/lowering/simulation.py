"""PyTorch interpreter for selected groups, not for the emitted kernel source.

The simulator runs on a projected FP32 frame. It models fresh dense kernel
outputs and the original reference operations, not target arithmetic, FP8
packing, compiler behavior or device dispatch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

Record = Mapping[str, Any]
Env = dict[Any, Any]


def _attribute(state: Any, path: str) -> Any:
    if isinstance(state, Mapping):
        return state[path]
    for atom in path.split("."):
        state = getattr(state, atom)
    return state


def _substitute(obj: Any, env: Env) -> Any:
    if hasattr(obj, "all_input_nodes"):
        return env[obj]
    if isinstance(obj, tuple):
        return tuple(_substitute(x, env) for x in obj)
    if isinstance(obj, list):
        return [_substitute(x, env) for x in obj]
    if isinstance(obj, dict):
        return {key: _substitute(v, env) for key, v in obj.items()}
    if isinstance(obj, slice):
        return slice(*_substitute((obj.start, obj.stop, obj.step), env))
    return obj


def _reference(node: Any, state: Any, env: Env) -> Any:
    if hasattr(node, "evaluate"):
        return node.evaluate(env)
    args = _substitute(node.args, env)
    kwargs = _substitute(node.kwargs, env)
    if node.op == "call_module":
        return _attribute(state, node.target)(*args, **kwargs)
    if node.op == "call_method":
        return getattr(args[0], node.target)(*args[1:], **kwargs)
    if node.op == "call_function":
        return node.target(*args, **kwargs)
    raise ValueError(f"Unsupported reference operation {node.op!r}")


def _fp32(x: Tensor) -> Tensor:
    return x.float() if x.is_floating_point() else x


def _store(value: Tensor) -> Tensor:
    # The launcher allocates every exit separately, in its public shape.
    return value.clone(memory_format=torch.contiguous_format)


def _eval_pointwise_cpu(desc: Mapping[str, Any], a: Any, b: Any = None) -> Any:
    import torch.nn.functional as F

    op = str(desc["op"])
    if op == "identity":
        return a
    if op == "silu":
        return F.silu(a)
    if op == "gelu":
        return F.gelu(a, approximate=str(desc.get("approximate", "none")))
    if op == "relu":
        return F.relu(a)
    if op == "sigmoid":
        return torch.sigmoid(a)
    if op == "tanh":
        return torch.tanh(a)
    if op == "exp":
        return torch.exp(a)
    if op == "log":
        return torch.log(a)
    if op == "sqrt":
        return torch.sqrt(a)
    if op == "rsqrt":
        return torch.rsqrt(a)
    if op == "square":
        return a * a
    if op == "neg":
        return -a
    if op == "abs":
        return torch.abs(a)
    if op == "pow":
        return torch.pow(a, float(desc.get("exponent", 2.0)))
    if op == "clamp":
        return torch.clamp(a, min=desc.get("min_val"), max=desc.get("max_val"))
    alpha = float(desc.get("alpha", 1.0))
    b_eff = b * alpha if abs(alpha - 1.0) > 1e-12 else b
    if op == "add":
        return a + b_eff
    if op == "sub":
        return a - b_eff
    if op == "mul":
        return a * b
    if op == "div":
        return a / b
    if op == "maximum":
        return torch.maximum(a, b)
    if op == "minimum":
        return torch.minimum(a, b)
    raise ValueError(f"Unsupported CPU pointwise op {op!r}")


def _epilogue(value: Tensor, steps: Sequence[Record], env: Env) -> Tensor:
    rows, cols = value.shape
    shapes = {
        "same": (rows, cols),
        "last_dim": (1, cols),
        "row": (rows, 1),
        "scalar": (1, 1),
    }
    for step in steps:
        desc = step["desc"]
        side = step["cur_side"]
        if side == "only":
            value = _eval_pointwise_cpu(desc, value)
        elif side == "both":
            value = _eval_pointwise_cpu(desc, value, value)
        else:
            node = step["ext_node"]
            other = (
                step["scalar_val"]
                if node is None
                else _fp32(env[node]).reshape(shapes[step["ext_bcast"]])
            )
            lhs, rhs = (value, other) if side == "lhs" else (other, value)
            value = _eval_pointwise_cpu(desc, lhs, rhs)
    return value


def _operand(op: Record, name: str, state: Any, env: Env) -> Tensor:
    target = op[f"{name}_target"]
    value = env[op[f"{name}_node"]] if target is None else _attribute(state, target)
    return _fp32(value)


def _product(group: Record, state: Any, env: Env) -> Tensor:
    op = group["gemm"]
    a = _fp32(env[op["a_node"]])
    b = _operand(op, "b", state, env)
    acc = a.reshape(-1, op["k"]) @ (b.t() if op["transpose_b"] else b)
    if op["bias_kind"] is not None:
        acc = acc + _operand(op, "bias", state, env).reshape(1, -1)
    out = _epilogue(acc, group["epilogue"], env)
    return _store(out.reshape(*a.shape[:-1], out.shape[-1]))


def _reduction(group: Record, state: Any, env: Env) -> Tensor:
    op = group["reduction"]
    if group["residual_node"] is not None:
        x = _fp32(env[group["residual_lhs"]]) + _fp32(env[group["residual_rhs"]])
        if group["save_residual"]:
            env[group["residual_node"]] = _store(x)
    else:
        x = _fp32(env[op["x_node"]])
    rows = x.reshape(-1, x.shape[-1])
    if op["red_kind"] == "softmax":
        terms = torch.exp(rows - rows.max(dim=-1, keepdim=True).values)
        out = terms / terms.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    else:
        if op["red_kind"] == "layernorm":
            rows = rows - rows.mean(dim=-1, keepdim=True)
        elif op["red_kind"] != "rmsnorm":
            raise ValueError(f"Unknown reduction {op['red_kind']!r}")
        ms = (rows * rows).mean(dim=-1, keepdim=True)
        out = rows * torch.rsqrt(ms + float(op["eps"]))
    if op["weight_kind"] is not None:
        out = out * _operand(op, "weight", state, env).reshape(1, -1)
    if op["bias_kind"] is not None:
        out = out + _operand(op, "bias", state, env).reshape(1, -1)
    return _store(_epilogue(out, group["epilogue"], env).reshape(x.shape))


def _pointwise(group: Record, env: Env) -> None:
    local = {node: _fp32(env[node]) for node, _ in group["ext_inputs"]}

    def read(value: Any) -> Any:
        return local[value] if value in local else float(value)

    for node in group["nodes"]:
        desc = group["pw_descs"][node]
        if desc["kind"] == "binary":
            local[node] = _eval_pointwise_cpu(
                desc, read(desc["lhs"]), read(desc["rhs"])
            )
        else:
            local[node] = _eval_pointwise_cpu(desc, local[desc["x"]])
    for node in group["out_nodes"]:
        env[node] = _store(local[node])


def simulate(
    nodes: Sequence[Any], groups: Sequence[Record], state: Any, *args: Any
) -> Any:
    """Evaluate a bound plan on the supplied private state and arguments."""
    inputs = (node for node in nodes if node.op == "placeholder")
    env = dict(zip(inputs, args, strict=True))
    for node in nodes:
        if node.op == "get_attr":
            env[node] = _attribute(state, node.target)

    for group in groups:
        pattern = group["pattern"]
        if pattern == "fused_gemm_epilogue":
            env[group["out_node"]] = _product(group, state, env)
        elif pattern == "fused_rowwise_reduction":
            env[group["out_node"]] = _reduction(group, state, env)
        elif pattern == "fused_pointwise_dag":
            _pointwise(group, env)
        elif pattern == "unfused_fallback":
            node = group["node"]
            env[node] = _reference(node, state, env)
        else:
            raise ValueError(f"Unknown kernel group {pattern!r}")

    output = next(node for node in nodes if node.op == "output")
    return _substitute(output.args[0], env)
