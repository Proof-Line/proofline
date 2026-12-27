"""Bind a detached semantic program to the existing native FX partitioner.

State is lifted: an invocation supplies its named tensors. Building the
execution tape, partitioning and emitting code require neither a checkout
nor PyTorch. Only actual execution and the optional FP32 check use torch.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import SemanticInput

Record = dict[str, Any]
Shape = tuple[int, ...]

# Each backend call has a fixed target and formal operand order. Constants
# travel as Python literals, never as source fragments or import targets.
_UNARY = frozenset(
    [
        "abs",
        "neg",
        "square",
        "sqrt",
        "rsqrt",
        "reciprocal",
        "sin",
        "cos",
        "tan",
        "tanh",
        "sigmoid",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "erf",
        "logical_not",
        "isfinite",
    ]
)
_ACTIVATIONS = frozenset(
    [
        "relu",
        "relu6",
        "silu",
        "mish",
        "hardswish",
        "hardsigmoid",
        "selu",
        "gelu",
        "softsign",
        "logsigmoid",
        "tanhshrink",
    ]
)
_BINARY = frozenset(
    [
        "add",
        "sub",
        "mul",
        "div",
        "floor_divide",
        "maximum",
        "minimum",
        "logical_and",
        "logical_or",
        "matmul",
        "gt",
        "ge",
        "lt",
        "le",
        "eq",
        "ne",
    ]
)
_REDUCE = frozenset(["sum", "mean", "amax", "amin", "argmin", "argmax", "prod"])
_NORMALIZE = frozenset({"layer_norm", "rms_norm"})
_CONVOLVE = frozenset({"conv1d", "conv2d", "conv3d"})


def _literal(value: Any) -> Any:
    if isinstance(value, str):
        if value in ("true", "false"):
            return value == "true"
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


@dataclass(eq=False)
class _Value:
    name: str
    op: str
    target: str
    shape: Shape
    dtype: str
    args: tuple[Any, ...] = ()
    kwargs: Record = field(default_factory=dict)
    is_view: bool = False
    source: str = ""

    @property
    def meta(self) -> Record:
        return {"tensor_meta": self}

    @property
    def all_input_nodes(self) -> list[_Value]:
        return list(dict.fromkeys(x for x in self.args if isinstance(x, _Value)))

    def evaluate(self, env: Mapping[_Value, Any]) -> Any:
        import torch

        args: tuple[Any, ...] = tuple(
            env[x] if isinstance(x, _Value) else x for x in self.args
        )
        if self.op == "call_method":
            return getattr(args[0], self.target)(*args[1:], **self.kwargs)
        if self.target in ("cat", "stack"):
            return getattr(torch, self.target)(args, **self.kwargs)
        library: Any = torch.nn.functional if self.target.startswith("F.") else torch
        return getattr(library, self.target.removeprefix("F."))(*args, **self.kwargs)

    def render(self, env: Mapping[_Value, str]) -> str:
        args: list[str] = [
            env[x] if isinstance(x, _Value) else repr(x) for x in self.args
        ]
        if self.op == "call_method":
            fn: str = args.pop(0) + "." + self.target
        else:
            fn = self.target if self.target.startswith("F.") else "torch." + self.target
        if self.target in ("cat", "stack"):
            args = ["[" + ", ".join(args) + "]"]
        args.extend(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"{fn}({', '.join(args)})"


@dataclass
class Execution:
    arguments: dict[str, Shape] = field(default_factory=dict)
    state: dict[str, Shape] = field(default_factory=dict)
    argument_dtypes: dict[str, str] = field(default_factory=dict)
    state_dtypes: dict[str, str] = field(default_factory=dict)
    buffers: set[str] = field(default_factory=set)
    nodes: list[_Value] = field(default_factory=list)

    def run(self, state: Mapping[str, Any], *args: Any) -> Any:
        """Evaluate the linked invocation with caller-supplied tensors."""
        bound: Record = dict(zip(self.arguments, args, strict=True))
        env: dict[_Value, Any] = {}
        for node in self.nodes:
            if node.op == "placeholder":
                env[node] = bound[node.target]
            elif node.op == "get_attr":
                env[node] = state[node.target]
            elif node.op == "output":
                result: Any = node.args[0]
                return (
                    tuple(env[v] for v in result)
                    if isinstance(result, tuple)
                    else env[result]
                )
            else:
                env[node] = node.evaluate(env)
        raise ValueError("Semantic program has no outputs")


def _operation(site: Record, operands: list[_Value]) -> _Value:
    op: str = site["op"]
    options: Record = {k: _literal(v) for k, v in site["attributes"].items()}
    address: str = site["name"]
    roles: Record = {
        x.get("role"): v for x, v in zip(site["inputs"], operands, strict=True)
    }

    def arg(role: str, i: int, default: Any = None) -> Any:
        if role in roles:
            return roles[role]
        # Module constructors also store boolean presence flags such as
        # bias=False. Only a tensor edge can bind an optional tensor slot.
        if role in options and role not in ("bias", "weight", "attn_mask"):
            return options[role]
        if i < len(operands) and not site["inputs"][i].get("role"):
            return operands[i]
        return default

    shape: Shape = tuple(site["output_shape"])
    target: str = op
    args: tuple[Any, ...] = tuple(operands)
    kwargs: Record = {}
    kind: str = "call_function"
    if options.get("inplace") is True or site.get("effect") == "write":
        raise ValueError(
            f"{address}: writing operations need a stateful execution backend"
        )
    if op in _BINARY:
        args = arg("input", 0), arg("other", 1)
        if op in ("add", "sub") and "alpha" in options:
            kwargs["alpha"] = options["alpha"]
        if op == "div" and options.get("rounding_mode"):
            kwargs["rounding_mode"] = options["rounding_mode"]
    elif op in _ACTIVATIONS:
        target = "F." + op
        if op == "gelu":
            kwargs["approximate"] = options.get("approximate", "none")
    elif op in _UNARY:
        pass
    elif op in {"linear", "embedding"} | _CONVOLVE:
        target = "F." + op
        args = arg("input", 0), arg("weight", 1)
        if op != "embedding" and arg("bias", 2) is not None:
            args += (arg("bias", 2),)
        if op in _CONVOLVE:
            kwargs = {
                k: options[k]
                for k in ("stride", "padding", "dilation", "groups")
                if k in options
            }
        if op == "embedding":
            if options.get("max_norm") is not None:
                raise ValueError(f"{address}: embedding max_norm mutates weights")
            kwargs = {
                k: options[k]
                for k in ("padding_idx", "scale_grad_by_freq", "sparse")
                if k in options
            }
    elif op in ("mm", "bmm", "mv", "dot"):
        other: str = {"mv": "vec", "dot": "tensor"}.get(op, "mat2")
        args = arg("input", 0), arg(other, 1)
    elif op in ("addmm", "baddbmm"):
        left, right = ("mat1", "mat2") if op == "addmm" else ("batch1", "batch2")
        args = arg("input", 0), arg(left, 1), arg(right, 2)
        kwargs = {k: options[k] for k in ("beta", "alpha") if k in options}
    elif op in _NORMALIZE:
        target = "F." + op
        norm: Any = options.get("normalized_shape")
        if norm is None:
            norm = operands[1].shape if len(operands) > 1 else shape[-1:]
        dims: Shape = (norm,) if isinstance(norm, int) else tuple(norm)
        args = arg("input", 0), dims, arg("weight", 1)
        if op == "layer_norm":
            args += (arg("bias", 2),)
        if options.get("eps") is not None:
            kwargs["eps"] = options["eps"]
    elif op in _REDUCE | {"softmax", "log_softmax", "stack", "cat"}:
        if op in ("softmax", "log_softmax"):
            target = "F." + op
            if "dim" not in options:
                raise ValueError(f"{address}: axis is required for {op}")
        kwargs = {k: options[k] for k in ("dim", "keepdim") if k in options}
        if options.get("dtype") is not None:
            raise ValueError(
                f"{address}: explicit reduction dtype requires a typed cast"
            )
    elif op == "scaled_dot_product_attention":
        target = "F." + op
        args = arg("query", 0), arg("key", 1), arg("value", 2)
        if arg("attn_mask", 3) is not None:
            args += (arg("attn_mask", 3),)
        kwargs = {
            k: options[k] for k in ("is_causal", "scale", "enable_gqa") if k in options
        }
        if options.get("dropout_p", 0):
            raise ValueError(f"{address}: stochastic attention requires RNG replay")
    elif op in ("addcmul", "addcdiv"):
        args = arg("input", 0), arg("tensor1", 1), arg("tensor2", 2)
        if "value" in options:
            kwargs["value"] = options["value"]
    elif op == "where":
        args = arg("condition", 0), arg("input", 1), arg("other", 2)
    elif op == "masked_fill":
        kind = "call_method"
        args = arg("input", 0), arg("mask", 1), arg("value", 2)
    elif op == "pow":
        args = arg("input", 0), arg("exponent", 1)
    elif op == "clamp":
        kwargs = {k: options[k] for k in ("min", "max") if k in options}
    elif op in (
        "clone",
        "contiguous",
        "float",
        "half",
        "bfloat16",
        "double",
        "int",
        "long",
        "bool",
    ):
        kind = "call_method"
    else:
        raise ValueError(f"{address}: detached execution lacks a lowering for {op}")
    if not args or args[0] is None or (op in _BINARY and args[1] is None):
        raise ValueError(f"{address}: unresolved operands for {op}")
    return _Value(
        f"site{site['id']}",
        kind,
        target,
        shape,
        site["dtype"],
        args,
        kwargs,
        source=address,
    )


def _view(base: _Value, item: Record, index: int) -> _Value:
    op: str = item["op"]
    shape: Shape = tuple(item["shape"])
    options: Record = {k: _literal(v) for k, v in item.get("attributes", {}).items()}
    args: tuple[Any, ...]
    if op in (
        "identity",
        "view",
        "reshape",
        "flatten",
        "unflatten",
        "squeeze",
        "unsqueeze",
        "_unsafe_view",
    ):
        op, args = "reshape", (base, shape)
    elif op == "expand":
        args = (base, shape)
    elif op in ("t", "detach"):
        args = (base,)
    elif op == "transpose" and {"dim0", "dim1"} <= options.keys():
        args = (base, options["dim0"], options["dim1"])
    elif op in ("permute", "movedim") and isinstance(
        options.get("dims"), (list, tuple)
    ):
        op, args = "permute", (base, tuple(options["dims"]))
    elif op == "getitem" and isinstance(options.get("index"), int):
        op, args = "select", (base, 0, options["index"])
    elif op == "select" and {"dim", "index"} <= options.keys():
        args = (base, options["dim"], options["index"])
    elif op == "narrow" and {"dim", "start", "length"} <= options.keys():
        args = (base, options["dim"], options["start"], options["length"])
    else:
        raise ValueError(f"Unresolved semantic view {op} of {base.name}")
    return _Value(
        f"view{index}", "call_method", op, shape, base.dtype, args, is_view=True
    )


def _state_path(name: str) -> str:
    """Map a Python receiver path to the names used by nn.Module.state_dict()."""
    if "[" not in name:
        return name
    try:
        expr: ast.expr = ast.parse(name, mode="eval").body
    except SyntaxError:
        return name
    parts: list[str] = []
    while isinstance(expr, (ast.Attribute, ast.Subscript)):
        if isinstance(expr, ast.Attribute):
            parts.append(expr.attr)
        elif isinstance(expr.slice, ast.Constant) and isinstance(
            expr.slice.value, (str, int)
        ):
            parts.append(str(expr.slice.value))
        else:
            return name
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return name
    return ".".join([expr.id, *reversed(parts)])


def prepare_execution(
    subject: SemanticInput,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> Execution:
    """Materialize an executable tape with explicit state and observable exits."""
    data: Record = subject.graph.evaluate(
        {
            "B": batch_size,
            "T": prompt_len,
            "S": prompt_len if context_len is None else context_len,
        }
    )
    tape: Execution = Execution()
    storage: dict[int, _Value] = {}
    producers: dict[int, _Value] = {}
    for key in ("inputs", "state"):
        for item in data[key]:
            if item["storage"] in storage:
                continue
            name: str = item["name"]
            shape: Shape = tuple(item["shape"])
            dtype: str = item["dtype"]
            if key == "inputs":
                tape.arguments[name] = shape
                tape.argument_dtypes[name] = dtype
            else:
                if subject.frontend == "python":
                    name = _state_path(name)
                tape.state[name] = shape
                tape.state_dtypes[name] = dtype
                if item["kind"] == "buffer":
                    tape.buffers.add(name)
            node: _Value = _Value(
                f"port{len(tape.nodes)}",
                "placeholder" if key == "inputs" else "get_attr",
                name,
                shape,
                dtype,
            )
            storage[item["storage"]] = node
            tape.nodes.append(node)

    def read(item: Record) -> _Value:
        value: _Value = (
            producers[item["producer"]]
            if item.get("producer") is not None
            else storage[item["storage"]]
        )
        for view in item.get("views", ()):
            # An alias of the same parameter, buffer or argument is another
            # reference to its slot, not a tensor method or a new operation.
            if view["op"] in (
                "parameter",
                "buffer",
                "argument",
                "identity",
            ) and value.shape == tuple(view["shape"]):
                continue
            value = _view(value, view, len(tape.nodes))
            tape.nodes.append(value)
        if value.shape != tuple(item["shape"]):
            raise ValueError(
                f"{value.name}: operand shape does not match the linked storage"
            )
        return value

    for site in data["sites"]:
        if site["visits"] != 1:
            raise ValueError(
                f"{site['name']}: executing repeated state requires distinct per-layer bindings"
            )
        node = _operation(site, [read(x) for x in site["inputs"]])
        producers[site["id"]] = node
        tape.nodes.append(node)
    outputs: tuple[_Value, ...] = tuple(read(x) for x in data["outputs"])
    tape.nodes.append(
        _Value(
            "output",
            "output",
            "",
            (),
            "",
            (outputs[0] if len(outputs) == 1 else outputs,),
        )
    )
    return tape


def _describe(node: _Value) -> Record | None:
    """Map resolved operands to the launchers' tensor and scalar ABI."""
    if node.is_view or not node.shape:
        return None
    op: str = node.target.removeprefix("F.")
    args: tuple[Any, ...] = node.args
    opts: Record = node.kwargs
    common: Record = {"module_name": node.source}
    if op in ("linear", "matmul", "addmm"):
        if op == "addmm":
            if any(v != 1 for v in opts.values()):
                return None
            bias, a, b = args
        else:
            a, b = args[:2]
            bias = args[2] if len(args) > 2 else None
        if not isinstance(a, _Value) or not isinstance(b, _Value):
            return None
        if len(a.shape) < 2 or len(b.shape) != 2:
            return None
        k, n = b.shape[::-1] if op == "linear" else b.shape
        if a.shape[-1] != k or (bias is not None and bias.shape != (n,)):
            return None
        return dict(
            common,
            kind="f_linear" if op == "linear" else op,
            node=node,
            a_node=a,
            b_kind="node",
            b_target=None,
            b_node=b,
            transpose_b=op == "linear",
            bias_kind="node" if bias else None,
            bias_target=None,
            bias_node=bias,
            m=prod(a.shape[:-1]),
            n=n,
            k=k,
            batch_shape=a.shape[:-1],
            out_shape=node.shape,
        )
    if op in _NORMALIZE or op == "softmax":
        if op == "softmax":
            if opts.get("dim") not in (-1, len(node.shape) - 1):
                return None
        elif args[1] != node.shape[-1:]:
            return None
        w: _Value | None = args[2] if len(args) > 2 else None
        bias = args[3] if len(args) > 3 else None
        return dict(
            common,
            red_kind=op.replace("_", ""),
            core_nodes=[node],
            x_node=args[0],
            out_node=node,
            weight_kind="node" if w else None,
            weight_target=None,
            weight_node=w,
            bias_kind="node" if bias else None,
            bias_target=None,
            bias_node=bias,
            eps=float(opts.get("eps", 2**-23 if op == "rms_norm" else 1e-5)),
            rows=prod(node.shape[:-1]),
            hidden_dim=node.shape[-1],
            shape=node.shape,
            decomposed=False,
        )
    if op in ("add", "sub", "mul", "div", "maximum", "minimum") and not opts.get(
        "rounding_mode"
    ):
        return dict(
            common,
            op=op,
            kind="binary",
            lhs=args[0],
            rhs=args[1],
            alpha=float(opts.get("alpha", 1)),
        )
    if op in (
        "silu",
        "gelu",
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
    ):
        return dict(common, op=op, kind="unary", x=args[0], **opts)
    if op == "pow" and isinstance(args[1], (int, float)):
        return dict(common, op=op, kind="unary", x=args[0], exponent=float(args[1]))
    if op == "clamp":
        return dict(
            common,
            op=op,
            kind="clamp",
            x=args[0],
            min_val=opts.get("min"),
            max_val=opts.get("max"),
        )
    return None


def _partition(tape: Execution) -> list[Record]:
    from proofline._native.region import Region
    from proofline.compiler.lowering.partition import partition_nodes
    from proofline.semantics.ir import Instruction

    ids: dict[_Value, int] = {node: i for i, node in enumerate(tape.nodes[:-1])}
    instructions: list[Instruction] = [
        Instruction(
            i,
            node.name,
            [ids[x] for x in node.args if isinstance(x, _Value)],
            origin=node.source,
            shape=node.shape,
            dtype=node.dtype,
        )
        for node, i in ids.items()
    ]
    outputs: Any = tape.nodes[-1].args[0]
    exits: list[int] = (
        [ids[x] for x in outputs] if isinstance(outputs, tuple) else [ids[outputs]]
    )
    return partition_nodes(Region(instructions, exits), tape.nodes, _describe)


def _verify(tape: Execution, groups: Sequence[Record]) -> Record:
    from proofline.compiler.lowering.parity import _verify_group_sequence

    try:
        import torch
    except ModuleNotFoundError as issue:
        if issue.name != "torch":
            raise
        return {
            "verified": None,
            "skipped": True,
            "reason": "CPU parity requires PyTorch",
            "n_groups_verified": 0,
        }

    rng: Any = torch.Generator(device="cpu").manual_seed(0)
    args: list[Any] = []
    state: Record = {}
    env: dict[_Value, Any] = {}
    with torch.no_grad():
        for node in tape.nodes:
            if node.op not in ("placeholder", "get_attr"):
                continue
            if node.dtype.removeprefix("torch.") in (
                "long",
                "int64",
                "int32",
                "int",
                "i64",
                "i32",
            ):
                tensor: Any = torch.zeros(node.shape, dtype=torch.long)
            elif node.dtype.removeprefix("torch.") == "bool":
                tensor = torch.ones(node.shape, dtype=torch.bool)
            else:
                tensor = torch.randn(
                    node.shape, generator=rng, dtype=torch.float32
                ).mul_(0.1)
            env[node] = tensor
            if node.op == "placeholder":
                args.append(tensor)
            else:
                state[node.target] = tensor
        reference: Any = tape.run(state, *args)
        result: Record = _verify_group_sequence(tape.nodes, groups, env, reference)
    result.update(basis="synthetic_fp32_inputs_and_state", seed=0)
    return result


def _signature(
    tape: Execution,
    subject: SemanticInput,
    target: ConstraintIR,
    dtype: str,
    batch_size: int,
    prompt_len: int,
    context_len: int | None,
) -> Record:
    from proofline.compiler.semantic import execution_revision

    return dict(
        subject.identity(target),
        workload_revision=execution_revision(
            subject,
            target,
            dtype,
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
            eval_mode=True,
        ),
        reference_dtype=target.layouts[dtype]["trace_dtype"],
        input_order=list(tape.arguments),
        input_shapes={k: list(v) for k, v in tape.arguments.items()},
        state_shapes={k: list(v) for k, v in tape.state.items()},
        input_dtypes=tape.argument_dtypes,
        state_dtypes=tape.state_dtypes,
        buffers=sorted(tape.buffers),
    )


def _bind_types(tape: Execution, target: ConstraintIR, dtype: str | None) -> str:
    from proofline.compiler.lowering.gemm import _POINTER_TYPES
    from proofline.compiler.lowering.types import _resolve_dtype
    from proofline.config import effective_settings

    # A packed format describes physical storage. External tensors bind
    # the PyTorch execution type; their checkpoint unpacking is caller-owned.
    layouts: dict[str, Record] = target.layouts

    def pointer_type(fmt: str) -> str:
        return _POINTER_TYPES[layouts[fmt]["trace_dtype"]]

    inferred: str | None = None
    for node in tape.nodes:
        if node.dtype:
            scalar: str = node.dtype.removeprefix("torch.")
            scalar = {
                "i64": "int64",
                "i32": "int32",
                "long": "int64",
                "int": "int32",
            }.get(scalar, scalar)
            if scalar in {"int64", "int32", "int16", "uint8", "bool"}:
                node.dtype = "torch." + scalar
                continue
            fmt: str = target.canonical_format(node.dtype)
            if fmt in layouts:
                inferred = inferred or fmt
                node.dtype = pointer_type(fmt)
    base: str = _resolve_dtype(
        dtype
        if dtype is not None
        else inferred or effective_settings("forge")["dtype"],
        target,
    )
    for node in tape.nodes:
        if not node.dtype:
            node.dtype = pointer_type(base)
        if node.op == "placeholder":
            tape.argument_dtypes[node.target] = node.dtype
        elif node.op == "get_attr":
            tape.state_dtypes[node.target] = node.dtype
    return base


def _reference(tape: Execution, target: ConstraintIR, dtype: str) -> str:
    from proofline.compiler.lowering.module import _emit_combined_module

    steps: list[Record] = [
        {"pattern": "unfused_fallback", "node": node}
        for node in tape.nodes
        if node.op in ("call_function", "call_method")
    ]
    return _emit_combined_module(
        tape.nodes, steps, [{}] * len(steps), target, dtype, None
    )


def _dispatch(tape: Execution) -> str:
    # Generated launchers specialize on linked shapes. Keep imports lazy so
    # a package also runs on CPU hosts and preserves autograd via PyTorch.
    signature: tuple[tuple[Shape, str], ...] = tuple(
        (node.shape, node.dtype)
        for node in tape.nodes
        if node.op in ("placeholder", "get_attr")
    )
    return f"""

_reference = run_fused_module
_signature = {signature!r}


def run_fused_module(model, *args):
    tensors = args + tuple(_get_attr(model, name) for name in {tuple(tape.state)!r})
    if tensors and len(tensors) == len(_signature) and all(
        x.is_cuda and x.device == tensors[0].device
        and tuple(x.shape) == shape and str(x.dtype) == dtype
        and not (torch.is_grad_enabled() and x.requires_grad)
        for x, (shape, dtype) in zip(tensors, _signature)
    ):
        try:
            from ._triton import run_fused_module as accelerated
        except ModuleNotFoundError as issue:
            if issue.name != "triton":
                raise
        else:
            return accelerated(model, *args)
    return _reference(model, *args)
"""


def lower_semantic_to_python(
    subject: SemanticInput,
    target: ConstraintIR,
    *,
    dtype: str | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> Record:
    """Emit a standalone torch reference with explicit inputs and state."""
    from proofline.host.ir import physical

    with physical(target) as device:
        tape: Execution = prepare_execution(
            subject,
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
        )
        base: str = _bind_types(tape, device.constraints, dtype)
        code: str = _reference(tape, device.constraints, base)
        ast.parse(code)
        return dict(
            _signature(
                tape,
                subject,
                device.constraints,
                base,
                batch_size,
                prompt_len,
                context_len,
            ),
            kind="semantic_python",
            dtype=base,
            combined_code=code,
            combined_ast_valid=True,
            provenance="SEMANTIC_IR+TORCH_REFERENCE",
        )


def lower_semantic_to_triton(
    subject: SemanticInput,
    target: ConstraintIR,
    *,
    dtype: str | None = None,
    max_rel_error: float | None = None,
    fuse_fp8_epilogue: bool = False,
    verify_cpu: bool = True,
    package_semantics: str | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> Record:
    """Lower a linked semantic entry using the live FX path's physical backend."""
    from proofline._utils import strict_bool, strict_float
    from proofline.compiler.fx_triton_codegen import _lower_partition
    from proofline.compiler.lowering.precision import _extract_layer_precision_map
    from proofline.host.ir import physical

    strict_bool(fuse_fp8_epilogue, "fuse_fp8_epilogue")
    strict_bool(verify_cpu, "verify_cpu")
    if max_rel_error is not None:
        max_rel_error = strict_float(
            max_rel_error, "max_rel_error", min_val=0.0, exclusive_min=True
        )
    with physical(target) as device:
        cap: ConstraintIR = device.constraints
        tape: Execution = prepare_execution(
            subject,
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
        )
        base: str = _bind_types(tape, cap, dtype)
        plan: Record | None = None
        if max_rel_error is not None and any(
            n.target in ("F.linear", "F.conv2d", "matmul", "addmm") for n in tape.nodes
        ):
            from proofline.discovery.precision_ir import pareto_ir

            plan = pareto_ir(
                subject,
                cap,
                max_rel_error=max_rel_error,
                batch_size=batch_size,
                prompt_len=prompt_len,
                context_len=context_len,
            )
        precision, summary = _extract_layer_precision_map(plan, max_rel_error)
        if plan:
            for layer in plan["layers"]:
                if layer["layer"] in precision:
                    for site in layer["site_ids"]:
                        precision[f"site{site}"] = precision[layer["layer"]]
        result: Record = _lower_partition(
            tape.nodes,
            _partition(tape),
            cap,
            base,
            precision,
            summary,
            max_rel_error,
            fuse_fp8_epilogue,
            (lambda groups: _verify(tape, groups)) if verify_cpu else None,
        )
        result.update(
            _signature(tape, subject, cap, base, batch_size, prompt_len, context_len)
        )
        if package_semantics is not None:
            # Fused epilogues can change rounding relative to eager execution.
            # Keep candidate kernels available for inspection in exact packages.
            accelerated: bool = package_semantics == "numerical" and bool(
                result["summary"]["n_triton_kernels"]
            )
            result["runtime"] = "guarded_triton" if accelerated else "torch"
            result["entry_code"] = _reference(tape, cap, base) + (
                _dispatch(tape) if accelerated else ""
            )
        parity: Record = result["cpu_semantic_parity"]
        result["provenance"] = "SEMANTIC_IR+TRITON_CODEGEN"
        if not parity.get("skipped"):
            result["provenance"] += (
                "+SYNTHETIC_CPU_FP32_VERIFIED"
                if parity["verified"]
                else "+CPU_PARITY_FAILED"
            )
        return result
