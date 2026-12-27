"""ONNX protobuf reader and graph lowering without a framework runtime."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod as _prod
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.config import Catalog, settings
from proofline.graph.phase import Phase
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.host.ir import BoundTarget, SemanticInput, physical

if TYPE_CHECKING:
    from proofline.engine.expression import Expression
    from proofline.hardware.constraints import ConstraintIR


def _pb_read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7
        if shift > 70:
            raise ValueError("malformed protobuf varint")
    raise ValueError("truncated protobuf varint")


def _pb_iter_fields(buf: memoryview) -> list[tuple[int, int, Any]]:
    pos = 0
    n = len(buf)
    out: list[tuple[int, int, Any]] = []
    while pos < n:
        tag, pos = _pb_read_varint(buf, pos)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _pb_read_varint(buf, pos)
            out.append((field_no, wire_type, val))
        elif wire_type == 1:
            if pos + 8 > n:
                raise ValueError("truncated 64-bit protobuf field")
            out.append((field_no, wire_type, bytes(buf[pos : pos + 8])))
            pos += 8
        elif wire_type == 2:
            ln, pos = _pb_read_varint(buf, pos)
            if pos + ln > n:
                raise ValueError("truncated length-delimited protobuf field")
            out.append((field_no, wire_type, buf[pos : pos + ln]))
            pos += ln
        elif wire_type == 5:
            if pos + 4 > n:
                raise ValueError("truncated 32-bit protobuf field")
            out.append((field_no, wire_type, bytes(buf[pos : pos + 4])))
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
    return out


_ONNX_DTYPE_BYTES = {
    1: 4.0,  # FLOAT
    2: 1.0,  # UINT8
    3: 1.0,  # INT8
    5: 2.0,  # INT16
    6: 4.0,  # INT32
    7: 8.0,  # INT64
    10: 2.0,  # FLOAT16
    11: 8.0,  # DOUBLE
    16: 2.0,  # BFLOAT16
    17: 1.0,  # FLOAT8E4M3FN
    19: 1.0,  # FLOAT8E5M2
}


_TYPES: dict[int, str] = {
    1: "fp32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "fp16",
    11: "fp64",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bf16",
    17: "float8_e4m3fn",
    18: "float8_e4m3fnuz",
    19: "float8_e5m2",
    20: "float8_e5m2fnuz",
    21: "uint4",
    22: "int4",
    23: "float4_e2m1",
}
_WIDTHS: dict[str, float] = {_TYPES[k]: v for k, v in _ONNX_DTYPE_BYTES.items()}


@dataclass(frozen=True)
class TensorType:
    shape: tuple[int | str, ...]
    dtype: str

    def concrete(self, batch: int) -> tuple[tuple[int, ...], float]:
        dims: tuple[int, ...] = tuple(
            int(axis) if str(axis).isdigit() else (batch if index == 0 else 1)
            for index, axis in enumerate(self.shape)
        )
        return dims, _WIDTHS.get(self.dtype, 4.0)


def _pb_parse_tensor_shape(buf: memoryview) -> tuple[int | str, ...]:
    dims: list[int | str] = []
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:
            dim_v: int | str = "?"
            for dfno, dwtype, dval in _pb_iter_fields(val):
                if dfno == 1 and dwtype == 0:
                    dim_v = max(1, int(dval))
                elif dfno == 2 and dwtype == 2:
                    dim_v = bytes(dval).decode("utf-8", errors="replace") or "?"
            dims.append(dim_v)
    return tuple(dims)


def _pb_parse_value_info(buf: memoryview) -> tuple[str, TensorType]:
    name: str = ""
    shape: tuple[int | str, ...] = ()
    dtype_id: int = 1
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif fno == 2 and wtype == 2:  # TypeProto
            for tfno, twtype, tval in _pb_iter_fields(val):
                if tfno == 1 and twtype == 2:  # TensorTypeProto
                    for ttfno, ttwtype, ttval in _pb_iter_fields(tval):
                        if ttfno == 1 and ttwtype == 0:
                            dtype_id = int(ttval)
                        elif ttfno == 2 and ttwtype == 2:
                            shape = _pb_parse_tensor_shape(ttval)
    return name, TensorType(shape, _TYPES.get(dtype_id, f"onnx_{dtype_id}"))


def _pb_parse_initializer(buf: memoryview) -> tuple[str, TensorType]:
    dims: list[int] = []
    dtype_id = 1
    name = ""
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 0:
            dims.append(max(1, int(val)))
        elif fno == 1 and wtype == 2:
            # Packed repeated int64 dims
            p = 0
            while p < len(val):
                d, p = _pb_read_varint(val, p)
                dims.append(max(1, int(d)))
        elif fno == 2 and wtype == 0:
            dtype_id = int(val)
        elif fno == 8 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
    return name, TensorType(tuple(dims), _TYPES.get(dtype_id, f"onnx_{dtype_id}"))


def _pb_parse_node(buf: memoryview) -> dict[str, Any]:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    attrs: dict[str, Any] = {}
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:
            inputs.append(bytes(val).decode("utf-8", errors="replace"))
        elif fno == 2 and wtype == 2:
            outputs.append(bytes(val).decode("utf-8", errors="replace"))
        elif fno == 3 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif fno == 4 and wtype == 2:
            op_type = bytes(val).decode("utf-8", errors="replace")
        elif fno == 5 and wtype == 2:
            a_name = ""
            a_int: int | str | None = None
            a_ints: list[int] = []
            for afno, awtype, aval in _pb_iter_fields(val):
                if afno == 1 and awtype == 2:
                    a_name = bytes(aval).decode("utf-8", errors="replace")
                elif afno == 3 and awtype == 0:
                    a_int = int(aval)
                elif afno == 4 and awtype == 2:
                    a_int = bytes(aval).decode("utf-8", errors="replace")
                # AttributeProto.ints is field 8; field 7 holds repeated floats.
                elif afno == 8 and awtype == 0:
                    a_ints.append(int(aval))
                elif afno == 8 and awtype == 2:
                    p = 0
                    while p < len(aval):
                        iv, p = _pb_read_varint(aval, p)
                        a_ints.append(int(iv))
            if a_name:
                attrs[a_name] = a_ints if a_ints else a_int
    return {
        "name": name or op_type,
        "op_type": op_type,
        "inputs": inputs,
        "outputs": outputs,
        "attrs": attrs,
    }


def inspect_onnx_file(
    path: str | Path | SemanticInput | Mapping[str, Any], *, batch_override: int = 1
) -> dict[str, Any]:
    """Parse an `.onnx` model file with pure stdlib protobuf decoding (zero `onnx` package required)."""
    summary: dict[str, Any] = onnx_input(path).summary(batch_override)
    if isinstance(path, SemanticInput):
        from copy import deepcopy

        # The inspection result is editable; its nodes must not mutate
        # the bound graph retained by an existing semantic input.
        summary["_nodes"] = deepcopy(summary["_nodes"])
    return summary


@dataclass(frozen=True)
class OnnxGraph:
    path: str
    name: str
    version: int
    producer: str
    nodes: list[dict[str, Any]]
    inputs: dict[str, TensorType]
    initializers: dict[str, TensorType]
    outputs: dict[str, TensorType]
    values: dict[str, TensorType]
    rules: Mapping[str, _Operator] | None = None

    def summary(self, batch: int) -> dict[str, Any]:
        initializers = {k: v.concrete(batch) for k, v in self.initializers.items()}
        shapes = {
            k: v.concrete(batch)
            for k, v in {
                **self.initializers,
                **self.inputs,
                **self.values,
                **self.outputs,
            }.items()
        }
        op_hist: dict[str, int] = {}
        for nd in self.nodes:
            ot = nd["op_type"]
            op_hist[ot] = op_hist.get(ot, 0) + 1
        return {
            "path": self.path,
            "graph_name": self.name,
            "ir_version": self.version,
            "producer": self.producer,
            "n_nodes": len(self.nodes),
            "n_initializers": len(initializers),
            "total_params": sum(_prod(sh) for sh, _ in initializers.values()),
            "total_param_bytes": sum(
                round(_prod(sh) * eb) for sh, eb in initializers.values()
            ),
            "inputs": {k: list(v.concrete(batch)[0]) for k, v in self.inputs.items()},
            "outputs": {k: list(v.concrete(batch)[0]) for k, v in self.outputs.items()},
            "op_histogram": op_hist,
            "_nodes": self.nodes,
            "_initializers": initializers,
            "_value_shapes": shapes,
        }


def onnx_input(path: str | Path | SemanticInput | Mapping[str, Any]) -> OnnxGraph:
    if isinstance(path, (SemanticInput, Mapping)):
        projection = SemanticInput.coerce(path)._interchange
        if not isinstance(projection, OnnxGraph):
            raise ValueError("Expected ONNX Semantic IR")  # noqa: TRY004 - mismatched format tag
        return projection
    return read_onnx(path)


def read_onnx(path: str | Path) -> OnnxGraph:
    """Preserve symbolic axes until a concrete query binds the graph."""
    raw = Path(path).read_bytes()
    mv = memoryview(raw)
    ir_version = 0
    producer = ""
    graph_buf: memoryview | None = None
    for fno, wtype, val in _pb_iter_fields(mv):
        if fno == 1 and wtype == 0:
            ir_version = int(val)
        elif fno == 2 and wtype == 2:
            producer = bytes(val).decode("utf-8", errors="replace")
        elif fno == 7 and wtype == 2:
            graph_buf = val
    if graph_buf is None:
        raise ValueError(f"ONNX file {path} contains no GraphProto (field 7)")

    nodes: list[dict[str, Any]] = []
    graph_name = Path(path).stem
    fields: dict[int, dict[str, TensorType]] = {5: {}, 11: {}, 12: {}, 13: {}}
    for fno, wtype, val in _pb_iter_fields(graph_buf):
        if wtype != 2:
            continue
        if fno == 1:
            nodes.append(_pb_parse_node(val))
        elif fno == 2:
            graph_name = bytes(val).decode("utf-8", errors="replace")
        elif fno in fields:
            name, tensor = (
                _pb_parse_initializer(val) if fno == 5 else _pb_parse_value_info(val)
            )
            if name:
                fields[fno][name] = tensor
    # Legacy ONNX (IR <= 3) lists initializers among graph inputs.
    inputs = {k: v for k, v in fields[11].items() if k not in fields[5]}
    return OnnxGraph(
        str(path),
        graph_name,
        ir_version,
        producer,
        nodes,
        inputs,
        fields[5],
        fields[12],
        fields[13],
        {
            key: _OPERATORS[key]
            for key in {"default", *(n["op_type"] for n in nodes)}
            if key in _OPERATORS
        },
    )


_DIMENSIONS: tuple[str, ...] = (
    "elements",
    "M",
    "N",
    "K",
    "batch",
    "sequence",
    "width",
    "input_spatial",
)


@dataclass(frozen=True)
class _Operator:
    kind: str
    shape: str
    work: Expression
    dx_ratio: float
    dw_ratio: float
    save_output: bool
    store_ratio: float
    remat_ratio: float
    weight_index: int


def _operator(name: str, row: Mapping[str, Any]) -> _Operator:
    from proofline.engine import compile_expression

    args: dict[str, Any] = dict(row)
    args["work"] = compile_expression(args["work"], _DIMENSIONS)
    op: _Operator = _Operator(**args)
    if not isinstance(op.kind, str) or not op.kind.strip():
        raise ValueError("expected a nonempty kind")
    if op.shape not in ("direct", "matmul", "conv", "conv_transpose"):
        raise ValueError(f"unknown shape rule {op.shape!r}")
    if type(op.weight_index) is not int or op.weight_index < 0:
        raise ValueError("expected nonnegative weight_index")
    if not isinstance(op.save_output, bool):
        raise TypeError("expected boolean save_output")
    for field in ("dx_ratio", "dw_ratio", "store_ratio", "remat_ratio"):
        ratio: Any = row[field]
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 0:
            raise ValueError(f"{field} must be a nonnegative finite number")
    return op


_OPERATORS: Catalog[_Operator] = Catalog("onnx", _operator)


def _convolution(
    x: tuple[int, ...],
    w: tuple[int, ...],
    attrs: Mapping[str, Any],
    transpose: bool,
) -> tuple[int, ...]:
    """Infer spatial sizes only for intermediate values missing ONNX ValueInfo."""
    rank: int = len(x) - 2
    groups: int = max(1, int(attrs.get("group", 1)))
    channels: int = w[1] * groups if transpose else w[0]
    if transpose and attrs.get("output_shape"):
        return (x[0], channels, *attrs["output_shape"])
    strides: list[int] = attrs.get("strides") or [1] * rank
    dilation: list[int] = attrs.get("dilations") or [1] * rank
    pads: list[int] = attrs.get("pads") or [0] * (2 * rank)
    extra: list[int] = attrs.get("output_padding") or [0] * rank
    if (
        len(strides) != rank
        or len(dilation) != rank
        or len(pads) != 2 * rank
        or len(extra) != rank
    ):
        raise ValueError(f"convolution attributes must match spatial rank {rank}")
    dims: list[int] = [x[0], channels]
    for i, size in enumerate(x[2:]):
        step: int = max(1, strides[i])
        kernel: int = (w[i + 2] - 1) * dilation[i] + 1
        padding: int = pads[i] + pads[i + rank]
        if attrs.get("auto_pad") in ("SAME_UPPER", "SAME_LOWER"):
            dim: int = size * step if transpose else (size + step - 1) // step
        elif transpose:
            dim = step * (size - 1) + extra[i] + kernel - padding
        else:
            dim = (size + padding - kernel) // step + 1
        dims.append(max(1, dim))
    return tuple(dims)


def _dimensions(
    op: _Operator,
    inputs: list[tuple[int, ...]],
    output: tuple[int, ...],
    attrs: Mapping[str, Any],
) -> tuple[tuple[int, ...], dict[str, int], tuple[int, ...]]:
    x: tuple[int, ...] = inputs[0] if inputs else ()
    w: tuple[int, ...] = (
        inputs[op.weight_index] if op.weight_index < len(inputs) else ()
    )
    meta: dict[str, int] = {}
    if op.shape == "matmul" and x and w:
        lhs: tuple[int, ...] = (1, *x) if len(x) == 1 else x
        rhs: tuple[int, ...] = (*w, 1) if len(w) == 1 else w
        m, k = lhs[-2:] if not attrs.get("transA") else lhs[-2:][::-1]
        n: int = rhs[-2] if attrs.get("transB") else rhs[-1]
        # Batch axes broadcast independently of the trailing matrix dimensions.
        rank: int = max(len(lhs), len(rhs)) - 2
        axes: tuple[int, ...] = tuple(
            max(a, b)
            for a, b in zip(
                (1,) * (rank + 2 - len(lhs)) + lhs[:-2],
                (1,) * (rank + 2 - len(rhs)) + rhs[:-2],
            )
        )
        meta = {"M": _prod(axes) * m, "N": n, "K": k}
        if not output:
            output = axes + ((m,) if len(x) > 1 else ()) + ((n,) if len(w) > 1 else ())
    elif op.shape in ("conv", "conv_transpose") and len(x) >= 3 and len(x) == len(w):
        groups: int = max(1, int(attrs.get("group", 1)))
        output = output or _convolution(x, w, attrs, op.shape == "conv_transpose")
        if len(output) >= 2:
            meta = {
                "M": output[0] * _prod(output[2:]),
                "N": output[1],
                "K": (x[1] // groups) * _prod(w[2:]),
            }
    elif not output:
        output = x
    batch: int = x[0] if len(x) >= 3 else 1
    sequence: int = x[-2] if len(x) >= 2 else 1
    width: int = x[-1] if x else 1
    dimensions: tuple[int, ...] = (
        _prod(output),
        meta.get("M", 0),
        meta.get("N", 0),
        meta.get("K", 0),
        batch,
        sequence,
        width,
        _prod(x[2:]),
    )
    return output, meta, dimensions


def analyze_onnx_file(
    path: str | Path | SemanticInput | Mapping[str, Any],
    gpu: GPU | str | ConstraintIR | None = None,
    *,
    dtype: str | None = None,
    batch_override: int = 1,
    phase: str = "forward",
) -> dict[str, Any]:
    """Trace an `.onnx` model into a `ComputeDAG` and compute Roofline + 5-wall microarch bounds (zero GPU)."""
    graph: OnnxGraph = onnx_input(path)
    return analyze_onnx_graph(
        graph, gpu, dtype=dtype, batch_override=batch_override, phase=phase
    )


def analyze_onnx_graph(
    graph: OnnxGraph,
    gpu: GPU | str | ConstraintIR | None = None,
    *,
    dtype: str | None = None,
    batch_override: int = 1,
    phase: str = "forward",
) -> dict[str, Any]:
    with physical(gpu) as target:
        return price_onnx(
            graph, target, dtype=dtype, batch_override=batch_override, phase=phase
        )


def price_onnx(
    graph: OnnxGraph,
    target: BoundTarget,
    *,
    dtype: str | None,
    batch_override: int,
    phase: str = "forward",
) -> dict[str, Any]:
    """Project a resolved ONNX program onto a pinned execution layout."""
    from proofline.graph.bounds import evaluate_dag_bounds
    from proofline.graph.ir import ComputeDAG, OpNode
    from proofline.hardware.formats import NumericFormat, format_spec
    from proofline.hardware.microarch import evaluate_microarch_dag

    if dtype is None:
        dtype = settings("analysis")["dtype"]
    device: GPU = target.gpu
    info = graph.summary(batch_override)
    shapes: dict[str, tuple[tuple[int, ...], float]] = dict(info["_value_shapes"])
    inits = info["_initializers"]
    # A packed initializer and its views keep the weight layout. This DAG
    # already carries physical bytes, including every read of shared weights.
    fmt: NumericFormat | None = format_spec(dtype)
    weight_width: float = dtype_bytes(dtype)
    b_dt: float = fmt.activation_bytes if fmt else weight_width
    parameters: set[str] = set(inits)

    op_nodes: list[OpNode] = []
    producer_of: dict[str, int] = {}
    n_views = 0

    operators = _OPERATORS if graph.rules is None else graph.rules
    estimated: dict[str, str] = {}
    for nd in info["_nodes"]:
        ot = str(nd["op_type"])
        in_names = [x for x in nd["inputs"] if x]
        out_names = [x for x in nd["outputs"] if x]
        attrs = nd["attrs"]

        if ot in operators:
            op: _Operator = operators[ot]
        else:
            op = operators["default"]
            estimated[ot] = "onnx.default"
        if op.kind == "view":
            n_views += 1
            if in_names and in_names[0] in shapes and out_names:
                shapes[out_names[0]] = shapes.get(out_names[0], shapes[in_names[0]])
                if in_names[0] in parameters:
                    parameters.update(out_names)
                if in_names[0] in producer_of:
                    producer_of[out_names[0]] = producer_of[in_names[0]]
            continue

        in_shapes = [shapes.get(nm, ((1,), b_dt))[0] for nm in in_names]
        # Shape propagation fallback when intermediate ValueInfo is missing
        out_sh = shapes.get(out_names[0], ((), b_dt))[0] if out_names else ()
        out_sh, op_meta, dimensions = _dimensions(op, in_shapes, out_sh, attrs)
        flops: float = op.work.evaluate(dimensions)
        if not math.isfinite(flops) or flops < 0:
            raise ValueError(f"onnx.{ot}: invalid work {flops} for {dimensions}")
        if out_names and out_sh:
            shapes[out_names[0]] = (out_sh, b_dt)

        in_bytes = 0.0
        param_bytes = 0.0
        for nm in in_names:
            sh_i, _eb = shapes.get(nm, ((1,), b_dt))
            elements: int = _prod(sh_i)
            if nm in parameters:
                param_bytes += elements * weight_width
            else:
                in_bytes += elements * b_dt
        out_bytes = float(_prod(out_sh)) * b_dt if out_sh else 0.0

        preds = tuple(sorted({producer_of[nm] for nm in in_names if nm in producer_of}))
        node_id = len(op_nodes)
        q_fwd = in_bytes + param_bytes + out_bytes
        act_save: float = out_bytes if op.save_output else 0.0
        op_nodes.append(
            OpNode(
                id=node_id,
                name=f"onnx.{ot}",
                kind=op.kind,
                W_fwd=flops,
                W_bwd_dx=flops * op.dx_ratio,
                W_bwd_dw=flops * op.dw_ratio if param_bytes > 0 else 0.0,
                Q_fwd=q_fwd,
                Q_bwd_store=q_fwd * op.store_ratio,
                Q_bwd_remat=q_fwd * op.remat_ratio,
                act_save_bytes=act_save,
                parents=preds,
                attrs=op_meta,
            )
        )
        for nm in out_names:
            producer_of[nm] = node_id

    dag = ComputeDAG(
        name=info["graph_name"],
        dtype=dtype,
        nodes=op_nodes,
        input_bytes=sum(float(_prod(sh)) * b_dt for sh in info["inputs"].values()),
        output_bytes=sum(float(_prod(sh)) * b_dt for sh in info["outputs"].values()),
        param_bytes=float(info["total_params"]) * weight_width,
    )
    ev_phase: str = Phase.parse(phase).value
    bnds = evaluate_dag_bounds(dag, device, phase=ev_phase)
    uarch = evaluate_microarch_dag(dag, device, phase=ev_phase)
    return {
        "model": info["graph_name"],
        "format": "onnx",
        "device": device.name,
        "dtype": dtype,
        "n_nodes": info["n_nodes"],
        "n_compute_nodes": len(op_nodes),
        "n_view_nodes": n_views,
        "total_params": info["total_params"],
        "inputs": info["inputs"],
        "outputs": info["outputs"],
        "op_histogram": info["op_histogram"],
        "W_GFLOP_raw": float(bnds["W_tot_GFLOP"]),
        "Q_min_MB_raw": float(bnds["Q_min_io_MB"]),
        "T_abs_floor_us_raw": float(bnds["T_abs_floor_us"]),
        "T_microarch_us_raw": float(uarch["T_microarch_floor_us"]),
        "wave_efficiency_raw": float(uarch["wave_efficiency"]),
        "W_GFLOP": round(float(bnds["W_tot_GFLOP"]), 4),
        "Q_min_MB": round(float(bnds["Q_min_io_MB"]), 4),
        "T_abs_floor_us": round(float(bnds["T_abs_floor_us"]), 3),
        "T_microarch_us": round(float(uarch["T_microarch_floor_us"]), 3),
        "wave_efficiency": round(float(uarch["wave_efficiency"]), 4),
        "dominant_wall": uarch["dominant_wall"],
        "fits_vram": bool(uarch["fits_in_vram"]),
        "dag": dag,
        "auto_inferred_ops": estimated,
        "runtime_caveats": [
            f"ONNX operator {name} estimated with the default cost rule."
            for name in estimated
        ],
    }
