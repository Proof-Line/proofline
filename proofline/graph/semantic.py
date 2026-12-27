"""Project native semantic invocations to the established host DAG and stage contracts."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from proofline._native import stage_traffic
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.hardware.formats import TRACE_TYPES, NumericFormat, format_spec

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput

Row = dict[str, Any]
_WIDTHS: dict[str, int] = {"fp16": 2, "bf16": 2, "fp32": 4, "fp64": 8}
_INTEGER: dict[str, int] = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "int32": 4,
    "uint32": 4,
    "int64": 8,
    "uint64": 8,
    "long": 8,
}


def dimensions(
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
) -> dict[str, float]:
    dims: dict[str, float] = {
        "B": batch_size,
        "T": prompt_len,
        "S": prompt_len if context_len is None else context_len,
    }
    if training:
        dims["full_logits"] = 1
    return dims


def semantic_sites(
    subject: SemanticInput,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
) -> list[Row]:
    """Ordered tensor occurrences, including repeated uses and physical storage aliases."""
    query: dict[str, float] = dimensions(batch_size, prompt_len, context_len, training)
    rows: list[Row] = subject.graph.evaluate(query)["sites"]
    return rows


def _bytes(value: Row, width: int) -> int:
    return int(value["elements"]) * _INTEGER.get(value["dtype"], width)


def _literal(value: str) -> Any:
    # Historical trace attributes are str() spellings. Only restore plain
    # values; an opaque label remains text and never becomes executable.
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, RecursionError):
        return value


def _attrs(site: Row, raw: Row, width: int, dtype: str, active: set[int]) -> Row:
    operands: list[Row] = site["inputs"]
    output: Row = site["output"]
    params: dict[int, int] = {}
    trainable: dict[int, int] = {}
    external: list[Row] = []
    shapes: list[tuple[int, ...]] = []
    first: int | None = None
    for v in operands:
        key: int = v["storage"]
        size: int = _bytes(v, width)
        if v["kind"] == "parameter":
            params[key] = max(params.get(key, 0), size)
            if v["trainable"]:
                trainable[key] = params[key]
        else:
            if first is None:
                first = key
            shapes.append(tuple(v["shape"]))
            if v["producer"] is None:
                external.append(
                    {
                        "root_id": key,
                        "bytes": size,
                        "shape": shapes[-1],
                        "is_model_input": v["kind"] == "argument",
                        "is_buffer": v["kind"] == "buffer",
                        "carries_grad": key in active,
                        "is_diff_dtype": v["dtype"] not in _INTEGER,
                        "dtype": v["dtype"] or dtype,
                        "byte_range": None,
                        "view_sig": None,
                    }
                )
    attrs: Row = {}
    for name, value in site["attributes"].items():
        if name.startswith("trace.") or name in {
            "dim",
            "dims",
            "alpha",
            "beta",
            "scale",
            "is_causal",
            "enable_gqa",
            "dropout_p",
            "eps",
            "epsilon",
            "normalized_shape",
            "stride",
            "padding",
            "groups",
            "kernel_size",
            "approximate",
            "keepdim",
            "axis",
            "value",
            "other",
            "exponent",
            "min",
            "max",
        }:
            attrs[name.removeprefix("trace.")] = _literal(value)
    attrs.update(raw)
    for name in (
        "m",
        "n",
        "k",
        "batch",
        "h_q",
        "h_kv",
        "n_q",
        "n_kv",
        "d_qk",
        "d_v",
        "d_head",
        "b_heads",
    ):
        if name in raw:
            attrs[name] = int(raw[name])
    if attrs.get("dim") == -1 or (shapes and attrs.get("dim") == len(shapes[0]) - 1):
        attrs["is_last_dim"] = True
    if isinstance(attrs.get("normalized_shape"), int):
        attrs["normalized_shape"] = (attrs["normalized_shape"],)
    if site["kind"] == "conv" and len(operands) >= 2 and len(output["shape"]) == 4:
        b, c, h, w = output["shape"]
        weight: list[int] = operands[1]["shape"]
        if len(weight) == 4 and len(operands[0]["shape"]) == 4:
            attrs.update(
                batch=b,
                c_in=operands[0]["shape"][1],
                c_out=c,
                h_out=h,
                w_out=w,
                kh=weight[-2],
                kw=weight[-1],
            )
    if site["kind"] == "sdpa":
        attrs["has_attn_mask"] = any(v["role"] == "attn_mask" for v in operands)
    # Embedding and top-k routed stores occupy full memory but each call
    # can read only a fraction of those stores.
    reads: int = int(site["weight_reads"] * width)
    full: int = sum(params.values())
    if reads < full:
        params = {k: int(n * reads / full) for k, n in params.items()}
    attrs.update(
        semantic_site=site["name"],
        semantic_term=site["term"],
        semantic_function=site["function"],
        receiver=site["receiver"],
        is_linear=site["op"] == "linear",
        has_bias=any(v["role"] == "bias" for v in operands)
        or site["op"] in {"addmm", "baddbmm"},
        input_parents=tuple(v["producer"] for v in operands),
        in_shapes=tuple(tuple(v["shape"]) for v in operands),
        out_shape=tuple(output["shape"]),
        out_bytes=_bytes(output, width),
        out_dtype=output["dtype"] or dtype,
        output_root_ids=(output["storage"],),
        out_root_id=output["storage"],
        external_inputs=external,
        input_act_shapes=tuple(shapes),
        input_root_id=first,
        input_root_sig=(first, None, None) if first is not None else None,
        param_root_ids=tuple(params),
        param_root_bytes=params,
        param_bytes=sum(params.values()),
        trainable_param_root_ids=tuple(trainable),
        trainable_param_root_bytes=trainable,
        has_trainable_param=bool(trainable),
        weight_requires_grad=bool(trainable),
        any_act_carries_grad=any(
            v["kind"] != "parameter" and v["storage"] in active for v in operands
        ),
        operand_view_mutated=tuple(False for _ in operands),
        operand_is_param=tuple(v["kind"] == "parameter" for v in operands),
        operand_is_buffer=tuple(v["kind"] == "buffer" for v in operands),
        operand_carries_grad=tuple(v["storage"] in active for v in operands),
        operand_trainable_param=tuple(
            v["kind"] == "parameter" and v["trainable"] for v in operands
        ),
        operand_is_diff_dtype=tuple(v["dtype"] not in _INTEGER for v in operands),
        operand_dtypes=tuple(v["dtype"] or dtype for v in operands),
        operand_bytes=tuple(_bytes(v, width) for v in operands),
        operand_root_ids=tuple(v["storage"] for v in operands),
        operand_roles=tuple(v["role"] for v in operands),
        operand_names=tuple(v["name"] for v in operands),
    )
    return attrs


def _summary(nodes: list[OpNode], outputs: list[Row], width: int, views: int) -> Row:
    reads: list[stage_traffic.StageRead] = []
    returned: list[dict[int, int]] = [{} for _ in nodes]
    rec: dict[str, dict[str, float]] = {}
    for node in nodes:
        record: dict[str, float] = rec.setdefault(
            node.name, {"count": 0, "flops": 0.0, "bytes": 0.0}
        )
        record["count"] += 1
        record["flops"] += node.W_fwd
        record["bytes"] += node.Q_fwd
        a: Row = node.attrs
        for key, amount, parent, parameter in zip(
            a["operand_root_ids"],
            a["operand_bytes"],
            a["input_parents"],
            a["operand_is_param"],
            strict=True,
        ):
            if parameter:
                amount = a["param_root_bytes"][key]
            reads.append(
                (
                    node.id,
                    amount,
                    (
                        key,
                        amount,
                        parent,
                        parameter,
                        (0, amount) if parameter else None,
                        None,
                    ),
                )
            )
    for port in outputs:
        if port["producer"] is not None:
            returned[port["producer"]][port["storage"]] = _bytes(port, width)
    traffic: stage_traffic.StageTraffic = stage_traffic.account_stages(reads, returned)
    return {
        "n_nodes": len(nodes),
        "n_ops": len(nodes) + views,
        "n_kernels": len(nodes),
        "n_view_ops": views,
        "rec": rec,
        "stages": [(n.W_fwd, n.Q_fwd) for n in nodes],
        "stage_serial_steps": [n.tau_fwd for n in nodes],
        "stage_bwd_ratios": [
            (n.W_bwd_dx + n.W_bwd_dw) / n.W_fwd if n.W_fwd else 0.0 for n in nodes
        ],
        "stage_l2_hits": traffic.cache_hits,
        "unique_param_bytes": traffic.unique_parameters,
        "max_param_reuse": traffic.max_reuse,
        "max_stage_act_bytes": traffic.peak_activations,
        "Q_min_io_bytes": sum(traffic.external_inputs.values())
        + sum(_bytes(x, width) for x in outputs),
        "host_sync_ops": {},
    }


def semantic_dag(
    subject: SemanticInput,
    dtype: str,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
    input_requires_grad: bool | Sequence[bool] | None = None,
) -> ComputeDAG:
    """Materialize the standard DAG at execution width. Storage scaling happens once in compile_dag."""
    spec: NumericFormat | None = format_spec(dtype)
    if spec is None:
        raise ValueError(f"Unknown semantic graph dtype {dtype!r}")
    trace: str = TRACE_TYPES[spec.trace_dtype]
    width: int = _WIDTHS[spec.trace_dtype]
    flags: list[bool] = (
        [input_requires_grad]
        if isinstance(input_requires_grad, bool)
        else list(input_requires_grad or ())
    )
    data: Row = subject.graph.project(
        dimensions(batch_size, prompt_len, context_len, training), width, flags
    )
    inputs: list[Row] = data["inputs"]
    outputs: list[Row] = data["outputs"]
    state: list[Row] = data["state"]
    params: list[Row] = [v for v in state if v["kind"] == "parameter"]
    trainable: list[Row] = [v for v in params if v["trainable"]]
    active: set[int] = {v["storage"] for v in trainable}
    for i, v in enumerate(inputs):
        if (flags[min(i, len(flags) - 1)] if flags else not trainable) and v[
            "dtype"
        ] not in _INTEGER:
            active.add(v["storage"])
    nodes: list[OpNode] = []
    views: int = 0
    for site, raw, grad in zip(
        data["sites"], data["nodes"], data["gradients"], strict=True
    ):
        attrs: Row = _attrs(site, raw.pop("attrs"), width, trace, active)
        nodes.append(
            OpNode(
                name=site["op"],
                kind=site["kind"],
                attrs=attrs,
                compute_dtype=trace,
                **raw,
            )
        )
        if grad:
            active.add(site["output"]["storage"])
        views += sum(len(v["views"]) for v in site["inputs"])
    leading: int = batch_size
    if not subject.graph.dynamic_batch and inputs and inputs[0]["shape"]:
        leading = inputs[0]["shape"][0]
    output_ids: list[int] = list(
        dict.fromkeys(v["producer"] for v in outputs if v["producer"] is not None)
    )
    error: str = subject.graph.error
    notes: Row = {
        "semantic_revision": subject.revision,
        "trace_width": width,
        "dtype_key": spec.name,
        "dtype": trace,
        "batch_size": leading,
        "dynamic_batch": subject.graph.dynamic_batch,
        "dynamic_prompt": subject.graph.dynamic_prompt,
        "n_view_ops": views,
        "stage_summary": _summary(nodes, outputs, width, views),
        "param_elements": sum(v["elements"] for v in params),
        "trainable_elements": sum(v["elements"] for v in trainable),
        "n_param_tensors": len(params),
        "n_trainable_tensors": len(trainable),
        "max_param_elements": max((v["elements"] for v in params), default=0),
        "buffer_bytes": sum(_bytes(v, width) for v in state if v["kind"] == "buffer"),
        "external_input_bytes": sum(_bytes(v, width) for v in inputs),
        "input_grad_policy": "explicit"
        if flags
        else "params_only"
        if trainable
        else "all",
        "has_grad_boundary": True,
        "output_node_ids": output_ids,
        "diff_output_node_ids": [i for i in output_ids if data["gradients"][i]],
        "model_outputs": [
            {
                "node_id": v["producer"],
                "root_id": v["storage"],
                "shape": tuple(v["shape"]),
                "bytes": _bytes(v, width),
                "dtype": v["dtype"] or trace,
                "carries_grad": v["storage"] in active,
                "is_model_input": v["kind"] == "argument",
            }
            for v in outputs
        ],
        "trace_status": "partial" if error else "complete",
        "trace_error": error or None,
        "warnings": [f"Partial trace: {error}"] if error else [],
    }
    return ComputeDAG(
        name=subject.graph.name,
        nodes=nodes,
        dtype=trace,
        notes=notes,
        **data["boundary"],
    )
