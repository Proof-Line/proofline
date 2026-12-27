"""Project native semantic invocations to the established host DAG and stage contracts."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.storage import storage_layout
from proofline.hardware.formats import TRACE_TYPES, NumericFormat, format_spec

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput

Row = dict[str, Any]
_WIDTHS: dict[str, int] = {"fp16": 2, "bf16": 2, "fp32": 4, "fp64": 8}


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


def _literal(value: str) -> Any:
    # Historical trace attributes are str() spellings. Only restore plain
    # values; an opaque label remains text and never becomes executable.
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, RecursionError):
        return value


def _attrs(site: Row, raw: Row, dtype: str, active: set[int]) -> Row:
    operands: list[Row] = site["inputs"]
    output: Row = site["output"]
    params: dict[int, float] = {}
    trainable: dict[int, float] = {}
    external: list[Row] = []
    shapes: list[tuple[int, ...]] = []
    first: int | None = None
    for v in operands:
        key: int = v["storage"]
        size: float = v["bytes"]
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
                        "is_diff_dtype": v["differentiable"],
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
    parameter_elements: float = sum(
        v["elements"] for v in operands if v["kind"] == "parameter"
    )
    ratio: float = (
        site["weight_reads"] / parameter_elements if parameter_elements else 0.0
    )
    reads: float = sum(v["bytes"] for v in operands if v["kind"] == "parameter") * ratio
    if ratio < 1:
        params = {k: n * ratio for k, n in params.items()}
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
        out_bytes=output["bytes"],
        primary_out_bytes=output["bytes"],
        act_in_bytes=sum(v["bytes"] for v in operands if v["kind"] != "parameter"),
        eval_param_only=bool(params and not shapes),
        has_external_input=bool(external),
        out_dtype=output["dtype"] or dtype,
        output_root_ids=(output["storage"],),
        out_root_id=output["storage"],
        external_inputs=external,
        input_act_shapes=tuple(shapes),
        input_root_id=first,
        input_root_sig=(first, None, None) if first is not None else None,
        param_root_ids=tuple(params),
        param_root_bytes=params,
        param_bytes=reads,
        weight_reads=site["weight_reads"],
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
        operand_is_diff_dtype=tuple(v["differentiable"] for v in operands),
        operand_dtypes=tuple(v["dtype"] or dtype for v in operands),
        operand_bytes=tuple(v["bytes"] for v in operands),
        operand_root_ids=tuple(v["storage"] for v in operands),
        operand_roles=tuple(v["role"] for v in operands),
        operand_names=tuple(v["name"] for v in operands),
    )
    return attrs


def _summary(nodes: list[OpNode], outputs: list[Row], views: int) -> Row:
    # Each semantic site is one stage, unlike fused trace stages. Coverage is
    # per storage, but Q_fwd includes every operand, even w @ w. Keep fractional
    # byte widths through the entire model instead of rounding individual reads.
    external: dict[int, float] = {}
    parameters: dict[int, float] = {}
    visits: dict[int, int] = {}
    hits: list[float] = []
    peak: float = 0.0
    rec: dict[str, dict[str, float]] = {}
    for node in nodes:
        record: dict[str, float] = rec.setdefault(
            node.name, {"count": 0, "flops": 0.0, "bytes": 0.0}
        )
        record["count"] += 1
        record["flops"] += node.W_fwd
        record["bytes"] += node.Q_fwd
        a: Row = node.attrs
        hits.append(0.0)
        live: dict[int, float] = {a["out_root_id"]: a["out_bytes"]}
        for key, amount, parameter in zip(
            a["operand_root_ids"],
            a["operand_bytes"],
            a["operand_is_param"],
            strict=True,
        ):
            if not parameter:
                live[key] = max(live.get(key, 0.0), amount)
        peak = max(peak, sum(live.values()))
        for value in a["external_inputs"]:
            key = value["root_id"]
            external[key] = max(external.get(key, 0.0), value["bytes"])
        for key, amount in a["param_root_bytes"].items():
            seen: float = parameters.get(key, 0.0)
            hits[-1] += min(seen, amount)
            parameters[key] = max(seen, amount)
            visits[key] = visits.get(key, 0) + 1
    unique: float = sum(parameters.values())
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
        "stage_l2_hits": hits,
        "unique_param_bytes": unique,
        "max_param_reuse": max(visits.values(), default=0),
        "max_stage_act_bytes": peak,
        "Q_min_io_bytes": sum(external.values())
        + unique
        + sum(x["bytes"] for x in outputs if x["producer"] is not None),
        "host_sync_ops": {},
    }


def _restore_stages(data: Row, notes: Row, nodes: list[OpNode]) -> None:
    """Retain the observed stage partition, projecting only its floating storage."""
    if "observed_stages" in data:
        observation: Row = _literal(data["observed_stages"])
    elif "stage_summary" in data:
        observation = {
            "summary": _literal(data["stage_summary"]),
            "width": float(data["stage_width"]),
        }
    else:
        return
    original: Row = observation["summary"]
    if not isinstance(original, dict) or original.get("n_nodes") != len(nodes):
        return
    # Stage ids are available in current captures. Recover the historical
    # pointwise epilogue rule for older samples with several ops per stage.
    count: int = len(original["stages"])
    stage_ids: list[int] = []
    next_stage: int = 0
    for node in nodes:
        stage: int | None = node.attrs.get("stage_index")
        if stage is None:
            if count < len(nodes) and node.kind == "pointwise" and node.parents:
                stage = max(stage_ids[parent] for parent in node.parents)
            else:
                stage = next_stage
        if not 0 <= stage < count:
            return
        stage_ids.append(stage)
        next_stage = max(next_stage, stage + 1)

    # Count escaped fixed-width roots once on each side of a stage cut.
    # Ephemeral tuple results belong to unfused traffic, not that cut.
    fixed: list[dict[int, float]] = [{} for _ in range(count)]
    params: list[dict[int, float]] = [{} for _ in range(count)]
    external: dict[int, float] = {}

    def touch(roots: dict[int, float], key: int, amount: float) -> None:
        roots[key] = max(roots.get(key, 0.0), amount)

    for node, site, sid in zip(nodes, data["sites"], stage_ids, strict=True):
        for key, amount in node.attrs["param_root_bytes"].items():
            touch(params[sid], key, amount)
        for operand in site["inputs"]:
            if operand["differentiable"] or operand["kind"] == "parameter":
                continue
            parent: int | None = operand["producer"]
            key, amount = operand["storage"], operand["bytes"]
            if parent is None:
                touch(external, key, amount)
            elif stage_ids[parent] == sid:
                continue
            else:
                touch(fixed[stage_ids[parent]], key, amount)
            touch(fixed[sid], key, amount)
    returned: dict[int, float] = {}
    for value in data["outputs"]:
        if value["producer"] is not None and not value["differentiable"]:
            touch(fixed[stage_ids[value["producer"]]], value["storage"], value["bytes"])
            touch(returned, value["storage"], value["bytes"])

    weight, activation = notes["physical_storage"]
    width: float = observation["width"]
    weight_scale: float = weight / width
    activation_scale: float = activation / width

    def project(traffic: float, raw_weights: float, fixed_bytes: float) -> float:
        return (
            raw_weights * weight_scale
            + fixed_bytes
            + max(0.0, traffic - raw_weights - fixed_bytes) * activation_scale
        )

    stages: list[tuple[float, float]] = []
    peak: float = 0.0
    for index, (work, traffic) in enumerate(original["stages"]):
        raw_weights: float = sum(params[index].values()) / weight_scale
        storage: float = project(traffic, raw_weights, sum(fixed[index].values()))
        stages.append((work, storage))
        peak = max(peak, storage - raw_weights * weight_scale)
    unique: float = original["unique_param_bytes"]
    notes["observed_stages"] = observation
    notes["stage_summary"] = {
        **original,
        "stages": stages,
        "unfused_bytes": sum(node.Q_fwd for node in nodes),
        "stage_l2_hits": [n * weight_scale for n in original["stage_l2_hits"]],
        "unique_param_bytes": unique * weight_scale,
        "max_stage_act_bytes": peak,
        "Q_min_io_bytes": project(
            original["Q_min_io_bytes"],
            unique,
            sum(external.values()) + sum(returned.values()),
        ),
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
    """Project the semantic graph at physical widths once, including its operand metadata."""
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
        dimensions(batch_size, prompt_len, context_len, training),
        spec.activation_bytes,
        flags,
        spec.storage_bytes,
    )
    inputs: list[Row] = data["inputs"]
    outputs: list[Row] = data["outputs"]
    state: list[Row] = data["state"]
    params: list[Row] = [v for v in state if v["kind"] == "parameter"]
    trainable: list[Row] = [v for v in params if v["trainable"]]
    active: set[int] = {v["storage"] for v in trainable}
    for v, grad in zip(inputs, data["input_gradients"], strict=True):
        if grad:
            active.add(v["storage"])
    nodes: list[OpNode] = []
    views: int = 0
    for site, raw, grad in zip(
        data["sites"], data["nodes"], data["gradients"], strict=True
    ):
        attrs: Row = _attrs(site, raw.pop("attrs"), trace, active)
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
        "semantic_interface": {
            name: [{"shape": v["shape"], "dtype": v["dtype"]} for v in ports]
            for name, ports in (("inputs", inputs), ("outputs", outputs))
        },
        "trace_width": width,
        "physical_storage": (spec.storage_bytes, spec.activation_bytes),
        "physical_formats": (spec.name, *spec.aliases),
        "physical_dtype": storage_layout(dtype, trace, width).dtype,
        "dtype_key": spec.name,
        "dtype": trace,
        "batch_size": leading,
        "dynamic_batch": subject.graph.dynamic_batch,
        "dynamic_prompt": subject.graph.dynamic_prompt,
        "n_view_ops": views,
        "stage_summary": _summary(nodes, outputs, views),
        "param_elements": data["work"]["parameters"],
        "trainable_elements": sum(v["elements"] for v in trainable),
        "n_param_tensors": len(params),
        "n_trainable_tensors": len(trainable),
        "max_param_elements": max((v["elements"] for v in params), default=0),
        "buffer_bytes": sum(v["bytes"] for v in state if v["kind"] == "buffer"),
        "external_input_bytes": sum(v["bytes"] for v in inputs),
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
                "bytes": v["bytes"],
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
    observed: Row = {name: _literal(value) for name, value in data["trace"].items()}
    if observed:
        # Trace IDs belong to the source terms. View folding and linkage can
        # renumber the DAG, so translate externally visible writes by origin.
        mutated: set[int] = set(observed.pop("mutated_external_node_ids", ()))
        notes["mutated_external_node_ids"] = [
            node.id for node in nodes if node.attrs["semantic_term"] in mutated
        ]
        notes.update(observed)
        notes["stage_summary"]["host_sync_ops"] = observed.get("host_sync_ops", {})
    _restore_stages(data, notes, nodes)
    return ComputeDAG(
        name=subject.graph.name,
        nodes=nodes,
        dtype=trace,
        notes=notes,
        **data["boundary"],
    )
