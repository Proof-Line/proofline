"""Project native semantic invocations to the established host DAG and stage contracts."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.storage import price_stages, storage_layout
from proofline.graph.trace import CompleteTrace, PartialTrace
from proofline.hardware.formats import TRACE_TYPES, NumericFormat, format_spec

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput

Row = dict[str, Any]
_WIDTHS: dict[str, int] = {"fp16": 2, "bf16": 2, "fp32": 4, "fp64": 8}


def saved_graph(model: Any) -> SemanticInput | None:
    """Resolve a saved definition or an observed path. A live module can be resampled."""
    from proofline.host.frontends import trace_input
    from proofline.host.ir import SemanticInput

    if isinstance(model, (SemanticInput, Mapping, Path)):
        return SemanticInput.coerce(model)
    if isinstance(model, (ComputeDAG, CompleteTrace, PartialTrace)):
        return trace_input(model)
    return None


def graph_input(
    model: Any,
    inputs: object,
    *,
    dtype: Any,
    gpu: Any,
    **capture_options: Any,
) -> SemanticInput:
    """Translate a user-facing acquisition form into the same bound graph input."""
    from proofline.host.frontends import capture_input

    saved: SemanticInput | None = saved_graph(model)
    if saved is not None:
        return saved
    return capture_input(model, inputs, dtype=dtype, gpu=gpu, **capture_options)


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


def restore_observation(subject: SemanticInput) -> ComputeDAG | None:
    """Decode the recorded path, without inferring the operations a second time.

    source.v1 also accepts purely symbolic programs and traces with no cost
    records. Those require the ordinary linked-program projection instead.
    """
    program: Row = subject.document["program"]
    if len(program["functions"]) != 1:
        return None
    fn: Row = program["functions"][0]
    raw: Row = program.get("attributes", {})
    notes: Row = {
        key.removeprefix("trace."): _literal(value)
        for key, value in raw.items()
        if key.startswith("trace.")
    }
    if "stage_summary" not in notes and "state_manifest" not in notes:
        return None
    dtype: str = notes.get("dtype", "float32")
    costs: set[str] = {field.name for field in fields(OpNode)} - {
        "name",
        "id",
        "attrs",
        "parents",
        "compute_dtype",
    }
    nodes: list[OpNode] = []
    for term in fn["terms"]:
        recorded: Row = term.get("attributes", {})
        if "trace.W_fwd" not in recorded:
            continue
        attrs: Row = {
            key.removeprefix("trace."): _literal(value)
            for key, value in recorded.items()
            if key.startswith("trace.")
        }
        values: Row = {key: attrs.pop(key) for key in costs if key in attrs}
        if not {
            "kind",
            "W_fwd",
            "W_bwd_dx",
            "W_bwd_dw",
            "Q_fwd",
            "Q_bwd_store",
            "Q_bwd_remat",
        }.issubset(values):
            return None
        parents: tuple[int, ...] = tuple(
            dict.fromkeys(
                parent
                for parent in (
                    *attrs.get("input_parents", ()),
                    *term.get("dependencies", ()),
                )
                if parent is not None
            )
        )
        nodes.append(
            OpNode(
                id=term["id"],
                name=str(attrs.pop("operator", term["op"])),
                parents=tuple(attrs.pop("node_parents", parents)),
                attrs=attrs,
                compute_dtype=attrs.get("compute_dtype", dtype),
                **values,
            )
        )
    if notes.get("stage_summary", {}).get("n_nodes", len(nodes)) != len(nodes):
        return None
    if fn.get("attributes", {}).get("trace.scope") == "prefix":
        notes["trace_error"] = fn["attributes"].get("trace.error", "incomplete trace")
    boundary: Row = {
        key: notes.pop(key)
        for key in (
            "input_bytes",
            "output_bytes",
            "param_bytes",
            "diff_input_bytes",
            "diff_output_bytes",
            "trainable_param_bytes",
        )
        if key in notes
    }
    return ComputeDAG(
        name=fn["symbol"], nodes=nodes, dtype=dtype, notes=notes, **boundary
    )


def observation_at(subject: SemanticInput, dtype: Any) -> ComputeDAG | None:
    """Borrow a materialized semantic projection when its stored layout matches."""
    graph: ComputeDAG | None = subject._observation
    if graph is None:
        return None
    width: int | None = graph.notes.get("trace_width")
    if width is None:
        # Legacy, caller-authored graphs already state physical byte counts.
        return graph
    spec: NumericFormat | None = format_spec(dtype)
    if spec is None:
        return None
    widths: tuple[float, float] = graph.notes.get("physical_storage", (width, width))
    if (spec.storage_bytes, spec.activation_bytes) != tuple(widths):
        return None
    return graph if TRACE_TYPES[spec.trace_dtype] == graph.dtype else None


def _observed_dag(source: ComputeDAG, spec: NumericFormat) -> ComputeDAG:
    """Attach request-specific layout fields while borrowing immutable observation data."""
    dag: ComputeDAG = replace(source, notes=source.notes.copy())
    notes: Row = dag.notes
    if "trace_width" not in notes:
        return dag
    width: int = notes["trace_width"]
    notes.update(
        dtype_key=spec.name,
        physical_storage=(spec.storage_bytes, spec.activation_bytes),
        physical_formats=(spec.name, *sorted(spec.aliases)),
        physical_dtype=storage_layout(spec.name, dag.dtype, width).dtype,
        dynamic_batch=False,
        dynamic_prompt=False,
        trace_status="partial" if notes.get("trace_error") else "complete",
    )
    manifest: Row = notes.get("state_manifest", {})
    notes.update(manifest)
    notes.setdefault("param_elements", dag.param_bytes / spec.storage_bytes)
    notes.setdefault(
        "trainable_elements", dag.trainable_param_bytes / spec.storage_bytes
    )
    notes.setdefault("batch_size", 1)
    notes.setdefault("external_input_bytes", dag.input_bytes)
    notes.setdefault(
        "buffer_bytes",
        manifest.get("buffer_elements", 0) * spec.activation_bytes
        + manifest.get("fixed_buffer_bytes", 0),
    )
    if manifest and all("weight_reads" in node.attrs for node in dag.nodes):
        return dag
    # Older samples only carried per-operation parameter use.
    roots: dict[int, float] = {}
    trainable: set[int] = set()
    for i, node in enumerate(dag.nodes):
        attrs: Row = node.attrs
        if "weight_reads" not in attrs:
            if dag.nodes is source.nodes:
                dag.nodes = list(source.nodes)
            attrs = {
                **attrs,
                "weight_reads": attrs.get("param_bytes", 0.0) / spec.storage_bytes,
            }
            dag.nodes[i] = replace(node, attrs=attrs)
        for key, size in attrs.get("param_root_bytes", {}).items():
            roots[key] = max(size, roots.get(key, 0.0))
        trainable.update(attrs.get("trainable_param_root_ids", ()))
    notes.setdefault(
        "max_param_elements", max(roots.values(), default=0.0) / spec.storage_bytes
    )
    notes.setdefault("n_param_tensors", len(roots))
    notes.setdefault("n_trainable_tensors", len(trainable))
    return dag


def _attrs(
    site: Row,
    raw: Row,
    dtype: str,
    active: set[int],
    specialize: bool,
    captured: Row | None,
) -> Row:
    operands: list[Row] = site["inputs"]
    output: Row = site["output"]
    params: dict[int, float] = {}
    trainable: dict[int, float] = {}
    external: list[Row] = []
    shapes: list[tuple[int, ...]] = []
    first: int | None = None
    raw_attrs: Row = site["attributes"]
    disabled: bool = raw_attrs.get("trace.grad_enabled") == "False"
    detached: str = raw_attrs.get("trace.detached_ports", "")
    saved: tuple[bool, ...] = (
        ()
        if specialize
        else captured.get("operand_carries_grad", ())
        if captured is not None
        else _literal(raw_attrs.get("trace.operand_carries_grad", "()"))
    )
    carries: list[bool] = []
    for index, v in enumerate(operands):
        key: int = v["storage"]
        blocked: bool = index < len(detached) and detached[index] == "d"
        carries.append(
            saved[index]
            if index < len(saved)
            else (
                not disabled and not blocked and key in active and v["differentiable"]
            )
        )
        size: float = v["bytes"]
        if v["kind"] == "parameter":
            params[key] = max(params.get(key, 0), size)
            if v["trainable"] and carries[-1]:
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
                        "carries_grad": carries[-1],
                        "is_diff_dtype": v["differentiable"],
                        "dtype": v["dtype"] or dtype,
                        "byte_range": None,
                        "view_sig": None,
                    }
                )
    # A sampled path has already decoded these structured values. Reuse
    # them rather than parsing the wire representation for every query.
    attrs: Row = {} if captured is None else captured
    for name, value in site["attributes"].items():
        if (captured is None and name.startswith("trace.")) or name in {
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
    if "trace.W_fwd" not in site["attributes"]:
        attrs.setdefault("canonical_call", tuple(sorted(site["attributes"].items())))
    attrs.setdefault(
        "operand_views",
        tuple(tuple(repr(view) for view in operand["views"]) for operand in operands),
    )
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
        is_linear=attrs.get("is_linear", site["op"] == "linear"),
        has_bias=attrs.get("has_bias", False)
        or any(v["role"] == "bias" for v in operands)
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
            v["kind"] != "parameter" and carries[i] for i, v in enumerate(operands)
        ),
        operand_view_mutated=attrs.get(
            "operand_view_mutated", tuple(False for _ in operands)
        ),
        operand_is_param=tuple(v["kind"] == "parameter" for v in operands),
        operand_is_buffer=tuple(v["kind"] == "buffer" for v in operands),
        operand_carries_grad=tuple(carries),
        operand_trainable_param=tuple(
            v["kind"] == "parameter" and carries[i] for i, v in enumerate(operands)
        ),
        operand_is_diff_dtype=tuple(v["differentiable"] for v in operands),
        operand_dtypes=tuple(v["dtype"] or dtype for v in operands),
        operand_bytes=tuple(v["bytes"] for v in operands),
        operand_root_ids=tuple(v["storage"] for v in operands),
        operand_roles=attrs.get("operand_roles", tuple(v["role"] for v in operands)),
        operand_names=tuple(v["name"] for v in operands),
    )
    return attrs


def epilogue_stage(kind: str, producer_stages: list[int]) -> int | None:
    """An elementwise epilogue joins its last producer, never an input-only stage."""
    if kind == "pointwise" and producer_stages:
        return max(producer_stages)
    return None


def _summary(nodes: list[OpNode], data: Row, views: int) -> Row:
    """Bind authored tensor ports to the same storage cuts as observed operators."""
    from proofline._native import stage_traffic
    from proofline.config import settings

    rec: dict[str, dict[str, float]] = {}
    stage_of: dict[int, int] = {}
    work: list[float] = []
    serial: list[float] = []
    traffic: list[float] = []
    # Account in elements, grouped by their physical width. Ranges stay
    # integral even for odd-sized packed weights at fractional byte widths.
    reads: dict[float, list[stage_traffic.StageRead]] = {}
    writes: dict[float, dict[int, dict[int, int]]] = {}
    capacities: dict[int, int] = {
        v["storage"]: int(v["elements"]) for v in (*data["inputs"], *data["state"])
    }
    signatures: dict[str, int] = {}
    for node, site in zip(nodes, data["sites"], strict=True):
        attrs: Row = node.attrs
        parents: tuple[int | None, ...] = attrs["input_parents"]
        producers: list[int] = [
            stage_of[parent] for parent in parents if parent is not None
        ]
        sid: int | None = epilogue_stage(node.kind, producers)
        if sid is None:
            sid = len(work)
            work.append(0.0)
            serial.append(node.tau_fwd)
            traffic.append(0.0)
        stage_of[node.id] = sid
        attrs["stage_index"] = sid
        work[sid] += node.W_fwd
        output: Row = site["output"]
        capacities[output["storage"]] = int(output["elements"])
        operands: list[Row] = site["inputs"]
        parameters: float = sum(
            v["elements"] for v in operands if v["kind"] == "parameter"
        )
        # A gather or expert routing decision can read only a fraction of
        # its resident allocation. Shape-only input dependencies read zero.
        fraction: float = site["weight_reads"] / parameters if parameters else 0
        remaining: float = node.Q_fwd - output["bytes"]
        for value in operands:
            count: float = value["elements"]
            if not count:
                continue
            parameter: bool = value["kind"] == "parameter"
            width: float = value["bytes"] / count
            if parameter:
                count *= min(1.0, fraction)
            elif (
                site["activation_traffic"] <= output["elements"]
                and not site["buffer_reads"]
            ):
                continue
            if not count or not width:
                continue
            root: int = value["storage"]
            producer: int | None = value["producer"]
            source: int | None = None if producer is None else stage_of[producer]
            capacity: int = capacities.get(root, int(value["elements"]))
            # A full store gives exact coverage. Distinct strided views
            # establish equality by identity, not overlapping byte ranges.
            span: tuple[int, int] | None = None
            signature: int | None = None
            if parameter:
                if count == capacity and not value["views"]:
                    span = (0, capacity)
                else:
                    signature = signatures.setdefault(
                        repr(value["views"]), len(signatures)
                    )
            # Non-integral expected counts in conditional graphs retain
            # their fractional remainder as a site-local charge.
            units: int = int(count)
            reads.setdefault(width, []).append(
                (sid, units, (root, capacity, source, parameter, span, signature))
            )
            remaining -= units * width
        # Visits beyond the first and non-port workspace remain local.
        traffic[sid] += max(0.0, remaining)
        label: str = node.name
        if label == "matmul" and all(len(shape) == 2 for shape in attrs["in_shapes"]):
            label = "mm"
        record: dict[str, float] = rec.setdefault(
            label, {"count": 0, "flops": 0.0, "bytes": 0.0}
        )
        record["count"] += 1
        record["flops"] += node.W_fwd
        record["bytes"] += node.Q_fwd

    for value in data["outputs"]:
        if value["producer"] is None or not value["elements"]:
            continue
        width = value["bytes"] / value["elements"]
        escaped: dict[int, int] = writes.setdefault(width, {}).setdefault(
            stage_of[value["producer"]], {}
        )
        root = value["storage"]
        escaped[root] = max(escaped.get(root, 0), int(value["elements"]))

    hits: list[float] = [0.0] * len(work)
    weights: list[float] = [0.0] * len(work)
    unique: float = 0.0
    reuse: int = 0
    boundary: float = 0.0
    for width in reads.keys() | writes.keys():
        returned: list[dict[int, int]] = [
            writes.get(width, {}).get(i, {}) for i in range(len(work))
        ]
        cut: stage_traffic.StageTraffic = stage_traffic.account_stages(
            reads.get(width, []), returned
        )
        boundary += width * (
            sum(cut.external_inputs.values())
            + sum(sum(row.values()) for row in returned)
        )
        unique += width * cut.unique_parameters
        reuse = max(reuse, cut.max_reuse)
        stage_weights: list[int] = cut.parameter_reads
        for index, (amount, cached, param) in enumerate(
            zip(cut.traffic, cut.cache_hits, stage_weights, strict=True)
        ):
            traffic[index] += amount * width
            weights[index] += param * width
            hits[index] += cached * width
    return {
        "n_nodes": len(nodes),
        "n_ops": len(nodes) + views,
        "n_kernels": len(nodes),
        "n_view_ops": views,
        "rec": rec,
        "stages": list(zip(work, traffic, strict=True)),
        "stage_serial_steps": serial,
        "stage_bwd_ratios": [settings("stages")["backward_work_ratio"]] * len(work),
        "stage_l2_hits": hits,
        "stage_parameter_bytes": weights,
        "unique_param_bytes": unique,
        "max_param_reuse": reuse,
        "max_stage_act_bytes": max(
            (n - w for n, w in zip(traffic, weights, strict=True)), default=0.0
        ),
        "Q_min_io_bytes": boundary,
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
    if "storage_ledger" in original:
        weight, activation = notes["physical_storage"]
        notes["observed_stages"] = observation
        notes["stage_summary"] = price_stages(
            original,
            original["storage_ledger"],
            weight / observation["width"],
            activation / observation["width"],
        )
        return
    # Stage ids are available in current captures. Recover the historical
    # pointwise epilogue rule for older samples with several ops per stage.
    count: int = len(original["stages"])
    stage_ids: list[int] = []
    next_stage: int = 0
    for node in nodes:
        stage: int | None = node.attrs.get("stage_index")
        if stage is None:
            if count < len(nodes):
                stage = epilogue_stage(
                    node.kind, [stage_ids[parent] for parent in node.parents]
                )
            if stage is None:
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
    ledger: Row = {
        "stage_weights": [sum(row.values()) * width / weight for row in params],
        "stage_fixed": [sum(row.values()) for row in fixed],
        "boundary_fixed": sum(external.values()) + sum(returned.values()),
    }
    notes["observed_stages"] = observation
    notes["stage_summary"] = price_stages(
        original,
        ledger,
        weight / width,
        activation / width,
        sum(node.Q_fwd for node in nodes),
    )


def read_dag(subject: SemanticInput, dtype: Any, **axes: Any) -> ComputeDAG:
    """Borrow a graph for one internal read-only query. Never expose or edit its nodes."""
    return semantic_dag(subject, dtype, _borrow=True, **axes)


def semantic_dag(
    subject: SemanticInput,
    dtype: str,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
    input_requires_grad: bool | Sequence[bool] | None = None,
    _borrow: bool = False,
) -> ComputeDAG:
    """Project the semantic graph at physical widths once, including its operand metadata."""
    spec: NumericFormat | None = format_spec(dtype)
    if spec is None:
        raise ValueError(f"Unknown semantic graph dtype {dtype!r}")
    flags: list[bool] = (
        [input_requires_grad]
        if isinstance(input_requires_grad, bool)
        else list(input_requires_grad or ())
    )
    observed: Row = (
        subject._observation.notes if subject._observation is not None else {}
    )
    if flags and observed:
        saved_flags: list[bool] | None = observed.get("input_gradient_flags")
        if saved_flags is not None:
            requested: list[bool] = (
                flags * len(saved_flags) if len(flags) == 1 else flags
            )
            if requested == saved_flags:
                flags = []
        elif isinstance(input_requires_grad, bool) and observed.get(
            "input_grad_policy"
        ) == ("all_float_inputs" if input_requires_grad else "params_only"):
            flags = []
    observed_graph: ComputeDAG | None = observation_at(subject, dtype)
    if observed_graph is not None and (not flags or "trace_width" not in observed):
        projection: ComputeDAG = _observed_dag(observed_graph, spec)
        return projection if _borrow else deepcopy(projection)
    trace: str = TRACE_TYPES[spec.trace_dtype]
    width: int = _WIDTHS[spec.trace_dtype]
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
    captured_nodes: dict[int, Row] = (
        {node.id: node.attrs for node in subject._observation.nodes}
        if subject._observation is not None
        else {}
    )
    views: int = 0
    for site, raw, grad in zip(
        data["sites"], data["nodes"], data["gradients"], strict=True
    ):
        captured: Row | None = captured_nodes.get(site["term"])
        if captured is not None:
            captured = captured.copy() if _borrow else deepcopy(captured)
        attrs: Row = _attrs(
            site, raw.pop("attrs"), trace, active, bool(flags), captured
        )
        nodes.append(
            OpNode(
                name=site["attributes"].get("trace.operator", site["op"]),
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
        **({} if _borrow else {"semantic_revision": subject.revision}),
        "semantic_interface": {
            name: [{"shape": v["shape"], "dtype": v["dtype"]} for v in ports]
            for name, ports in (("inputs", inputs), ("outputs", outputs))
        },
        "trace_width": width,
        "physical_storage": (spec.storage_bytes, spec.activation_bytes),
        "physical_formats": (spec.name, *sorted(spec.aliases)),
        "physical_dtype": storage_layout(dtype, trace, width).dtype,
        "dtype_key": spec.name,
        "dtype": trace,
        "batch_size": leading,
        "dynamic_batch": subject.graph.dynamic_batch,
        "dynamic_prompt": subject.graph.dynamic_prompt,
        "n_view_ops": views,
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
    observed = {name: _literal(value) for name, value in data["trace"].items()}
    if observed and flags:
        observed["input_grad_policy"] = "explicit"
        observed["input_gradient_flags"] = (
            flags * observed.get("input_count", 1) if len(flags) == 1 else flags
        )
    if observed:
        # Trace IDs belong to the source terms. View folding and linkage can
        # renumber the DAG, so translate externally visible writes by origin.
        mutated: set[int] = set(observed.pop("mutated_external_node_ids", ()))
        notes["mutated_external_node_ids"] = [
            node.id for node in nodes if node.attrs["semantic_term"] in mutated
        ]
        observed_outputs: list[Row] = observed.pop("model_outputs", [])
        if len(observed_outputs) == len(outputs):
            notes["model_outputs"] = [
                {**saved, **port}
                for saved, port in zip(
                    observed_outputs, notes["model_outputs"], strict=True
                )
            ]
        elif not outputs and observed_outputs:
            notes["model_outputs"] = observed_outputs
        manifest: Row = observed.get("state_manifest", {})
        notes.update(observed)
        if manifest:
            notes.update(manifest)
            notes["buffer_bytes"] = (
                manifest["buffer_elements"] * spec.activation_bytes
                + manifest["fixed_buffer_bytes"]
            )
    _restore_stages(data, notes, nodes)
    if "stage_summary" not in notes:
        notes["stage_summary"] = _summary(nodes, data, views)
        notes["stage_summary"]["host_sync_ops"] = observed.get("host_sync_ops", {})
    return ComputeDAG(
        name=subject.graph.name,
        nodes=nodes,
        dtype=trace,
        notes=notes,
        **data["boundary"],
    )
