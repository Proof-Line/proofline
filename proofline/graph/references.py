"""Region binding for the mathematical bodies of observed opaque calls.

The measured call and its optional reference region are two facts about one
execution. The latter is stored with local storage names, never live objects.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

from proofline.graph.ir import ComputeDAG, OpNode

Row = dict[str, Any]


def _rename(attrs: Row, rename: Callable[[int], int]) -> Row:
    renamed: Row = dict(attrs)
    for key, value in attrs.items():
        if value is None:
            continue
        if key.endswith("_root_id"):
            renamed[key] = rename(value)
        elif key.endswith("_root_ids"):
            renamed[key] = tuple(rename(root) for root in value)
        elif key.endswith("_root_bytes"):
            renamed[key] = {rename(root): size for root, size in value.items()}
        elif key == "input_root_sig":
            renamed[key] = (rename(value[0]), *value[1:])
        elif key == "external_inputs":
            renamed[key] = [dict(arg, root_id=rename(arg["root_id"])) for arg in value]
    return renamed


def reference_region(
    nodes: list[OpNode], inputs: Sequence[int], outputs: Sequence[Row], width: int
) -> Row:
    """Assign storage positions in argument order, preserving repeated uses."""
    roots: dict[int, int] = {}

    def local(root: int) -> int:
        return roots.setdefault(root, len(roots))

    return {
        "width": width,
        "arguments": tuple(local(root) for root in inputs),
        "body": [dict(vars(node), attrs=_rename(node.attrs, local)) for node in nodes],
        "results": [dict(value, root_id=local(value["root_id"])) for value in outputs],
    }


def _priced_body(region: Row, dag: ComputeDAG) -> list[OpNode]:
    """Reuse the semantic cost projection for a changed physical operand layout."""
    body: list[OpNode] = [OpNode(**row) for row in region["body"]]
    width: int = region["width"]
    if not body or tuple(dag.notes.get("physical_storage", (width, width))) == (
        width,
        width,
    ):
        return body

    from proofline.graph.semantic import read_dag
    from proofline.host.ir import SemanticInput

    outputs: list[Row] = region["results"]
    keys: list[int] = [out["node_id"] for out in outputs if out["node_id"] is not None]
    local: ComputeDAG = ComputeDAG(
        name="reference",
        nodes=body,
        dtype=dag.dtype,
        notes={
            "model_outputs": outputs,
            "output_node_ids": keys,
            "trace_width": width,
            "dtype_key": dag.notes["dtype_key"],
        },
    )
    projected: ComputeDAG = read_dag(
        SemanticInput._from_trace(local), dag.notes["dtype_key"]
    )
    # The projector owns physical prices; region positions continue to own
    # lexical captures. Its private storage names never escape into the caller.
    priced: list[OpNode] = []
    for original, quote in zip(body, projected.nodes, strict=True):
        attrs: Row = dict(original.attrs)
        for key in (
            "operand_bytes",
            "act_in_bytes",
            "param_bytes",
            "primary_out_bytes",
            "out_bytes",
            "weight_reads",
            "operand_dtypes",
            "out_dtype",
        ):
            if key in quote.attrs:
                attrs[key] = quote.attrs[key]
        priced.append(
            replace(
                quote,
                id=original.id,
                attrs=attrs,
                parents=original.parents,
                name=original.name,
            )
        )
    return priced


class _Port(NamedTuple):
    producer: int | None
    root: int


def expand_references(dag: ComputeDAG) -> ComputeDAG:
    """Inline body ports into the ordinary producer and storage namespace."""
    if not any("reference_region" in node.attrs for node in dag.nodes):
        return dag
    expanded: list[OpNode] = []
    first_local: int = min(
        (root for node in dag.nodes for root in node.attrs["operand_root_ids"]),
        default=0,
    )
    next_root: int = min(0, first_local) - 1

    def inline(
        body: list[OpNode], arguments: dict[int, _Port] | None = None
    ) -> dict[int, dict[int, _Port]]:
        values: dict[int, dict[int, _Port]] = {}
        local: dict[int, _Port] = dict(arguments or {})

        def rename(root: int) -> int:
            nonlocal next_root
            if arguments is None:
                return root
            if root not in local:
                local[root] = _Port(None, next_root)
                next_root -= 1
            return local[root].root

        for node in body:
            attrs: Row = node.attrs
            inputs: list[_Port] = []
            for producer, root in zip(
                attrs["input_parents"], attrs["operand_root_ids"], strict=True
            ):
                if producer is None:
                    inputs.append(
                        local[root] if root in local else _Port(None, rename(root))
                    )
                else:
                    ports: dict[int, _Port] = values[producer]
                    inputs.append(ports.get(root) or next(iter(ports.values())))
            roots: tuple[int, ...] = attrs.get("output_root_ids") or (
                attrs.get("out_root_id", 0),
            )
            region: Row | None = attrs.get("reference_region")
            if region is not None:
                bindings: dict[int, _Port] = dict(
                    zip(region["arguments"], inputs, strict=True)
                )
                nested: dict[int, dict[int, _Port]] = inline(
                    _priced_body(region, dag), bindings
                )
                results: list[_Port] = []
                for result_row in region["results"]:
                    p, r = result_row["node_id"], result_row["root_id"]
                    if p is None:
                        results.append(bindings[r])
                    else:
                        results.append(
                            nested[p].get(r) or next(iter(nested[p].values()))
                        )
                values[node.id] = dict(zip(roots, results, strict=True))
                continue

            # Single-result observations historically omitted output_root_ids.
            # Their result has a unique producer even when storage is unstated.
            index: int = len(expanded)
            lifted: Row = _rename(attrs, rename)
            lifted["operand_root_ids"] = tuple(arg.root for arg in inputs)
            lifted["input_parents"] = tuple(arg.producer for arg in inputs)
            parents: dict[int, None] = dict.fromkeys(
                arg.producer for arg in inputs if arg.producer is not None
            )
            for dep in node.parents:
                if dep not in attrs["input_parents"]:
                    for value in values[dep].values():
                        if value.producer is not None:
                            parents[value.producer] = None
            expanded.append(
                replace(node, id=index, parents=tuple(parents), attrs=lifted)
            )
            values[node.id] = {root: _Port(index, rename(root)) for root in roots}
        return values

    mapping: dict[int, dict[int, _Port]] = inline(dag.nodes)
    notes: Row = dict(dag.notes)
    if notes.get("mutated_external_node_ids") is not None:
        notes["mutated_external_node_ids"] = list(
            dict.fromkeys(
                port.producer
                for source in notes["mutated_external_node_ids"]
                for port in mapping[source].values()
                if port.producer is not None
            )
        )
    outputs: list[Row] = []
    for output in notes.get("model_outputs", ()):
        if output.get("node_id") is not None:
            ports: dict[int, _Port] = mapping[output["node_id"]]
            result: _Port = ports.get(output["root_id"]) or next(iter(ports.values()))
            output = dict(output, node_id=result.producer, root_id=result.root)
        outputs.append(output)
    notes["model_outputs"] = outputs
    # A fused multi-result kernel can be one visible output even when
    # only one of its mathematical return ports is observed by the caller.
    notes["output_node_ids"] = list(
        dict.fromkeys(
            out["node_id"] for out in outputs if out.get("node_id") is not None
        )
    )
    notes["diff_output_node_ids"] = list(
        dict.fromkeys(
            out["node_id"]
            for out in outputs
            if out.get("carries_grad") and out.get("node_id") is not None
        )
    )
    return replace(dag, nodes=expanded, notes=notes)
