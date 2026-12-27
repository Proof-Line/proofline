"""Translate FX pattern capabilities to the native partitioner and bind its result."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from proofline.compiler.lowering.patterns import (
    _broadcast_kind,
    _classify_gemm_node,
    _classify_native_reduction_node,
    _classify_pointwise_node,
    _is_view_or_meta_node,
    _match_decomposed_rmsnorm_cores,
    _node_tensor_meta,
)

if TYPE_CHECKING:
    from torch.fx import Node

    from proofline._native.fx_partition import Group
    from proofline._native.region import Region

Descriptor = dict[str, Any]


def _node_fx_inputs(node: Node) -> list[Node]:
    return node.all_input_nodes


def _epilogue(
    node: Node, previous: Node, desc: Descriptor, edges: list[tuple[Node, str]]
) -> Descriptor:
    """Bind the non-chain operand of a selected step to its launcher argument."""
    side: str = "only"
    external: Node | None = None
    broadcast: str | None = None
    scalar: float | None = None
    if desc["kind"] == "binary":
        lhs, rhs = desc["lhs"], desc["rhs"]
        if lhs is previous and rhs is previous:
            side = "both"
        else:
            side = "lhs" if lhs is previous else "rhs"
            other: Any = rhs if lhs is previous else lhs
            if other in dict(edges):
                external = other
                broadcast = dict(edges)[other]
            else:
                scalar = float(other)
    return {
        "node": node,
        "desc": desc,
        "cur_side": side,
        "ext_node": external,
        "ext_bcast": broadcast,
        "scalar_val": scalar,
    }


def reference_group(node: Node) -> Descriptor:
    """One framework operation, whether selected originally or after resource binding."""
    return {
        "nodes": [node],
        "node_set": {node},
        "out_nodes": [node],
        "pattern": "unfused_fallback",
        "node": node,
        "is_view": node.is_view
        if hasattr(node, "is_view")
        else _is_view_or_meta_node(node),
        "out_node": node,
        "module_names": [str(node.target)] if node.op == "call_module" else [],
    }


def _materialize(
    group: Group,
    nodes: list[Node],
    descriptors: dict[Node, Descriptor],
    edges: dict[Node, list[tuple[Node, str]]],
) -> Descriptor:
    from proofline._native.fx_partition import Role

    anchor: Node = nodes[group.anchor]
    if group.role == Role.REFERENCE:
        return reference_group(anchor)
    members: list[Node] = [nodes[i] for i in group.members]
    member_set: set[Node] = set(members)
    outputs: list[Node] = [nodes[i] for i in group.outputs]
    result: Descriptor = {
        "nodes": members,
        "node_set": member_set,
        "out_nodes": outputs,
    }
    if group.role == Role.POINTWISE:
        # The same broadcast relation holds across the whole equal-shape cluster.
        inputs: dict[Node, str] = {
            parent: broadcast
            for node in members
            for parent, broadcast in edges[node]
            if parent not in member_set
        }
        return dict(
            result,
            pattern="fused_pointwise_dag",
            shape=_node_tensor_meta(anchor)[0],
            pw_descs={n: descriptors[n] for n in members},
            ext_inputs=list(inputs.items()),
            out_node=outputs[-1],
            module_names=[
                descriptors[n]["module_name"]
                for n in members
                if descriptors[n].get("module_name")
            ],
        )

    chain: list[Node] = [anchor, *(nodes[i] for i in group.epilogue)]
    result.update(
        out_node=outputs[0],
        module_names=[
            descriptors[n]["module_name"]
            for n in chain
            if descriptors[n].get("module_name")
        ],
        epilogue=[
            _epilogue(n, prev, descriptors[n], edges[n]) for prev, n in pairwise(chain)
        ],
    )
    if group.role == Role.PRODUCT:
        return dict(result, pattern="fused_gemm_epilogue", gemm=descriptors[anchor])
    residual: Node | None = (
        nodes[group.residual] if group.residual is not None else None
    )
    return dict(
        result,
        pattern="fused_rowwise_reduction",
        reduction=descriptors[anchor],
        residual_node=residual,
        residual_lhs=descriptors[residual]["lhs"] if residual is not None else None,
        residual_rhs=descriptors[residual]["rhs"] if residual is not None else None,
        save_residual=residual in outputs,
    )


def _partition_fx_graph(gm: Any) -> list[Descriptor]:
    """Describe backend-supported expressions once, then lower the chosen partition."""

    from proofline.semantics import capture_fx

    modules: dict[str, Any] = dict(gm.named_modules())
    nodes: list[Node] = list(gm.graph.nodes)
    compute: list[Node] = [
        n for n in nodes if n.op not in ("placeholder", "get_attr", "output")
    ]
    rms: dict[Node, Descriptor] = {
        r["out_node"]: r for r in _match_decomposed_rmsnorm_cores(compute)
    }

    def describe(node: Node) -> Descriptor | None:
        return (
            _classify_gemm_node(node, modules)
            or rms.get(node)
            or _classify_native_reduction_node(node, modules)
            or _classify_pointwise_node(node, modules)
        )

    return partition_nodes(capture_fx(gm), nodes, describe)


def partition_nodes(
    region: Region,
    nodes: list[Any],
    describe: Callable[[Any], Descriptor | None],
) -> list[Descriptor]:
    """Bind the same native capabilities for lifted semantic and live FX values."""
    from proofline._native.fx_partition import Capability, Role, partition

    ids: dict[Any, int] = {node: i for i, node in enumerate(nodes)}
    descriptors: dict[Node, Descriptor] = {}
    edges: dict[Node, list[tuple[Node, str]]] = {}
    capabilities: list[Capability] = []
    for ordinal, node in enumerate(nodes):
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        desc: Descriptor | None = describe(node)
        if desc is None:
            capabilities.append(Capability(ordinal, Role.REFERENCE))
            continue
        descriptors[node] = desc
        if "a_node" in desc:
            capabilities.append(Capability(ordinal, Role.PRODUCT))
            continue
        if "red_kind" in desc:
            capabilities.append(
                Capability(
                    ordinal,
                    Role.REDUCTION,
                    [ids[n] for n in desc["core_nodes"]],
                    ids[desc["x_node"]],
                )
            )
            continue
        shape, _ = _node_tensor_meta(node)
        if shape is not None:
            operands: list[tuple[Node, str]] = []
            for parent in _node_fx_inputs(node):
                source, _ = _node_tensor_meta(parent)
                broadcast: str | None = (
                    _broadcast_kind(source, shape) if source is not None else None
                )
                if broadcast is None:
                    break
                operands.append((parent, broadcast))
            else:
                edges[node] = operands
                add: bool = (
                    desc["op"] == "add"
                    and abs(float(desc.get("alpha", 1.0)) - 1.0) < 1e-12
                    and desc["lhs"] in ids
                    and desc["rhs"] in ids
                    and all(b == "same" for _, b in operands)
                )
                capabilities.append(
                    Capability(ordinal, Role.ADD if add else Role.POINTWISE)
                )
                continue
        capabilities.append(Capability(ordinal, Role.REFERENCE))
    groups: list[Group] = partition(region, capabilities)
    return [_materialize(g, nodes, descriptors, edges) for g in groups]
