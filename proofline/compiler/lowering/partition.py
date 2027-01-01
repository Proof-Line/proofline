"""Translate FX pattern capabilities to the native partitioner and bind its result."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from proofline.compiler.lowering.launcher import VECTOR_DTYPES, _pl_dense_strides
from proofline.compiler.lowering.patterns import (
    Expression,
    _broadcast_kind,
    _is_view_or_meta_node,
    _match_decomposed_rmsnorm_cores,
    _node_tensor_meta,
    describe,
    expression,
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
        result = reference_group(anchor)
        desc = descriptors.get(anchor, {})
        if "fallback_reason" in desc:
            result["fallback_reason"] = desc["fallback_reason"]
        if desc.get("op") == "identity":
            result["is_view"] = True
        return result
    members: list[Node] = [nodes[i] for i in group.members]
    member_set: set[Node] = set(members)
    outputs: list[Node] = [nodes[i] for i in group.outputs]
    result = {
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


@dataclass(frozen=True, slots=True)
class KernelProgram:
    """Ordered semantic region, executable values and operation bindings in the same ID space."""

    region: Region
    nodes: list[Any]
    operations: Mapping[Any, Expression]
    parameters: frozenset[Any]
    module_signature: str | None = None  # None for a lifted-state program.

    @classmethod
    def bind(
        cls,
        region: Region,
        nodes: list[Any],
        modules: Mapping[str, Any],
        parameters: frozenset[Any] = frozenset(),
    ) -> KernelProgram:
        return cls(
            region, nodes, {n: expression(n, modules) for n in nodes}, parameters
        )

    def operand_width(
        self, consumer: Any, value: Any, weight: float, activation: float
    ) -> float:
        """Resolve by actual tensor lineage, not by whether this input is the RHS."""
        from proofline._native.semantic_graph import element_bytes

        if value is None:  # Bound module parameter instead of an explicit SSA input.
            return weight
        port: tuple[str, str, str] | None = getattr(consumer, "operand_ports", {}).get(
            value
        )
        if port is not None:
            return element_bytes(*port, weight, activation)
        return weight if value in self.parameters else activation

    @classmethod
    def capture(cls, gm: Any) -> KernelProgram:
        from proofline.semantics import capture_fx

        region: Region = capture_fx(gm)
        nodes: list[Any] = list(gm.graph.nodes)
        paths: set[str] = {
            name for name, _ in gm.named_parameters(remove_duplicate=False)
        }
        # State aliases (transpose, reshape, etc.) preserve their storage lineage.
        slots: set[int] = {
            region.at(i).storage
            for i, node in enumerate(nodes)
            if node.op == "get_attr" and node.target in paths
        }
        parameters: frozenset[Any] = frozenset(
            node
            for i, node in enumerate(nodes)
            if slots and region.at(i).storage in slots
        )
        return cls.bind(region, nodes, dict(gm.named_modules()), parameters)


def _partition_fx_graph(gm: Any) -> list[Descriptor]:
    return partition_program(KernelProgram.capture(gm))


def _output_restriction(
    program: KernelProgram, index: int, desc: Descriptor
) -> str | None:
    """All current fused exits allocate fresh dense tensors.

    Only the dot emitter has typed alternatives to FP32 register math.
    Row and pointwise launchers store through an input's pointer type;
    they cannot reproduce independent output promotion or integer math.
    """
    op = program.region.at(index)
    parents = [program.region.at(i) for i in op.inputs]
    if any(parent.storage == op.storage for parent in parents):
        return "A fresh allocation cannot preserve this input alias"
    if (
        op.strides is not None
        and op.shape is not None
        and not _pl_dense_strides(op.shape, op.strides)
    ):
        return "A dense allocation cannot preserve these output strides"
    if "a_node" in desc:
        # GEMM has its own pointer-domain checks and typed dispatch.
        return None
    dtype = op.dtype.removeprefix("torch.")
    if f"torch.{dtype}" not in VECTOR_DTYPES or any(
        parent.dtype.removeprefix("torch.") != dtype for parent in parents
    ):
        return (
            f"Vector launch requires a shared FP16/BF16/FP32 dtype, got output {dtype}"
        )
    return None


def partition_program(program: KernelProgram) -> list[Descriptor]:
    """Bind the same native capabilities for lifted semantic and live FX values."""
    from proofline._native.fx_partition import Capability, Role, partition

    nodes: list[Any] = program.nodes
    rms: dict[Any, Descriptor] = {
        r["out_node"]: r
        for r in _match_decomposed_rmsnorm_cores(nodes, program.operations)
    }
    ids: dict[Any, int] = {node: i for i, node in enumerate(nodes)}
    descriptors: dict[Node, Descriptor] = {}
    edges: dict[Node, list[tuple[Node, str]]] = {}
    capabilities: list[Capability] = []
    for ordinal, node in enumerate(nodes):
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        desc: Descriptor | None = rms.get(node) or describe(
            node, program.operations[node]
        )
        if desc is None:
            capabilities.append(Capability(ordinal, Role.REFERENCE))
            continue
        descriptors[node] = desc
        reason = _output_restriction(program, ordinal, desc)
        if reason:
            desc["fallback_reason"] = reason
            capabilities.append(Capability(ordinal, Role.REFERENCE))
            continue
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
    groups: list[Group] = partition(program.region, capabilities)
    return [_materialize(g, nodes, descriptors, edges) for g in groups]
