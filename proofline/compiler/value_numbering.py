"""Number tensor values on the observed graph, independent of how it was captured."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import count
from typing import Any, NamedTuple

from proofline._native.identities import AlgebraOp, Constant, Identity, simplify
from proofline.compiler.rewrite_policy import RewritePolicy
from proofline.graph.ir import ComputeDAG, OpNode

_ALGEBRA: dict[str, AlgebraOp] = {
    "add": AlgebraOp.ADD,
    "sub": AlgebraOp.SUBTRACT,
    "mul": AlgebraOp.MULTIPLY,
    "div": AlgebraOp.DIVIDE,
    "true_divide": AlgebraOp.DIVIDE,
    **dict.fromkeys(("mm", "matmul", "bmm", "mv"), AlgebraOp.PRODUCT),
    **dict.fromkeys(("linear", "convolution", "_convolution"), AlgebraOp.AFFINE),
}

_PROPAGATE: frozenset[str] = frozenset(
    {
        "cat",
        "stack",
        "flip",
        "roll",
        "repeat",
        "replication_pad1d",
        "replication_pad2d",
        "replication_pad3d",
        "reflection_pad1d",
        "reflection_pad2d",
        "reflection_pad3d",
    }
)


@dataclass(frozen=True, slots=True)
class Value:
    base: int
    vn: int
    producer: int | None
    constant: Constant = Constant.UNKNOWN
    parameter: bool = False


class Numbered(NamedTuple):
    graph: ComputeDAG
    inputs: dict[int, float] | None
    parameters: dict[int, float] | None
    stats: dict[str, int | float]


def _constant(scalar: Any) -> Constant:
    if isinstance(scalar, (int, float)):
        if scalar == 0:
            return Constant.ZERO
        if scalar == 1:
            return Constant.ONE
    return Constant.UNKNOWN


def _factory(name: str, attrs: dict[str, Any]) -> Constant:
    if name in ("zeros", "zeros_like", "new_zeros"):
        return Constant.ZERO
    if name in ("ones", "ones_like", "new_ones"):
        return Constant.ONE
    if name in ("full", "full_like", "new_full"):
        return _constant(attrs.get("fill_value"))
    return Constant.UNKNOWN


def _identity(
    node: OpNode, args: list[Value], policy: RewritePolicy
) -> Value | Constant | None:
    name: str = node.name
    attrs: dict[str, Any] = node.attrs
    left: Value = args[0]
    op: AlgebraOp | None = _ALGEBRA.get(name)
    if op is None:
        if (
            name in _PROPAGATE
            and all(arg.constant == left.constant for arg in args)
            and (
                left.constant == Constant.ZERO
                or (left.constant == Constant.ONE and name not in ("cat", "stack"))
            )
        ):
            return left.constant
        if (
            len(args) != 1
            or left.constant != Constant.ZERO
            or not (
                name in policy.zero_preserving
                or node.kind in ("fft", "pool_interp")
                or name in ("sum", "mean", "cumsum")
                or (name == "constant_pad_nd" and attrs.get("value", 0) == 0)
            )
        ):
            return None
        op = AlgebraOp.ZERO_PRESERVING
    if name == "div" and attrs.get("rounding_mode") is not None:
        return None

    def same(i: int) -> bool:
        return (
            i < len(attrs.get("in_shapes", ()))
            and attrs["in_shapes"][i] == attrs.get("out_shape")
            and attrs["operand_dtypes"][i] == attrs.get("out_dtype")
        )

    pair: bool = len(args) >= 2
    alpha: Any = attrs.get("alpha", 1.0)
    if not isinstance(alpha, (int, float)):
        return None
    decision: Identity = simplify(
        op,
        left.constant,
        args[1].constant if pair else _constant(attrs.get("other")),
        same(0),
        pair and same(1),
        pair and left.vn == args[1].vn,
        float(alpha),
        len(args) >= 3 and args[2].constant != Constant.ZERO,
    )
    if decision == Identity.LEFT:
        return left
    if decision == Identity.RIGHT:
        return args[1]
    if decision == Identity.BIAS:
        return args[2]
    return Constant.ZERO if decision == Identity.ZERO else None


def _saved_reads(node: OpNode, args: list[Value], attrs: dict[str, Any]) -> float:
    """Only a collapsed input can remove a read from the recorded physical quote."""
    if attrs.get("declared_read_bytes") is not None or (
        attrs["input_parents"] == node.attrs["input_parents"]
    ):
        return 0.0
    before: dict[int, float] = {}
    after: dict[int, float] = {}
    sizes: list[float] = list(attrs["operand_bytes"])
    for i, (root, arg) in enumerate(zip(attrs["operand_root_ids"], args, strict=True)):
        size: float = sizes[i]
        before[root] = max(before.get(root, 0), size)
        if arg.constant == Constant.UNKNOWN:
            after[arg.base] = max(after.get(arg.base, 0), size)
        else:
            sizes[i] = 0.0
    attrs["operand_bytes"] = tuple(sizes)
    attrs["act_in_bytes"] = sum(
        size for arg, size in zip(args, sizes, strict=True) if not arg.parameter
    )
    return max(0.0, sum(before.values()) - sum(after.values()))


def number_values(dag: ComputeDAG, policy: RewritePolicy) -> Numbered:
    """Resolve edges by producer *and port* before identities, CSE and live-boundary accounting.

    A logical equality never aliases two physical writes. Inputs name a storage
    revision via input_parents, and subsequent writes continue to use that
    revision even when two earlier reads shared a value number.
    """
    if (
        dag.notes.get("is_stage_fused")
        or dag.notes.get("output_node_ids") is None
        or any(
            not {
                "operand_root_ids",
                "input_parents",
                "operand_bytes",
                "operand_is_param",
                "operand_dtypes",
            }
            <= node.attrs.keys()
            for node in dag.nodes
        )
    ):
        # A manually supplied cost graph may describe only aggregate traffic.
        # Its boundary is authoritative; invented operands would lose information.
        return Numbered(dag, None, None, {})

    serial: count[int] = count(1)
    bindings: dict[int, Value] = {}
    views: dict[tuple[Any, ...], int] = {}
    expressions: dict[tuple[Any, ...], tuple[Value, ...]] = {}
    results: dict[int, tuple[Value, ...]] = {}
    ports: dict[int, tuple[int, ...]] = {}
    inputs: dict[int, float] = {}
    parameters: dict[int, float] = {}
    nodes: list[OpNode] = []
    identities: int = 0
    duplicates: int = 0
    identity_work: float = 0.0
    duplicate_work: float = 0.0

    def fresh(
        producer: int | None,
        constant: Constant = Constant.UNKNOWN,
        parameter: bool = False,
    ) -> Value:
        base: int = next(serial)
        return Value(base, base, producer, constant, parameter)

    def port(producer: int, root: int) -> Value:
        roots: tuple[int, ...] = ports[producer]
        return results[producer][
            roots.index(root) if len(roots) > 1 and root in roots else 0
        ]

    for node in dag.nodes:
        attrs: dict[str, Any] = dict(node.attrs)
        name: str = node.name
        ports[node.id] = tuple(attrs.get("output_root_ids", ()))
        arity: int = max(1, len(ports[node.id]))
        args: list[Value] = []
        argument_roots: set[int] = {
            entry["root_id"]
            for entry in attrs.get("external_inputs", ())
            if entry.get("is_model_input")
        }
        for i, root in enumerate(attrs["operand_root_ids"]):
            parent: int | None = attrs["input_parents"][i]
            if parent is None:
                if root not in bindings:
                    bindings[root] = fresh(None, parameter=attrs["operand_is_param"][i])
                source: Value = bindings[root]
                boundary: dict[int, float] = parameters if source.parameter else inputs
                if (
                    source.parameter
                    or root in argument_roots
                    or "external_inputs" not in attrs
                ):
                    capacity: float = attrs["operand_bytes"][i]
                    if node.kind == "embedding" and source.parameter and i == 0:
                        # Each lookup sees only the gathered rows; successive
                        # lookups may cover disjoint pieces of the same table.
                        elements: tuple[int, ...] = attrs.get(
                            "operand_storage_elements", ()
                        )
                        if elements:
                            width: float = dag.notes.get(
                                "physical_storage", (dag.notes.get("trace_width", 0),)
                            )[0]
                            capacity = max(capacity, elements[0] * width)
                    boundary[source.base] = max(boundary.get(source.base, 0), capacity)
            else:
                source = port(parent, root)
            # Original strides distinguish e.g. x and x.T even for square matrices.
            key: tuple[Any, ...] = (
                source.base,
                *(
                    attrs[field][i] if i < len(attrs.get(field, ())) else default
                    for field, default in (
                        ("in_shapes", None),
                        ("operand_dtypes", None),
                        ("in_strides", None),
                        ("in_storage_offsets", None),
                        ("operand_views", ()),
                    )
                ),
            )
            if key not in views:
                views[key] = next(serial)
            args.append(replace(source, vn=views[key]))

        writes: bool = bool(
            attrs.get("is_inplace") or attrs.get("write_inputs") or name.endswith("_")
        )
        impure: bool = (
            writes
            or name in policy.impure
            or any(attrs.get(k) for k in ("is_random", "effectful", "is_host_sync"))
        )
        if writes:
            expressions.clear()
        if not impure and arity == 1:
            factory: Constant = _factory(name, attrs)
            if factory != Constant.UNKNOWN:
                results[node.id] = (fresh(None, factory),)
                continue
            if args and "identities" in policy.enabled:
                identity: Value | Constant | None = _identity(node, args, policy)
                if identity is not None:
                    results[node.id] = (
                        identity
                        if isinstance(identity, Value)
                        else fresh(None, identity),
                    )
                    identities += 1
                    identity_work += node.W_fwd
                    continue

        operands: tuple[int, ...] = tuple(v.vn for v in args)
        signature: tuple[Any, ...] | None = None
        if not impure and "cse" in policy.enabled and "canonical_call" in attrs:
            ordered: tuple[int, ...] = operands
            if (
                len(args) == 2
                and name in policy.commutative
                and attrs.get("alpha", 1) == 1
            ):
                ordered = tuple(sorted(operands))
            signature = (
                name,
                node.kind,
                attrs["canonical_call"],
                ordered,
                arity,
                attrs.get("out_shape"),
                attrs.get("out_dtype"),
                node.requires_grad_in,
                node.requires_grad_param,
            )
            if signature in expressions:
                results[node.id] = expressions[signature]
                duplicates += 1
                duplicate_work += node.W_fwd
                continue

        values: tuple[Value, ...] = tuple(fresh(node.id) for _ in range(arity))
        results[node.id] = values
        # The value number of a product is also the number of its direct use;
        # use through a transpose or slice gets a different number.
        views[
            (
                values[0].base,
                attrs.get("out_shape"),
                attrs.get("out_dtype"),
                attrs.get("out_strides"),
                attrs.get("out_storage_offset"),
                (),
            )
        ] = values[0].vn
        if signature is not None:
            expressions[signature] = values
        attrs.pop("model_output", None)
        attrs["in_base_vns"] = tuple(v.base for v in args)
        attrs["in_vns"] = operands
        attrs["out_vns"] = tuple(v.base for v in values)
        attrs["input_parents"] = tuple(v.producer for v in args)
        for arg in args:
            if not arg.parameter and arg.constant == Constant.UNKNOWN:
                attrs["input_root_id"] = arg.base
                attrs["input_root_sig"] = (arg.base, arg.vn)
                break
        if node.kind == "gemm" and any(v.parameter for v in args):
            attrs["is_linear"] = name in ("linear", "mm", "addmm", "matmul")
            attrs["has_bias"] = name == "addmm" or (name == "linear" and len(args) > 2)
        if node.kind == "embedding" and args and args[0].parameter:
            attrs["sparse_param_vn_bytes"] = (args[0].base, attrs["param_bytes"])
        parents: tuple[int, ...] = tuple(
            dict.fromkeys(
                producer
                for p in node.parents
                if (producer := results[p][0].producer) is not None
            )
        )
        saved: float = _saved_reads(node, args, attrs)
        nodes.append(
            replace(
                node,
                attrs=attrs,
                parents=parents,
                Q_fwd=max(0.0, node.Q_fwd - saved),
                Q_hk_fwd=node.Q_hk_fwd
                if node.Q_hk_fwd != node.Q_fwd
                else max(0.0, node.Q_fwd - saved),
            )
        )

    notes: dict[str, Any] = dict(dag.notes)
    notes.pop("stage_summary", None)
    warnings: list[str] = [
        f"{node.name}: using declared opaque cost; reference failed: {node.attrs['reference_error']}"
        for node in dag.nodes
        if "reference_error" in node.attrs
    ]
    if warnings:
        notes["warnings"] = [*notes.get("warnings", ()), *warnings]
    for field in (
        "output_node_ids",
        "diff_output_node_ids",
        "mutated_external_node_ids",
    ):
        if notes.get(field) is not None:
            notes[field] = list(
                dict.fromkeys(
                    results[p][0].producer
                    for p in notes[field]
                    if results[p][0].producer is not None
                )
            )
    outputs: list[dict[str, Any]] = []
    output_sizes: dict[int, float] = {}
    differentiated: set[int] = set()
    for output in notes.get("model_outputs", ()):
        if output.get("node_id") is not None:
            result: Value = port(output["node_id"], output.get("root_id", -1))
            output = dict(output, node_id=result.producer)
            if result.producer is not None or result.constant != Constant.UNKNOWN:
                output_sizes[result.base] = max(
                    output_sizes.get(result.base, 0), output["bytes"]
                )
                if output.get("carries_grad") and result.constant == Constant.UNKNOWN:
                    differentiated.add(result.base)
        outputs.append(output)
    if "model_outputs" in notes:
        notes["model_outputs"] = outputs
    exits: set[int] = set(notes["output_node_ids"])
    for node in nodes:
        if node.id in exits:
            node.attrs["model_output"] = True
    stats: dict[str, int | float] = {
        "zero_identity_eliminated_ops": identities,
        "zero_identity_eliminated_GFLOP": identity_work / 1e9,
        "cse_eliminated_ops": duplicates,
        "cse_eliminated_GFLOP": duplicate_work / 1e9,
    }
    graph: ComputeDAG = replace(
        dag,
        nodes=nodes,
        notes=notes,
        output_bytes=sum(output_sizes.values()) if outputs else dag.output_bytes,
        diff_output_bytes=sum(output_sizes[key] for key in differentiated)
        if outputs
        else dag.diff_output_bytes,
    )
    return Numbered(graph, inputs, parameters, stats)
