"""Editable analytical graph families, lowered through the native expression VM."""

from __future__ import annotations

import keyword
from collections.abc import Mapping
from dataclasses import dataclass, fields
from string import Template
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._native import recipes
from proofline.config import (
    Catalog,
    Configuration,
    current_config,
    settings,
    use_config,
)
from proofline.engine.expression import (
    Expression,
    expression_names,
    symbolic_expression,
)
from proofline.hardware.constraints import compile_constraints, host_configuration
from proofline.hardware.devices import GPU
from proofline.hardware.formats import NumericFormat, format_spec
from proofline.host.operators import Operator as Call

from .ir import ComputeDAG, OpNode

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR

Table: TypeAlias = Mapping[str, Any]
Frame: TypeAlias = dict[str, float]
Assignments: TypeAlias = tuple[tuple[str, Expression], ...]
_COSTS: frozenset[str] = frozenset(field.name for field in fields(OpNode)) - {
    "name",
    "id",
    "kind",
    "parents",
    "attrs",
}
_INPUTS: tuple[str, ...] = ("element_bytes", "fast_bytes", "sdpa_backward_ratio")


def _expr(source: Any, available: set[str]) -> Expression:
    used: frozenset[str] = expression_names(source)
    if used - available:
        raise ValueError(f"{source!r}: unknown variables {sorted(used - available)}")
    return symbolic_expression(source)


def _assignments(table: Table, available: set[str]) -> Assignments:
    if not isinstance(table, Mapping):
        raise ValueError("expected a mapping of named expressions")  # noqa: TRY004
    for key in table:
        if (
            not key.isidentifier()
            or keyword.iskeyword(key)
            or key in {*available, "i", "op"}
        ):
            raise ValueError(f"invalid or reserved name {key!r}")
    # TOML object order and deep-merge order do not affect expression binding.
    dependencies: dict[str, list[str]] = {
        key: sorted(expression_names(value) & table.keys())
        for key, value in table.items()
    }
    available.update(table)
    return tuple(
        (key, _expr(table[key], available))
        for key in recipes.dependency_order(list(dependencies.items()))
    )


def _label(text: str, available: set[str], visible: set[str]) -> str:
    # Parse the Template grammar once. Only materialize columns needed for
    # a label or note, even in a long chain of derived expressions.
    label: Template = Template(text.replace("%", "%%"))
    for match in label.pattern.finditer(label.template):
        name: str | None = match["named"] or match["braced"]
        if name is not None:
            visible.add(name)
    return label.substitute({name: f"%({name})s" for name in available})


@dataclass(frozen=True)
class _Stage:
    kind: str
    name: str
    label: str
    after: tuple[str, ...]
    repeat: Expression
    work: Expression
    traffic: Expression
    tiled_io: Expression | tuple[Expression, ...]
    costs: Assignments

    def lower(self, ids: Mapping[str, int]) -> recipes.Stage:
        return recipes.Stage(
            self.kind,
            [ids[p] for p in self.after],
            self.repeat,
            self.work,
            self.traffic,
            self.tiled_io,
            dict(self.costs),
        )


def _stage(row: Table, names: set[str], visible: set[str]) -> _Stage:
    if not isinstance(row, Mapping):
        raise ValueError("each stage must be a mapping")  # noqa: TRY004
    kind: str = row["kind"]
    if not isinstance(kind, str) or not kind:
        raise ValueError("kind must be a nonempty string")
    extra: set[str] = set(row) - _COSTS - {"kind", "name", "label", "repeat", "after"}
    if extra:
        raise ValueError(f"unknown stage fields: {sorted(extra)}")
    variables: set[str] = names | {"i"}
    work: Expression = _expr(row["W_fwd"], variables)
    traffic: Expression = _expr(row["Q_fwd"], variables)
    variables.update(("W_fwd", "Q_fwd"))
    io: Any = row.get("Q_hk_fwd", 0)
    tiled: Expression | tuple[Expression, ...]
    if isinstance(io, Mapping):
        operation: str
        args: tuple[Any, ...]
        ((operation, args),) = io.items()
        if (
            operation not in {"gemm", "sdpa"}
            or not isinstance(args, (list, tuple))
            or len(args) != (4 if operation == "gemm" else 5)
        ):
            raise ValueError(
                "Q_hk_fwd expects gemm=[M,N,K,B] or sdpa=[B*H,Nq,Nkv,D,causal]"
            )
        tiled = tuple(_expr(arg, variables) for arg in args)
    else:
        tiled = _expr(io, variables)
    variables.add("Q_hk_fwd")
    costs: Assignments = tuple(
        (key, _expr(source, variables))
        for key, source in row.items()
        if key in _COSTS - {"W_fwd", "Q_fwd", "Q_hk_fwd"}
    )
    name: str = row.get("name", kind)
    if not isinstance(name, str) or not name:
        raise ValueError("stage name must be a nonempty string")
    label: str = _label(row.get("label", name), names | {"i", "op"}, visible)
    after: Any = row.get("after", ())
    if not isinstance(after, (tuple, list)) or not all(
        isinstance(dep, str) for dep in after
    ):
        raise ValueError(f"{name}.after must be a sequence of stage names")
    return _Stage(
        kind,
        name,
        label,
        tuple(after),
        _expr(row.get("repeat", 1), names),
        work,
        traffic,
        tiled,
        costs,
    )


@dataclass(frozen=True)
class Operator:
    label: str
    dtype: str | None
    variables: tuple[str, ...]
    visible: tuple[tuple[str, int], ...]
    recipe: recipes.OperatorRecipe
    notes: tuple[str, ...]
    stages: tuple[_Stage, ...]


def _decode(key: str, row: Table) -> Operator:
    if "dtype" in row and (
        not isinstance(row["dtype"], str) or format_spec(row["dtype"]) is None
    ):
        raise ValueError(f"unknown dtype {row['dtype']!r}")
    extra: set[str] = set(row) - {
        "label",
        "dtype",
        "parameters",
        "let",
        "notes",
        "stages",
    }
    if extra:
        raise ValueError(f"unknown operator fields: {sorted(extra)}")
    # Existing catalogs may already use weight_bytes for a total. A local
    # declaration shadows the new physical column without changing its value.
    bind_weight: bool = not any(
        isinstance(row.get(name), Mapping) and "weight_bytes" in row[name]
        for name in ("parameters", "let")
    )
    inputs: tuple[str, ...] = (*_INPUTS, "weight_bytes") if bind_weight else _INPUTS
    available: set[str] = set(inputs)
    parameters: Assignments = _assignments(row.get("parameters", {}), available)
    derived: Assignments = _assignments(row.get("let", {}), available)
    raw_notes: Any = row.get("notes", ())
    if not isinstance(raw_notes, (list, tuple)) or not all(
        isinstance(name, str) for name in raw_notes
    ):
        raise ValueError("notes must be a sequence of variable names")
    notes: tuple[str, ...] = tuple(raw_notes)
    if set(notes) - available:
        raise ValueError(f"unknown note references: {sorted(set(notes) - available)}")
    # Aggregate-only operators lower to the same stage representation.
    templates: Any = row.get(
        "stages",
        (
            {
                "kind": key,
                "W_fwd": "work",
                "Q_fwd": "traffic",
                "tau_fwd": "steps" if "steps" in available else 1,
            },
        ),
    )
    visible: set[str] = set(notes)
    registry: dict[str, _Stage] = {}
    for template in templates:
        stage: _Stage = _stage(template, available, visible)
        if stage.name in registry:
            raise ValueError(f"duplicate stage name {stage.name!r}")
        registry[stage.name] = stage
    if not registry:
        raise ValueError("expected one or more stage templates")
    edges: dict[str, tuple[str, ...]] = {
        name: stage.after for name, stage in registry.items()
    }
    for name, parents in edges.items():
        if set(parents) - registry.keys():
            raise ValueError(
                f"{name}: unknown dependencies {sorted(set(parents) - registry.keys())}"
            )
    stages: tuple[_Stage, ...] = tuple(
        registry[name] for name in recipes.dependency_order(list(edges.items()))
    )
    label: str = _label(row.get("label", key), available | {"op"}, visible)
    ids: dict[str, int] = {stage.name: i for i, stage in enumerate(stages)}
    assignments: Assignments = parameters + derived
    recipe: recipes.OperatorRecipe = recipes.OperatorRecipe(
        key, assignments, [stage.lower(ids) for stage in stages], bind_weight
    )
    columns: tuple[str, ...] = inputs + tuple(k for k, _ in assignments)
    return Operator(
        label,
        row.get("dtype"),
        columns,
        tuple((name, i) for i, name in enumerate(columns) if name in visible),
        recipe,
        notes,
        stages,
    )


GRAPH_OPERATORS: Catalog[Operator] = Catalog("graph_ops", _decode)


def _inputs(
    element_bytes: float, fast_bytes: float, overrides: Table
) -> recipes.Inputs:
    return recipes.Inputs(
        element_bytes,
        fast_bytes,
        settings("graph")["sdpa_backward_ratio"],
        {key: float(value) for key, value in overrides.items()},
    )


def _value(index: int, value: float) -> float:
    # Preserve the Python spelling of integer dimensions in labels and notes.
    return int(value) if index >= len(_INPUTS) and value.is_integer() else value


def operator_variables(
    op_name: str, *, element_bytes: float, fast_bytes: float = 0.0, **overrides: Any
) -> Frame:
    """Resolve the same dimensions and derived quantities for graph and aggregate cost frontends."""
    spec: Operator = GRAPH_OPERATORS[op_name]
    values: list[float] = spec.recipe.variables(
        _inputs(element_bytes, fast_bytes, overrides)
    )
    return {name: _value(i, values[i]) for i, name in enumerate(spec.variables)}


_AXES: dict[str, dict[str, str]] = {
    "gemm": {"m": "M", "n": "N", "k": "K", "batch": "B"},
    "attention": {
        "batch": "B",
        "num_q_heads": "H",
        "num_kv_heads": "H_kv",
        "q_len": "N",
        "kv_len": "N_kv",
        "head_dim": "D",
        "v_head_dim": "D_v",
        "causal": "causal",
    },
}


def _recipe_call(
    call: Call, target: ConstraintIR, layout: NumericFormat, options: Table
) -> dict[str, Any]:
    """Lower a linked occurrence or descriptor into the catalog's expression scope."""
    from proofline._native.semantic_graph import element_bytes
    from proofline.host.kernels import site_widths
    from proofline.host.regions import product_operands

    params: dict[str, Any] = dict(options)
    dimensions: Table = call.dimensions
    if call.family == "attention":
        params["bottom_right"] = dimensions.get("causal_alignment") == "bottom_right"
    if call.family == "gemm" and call.site is not None:
        left, right = product_operands(call.site)
        # A broadcast operand, parameter, or view may occupy fewer elements
        # than batch times the per-call shape. Count each allocation only once.
        params["a_parameter"] = left["kind"] == "parameter"
        params["b_parameter"] = right["kind"] == "parameter"
        params["a_elements"] = left["elements"]
        params["b_elements"] = right["elements"]
        params["aliased_ab"] = left["storage"] == right["storage"]
        # A linear bias or addmm's broadcast summand is a third operand,
        # not another matrix or a request to price a second kernel.
        for port in call.site["inputs"]:
            if port is not left and port is not right:
                params["bias_elements"] = port["elements"]
                params["bias_parameter"] = port["kind"] == "parameter"
                params["b_bias"] = element_bytes(
                    port["kind"],
                    port["role"],
                    port["dtype"],
                    layout.storage_bytes,
                    layout.activation_bytes,
                )
        widths: tuple[float, float, float] | None = site_widths(
            call.site, target, layout.name
        )
        if widths is not None:
            params["operand_widths"] = widths
    names: dict[str, str] = _AXES.get(call.family, {})
    for name, value in dimensions.items():
        key: str = names.get(name, name)
        if name in ("causal_alignment", "epilogue_ops"):
            continue
        if key in params and params[key] != value:
            raise ValueError(
                f"{key}={params[key]!r} conflicts with semantic {name}={value!r}"
            )
        params[key] = value
    return params


def dag_from_op(
    op_name: str | Call, gpu: GPU | ConstraintIR | str | None = None, **kw: Any
) -> ComputeDAG:
    """Project a named recipe or an operator occurrence into an editable, priced DAG."""
    if gpu is None:
        # A configured fleet still describes one type of device at this boundary.
        from proofline.graph.stages import default_gpu

        gpu = default_gpu()
    target: ConstraintIR = (
        gpu.constraint_ir() if isinstance(gpu, GPU) else compile_constraints(gpu)
    )
    scope: Configuration = host_configuration(gpu)
    if scope is current_config():
        return _project(op_name, target, kw)
    with use_config(scope):
        return _project(op_name, target, kw)


def _project(
    op_name: str | Call, target: ConstraintIR, kw: dict[str, Any]
) -> ComputeDAG:
    key: str = op_name.strip() if isinstance(op_name, str) else op_name.family
    if isinstance(op_name, Call) and key == "attention":
        key = "sdpa"
    if not key.islower() and key not in GRAPH_OPERATORS:
        key = key.lower()
    spec: Operator | None = GRAPH_OPERATORS.get(key)
    if spec is None:
        raise ValueError(f"Unsupported op_name={op_name!r}")
    dtype: str = str(
        kw.pop("dtype")
        if "dtype" in kw
        else spec.dtype or settings("analysis")["dtype"]
    )
    layout: NumericFormat | None = format_spec(dtype)
    if layout is None:
        raise ValueError(f"{key}: unknown dtype {dtype!r}")
    if isinstance(op_name, Call):
        kw = _recipe_call(op_name, target, layout, kw)
    if "operand_widths" in kw and key == "gemm":
        kw["b_a"], kw["b_b"], kw["b_c"] = kw.pop("operand_widths")
    values, rows, input_bytes, param_bytes, output_bytes = spec.recipe.project(
        target,
        layout.name,
        settings("graph")["sdpa_backward_ratio"],
        {name: float(value) for name, value in kw.items()},
    )
    frame: dict[str, Any] = {name: _value(i, values[i]) for name, i in spec.visible}
    frame["op"] = key
    nodes: list[OpNode] = []
    for index, (row, attrs) in enumerate(rows):
        stage_id, iteration = row[:2]
        stage: _Stage = spec.stages[stage_id]
        frame["i"] = iteration
        node: OpNode = OpNode(
            index, stage.label % frame, stage.kind, *row[2:], attrs=attrs
        )
        nodes.append(node)
    return ComputeDAG(
        spec.label % frame,
        nodes,
        dtype=dtype,
        param_bytes=param_bytes,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        notes={
            **{name: frame[name] for name in spec.notes},
            "dtype_key": layout.name,
            "physical_storage": (layout.storage_bytes, layout.activation_bytes),
            "physical_formats": (layout.name, *sorted(layout.aliases)),
            "physical_dtype": dtype,
        },
    )
