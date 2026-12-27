"""Discover algebraic alternatives directly from linked semantic definitions."""

from __future__ import annotations

import ast
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._utils import strict_bool, strict_int
from proofline.config import effective_settings
from proofline.hardware.formats import NumericFormat, dtype_bytes, format_spec
from proofline.host.ir import SemanticInput, physical
from proofline.host.regions import Site, all_sites, select_site

if TYPE_CHECKING:
    from proofline._native.semantic_search import Contraction, Projection
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU

Report = dict[str, Any]


def _discover_monoid(
    expression: str,
    dims: dict[str, int],
    gpu: GPU,
    *,
    dtype: str,
    max_rel_error: float | None,
    input_scale: float,
    verify_z3: bool,
    verify_cpu: bool,
    emit_triton: bool,
    block_r: int | None,
    block_out: int | None,
    split_axis: bool,
    emit_backward_remat: bool,
    out_path: str | None,
) -> dict[str, Any]:
    from proofline.discovery.monoid_synth import discover_online_algorithm

    rep: dict[str, Any] = discover_online_algorithm(
        expression,
        dims,
        gpu,
        dtype=dtype,
        max_rel_error=max_rel_error,
        input_scale=input_scale,
        verify_z3=verify_z3,
        verify_cpu=verify_cpu,
    )
    if (emit_triton or out_path is not None) and rep["exact_monoid_found"]:
        from proofline.discovery.monoid_triton_emit import emit_monoid_triton_kernel

        rep["triton_emit"] = emit_monoid_triton_kernel(
            rep,
            gpu,
            dtype=dtype,
            block_r=block_r,
            block_out=block_out,
            split_axis=split_axis,
            emit_backward_remat=emit_backward_remat,
            verify_cpu=verify_cpu,
        )
        if out_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(rep["triton_emit"]["code"])
    return rep


def _search(
    projection: Projection,
    action: str,
    gpu: GPU,
    dtype: str,
    *,
    eval_mode: bool | None = None,
    verify_numeric: bool | None = None,
    max_rel_error_budget: float | None = None,
    atomic_dims: Sequence[str] | None = None,
    verify_z3: bool | None = None,
    emit_code: bool = False,
) -> Report:
    from proofline.discovery.egraph import _discover

    terms: list[tuple[str, tuple[int, ...], str, tuple[int, ...], bool]] = projection.terms
    labels: dict[str, str] = projection.labels
    symbols: Report = {
        symbol: {"label": labels[symbol], "shape": list(shape), "const": constant}
        for _, _, symbol, shape, constant in terms
        if symbol
    }
    if action == "einsum":
        from proofline.discovery.contractions import (
            solve_einsum_and_hbl_io,
            synthesize_einsum_kernel,
        )
        from proofline.discovery.tensor_expression import TensorExpression

        contraction: Contraction = projection.contract()
        layout: NumericFormat | None = format_spec(dtype)
        activation: float = layout.activation_bytes if layout is not None else dtype_bytes(dtype)
        widths: list[float] = [
            dtype_bytes(dtype) if terms[index][4] else activation for index in contraction.operands
        ]
        solve = (
            synthesize_einsum_kernel if strict_bool(emit_code, "emit_code") else solve_einsum_and_hbl_io
        )
        result: Report = solve(
            contraction.equation,
            contraction.dimensions,
            gpu,
            dtype=dtype,
            atomic_dims=atomic_dims,
            verify_z3=verify_z3,
            operand_bytes=widths,
        )
        # The contraction ABI consumes materialized operands, including
        # transposed linear weights and any upstream non-product subgraphs.
        expression: TensorExpression = TensorExpression.from_selection(projection, symbols)
        result.update(
            operands=[
                {
                    "term": index,
                    "element_bytes": width,
                    "shape": list(terms[index][3]),
                    "expression": TensorExpression(expression.nodes, expression.metadata, index).render(
                        False
                    ),
                }
                for index, width in zip(contraction.operands, widths, strict=True)
            ],
            bias_epilogue=contraction.bias_epilogue,
            dimensions=contraction.dimensions,
            scope="Contraction only; operand preparation and any bias epilogue are external.",
        )
    else:
        result = _discover(
            "",
            symbols,
            gpu,
            dtype,
            eval_mode,
            verify_numeric,
            max_rel_error_budget,
            projection=projection,
        )
    result.update(site_ids=projection.sites, boundary_site_ids=sorted(projection.boundaries))
    return result


_REDUCTIONS: dict[str, str] = {
    "softmax": "softmax",
    "_softmax": "softmax",
    "layer_norm": "layernorm",
    "logsumexp": "logsumexp",
    "scaled_dot_product_attention": "attention",
}


def _reduction_shape(site: Site) -> tuple[int, int]:
    """Rows and reduction width of a single invocation, before visit scaling."""
    from proofline.host.regions import region_dimensions

    kind: str = _REDUCTIONS[site["op"]]
    if kind == "attention":
        dims: Site | None = region_dimensions(site, "attention")
        if dims is None:
            raise ValueError(f"{site['name']}: unknown attention shape")
        return dims["batch"] * dims["num_q_heads"] * dims["q_len"], dims["kv_len"]
    shape: list[int] = site["input_shapes"][0]
    attrs: Site = site["attributes"]
    if kind == "layernorm":
        normalized = ast.literal_eval(str(attrs.get("normalized_shape", shape[-1])))
        width: int = math.prod(normalized) if isinstance(normalized, (list, tuple)) else normalized
    else:
        dim = ast.literal_eval(str(attrs.get("dim", -1)))
        axes: Sequence[int] = dim if isinstance(dim, (list, tuple)) else [dim]
        width = math.prod(shape[axis] for axis in axes)
    return math.prod(shape) // width, width


def _reduce(site: Site, action: str, gpu: GPU, dtype: str, options: Report) -> Report:
    from proofline.discovery.monoid_policy import POLICIES, MonoidPolicy
    from proofline.discovery.recurrence import analyze_semiring_and_recurrence

    kind: str = _REDUCTIONS[site["op"]]
    rows: int
    width: int
    rows, width = _reduction_shape(site)
    if action == "semiring":
        result: Report = analyze_semiring_and_recurrence(
            "online_monoid", gpu, dtype=dtype, op_kind=kind, batch=rows, seq_len=width, hidden_dim=1
        )
    else:
        # X denotes scores after applying masks/scale for attention. Model
        # the normalization itself; QK and the output product are separate.
        expression: str = {
            "attention": "x=X[i,j]-max_j(X[i,j]); exp(x)/sum_j(exp(x))",
            "softmax": "x=X[i,j]-max_j(X[i,j]); exp(x)/sum_j(exp(x))",
            "logsumexp": "log(sum_j(exp(X[i,j])))",
            "layernorm": f"u=sum_j(X[i,j])/{width}; sum_j(square(X[i,j]-u))/{width}",
        }[kind]
        flags: MonoidPolicy = POLICIES["policy"]
        defaults: Report = dict(
            max_rel_error=None,
            input_scale=effective_settings("discover")["input_scale"],
            verify_z3=flags.verify_z3,
            verify_cpu=flags.verify_cpu,
            emit_triton=False,
            block_r=None,
            block_out=None,
            split_axis=flags.split_axis,
            emit_backward_remat=flags.emit_backward_remat,
            out_path=None,
        )
        result = _discover_monoid(
            expression, {"i": rows, "j": width}, gpu, dtype=dtype, **(defaults | options)
        )
    result.update(
        dimensions={"num_rows": rows, "hidden_dim": width},
        scope={
            "attention": "Attention score normalization",
            "layernorm": "Layer normalization statistics",
        }.get(kind, kind),
        site_ids=[site["id"]],
    )
    return result


def discover_ir(
    subject: SemanticInput | Path | Mapping[str, Any],
    target: str | GPU | ConstraintIR,
    *,
    action: str = "egraph",
    region: str | int | None = None,
    dtype: str | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    **options: Any,
) -> Report:
    """Discover alternatives for one linked root; never reconstruct a source expression."""
    from proofline._native.semantic_search import Space
    from proofline.evidence.formats import ALIASES
    from proofline.graph.semantic import dimensions

    semantic: SemanticInput = SemanticInput.coerce(subject)
    if action == "einsum" and {"eval_mode", "verify_numeric", "max_rel_error_budget"}.intersection(
        options
    ):
        raise ValueError("Expression search options apply to egraph and expr only")
    if action in ("egraph", "expr") and {"atomic_dims", "verify_z3", "emit_code"}.intersection(options):
        raise ValueError("Contraction options apply to einsum only")
    axes: Report = dict(
        batch_size=strict_int(batch_size, "batch_size", min_val=1),
        prompt_len=strict_int(prompt_len, "prompt_len", min_val=1),
        context_len=None if context_len is None else strict_int(context_len, "context_len", min_val=1),
    )
    with physical(target) as device:
        if device.count != 1:
            raise ValueError("Discovery requires a single-GPU target")
        dt: str = effective_settings("discover")["dtype"] if dtype is None else dtype
        sites: list[Site] = all_sites(semantic, **axes)
        if action in ("egraph", "expr", "einsum"):
            space: Space = Space(semantic.graph, dimensions(**axes))
            roots: set[int] = set(space.candidates(action == "einsum", region is None))
            chosen: Site = select_site([s for s in sites if s["id"] in roots], region, family=action)
            result: Report = _search(space.project(chosen["id"]), action, device.gpu, dt, **options)
        elif action in ("monoid", "semiring"):
            if action == "semiring" and options:
                raise ValueError(
                    "Online semiring geometry and law are inferred from the linked operation"
                )
            chosen = select_site([s for s in sites if s["op"] in _REDUCTIONS], region, family=action)
            layout: NumericFormat | None = format_spec(dt)
            canonical: str = layout.name if layout is not None else dt
            surrogate: bool = layout is not None and canonical not in ALIASES
            arithmetic: str = layout.trace_dtype if layout is not None and surrogate else canonical
            result = _reduce(chosen, action, device.gpu, arithmetic, options)
            if layout is not None and surrogate:
                result.update(
                    dtype=layout.name,
                    arithmetic_dtype=arithmetic,
                    stability_scope="activation_arithmetic_only",
                )
        else:
            raise ValueError(f"Unknown Semantic IR discovery action: {action}")
        result.update(
            device.identity(semantic),
            region=chosen["name"],
            site_id=chosen["id"],
            visits=chosen["visits"],
            workload_revision=semantic.workload_revision(
                **axes, region=chosen["id"], dtype=result["dtype"]
            ),
        )
        return result
