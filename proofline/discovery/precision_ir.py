"""Project linked operation shapes and shared state onto native precision search."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import settings
from proofline.discovery.accuracy_model import (
    RecipeError,
    _evaluate_latencies,
    _sqnr_db_from_rel_err,
    evaluate_recipe_errors,
)
from proofline.discovery.accuracy_pareto import (
    _allocate_layers,
    _normalize_operator_spec,
    _validate_budgets,
    evaluate_operator,
)
from proofline.discovery.layer_probe import (
    CalibratedLayer,
    Observation,
    Option,
    Samples,
)
from proofline.discovery.precision_policy import (
    COSTS,
    AccuracyRecipe,
    Cost,
    Search,
    recipes,
    search_policy,
)
from proofline.discovery.target import Target, study_target
from proofline.hardware.devices import GPU
from proofline.host.ir import BoundTarget, SemanticInput
from proofline.host.operators import Operator
from proofline.host.regions import all_sites, select_site

Record = dict[str, Any]


def _family(site: Record) -> str | None:
    op: str = site["op"]
    if op == "grouped_linear" and site.get("decoder_role") == "ffn.experts.up_proj":
        return "moe"
    if op in ("layer_norm", "rms_norm", "softmax", "_softmax"):
        return op.replace("_", "")
    return {
        "gemm": "gemm",
        "sdpa": "attention",
        "attention": "attention",
        "moe": "moe",
        "conv": "conv2d",
        "reduction": "reduction",
    }.get(site["kind"])


def _dimensions(site: Record, family: str) -> Record:
    shapes: list[list[int]] = site["input_shapes"]
    out: list[int] = site["output_shape"]
    if family == "gemm" and site["op"] in ("grouped_linear", "feed_forward"):
        # A bank is read once per touched expert; its rows already include
        # routing multiplicity. Keep separate assignment slots for gate/down.
        weight: list[int] = shapes[1]
        matrices: int = weight[1] if len(weight) == 4 else 1
        tokens: int = math.prod(out[:-1])
        return {
            "batch": 1,
            "m": tokens * matrices,
            "n": weight[-2],
            "k": weight[-1],
            "weight_copies": matrices * min(weight[0], tokens),
        }
    if family == "conv2d":
        if len(out) != 4 or len(shapes) < 2 or len(shapes[1]) != 4:
            raise ValueError(f"{site['name']}: expected NCHW Conv2d with a rank-four kernel")
        batch, c_out, h, w = out
        c_in: int = shapes[0][1]
        _, channels, kh, kw = shapes[1]
        if kh != kw or not channels or c_in % channels:
            raise ValueError(
                f"{site['name']}: Conv2d precision recipes require a square grouped kernel"
            )
        return dict(
            batch=batch, c_in=c_in, c_out=c_out, h=h, w=w, kernel_size=kh, groups=c_in // channels
        )
    kind: str = "reduction" if family in ("rmsnorm", "layernorm", "softmax") else family
    operator: Operator | None = Operator.from_site(site, kind)
    dims: Mapping[str, Any] | None = None if operator is None else operator.dimensions
    if (
        dims is None
        and kind == "reduction"
        and site["op"]
        in (
            "sum",
            "mean",
            "prod",
            "amax",
            "amin",
            "min",
            "max",
            "argmin",
            "argmax",
            "std",
            "var",
            "var_mean",
            "norm",
            "linalg_vector_norm",
        )
    ):
        rows: int = math.prod(out)
        return {"num_rows": rows, "hidden_dim": math.prod(shapes[0]) // rows}
    if dims is None:
        raise ValueError(f"{site['name']}: cannot project {family} dimensions from linked operands")
    if family == "attention" and dims.get("v_head_dim", dims["head_dim"]) != dims["head_dim"]:
        raise ValueError(
            f"{site['name']}: attention accuracy recipes require equal K and V head widths"
        )
    spec: Record = {key: dims[key] for key in COSTS[family].shape if key in dims}
    if family == "attention" and dims["causal"]:
        spec["causal_alignment"] = dims["causal_alignment"]
        limits: list[int] = [
            int(site["attributes"].get(key, 0))
            for key in ("sliding_window", "sparse_attn_kv_budget")
        ]
        if max(limits) > 0:
            spec["window_size"] = min(limit for limit in limits if limit > 0)
    if family == "moe":
        spec["expert_matrices"] = 3 if dims["gated_mlp"] else 2
    return spec


def _operator(
    sites: list[Record],
    target: BoundTarget,
    family: str | None,
    region: str | int | None,
    options: Record,
) -> Record:
    if family is not None and family not in COSTS:
        raise ValueError(f"Unknown precision cost {family!r}")
    kind: str | None = COSTS[family].family if family else None
    candidates: list[Record] = [
        site
        for site in sites
        if _family(site)
        and (
            kind is None
            or _family(site) == kind
            or (kind == "gemm" and site["op"] == "grouped_linear")
            or (kind == "reduction" and _family(site) in ("rmsnorm", "layernorm", "softmax"))
        )
    ]
    chosen: Record = select_site(candidates, region, family=kind)
    inferred: str | None = kind or _family(chosen)
    assert inferred is not None
    dims: Record = _dimensions(chosen, inferred)
    for key in list(options):
        if key in _GEOMETRY:
            if key not in dims or dims[key] != options[key]:
                raise ValueError(
                    f"{key}={options[key]} conflicts with the geometry of {chosen['name']}"
                )
            del options[key]
    operator: Operator = Operator(family or inferred, dims, chosen)
    result: Record = evaluate_operator(operator, target, **options)
    result.update(region=chosen["name"], site_id=chosen["id"], visits=chosen["visits"])
    return result


_GEOMETRY: frozenset[str] = frozenset(
    {
        "m",
        "n",
        "k",
        "batch",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
        "causal",
        "num_rows",
        "hidden_dim",
        "c_in",
        "c_out",
        "h",
        "w",
        "kernel_size",
        "groups",
        "num_experts",
        "top_k_experts",
        "total_tokens",
        "ffn_dim",
        "causal_alignment",
        "window_size",
        "expert_matrices",
        "weight_copies",
    }
)


@dataclass(frozen=True)
class _Call:
    site: Record
    family: str
    dims: Record
    visits: int


def _groups(sites: Sequence[Record]) -> tuple[list[list[_Call]], list[tuple[int, int, float]]]:
    """One recipe per storage owner. Charge projection boundaries, never list adjacency."""
    groups: list[list[_Call]] = []
    owners: dict[tuple[str, int], int] = {}
    producers: dict[int, int] = {}
    edges: list[tuple[int, int, float]] = []
    for site in sites:
        family: str | None = "gemm" if site["op"] == "grouped_linear" else _family(site)
        sid: int = site["id"]
        ports: list[Record] = site["inputs"]
        if family not in ("gemm", "conv2d", "moe"):
            # Unary pointwise activations preserve the incoming precision.
            if site["kind"] == "pointwise" and len(site["parents"]) == 1:
                parent: int = site["parents"][0]
                if parent in producers:
                    producers[sid] = producers[parent]
            continue
        key: tuple[str, int] = ("site", sid)
        for port in ports:
            if port["kind"] == "parameter" and len(port["shape"]) >= 2:
                key = ("storage", port["storage"])
                break
        if key not in owners:
            owners[key] = len(groups)
            groups.append([])
        group: int = owners[key]
        producers[sid] = group
        visits: int = int(site["visits"])
        groups[group].append(_Call(site, family, _dimensions(site, family), visits))
        for port in ports:
            src: int | None = producers.get(port["producer"])
            if src is not None and src != group:
                edges.append((src, group, visits * port["elements"]))
    if not groups:
        raise ValueError(
            "Mixed precision allocation requires a linked projection or Conv2d; use pareto op for other operators"
        )
    return groups, edges


def _module(
    sites: list[Record],
    gpu: GPU,
    *,
    samples: Samples | None = None,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    error_budgets: Sequence[float] | None = None,
    verify_end_to_end_cpu: bool | None = None,
    auto_tighten: bool | None = None,
    include_cast_boundary_cost: bool | None = None,
    seed: int | None = None,
    input_bound: float | None = None,
    outlier_ratio: float | None = None,
    condition_number: float | None = None,
) -> Record:
    if seed is not None:
        strict_int(seed, "seed", min_val=0, max_val=2**63 - 1)
    if verify_end_to_end_cpu is not None:
        strict_bool(verify_end_to_end_cpu, "verify_end_to_end_cpu")
    if auto_tighten is not None:
        strict_bool(auto_tighten, "auto_tighten")
    if samples is None and (verify_end_to_end_cpu or auto_tighten):
        raise ValueError(
            "CPU calibration and automatic tightening need live weights and samples; use pareto module with a model factory"
        )
    search: Search = search_policy()
    casts: bool = (
        search.include_cast_boundary_cost
        if include_cast_boundary_cost is None
        else strict_bool(include_cast_boundary_cost, "include_cast_boundary_cost")
    )
    budgets, requested = _validate_budgets(
        error_budgets, max_rel_error, min_sqnr_db, default_budgets=search.layer_budgets
    )
    defaults: Mapping[str, Any] = settings("pareto")
    bound: float = strict_float(
        defaults["input_bound"] if input_bound is None else input_bound,
        "input_bound",
        exclusive_min=0.0,
    )
    ratio: float = strict_float(
        defaults["outlier_ratio"] if outlier_ratio is None else outlier_ratio,
        "outlier_ratio",
        min_val=1.0,
    )
    cond: float = strict_float(
        defaults["condition_number"] if condition_number is None else condition_number,
        "condition_number",
        min_val=1.0,
    )
    choices: tuple[AccuracyRecipe, ...] = recipes("layer")
    groups, edges = _groups(sites)
    verify: bool = samples is not None and (
        search.verify_end_to_end_cpu if verify_end_to_end_cpu is None else verify_end_to_end_cpu
    )
    tighten: bool = search.auto_tighten if auto_tighten is None else auto_tighten

    # Repeated transformer layers share shape and policy, not state. Price
    # a shape once within this query and keep independent assignment slots.
    @cache
    def price(
        family: str, dimensions: tuple[tuple[str, Any], ...], peak: float, crest: float
    ) -> tuple[list[Record], list[RecipeError]]:
        cost: Cost = COSTS[family]
        shape, reduction, _, _ = _normalize_operator_spec(cost, dict(dimensions))
        return _evaluate_latencies(choices, cost, gpu, shape), evaluate_recipe_errors(
            choices,
            cost,
            reduction_len=reduction,
            input_bound=peak,
            outlier_ratio=crest,
            condition_number=cond,
        )

    layers: list[CalibratedLayer] = []
    for calls in groups:
        count: int = sum(c.visits for c in calls)
        observations: dict[str, Observation] = {}
        if samples is not None:
            for call in calls:
                obs: Observation = samples.by_site[call.site["id"]]
                observations[obs.name] = obs
        name: str = next(iter(observations), calls[0].site["name"])
        if samples is not None:
            samples.aliases[name] = tuple(observations)
        peak: float = max((o.bound for o in observations.values()), default=bound)
        crest: float = max((o.outlier_ratio for o in observations.values()), default=ratio)
        sensitivity: float = (
            sum(o.sensitivity for o in observations.values()) if observations else float(count)
        )
        size: int = sum(c.visits * math.prod(c.site["output_shape"]) for c in calls)
        prices = [price(c.family, tuple(c.dims.items()), peak, crest) for c in calls]
        options: list[Option] = []
        baseline: float = 0.0
        for i, recipe in enumerate(choices):
            times: list[float] = [
                c.visits * row[i]["t_total_us"] for c, (row, _) in zip(calls, prices, strict=True)
            ]
            if recipe.recipe_id == "fp32":
                baseline = sum(times)
            errors: list[float | None] = [estimates[i].rms for _, estimates in prices]
            if any(error is None for error in errors):
                continue
            # A perturbation observes all invocations of a shared module at
            # once. Analytical sensitivities instead count each invocation.
            if observations:
                measured: list[tuple[float, float | None]] = [
                    (o.sensitivity, o.measure(recipe)) for o in observations.values()
                ]
                if any(err is None for _, err in measured):
                    continue
                error_sum: float = sum(weight * err for weight, err in measured if err is not None)
                # A disconnected branch may have zero output sensitivity.
                # Preserve local error even when its budget contribution is zero.
                rms: float = (
                    error_sum / sensitivity if sensitivity
                    else sum(err for _, err in measured if err is not None) / len(measured)
                )
            else:
                error_sum = sum(
                    c.visits * err for c, err in zip(calls, errors, strict=True) if err is not None
                )
                rms = error_sum / count
            worst: int = max(range(len(calls)), key=times.__getitem__)
            options.append(
                Option(
                    recipe_id=recipe.recipe_id,
                    label=recipe.label,
                    t_total_us=sum(times),
                    binding=prices[worst][0][i]["binding"],
                    layer_rms_rel_err=rms,
                    weighted_err=error_sum,
                    sqnr_db=_sqnr_db_from_rel_err(rms),
                    act_bytes=recipe.act_bytes,
                )
            )
        if not options:
            raise ValueError(f"All precision recipes overflowed on {name!r}")
        summary: Record = dict(
            layer=name,
            kind=calls[0].family,
            shape_spec=calls[0].dims,
            call_count=count,
            input_bound=round(peak, 4),
            outlier_ratio=crest,
            condition_number=cond,
            sensitivity=round(sensitivity, 4),
            fp32_us=baseline,
            n_safe_recipes=len(options),
            site_ids=[c.site["id"] for c in calls],
        )
        layers.append(CalibratedLayer(name, count, size, round(sensitivity, 4), summary, options))
    result: Record = _allocate_layers(
        gpu,
        layers,
        choices,
        budgets,
        requested,
        provenance=("MEASURED_CPU_REF" if samples is not None else "DERIVED_STATISTICAL")
        + "+ROOFLINE_MCKP",
        verify=samples.verify if samples is not None and verify else None,
        auto_tighten=tighten,
        include_cast_boundary_cost=casts,
        edges=edges,
    )
    result.update(
        error_scope=(
            "CPU layer measurements with modeled projection costs."
            if samples is not None
            else "Analytical projection costs and additive RMS surrogate; unit sensitivity per call, no measured end-to-end error."
        ),
        cast_edges=len(edges),
        n_sites=len(sites),
        n_projection_sites=sum(len(group) for group in groups),
    )
    return result


def pareto_ir(
    subject: SemanticInput | Path | Mapping[str, Any],
    target: Target,
    *,
    action: Literal["module", "operator"] | None = None,
    op_family: str | None = None,
    region: str | int | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    **options: Any,
) -> Record:
    """Search the precision frontier for a linked operation or its shared projections."""
    with study_target(target, "pareto") as device:
        return evaluate_program(
            SemanticInput.coerce(subject),
            device,
            action=action,
            op_family=op_family,
            region=region,
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
            **options,
        )


def evaluate_program(
    semantic: SemanticInput,
    device: BoundTarget,
    *,
    action: Literal["module", "operator"] | None = None,
    op_family: str | None = None,
    region: str | int | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    **options: Any,
) -> Record:
    if action is None:
        action = "operator" if region is not None or op_family is not None else "module"
    axes: Record = {
        "batch_size": strict_int(batch_size, "batch_size", min_val=1),
        "prompt_len": strict_int(prompt_len, "prompt_len", min_val=1),
        "context_len": None
        if context_len is None
        else strict_int(context_len, "context_len", min_val=1),
    }
    sites: list[Record] = all_sites(semantic, **axes)
    if action == "operator":
        result: Record = _operator(sites, device, op_family, region, options)
        axes["region"] = result["site_id"]
    elif action == "module":
        if region is not None or op_family is not None:
            raise ValueError("Region selection applies to operator precision search")
        result = _module(sites, device.gpu, **options)
    else:
        raise ValueError(f"Unknown precision action: {action}")
    result.update(device.identity(semantic), workload_revision=semantic.workload_revision(**axes))
    return result
