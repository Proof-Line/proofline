"""Bind semantic tensor regions and physical snapshots to existing kernel engines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.config import effective_settings
from proofline.host.ir import SemanticInput, physical
from proofline.host.regions import (
    Site,
    all_sites,
    kernel_regions,
    product_operands,
    scaffold_dimensions,
    select_site,
)

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU


def solve_schedule(
    family: str,
    *,
    device: GPU | ConstraintIR,
    kwargs: dict[str, Any],
    use_z3: bool = False,
) -> dict[str, Any]:
    """Solve one validated CLI/MCP request; the certificate shares its search domain."""
    from proofline._utils import strict_bool

    strict_bool(use_z3, "use_z3")
    if family == "gemm":
        from proofline.scheduling.schedule_solver import (
            prove_schedule_z3,
            solve_gemm_schedule,
        )

        criteria: set[str] = {"target_us", "min_occupancy_pct"}
        if not use_z3 and criteria.intersection(kwargs):
            raise ValueError("A latency or occupancy certificate requires use_z3=True")
        report: dict[str, Any] = solve_gemm_schedule(
            device=device,
            **{key: value for key, value in kwargs.items() if key not in criteria},
        )
        if use_z3:
            # Neither the displayed shortlist nor an explanation changes the proof domain.
            # Fused epilogues describe opportunities after the product; they
            # never change the enumerated dot geometry.
            display: set[str] = {
                "top_k",
                "inspect",
                "inspect_mode",
                "inspect_split_k",
                "epilogue_ops",
                "target_name",
            }
            domain: dict[str, Any] = {
                k: v for k, v in kwargs.items() if k not in display
            }
            report["z3_certificate"] = prove_schedule_z3(device=device, **domain)
        return report
    if use_z3:
        raise ValueError("Schedule certificates are only supported for GEMM")
    if family == "attention":
        from proofline.scheduling.non_gemm_solvers import solve_attention_schedule

        return solve_attention_schedule(device=device, **kwargs)
    if family == "moe":
        from proofline.scheduling.non_gemm_solvers import (
            solve_moe_grouped_gemm_schedule,
        )

        return solve_moe_grouped_gemm_schedule(device=device, **kwargs)
    if family == "reduction":
        from proofline.scheduling.non_gemm_solvers import solve_fused_reduction_schedule

        return solve_fused_reduction_schedule(device=device, **kwargs)
    raise ValueError(f"Unknown schedule family: {family!r}")


def _descriptor(site: Site) -> Site:
    keys: tuple[str, ...] = (
        "id",
        "name",
        "function",
        "term",
        "receiver",
        "op",
        "family",
        "dimensions",
        "dtype",
        "input_shapes",
        "output_shape",
        "visits",
        "decoder_role",
        "epilogue_ops",
        "template_activation",
    )
    return {name: site[name] for name in keys if name in site}


def site_dtype(
    site: Site, target: ConstraintIR, explicit: str | None, section: str
) -> str:
    value: str = (
        explicit
        if explicit is not None
        else site["preferred_dtype"] or effective_settings(section)["dtype"]
    )
    return target.canonical_format(value.removeprefix("torch."))


def kernel_dtype(
    family: str,
    target: ConstraintIR,
    dtype: str,
    *,
    operand_widths: tuple[float, float, float] | None = None,
) -> str:
    """Resolve the actual operand type of a weight-free kernel.

    A W4A16 model projects FP16 activations for a row reduction or SDPA;
    the packed storage format belongs to the matrix product's weight.
    """
    canonical: str = target.canonical_format(dtype.removeprefix("torch."))
    if family in ("attention", "reduction", "recurrent_megakernel"):
        return activation_dtype(target, canonical)
    if operand_widths and operand_widths == (target.layouts[canonical]["activation_bytes"],) * 3:
        return activation_dtype(target, canonical)
    return canonical


def activation_dtype(target: ConstraintIR, canonical: str) -> str:
    """Map a combined format to its activation storage in the pinned catalog."""
    layout: Site = target.layouts[canonical]
    width: float = layout["activation_bytes"]
    if not layout["packed"] or width == target.profile.storage_bytes(canonical):
        return canonical
    execution: str = layout["trace_dtype"]
    if width == target.profile.storage_bytes(execution):
        return execution
    if width == 1:
        return "fp8"
    raise ValueError(f"{canonical} has no direct {width:g}-byte activation type")


def site_widths(
    site: Site, target: ConstraintIR, dtype: str
) -> tuple[float, float, float] | None:
    """Storage widths in GEMM operand order, including a lifted weight on either side."""
    canonical: str = target.canonical_format(dtype)
    weight: float = target.profile.storage_bytes(canonical)
    activation: float = target.layouts[canonical]["activation_bytes"]
    from proofline._native.semantic_graph import element_bytes

    def width(port: Site) -> float:
        return element_bytes(
            port["kind"], port["role"], port["dtype"], weight, activation
        )

    left, right = product_operands(site)
    layout: tuple[float, float, float] = (
        width(left),
        width(right),
        width(site["output"]),
    )
    return None if layout == (weight, weight, weight) else layout


def _problem(site: Site, target: ConstraintIR, options: Site, section: str) -> Site:
    # A CLI or MCP caller may supply a shape as an assertion. Rebinding the
    # program itself is the only way to change the operation's geometry.
    dimensions: Site = dict(site["dimensions"])
    if site.get("epilogue_ops"):
        dimensions["epilogue_ops"] = site["epilogue_ops"]
    for name, value in dimensions.items():
        supplied: Any = options.get(name)
        if name == "epilogue_ops" and isinstance(supplied, tuple):
            supplied = list(supplied)
        if supplied is not None and (
            supplied != value or isinstance(supplied, bool) != isinstance(value, bool)
        ):
            raise ValueError(
                f"{site['name']}: {name}={supplied!r} conflicts with semantic {name}={value!r}"
            )
    dtype: str = site_dtype(site, target, options.get("dtype"), section)
    if site["family"] in ("gemm", "fused_mlp"):
        dimensions["operand_widths"] = site_widths(site, target, dtype)
    return {**options, **dimensions, "dtype": dtype}


def _workload(
    batch_size: int, prompt_len: int, context_len: int | None, training: bool
) -> Site:
    from proofline._utils import strict_bool, strict_int

    return {
        **({"training": True} if strict_bool(training, "training") else {}),
        "batch_size": strict_int(batch_size, "batch_size", min_val=1),
        "prompt_len": strict_int(prompt_len, "prompt_len", min_val=1),
        "context_len": strict_int(context_len, "context_len", min_val=1)
        if context_len is not None
        else None,
    }


def schedule_ir(
    subject: SemanticInput,
    target: ConstraintIR | GPU | str,
    family: str | None = None,
    *,
    region: str | int | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
    use_z3: bool = False,
    **options: Any,
) -> Site:
    """Schedule one operation from a saved invocation, including its epilogue."""
    subject = SemanticInput.coerce(subject)
    if family is not None and family not in ("attention", "gemm", "moe", "reduction"):
        raise ValueError(f"Unknown schedule family: {family!r}")
    workload: Site = _workload(batch_size, prompt_len, context_len, training)
    with physical(target, num_gpus=1) as bound:
        sites: list[Site] = kernel_regions(subject, family, **workload)
        site: Site = select_site(sites, region, family=family)
        params: Site = _problem(site, bound.constraints, options, "schedule")
        workload_dtype: str = params["dtype"]
        params["dtype"] = kernel_dtype(
            site["family"],
            bound.constraints,
            workload_dtype,
            operand_widths=params.get("operand_widths"),
        )
        if site["family"] == "moe":
            params["dtype"] = activation_dtype(bound.constraints, workload_dtype)
            if not params.get("weight_dtype") and params["dtype"] != workload_dtype:
                params["weight_dtype"] = workload_dtype
        if site["family"] == "attention":
            # A catalog's example latent rank cannot change a dense KV call.
            params.setdefault("mla_kv_lora_rank", None)
            if params["mla_kv_lora_rank"] and not site["dimensions"].get(
                "mla_kv_lora_rank"
            ):
                raise ValueError("A dense SDPA call has no latent KV rank")
        report: Site = solve_schedule(
            site["family"], device=bound.constraints, kwargs=params, use_z3=use_z3
        )
        return {
            **report,
            **bound.identity(subject),
            "region": _descriptor(site),
            "workload_dtype": workload_dtype,
            "workload_revision": subject.workload_revision(
                **workload, dtype=workload_dtype, region=site["id"]
            ),
        }


def scaffold_site(
    subject: SemanticInput, target: ConstraintIR, site: Site, **options: Any
) -> Site:
    """Lower one item returned by kernel_regions, reusing its resolved site.

    Bulk callers already hold the same physical context for the entire graph.
    The public forge_ir entry point binds that context for individual requests.
    """
    from proofline.compiler.kernel_forge import synthesize_kernel_scaffold

    params: Site = _problem(site, target, options, "forge")
    identity: Site = {
        **subject.identity(target),
        "region": _descriptor(site),
        "workload_dtype": params["dtype"],
    }
    try:
        params["dtype"] = kernel_dtype(
            site["family"],
            target,
            params["dtype"],
            operand_widths=params.get("operand_widths"),
        )
        if site["family"] == "moe":
            params["weight_dtype"] = params["dtype"]
            params["dtype"] = activation_dtype(target, params["dtype"])
            if (
                params.get("backend") or effective_settings("forge")["backend"]
            ) == "triton" and params["weight_dtype"] != params["dtype"]:
                raise ValueError(
                    "The grouped Triton starter requires one pointer type for weights and activations"
                )
        shape: Site = scaffold_dimensions(site)
    except ValueError as exc:
        return {
            **identity,
            "kind": "kernel_forge_scaffold",
            "status": "unplaced",
            "device": target.profile.name,
            "arch": target.arch,
            "family": site["family"],
            "backend": params.get("backend") or effective_settings("forge")["backend"],
            "dtype": params["dtype"],
            "problem": site["dimensions"],
            "reason": str(exc),
            "n_candidates_evaluated": 0,
            "n_feasible": 0,
            "rejection_histogram": {"semantic_layout": 1},
            "estimate_scope": None,
            "schedule_summary": {},
            "launch_plan": None,
            "static_audit": {"ast_syntax_valid": None, "smem_within_cta_cap": None},
            "code": None,
        }
    for key in site["dimensions"]:
        params.pop(key, None)
    params.update(shape)
    result: Site = synthesize_kernel_scaffold(site["family"], target, **params)
    return {**result, **identity}


def _chain(
    subject: SemanticInput,
    target: ConstraintIR,
    action: str,
    workload: Site,
    region: str | int | None,
    options: Site,
) -> Site:
    from proofline._utils import strict_int
    from proofline.compiler.kernel_forge import forge_iterate, plan_launch_strategy
    from proofline.graph.semantic import dimensions
    from proofline.serving.quantization import LLMQuantSpec, native_encoding

    override: str | None = options.pop("dtype", None)
    widths: Site = target.layouts
    fp32_rate: float = target.profile.peak_flops("fp32")
    bandwidth: float = target.profile.bandwidth()
    floor_us: float = 0.0
    visits: float = 0.0
    total_traffic: float = 0.0
    axes: dict[str, float] = dimensions(**workload)
    selected: Site | None = None
    groups: dict[str, list[int]] = {}
    if region is not None:
        selected = select_site(all_sites(subject, **workload), region)
        groups[site_dtype(selected, target, override, "forge")] = [selected["id"]]
    elif override is not None:
        # A missing index set here means every invocation in the chain.
        groups[target.canonical_format(override.removeprefix("torch."))] = []
    else:
        # Extract the same arithmetic spelling as site_dtype, avoiding Python
        # records for all operands/views when the caller wants only pricing.
        default: str = effective_settings("forge")["dtype"]
        names: dict[str, str] = {}
        for index, spelling in enumerate(subject.graph.site_formats(axes)):
            if spelling not in names:
                names[spelling] = target.canonical_format(
                    (spelling or default).removeprefix("torch.")
                )
            groups.setdefault(names[spelling], []).append(index)

    count_sites: int = 0
    for dtype, indices in groups.items():
        rate: float = native_encoding(LLMQuantSpec(dtype)).tensor_rate(target.profile)
        weight: float = target.profile.storage_bytes(dtype)
        activation: float = widths[dtype]["activation_bytes"]
        demand: list[list[float]] = subject.graph.demand(axes, activation, weight)
        for index in indices or range(len(demand)):
            tensor, scalar, traffic, calls = demand[index]
            # Serial dispatches add, but compute and traffic inside one site
            # can overlap. All demands already include the site's visits.
            floor_us += 1e6 * max(
                tensor / rate, scalar / fp32_rate, traffic / bandwidth
            )
            visits += calls
            total_traffic += traffic
            count_sites += 1
    if not count_sites:
        raise ValueError(
            "Launch pricing requires an executable operation in the selected entry"
        )
    count: int = max(1, round(visits))
    options["num_kernels_in_chain"] = (
        count
        if options.get("num_kernels_in_chain") is None
        else strict_int(
            options["num_kernels_in_chain"], "num_kernels_in_chain", min_val=1
        )
    )
    timing: str = "kernel_est_us" if action == "launch" else "kernel_floor_us"
    derived: bool = options.get(timing) is None
    if derived:
        options[timing] = (
            floor_us / options["num_kernels_in_chain"]
            if action == "launch"
            else floor_us
        )
    report: Site = (
        plan_launch_strategy(gpu=target, **options)
        if action == "launch"
        else forge_iterate(gpu=target, **options)
    )
    return {
        **report,
        **subject.identity(target),
        "workload_revision": subject.workload_revision(
            **workload,
            dtype=next(iter(groups)) if len(groups) == 1 else sorted(groups),
            region=selected["id"] if selected is not None else None,
        ),
        "region": _descriptor(selected)
        if selected is not None
        else {"name": subject.name, "sites": count_sites},
        "semantic_chain": {
            "sites": count_sites,
            "visits": visits,
            "floor_us": floor_us,
            "traffic_bytes": total_traffic,
            "timing_source": "site_rooflines" if derived else "explicit",
        },
    }


def forge_ir(
    subject: SemanticInput,
    target: ConstraintIR | GPU | str,
    action: str,
    *,
    family: str | None = None,
    region: str | int | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
    **options: Any,
) -> Site:
    """Synthesize, price or refine a saved invocation against one machine."""
    subject = SemanticInput.coerce(subject)
    if family is not None and action != "scaffold":
        raise ValueError("family selects the scaffold operation")
    workload: Site = _workload(batch_size, prompt_len, context_len, training)
    with physical(target, num_gpus=1) as bound:
        if action == "scaffold":
            sites: list[Site] = kernel_regions(subject, family, **workload)
            site: Site = select_site(sites, region, family=family)
            result: Site = scaffold_site(subject, bound.constraints, site, **options)
            result["workload_revision"] = subject.workload_revision(
                **workload, region=site["id"], dtype=result["workload_dtype"]
            )
            return result
        if action in ("launch", "iterate"):
            return _chain(subject, bound.constraints, action, workload, region, options)
        if action in ("fx_codegen", "fx-codegen"):
            from proofline.compiler.semantic_codegen import lower_semantic_to_triton

            if training:
                raise ValueError("fx_codegen lowers an inference entry")
            if region is not None:
                raise ValueError(
                    "fx_codegen lowers a whole entry; use entry to choose the program"
                )
            return lower_semantic_to_triton(
                subject, bound.constraints, **workload, **options
            )
        raise ValueError(f"Unknown forge action: {action!r}")
