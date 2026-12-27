"""Bind semantic tensor regions and physical snapshots to existing kernel engines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.config import effective_settings
from proofline.host.ir import SemanticInput, physical
from proofline.host.regions import Site, all_sites, kernel_regions, scaffold_dimensions, select_site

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
    if family == "gemm":
        from proofline.scheduling.schedule_solver import (
            prove_schedule_z3,
            solve_gemm_schedule,
        )

        report: dict[str, Any] = solve_gemm_schedule(device=device, **kwargs)
        if use_z3:
            # Neither the displayed shortlist nor an explanation changes the proof domain.
            display: set[str] = {"top_k", "inspect", "inspect_mode", "inspect_split_k"}
            domain: dict[str, Any] = {k: v for k, v in kwargs.items() if k not in display}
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
        "id", "name", "function", "term", "receiver", "op", "family", "dimensions",
        "dtype", "input_shapes", "output_shape", "visits", "decoder_role", "epilogue_ops",
        "template_activation",
    )
    return {name: site[name] for name in keys if name in site}


def _dtype(site: Site, target: ConstraintIR, explicit: str | None, section: str) -> str:
    if explicit is not None:
        return target.canonical_format(explicit.removeprefix("torch."))
    for value in (site, *site["inputs"]):
        dtype: str = (value.get("dtype") or "").removeprefix("torch.")
        if dtype and dtype not in {"bool", "long", "int", "int64", "int32", "int16"}:
            return target.canonical_format(dtype)
    return target.canonical_format(effective_settings(section)["dtype"])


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
        if supplied is not None and (supplied != value or isinstance(supplied, bool) != isinstance(value, bool)):
            raise ValueError(f'{site["name"]}: {name}={supplied!r} conflicts with semantic {name}={value!r}')
    return {
        **options, **dimensions, "dtype": _dtype(site, target, options.get("dtype"), section)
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
    use_z3: bool = False,
    **options: Any,
) -> Site:
    """Schedule one operation from a saved invocation, including its epilogue."""
    subject = SemanticInput.coerce(subject)
    if family is not None and family not in ("attention", "gemm", "moe", "reduction"):
        raise ValueError(f"Unknown schedule family: {family!r}")
    sites: list[Site] = kernel_regions(
        subject, family, batch_size=batch_size, prompt_len=prompt_len, context_len=context_len
    )
    site: Site = select_site(sites, region, family=family)
    with physical(target, num_gpus=1) as bound:
        params: Site = _problem(site, bound.constraints, options, "schedule")
        report: Site = solve_schedule(
            site["family"], device=bound.constraints, kwargs=params, use_z3=use_z3
        )
        return {**report, **bound.identity(subject), "region": _descriptor(site)}


def scaffold_site(
    subject: SemanticInput, target: ConstraintIR, site: Site, **options: Any
) -> Site:
    """Lower one item returned by kernel_regions, reusing its resolved site.

    Bulk callers already hold the same physical context for the entire graph.
    The public forge_ir entry point binds that context for individual requests.
    """
    from proofline.compiler.kernel_forge import synthesize_kernel_scaffold

    params: Site = _problem(site, target, options, "forge")
    identity: Site = {**subject.identity(target), "region": _descriptor(site)}
    try:
        shape: Site = scaffold_dimensions(site)
    except ValueError as exc:
        return {
            **identity, "kind": "kernel_forge_scaffold", "status": "unplaced",
            "device": target.profile.name, "arch": target.arch, "family": site["family"],
            "backend": params.get("backend") or effective_settings("forge")["backend"],
            "dtype": params["dtype"], "problem": site["dimensions"], "reason": str(exc),
            "n_candidates_evaluated": 0, "n_feasible": 0, "rejection_histogram": {"semantic_layout": 1},
            "estimate_scope": None, "schedule_summary": {}, "launch_plan": None,
            "static_audit": {"ast_syntax_valid": None, "smem_within_cta_cap": None}, "code": None,
        }
    for key in site["dimensions"]:
        params.pop(key, None)
    params.update(shape)
    result: Site = synthesize_kernel_scaffold(site["family"], target, **params)
    return {**result, **identity}


def _chain(
    subject: SemanticInput, target: ConstraintIR, action: str,
    sites: list[Site], region: str | int | None, options: Site,
) -> Site:
    from proofline.compiler.kernel_forge import forge_iterate, plan_launch_strategy

    if region is not None:
        sites = [select_site(sites, region)]
    if not sites:
        raise ValueError("Launch pricing requires an executable operation in the selected entry")
    override: str | None = options.pop("dtype", None)
    widths: Site = target.layouts
    fp32_rate: float = target.profile.peak_flops("fp32")
    bandwidth: float = target.profile.bandwidth()
    floor_us: float = 0.0
    visits: float = 0.0
    for site in sites:
        dtype: str = _dtype(site, target, override, "forge")
        weight: float = target.profile.storage_bytes(dtype)
        activation: float = widths[dtype]["activation_bytes"]
        traffic: float = site["weight_reads"] * weight + (
            site["activation_traffic"] + site["buffer_reads"]
        ) * activation
        # A chain serializes dispatches, while compute and traffic may overlap
        # inside one operation. Work counts already include the site's visits.
        floor_us += 1e6 * max(
            site["tensor_flops"] / target.profile.peak_flops(dtype),
            site["scalar_flops"] / fp32_rate,
            traffic / bandwidth,
        )
        visits += site["visits"]
    count: int = max(1, round(visits))
    if options.get("num_kernels_in_chain") is None:
        options["num_kernels_in_chain"] = count
    timing: str = "kernel_est_us" if action == "launch" else "kernel_floor_us"
    derived: bool = options.get(timing) is None
    if derived:
        options[timing] = floor_us / options["num_kernels_in_chain"] if action == "launch" else floor_us
    report: Site = (
        plan_launch_strategy(gpu=target, **options) if action == "launch"
        else forge_iterate(gpu=target, **options)
    )
    return {
        **report, **subject.identity(target),
        "region": _descriptor(sites[0]) if region is not None else {"name": subject.name, "sites": len(sites)},
        "semantic_chain": {
            "sites": len(sites), "visits": visits, "floor_us": floor_us,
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
    **options: Any,
) -> Site:
    """Synthesize, price or refine a saved invocation against one machine."""
    subject = SemanticInput.coerce(subject)
    if family is not None and action != "scaffold":
        raise ValueError("family selects the scaffold operation")
    workload: Site = {"batch_size": batch_size, "prompt_len": prompt_len, "context_len": context_len}
    with physical(target, num_gpus=1) as bound:
        if action == "scaffold":
            sites: list[Site] = kernel_regions(subject, family, **workload)
            site: Site = select_site(sites, region, family=family)
            return scaffold_site(subject, bound.constraints, site, **options)
        if action in ("launch", "iterate"):
            return _chain(subject, bound.constraints, action, all_sites(subject, **workload), region, options)
        if action in ("fx_codegen", "fx-codegen"):
            from proofline.compiler.semantic_codegen import lower_semantic_to_triton

            if region is not None:
                raise ValueError("fx_codegen lowers a whole entry; use entry to choose the program")
            report: Site = lower_semantic_to_triton(subject, bound.constraints, **workload, **options)
            return {**report, **bound.identity(subject)}
        raise ValueError(f"Unknown forge action: {action!r}")
