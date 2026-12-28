"""Bind semantic tensor regions and physical snapshots to existing kernel engines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.config import effective_settings
from proofline.host.ir import SemanticInput, physical
from proofline.host.operators import (
    SCAFFOLD_FIELDS,
    Operator,
    activation_bytes,
    family_operator,
)
from proofline.host.operators import activation_dtype as activation_dtype
from proofline.host.operators import kernel_dtype as kernel_dtype
from proofline.host.operators import product_storage as product_storage
from proofline.host.regions import (
    Site,
    all_sites,
    kernel_regions,
    product_operands,
    scaffold_dimensions,
    select_site,
)

if TYPE_CHECKING:
    from proofline.compiler.fx_triton_codegen import LiveModule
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


def site_widths(
    site: Site, target: ConstraintIR, dtype: str
) -> tuple[float, float, float] | None:
    """Storage widths in GEMM operand order, including a lifted weight on either side."""
    canonical: str = target.canonical_format(dtype)
    weight: float = target.profile.storage_bytes(canonical)
    activation: float = activation_bytes(target, canonical)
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


def _operator(
    subject: SemanticInput | None,
    family: str | None,
    region: str | int | None,
    workload: Site,
    options: Site,
) -> Operator:
    if subject is None:
        if family is None:
            raise ValueError("A shape descriptor requires an operator family")
        return Operator.from_descriptor(family, options)
    site: Site = select_site(
        kernel_regions(subject, family, **workload), region, family=family
    )
    return _linked_operator(site)


def _linked_operator(site: Site) -> Operator:
    operator: Operator | None = Operator.from_site(site)
    if operator is None:
        raise ValueError(f"{site['name']} has no kernel projection")
    return operator


def _problem(
    operator: Operator, target: ConstraintIR, options: Site, section: str
) -> Site:
    params: Site = operator.bind(options)
    site: Site | None = operator.site
    if site is not None:
        dtype: str = site_dtype(site, target, options.get("dtype"), section)
        params["dtype"] = options.get("dtype") or dtype
        if operator.family in ("gemm", "fused_mlp"):
            params["operand_widths"] = site_widths(site, target, dtype)
    return params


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
    subject: SemanticInput | None,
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
    """Schedule a linked operation or an explicitly shaped operator descriptor."""
    if subject is not None:
        subject = SemanticInput.coerce(subject)
    if family is not None and family not in ("attention", "gemm", "moe", "reduction"):
        raise ValueError(f"Unknown schedule family: {family!r}")
    workload: Site = _workload(batch_size, prompt_len, context_len, training)
    with physical(target, num_gpus=1) as bound:
        operator: Operator = _operator(subject, family, region, workload, options)
        params: Site = _problem(operator, bound.constraints, options, "schedule")
        identity: Site = {}
        site: Site | None = operator.site
        if site is not None and subject is not None:
            workload_dtype: str = bound.constraints.canonical_format(params["dtype"])
            if operator.family == "attention":
                # A catalog's example latent rank cannot change a dense KV call.
                params.setdefault("mla_kv_lora_rank", None)
                if params["mla_kv_lora_rank"] and not operator.dimensions.get(
                    "mla_kv_lora_rank"
                ):
                    raise ValueError("A dense SDPA call has no latent KV rank")
            identity = {
                **bound.identity(subject),
                "region": _descriptor(site),
                "workload_dtype": workload_dtype,
                "workload_revision": subject.workload_revision(
                    **workload, dtype=workload_dtype, region=site["id"]
                ),
            }
        result: Site = solve_schedule(
            operator.family, device=bound.constraints, kwargs=params, use_z3=use_z3
        )
        result.update(identity)
        return result


def scaffold_site(
    subject: SemanticInput, target: ConstraintIR, site: Site, **options: Any
) -> Site:
    """Lower one item returned by kernel_regions, reusing its resolved site.

    Bulk callers already hold the same physical context for the entire graph.
    The public forge_ir entry point binds that context for individual requests.
    """
    return _scaffold(_linked_operator(site), target, options, subject)


def _scaffold(
    operator: Operator,
    target: ConstraintIR,
    options: Site,
    subject: SemanticInput | None,
) -> Site:
    from proofline.compiler.kernel_forge import scaffold_operator

    params: Site = _problem(operator, target, options, "forge")
    identity: Site = {}
    site: Site | None = operator.site
    if site is not None and subject is not None:
        identity = {
            **subject.identity(target),
            "region": _descriptor(site),
            "workload_dtype": target.canonical_format(params["dtype"]),
        }
        try:
            shape: Site = scaffold_dimensions(site)
        except ValueError as exc:
            from proofline.compiler.kernel_forge import unplaced

            return {
                **unplaced(
                    operator, target, params["dtype"], params.get("backend"), str(exc)
                ),
                **identity,
            }
        for key in site["dimensions"]:
            params.pop(key, None)
        params.update(shape)
    operation: Operator = family_operator(
        operator.family, params, effective_settings("forge"), site
    )
    controls: Site = {
        key: value for key, value in params.items() if key not in SCAFFOLD_FIELDS
    }
    result: Site = scaffold_operator(operation, target, **controls)
    return {**result, **identity}


def _project_chain(
    subject: SemanticInput,
    target: ConstraintIR,
    action: str,
    workload: Site,
    region: str | int | None,
    options: Site,
) -> Site:
    from proofline._utils import strict_int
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
    return {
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


_MK_REGION_FAMILY: dict[str, str] = {
    "stick_breaking": "attention",
    "flash_attention": "attention",
    "gla_decay": "attention",
    "mamba2_ssd": "attention",
    "gemm": "gemm",
    "fused_reduction": "reduction",
}
_SITE_TO_MK_FAMILY: dict[str, str] = {
    "attention": "flash_attention",
    "gemm": "gemm",
    "fused_mlp": "gemm",
    "reduction": "fused_reduction",
}


def _project_microkernel_site(
    subject: SemanticInput,
    target: ConstraintIR,
    family: str | None,
    region: str | int | None,
    workload: Site,
    options: Site,
) -> tuple[str, Site, Site]:
    """Bind one linked Semantic IR site onto micro-kernel workload geometry and Dual-IR identities."""
    region_fam: str | None = _MK_REGION_FAMILY.get(family) if family is not None else None
    sites: list[Site] = (
        kernel_regions(subject, region_fam, **workload) if region_fam is not None else []
    )
    if not sites:
        sites = kernel_regions(subject, None, **workload)
    if not sites:
        sites = all_sites(subject, **workload)
    site: Site = select_site(sites, region, family=region_fam)

    site_fam: str = str(site.get("family") or "")
    resolved_family: str = (
        family
        if family is not None
        else _SITE_TO_MK_FAMILY.get(site_fam, "gemm")
    )
    dims: Site = dict(site.get("dimensions") or {})
    derived: Site = {}
    if site_fam == "attention":
        derived.update(
            batch=int(dims.get("batch", 1)),
            num_heads=int(dims.get("num_q_heads", 1)),
            q_len=int(dims.get("q_len", 1)),
            kv_len=int(dims.get("kv_len", dims.get("q_len", 1))),
            head_dim=int(dims.get("head_dim", 64)),
            causal=bool(dims.get("causal", True)),
            causal_alignment=str(dims.get("causal_alignment") or "bottom_right"),
        )
    elif site_fam in ("gemm", "fused_mlp"):
        derived.update(
            batch=int(dims.get("batch", 1)),
            num_heads=1,
            q_len=int(dims.get("m", 64)),
            kv_len=int(dims.get("n", 64)),
            head_dim=int(dims.get("k", 64)),
            causal=False,
        )
    elif site_fam == "reduction":
        derived.update(
            batch=1,
            num_heads=1,
            q_len=int(dims.get("num_rows", 64)),
            kv_len=int(dims.get("num_rows", 64)),
            head_dim=int(dims.get("hidden_dim", 64)),
            causal=False,
            op_kind=str(dims.get("op_kind") or site.get("op") or ""),
        )
    else:
        shapes = site.get("input_shapes") or ()
        first = list(shapes[0]) if shapes else []
        if len(first) >= 4:
            derived.update(
                batch=int(first[0]),
                num_heads=int(first[1]),
                q_len=int(first[2]),
                kv_len=int(first[2]),
                head_dim=int(first[3]),
            )
        elif len(first) == 3:
            derived.update(
                batch=int(first[0]),
                num_heads=1,
                q_len=int(first[1]),
                kv_len=int(first[1]),
                head_dim=int(first[2]),
            )
        elif len(first) == 2:
            derived.update(
                batch=1,
                num_heads=1,
                q_len=int(first[0]),
                kv_len=int(first[0]),
                head_dim=int(first[1]),
            )

    explicit_dtype: str | None = options.get("dtype")
    resolved_dtype: str = site_dtype(site, target, explicit_dtype, "forge")
    derived["dtype"] = explicit_dtype or resolved_dtype
    for key, val in options.items():
        if val is not None:
            derived[key] = val

    workload_dtype: str = target.canonical_format(str(derived["dtype"]))
    identity: Site = {
        **subject.identity(target),
        "region": _descriptor(site),
        "workload_dtype": workload_dtype,
        "workload_revision": subject.workload_revision(
            **workload,
            dtype=workload_dtype,
            region=site["id"],
            family=resolved_family,
        ),
    }
    return resolved_family, derived, identity


def forge_ir(
    subject: SemanticInput | None,
    target: ConstraintIR | GPU | str,
    action: str,
    *,
    live: LiveModule | None = None,
    family: str | None = None,
    region: str | int | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
    **options: Any,
) -> Site:
    """Synthesize, price, plan micro-kernels, or audit a linked or explicit kernel problem."""
    if subject is not None:
        subject = SemanticInput.coerce(subject)
    if live is not None and (
        subject is not None or action not in ("fx_codegen", "fx-codegen")
    ):
        raise ValueError("A live module supplies the whole fx_codegen entry")
    if family is not None and action not in (
        "scaffold",
        "microkernel",
        "audit_kernel",
        "audit-kernel",
    ):
        raise ValueError("family selects the scaffold, microkernel, or audit_kernel operation")
    workload: Site = _workload(batch_size, prompt_len, context_len, training)
    if action in ("fx_codegen", "fx-codegen"):
        from proofline.compiler.semantic_codegen import lower_semantic_to_triton

        if training:
            raise ValueError("fx_codegen lowers an inference entry")
        if region is not None:
            raise ValueError(
                "fx_codegen lowers a whole entry; use entry to choose the program"
            )
        entry: SemanticInput | LiveModule | None = live if live is not None else subject
        if entry is None:
            raise ValueError("fx_codegen requires an entry")
        return lower_semantic_to_triton(entry, target, **workload, **options)
    with physical(target, num_gpus=1) as bound:
        if action == "scaffold":
            operator: Operator = _operator(subject, family, region, workload, options)
            result: Site = _scaffold(operator, bound.constraints, options, subject)
            if operator.site is not None and subject is not None:
                result["workload_revision"] = subject.workload_revision(
                    **workload,
                    region=operator.site["id"],
                    dtype=result["workload_dtype"],
                )
            return result
        if action in ("launch", "iterate"):
            from proofline.compiler.kernel_forge import (
                forge_iterate,
                plan_launch_strategy,
            )

            identity: Site = (
                _project_chain(
                    subject, bound.constraints, action, workload, region, options
                )
                if subject is not None
                else {}
            )
            execute = plan_launch_strategy if action == "launch" else forge_iterate
            report: Site = execute(gpu=bound.constraints, **options)
            report.update(identity)
            return report
        if action == "microkernel":
            from proofline.scheduling.microkernel import (
                compare_microkernel_targets,
                plan_microkernel_squeeze,
            )

            opts = dict(options)
            compare_targets = opts.pop("compare_gpus", None)
            if compare_targets is None:
                compare_targets = opts.pop("compare_targets", None)
            phase = opts.pop("phase", None)
            if phase is not None:
                if phase not in ("training", "inference"):
                    raise ValueError(f"phase must be 'training' or 'inference', got {phase!r}")
                include_bwd = phase == "training"
            else:
                include_bwd = True if training else bool(opts.pop("include_backward", True))
            opts.pop("include_backward", None)
            if "num_q_heads" in opts and "num_heads" not in opts:
                opts["num_heads"] = opts.pop("num_q_heads")
            else:
                opts.pop("num_q_heads", None)
            mk_family: str | None = family or opts.pop("microkernel_family", None)
            opts.pop("microkernel_family", None)

            if subject is not None:
                resolved_fam, derived, identity = _project_microkernel_site(
                    subject, bound.constraints, mk_family, region, workload, opts
                )
                call_kwargs = {
                    k: v
                    for k, v in derived.items()
                    if k
                    in (
                        "dtype",
                        "batch",
                        "num_heads",
                        "q_len",
                        "kv_len",
                        "head_dim",
                        "causal",
                        "causal_alignment",
                        "op_kind",
                        "emit_sfu_offload",
                        "sfu_max_abs_err",
                        "top_k",
                    )
                    and v is not None
                }
                if compare_targets is not None:
                    plans: list[Site] = []
                    for tgt in compare_targets:
                        with physical(tgt, num_gpus=1) as b_i:
                            _, d_i, id_i = _project_microkernel_site(
                                subject, b_i.constraints, resolved_fam, region, workload, opts
                            )
                            kw_i = {
                                k: v
                                for k, v in d_i.items()
                                if k
                                in (
                                    "dtype",
                                    "batch",
                                    "num_heads",
                                    "q_len",
                                    "kv_len",
                                    "head_dim",
                                    "causal",
                                    "causal_alignment",
                                    "op_kind",
                                    "emit_sfu_offload",
                                    "sfu_max_abs_err",
                                )
                                and v is not None
                            }
                            pl_i = plan_microkernel_squeeze(
                                b_i.constraints,
                                resolved_fam,
                                training=include_bwd,
                                top_k=3,
                                **kw_i,
                            )
                            pl_i.update(id_i)
                            plans.append(pl_i)
                    rows: list[Site] = []
                    for pl in plans:
                        best = pl["best_schedule"]
                        rows.append(
                            {
                                "device": pl["device"],
                                "vendor": pl["vendor"],
                                "arch": pl["arch"],
                                "backend": pl["fragment_contract"]["native_backend"],
                                "warp_size": pl["hardware_envelope"]["warp_size"],
                                "smem_cap_kb": pl["hardware_envelope"]["smem_limit_per_cta_kb"],
                                "fragment_row_lanes": pl["fragment_contract"]["fragment_row_lanes"],
                                "best_tile": f"{best['BM']}x{best['BN']}x{best['HD']}" if best else None,
                                "best_stages": best["num_stages"] if best else None,
                                "occupancy_pct": best["occupancy_pct"] if best else 0.0,
                                "dominant_unit": best["dominant_unit"] if best else None,
                                "est_base_us": best["est_base_us"] if best else None,
                                "est_offload_us": best["est_with_sfu_offload_us"] if best else None,
                                "sfu_offload_speedup": best["sfu_offload_est_speedup"] if best else None,
                                "constraint_revision": pl.get("constraint_revision"),
                                "dtype_warnings": pl["dtype_warnings"],
                            }
                        )
                    return {
                        "kind": "microkernel_multi_target_comparison",
                        "evidence_level": "ANALYTICAL_ZERO_GPU",
                        "semantic_revision": subject.revision,
                        "binding_revision": subject.binding_revision,
                        "region": identity["region"],
                        "family": resolved_fam,
                        "dtype": str(call_kwargs.get("dtype", "bf16")).lower(),
                        "training": include_bwd,
                        "rows": rows,
                        "plans": plans,
                    }
                rep = plan_microkernel_squeeze(
                    bound.constraints,
                    resolved_fam,
                    training=include_bwd,
                    **call_kwargs,
                )
                rep.update(identity)
                return rep

            if mk_family is None:
                raise ValueError("microkernel requires a family or a Semantic IR (--ir)")
            call_kwargs = {
                k: v
                for k, v in opts.items()
                if k
                in (
                    "dtype",
                    "batch",
                    "num_heads",
                    "q_len",
                    "kv_len",
                    "head_dim",
                    "causal",
                    "causal_alignment",
                    "op_kind",
                    "emit_sfu_offload",
                    "sfu_max_abs_err",
                    "top_k",
                )
                and v is not None
            }
            if compare_targets is not None:
                call_kwargs.pop("top_k", None)
                return compare_microkernel_targets(
                    compare_targets, mk_family, training=include_bwd, **call_kwargs
                )
            return plan_microkernel_squeeze(
                bound.constraints, mk_family, training=include_bwd, **call_kwargs
            )

        if action in ("audit_kernel", "audit-kernel"):
            from proofline.evidence.kernel_source_audit import audit_microkernel_source

            opts = dict(options)
            source_obj = opts.pop("source", None)
            if source_obj is None:
                raise ValueError("audit_kernel requires 'source' (file path or inline kernel source)")
            phase = opts.pop("phase", None)
            if phase is not None:
                if phase not in ("training", "inference"):
                    raise ValueError(f"phase must be 'training' or 'inference', got {phase!r}")
                include_bwd = phase == "training"
            else:
                include_bwd = True if training else bool(opts.pop("include_backward", True))
            opts.pop("include_backward", None)
            filename = opts.pop("filename", None)
            mk_family = family or opts.pop("microkernel_family", None)
            opts.pop("microkernel_family", None)
            if "num_q_heads" in opts and "num_heads" not in opts:
                opts["num_heads"] = opts.pop("num_q_heads")
            else:
                opts.pop("num_q_heads", None)

            if subject is not None:
                resolved_fam, derived, identity = _project_microkernel_site(
                    subject, bound.constraints, mk_family, region, workload, opts
                )
                audit_fam = mk_family if mk_family is not None else None
                rep = audit_microkernel_source(
                    source_obj,
                    bound.constraints,
                    dtype=str(derived.get("dtype", "bf16")),
                    family=audit_fam,
                    default_family=resolved_fam,
                    filename=filename,
                    batch=int(derived["batch"]) if "batch" in derived else 4,
                    num_heads=int(derived["num_heads"]) if "num_heads" in derived else 12,
                    q_len=int(derived["q_len"]) if "q_len" in derived else 2048,
                    kv_len=int(derived["kv_len"]) if "kv_len" in derived else None,
                    head_dim=int(derived["head_dim"]) if "head_dim" in derived else None,
                    causal=bool(derived.get("causal", True)),
                    causal_alignment=str(derived.get("causal_alignment") or "bottom_right"),
                    op_kind=str(derived["op_kind"]) if derived.get("op_kind") else None,
                    training=include_bwd,
                )
                rep.update(identity)
                return rep

            return audit_microkernel_source(
                source_obj,
                bound.constraints,
                dtype=str(opts.get("dtype") or effective_settings("forge")["dtype"]),
                family=mk_family,
                filename=filename,
                batch=int(opts["batch"]) if opts.get("batch") is not None else 4,
                num_heads=int(opts["num_heads"]) if opts.get("num_heads") is not None else 12,
                q_len=int(opts["q_len"]) if opts.get("q_len") is not None else 2048,
                kv_len=int(opts["kv_len"]) if opts.get("kv_len") is not None else None,
                head_dim=int(opts["head_dim"]) if opts.get("head_dim") is not None else None,
                causal=bool(opts.get("causal", True)),
                causal_alignment=str(opts.get("causal_alignment") or "bottom_right"),
                op_kind=str(opts["op_kind"]) if opts.get("op_kind") else None,
                training=include_bwd,
            )

        raise ValueError(f"Unknown forge action: {action!r}")
