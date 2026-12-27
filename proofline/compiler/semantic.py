"""Compiler entry points for a saved program and an independently saved machine.

Source-level planning and graph scheduling consume the same binding, but have
different outputs: edits carry source coordinates, schedules carry site IDs.
Publishing a diff requires the original bytes. A detached package instead
takes state explicitly, like an exported graph with lifted parameters.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict

from proofline._utils import strict_int
from proofline.config import current_config, effective_settings
from proofline.config.domains import numeric_domain
from proofline.config.export import CHOICES
from proofline.host.documents import write_report
from proofline.host.ir import BoundTarget, SemanticInput, physical
from proofline.source import from_ir

if TYPE_CHECKING:
    from torch import nn

    from proofline.compiler.optimization_input import OptimizationInput
    from proofline.experiments.semantic import RuntimeCall
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection

Model: TypeAlias = SemanticInput | Mapping[str, Any] | str | Path
Record: TypeAlias = dict[str, Any]


class _Workload(TypedDict):
    batch_size: int
    prompt_len: int
    context_len: int


def _workload(batch_size: int, prompt_len: int, context_len: int | None) -> _Workload:
    return {
        "batch_size": strict_int(batch_size, "batch_size", min_val=1),
        "prompt_len": strict_int(prompt_len, "prompt_len", min_val=1),
        "context_len": strict_int(
            prompt_len if context_len is None else context_len, "context_len", min_val=1
        ),
    }


def execution_revision(
    subject: SemanticInput,
    constraints: ConstraintIR,
    dtype: str,
    *,
    batch_size: int,
    prompt_len: int,
    context_len: int | None,
    eval_mode: bool,
    include_backward: bool = False,
) -> str:
    """Identify a tensor execution independently of transport and compiler settings."""
    return subject.workload_revision(
        batch_size=batch_size,
        prompt_len=prompt_len,
        context_len=context_len,
        dtype=constraints.canonical_format(dtype),
        eval_mode=eval_mode,
        **({"include_backward": True} if include_backward else {}),
    )


def _source_options(subject: SemanticInput, workload: _Workload) -> Record:
    # The graph evaluator binds B/T/S at invocation. Link those same symbols
    # here so source rewrites and the physical schedule see the same shapes.
    options: Record = subject.link_options
    bindings: Any = options["bindings"]
    for name, value in (
        ("B", workload["batch_size"]),
        ("T", workload["prompt_len"]),
        ("S", workload["context_len"]),
    ):
        if isinstance(bindings, dict):
            bindings.setdefault(name, value)
        elif not any(item.partition("=")[0].strip() == name for item in bindings):
            bindings.append(f"{name}={value}")
    return options


def _package(
    subject: SemanticInput,
    target: BoundTarget,
    output: Path,
    backend: str,
    dtype: str,
    workload: _Workload,
    semantics: str,
    revision: str,
) -> Record:
    from proofline.compiler.semantic_codegen import (
        lower_semantic_to_python,
        lower_semantic_to_triton,
    )

    if backend == "cuda":
        raise ValueError(
            "CUDA source edits require project_root; use emit_kernels for detached CUDA kernels"
        )
    report: Record
    sources: dict[str, str] = {}
    if backend in ("auto", "triton"):
        report = lower_semantic_to_triton(
            subject,
            target.constraints,
            dtype=dtype,
            verify_cpu=False,
            package_semantics=semantics,
            **workload,
        )
        sources["_triton.py"] = report.pop("combined_code")
        sources["__init__.py"] = report.pop("entry_code")
    else:
        report = lower_semantic_to_python(
            subject, target.constraints, dtype=dtype, **workload
        )
        report["runtime"] = "torch"
        sources["__init__.py"] = report.pop("combined_code")
    for name, code in sources.items():
        compile(code, str(output / name), "exec")
    manifest: Record = {
        **report,
        **target.identity(subject),
        "output": str(output),
        "entry_point": "run_fused_module",
        "workload_revision": revision,
        "state": "external",
        "workload": workload,
        "dtype": dtype,
        "files": list(sources),
    }
    encoded: str = json.dumps(manifest, indent=2, allow_nan=False)
    for name, code in sources.items():
        write_report(output / name, code)
    write_report(output / "proofline.json", encoded + "\n")
    return manifest


def _kernels(
    subject: SemanticInput,
    target: BoundTarget,
    output: Path,
    backend: str,
    dtype: str,
    workload: _Workload,
    revision: str,
    training: bool,
) -> Record:
    from proofline.host.kernels import scaffold_site, site_widths
    from proofline.host.regions import kernel_regions

    language: str = "cuda" if backend == "cuda" else "triton"
    suffix: str = ".cu" if language == "cuda" else ".py"
    # The same projection may appear in every layer. Retain the site map,
    # solving each distinct shape once and writing identical code only once.
    schedules: dict[str, Record] = {}
    files: dict[str, str] = {}
    flags: dict[str, bool] = {"training": True} if training else {}
    canonical: str = target.constraints.canonical_format(dtype)
    for site in kernel_regions(subject, **workload, training=training):
        # A bias, attention mask or non-unit scale changes the launch ABI even
        # when the matrix sizes coincide. Keep incompatible sites distinct.
        key: str = json.dumps(
            [
                site["family"],
                site["op"],
                site["dimensions"],
                site_widths(site, target.constraints, canonical)
                if site["family"] == "gemm"
                else None,
                site.get("epilogue_ops"),
                site["attributes"],
                site["dtype"],
                [(x["shape"], x["dtype"]) for x in site["inputs"]],
            ],
            sort_keys=True,
        )
        if key not in schedules:
            result: Record = scaffold_site(
                subject, target.constraints, site, dtype=dtype, backend=language
            )
            code: str | None = result.pop("code", None)
            if code and code not in files:
                files[code] = f"kernel_{site['id']}{suffix}"
            schedules[key] = {
                **result,
                "file": files.get(code) if code else None,
                "sites": [],
            }
        occurrence: Record = {
            field: site[field]
            for field in (
                "id",
                "name",
                "function",
                "term",
                "visits",
                "receiver",
                "decoder_role",
            )
            if field in site
        }
        occurrence["workload_revision"] = subject.workload_revision(
            **workload,
            dtype=canonical,
            region=site["id"],
            **flags,
        )
        schedules[key]["sites"].append(occurrence)
    manifest: Record = {
        **target.identity(subject),
        "backend": language,
        "training": training,
        "workload_revision": revision,
        "dtype": dtype,
        "workload": workload,
        "output": str(output),
        "files": list(files.values()),
        "schedules": list(schedules.values()),
    }
    encoded: str = json.dumps(manifest, indent=2, allow_nan=False)
    for code, name in files.items():
        write_report(output / name, code)
    write_report(output / "kernels.json", encoded + "\n")
    return manifest


def compile_policy(**overrides: Any) -> Record:
    """Resolve the compiler vocabulary once for saved and callable programs."""
    policy: Record = effective_settings("compile")
    for key, choices in CHOICES.items():
        value: Any = overrides.get(key)
        if value is not None:
            if value not in choices:
                raise ValueError(f"{key} must be one of {choices}, got {value!r}")
            policy[key] = value
    if policy["objective"] == "training-throughput" and policy["mode"] != "training":
        raise ValueError("training-throughput requires mode='training'")
    if overrides.get("dynamic") is not None:
        policy["dynamic"] = overrides["dynamic"]
    if not isinstance(policy["dynamic"], bool):
        raise TypeError("dynamic must be a boolean")
    for key in ("memory_budget_mb", "atol", "rtol"):
        if overrides.get(key) is not None:
            policy[key] = numeric_domain("compile", key).parse(overrides[key], key)
    return policy


def _compile(
    subject: SemanticInput,
    target: BoundTarget,
    workload: _Workload,
    *,
    dtype: str | None,
    mode: str,
    eval_mode: bool,
    include_backward: bool,
    memory_budget_mb: float | None,
    backend: str | None = None,
    semantics: str | None = None,
    objective: str | None = None,
    dynamic: bool | None = None,
    specialize: str | None = None,
    dispatch: str | None = None,
    profile: Mapping[str, object] | None = None,
    decode_steps: int | None = None,
    cost_model: str | None = None,
    frozen: bool = False,
    rewrite_policy: str | None = None,
    chain_objective: str = "target",
    project_root: str | Path | None = None,
    emit_source: str | Path | None = None,
    emit_patch: str | Path | None = None,
    emit_kernels: str | Path | None = None,
    atol: float | None = None,
    rtol: float | None = None,
) -> Record:
    policy: Record = compile_policy(
        backend=backend,
        mode=mode,
        objective=objective,
        semantics=semantics,
        specialize=specialize,
        dynamic=dynamic,
        memory_budget_mb=memory_budget_mb,
        atol=atol,
        rtol=rtol,
    )
    backend = policy["backend"]
    training: bool = mode == "training"
    if dispatch is None:
        dispatch = (
            ("multiversion" if policy["specialize"] == "aot" else "adaptive")
            if policy["dynamic"]
            else "static"
        )
    budget: float | None = policy["memory_budget_mb"]
    for key, path in (
        ("emit_source", emit_source),
        ("emit_patch", emit_patch),
        ("emit_kernels", emit_kernels),
    ):
        if path is not None and not str(path).strip():
            raise ValueError(f"{key} expects a nonempty path")
    if emit_patch is not None and project_root is None:
        raise ValueError(
            "A source patch requires --project-root with the matching checkout"
        )
    if subject.is_decoder and (project_root is not None or emit_source is not None):
        raise ValueError(
            "Decoder dialect carries operation shapes. Use --emit-kernels, or a full tensor program for --emit-source"
        )
    options: Record = _source_options(subject, workload)
    if rewrite_policy is not None or chain_objective != "target":
        options.update(rewrite_policy=rewrite_policy, chain_objective=chain_objective)
    planned: Record = from_ir(
        subject.document,
        **options,
        stage="optimize",
        constraints=target.constraints,
        backend="torch" if backend == "python" else backend,
        dtype=dtype or "",
        semantics=policy["semantics"],
        dispatch=dispatch,
        profile=profile,
        objective="latency"
        if policy["objective"] == "training-throughput"
        else policy["objective"],
        memory_budget=None if budget is None else round(budget * 1e6),
        inference=not training,
        training=training,
        frozen=frozen,
        decode_steps=decode_steps,
        cost_model=cost_model,
        project_root=project_root,
        emit_source=emit_source if project_root is not None else None,
        emit_patch=emit_patch,
    )
    planned.update(target.identity(subject))
    selected_dtype: str = planned["optimization"]["target"]["dtype"]
    revision: str = execution_revision(
        subject,
        target.constraints,
        selected_dtype,
        eval_mode=eval_mode,
        include_backward=include_backward,
        **workload,
    )
    planned["workload_revision"] = revision
    planned["compile_contract"] = {
        "backend": backend,
        "dtype": selected_dtype,
        "mode": mode,
        "semantics": policy["semantics"],
        "objective": policy["objective"],
        "rewrite_policy": rewrite_policy,
        "chain_objective": chain_objective,
        "dispatch": dispatch,
        "specialize": policy["specialize"],
        "parity": {
            "status": "unmeasured",
            "atol": policy["atol"],
            "rtol": policy["rtol"],
        },
        "workload": workload,
    }
    if emit_source is not None and project_root is None:
        planned["package"] = _package(
            subject,
            target,
            Path(emit_source),
            str(backend),
            selected_dtype,
            workload,
            policy["semantics"],
            revision,
        )
    if emit_kernels is not None:
        planned["kernels"] = _kernels(
            subject,
            target,
            Path(emit_kernels),
            str(backend),
            selected_dtype,
            workload,
            revision,
            training=not eval_mode,
        )
    return planned


def compile_ir(
    model: Model,
    target: str | GPU | DeviceSelection | ConstraintIR | None = None,
    *,
    dtype: str | None = None,
    mode: str | None = None,
    memory_budget_mb: float | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    **options: Any,
) -> Record:
    """Plan a saved program, publish source edits, or emit a lifted-state package.

    Pass a SemanticInput to supply linkage facts. With project_root, emit_source
    and emit_patch publish the native source plan. With just emit_source the
    package accepts state explicitly. emit_kernels writes a site-indexed bundle.
    """
    subject: SemanticInput = SemanticInput.coerce(model)
    policy: Record = effective_settings("compile")
    workload: _Workload = _workload(batch_size, prompt_len, context_len)
    mode = policy["mode"] if mode is None else mode
    if memory_budget_mb is None:
        memory_budget_mb = policy["memory_budget_mb"]
    with physical(policy["gpu"] if target is None else target) as machine:
        if dtype is None and (
            subject.is_decoder or current_config().has_override("compile", "dtype")
        ):
            dtype = policy["dtype"]
        result: Record = _compile(
            subject,
            machine,
            workload,
            dtype=dtype,
            mode=str(mode),
            eval_mode=mode == "inference",
            include_backward=mode == "training",
            memory_budget_mb=memory_budget_mb,
            **options,
        )
        if subject.is_decoder:
            from proofline.compiler.optimizer import optimize_module

            result["physical_plan"] = optimize_module(
                subject,
                gpu=machine.gpu,
                dtype=dtype,
                depth="kernel",
                eval_mode=mode == "inference",
                include_backward=mode == "training",
                # Only joint backward planners have a retained-activation
                # budget. Inference memory caps belong to the source plan.
                memory_budget_mb=memory_budget_mb if mode == "training" else None,
                **workload,
            )
        return result


def optimize_ir(
    model: Model | nn.Module | RuntimeCall | OptimizationInput,
    target: str | GPU | DeviceSelection | ConstraintIR | None = None,
    *,
    example_input: Any = None,
    runtime: RuntimeCall | None = None,
    include_source_plan: bool = True,
    dtype: str | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    eval_mode: bool | None = None,
    include_backward: bool = False,
    memory_budget_mb: float | None = None,
    mode: str | None = None,
    **options: Any,
) -> Record:
    """Run graph, schedule, evidence and source passes against one bound pair."""
    from proofline.compiler.optimization_input import OptimizationInput
    from proofline.compiler.optimizer import optimize_module

    policy: Record = effective_settings("optimize")
    workload: _Workload = _workload(batch_size, prompt_len, context_len)
    if mode is None:
        mode = (
            "training"
            if include_backward or eval_mode is False
            else effective_settings("compile")["mode"]
        )
    if eval_mode is None:
        eval_mode = mode == "inference"
    if include_backward and memory_budget_mb is None:
        memory_budget_mb = effective_settings("compile")["memory_budget_mb"]
    if mode == "inference" and (include_backward or not eval_mode):
        raise ValueError("Training and backward plans require mode='training'")
    source: Record = {
        key: options.pop(key)
        for key in (
            "backend",
            "semantics",
            "objective",
            "dynamic",
            "specialize",
            "dispatch",
            "profile",
            "decode_steps",
            "cost_model",
            "chain_objective",
            "frozen",
            "project_root",
            "emit_source",
            "emit_patch",
            "emit_kernels",
            "atol",
            "rtol",
        )
        if key in options
    }
    dtype = policy["dtype"] if dtype is None else dtype
    with physical(policy["gpu"] if target is None else target) as machine:
        execution: OptimizationInput = OptimizationInput.bind(
            Path(model) if isinstance(model, str) else model,
            example_input,
            gpu=machine.gpu,
            dtype=dtype,
            eval_mode=eval_mode,
            include_backward=include_backward,
            runtime=runtime,
        )
        # A failed analysis must leave source and patch destinations intact.
        result: Record = optimize_module(
            execution,
            gpu=machine.gpu,
            dtype=dtype,
            eval_mode=eval_mode,
            include_backward=include_backward,
            memory_budget_mb=memory_budget_mb,
            **workload,
            **options,
        )
        if not include_source_plan:
            if source:
                raise ValueError("Source options require include_source_plan=True")
            return result
        result["source_plan"] = _compile(
            execution.subject,
            machine,
            workload,
            dtype=dtype,
            mode=mode,
            eval_mode=eval_mode,
            include_backward=include_backward,
            memory_budget_mb=memory_budget_mb,
            rewrite_policy=options.get("rewrite_policy"),
            **source,
        )
        return result
