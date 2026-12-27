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
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._utils import strict_int
from proofline.config import effective_settings
from proofline.config.domains import numeric_domain
from proofline.config.export import CHOICES
from proofline.host.documents import write_report
from proofline.host.ir import BoundTarget, SemanticInput, physical
from proofline.source import from_ir

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection

Model: TypeAlias = SemanticInput | Mapping[str, Any] | str | Path
Record: TypeAlias = dict[str, Any]


def _workload(batch_size: int, prompt_len: int, context_len: int | None) -> dict[str, int]:
    return {
        "batch_size": strict_int(batch_size, "batch_size", min_val=1),
        "prompt_len": strict_int(prompt_len, "prompt_len", min_val=1),
        "context_len": strict_int(prompt_len if context_len is None else context_len, "context_len", min_val=1),
    }


def _source_options(subject: SemanticInput, workload: dict[str, int]) -> Record:
    # The graph evaluator binds B/T/S at invocation. Link those same symbols
    # here so source rewrites and the physical schedule see the same shapes.
    options: Record = subject.options
    bindings: Any = options["bindings"]
    for name, value in zip(("B", "T", "S"), workload.values(), strict=True):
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
    workload: dict[str, int],
) -> Record:
    from proofline.compiler.semantic_codegen import lower_semantic_to_python, lower_semantic_to_triton

    if backend == "cuda":
        raise ValueError("CUDA source edits require project_root; use emit_kernels for detached CUDA kernels")
    report: Record
    if backend in ("auto", "triton"):
        report = lower_semantic_to_triton(subject, target.constraints, dtype=dtype, verify_cpu=False, **workload)
    else:
        report = lower_semantic_to_python(subject, target.constraints, dtype=dtype, **workload)
    code: str = report.pop("combined_code")
    filename: Path = output / "__init__.py"
    compile(code, str(filename), "exec")
    manifest: Record = {
        **report, **target.identity(subject), "output": str(output), "entry_point": "run_fused_module",
        "state": "external", "workload": workload, "dtype": dtype,
    }
    encoded: str = json.dumps(manifest, indent=2, allow_nan=False)
    write_report(filename, code)
    write_report(output / "proofline.json", encoded + "\n")
    return manifest


def _kernels(
    subject: SemanticInput,
    target: BoundTarget,
    output: Path,
    backend: str,
    dtype: str,
    workload: dict[str, int],
) -> Record:
    from proofline.host.kernels import scaffold_site
    from proofline.host.regions import kernel_regions

    language: str = "cuda" if backend == "cuda" else "triton"
    suffix: str = ".cu" if language == "cuda" else ".py"
    # The same projection may appear in every layer. Retain the site map,
    # solving each distinct shape once and writing identical code only once.
    schedules: dict[str, Record] = {}
    files: dict[str, str] = {}
    for site in kernel_regions(subject, **workload):
        key: str = json.dumps([site["family"], site["dimensions"]], sort_keys=True)
        if key not in schedules:
            result: Record = scaffold_site(subject, target.constraints, site, dtype=dtype, backend=language)
            code: str | None = result.pop("code", None)
            if code and code not in files:
                files[code] = f"kernel_{site['id']}{suffix}"
            schedules[key] = {**result, "file": files.get(code) if code else None, "sites": []}
        schedules[key]["sites"].append({"id": site["id"], "name": site["name"]})
    manifest: Record = {
        **target.identity(subject), "backend": language, "dtype": dtype, "workload": workload,
        "output": str(output), "files": list(files.values()), "schedules": list(schedules.values()),
    }
    encoded: str = json.dumps(manifest, indent=2, allow_nan=False)
    for code, name in files.items():
        write_report(output / name, code)
    write_report(output / "kernels.json", encoded + "\n")
    return manifest


def _compile(
    subject: SemanticInput,
    target: BoundTarget,
    workload: dict[str, int],
    *,
    dtype: str | None,
    mode: str,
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
    project_root: str | Path | None = None,
    emit_source: str | Path | None = None,
    emit_patch: str | Path | None = None,
    emit_kernels: str | Path | None = None,
    atol: float | None = None,
    rtol: float | None = None,
) -> Record:
    policy: Record = effective_settings("compile")
    for key, value in (("backend", backend), ("mode", mode), ("objective", objective),
                       ("semantics", semantics), ("specialize", specialize)):
        if value is not None:
            if value not in CHOICES[key]:
                raise ValueError(f"{key} must be one of {CHOICES[key]}")
            policy[key] = value
    backend = policy["backend"]
    training: bool = mode == "training"
    if policy["objective"] == "training-throughput" and not training:
        raise ValueError("training-throughput requires mode='training'")
    if dynamic is None:
        dynamic = policy["dynamic"]
    if not isinstance(dynamic, bool):
        raise TypeError("dynamic must be a bool")
    if dispatch is None:
        dispatch = ("multiversion" if policy["specialize"] == "aot" else "adaptive") if dynamic else "static"
    for key, value in (("memory_budget_mb", memory_budget_mb), ("atol", atol), ("rtol", rtol)):
        if value is not None:
            policy[key] = numeric_domain("compile", key).parse(value, key)
    budget: float | None = policy["memory_budget_mb"]
    if emit_patch is not None and project_root is None:
        raise ValueError("A source patch requires --project-root with the matching checkout")
    if subject.is_decoder and (project_root is not None or emit_source is not None):
        raise ValueError("Decoder dialect carries operation shapes. Use --emit-kernels, or a full tensor program for --emit-source")
    options: Record = _source_options(subject, workload)
    planned: Record = from_ir(
        subject.document, **options, stage="optimize", constraints=target.constraints,
        backend="torch" if backend == "python" else backend, dtype=dtype or "",
        semantics=policy["semantics"], dispatch=dispatch, profile=profile,
        objective="latency" if policy["objective"] == "training-throughput" else policy["objective"],
        memory_budget=None if budget is None else round(budget * 1e6),
        inference=not training, training=training, frozen=frozen, decode_steps=decode_steps, cost_model=cost_model,
        project_root=project_root, emit_source=emit_source if project_root is not None else None, emit_patch=emit_patch,
    )
    planned.update(target.identity(subject))
    selected_dtype: str = planned["optimization"]["target"]["dtype"]
    planned["compile_contract"] = {
        "backend": backend, "dtype": selected_dtype, "mode": mode, "semantics": policy["semantics"],
        "objective": policy["objective"], "dispatch": dispatch, "specialize": policy["specialize"],
        "parity": {"status": "unmeasured", "atol": policy["atol"], "rtol": policy["rtol"]},
        "workload": workload,
    }
    if emit_source is not None and project_root is None:
        planned["package"] = _package(subject, target, Path(emit_source), str(backend), selected_dtype, workload)
    if emit_kernels is not None:
        planned["kernels"] = _kernels(subject, target, Path(emit_kernels), str(backend), selected_dtype, workload)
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
    workload: dict[str, int] = _workload(batch_size, prompt_len, context_len)
    mode = mode or policy["mode"]
    with physical(policy["gpu"] if target is None else target) as machine:
        if subject.is_decoder and not dtype:
            dtype = policy["dtype"]
        result: Record = _compile(
            subject, machine, workload, dtype=dtype, mode=str(mode), memory_budget_mb=memory_budget_mb, **options
        )
        if subject.is_decoder:
            from proofline.compiler.optimizer import optimize_module

            result["physical_plan"] = optimize_module(
                subject, gpu=machine.gpu, dtype=dtype, depth="kernel", eval_mode=mode == "inference",
                include_backward=mode == "training", memory_budget_mb=memory_budget_mb, **workload,
            )
        return result


def optimize_ir(
    model: Model,
    target: str | GPU | DeviceSelection | ConstraintIR | None = None,
    *,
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
    from proofline.compiler.optimizer import optimize_module

    subject: SemanticInput = SemanticInput.coerce(model)
    policy: Record = effective_settings("optimize")
    workload: dict[str, int] = _workload(batch_size, prompt_len, context_len)
    if mode is None:
        mode = "training" if include_backward or eval_mode is False else "inference"
    if eval_mode is None:
        eval_mode = mode == "inference"
    if mode == "inference" and (include_backward or not eval_mode):
        raise ValueError("Training and backward plans require mode='training'")
    source: Record = {
        key: options.pop(key)
        for key in ("backend", "semantics", "objective", "dynamic", "specialize", "dispatch", "profile",
                    "decode_steps", "cost_model", "frozen", "project_root", "emit_source", "emit_patch",
                    "emit_kernels", "atol", "rtol")
        if key in options
    }
    dtype = policy["dtype"] if dtype is None else dtype
    with physical(policy["gpu"] if target is None else target) as machine:
        # A failed analysis must leave source and patch destinations intact.
        result: Record = optimize_module(
            subject, gpu=machine.gpu, dtype=dtype, eval_mode=eval_mode, include_backward=include_backward,
            memory_budget_mb=memory_budget_mb, **workload, **options,
        )
        result["source_plan"] = _compile(
            subject, machine, workload, dtype=dtype, mode=mode, memory_budget_mb=memory_budget_mb, **source,
        )
        return result
