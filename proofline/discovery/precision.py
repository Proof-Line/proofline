"""
precision -- Multi-precision quantization, 2:4 structured sparsity, and mixed-precision guards.

Models:
  - FP32, TF32, BF16, FP16, FP16_ACCUM, FP8, FP8_BLOCK, MXFP8, MXFP6, INT8, W8A16,
    W4A8, W4A16, INT4, NVFP4, MXFP4 with optional 2:4 structured sparsity
  - High-precision guard: LayerNorm, RMSNorm, Softmax, BatchNorm, GroupNorm, and residual adds
    stay at >= BF16/FP32 dense so numerical stability is preserved
  - Group-quantization scale metadata overhead (2 bytes per `group_size` weight elements)
    without double-counting pre-scaled micro-formats (`fp8_block`, `mxfp8`, `mxfp6`, `nvfp4`, `mxfp4`)
  - 2:4 sparsity weight compression (0.5x weight + 2-bit/4-elem index metadata = +0.125 B/elem)
  - Lazy accuracy-bounded mixed-precision Pareto sweep (`precision_pareto_sweep`)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from proofline._native import precision as _native
from proofline.config import settings
from proofline.discovery.precision_policy import (
    Guards,
    PrecisionSpec,
    default_formats,
    guards,
    resolve_format,
)
from proofline.graph.ir import ComputeDAG
from proofline.graph.trace import (
    CompleteTrace,
    PartialTrace,
    TraceResult,
    require_complete_dag,
)
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.host.ir import SemanticInput, physical

if TYPE_CHECKING:
    import torch


def __getattr__(name: str) -> Any:
    if name == "DEFAULT_PRECISION_FORMATS":
        return default_formats()
    raise AttributeError(name)


def is_sensitive_op(name: str, kind: str) -> bool:
    """Whether the active precision policy guards this operation."""
    return guards().sensitive(name, kind)


def _lower_format(
    spec: PrecisionSpec,
    gpu: GPU,
    policy: Guards,
    base_bytes: float,
) -> tuple[float, float, float, float, float, float, float, bool]:
    key: str = spec.key
    dense: str = key if key in policy.dense_formats else ("fp16" if key == "fp16_accum" else "bf16")
    norm: str = spec.effective_norm_dtype()
    return (
        gpu.peak_flops(key, sparse_24=spec.sparse_24),
        spec.act_bytes_per_elem() / base_bytes,
        spec.weight_bytes_per_elem() / base_bytes,
        gpu.peak_flops(dense),
        dtype_bytes(dense) / base_bytes,
        gpu.peak_flops(norm),
        dtype_bytes(norm) / base_bytes,
        spec.keep_norms_high_precision,
    )


def _report(spec: PrecisionSpec, estimate: _native.Estimate) -> dict[str, Any]:
    times: dict[str, float] = {
        "compute": estimate.compute,
        "memory": estimate.memory,
        "serial": estimate.serial,
    }
    return {
        "format": spec.key,
        "label": spec.label,
        "sparse_24": spec.sparse_24,
        "group_size": spec.group_size,
        "norm_dtype": spec.effective_norm_dtype() if spec.keep_norms_high_precision else spec.key,
        "T_fwd_us": estimate.seconds * 1e6,
        "T_abs_us": estimate.floor * 1e6,
        "W_GFLOP": estimate.work / 1e9,
        "Q_MB": estimate.traffic / 1e6,
        "binding": max(times, key=times.__getitem__),
        "high_prec_ops": estimate.guarded,
        "quantized_ops": estimate.quantized,
    }


def _evaluate_formats(
    dag: ComputeDAG,
    specs: Sequence[PrecisionSpec],
    gpu: GPU,
) -> list[dict[str, Any]]:
    """Lower once; the native sweep evaluates every format against the same DAG."""
    require_complete_dag(dag)
    policy: Guards = guards()
    base_bytes: float = dtype_bytes("fp32")
    estimates: list[_native.Estimate] = _native.sweep(
        [
            (
                node.W_fwd,
                node.Q_fwd,
                node.Q_hk_fwd,
                node.tau_fwd,
                float(node.attrs.get("act_in_bytes", 0.0)) + float(node.attrs.get("out_bytes", 0.0)),
                float(node.attrs.get("param_bytes", 0.0)),
                policy.sensitive(node.name, node.kind),
                node.kind in policy.quantized_kinds,
            )
            for node in dag.nodes
        ],
        [_lower_format(spec, gpu, policy, base_bytes) for spec in specs],
        dag.input_bytes + dag.output_bytes,
        dag.param_bytes,
        gpu.BW,
        gpu.tau_graph,
    )
    return [_report(spec, result) for spec, result in zip(specs, estimates, strict=True)]


def _subject(model: Any, sample_input: Any) -> SemanticInput | None:
    if isinstance(model, (ComputeDAG, CompleteTrace, PartialTrace)):
        from proofline.host.frontends import trace_input

        if sample_input is not None:
            raise ValueError("An observed trace already contains its invocation")
        return trace_input(model)
    if isinstance(model, (SemanticInput, Path, Mapping)):
        if sample_input is not None:
            raise ValueError("Bind tensor shapes with SemanticInput(..., inputs=...) instead of live samples")
        return SemanticInput.coerce(model)
    return None


def precision_sweep(
    model: torch.nn.Module | ComputeDAG | TraceResult | SemanticInput | Path | Mapping[str, Any],
    sample_input: Any = None,
    gpu: GPU | str | ConstraintIR | None = None,
    formats: Sequence[PrecisionSpec | str] | None = None,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> list[dict[str, Any]]:
    """Sweep formats on a live model or on a linked program, with an optional physical image."""
    semantic: SemanticInput | None = _subject(model, sample_input)
    with physical(settings("analysis")["gpu"] if gpu is None else gpu) as target:
        if target.count != 1:
            raise ValueError("precision_sweep requires a single GPU")
        if semantic is None:
            from proofline.host.frontends import capture_input

            semantic = capture_input(
                cast("torch.nn.Module", model), sample_input, dtype="fp32", gpu=target.gpu
            )
        dag: ComputeDAG = semantic.dag(
            "fp32", batch_size=batch_size, prompt_len=prompt_len, context_len=context_len
        )
        results: list[dict[str, Any]] = _sweep(dag, target.gpu, formats)
        identity: dict[str, str] = target.identity(semantic)
        for row in results:
            row.update(identity)
        return results


def _sweep(
    dag: ComputeDAG, gpu: GPU, formats: Sequence[PrecisionSpec | str] | None
) -> list[dict[str, Any]]:
    from proofline.hardware.microarch import fuse_stage_dag

    specs: list[PrecisionSpec] = [
        item if isinstance(item, PrecisionSpec) else resolve_format(str(item))
        for item in (formats if formats is not None else default_formats())
    ]
    require_complete_dag(dag)
    baseline: int = next(
        (i for i, spec in enumerate(specs) if spec.key == "fp32" and not spec.sparse_24),
        len(specs),
    )
    requested: int = len(specs)
    if baseline == requested:
        specs.append(PrecisionSpec("fp32", sparse_24=False))
    results: list[dict[str, Any]] = _evaluate_formats(fuse_stage_dag(dag), specs, gpu)
    base_us: float = max(results[baseline]["T_fwd_us"], 1e-12)
    for result in results:
        result["speedup_vs_fp32"] = base_us / max(result["T_fwd_us"], 1e-12)
    return results[:requested]


def precision_pareto_sweep(
    model: torch.nn.Module | ComputeDAG | TraceResult | SemanticInput | Path | Mapping[str, Any],
    sample_input: Any = None,
    gpu: str | GPU | ConstraintIR | None = None,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    error_budgets: Sequence[float] | None = None,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    verify_end_to_end_cpu: bool | None = None,
    auto_tighten: bool | None = None,
    include_cast_boundary_cost: bool | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run an error-bounded per-layer mixed-precision Pareto sweep (lazy delegation to `accuracy_pareto`)."""
    from proofline.discovery.accuracy_pareto import solve_mixed_precision_pareto

    options: dict[str, Any] = dict(
        error_budgets=error_budgets,
        max_rel_error=max_rel_error,
        min_sqnr_db=min_sqnr_db,
        verify_end_to_end_cpu=verify_end_to_end_cpu,
        auto_tighten=auto_tighten,
        include_cast_boundary_cost=include_cast_boundary_cost,
        seed=seed,
    )
    return solve_mixed_precision_pareto(
        model, sample_input, gpu=gpu, batch_size=batch_size, prompt_len=prompt_len,
        context_len=context_len, **options
    )


def print_precision_sweep(results: Sequence[dict[str, Any]], title: str | None = None) -> None:
    """Pretty-print precision sweep table."""
    if title:
        print(title)
    print(
        "%-14s %-7s %10s %10s %9s %8s %-8s %s"
        % ("Format", "2:4", "T_fwd(us)", "T_abs(us)", "Q(MB)", "vs_FP32", "Binding", "HighPrecOps")
    )
    print("-" * 82)
    for r in results:
        print(
            "%-14s %-7s %10.2f %10.2f %9.3f %7.2fx %-8s %d (norm=%s)"
            % (
                r["label"],
                "yes" if r["sparse_24"] else "no",
                r["T_fwd_us"],
                r["T_abs_us"],
                r["Q_MB"],
                r["speedup_vs_fp32"],
                r["binding"],
                r["high_prec_ops"],
                r["norm_dtype"],
            )
        )
