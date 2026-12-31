"""
advisor -- Ranked Computation-Graph Bottleneck & Rewrite Waterfall Advisor.

Bridges the gap between "knowing the idealized roofline lower bound" and "knowing exactly how to
change the computation graph to approach it", for both PyTorch `nn.Module` graphs and
quantized `.gguf` LLM / Hybrid SSM+GQA / Speculative-Decoding graphs.

Detects, quantifies (`saved_us` / `saved_ms`), and ranks concrete graph transformations:
  1. Horizontal sibling projection fusion (`Q+K+V`, `gate+up`, `SSM gate+alpha+beta`),
     explicitly flagging mixed-quantization format blockers (e.g. `Q5_K` vs `IQ4_XS`).
  2. Skinny-matrix SM wave starvation (`CTAs < N_SM`) & Split-K / horizontal packing fixes.
  3. Unfused pointwise / normalization / gating epilogue chains (`Q_unfused - Q_fused`).
  4. Unfused manual `O(N^2)` attention vs online-softmax FlashAttention.
  5. Algebraic zero/identity/CSE redundancies and suboptimal matrix-chain parenthesizations.
  6. Speculative decoding batch-M (`1 + K_spec`) lookup-quant (`IQ4_XS`) kernel dispatch
     penalties (`MMVQ` vs `MMQ` M-tile padding) and optimal draft-length / confidence-threshold sweeps.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn

    from proofline.hardware.constraints import ConstraintIR

from proofline._native import advice as native
from proofline._native import analysis, graph
from proofline.compiler.advice.backward import advise_backward
from proofline.compiler.advice.gguf import advise_gguf_graph as advise_gguf_graph
from proofline.compiler.advice.graph import Gradient, GraphAdvice
from proofline.compiler.advice.prescriptions import (
    GraphPrescription as GraphPrescription,
)
from proofline.compiler.canonical_passes import canonicalize_dag
from proofline.compiler.plans.policy import Pipeline, current_policy
from proofline.config import settings
from proofline.graph.bounds import compile_dag
from proofline.graph.ir import ComputeDAG
from proofline.graph.phase import Phase
from proofline.graph.stage_checks import check_dag, prepare
from proofline.graph.stages import default_gpu
from proofline.graph.trace import require_complete_dag
from proofline.hardware.devices import GPU, GPU_PRESETS, parse_device_spec
from proofline.hardware.formats import _dtype_key
from proofline.host.ir import SemanticInput, physical


def _advice_graph(
    model: nn.Module | SemanticInput | ComputeDAG,
    example_input: Any,
    device: GPU,
    dtype: Any,
    *,
    include_backward: bool = False,
    eval_mode: bool = True,
) -> ComputeDAG:
    """Bind the model once; forward, canonical and adjoint plans share the same path."""
    from proofline.graph.semantic import graph_input, read_dag

    if isinstance(model, ComputeDAG):
        return model
    subject: SemanticInput = graph_input(
        model,
        example_input,
        dtype=dtype,
        gpu=device,
        eval_mode=eval_mode,
        input_requires_grad=include_backward,
        enable_grad=True if include_backward else None,
    )
    return read_dag(subject, dtype)


def advise_torch_graph(
    model: nn.Module | SemanticInput | ComputeDAG,
    example_input: Any = None,
    gpu: GPU | str | ConstraintIR | None = None,
    *,
    dtype: Any = None,
    eager_dispatch: bool = True,
    include_backward: bool = False,
    eval_mode: bool = False,
    memory_budget_mb: float | None = None,
) -> dict[str, Any]:
    """Analyze a PyTorch `nn.Module` and return a ranked waterfall of concrete graph rewrites."""
    if not isinstance(include_backward, bool):
        raise ValueError(f"include_backward must be a bool, got {include_backward!r}")
    if not isinstance(eval_mode, bool):
        raise ValueError(f"eval_mode must be a bool, got {eval_mode!r}")
    if memory_budget_mb is not None and (
        isinstance(memory_budget_mb, bool)
        or not isinstance(memory_budget_mb, (int, float))
        or not math.isfinite(float(memory_budget_mb))
        or float(memory_budget_mb) <= 0.0
    ):
        raise ValueError(
            f"memory_budget_mb must be a finite number > 0 or None, got {memory_budget_mb!r}"
        )
    with physical(gpu) as target:
        dtype = settings("analysis")["dtype"] if dtype is None else dtype
        dag: ComputeDAG = _advice_graph(
            model,
            example_input,
            target.gpu,
            dtype,
            include_backward=include_backward,
            eval_mode=eval_mode,
        )
        require_complete_dag(dag)
        checked: analysis.TraceCheck = prepare(dag, dtype).check(target.gpu)
        return advise_checked(
            dag,
            checked,
            target.gpu,
            dtype,
            eager_dispatch=eager_dispatch,
            include_backward=include_backward,
            eval_mode=eval_mode,
            memory_budget_mb=memory_budget_mb,
        )


def advise_checked(
    raw_dag: ComputeDAG,
    checked: analysis.TraceCheck,
    device: GPU,
    dtype: Any,
    *,
    eager_dispatch: bool = True,
    include_backward: bool = False,
    eval_mode: bool = False,
    memory_budget_mb: float | None = None,
) -> dict[str, Any]:
    """Reuse the actual traced path for metering, microarchitecture and raw-DAG advice."""
    from proofline.scheduling.defaults import INHERIT, ScheduleDefaults
    from proofline.scheduling.gemm_domain import prepare_gemm_planner
    from proofline.scheduling.layout_analyzer import analyze_dag_layouts

    canon_dag: ComputeDAG = canonicalize_dag(raw_dag, device, eval_mode=eval_mode)
    canon_stats: dict[str, Any] = canon_dag.notes.get("canonical_stats", {})
    canonical: graph.Estimate = compile_dag(canon_dag).estimate(device, phase="forward")
    layout: dict[str, Any] = analyze_dag_layouts(raw_dag, device)
    pipeline: Pipeline = current_policy()
    summary: dict[str, Any] = raw_dag.notes["stage_summary"]
    gradients: list[Gradient] = []
    backward_summary: dict[str, Any] | None = None
    joint_headroom_us: float = 0.0
    if include_backward:
        backward_summary, joint_headroom_us = advise_backward(
            raw_dag,
            device,
            dtype,
            eval_mode,
            memory_budget_mb,
            canon_stats,
            device.BW,
            gradients,
        )

    # The host projects facts and attaches the existing typed GEMM planner.
    # Candidate membership, per-shape search and joint ranking stay native.
    study: native.Study = native.Study(raw_dag, checked, canonical, canon_stats, layout)
    controls: native.Policy = native.Policy(
        pipeline, ScheduleDefaults().count("max_regs", INHERIT, "max_regs_per_thread")
    )
    plan: native.Advice = study.recommend(
        device.resource_profile(),
        _dtype_key(dtype),
        controls,
        planner=prepare_gemm_planner(device, dtype) if study.has_gemm else None,
        eager=eager_dispatch,
        backward=[item[2] for item in gradients],
        joint=joint_headroom_us,
    )
    presentation: GraphAdvice = GraphAdvice(
        plan,
        checked,
        summary,
        {n.id: n for n in raw_dag.nodes},
        canon_stats,
        layout,
        device,
        pipeline,
        gradients,
    )
    out_report: dict[str, Any] = {
        "model": raw_dag.name,
        "device": device.name,
        "dtype": str(dtype),
        "T_current_us": round(plan.current_us, 3),
        "T_stage_fused_us": round(checked.estimate.forward * 1e6, 3),
        "T_canonical_stage_us": round(canonical.stages * 1e6, 3),
        "T_abs_floor_us": round(canonical.floor * 1e6, 3),
        "optimizable_headroom_us": round(plan.headroom_us, 3),
        "potential_speedup_x": round(plan.speedup, 3),
        "prescriptions": presentation.prescriptions(),
    }
    if backward_summary is not None:
        backward_summary["waterfall_headroom_denom_us"] = round(plan.denominator_us, 3)
        out_report["include_backward"] = True
        out_report["backward_summary"] = backward_summary
    return out_report


def print_graph_advice(report: dict[str, Any]) -> None:
    """Pretty-print ranked computation-graph optimization waterfall."""
    if "roofline_floor_ms" in report:
        print(
            f"\n[Graph Optimization Waterfall] {report['model']} ({report['architecture']}) on {report['device']}\n"
            f"  Reference ({report.get('reference_source', 'unverified')})={report['reference_current_ms']:.2f} ms | "
            f"Roofline Floor={report['roofline_floor_ms']:.2f} ms | "
            f"Headroom={report['optimizable_headroom_ms']:.2f} ms"
        )
    else:
        print(
            f"\n[Graph Optimization Waterfall] {report['model']} ({report['dtype']}) on {report['device']}\n"
            f"  Current={report['T_current_us']:.2f} us -> Canonical Stage Floor={report['T_canonical_stage_us']:.2f} us "
            f"({report['potential_speedup_x']:.2f}x potential, Abs Floor={report['T_abs_floor_us']:.2f} us)"
        )
    print("-" * 100)
    for p in report["prescriptions"]:
        loss_tag = "lossless" if p["lossless"] else "approx"
        print(
            f"  #{p['rank']} [{p['category']}] (-{p['saved_us']:.1f} us, {p['share_of_headroom_pct']:.1f}%, {loss_tag})\n"
            f"     Target : {p['target']}\n"
            f"     Action : {p['action']}"
        )
    bs = report.get("backward_summary")
    if isinstance(bs, dict):
        st_lbl = f" [{bs.get('status', 'ok').upper()}]" if bs.get("infeasible") else ""
        print("-" * 100)
        print(
            f"[Backward Summary]{st_lbl} kernels={bs.get('n_bwd_kernels', 0)} "
            f"({bs.get('n_bwd_dx_kernels', 0)} dX, {bs.get('n_bwd_dw_kernels', 0)} dW) | "
            f"Saved acts: {bs.get('saved_activations_store_all_mb', 0.0):.3f} -> "
            f"{bs.get('saved_activations_recompute_cheap_mb', 0.0):.3f} MB "
            f"(saved {bs.get('activation_memory_saved_mb', 0.0):.3f} MB, "
            f"remat {bs.get('recompute_extra_gflop', 0.0):.4f} GFLOP)\n"
            f"  dW share={bs.get('dw_work_share', 0.0) * 100:.1f}% | "
            f"Bwd serial={bs.get('t_bwd_fused_serial_us', 0.0):.2f} us -> "
            f"overlapped={bs.get('t_bwd_fused_overlapped_us', 0.0):.2f} us"
        )


def _resolve_gpu_arg(gpu: GPU | str | None) -> GPU:
    if isinstance(gpu, GPU):
        return gpu
    if gpu is not None and gpu.strip().lower() != "auto":
        try:
            device, count = parse_device_spec(gpu)
        except (KeyError, FileNotFoundError) as exc:
            raise ValueError(f"Unknown GPU preset or profile path: {gpu!r}") from exc
        if count != 1:
            raise ValueError("advisor requires a single device")
        return device

    backend: str = ""
    name: str = ""
    try:
        import torch

        if torch.cuda.is_available():
            backend = "cuda"
            name = torch.cuda.get_device_name(0).lower()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            from proofline.hardware.measure_machine import _detect_apple_silicon_chip

            backend = "mps"
            name = _detect_apple_silicon_chip().lower()
    except (RuntimeError, OSError, AssertionError):
        # Auto-detection is optional on hosts without working runtime drivers.
        backend = ""
    for pattern, preset in current_policy().detect.get(backend, ()):
        if pattern.startswith("="):
            from proofline.experiments.measurement.device import _gpu_devices_match

            if _gpu_devices_match(pattern[1:], name):
                return GPU_PRESETS[preset]
        elif pattern == "*" or all(token in name for token in pattern.lower().split()):
            return GPU_PRESETS[preset]
    return default_gpu()


def diagnose(
    model: nn.Module | SemanticInput | ComputeDAG,
    example_input: Any = None,
    gpu: GPU | str | ConstraintIR | None = "auto",
    *,
    dtype: Any = None,
    phase: str = "fwd",
    quiet: bool = False,
) -> dict[str, Any]:
    """One-call zero-GPU diagnosis combining roofline bounds, 5-wall microarch check, and top graph advice."""
    selected: GPU | ConstraintIR = (
        _resolve_gpu_arg(gpu) if gpu is None or isinstance(gpu, (GPU, str)) else gpu
    )
    with physical(selected) as target:
        dtype = settings("analysis")["dtype"] if dtype is None else dtype
        dag: ComputeDAG = _advice_graph(model, example_input, target.gpu, dtype)
        return _diagnose(dag, target.gpu, dtype, phase, quiet)


def _diagnose(
    raw_dag: ComputeDAG,
    device: GPU,
    dtype: Any,
    phase: str,
    quiet: bool,
) -> dict[str, Any]:
    from proofline.hardware.microarch import evaluate_microarch_dag

    checked, m_rep = check_dag(raw_dag, device, dtype=dtype)
    if not checked.complete:
        out_err = {
            "ok": False,
            "error": m_rep["error"],
            "device": device.name,
            "roofline": m_rep,
        }
        if not quiet:
            print(f"[Proofline Diagnose] FAILED on {raw_dag.name}: {m_rep['error']}")
        return out_err

    u_phase: str = Phase.parse(phase).value
    u_rep = evaluate_microarch_dag(raw_dag, device, dtype=str(dtype), phase=u_phase)
    adv_rep: dict[str, Any] = advise_checked(
        raw_dag,
        checked,
        device,
        dtype,
        eval_mode=True,
    )

    summary = {
        "ok": True,
        "model": raw_dag.name,
        "device": device.name,
        "dtype": m_rep["dtype"],
        "T_stage_fwd_us": round(float(m_rep["T_stage_fwd_us"]), 3),
        "T_stage_train_us": round(float(m_rep["T_stage_train_us"]), 3),
        "T_eager_us": round(float(m_rep["T_eager_us"]), 3),
        "T_microarch_floor_us": round(float(u_rep["T_microarch_floor_us"]), 3),
        "binding": m_rep["binding"],
        "dominant_wall": u_rep["dominant_wall"],
        "wave_efficiency": round(float(u_rep["wave_efficiency"]), 4),
        "fits_in_vram": bool(u_rep["fits_in_vram"]),
        "required_mem_GiB": round(float(u_rep["required_mem_gb"]), 3),
        "usable_vram_GiB": round(float(u_rep["usable_vram_gb"]), 3),
        "top_prescriptions": adv_rep["prescriptions"][:5],
        "roofline": m_rep,
        "microarch": u_rep,
        "advice": adv_rep,
    }
    if not quiet:
        print(
            f"[Proofline Diagnose] {summary['model']} on {device.name} ({summary['dtype']})\n"
            f"  Roofline : T_fwd={summary['T_stage_fwd_us']:.2f} us | T_train={summary['T_stage_train_us']:.2f} us | "
            f"T_eager={summary['T_eager_us']:.2f} us | binding={summary['binding']}\n"
            f"  Microarch: T_uArch={summary['T_microarch_floor_us']:.2f} us | wall={summary['dominant_wall']} | "
            f"WaveEff={summary['wave_efficiency'] * 100:.1f}% | VRAM={summary['required_mem_GiB']:.3f}/{summary['usable_vram_GiB']:.2f} GiB "
            f"({'fit' if summary['fits_in_vram'] else 'OVERFLOW'})"
        )
        for p in summary["top_prescriptions"][:3]:
            print(f"  #{p['rank']} [{p['category']}] (-{p['saved_us']:.1f} us): {p['action']}")
    return summary
