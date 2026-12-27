"""
canonical -- Implementation-Invariant Optimal ComputeDAG Builder & FX Graph Optimizer.

Maps differently implemented but mathematically equivalent PyTorch models
(e.g. naive unfused Python loops with zero-initialized accumulators, redundant
in-loop subexpressions, split Q/K/V projections, or suboptimal `(X @ W1) @ W2`
parenthesization vs. hand-fused persistent kernels, hoisted invariants, merged
GEMMs, and optimal `X @ (W1 @ W2)` association) onto a single canonical
minimum-bound ComputeDAG `G*`:

  1. Symbolic Zero / One / Algebraic Identity Elimination (`0 + x -> x`, `0 * x -> 0`,
     `1 * x -> x`, `x - x -> 0`, `Linear/Conv(0, W) -> 0` or bias broadcast).
  2. View-Chain Canonicalization & Structural Hash-Consing CSE / LICM
     (collapses duplicate expressions across loop iterations even through fresh tensor views).
  3. Dead-Code Elimination (prunes ops unreachable from model outputs).
  4. Associative MatMul Tree Flattening + Optimal Matrix-Chain DP (`(AB)C <-> A(BC)`).
  5. Horizontal Shared-Input Linear / 1x1-Conv Sibling Fusion (`[X@W1, X@W2] -> X@[W1|W2]`).
  6. Pointwise/Residual Stage Fusion + Persistent-Kernel Invariant Model Lower Bound.

Also provides `optimize_fx_module(model, example_input)` to emit an executable,
numerically equivalent `torch.fx.GraphModule` realizing these graph optimizations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from proofline.compiler.canonical_passes import (
    canonicalize_dag,
    evaluate_canonical_bounds,
)
from proofline.config import settings
from proofline.graph.bounds import evaluate_dag_bounds
from proofline.graph.ir import ComputeDAG
from proofline.graph.phase import Phase
from proofline.graph.stage_checks import check_dag
from proofline.graph.trace import describe_trace, require_complete_dag
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.hardware.formats import _dtype_key
from proofline.host.frontends import capture_input, trace_input
from proofline.host.ir import SemanticInput, physical

__all__ = [
    "canonical_report",
    "canonicalize_dag",
    "evaluate_canonical_bounds",
    "optimize_fx_module",
    "trace_canonical_dag",
]

if TYPE_CHECKING:
    from torch import nn

    from proofline.compiler.fx_rewrites import optimize_fx_module
    from proofline.graph.custom_ops import CustomModuleSpec, CustomOpSpec


def __getattr__(name: str) -> Any:
    if name == "optimize_fx_module":
        from proofline.compiler.fx_rewrites import optimize_fx_module

        return optimize_fx_module
    raise AttributeError(name)


def _observe(
    model: nn.Module | SemanticInput | ComputeDAG,
    inputs: Any,
    dtype: Any,
    gpu: GPU,
    *,
    input_requires_grad: bool,
    eval_mode: bool,
    custom_ops: Any,
    custom_modules: Any,
    decompose_refs: bool,
) -> ComputeDAG:
    if isinstance(model, ComputeDAG):
        model = trace_input(model)
    if dtype is None and isinstance(model, SemanticInput):
        observed: ComputeDAG | None = model._observation
        if observed is not None:
            dtype = observed.notes.get("dtype_key") or observed.dtype
    dtype = dtype or settings("pipeline")["canonical_dtype"]
    if not isinstance(model, SemanticInput):
        model = capture_input(
            model,
            inputs,
            dtype=dtype,
            gpu=gpu,
            input_requires_grad=input_requires_grad,
            eval_mode=eval_mode,
            custom_ops=custom_ops,
            custom_modules=custom_modules,
            decompose_refs=decompose_refs,
        )
    from proofline.graph.semantic import read_dag

    return read_dag(
        model,
        _dtype_key(dtype),
        training=not eval_mode,
        input_requires_grad=input_requires_grad,
    )


def trace_canonical_dag(
    model: nn.Module | SemanticInput | ComputeDAG,
    example_input: Any = None,
    dtype: Any = None,
    gpu: GPU | ConstraintIR | str | None = None,
    input_requires_grad: bool = False,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec]
    | Sequence[CustomModuleSpec]
    | None = None,
    decompose_refs: bool = True,
    eval_mode: bool = True,
    *,
    rewrite_policy: str | None = None,
) -> tuple[ComputeDAG, dict[str, Any]]:
    """Trace an `nn.Module` and canonicalize it into its implementation-invariant optimal ComputeDAG `G*`."""
    with physical(gpu, num_gpus=1) as bound:
        raw: ComputeDAG = _observe(
            model,
            example_input,
            dtype,
            bound.gpu,
            input_requires_grad=input_requires_grad,
            eval_mode=eval_mode,
            custom_ops=custom_ops,
            custom_modules=custom_modules,
            decompose_refs=decompose_refs,
        )
        if raw.notes.get("trace_error"):
            return deepcopy(raw), {}
        canon: ComputeDAG = canonicalize_dag(
            raw,
            bound.gpu,
            rewrite_policy=rewrite_policy,
            eval_mode=eval_mode,
            decompose_refs=decompose_refs,
        )
        return canon, canon.notes["canonical_stats"]


def canonical_report(
    model: nn.Module | SemanticInput | ComputeDAG,
    input_shape: Any = None,
    gpu: GPU | ConstraintIR | str | None = None,
    dtype: Any = None,
    phase: str = "forward",
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec]
    | Sequence[CustomModuleSpec]
    | None = None,
    *,
    rewrite_policy: str | None = None,
) -> dict[str, Any]:
    """Compare a model's raw traced bounds against its optimal canonical ComputeDAG `G*`."""
    with physical(gpu, num_gpus=1) as bound:
        phase_id: Phase = Phase.parse(phase)
        is_fwd: bool = phase_id is Phase.FORWARD
        raw_dag: ComputeDAG = _observe(
            model,
            input_shape,
            dtype,
            bound.gpu,
            input_requires_grad=not is_fwd,
            eval_mode=True,
            custom_ops=custom_ops,
            custom_modules=custom_modules,
            decompose_refs=True,
        )
        require_complete_dag(raw_dag)
        raw: dict[str, Any] = check_dag(raw_dag, bound.gpu, dtype)[1]
        g_star: ComputeDAG = canonicalize_dag(
            raw_dag,
            bound.gpu,
            rewrite_policy=rewrite_policy,
            eval_mode=True,
        )
        canon_ev: dict[str, Any] = evaluate_canonical_bounds(
            g_star, bound.gpu, phase=phase
        )
        if is_fwd:
            w_raw_cmp = float(raw["W_GFLOP"])
            t_raw_stage_cmp = float(raw["T_stage_fwd_us"])
            t_raw_eager_cmp = float(raw["T_eager_us"])
        else:
            raw_dag_ev = evaluate_dag_bounds(raw_dag, bound.gpu, phase=phase_id)
            w_raw_cmp = float(raw_dag_ev["W_tot_GFLOP"])
            t_raw_stage_cmp = float(raw_dag_ev["T_stage_floor_us"])
            t_raw_eager_cmp = float(raw_dag_ev["T_eager_us"])

    return {
        **canon_ev,
        **describe_trace(g_star),
        "trace_error": g_star.notes.get("trace_error"),
        "W_raw_GFLOP": w_raw_cmp,
        "W_raw_fwd_GFLOP": raw["W_GFLOP"],
        "W_eliminated_GFLOP": max(0.0, w_raw_cmp - canon_ev["W_canonical_GFLOP"]),
        "Q_raw_fused_MB": raw["Q_fused_MB"],
        "T_raw_stage_fwd_us": raw["T_stage_fwd_us"],
        "T_raw_stage_phase_us": t_raw_stage_cmp,
        "T_raw_eager_us": t_raw_eager_cmp,
        "raw_stages": raw["n_stages"],
        "raw_kernels": raw["n_kernels"],
        "stage_speedup_to_optimal_x": t_raw_stage_cmp
        / max(canon_ev["T_canonical_stage_us"], 1e-12),
        "eager_speedup_to_abs_x": t_raw_eager_cmp
        / max(canon_ev["T_canonical_abs_us"], 1e-12),
    }
