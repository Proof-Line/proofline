"""Weight-shared recurrent rollout costs and parametric phase surfaces."""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    from torch import nn


from proofline.config import settings
from proofline.evidence.live import _check_cuda_idle_gate as _check_cuda_idle_gate
from proofline.evidence.live import profile_live_gap as profile_live_gap
from proofline.evidence.policy import RolloutPolicy, rollout_policy
from proofline.evidence.timeline import (
    attribute_from_profiler_trace as attribute_from_profiler_trace,
)
from proofline.graph.semantic import graph_input, read_dag, saved_graph
from proofline.graph.stage_checks import StageCapture, prepare
from proofline.graph.stages import stage_trace
from proofline.graph.trace import report_error
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.ir import SemanticInput, physical


def _scale_batch_spec(input_spec: Any, batch_size: int) -> Any:
    """Replace leading batch dimension `shape[0]` across tensor/shape specs."""
    import torch

    if torch.is_tensor(input_spec):
        if input_spec.dim() == 0:
            return input_spec
        return torch.empty(
            (int(batch_size), *input_spec.shape[1:]),
            device="meta",
            dtype=input_spec.dtype,
        )
    if (
        isinstance(input_spec, (tuple, list))
        and input_spec
        and all(
            isinstance(x, numbers.Integral) and not isinstance(x, bool)
            for x in input_spec
        )
    ):
        return (int(batch_size), *(int(d) for d in input_spec[1:]))
    if isinstance(input_spec, tuple):
        if (
            len(input_spec) == 2
            and isinstance(input_spec[0], (tuple, list))
            and isinstance(input_spec[1], dict)
        ):
            return (
                tuple(_scale_batch_spec(v, batch_size) for v in input_spec[0]),
                {k: _scale_batch_spec(v, batch_size) for k, v in input_spec[1].items()},
            )
        return tuple(_scale_batch_spec(v, batch_size) for v in input_spec)
    if isinstance(input_spec, list):
        return [_scale_batch_spec(v, batch_size) for v in input_spec]
    if isinstance(input_spec, dict):
        return {k: _scale_batch_spec(v, batch_size) for k, v in input_spec.items()}
    return input_spec


def _unroll(model: nn.Module, steps: int) -> nn.Module:
    from torch import nn

    class _UnrolledStepWrapper(nn.Module):
        """Unroll a single-step state module `steps` times, threading tensor/tuple/dict state."""

        def __init__(self, step_mod: nn.Module, steps: int) -> None:
            super().__init__()
            self.step_mod = step_mod
            self.steps = max(1, int(steps))

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            state: Any = self.step_mod(*args, **kwargs)
            for _ in range(1, self.steps):
                if isinstance(state, tuple):
                    state = self.step_mod(*state)
                elif isinstance(state, dict):
                    state = self.step_mod(**state)
                else:
                    state = self.step_mod(state)
            return state

    return _UnrolledStepWrapper(model, steps)


def _sample(
    model: Any, inputs: Any, device: GPU, dtype: Any, *, batch: int = 1, steps: int = 1
) -> dict[str, Any]:
    """Project one semantic sample, retaining partial captures and exact stage boundaries."""
    subject: SemanticInput = graph_input(model, inputs, dtype=dtype, gpu=device)
    axes: dict[str, Any] = {"batch_size": batch}
    if isinstance(model, (SemanticInput, Mapping, Path)) and isinstance(
        inputs, Mapping
    ):
        if inputs.keys() <= {"batch_size", "prompt_len", "context_len"}:
            axes.update(inputs)
        else:
            subject = subject.bind(inputs=inputs)
    return _transition(subject, device, dtype, axes, steps)


def _transition(
    subject: SemanticInput, device: GPU, dtype: Any, axes: dict[str, Any], steps: int
) -> dict[str, Any]:
    dag = read_dag(subject, dtype, **axes)
    captured: StageCapture = prepare(dag, dtype)
    if steps > 1 and not captured.trace_error:
        interface = dag.notes.get("semantic_interface")
        if interface and [item["shape"] for item in interface["inputs"]] != [
            item["shape"] for item in interface["outputs"]
        ]:
            raise ValueError(
                "A repeated semantic transition requires matching input and output shapes"
            )
        summary = captured.summary
        captured = replace(
            captured,
            trace=stage_trace(dag, captured.layout, repetitions=steps),
            summary={
                **summary,
                "max_param_reuse": summary["max_param_reuse"] * steps,
            },
        )
    report: dict[str, Any] = captured.report(captured.check(device), gpu=device)
    report["bound_batch_size"] = dag.notes.get("batch_size")
    return report


def analyze_recurrent_rollout(
    model: nn.Module | SemanticInput | Mapping[str, Any] | Path,
    input_spec_or_fn: Any = None,
    gpu: GPU | str | ConstraintIR | None = None,
    *,
    steps: int | None = None,
    initial_observation: SemanticInput | None = None,
    dtype: Any = None,
    batch_candidates: Sequence[int] | None = None,
    latency_tolerance: float | None = None,
) -> dict[str, Any]:
    """Analyze weight-shared recurrent L2 reuse, `CUDAGraph` gain, and free planning batch size `B_free`.

    If `steps` (>1) is supplied, `model` is treated as a single-step transition cell and unrolled
    `steps` times automatically; otherwise `model` is assumed to already contain the rollout loop.
    """
    with physical(gpu) as target:
        device: GPU = target.gpu
        dtype = settings("analysis")["dtype"] if dtype is None else dtype
        policy: RolloutPolicy = rollout_policy()
        batch_candidates = (
            policy.batch_candidates if batch_candidates is None else batch_candidates
        )
        latency_tolerance = (
            policy.latency_tolerance if latency_tolerance is None else latency_tolerance
        )
        prepared: SemanticInput | None = saved_graph(model)
        saved: bool = prepared is not None
        repetitions: int = max(1, int(steps or 1))
        # A Python transition can change its control path between steps.
        # Its provided state threading is captured, not guessed from one call.
        eval_model: Any = prepared if prepared is not None else model
        if not saved and repetitions > 1:
            eval_model = _unroll(eval_model, repetitions)
        reusable_batch: int | None = None
        if (
            initial_observation is not None
            and not saved
            and repetitions == 1
            and not callable(input_spec_or_fn)
        ):
            observed = initial_observation._observation
            if observed is not None:
                rows = observed.notes.get("semantic_interface", {}).get("inputs", ())
                sizes: set[int] = {
                    port["shape"][0] for port in rows if port.get("shape")
                }
                if len(sizes) == 1:
                    reusable_batch = sizes.pop()
        cands: list[int] = sorted(
            {max(1, int(b_sz)) for b_sz in batch_candidates} | {1}
        )
        curve: list[dict[str, Any]] = []
        raw_l2_by_b: dict[int, float] = {}

        for b in cands:
            rep: dict[str, Any]
            if b == reusable_batch and initial_observation is not None:
                rep = _transition(
                    initial_observation, device, dtype, {"batch_size": b}, 1
                )
            else:
                spec_b: Any = (
                    input_spec_or_fn(b)
                    if callable(input_spec_or_fn)
                    else input_spec_or_fn
                    if saved
                    else _scale_batch_spec(input_spec_or_fn, b)
                )
                rep = _sample(
                    eval_model,
                    spec_b,
                    device,
                    dtype,
                    batch=b,
                    steps=repetitions if saved else 1,
                )
            error: str | None = report_error(rep)
            if saved and error is None and rep["bound_batch_size"] not in (None, b):
                error = f"Saved cell binds batch {rep['bound_batch_size']}; specialize its input with B to evaluate batch {b}"
                rep["trace_status"] = "fixed_batch"
            t_l2_raw: float = float(rep["T_stage_l2_recurrent_us"])
            if error is None:
                raw_l2_by_b[b] = t_l2_raw
            curve.append(
                {
                    "batch_size": b,
                    "ok": error is None,
                    "error": error,
                    "trace_status": rep["trace_status"],
                    "trace_assumptions": rep["trace_assumptions"],
                    "runtime_caveats": rep["runtime_caveats"],
                    "T_eager_us": round(float(rep["T_eager_us"]), 3),
                    "T_stage_hbm_us": round(float(rep["T_stage_fwd_us"]), 3),
                    "T_cudagraph_l2_us": round(t_l2_raw, 3),
                    "W_GFLOP": round(float(rep["W_GFLOP"]), 4),
                    "Q_fused_MB": round(float(rep["Q_fused_MB"]), 3),
                    "l2_recurrent_resident": bool(rep["l2_recurrent_resident"]),
                    "binding": rep["binding"],
                    "observed_param_reuse_stages": int(rep["max_param_reuse_steps"]),
                    "max_param_reuse_steps": int(steps)
                    if (steps is not None and int(steps) > 1)
                    else int(rep["max_param_reuse_steps"]),
                    "repeated_param_MB": round(float(rep["repeated_param_MB"]), 3),
                    "host_sync_ops": rep["host_sync_ops"],
                    "dynamic_ops_used": rep.get("dynamic_ops_used", {}),
                }
            )

        b1: dict[str, Any] = curve[0]
        b1_ok: bool = bool(b1["ok"])
        # A successfully traced larger batch cannot be compared to the prefix of
        # a failed batch-1 trace. Keep the curve for diagnosis and omit that decision.
        free_batch: int | None = None
        speedup: float | None = None
        if b1_ok:
            baseline: float = max(raw_l2_by_b[1], 1e-9)
            allowed: float = latency_tolerance * baseline
            free_batch = max(
                (b for b, elapsed in raw_l2_by_b.items() if elapsed <= allowed),
                default=1,
            )
            speedup = round(float(b1["T_eager_us"]) / baseline, 2)

        cudagraph_compatible: bool | None = (
            (len(b1["host_sync_ops"]) == 0 and len(b1["dynamic_ops_used"]) == 0)
            if b1_ok
            else None
        )
        return {
            "ok": b1_ok,
            "error": b1["error"],
            "model": eval_model.name if saved else model.__class__.__name__,
            **target.identity(eval_model if saved else None),
            "device": device.name,
            "dtype": str(dtype),
            "explicit_rollout_steps": int(steps) if steps is not None else None,
            "max_param_reuse_steps": b1["max_param_reuse_steps"],
            "observed_param_reuse_stages": b1["observed_param_reuse_stages"],
            "l2_recurrent_resident_b1": b1["l2_recurrent_resident"],
            "repeated_param_saved_MB_b1": b1["repeated_param_MB"],
            "cudagraph_compatible": cudagraph_compatible,
            "cudagraph_blockers": {**b1["host_sync_ops"], **b1["dynamic_ops_used"]},
            "T_eager_b1_us": b1["T_eager_us"] if b1_ok else None,
            "T_cudagraph_l2_b1_us": b1["T_cudagraph_l2_us"] if b1_ok else None,
            "cudagraph_speedup_vs_eager_x": speedup,
            "free_planning_batch_size": free_batch,
            "latency_tolerance_ratio": latency_tolerance,
            "batch_curve": curve,
        }


def sweep_2d_phase_surface(
    model: nn.Module | SemanticInput | Mapping[str, Any] | Path,
    input_builder: Callable[[Any, Any], Any],
    *,
    x_name: str,
    x_vals: Sequence[Any],
    y_name: str,
    y_vals: Sequence[Any],
    gpu: GPU | str | ConstraintIR | None = None,
    dtype: Any = None,
) -> dict[str, Any]:
    """Sweep a 2D parameter grid (e.g. `n_points` x `n_edges` or `steps_T` x `batch_B`) on zero GPUs."""
    with physical(gpu) as target:
        device: GPU = target.gpu
        dtype = settings("analysis")["dtype"] if dtype is None else dtype
        prepared: SemanticInput | None = saved_graph(model)
        saved: bool = prepared is not None
        eval_model: Any = prepared if prepared is not None else model
        grid_rows: list[dict[str, Any]] = []
        transitions: list[str] = []

        prev_binding_by_y: dict[Any, tuple[Any, str]] = {}
        for xv in x_vals:
            row_prev_b: tuple[Any, str] | None = None
            for yv in y_vals:
                try:
                    spec = input_builder(xv, yv)
                    rep = _sample(eval_model, spec, device, dtype)
                    ok = bool(rep.get("ok", True))
                    err = rep.get("error")
                except Exception as exc:
                    rep = None
                    ok = False
                    err = repr(exc)[:240]

                if not ok or rep is None:
                    grid_rows.append(
                        {
                            x_name: xv,
                            y_name: yv,
                            "ok": False,
                            "error": err,
                            "binding": "error",
                        }
                    )
                    continue

                bnd = str(rep["binding"])
                if row_prev_b is not None and bnd != row_prev_b[1]:
                    transitions.append(
                        f"{x_name}={xv}: {row_prev_b[1]} -> {bnd} ({y_name}: {row_prev_b[0]} -> {yv})"
                    )
                row_prev_b = (yv, bnd)
                if yv in prev_binding_by_y and prev_binding_by_y[yv][1] != bnd:
                    prev_x, prev_b = prev_binding_by_y[yv]
                    transitions.append(
                        f"{y_name}={yv}: {prev_b} -> {bnd} ({x_name}: {prev_x} -> {xv})"
                    )
                prev_binding_by_y[yv] = (xv, bnd)
                grid_rows.append(
                    {
                        x_name: xv,
                        y_name: yv,
                        "ok": True,
                        "error": None,
                        "T_stage_fwd_us": round(float(rep["T_stage_fwd_us"]), 3),
                        "T_stage_l2_recurrent_us": round(
                            float(rep["T_stage_l2_recurrent_us"]), 3
                        ),
                        "W_GFLOP": round(float(rep["W_GFLOP"]), 4),
                        "Q_fused_MB": round(float(rep["Q_fused_MB"]), 3),
                        "arithmetic_intensity": round(
                            float(rep["arithmetic_intensity"]), 2
                        ),
                        "binding": bnd,
                    }
                )

        return {
            "model": eval_model.name if saved else model.__class__.__name__,
            **target.identity(eval_model if saved else None),
            "device": device.name,
            "x_name": x_name,
            "y_name": y_name,
            "grid": grid_rows,
            "regime_transitions": transitions,
        }
