"""Live eager/replay profiling and CUDA idle selection policy."""

from __future__ import annotations

import copy
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch import nn

from proofline._native import attribution
from proofline.config import settings
from proofline.evidence.policy import LivePolicy, live_policy
from proofline.evidence.semantic import live_input, tensor_prediction
from proofline.experiments.semantic import RuntimeCall, materialize
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.ir import BoundTarget, SemanticInput, physical


def _check_cuda_idle_gate(device_index: int = 0) -> tuple[bool, str]:
    policy: LivePolicy = live_policy()
    try:
        out: str = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(max(0, int(device_index))),
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=policy.query_timeout_s,
        ).strip()
        first_line: str = out.splitlines()[0]
        util_s: str
        mem_s: str
        util_s, mem_s = [x.strip() for x in first_line.split(",")[:2]]
        util: int = int(util_s)
        used_mib: int = int(mem_s)
        if util > policy.idle_gpu_percent or used_mib > policy.idle_memory_mib:
            return (
                False,
                f"CUDA:{device_index} idle gate blocked measurement: util={util}%, used_memory={used_mib} MiB",
            )
        return True, f"CUDA:{device_index} idle OK (util={util}%, used={used_mib} MiB)"
    except Exception as exc:
        return True, f"nvidia-smi check skipped ({exc})"


def _clone_meta_to_live(val: Any, dev: torch.device, tdt: torch.dtype) -> Any:
    import torch

    if torch.is_tensor(val):
        if val.device.type == "meta":
            if val.is_floating_point():
                return torch.randn(tuple(val.shape), device=dev, dtype=tdt)
            if val.dtype == torch.bool:
                return torch.zeros(tuple(val.shape), device=dev, dtype=torch.bool)
            return torch.zeros(tuple(val.shape), device=dev, dtype=val.dtype)
        dt_use: torch.dtype = tdt if val.is_floating_point() else val.dtype
        return val.detach().to(device=dev, dtype=dt_use).clone()
    if isinstance(val, tuple):
        return tuple(_clone_meta_to_live(v, dev, tdt) for v in val)
    if isinstance(val, list):
        return [_clone_meta_to_live(v, dev, tdt) for v in val]
    if isinstance(val, dict):
        return {k: _clone_meta_to_live(v, dev, tdt) for k, v in val.items()}
    return val


def profile_live_gap(
    model: nn.Module | SemanticInput | Path | Mapping[str, Any],
    example_input: Any = None,
    gpu: GPU | ConstraintIR | str | None = None,
    *,
    dtype: Any = None,
    backend: str | None = None,
    allow_shared_gpu: bool = False,
    iters: int | None = None,
    semantic: SemanticInput | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    project_root: str | Path | None = None,
    factory: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Profile real calls, optionally materialized from a bound semantic image."""
    with physical(gpu) as target:
        precision: Any = settings("analysis")["dtype"] if dtype is None else dtype
        axes: dict[str, Any] = {
            "batch_size": batch_size,
            "prompt_len": prompt_len,
            "context_len": context_len,
        }
        call: RuntimeCall
        if isinstance(model, (SemanticInput, Mapping, Path)):
            if semantic is not None:
                raise ValueError("Supply the semantic image once")
            subject: SemanticInput = SemanticInput.coerce(model)
            if isinstance(example_input, Mapping):
                subject = subject.bind(inputs=example_input)
            elif example_input is not None and not isinstance(example_input, str):
                subject = subject.bind(inputs=[",".join(map(str, example_input))])
            call = materialize(
                subject,
                project_root=project_root,
                factory=factory,
                input_spec=example_input if isinstance(example_input, str) else None,
                dtype=str(precision),
                seed=seed,
                **axes,
            )
        else:
            call = RuntimeCall.live(
                model, example_input, type(model).__qualname__, subject=semantic
            )
        return _profile(call, target, axes, precision, backend, allow_shared_gpu, iters)


def _profile(
    call: RuntimeCall,
    target: BoundTarget,
    axes: dict[str, Any],
    dtype: Any,
    backend: str | None,
    allow_shared_gpu: bool,
    iters: int | None,
) -> dict[str, Any]:
    import torch
    from torch import nn

    from proofline.graph.custom_ops import materialize_meta_inputs
    from proofline.graph.meter import _parse_dtype

    dev_str: str = backend or (
        "cuda"
        if torch.cuda.is_available()
        else (
            "mps"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )
    )
    dev_obj: torch.device = torch.device(dev_str)
    dev_idx: int = int(dev_obj.index) if dev_obj.index is not None else 0
    device: GPU = target.gpu
    policy: LivePolicy = live_policy()
    iters = policy.iterations if iters is None else iters

    if dev_obj.type == "cuda" and not allow_shared_gpu:
        ok: bool
        msg: str
        ok, msg = _check_cuda_idle_gate(dev_idx)
        if not ok:
            return {"ok": False, "reason": msg}

    model, example_input = call.model, call.inputs
    if not isinstance(model, nn.Module):
        raise TypeError("Live profiling requires a module with materialized weights")
    subject: SemanticInput = call.subject or live_input(
        model, example_input, target, dtype
    )
    prediction = tensor_prediction(subject, target, dtype=dtype, canonical=True, **axes)
    t_stage_l2_us, t_canon_raw_us = prediction.floors()

    tdt: torch.dtype = _parse_dtype(dtype)

    m_run: nn.Module = copy.deepcopy(model).eval().to(device=dev_obj, dtype=tdt)
    pos_meta: tuple[Any, ...]
    kw_meta: dict[str, Any]
    pos_meta, kw_meta = materialize_meta_inputs(example_input, tdt)
    pos_live: tuple[Any, ...] = _clone_meta_to_live(pos_meta, dev_obj, tdt)
    kw_live: dict[str, Any] = _clone_meta_to_live(kw_meta, dev_obj, tdt)

    def call_fn() -> Any:
        return m_run(*pos_live, **kw_live)

    def _sync() -> None:
        if dev_obj.type == "cuda":
            torch.cuda.synchronize(dev_obj)
        elif dev_obj.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(policy.warmup):
            _ = call_fn()
        _sync()
        t0: float = time.perf_counter()
        for _ in range(iters):
            _ = call_fn()
        _sync()
        t_eager_us: float = ((time.perf_counter() - t0) / max(1, iters)) * 1e6

        t_graph_us: float | None = None
        cudagraph_ok: bool = False
        cudagraph_err: str | None = None
        if dev_obj.type == "cuda":
            try:
                pos_g: tuple[Any, ...] = _clone_meta_to_live(pos_meta, dev_obj, tdt)
                kw_g: dict[str, Any] = _clone_meta_to_live(kw_meta, dev_obj, tdt)
                m_g: nn.Module = (
                    copy.deepcopy(model).eval().to(device=dev_obj, dtype=tdt)
                )
                with torch.cuda.device(dev_obj):
                    cap_stream: torch.cuda.Stream = torch.cuda.Stream(device=dev_obj)
                    cap_stream.wait_stream(torch.cuda.current_stream(dev_obj))
                    with torch.cuda.stream(cap_stream):
                        for _ in range(policy.warmup):
                            _ = m_g(*pos_g, **kw_g)
                    torch.cuda.current_stream(dev_obj).wait_stream(cap_stream)
                    _sync()
                    g: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
                    try:
                        ctx: torch.cuda.graph = torch.cuda.graph(
                            g, stream=cap_stream, capture_error_mode="thread_local"
                        )
                    except TypeError:
                        ctx = torch.cuda.graph(g, stream=cap_stream)
                    with ctx:
                        _ = m_g(*pos_g, **kw_g)
                    _sync()
                    ev_s: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
                    ev_e: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    for _ in range(iters * policy.graph_repeat):
                        g.replay()
                    ev_e.record()
                    _sync()
                    t_graph_us = (float(ev_s.elapsed_time(ev_e)) * 1e3) / max(
                        1, iters * policy.graph_repeat
                    )
                    cudagraph_ok = True
            except Exception as exc:
                cudagraph_err = repr(exc)[:200]

    result: attribution.LiveAttribution = attribution.attribute_live(
        t_eager_us, t_graph_us, t_stage_l2_us, t_canon_raw_us
    )
    b1_dispatch: float | None = result.dispatch_us

    return {
        "ok": True,
        **target.identity(subject),
        "workload_revision": subject.workload_revision(
            **axes, dtype=prediction.report["dtype_key"], eval_mode=True
        ),
        "materialization": call.evidence["materialization"],
        "execution_scope": "live_host",
        "requested_dtype": str(dtype),
        "runtime_dtype": str(tdt).removeprefix("torch."),
        "backend": str(dev_obj),
        "device_model": device.name,
        "cudagraph_captured": cudagraph_ok,
        "cudagraph_error": cudagraph_err,
        "T_eager_measured_us": round(t_eager_us, 3),
        "T_cudagraph_measured_us": round(t_graph_us, 3)
        if t_graph_us is not None
        else None,
        "modeled_canonical_floor_unclamped_us": round(t_canon_raw_us, 3),
        "buckets_us": {
            "1_eager_dispatch_overhead_us": round(b1_dispatch, 3)
            if b1_dispatch is not None
            else None,
            "2_fusion_and_redundancy_gap_us": round(result.model_gap.redundancy, 3),
            "3_kernel_microefficiency_gap_us": round(result.model_gap.residual, 3),
            "4_canonical_model_floor_us": round(result.model_gap.floor, 3),
        },
    }
