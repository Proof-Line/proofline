"""0-LLM P0-Locked GPU Static Baker & Physical-Limit Evaluator for Synthesized Kernels.

Takes the 3-5 0-GPU `ptxas -v` Lean-Pareto surviving schedules from `synthesize_and_select_zero_llm`,
benchmarks ONLY those survivors on CUDA under P0 clock stabilization (`inner_min=3`, L2 flush),
checks differential correctness + poison-padded non-contiguous layout + storage immutability,
computes exact achieved hardware bandwidth (% of L0 measured HBM envelope), and emits:
  - The single winning static Triton kernel file (0 LLM tokens!)
  - A crisp residual report (`achieved_pct_of_floor`, `escalate_to_agent: bool`).
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import torch

from proofline.hardware.occupancy_diagnosis import get_sm_profile
from proofline.synthesis.monoid_reduction import RowMonoidSpec, synthesize_and_select_zero_llm
from proofline.tcb.blackbox_property_miner import _make_poison_view, _snap_storage


def _load_fn(path: Path, fn_name: str, mod_tag: str) -> Callable[..., torch.Tensor]:
    spec = importlib.util.spec_from_file_location(mod_tag, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, fn_name)


def _stabilize_clock(burn_s: float = 0.6) -> int | None:
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    t_end = time.perf_counter() + burn_s
    while time.perf_counter() < t_end:
        _ = torch.mm(a, b)
    torch.cuda.synchronize()
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.gr", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False,
        )
        return int(float((p.stdout or "").strip().splitlines()[0].strip()))
    except Exception:
        return None


def _bench_cuda_p50(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    warmup: int = 6,
    iters: int = 21,
    inner_min: int = 3,
    flush: torch.Tensor | None = None,
) -> dict[str, float]:
    fl = flush if flush is not None else torch.empty(32 * 1024 * 1024, dtype=torch.int32, device="cuda")
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        best = float("inf")
        for _ in range(inner_min):
            fl.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn(*args)
            e.record()
            torch.cuda.synchronize()
            best = min(best, float(s.elapsed_time(e)))
        samples.append(best)
    samples.sort()
    trim = max(1, len(samples) // 10)
    core = samples[trim:-trim] if len(samples) > 4 else samples
    mean = sum(core) / len(core)
    var = sum((x - mean) ** 2 for x in core) / max(1, len(core) - 1)
    ci95 = 1.96 * math.sqrt(var / len(core))
    return {
        "p50_ms": round(samples[len(samples) // 2], 4),
        "mean_ms": round(mean, 4),
        "ci95_ms": round(ci95, 4),
        "min_ms": round(samples[0], 4),
    }


def synthesize_and_bake_gpu_zero_llm(
    spec: RowMonoidSpec,
    *,
    ref_fn: Callable[..., torch.Tensor],
    bench_inputs: tuple[Any, ...],
    sample_dtypes: dict[str, str],
    min_hbm_bytes: int,
    gpu_preset: str = "rtx5090",
    max_survivors: int = 6,
    out_dir: Path,
    atol: float = 2e-2,
    rtol: float = 1e-2,
) -> dict[str, Any]:
    """Full end-to-end 0-LLM pipeline: 0-GPU PTX Pareto synthesis -> P0-locked GPU bake -> physical floor ratio."""
    t_total0 = time.perf_counter()
    primary_t = bench_inputs[0]
    M, N = int(primary_t.shape[0]), int(primary_t.shape[1])

    # Stage 1: Pure-CPU 0-GPU synthesis + ptxas -v + Lean Pareto pruning
    synth = synthesize_and_select_zero_llm(
        spec,
        sample_m=M,
        sample_n=N,
        sample_dtypes=sample_dtypes,
        gpu_preset=gpu_preset,
        max_survivors=max_survivors,
        out_dir=out_dir,
    )

    # Stage 2: P0-locked GPU benchmark of ONLY the surviving Pareto frontier + Ref baseline
    clk = _stabilize_clock(0.6)
    flush = torch.empty(32 * 1024 * 1024, dtype=torch.int32, device="cuda")
    ref_out = ref_fn(*bench_inputs)
    ref_bench = _bench_cuda_p50(ref_fn, bench_inputs, flush=flush)

    # Also prepare small poison-padded non-contiguous CUDA check
    def _slice_poison(a: Any) -> Any:
        if not isinstance(a, torch.Tensor):
            return a
        if a.ndim == 2:
            return _make_poison_view(a[: min(17, a.shape[0]), : min(131, a.shape[1])])
        if a.ndim == 1 and a.shape[0] == M:
            sl = a[: min(17, a.shape[0])]
            if sl.dtype in (torch.int32, torch.int64):
                sl = torch.where(sl >= 0, sl % min(131, N), sl)
            return _make_poison_view(sl)
        if a.ndim == 1 and a.shape[0] == N:
            return _make_poison_view(a[: min(131, a.shape[0])])
        return _make_poison_view(a)

    nc_valid = True
    try:
        nc_args = tuple(_slice_poison(a) for a in bench_inputs)
        nc_ref = ref_fn(*nc_args)
    except Exception:
        nc_valid = False
        nc_args = ()
        nc_ref = None

    tested: list[dict[str, Any]] = []
    for idx, surv in enumerate(synth["survivors"]):
        p = Path(surv["path"])
        fn = _load_fn(p, spec.fn_name, f"_synth_{spec.op_name}_{idx}")
        out = fn(*bench_inputs)
        ok = (
            tuple(out.shape) == tuple(ref_out.shape)
            and out.dtype == ref_out.dtype
            and bool(torch.isfinite(out).all())
            and bool(torch.allclose(out.float(), ref_out.float(), atol=atol, rtol=rtol))
        )
        max_diff = float((out.float() - ref_out.float()).abs().max().item()) if tuple(out.shape) == tuple(ref_out.shape) else float("inf")
        nc_ok = True
        if ok and nc_valid and nc_ref is not None:
            sn0 = [_snap_storage(t) for t in nc_args if isinstance(t, torch.Tensor)]
            nc_out = fn(*nc_args)
            sn1 = [_snap_storage(t) for t in nc_args if isinstance(t, torch.Tensor)]
            nc_ok = (
                sn0 == sn1
                and bool(torch.isfinite(nc_out).all())
                and bool(torch.allclose(nc_out.float(), nc_ref.float(), atol=atol, rtol=rtol))
            )
        bench = _bench_cuda_p50(fn, bench_inputs, flush=flush) if (ok and nc_ok) else None
        tested.append({
            **surv,
            "gpu_correct": bool(ok and nc_ok),
            "max_abs_diff": round(max_diff, 6),
            "gpu_bench": bench,
        })

    passing = [t for t in tested if t["gpu_correct"] and t["gpu_bench"] is not None]
    passing.sort(key=lambda t: t["gpu_bench"]["p50_ms"])
    winner = passing[0] if passing else None

    prof = get_sm_profile(gpu_preset)
    hbm_floor_ms = (min_hbm_bytes / (prof.eff_hbm_bw_gbs * 1e9)) * 1000.0
    achieved_bw_gbs = (min_hbm_bytes / (winner["gpu_bench"]["p50_ms"] * 1e-3)) / 1e9 if winner else 0.0
    pct_of_measured_floor = (hbm_floor_ms / winner["gpu_bench"]["p50_ms"]) * 100.0 if winner else 0.0
    speedup_vs_ref = (ref_bench["p50_ms"] / winner["gpu_bench"]["p50_ms"]) if winner else 0.0

    # Copy baked winner to `baked_<op_name>.py`
    baked_path = None
    if winner is not None:
        baked_path = out_dir / f"baked_{spec.op_name}.py"
        baked_path.write_text(Path(winner["path"]).read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "op_name": spec.op_name,
        "gpu_preset": gpu_preset,
        "gpu_clock_mhz": clk,
        "shape": [M, N],
        "zero_gpu_candidates": synth["total_candidates"],
        "zero_gpu_pruned": synth["infeasible_pruned"] + synth["dominated_pruned"],
        "zero_gpu_survivors": len(synth["survivors"]),
        "zero_gpu_synth_ms": synth["elapsed_ms"],
        "total_wall_s": round(time.perf_counter() - t_total0, 2),
        "ref_bench": ref_bench,
        "hbm_floor_ms_measured_env": round(hbm_floor_ms, 4),
        "winner": winner,
        "baked_path": str(baked_path) if baked_path else None,
        "achieved_bw_gbs": round(achieved_bw_gbs, 1),
        "pct_of_measured_hbm_floor": round(pct_of_measured_floor, 1),
        "speedup_vs_ref": round(speedup_vs_ref, 2),
        "escalate_to_agent": bool(pct_of_measured_floor < 80.0),
        "all_tested": tested,
    }
