"""L0 (steady-state GPU clock/envelope) + L3 (host-device coupling & CPU output bottleneck) probe.

Directly addresses Discussion #45 (published GPU specs vs measured reality, WDDM/DVFS clock
drift) and Roadmap Item 9 (end-to-end cost attribution where host dispatch, implicit sync,
PCIe D2H, or CPU post-processing dominates even when the GPU kernel itself is sub-millisecond).

Design principles:
  - Pure stdlib analytical core (`attribute_e2e_step`, `HostCouplingProfile`) runs with zero
    PyTorch/CUDA dependency so unit tests and CPU planners stay lightweight.
  - Strictly separates `MEASURED` live hardware readings from `MODELED` Amdahl attribution.
  - Zero NumPy core dependency.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class HostCouplingProfile:
    """Measured L0 steady-state GPU envelope + L3 host/CPU/PCIe coupling profile."""

    device_name: str
    spec_preset: str | None
    idle_clock_mhz: int | None
    p0_clock_mhz: int | None
    clock_ramp_ratio: float | None
    power_idle_w: float | None
    power_p0_w: float | None
    bf16_tflops_measured: float
    fp32_tflops_measured: float
    hbm_bw_gbs_measured: float
    l2_bw_gbs_measured: float
    spec_vs_measured_pct: dict[str, float]
    dispatch_eager_us: float
    dispatch_cuda_graph_us: float
    implicit_sync_bubble_us: float
    pcie_h2d_pageable_gbs: float
    pcie_h2d_pinned_gbs: float
    pcie_d2h_pageable_gbs: float
    pcie_d2h_pinned_gbs: float
    d2h_latency_us: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def attribute_e2e_step(
    *,
    gpu_kernel_ms: float,
    cpu_prep_ms: float = 0.0,
    dispatch_ms: float = 0.0,
    pcie_transfer_ms: float = 0.0,
    cpu_postprocess_ms: float = 0.0,
    has_host_sync: bool = False,
    implicit_sync_ms: float = 0.0,
) -> dict[str, Any]:
    """Attribute end-to-end step latency across GPU kernel vs L3 host/PCIe/CPU bottlenecks.

    Models two physically distinct regimes:
      - Asynchronous overlapped (`has_host_sync=False`):
            T_floor = max(T_cpu_prep + T_dispatch + T_cpu_post, T_pcie, T_gpu)
      - Host-synchronized (`has_host_sync=True`, e.g., `.item()` / `nonzero()` / blocking D2H):
            T_floor = T_cpu_prep + T_dispatch + T_gpu + T_pcie + T_sync + T_cpu_post

    Returns the dominant bottleneck, component shares, and the Amdahl upper bound on E2E
    speedup achievable by optimizing the GPU kernel alone (`gpu_opt_max_e2e_speedup_x`).
    """
    vals = {
        "gpu_kernel_ms": float(gpu_kernel_ms),
        "cpu_prep_ms": float(cpu_prep_ms),
        "dispatch_ms": float(dispatch_ms),
        "pcie_transfer_ms": float(pcie_transfer_ms),
        "cpu_postprocess_ms": float(cpu_postprocess_ms),
        "implicit_sync_ms": float(implicit_sync_ms),
    }
    for k, v in vals.items():
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"{k} must be finite and non-negative, got {v!r}")

    cpu_stream_ms = vals["cpu_prep_ms"] + vals["dispatch_ms"] + vals["cpu_postprocess_ms"]
    async_floor_ms = max(cpu_stream_ms, vals["pcie_transfer_ms"], vals["gpu_kernel_ms"])
    sync_floor_ms = cpu_stream_ms + vals["gpu_kernel_ms"] + vals["pcie_transfer_ms"] + vals["implicit_sync_ms"]

    effective_floor_ms = sync_floor_ms if has_host_sync else async_floor_ms
    zero_gpu_floor_ms = (
        (sync_floor_ms - vals["gpu_kernel_ms"])
        if has_host_sync
        else max(cpu_stream_ms, vals["pcie_transfer_ms"])
    )

    if effective_floor_ms <= 0.0:
        gpu_max_speedup: float | None = 1.0
    elif zero_gpu_floor_ms <= 1e-12:
        gpu_max_speedup = None  # Pure GPU-only step; no host floor modeled
    else:
        gpu_max_speedup = round(effective_floor_ms / zero_gpu_floor_ms, 4)

    # Identify the dominant bottleneck cleanly
    ranked_components = [
        ("GPU_KERNEL", vals["gpu_kernel_ms"]),
        ("CPU_POSTPROCESS", vals["cpu_postprocess_ms"]),
        ("PCIE_TRANSFER", vals["pcie_transfer_ms"]),
        ("HOST_DISPATCH", vals["dispatch_ms"] + vals["cpu_prep_ms"]),
        ("IMPLICIT_SYNC", vals["implicit_sync_ms"] if has_host_sync else 0.0),
    ]
    dominant_bottleneck, dominant_ms = max(ranked_components, key=lambda kv: kv[1])
    total_work_ms = sum(v for _, v in ranked_components) or 1e-12
    shares_pct = {name: round(100.0 * val / total_work_ms, 1) for name, val in ranked_components}

    host_overhead_ms = effective_floor_ms - vals["gpu_kernel_ms"] if has_host_sync else max(0.0, effective_floor_ms - vals["gpu_kernel_ms"])
    stop_gpu_tuning = (gpu_max_speedup is not None) and (gpu_max_speedup < 1.30)

    if dominant_bottleneck == "CPU_POSTPROCESS":
        rec = (
            f"CPU post-processing ({vals['cpu_postprocess_ms']:.3f} ms) dominates; "
            f"even an infinitely fast 0 ms GPU kernel caps E2E speedup at {gpu_max_speedup}x. "
            "Fuse filtering/top-k/reduction onto GPU before D2H."
        )
    elif dominant_bottleneck == "PCIE_TRANSFER":
        rec = (
            f"PCIe transfer ({vals['pcie_transfer_ms']:.3f} ms) dominates (max GPU-only E2E speedup {gpu_max_speedup}x). "
            "Shrink payload on GPU and switch to pinned non_blocking D2H."
        )
    elif dominant_bottleneck == "IMPLICIT_SYNC":
        rec = (
            f"Implicit host sync ({vals['implicit_sync_ms']:.3f} ms) serializes CPU and GPU (max GPU-only E2E speedup {gpu_max_speedup}x). "
            "Eliminate `.item()` / `nonzero()` / dynamic host branches."
        )
    elif dominant_bottleneck == "HOST_DISPATCH":
        rec = (
            f"Host launch/prep ({vals['dispatch_ms'] + vals['cpu_prep_ms']:.3f} ms) dominates (max GPU-only E2E speedup {gpu_max_speedup}x). "
            "Fuse kernels or capture into CUDA Graph."
        )
    else:
        if stop_gpu_tuning:
            rec = (
                f"GPU kernel is largest single component, but non-GPU wall limits max E2E speedup to {gpu_max_speedup}x. "
                "Optimize host/PCIe path alongside kernel."
            )
        else:
            rec = (
                f"GPU kernel ({vals['gpu_kernel_ms']:.3f} ms) is the true bottleneck "
                f"(Amdahl E2E ceiling {'unbounded' if gpu_max_speedup is None else f'{gpu_max_speedup}x'}); continue kernel optimization."
            )

    return {
        "evidence_kind": "MODELED_AMDAHL_ATTRIBUTION",
        "regime": "sync_serialized" if has_host_sync else "async_overlapped",
        "effective_floor_ms": round(effective_floor_ms, 4),
        "async_floor_ms": round(async_floor_ms, 4),
        "sync_floor_ms": round(sync_floor_ms, 4),
        "zero_gpu_floor_ms": round(zero_gpu_floor_ms, 4),
        "host_overhead_ms": round(max(0.0, host_overhead_ms), 4),
        "gpu_opt_max_e2e_speedup_x": gpu_max_speedup,
        "stop_gpu_tuning_recommended": stop_gpu_tuning,
        "dominant_bottleneck": dominant_bottleneck,
        "dominant_component_ms": round(dominant_ms, 4),
        "component_shares_pct": shares_pct,
        "recommendation": rec,
    }


def _query_nvidia_smi() -> tuple[int | None, float | None, str | None]:
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.gr,power.draw,pstate", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        line = (p.stdout or "").strip().splitlines()[0]
        parts = [x.strip() for x in line.split(",")]
        clk = int(float(parts[0])) if len(parts) > 0 and parts[0] not in ("", "N/A") else None
        pwr = float(parts[1]) if len(parts) > 1 and parts[1] not in ("", "N/A") else None
        pst = parts[2] if len(parts) > 2 else None
        return clk, pwr, pst
    except Exception:
        return None, None, None


def _load_device_spec(preset: str | None) -> Mapping[str, Any] | None:
    if not preset:
        return None
    devices_json = Path(__file__).resolve().parents[1] / "config" / "data" / "devices.json"
    if not devices_json.is_file():
        return None
    data = json.loads(devices_json.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        # Support either top-level dict or {"devices": {...}}
        if preset in data and isinstance(data[preset], dict):
            return data[preset]
        if isinstance(data.get("devices"), dict) and preset in data["devices"]:
            return data["devices"][preset]
    return None


def _cuda_event_p50_ms(fn: Any, *, warmup: int = 8, iters: int = 30) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts: list[float] = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(float(e0.elapsed_time(e1)))
    ts.sort()
    return ts[len(ts) // 2]


def _wall_p50_ms(fn: Any, *, warmup: int = 5, iters: int = 25, sync_each: bool = True) -> float:
    import torch

    for _ in range(warmup):
        fn()
        if sync_each:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    ts: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync_each:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def measure_l0_l3_profile(preset: str | None = None) -> HostCouplingProfile:
    """Measure L0 steady-state GPU envelope + L3 host/PCIe/sync coupling on local CUDA device."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required for live L0+L3 measurement")

    dev = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    if preset is None:
        low = dev_name.lower()
        for key in ("rtx5090", "h100", "a100", "l4", "a10", "v100", "t4"):
            if key.replace("rtx", "rtx ") in low or key in low:
                preset = key
                break

    # 1. Idle state before burn
    torch.cuda.synchronize()
    idle_clk, idle_pwr, _ = _query_nvidia_smi()

    # 2. P0 clock stabilization burn (0.8s BF16 GEMM)
    a_bf = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b_bf = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    t_end = time.perf_counter() + 0.8
    while time.perf_counter() < t_end:
        _ = a_bf @ b_bf
    torch.cuda.synchronize()
    p0_clk, p0_pwr, _ = _query_nvidia_smi()

    # 3. L0 sustained BF16 & strict FP32 TFLOP/s (4096^3)
    bf16_ms = _cuda_event_p50_ms(lambda: a_bf @ b_bf, warmup=10, iters=30)
    bf16_tflops = (2.0 * (4096**3)) / (bf16_ms * 1e-3) / 1e12

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        a_fp = torch.randn(4096, 4096, device=dev, dtype=torch.float32)
        b_fp = torch.randn(4096, 4096, device=dev, dtype=torch.float32)
        fp32_ms = _cuda_event_p50_ms(lambda: a_fp @ b_fp, warmup=6, iters=20)
        fp32_tflops = (2.0 * (4096**3)) / (fp32_ms * 1e-3) / 1e12
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    del a_fp, b_fp

    # 4. L0 HBM (256 MiB copy -> 512 MiB RW > 96 MiB L2) & L2 (16 MiB copy -> 32 MiB RW < L2)
    hbm_src = torch.empty(64 * 1024 * 1024, device=dev, dtype=torch.float32)  # 256 MiB
    hbm_dst = torch.empty_like(hbm_src)
    hbm_ms = _cuda_event_p50_ms(lambda: hbm_dst.copy_(hbm_src), warmup=8, iters=30)
    hbm_bw_gbs = (2.0 * hbm_src.numel() * 4) / (hbm_ms * 1e-3) / 1e9
    del hbm_src, hbm_dst

    l2_src = torch.empty(4 * 1024 * 1024, device=dev, dtype=torch.float32)  # 16 MiB
    l2_dst = torch.empty_like(l2_src)
    l2_ms = _cuda_event_p50_ms(lambda: l2_dst.copy_(l2_src), warmup=15, iters=50)
    l2_bw_gbs = (2.0 * l2_src.numel() * 4) / (l2_ms * 1e-3) / 1e9
    del l2_src, l2_dst

    spec_pct: dict[str, float] = {}
    spec = _load_device_spec(preset)
    if spec:
        spec_bf16 = (float(spec["F"]) / 1e12) if spec.get("F") else spec.get("peak_bf16_tflops")
        spec_fp32 = (float(spec["F_fp32"]) / 1e12) if spec.get("F_fp32") else spec.get("peak_fp32_tflops")
        spec_bw = (float(spec["BW"]) / 1e9) if spec.get("BW") else spec.get("hbm_bw_gbs")
        if spec_bf16:
            spec_pct["bf16_tflops_delta_pct"] = round(100.0 * (bf16_tflops - float(spec_bf16)) / float(spec_bf16), 2)
        if spec_fp32:
            spec_pct["fp32_tflops_delta_pct"] = round(100.0 * (fp32_tflops - float(spec_fp32)) / float(spec_fp32), 2)
        if spec_bw:
            spec_pct["hbm_bw_delta_pct"] = round(100.0 * (hbm_bw_gbs - float(spec_bw)) / float(spec_bw), 2)

    # 5. L3 host dispatch (warmed eager PyTorch vs CUDA Graph replay, 200 tiny kernels)
    tiny = torch.ones(256, device=dev, dtype=torch.float32)
    n_launches = 200
    for _ in range(30):
        tiny.add_(0.0)
    torch.cuda.synchronize()
    eager_samples: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        for _ in range(n_launches):
            tiny.add_(0.0)
        torch.cuda.synchronize()
        eager_samples.append(((time.perf_counter() - t0) * 1e6) / n_launches)
    eager_samples.sort()
    eager_us = eager_samples[len(eager_samples) // 2]

    # CUDA Graph replay
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            tiny.add_(0.0)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(n_launches):
            tiny.add_(0.0)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    graph_us = ((time.perf_counter() - t0) * 1e6) / (10 * n_launches)

    # 6. L3 implicit sync bubble (`.item()` forcing full GPU drain on an active stream)
    med = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16)
    def _async_pair() -> None:
        _ = med @ med
        _ = tiny.add_(0.0)
    def _sync_pair() -> None:
        y = med @ med
        _ = float(y[0, 0].item())
        _ = tiny.add_(0.0)
    async_wall_ms = _wall_p50_ms(_async_pair, warmup=8, iters=30, sync_each=True)
    sync_wall_ms = _wall_p50_ms(_sync_pair, warmup=8, iters=30, sync_each=True)
    implicit_sync_bubble_us = max(0.0, (sync_wall_ms - async_wall_ms) * 1000.0)

    # 7. L3 PCIe H2D & D2H (64 MiB pageable vs pinned non_blocking)
    n_elems = 16 * 1024 * 1024  # 64 MiB float32
    cpu_page = torch.empty(n_elems, dtype=torch.float32)
    cpu_pin = torch.empty(n_elems, dtype=torch.float32, pin_memory=True)
    gpu_buf = torch.empty(n_elems, device=dev, dtype=torch.float32)
    nbytes = float(n_elems * 4)

    h2d_page_ms = _wall_p50_ms(lambda: gpu_buf.copy_(cpu_page, non_blocking=False), warmup=3, iters=12)
    h2d_pin_ms = _wall_p50_ms(lambda: gpu_buf.copy_(cpu_pin, non_blocking=True), warmup=3, iters=12)
    d2h_page_ms = _wall_p50_ms(lambda: cpu_page.copy_(gpu_buf, non_blocking=False), warmup=3, iters=12)
    d2h_pin_ms = _wall_p50_ms(lambda: cpu_pin.copy_(gpu_buf, non_blocking=True), warmup=3, iters=12)

    d2h_lat_us: dict[str, float] = {}
    for label, kb in (("4KB", 4), ("256KB", 256), ("4MB", 4096)):
        cnt = (kb * 1024) // 4
        gb = torch.empty(cnt, device=dev, dtype=torch.float32)
        cp = torch.empty(cnt, dtype=torch.float32)
        cp_pin = torch.empty(cnt, dtype=torch.float32, pin_memory=True)
        d2h_lat_us[f"{label}_pageable"] = round(_wall_p50_ms(lambda gb=gb, cp=cp: cp.copy_(gb), warmup=5, iters=25) * 1000.0, 2)
        d2h_lat_us[f"{label}_pinned"] = round(_wall_p50_ms(lambda gb=gb, cp=cp_pin: cp.copy_(gb, non_blocking=True), warmup=5, iters=25) * 1000.0, 2)

    clock_ratio = round(p0_clk / idle_clk, 3) if (idle_clk and p0_clk and idle_clk > 0) else None
    return HostCouplingProfile(
        device_name=dev_name,
        spec_preset=preset,
        idle_clock_mhz=idle_clk,
        p0_clock_mhz=p0_clk,
        clock_ramp_ratio=clock_ratio,
        power_idle_w=idle_pwr,
        power_p0_w=p0_pwr,
        bf16_tflops_measured=round(bf16_tflops, 2),
        fp32_tflops_measured=round(fp32_tflops, 2),
        hbm_bw_gbs_measured=round(hbm_bw_gbs, 2),
        l2_bw_gbs_measured=round(l2_bw_gbs, 2),
        spec_vs_measured_pct=spec_pct,
        dispatch_eager_us=round(eager_us, 2),
        dispatch_cuda_graph_us=round(graph_us, 2),
        implicit_sync_bubble_us=round(implicit_sync_bubble_us, 2),
        pcie_h2d_pageable_gbs=round(nbytes / (h2d_page_ms * 1e-3) / 1e9, 2),
        pcie_h2d_pinned_gbs=round(nbytes / (h2d_pin_ms * 1e-3) / 1e9, 2),
        pcie_d2h_pageable_gbs=round(nbytes / (d2h_page_ms * 1e-3) / 1e9, 2),
        pcie_d2h_pinned_gbs=round(nbytes / (d2h_pin_ms * 1e-3) / 1e9, 2),
        d2h_latency_us=d2h_lat_us,
    )


def run_cpu_output_counterexample() -> dict[str, Any]:
    """Empirical RTX/CUDA counterexample: a ~0.25 ms GPU kernel bottlenecked by CPU output post-processing.

    Compares:
      1) `gpu_kernel_only`: sub-ms BF16 scoring matmul on GPU (1x4096 @ 4096x128 -> logits/scores of size 32x65536).
      2) `naive_cpu_output`: GPU matmul + pageable D2H of full FP32 scores + CPU softmax/top-k/threshold filtering.
      3) `gpu_fused_pinned_d2h`: GPU-side top-k + compact pinned D2H of only top-16 indices/values.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required for CPU output counterexample")

    dev = torch.device("cuda")
    # Lock P0 clock
    burn = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    t_end = time.perf_counter() + 0.5
    while time.perf_counter() < t_end:
        _ = burn @ burn
    torch.cuda.synchronize()
    del burn

    # Realistic LLM decode / retrieval scoring step: B=8 requests, H=4096, V=65536 logits (BF16 -> 1 MiB)
    x = torch.randn(8, 4096, device=dev, dtype=torch.bfloat16)
    w = torch.randn(4096, 65536, device=dev, dtype=torch.bfloat16)
    pinned_idx = torch.empty((8, 16), dtype=torch.int64, pin_memory=True)
    pinned_val = torch.empty((8, 16), dtype=torch.float32, pin_memory=True)

    gpu_only_ms = _cuda_event_p50_ms(lambda: x @ w, warmup=10, iters=30)

    # Measure isolated pageable D2H of (8, 65536) FP32 logits (2 MiB)
    logits_gpu = (x @ w).float()
    d2h_page_ms = _wall_p50_ms(lambda: logits_gpu.cpu(), warmup=5, iters=25)
    logits_cpu = logits_gpu.cpu()
    cpu_post_ms = _wall_p50_ms(
        lambda: torch.topk(torch.softmax(logits_cpu, dim=-1), k=16, dim=-1),
        warmup=5,
        iters=25,
        sync_each=False,
    )

    def _naive_e2e() -> Any:
        lg = (x @ w).float().cpu()
        probs = torch.softmax(lg, dim=-1)
        vals, idx = torch.topk(probs, k=16, dim=-1)
        return int(idx[0, 0].item()), float(vals[0, 0].item())

    def _fused_gpu_e2e() -> Any:
        lg = x @ w
        vals, idx = torch.topk(lg.float(), k=16, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        pinned_idx.copy_(idx, non_blocking=True)
        pinned_val.copy_(probs, non_blocking=True)
        torch.cuda.synchronize()
        return int(pinned_idx[0, 0].item()), float(pinned_val[0, 0].item())

    naive_e2e_ms = _wall_p50_ms(_naive_e2e, warmup=5, iters=25)
    fused_e2e_ms = _wall_p50_ms(_fused_gpu_e2e, warmup=5, iters=25)

    attr_naive = attribute_e2e_step(
        gpu_kernel_ms=gpu_only_ms,
        pcie_transfer_ms=d2h_page_ms,
        cpu_postprocess_ms=cpu_post_ms,
        has_host_sync=True,
    )

    return {
        "workload": "B=8, H=4096 -> V=65536 BF16 logits + top-16 output post-processing",
        "measured": {
            "gpu_matmul_only_ms": round(gpu_only_ms, 4),
            "pageable_d2h_2mb_ms": round(d2h_page_ms, 4),
            "cpu_softmax_topk_ms": round(cpu_post_ms, 4),
            "naive_cpu_postprocess_e2e_ms": round(naive_e2e_ms, 4),
            "gpu_fused_pinned_e2e_ms": round(fused_e2e_ms, 4),
            "e2e_speedup_by_moving_output_to_gpu_x": round(naive_e2e_ms / max(fused_e2e_ms, 1e-6), 2),
        },
        "attribution_on_naive": attr_naive,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure L0 GPU steady-state + L3 host/CPU/PCIe coupling")
    ap.add_argument("--preset", default=None, help="Optional devices.json preset name (e.g. rtx5090)")
    ap.add_argument("--with-counterexample", action="store_true", help="Also run live CPU output bottleneck counterexample")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    prof = measure_l0_l3_profile(preset=args.preset)
    out: dict[str, Any] = {"l0_l3_profile": prof.to_dict()}
    if args.with_counterexample:
        out["cpu_output_counterexample"] = run_cpu_output_counterexample()

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
