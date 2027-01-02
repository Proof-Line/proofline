"""Unit tests for L0+L3 host-device coupling & CPU output bottleneck attribution."""

from __future__ import annotations

import pytest

from proofline.hardware.host_coupling_probe import attribute_e2e_step


def test_sync_cpu_postprocess_bottleneck_caps_gpu_amdahl_speedup() -> None:
    res = attribute_e2e_step(
        gpu_kernel_ms=0.25,
        dispatch_ms=0.04,
        pcie_transfer_ms=0.35,
        cpu_postprocess_ms=1.60,
        has_host_sync=True,
        implicit_sync_ms=0.06,
    )
    assert res["regime"] == "sync_serialized"
    assert res["dominant_bottleneck"] == "CPU_POSTPROCESS"
    assert res["stop_gpu_tuning_recommended"] is True
    # Total = 2.30 ms, non-GPU = 2.05 ms -> max GPU-only E2E speedup = 2.30 / 2.05 = 1.122x
    assert res["effective_floor_ms"] == pytest.approx(2.30, rel=1e-3)
    assert res["gpu_opt_max_e2e_speedup_x"] == pytest.approx(2.30 / 2.05, rel=1e-3)


def test_async_overlapped_gpu_bound_continues_kernel_optimization() -> None:
    res = attribute_e2e_step(
        gpu_kernel_ms=1.20,
        dispatch_ms=0.08,
        pcie_transfer_ms=0.10,
        cpu_postprocess_ms=0.12,
        has_host_sync=False,
    )
    assert res["regime"] == "async_overlapped"
    assert res["dominant_bottleneck"] == "GPU_KERNEL"
    assert res["stop_gpu_tuning_recommended"] is False
    # Async floor = max(0.20, 0.10, 1.20) = 1.20; zero-GPU floor = 0.20 -> 6.0x ceiling
    assert res["effective_floor_ms"] == pytest.approx(1.20, rel=1e-3)
    assert res["gpu_opt_max_e2e_speedup_x"] == pytest.approx(6.0, rel=1e-3)


def test_host_dispatch_bound_recommends_fusion_or_cuda_graph() -> None:
    res = attribute_e2e_step(
        gpu_kernel_ms=0.08,
        dispatch_ms=0.22,
        has_host_sync=False,
    )
    assert res["dominant_bottleneck"] == "HOST_DISPATCH"
    assert res["gpu_opt_max_e2e_speedup_x"] == pytest.approx(1.0, rel=1e-3)
    assert res["stop_gpu_tuning_recommended"] is True
    assert "CUDA Graph" in res["recommendation"]


def test_negative_or_nan_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        attribute_e2e_step(gpu_kernel_ms=-0.1)
    with pytest.raises(ValueError):
        attribute_e2e_step(gpu_kernel_ms=float("nan"))
