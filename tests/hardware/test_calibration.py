"""Hardware fitting invariants, including non-identifiable device workloads."""

import os
from pathlib import Path
from typing import Any

import pytest
from proofline.calibrate import (
    categorize,
    fit_category,
    fit_simple,
    load_profile,
    predict_category,
    predict_s,
    save_profile,
)
from proofline.devices import GPU

from proofline.config import use_config
from proofline.hardware.profiles import decode_profile


def test_fit_recovers_dispatch_from_latency_beyond_the_floor() -> None:
    gpu: GPU = GPU("custom", F=1e14, BW=2e12, t=1e-6)
    pairs: list[tuple[dict[str, Any], float]] = [
        ({"W_GFLOP": 2, "Q_MB": 1, "n_ops": n}, 20e-6 + 8e-6 + n * 1.7e-6)
        for n in (1, 200, 15, 128)
    ]
    calibrated: GPU
    intercept: float
    calibrated, intercept = fit_simple(pairs, gpu)
    assert calibrated.t == pytest.approx(1.7e-6)
    assert intercept == pytest.approx(8e-6)
    for report, seconds in pairs:
        assert predict_s(report, calibrated, intercept) == pytest.approx(seconds)


def test_nnls_recovers_predictions_with_collinear_categories() -> None:
    gpu: GPU = GPU("custom", F=1e14, BW=2e12, t=1e-6)
    pairs: list[tuple[dict[str, Any], float]] = []
    for mm, relu in ((1, 2), (0, 0), (12, 4), (0, 12)):
        record: dict[str, Any] = {
            "aten.mm.default": {"count": mm},
            "aten.relu.default": {"count": relu},
            "custom.fused": {"count": 2 * mm},
        }
        pairs.append(({"W_GFLOP": 2, "Q_MB": 1, "rec": record}, 25e-6 + mm * 9e-6 + relu * 1e-6))
    with use_config({"catalogs": {"calibration_rules": {"fused": {"patterns": ["custom.fused"]}}}}):
        counts: dict[str, int] = categorize(pairs[0][0]["rec"])
        assert counts["matmul"] == 1 and counts["fused"] == 2
        costs: dict[str, float]
        offset: float
        costs, offset = fit_category(pairs, gpu)
        assert min(costs.values()) >= 0
        for data, actual in pairs:
            assert predict_category(data, costs, offset, gpu) == pytest.approx(actual)
    assert "fused" not in categorize(pairs[0][0]["rec"])


def test_standalone_measurement_uses_backend_policy() -> None:
    profile: dict[str, Any] = {"F": 1e14, "BW": 1e12, "t": 8e-6, "backend": "cuda:2"}
    assert decode_profile(profile)[0].tau_graph == 2e-6
    with use_config({"catalogs": {"calibration": {"cuda": {"eager_ratio": 0.125}}}}):
        assert decode_profile(profile)[0].tau_graph == 1e-6
    assert decode_profile(profile)[0].tau_graph == 2e-6


def test_cpu_probe_uses_catalog_buffers_and_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofline.hardware import measure_machine

    original = measure_machine._bench_stats
    samples: list[tuple[int, int]] = []

    def observe(*args: Any, **kwargs: Any) -> tuple[float, float, float]:
        samples.append((kwargs["it"], kwargs["rep"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(measure_machine, "_bench_stats", observe)
    plan: dict[str, Any] = {
        "gemm_size": 64,
        "vector_elements": 32768,
        "sfu_elements": 256,
        "launch_iterations": 7,
        "gemm_iterations": 2,
        "bandwidth_iterations": 4,
        "warmup_iterations": 1,
        "repetitions": 2,
        "bandwidth_repetitions": 3,
        "eager_ratio": 0.125,
    }
    with use_config({"catalogs": {"calibration": {"cpu": plan}}}):
        result: dict[str, Any] = measure_machine.measure("cpu")
        assert samples[0] == (7, 2)
        assert (2, 2) in samples
        assert samples[-1] == (4, 3)
        extended = measure_machine.measure("cpu", extended=True)
    assert "format_rates" not in result
    assert extended.keys() == result.keys()
    assert extended["spread_pct"].keys() == result["spread_pct"].keys()
    assert result["bw_working_set_MB"] == round(32768 * 2 * 2 / 1e6, 2)
    assert result["tau_graph"] == result["tau_eager"] / 8
    device: GPU = decode_profile(result)[0]
    assert device.F == result["F"] > 0 and device.BW == result["BW"] > 0


_EXTENDED_ALIASES = {
    "tf32": "tfloat32",
    "fp64": "double",
    "int8": "qint8",
    "mxfp8": "mx_fp8",
    "mxfp4": "fp4_block32",
    "nvfp4": "fp4_block16",
}


def test_extended_profile_round_trip_keeps_format_overrides_distinct(tmp_path: Path) -> None:
    base = {"F": 1e14, "F_fp32": 3e13, "BW": 1e12, "t": 8e-6, "backend": "cuda:0"}
    rates = {name: i * 1e12 for i, name in enumerate(_EXTENDED_ALIASES, 1)}
    device = decode_profile({**base, "format_rates": rates})[0]
    loaded = load_profile(save_profile(device, 0.0, tmp_path / "gpu.json"))[0]
    for name, alias in _EXTENDED_ALIASES.items():
        assert loaded.peak_flops(alias) == loaded.peak_flops(name) == rates[name]
    original = decode_profile(base)[0]
    for name in ("fp32", "fp8", "fp8_block", "mxfp6", "fp4"):
        assert loaded.peak_flops(name) == original.peak_flops(name)


def test_extended_cuda_reports_only_measured_formats_and_restores_precision() -> None:
    import torch

    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires NVIDIA CUDA")
    from proofline.hardware.measure_machine import measure

    plan = {
        "vector_elements": 32768,
        "transfer_elements": 32768,
        "launch_iterations": 4,
        "graph_iterations": 4,
        "triton_warmup_ms": 1,
        "triton_min_repeat_ms": 2,
    }
    backend = f"cuda:{torch.cuda.current_device()}"
    precision = torch.get_float32_matmul_precision()
    try:
        with use_config({"catalogs": {"calibration": {"cuda": plan}}}):
            default = measure(backend, 256)
            torch.set_float32_matmul_precision("medium")
            before = torch.get_float32_matmul_precision()
            result = measure(backend, 256, extended=True)
            assert torch.get_float32_matmul_precision() == before
    finally:
        torch.set_float32_matmul_precision(precision)

    assert "format_rates" not in default
    rates = result["format_rates"]
    assert {"fp64"} <= rates.keys() <= _EXTENDED_ALIASES.keys()
    major, _ = torch.cuda.get_device_capability()
    assert ("tf32" in rates) == (major >= 8 and os.getenv("NVIDIA_TF32_OVERRIDE") != "0")
    if major >= 8 and hasattr(torch, "_int_mm"):
        assert "int8" in rates
    if major < 10:
        assert rates.keys() <= {"fp64", "tf32", "int8"}
    assert result["spread_pct"].keys() == default["spread_pct"].keys() | rates.keys()
    device = decode_profile(result)[0]
    for name, rate in rates.items():
        assert device.peak_flops(name) == rate > 0
        assert 0 <= result["spread_pct"][name] < float("inf")


def test_a10_and_a10_measured_presets_and_community_overlay(tmp_path: Path) -> None:
    import json

    from proofline.hardware.devices import GPU_PRESETS

    a10 = GPU_PRESETS["a10"]
    a10m = GPU_PRESETS["a10_measured"]
    assert a10.arch == "sm86" and a10.sm_count == 72 and a10.sram_bytes == 6291456.0
    assert a10.F == 125e12 and a10.BW == 600e9 and a10.vram_gb == 24.0
    assert not a10.supports_fp8 and not a10.supports_fp4 and a10.supports_bf16
    assert a10m.sm_count == 72 and a10m.sram_bytes == 6291456.0
    assert a10m.F == pytest.approx(79.0236546449303e12, rel=1e-9)
    assert a10m.BW == pytest.approx(487.49815736273126e9, rel=1e-9)
    # 8,192-order strict FP32 envelope rate prevents +15.5% lower-bound overestimation
    assert (2.0 * (8192**3) / a10m.F_fp32) * 1e3 <= 74.02
    assert (2.0 * (4096**3) / a10m.F_fp32) * 1e3 <= 10.86

    # Round-trip save/load for both new presets
    out = tmp_path / "a10m.json"
    assert load_profile(save_profile(a10m, 0.0, out))[0] == a10m

    # Community overlay JSON loads cleanly with distinct bf16/fp16/fp64 format_rates
    overlay_path = Path(__file__).resolve().parents[2] / "benchmarks" / "community" / "a10_150w_profile.json"
    if overlay_path.is_file():
        overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
        with use_config(overlay):
            ov_a10m = GPU_PRESETS["a10_measured"]
            assert ov_a10m.peak_flops("bf16") == pytest.approx(79.0236546449303e12)
            assert ov_a10m.peak_flops("fp16") == pytest.approx(76.79691297001442e12)
            assert ov_a10m.peak_flops("fp64") == pytest.approx(407.391965484618e9)
            for dtype in ("bf16", "fp16", "fp32", "fp64", "fp16_accum"):
                assert ov_a10m.peak_flops(dtype) == a10m.peak_flops(dtype)
            assert ov_a10m.usable_vram_bytes() == a10m.usable_vram_bytes()


def test_a10_community_gemm_predictions_replay_from_catalog() -> None:
    from proofline.hardware.devices import GPU_PRESETS

    path = Path(__file__).resolve().parents[2] / "benchmarks/community/a10_150w_calibration.md"
    rows = [line for line in path.read_text().splitlines() if line.startswith("| ") and "GEMM `" in line]
    assert len(rows) == 4
    for row in rows:
        label, _, nominal, calibrated = row.split("|")[1:5]
        dtype = label.split()[0].lower()
        size = int(label.split("`")[1].replace(",", ""))
        for key, cell in (("a10", nominal), ("a10_measured", calibrated)):
            predicted_ms = 2 * size**3 / GPU_PRESETS[key].peak_flops(dtype) * 1e3
            assert cell.strip().startswith(f"`{predicted_ms:.3f} ms`")


def test_fp32_envelope_selects_peak_across_probe_sizes() -> None:
    from proofline.hardware.measure_machine import _select_fp32_envelope

    rate, spread, probe_n = _select_fp32_envelope(
        [(4096, 12.8568e12, 0.4), (8192, 14.86e12, 0.6)]
    )
    assert rate == pytest.approx(14.86e12)
    assert spread == pytest.approx(0.6)
    assert probe_n == 8192

    rate2, _, probe_n2 = _select_fp32_envelope([(4096, 15.2e12, 0.3), (8192, 14.1e12, 0.5)])
    assert rate2 == pytest.approx(15.2e12) and probe_n2 == 4096

    with pytest.raises(RuntimeError):
        _select_fp32_envelope([(4096, None, 0.0), (8192, 0.0, 0.0)])


def test_nvidia_telemetry_parser_and_power_cap_notes() -> None:
    from proofline.hardware.measure_machine import (
        _build_calibration_notes,
        _parse_nvidia_smi_telemetry,
    )

    sample = "149.65, 150.00, 150.00, 100.00, 150.00, 1076, 1695, 6251, 68, Active, Not Active, Not Active"
    tel = _parse_nvidia_smi_telemetry(sample)
    assert tel is not None
    assert tel["power_draw_w"] == 149.65
    assert tel["power_limit_w"] == 150.0
    assert tel["sm_clock_mhz"] == 1076.0
    assert tel["sm_clock_max_mhz"] == 1695.0
    assert tel["sustained_clock_ratio"] == pytest.approx(1076.0 / 1695.0, rel=1e-3)
    assert tel["sw_power_cap_active"] is True
    assert tel["thermal_throttle_active"] is False

    notes = _build_calibration_notes(tel)
    assert len(notes) == 1 and "SW Power Cap" in notes[0] and "149.7 W / 150.0 W" in notes[0]

    # Unsupported / N/A fields degrade gracefully without raising
    na_row = "[N/A], 150.00, [N/A], [N/A], [N/A], 1200, 1695, 6251, 88, Not Active, Active, Not Active"
    tel_na = _parse_nvidia_smi_telemetry(na_row)
    assert tel_na is not None and tel_na["power_draw_w"] is None and tel_na["thermal_throttle_active"] is True
    assert any("Thermal throttling" in msg for msg in _build_calibration_notes(tel_na))
    assert _parse_nvidia_smi_telemetry("malformed,row") is None
