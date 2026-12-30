"""Stock RTX 5090 D V2 calibration and device identity."""

import pytest
import torch

from proofline.compiler.advisor import _resolve_gpu_arg
from proofline.experiments.measurement.device import _gpu_devices_match
from proofline.hardware.devices import GPU_PRESETS


def test_rtx5090dv2_rates():
    spec = GPU_PRESETS["rtx5090dv2"]
    measured = GPU_PRESETS["rtx5090dv2_measured"]
    assert (spec.arch, spec.sm_count, spec.vram_gb, spec.BW) == ("sm120", 170, 24, 1344e9)
    assert (measured.vram_gb, measured.BW) == (23.86, 1173.56e9)
    assert measured.peak_flops("bf16") == 226.30e12
    assert measured.peak_flops("fp16") == 213.77e12
    assert measured.peak_flops("fp32") == 72.88e12
    assert measured.peak_flops("mxfp8") == 554.51e12
    assert measured.peak_flops("fp8") == spec.peak_flops("fp8")
    assert measured.peak_flops("nvfp4") == spec.peak_flops("nvfp4")
    assert measured.interconnect_bw_gbs == spec.interconnect_bw_gbs


@pytest.mark.parametrize(
    "model, is_dv2",
    [
        ("RTX 5090 D V2", True),
        ("RTX 5090D v2", True),
        ("RTX5090DV2", True),
        ("RTX 5090 DV2", True),
        ("RTX 5090-D-V2", True),
        ("RTX 5090", False),
        ("RTX 5090 D", False),
        ("RTX 5090 V2", False),
        ("RTX 5090 D V20", False),
        ("RTX 5090 (RTX 4090 D V2)", False),
    ],
)
def test_rtx5090dv2_identity(monkeypatch, model, is_dv2):
    name = f"NVIDIA GeForce {model}"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: name)
    expected = "rtx5090dv2_measured" if is_dv2 else "rtx5090_measured"
    assert _resolve_gpu_arg("auto") is GPU_PRESETS[expected]
    for key in ("rtx5090dv2", "rtx5090dv2_measured"):
        assert _gpu_devices_match(GPU_PRESETS[key].name, name) is is_dv2
