"""A scheduled launch is bound to the captured target, including after reload."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline import prove_schedule_z3, solve_gemm_schedule, use_config
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.scheduling.gemm_domain import prepare_gemm_planner


def test_replay_preserves_aliases_carveout_and_exhaustive_search(
    tmp_path: Path,
) -> None:
    config: Path = tmp_path / "device.toml"
    config.write_text(
        """version = 1
[catalogs.devices.lab]
extends = "h100"
smem_per_sm_kb = 32
[catalogs.architectures.sm90]
max_threads_per_cta = 128
[catalogs.architectures.sm90.mma_atoms]
bf16 = ["lab-mma", 16, 16, 64]
[catalogs.formats.bf16]
aliases = ["bfloat16", "lab-bf16"]
""",
        encoding="utf-8",
    )
    args: tuple[int, int, int] = (256, 128, 512)
    with use_config(config):
        target: ConstraintIR = compile_constraints("lab")
        live: dict[str, Any] = solve_gemm_schedule(*args, dtype="lab-bf16", device="lab")
        assert live["constraint_revision"] == target.revision()
        assert live["best_schedule"]["mma_instruction"] == "lab-mma"
        assert live["best_schedule"]["num_warps"] <= 4
        assert live["best_schedule"]["smem_limit_per_cta_kb"] == 32
        assert live["best_schedule"]["BLOCK_K"] % 64 == 0
        domain: dict[str, Any] = prove_schedule_z3(*args, dtype="lab-bf16", device="lab")
        assert domain["n_domain_candidates"] > 0
    saved: Path = tmp_path / "physical.json"
    saved.write_text(json.dumps(target.to_dict(), allow_nan=False), encoding="utf-8")
    config.unlink()

    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [
            sys.executable,
            "-m",
            "proofline.cli",
            "schedule",
            "gemm",
            "--constraints",
            str(saved),
            "--m",
            "256",
            "--n",
            "128",
            "--k",
            "512",
            "--dtype",
            "lab-bf16",
            "--json",
            "--z3",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    detached: dict[str, Any] = json.loads(proc.stdout)
    assert detached.pop("z3_certificate") == domain
    # Only the human pipeline template is external presentation metadata.
    detached.pop("pipeline_isa_note")
    live.pop("pipeline_isa_note")
    assert detached == json.loads(json.dumps(live))


@pytest.mark.parametrize("dtype", ["torch.bfloat16", "int8", "float32"])
def test_prepared_and_live_gemm_choose_identical_tiles(dtype: str) -> None:
    from proofline.hardware.devices import GPU_PRESETS

    target: ConstraintIR = compile_constraints("h100")
    assert prepare_gemm_planner(target, dtype) is prepare_gemm_planner(GPU_PRESETS["h100"], dtype)
    full: dict[str, Any] = solve_gemm_schedule(1, 16, 128, device=target, dtype=dtype)
    with use_config({"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 1.0}}}}):
        reduced: dict[str, Any] = solve_gemm_schedule(1, 16, 128, device="h100", dtype=dtype)
        assert reduced["n_feasible"] == 0
        assert full["n_feasible"] > 0
        assert full == solve_gemm_schedule(1, 16, 128, device=target, dtype=dtype)


def test_fx_never_emits_an_unpriced_fp8_scale_projection() -> None:
    import torch
    from torch import nn

    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton

    class Product(nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.relu(x @ w)

    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 4.0}}}}
    )
    image: ConstraintIR = ConstraintIR.from_dict(target.to_dict())
    args: tuple[torch.Tensor, torch.Tensor] = torch.randn(256, 64), torch.randn(64, 128)
    model: nn.Module = Product()
    standard: dict[str, Any] = lower_fx_module_to_triton(model, args, gpu=image, dtype="bf16")
    assert standard["constraint_revision"] == target.revision()
    assert standard["summary"]["n_triton_kernels"] == 1
    assert "num_stages=1" in standard["combined_code"]
    # A ShapeProp FP32 example may be used directly, even though we are
    # compiling a BF16 deployment. Check both memory footprints.
    launches: dict[str, dict[str, int]] = standard["kernels"][0]["launches"]
    assert standard["kernels"][0]["sample_dispatch"] == {
        "dtype": "torch.float32",
        "route": "triton",
    }
    assert launches["torch.bfloat16"]["n"] > launches["torch.float32"]["n"]
    for key, width in (("torch.bfloat16", 2), ("torch.float32", 4)):
        launch: dict[str, int] = launches[key]
        scratch: int = (launch["m"] + launch["n"]) * launch["k"] * launch["stages"] * width
        assert image.evaluate_launch(launch["warps"] * 32, 1, scratch)["feasible"]
    # Fixed scale columns require BLOCK_N=128. No allowed tile fits; all
    # operands and epilogue steps remain visible in the reference program.
    narrow: dict[str, Any] = lower_fx_module_to_triton(
        model, args, gpu=image, dtype="bf16", fuse_fp8_epilogue=True
    )
    assert narrow["summary"]["n_triton_kernels"] == 0
    assert narrow["summary"]["n_fallback_ops"] == 2
    assert "No feasible" in narrow["kernels"][0]["fallback_reason"]
    assert narrow["cpu_semantic_parity"]["verified"]
    assert "tl.dot" not in narrow["combined_code"]


@pytest.mark.parametrize(
    ("device", "dtype", "fp8", "overlay", "expected"),
    [
        ("a10g", "bf16", True, {}, "fp8e4nv"),
        ("h100", "bf16", True, {"supports_fp8": False}, "FP8"),
        ("t4", "bf16", False, {}, "BF16"),
        ("t4", "tf32", False, {}, "TF32"),
        ("h100", "bf16", True, {}, ""),
        ("a10g", "bf16", False, {}, ""),
    ],
)
def test_fx_admits_actual_gemm_instruction_and_epilogue(
    device: str,
    dtype: str,
    fp8: bool,
    overlay: dict[str, bool],
    expected: str,
) -> None:
    import torch

    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton

    class Product(torch.nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.relu(x @ w)

    target: ConstraintIR = compile_constraints(
        device, config={"catalogs": {"devices": {device: overlay}}}
    )
    x: torch.Tensor = torch.randn(256, 128)
    w: torch.Tensor = torch.randn(128, 256)
    result: dict[str, Any] = lower_fx_module_to_triton(
        Product(), (x, w), target, dtype=dtype, fuse_fp8_epilogue=fp8
    )
    assert result["cpu_semantic_parity"]["verified"]
    if expected:
        assert result["summary"]["n_fallback_ops"] == 2
        assert expected in result["kernels"][0]["fallback_reason"]
        assert result["kernels"][0]["sample_dispatch"]["route"] == "reference"
        assert "tl.dot" not in result["combined_code"]
        assert "tl.float8e4nv" not in result["combined_code"]
    else:
        assert result["summary"]["n_triton_kernels"] == 1
        assert ("tl.float8e4nv" in result["combined_code"]) == fp8


def test_fx_row_accounts_for_reserved_shared_bytes() -> None:
    import torch

    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton

    class Row(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.softmax(x, dim=-1)

    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 1.0}}}}
    )
    assert target.evaluate_launch(256, 1, 32)["feasible"] is False
    result: dict[str, Any] = lower_fx_module_to_triton(
        Row(), torch.randn(16, 4096), target, dtype="fp32"
    )
    assert result["cpu_semantic_parity"]["verified"]
    assert "num_warps=1" in result["combined_code"]
    assert result["kernels"][0]["sample_dispatch"]["warps"] == 1


def test_fx_stitched_fallback_obeys_the_input_type_guard(tmp_path: Path) -> None:
    import runpy

    import torch

    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton

    pytest.importorskip("triton")

    class Gate(torch.nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.relu(x @ w + x)

    # This profile fits the BF16 tile, but every FP32 tile exceeds its
    # allowance. Replay the FP32 sample on CPU through the emitted program.
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 2.5}}}}
    )
    args: tuple[torch.Tensor, torch.Tensor] = torch.randn(256, 64), torch.randn(64, 64)
    model: torch.nn.Module = Gate()
    result: dict[str, Any] = lower_fx_module_to_triton(model, args, target, dtype="bf16")
    entry: dict[str, Any] = result["kernels"][0]
    assert set(entry["launches"]) == {"torch.bfloat16"}
    assert entry["sample_dispatch"]["route"] == "reference"
    assert "No feasible" in entry["sample_dispatch"]["reason"]
    path: Path = tmp_path / "materialized.py"
    path.write_text(result["combined_code"], encoding="utf-8")
    namespace: dict[str, Any] = runpy.run_path(str(path))
    actual: torch.Tensor = namespace["run_fused_module"](model, *args)
    torch.testing.assert_close(actual, model(*args), rtol=0, atol=0)

    # The next half-KiB admits one FP32 16x16x16 stage and the
    # allocator's 1024-byte CTA reservation on exactly two warps.
    larger: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 3.0}}}}
    )
    raised: dict[str, Any] = lower_fx_module_to_triton(model, args, larger, dtype="bf16")
    launch: dict[str, int] = raised["kernels"][0]["launches"]["torch.float32"]
    assert (launch["m"] + launch["n"]) * launch["k"] * launch["stages"] * 4 == 2048
    assert launch["warps"] <= 2
    assert raised["kernels"][0]["sample_dispatch"]["route"] == "triton"


def test_fx_stages_real_pointer_width_but_keeps_modeled_traffic() -> None:
    import torch

    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton

    class Product(torch.nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.relu(x @ w)

    def bind(width: int) -> ConstraintIR:
        return compile_constraints(
            "h100",
            config={
                "catalogs": {
                    "devices": {"h100": {"smem_per_sm_kb": 4.0}},
                    "formats": {"fp32": {"storage_bytes": width}},
                }
            },
        )

    args: tuple[torch.Tensor, torch.Tensor] = (
        torch.randn(256, 128),
        torch.randn(128, 256),
    )
    # Price all stored FP32 values at a hypothetical 1 B or 8 B. The
    # generated tl.load sees 4 B pointers and the same 4 KiB carveout.
    feasible: list[int] = []
    for width in (1, 4, 8):
        environment: ConstraintIR = bind(width)
        assert environment.profile.storage_bytes("fp32") == width
        plan: dict[str, Any] = solve_gemm_schedule(256, 256, 128, device=environment, dtype="fp32")
        feasible.append(plan["n_feasible"])
        report: dict[str, Any] = lower_fx_module_to_triton(
            Product(), args, environment, dtype="fp32", verify_cpu=False
        )
        entry: dict[str, Any] = report["kernels"][0]
        assert entry["sample_dispatch"]["route"] == "triton"
        tile: dict[str, int] = entry["launches"]["torch.float32"]
        staged: int = (tile["m"] + tile["n"]) * tile["k"] * tile["stages"] * 4
        assert environment.evaluate_launch(tile["warps"] * 32, 1, staged)["feasible"]
        assert entry["hbm_fused_bytes"] == width * (2 * 256 * 128 + 256 * 256)
    assert feasible[0] > feasible[1] > feasible[2]
