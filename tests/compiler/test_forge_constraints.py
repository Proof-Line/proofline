"""The starter-code boundary distinguishes selected schedules from editable examples."""

from __future__ import annotations

import ast
import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    auto_optimize_operator,
    compare_host_device_stacks,
    compile_constraints,
    forge_iterate,
    format_forge_report,
    plan_launch_strategy,
    synthesize_kernel_scaffold,
)
from proofline.config import use_config

_TINY: dict[str, Any] = {"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 0.5}}}}


@pytest.mark.parametrize(
    "family",
    ["gemm", "fused_mlp", "attention", "moe", "reduction", "recurrent_megakernel"],
)
def test_empty_domain_has_diagnostics_instead_of_a_placeholder(family: str) -> None:
    target: ConstraintIR = compile_constraints("h100", config=_TINY)
    report: dict[str, Any] = synthesize_kernel_scaffold(family, target)
    assert report["status"] == "unplaced"
    assert report["constraint_revision"] == target.revision()
    assert report["code"] is report["launch_plan"] is report["estimate_scope"] is None
    assert report["schedule_summary"] == {}
    assert report["problem"] and report["n_feasible"] == 0
    if family in ("gemm", "fused_mlp"):
        # Inverse allocation exhausts the resource before a stage is generated.
        domain: dict[str, Any] = report["domain"]
        assert domain["physical"]["shared_bytes_per_cta"] == 0
        assert domain["slice"]["status"] == "shared_memory"
        assert domain["windows"] == report["n_candidates_evaluated"] == 0
    else:
        assert report["n_candidates_evaluated"] == sum(report["rejection_histogram"].values())
    text: str = format_forge_report(report)
    assert f"No feasible {family} schedule" in text
    assert "exec_floor=" not in text
    assert all(f"{key}={count}" in text for key, count in report["rejection_histogram"].items())


def test_overrides_preserve_editing_but_only_price_an_admitted_base() -> None:
    overrides: dict[str, int] = {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 16}
    tiny: ConstraintIR = compile_constraints("h100", config=_TINY)
    starter: dict[str, Any] = synthesize_kernel_scaffold("gemm", tiny, config_overrides=overrides)
    assert starter["status"] == "override"
    assert starter["launch_plan"] is starter["estimate_scope"] is None
    assert starter["static_audit"]["smem_within_cta_cap"] is None
    assert "Explicit starter override" in format_forge_report(starter)
    ast.parse(starter["code"])
    assert "'BLOCK_M': 16" in starter["code"]
    assert starter["code"].count("triton.Config(") == 1
    cuda: dict[str, Any] = synthesize_kernel_scaffold("gemm", tiny, backend="cuda")
    assert cuda["code"] is None
    edited: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", "h100", backend="cuda", config_overrides=overrides
    )
    assert edited["status"] == "override"
    assert edited["launch_plan"] and edited["estimate_scope"] == "base_schedule"
    assert "Starter tile: BM=16" in edited["code"]
    assert "estimates refer to the base schedule" in format_forge_report(edited)


def test_detached_target_drives_all_forge_queries_and_prices() -> None:
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"formats": {"bf16": {"aliases": ["lab-bf16"]}}}}
    )
    with use_config(_TINY):
        scaffold: dict[str, Any] = synthesize_kernel_scaffold("gemm", target, dtype="lab-bf16")
        assert scaffold["status"] == "scheduled"
        assert "exec_floor=" in format_forge_report(scaffold)
        for report in (
            scaffold,
            scaffold["launch_plan"],
            plan_launch_strategy(1.0, target),
            compare_host_device_stacks(1.0, target, dtype="lab-bf16"),
            forge_iterate(1.0, target),
        ):
            assert report["constraint_revision"] == target.revision()
        assert synthesize_kernel_scaffold("gemm", "h100")["status"] == "unplaced"
        with pytest.raises(ValueError, match="No feasible gemm schedule.*shared_memory"):
            auto_optimize_operator({"mode": "family", "family": "gemm"}, "h100")


def test_forced_odd_split_uses_its_own_workspace_and_masks_tail(tmp_path: Path) -> None:
    options: dict[str, Any] = {
        "modes": ["split_k_two_stage"],
        "tiles": [[32, 64]],
        "block_k": [32],
        "warps": [4],
        "split_k": [3],
        "async_stages": [2],
    }
    with use_config({"catalogs": {"schedules": {"gemm": options}}}):
        report: dict[str, Any] = synthesize_kernel_scaffold(
            "gemm", "a10g", m=77, n=137, k=231, batch=6, dtype="bf16"
        )
    assert report["status"] == "scheduled"
    assert report["domain"]["backend"] == "triton"
    assert report["domain"]["slice"]["workspace_bytes"] == 3 * 6 * 77 * 137 * 4
    code: str = report["code"]
    assert "c.sum(dim=0)" in code and "tl.atomic_add" not in code
    assert {row["SPLIT_K"] for row in report["narrowed_autotune_configs"]} == {3}
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.version.hip or not torch.cuda.is_bf16_supported():
        return
    path: Path = tmp_path / "odd_split.py"
    path.write_text(code, encoding="utf-8")
    module: dict[str, Any] = runpy.run_path(str(path))
    # Integer input makes any dropped or double-counted fragment observable.
    x = (torch.arange(77 * 231, device="cuda") % 5 - 2).reshape(77, 231).bfloat16()
    w = (torch.arange(231 * 137, device="cuda") % 7 - 3).reshape(231, 137).bfloat16()
    left = torch.stack((x, -x)).unsqueeze(1)
    right = torch.stack((w, -w, 2 * w)).unsqueeze(0)
    for a, b in ((x, w), (left, w), (left, right)):
        actual = module["launch_proofline_gemm"](a, b)
        torch.testing.assert_close(actual, a @ b, rtol=0, atol=0)


def test_split_workspace_reuses_one_allocation_as_the_live_shape_grows(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.version.hip or not torch.cuda.is_bf16_supported():
        pytest.skip("This launcher targets a CUDA device with BF16 dot support")
    axes: dict[str, Any] = {
        "modes": ["split_k_two_stage"],
        "tiles": [[16, 16]],
        "block_k": [16],
        "warps": [2],
        "split_k": [3],
        "async_stages": [1],
    }
    limit: int = 3 * 2 * 13 * 19 * 4
    with use_config({"catalogs": {"schedules": {"gemm": axes}}}):
        study: dict[str, Any] = synthesize_kernel_scaffold(
            "gemm", "a10g", batch=2, m=13, n=19, k=131, dtype="bf16", max_workspace_bytes=limit
        )
    assert study["schedule_summary"]["workspace_bytes"] == limit
    path: Path = tmp_path / "partial_planes.py"
    path.write_text(study["code"], encoding="utf-8")
    program: dict[str, Any] = runpy.run_path(str(path))
    launch: Any = program["launch_proofline_gemm"]
    kernel: Any = program["proofline_gemm_kernel"]
    buffers: list[Any] = []

    class ObservedKernel:
        def __getitem__(self, grid: Any) -> Any:
            def invoke(*args: Any, **kwargs: Any) -> Any:
                buffers.append(args[2])
                return kernel[grid](*args, **kwargs)

            return invoke

    launch.__globals__["proofline_gemm_kernel"] = ObservedKernel()
    # Planned shape, broadcast batch tail, row tail, and a single row wider
    # than all 494 output cells the workspace can store across three planes.
    for batch, rows, cols, grids in [(2, 13, 19, 1), (5, 13, 19, 3), (1, 35, 19, 2), (1, 2, 577, 4)]:
        buffers.clear()
        a = (torch.arange(batch * rows * 131, device="cuda") % 5 - 2).reshape(batch, rows, 131)
        b = (torch.arange(cols * 131, device="cuda") % 7 - 3).reshape(cols, 131).T
        actual = launch(a.bfloat16(), b.bfloat16())
        torch.testing.assert_close(actual, (a.float() @ b.float()).bfloat16(), rtol=0, atol=0)
        assert len(buffers) == grids
        assert {buf.shape[0] for buf in buffers} == {3}
        assert len({buf.data_ptr() for buf in buffers}) == 1
        assert all(buf.untyped_storage().nbytes() == limit for buf in buffers)


def test_single_named_epilogue_is_one_operation() -> None:
    report: dict[str, Any] = synthesize_kernel_scaffold("gemm", "a10g", epilogue_ops="bias")
    assert "bias: torch.Tensor" in report["code"]
    assert report["code"].count("acc = acc + bias[None, :]") == 1


@pytest.mark.parametrize("split", [1, 3])
def test_ordered_bias_belongs_to_the_complete_dot(tmp_path: Path, split: int) -> None:
    report: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm",
        "a10g",
        m=77,
        n=137,
        k=231,
        batch=6,
        dtype="bf16",
        epilogue_ops=["relu", "bias", "relu", "bias"],
        config_overrides={
            "BLOCK_M": 32,
            "BLOCK_N": 64,
            "BLOCK_K": 32,
            "num_warps": 4,
            "num_stages": 2,
            "split_k": split,
            "persistent": split == 1,
        },
    )
    code: str = report["code"]
    kernel, launcher = code.split("def launch_proofline_gemm")
    assert "bias: torch.Tensor" in launcher
    if split == 1:
        assert kernel.count("tl.load(bias_cols") == 1
        assert kernel.count("acc = acc + bias[None, :]") == 2
    else:
        assert "bias_ptr" not in kernel
        assert launcher.index("c.sum(dim=0)") < launcher.index("torch.relu(c)")
        assert launcher.count("c = c + bias") == 2
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.version.hip or not torch.cuda.is_bf16_supported():
        return
    path: Path = tmp_path / "ordered.py"
    path.write_text(code, encoding="utf-8")
    launch = runpy.run_path(str(path))["launch_proofline_gemm"]
    # Transposed inputs and disjoint broadcast axes give six output matrices.
    a = (
        (torch.arange(2 * 231 * 77, device="cuda") % 5 - 2)
        .reshape(2, 1, 231, 77)
        .transpose(-1, -2)
        .bfloat16()
    )
    b = (
        (torch.arange(3 * 137 * 231, device="cuda") % 7 - 3)
        .reshape(1, 3, 137, 231)
        .transpose(-1, -2)
        .bfloat16()
    )
    # Slice after casting to retain non-unit column stride and nonzero offset.
    bias = (torch.arange(6 * 137 * 2, device="cuda") % 11 - 5).float().reshape(2, 3, 137, 2)[..., 1]
    for x, w, offset in (
        (a[0, 0], b[0, 0], bias[0, 0]),
        (a, b, bias),
        (a, b, bias[:1, :, None, :]),
    ):
        actual = launch(x, w, offset)
        column = offset.unsqueeze(-2) if offset.ndim == actual.ndim - 1 else offset
        expected = ((x.float() @ w.float()).relu() + column).relu() + column
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


def test_register_ceilings_reach_the_compiler_and_respect_its_abi() -> None:
    target: ConstraintIR = compile_constraints("a10g")
    ordinary: dict[str, Any] = synthesize_kernel_scaffold("gemm", target)
    assert ordinary["maxnreg"] is None and "maxnreg=" not in ordinary["code"]
    restricted: dict[str, Any] = synthesize_kernel_scaffold("gemm", target, max_regs_per_thread=67)
    assert restricted["requested_max_regs"] == 67 and restricted["maxnreg"] == 64
    assert "maxnreg=64" in restricted["code"]
    for row in restricted["narrowed_autotune_configs"]:
        assert row["maxnreg"] == target.register_capacity(
            row["num_warps"], max_quantized_registers=67
        )
    cuda: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", target, backend="cuda", max_regs_per_thread=67
    )
    assert "__maxnreg__(64)" in cuda["code"] and "__launch_bounds__" not in cuda["code"]
    tiny: dict[str, Any] = synthesize_kernel_scaffold("gemm", target, max_regs_per_thread=16)
    assert tiny["status"] == "unplaced" and tiny["code"] is None
    assert "CUDA ABI minimum" in tiny["reason"]


def test_fx_register_ceiling_is_selected_per_physical_launch(tmp_path: Path) -> None:
    import torch

    from proofline import lower_fx_module_to_triton

    class Row(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.softmax(-1)

    target: ConstraintIR = compile_constraints(
        "a10g",
        config={
            "catalogs": {
                "devices": {"a10g": {"smem_per_sm_kb": 1}},
                "architectures": {"sm86": {"max_regs_per_thread_hw": 64}},
            }
        },
    )
    model = Row()
    x = torch.randn(16, 4096)
    result: dict[str, Any] = lower_fx_module_to_triton(model, x, target, dtype="fp32")
    launch: dict[str, Any] = result["kernels"][0]["sample_dispatch"]
    assert launch["warps"] == 1 and launch["maxnreg"] == 64
    assert "maxnreg=64" in result["combined_code"]
    assert launch["block"] == 1024
    assert result["kernels"][0]["vector_domain"]["adjustment"] == "registers"
    with use_config({"defaults": {"schedule": {"max_regs": 16}}}):
        rejected: dict[str, Any] = lower_fx_module_to_triton(model, x, target, dtype="fp32")
    assert rejected["kernels"][0]["sample_dispatch"]["route"] == "reference"
    assert "CUDA ABI minimum" in rejected["kernels"][0]["fallback_reason"]
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.version.hip:
        return
    path = tmp_path / "capped.py"
    path.write_text(result["combined_code"], encoding="utf-8")
    ns = runpy.run_path(str(path))
    actual = ns["run_fused_module"](model, x.cuda())
    torch.testing.assert_close(actual, model(x.cuda()))
    # The stitched ABI is an inference entry. Training runs the live module.
    actual = ns["run_fused_module"](model.eval(), x.cuda())
    torch.testing.assert_close(actual, model(x.cuda()))
    kernel = next(v for key, v in ns.items() if key.endswith("_kernel"))
    (image,) = kernel.device_caches[torch.cuda.current_device()][0].values()
    assert image.n_regs <= 64
    assert target.evaluate_launch(
        image.metadata.num_warps * 32, image.n_regs, image.metadata.shared
    )["feasible"]


def test_register_pool_can_tighten_a_team_even_at_the_normal_per_thread_limit() -> None:
    target: ConstraintIR = compile_constraints(
        "a10g", config={"catalogs": {"architectures": {"sm86": {"max_regs_per_cta_hw": 4096}}}}
    )
    assert target.limits.max_registers_per_thread == 255
    assert target.register_capacity(2) == 64
    with use_config({"catalogs": {"schedules": {"gemm": {"warps": [2]}}}}):
        starter: dict[str, Any] = synthesize_kernel_scaffold("gemm", target, m=64, n=128, k=512)
    assert starter["status"] == "scheduled"
    assert starter["maxnreg"] == 64
    assert "maxnreg=64" in starter["code"]
