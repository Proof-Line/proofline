"""Planner and source emitter agree on the selected launch, independent of text reports."""

from __future__ import annotations

from typing import Any

import pytest

from proofline._native.codegen import FxGemmLaunch
from proofline.compiler.lowering.gemm import _choose_gemm_tile
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.scheduling.schedule_solver import solve_gemm_schedule


@pytest.mark.parametrize("shape", [(1, 16, 128), (123, 789, 57), (4096, 4096, 128)])
def test_fx_gemm_respects_native_ranking_and_fp8_scale_boundary(
    shape: tuple[int, int, int],
) -> None:
    m: int
    n: int
    k: int
    m, n, k = shape
    device: GPU = GPU_PRESETS["h100"]
    best: dict[str, Any] = solve_gemm_schedule(
        m,
        n,
        k,
        batch=1,
        dtype="bf16",
        device=device,
        backend="triton",
        allow_split_k=False,
    )["best_schedule"]
    launch: FxGemmLaunch = _choose_gemm_tile(m, n, k, "bf16", device, False)
    assert (launch.m, launch.n, launch.k, launch.warps, launch.stages) == tuple(
        best[field] for field in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages")
    )
    fp8: FxGemmLaunch = _choose_gemm_tile(m, n, k, "bf16", device, True)
    assert fp8.n == min(128, max(16, 1 << (n - 1).bit_length()))
    # FP8's one-writer rule changes the output tile. The same M/K values
    # need not win after matching the scale width and re-pricing the grid.
    from proofline.config import use_config

    requested: dict[str, Any] = {
        "tiles": [[fp8.m, fp8.n]],
        "block_k": [fp8.k],
        "modes": ["data_parallel"],
        "warps": [fp8.warps],
        "async_stages": [fp8.stages],
    }
    with use_config({"catalogs": {"schedules": {"gemm": requested}}}):
        replay: dict[str, Any] = solve_gemm_schedule(
            m, n, k, dtype="bf16", device=device, backend="triton"
        )
    assert replay["n_candidates_evaluated"] == replay["n_feasible"] == 1


def test_exact_fp16_portfolio_respects_literal_rounding() -> None:
    from proofline._native.engine import Compilation
    from proofline.compiler.specialization.contract import Instruction, Kernel, Site
    from proofline.compiler.specialization.planning import compile_sites

    def expression(value: float, line: int) -> Site:
        program: tuple[Instruction, ...] = (
            Instruction("constant", literal=value),
            Instruction("add", (0, 1)),
            Instruction("relu", (2,)),
        )
        return Site(Kernel("pointwise", ("x",), program), 0, 1, line, 1, "x")

    rounded: Site = expression(0.1, 4)
    exact: Site = expression(0.125, 6)
    result: Compilation = compile_sites(
        [rounded, exact],
        (1, 128),
        target=GPU_PRESETS["h100"],
        backend="cuda",
        dtype="fp16",
        semantics="exact",
        mode="hybrid",
        dynamic=True,
        profile=None,
    )
    assert f"dispatch_{exact.symbol}" in result.source
    assert f"dispatch_{rounded.symbol}" not in result.source
    assert result.decisions[1].variants
    assert not result.decisions[0].variants
    assert "representable" in result.decisions[0].reason


def test_fx_query_restrictions_intersect_the_epilogue_owner() -> None:
    from proofline import use_config

    config: dict[str, Any] = {"fx_tile": [16, 32, 16], "fx_warps": 2, "fx_stages": 5}
    with use_config({"catalogs": {"tuning": {"default": config}}}):
        device: GPU = GPU_PRESETS["h100"]
        plan: FxGemmLaunch = _choose_gemm_tile(64, 128, 512, "bf16", device, False)
        assert (plan.m, plan.n, plan.k, plan.warps, plan.stages) == (16, 32, 16, 2, 5)
        with pytest.raises(ValueError, match="No feasible"):
            _choose_gemm_tile(64, 128, 512, "bf16", device, True)
        with (
            use_config({"catalogs": {"schedules": {"gemm": {"warps": [1]}}}}),
            pytest.raises(ValueError, match="outside the GEMM policy"),
        ):
            _choose_gemm_tile(64, 128, 512, "bf16", device, False)
