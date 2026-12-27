"""Dense expert products: reproduce the emitted pointer and launch contract."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    compile_constraints,
    solve_moe_grouped_gemm_schedule,
    synthesize_kernel_scaffold,
)
from proofline.config import use_config


def test_output_exchange_and_full_k_fragments_constrain_the_emitter() -> None:
    def target(kib: int) -> ConstraintIR:
        return compile_constraints(
            "h100",
            config={
                "catalogs": {
                    "architectures": {"sm90": {"max_smem_per_cta_kb": kib}},
                    "formats": {"bf16": {"storage_bytes": 1}},
                }
            },
        )

    query: dict[str, list[int]] = {
        "block_m": [64],
        "block_n": [64],
        "block_k": [16],
        "warps": [4],
        "async_stages": [1],
    }
    with use_config({"catalogs": {"nongemm": {"moe": query}}}):
        model: dict[str, Any] = solve_moe_grouped_gemm_schedule(
            device=target(6), dtype="bf16"
        )
        assert model["best_schedule"]["staged_smem_kb"] == 2
        # The dense panels fit at 4 KiB, but redistributing 64×64 BF16
        # outputs after the dot needs 8 KiB. Both reuse the same storage.
        rejected: dict[str, Any] = synthesize_kernel_scaffold(
            "moe", target(6), dtype="bf16"
        )
        assert rejected["status"] == "unplaced"
        assert "smem_cap_exceeded" in rejected["reason"]
        admitted: dict[str, Any] = synthesize_kernel_scaffold(
            "moe", target(8), dtype="bf16"
        )
    assert admitted["domain"]["operand_bytes"] == 2
    assert admitted["domain"]["traffic_operand_bytes"] == 1
    assert admitted["schedule_summary"]["staged_smem_kb"] == 8
    assert admitted["schedule_summary"]["est_regs_per_thread"] == 44 + 32 + 8


def test_explicit_moe_policy_respects_triton_fragment_ownership() -> None:
    axes: dict[str, list[int]] = {
        "block_m": [16],
        "block_n": [16],
        "block_k": [24, 16],
        "warps": [4, 2],
        "async_stages": [1],
    }
    with use_config({"catalogs": {"nongemm": {"moe": axes}}}):
        analytical: dict[str, Any] = solve_moe_grouped_gemm_schedule(
            device="h100", hidden_dim=96, ffn_dim=144
        )
        dense: dict[str, Any] = synthesize_kernel_scaffold(
            "moe", "h100", hidden_dim=96, ffn_dim=144
        )
    assert analytical["best_schedule"]["BLOCK_K"] == 24
    assert analytical["best_schedule"]["num_warps"] == 4
    assert dense["schedule_summary"]["BLOCK_K"] == 16
    assert dense["schedule_summary"]["num_warps"] == 2
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"supports_bf16": False}}}}
    )
    unsupported: dict[str, Any] = synthesize_kernel_scaffold(
        "moe", target, dtype="bf16"
    )
    assert unsupported["status"] == "unplaced" and "BF16" in unsupported["reason"]


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_routed_dense_products_with_idle_expert_and_mnk_tails(
    tmp_path: Path, dtype: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA Triton runtime required")
    if dtype == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    target: ConstraintIR = compile_constraints(
        "a10g", config={"catalogs": {"formats": {dtype: {"storage_bytes": 1.0}}}}
    )
    counts: list[int] = [31, 0, 9, 3, 23]
    result: dict[str, Any] = synthesize_kernel_scaffold(
        "moe",
        target,
        dtype=dtype,
        num_experts=len(counts),
        total_tokens=33,
        top_k_experts=2,
        routing_counts=counts,
        hidden_dim=97,
        ffn_dim=151,
        max_regs_per_thread=64,
    )
    assert result["problem"]["active_experts"] == 4
    schedule: dict[str, Any] = result["schedule_summary"]
    assert schedule["BLOCK_K"] == 16
    assert schedule["staged_smem_kb"] == 1
    path: Path = tmp_path / "routed.py"
    path.write_text(result["code"], encoding="utf-8")
    module: dict[str, Any] = runpy.run_path(str(path))
    offsets: list[int] = [0]
    experts: list[int] = []
    starts: list[int] = []
    for expert, count in enumerate(counts):
        for start in range(0, count, schedule["BLOCK_M"]):
            experts.append(expert)
            starts.append(offsets[-1] + start)
        offsets.append(offsets[-1] + count)
    metadata: list[Any] = [
        torch.tensor(values, device="cuda", dtype=torch.int32)
        for values in (offsets, experts, starts)
    ]
    precision: Any = torch.bfloat16 if dtype == "bf16" else torch.float16
    generator: Any = torch.Generator(device="cuda").manual_seed(941)
    for k, n in [(97, 302), (151, 97)]:
        # Small integers give an exact FP32 reference. Reuse two persistent
        # CTAs over several experts and both projections of the same block.
        x: Any = torch.randint(
            -3, 4, (sum(counts), k), device="cuda", generator=generator
        ).to(precision)
        w: Any = torch.randint(
            -3, 4, (len(counts), k, n), device="cuda", generator=generator
        ).to(precision)
        y: Any = module["launch_proofline_moe_grouped_gemm"](x, w, *metadata, 2)
        expected: Any = torch.cat(
            [
                x[offsets[e] : offsets[e + 1]].float() @ w[e].float()
                for e in range(len(counts))
            ]
        ).to(precision)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
