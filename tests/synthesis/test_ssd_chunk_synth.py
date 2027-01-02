"""Pure-CPU (0-GPU) verification of the 0-LLM Chunked Gated Linear Attention / SSD synthesizer."""

from __future__ import annotations

import ast
from pathlib import Path
import pytest

from proofline.hardware.triton_judge import judge_triton_file
from proofline.synthesis.ssd_chunk_synth import (
    enumerate_ssd_schedules,
    synthesize_ssd_module,
    synthesize_ssd_zero_llm,
)

_P6_REF_SRC = '''
import math, torch

def gated_linear_attention(q, k, v, g, scale=None):
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(DK)
    qf, kf, vf, gf = q.float() * scale, k.float(), v.float(), g.float()
    out = torch.empty((B, H, S, DV), dtype=torch.float32, device=q.device)
    state = torch.zeros((B, H, DK, DV), dtype=torch.float32, device=q.device)
    for t in range(S):
        decay = torch.exp(gf[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        state = state * decay + kf[:, :, t].unsqueeze(-1) * vf[:, :, t].unsqueeze(-2)
        out[:, :, t] = torch.matmul(qf[:, :, t].unsqueeze(-2), state).squeeze(-2)
    return out.to(q.dtype)
'''


def test_ssd_synthesizer_emits_valid_ast_without_triton() -> None:
    scheds = enumerate_ssd_schedules()
    assert len(scheds) >= 4
    for s in scheds:
        ast.parse(synthesize_ssd_module(s))


def test_zero_llm_ssd_synthesizer_passes_triton_judge_on_pure_cpu(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    res = synthesize_ssd_zero_llm(dk=64, dv=64, gpu_preset="rtx5090", max_survivors=4, out_dir=tmp_path / "ssd")
    assert res["total_candidates"] >= 4
    assert res["survivors"], f"No Pareto survivors: {res}"
    best = res["best_zero_gpu_candidate"]
    assert best is not None and best["ok"] is True

    ref_p = tmp_path / "p6_ref.py"
    ref_p.write_text(_P6_REF_SRC, encoding="utf-8")
    inputs_expr = (
        "(torch.randn(1, 2, 77, 32, dtype=torch.bfloat16) * 0.4,"
        " torch.randn(1, 2, 77, 32, dtype=torch.bfloat16) * 0.4,"
        " torch.randn(1, 2, 77, 32, dtype=torch.bfloat16) * 0.4,"
        " torch.where(torch.arange(77).view(1, 1, 77) % 19 == 7, torch.full((1, 2, 77), -100.0), -torch.rand(1, 2, 77) * 0.3))"
    )
    j = judge_triton_file(
        Path(best["path"]),
        ref_path=ref_p,
        fn_name="gated_linear_attention",
        inputs_expr=inputs_expr,
        gpu_preset="rtx5090",
    )
    assert j["ready_for_gpu"] is True, f"Synthesized P6 SSD failed triton_judge: {j}"
    assert j["dynamic_and_ptx"]["triton_kernel_simulated"] is True
