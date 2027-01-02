"""Pure-CPU (0-GPU) verification of the 0-LLM Gated DeltaNet WY Synthesizer."""

from __future__ import annotations

import ast
from pathlib import Path
import pytest

from proofline.hardware.triton_judge import judge_triton_file
from proofline.synthesis.deltanet_wy_synth import (
    enumerate_deltanet_schedules,
    synthesize_deltanet_module,
    synthesize_deltanet_zero_llm,
)

_P7_REF_SRC = '''
import math, torch

def gated_deltanet_fwd(q, k, v, beta, g, scale=None):
    B, H, S, D = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    qf, kf, vf, bf, gf = q.float() * scale, k.float(), v.float(), beta.float(), g.float()
    out = torch.empty((B, H, S, D), dtype=torch.float32, device=q.device)
    state = torch.zeros((B, H, D, D), dtype=torch.float32, device=q.device)
    for t in range(S):
        state = state * torch.exp(gf[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        kt = kf[:, :, t]
        v_old = torch.matmul(kt.unsqueeze(-2), state).squeeze(-2)
        delta = bf[:, :, t].unsqueeze(-1) * (vf[:, :, t] - v_old)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, t] = torch.matmul(qf[:, :, t].unsqueeze(-2), state).squeeze(-2)
    return out.to(q.dtype)
'''


def test_deltanet_wy_synthesizer_emits_valid_ast_without_triton() -> None:
    scheds = enumerate_deltanet_schedules()
    assert len(scheds) >= 2
    ast.parse(synthesize_deltanet_module(scheds[0]))


def test_zero_llm_deltanet_wy_synthesizer_passes_triton_judge_on_pure_cpu(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    res = synthesize_deltanet_zero_llm(d=64, gpu_preset="rtx5090", max_survivors=4, out_dir=tmp_path / "dn")
    assert res["total_candidates"] >= 2
    assert res["survivors"], f"No Pareto survivors: {res}"
    best = res["best_zero_gpu_candidate"]
    assert best is not None and best["ok"] is True
    assert (best["n_spills"] or 0) == 0

    ref_p = tmp_path / "p7_ref.py"
    ref_p.write_text(_P7_REF_SRC, encoding="utf-8")
    inputs_expr = (
        "(torch.randn(1, 2, 77, 32, dtype=torch.bfloat16) * 0.4,"
        " torch.nn.functional.normalize(torch.randn(1, 2, 77, 32), dim=-1).to(torch.bfloat16),"
        " torch.randn(1, 2, 77, 32, dtype=torch.bfloat16) * 0.4,"
        " torch.rand(1, 2, 77) * 1.5 + 0.1,"
        " torch.where(torch.arange(77).view(1, 1, 77) % 19 == 7, torch.full((1, 2, 77), -100.0), -torch.rand(1, 2, 77) * 0.25))"
    )
    j = judge_triton_file(
        Path(best["path"]),
        ref_path=ref_p,
        fn_name="gated_deltanet_fwd",
        inputs_expr=inputs_expr,
        gpu_preset="rtx5090",
    )
    assert j["ready_for_gpu"] is True, f"Synthesized P7 DeltaNet failed triton_judge: {j}"
    assert j["dynamic_and_ptx"]["triton_kernel_simulated"] is True
