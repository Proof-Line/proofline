"""Pure-CPU (0-GPU) verification of the 0-LLM Paged GQA Decode synthesizer."""

from __future__ import annotations

import ast
from pathlib import Path
import pytest

from proofline.hardware.triton_judge import judge_triton_file
from proofline.synthesis.paged_gqa_synth import (
    enumerate_paged_gqa_schedules,
    synthesize_paged_gqa_module,
    synthesize_paged_gqa_zero_llm,
)

_P5_REF_SRC = '''
import math, torch

def paged_gqa_decode(q, k_cache, v_cache, block_tables, context_lens, scale=None):
    B, H_q, D = q.shape
    _, H_kv, page_size, _ = k_cache.shape
    G = H_q // H_kv
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(q)
    qf, kf, vf = q.float(), k_cache.float(), v_cache.float()
    for b in range(B):
        L = int(context_lens[b].item())
        if L <= 0:
            continue
        np = (L + page_size - 1) // page_size
        pids = [int(block_tables[b, p].item()) for p in range(np)]
        ks = kf[pids].permute(1, 0, 2, 3).reshape(H_kv, np * page_size, D)[:, :L, :]
        vs = vf[pids].permute(1, 0, 2, 3).reshape(H_kv, np * page_size, D)[:, :L, :]
        for hkv in range(H_kv):
            qg = qf[b, hkv * G : (hkv + 1) * G]
            probs = torch.softmax((qg @ ks[hkv].T) * scale, dim=-1)
            out[b, hkv * G : (hkv + 1) * G] = (probs @ vs[hkv]).to(q.dtype)
    return out
'''


def test_paged_gqa_synthesizer_emits_valid_ast_without_triton() -> None:
    scheds = enumerate_paged_gqa_schedules(max_len=8192)
    assert len(scheds) >= 10
    ast.parse(synthesize_paged_gqa_module(scheds[0]))


def test_zero_llm_paged_gqa_synthesizer_passes_triton_judge_on_pure_cpu(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    res = synthesize_paged_gqa_zero_llm(
        h_kv=8, group_size=4, page_size=16, head_dim=128, max_len=8192,
        gpu_preset="rtx5090", max_survivors=4, out_dir=tmp_path / "gqa",
    )
    assert res["total_candidates"] >= 10
    assert res["survivors"], f"No Pareto survivors: {res}"
    best = res["best_zero_gpu_candidate"]
    assert best is not None and best["ok"] is True
    assert (best["n_spills"] or 0) == 0, f"Spills in synthesized GQA kernel: {best}"

    ref_p = tmp_path / "p5_ref.py"
    ref_p.write_text(_P5_REF_SRC, encoding="utf-8")
    inputs_expr = (
        "(torch.randn(3, 8, 32, dtype=torch.bfloat16),"
        " torch.randn(10, 2, 16, 32, dtype=torch.bfloat16),"
        " torch.randn(10, 2, 16, 32, dtype=torch.bfloat16),"
        " torch.tensor([[0, 2, 4, -999], [1, 3, -999, -999], [-999, -999, -999, -999]], dtype=torch.int32),"
        " torch.tensor([37, 17, 0], dtype=torch.int32))"
    )
    j = judge_triton_file(
        Path(best["path"]),
        ref_path=ref_p,
        fn_name="paged_gqa_decode",
        inputs_expr=inputs_expr,
        gpu_preset="rtx5090",
    )
    assert j["ready_for_gpu"] is True, f"Synthesized P5 GQA failed triton_judge: {j}"
    assert j["dynamic_and_ptx"]["triton_kernel_simulated"] is True
