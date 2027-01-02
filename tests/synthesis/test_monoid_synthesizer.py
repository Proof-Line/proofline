"""Pure-CPU (0-GPU) unit tests for the 0-LLM Deterministic Monoid-Reduction Triton Synthesizer."""

from __future__ import annotations

from pathlib import Path
import ast
import pytest

from proofline.hardware.triton_judge import judge_triton_file
from proofline.synthesis.monoid_reduction import (
    builtin_cross_entropy_spec,
    builtin_log_softmax_spec,
    builtin_rmsnorm_residual_spec,
    enumerate_schedules,
    synthesize_and_select_zero_llm,
    synthesize_triton_module,
)


def test_zero_llm_monoid_synthesizer_emits_valid_ast_without_triton() -> None:
    for spec, n in [
        (builtin_cross_entropy_spec(), 32003),
        (builtin_rmsnorm_residual_spec(), 3584),
        (builtin_log_softmax_spec(), 4099),
    ]:
        scheds = enumerate_schedules(spec, sample_m=2048, sample_n=n, gpu_preset="rtx5090")
        assert len(scheds) >= 3
        src = synthesize_triton_module(spec, scheds[0])
        ast.parse(src)


def test_zero_llm_synthesizer_emits_verified_kernels_for_3_ops_on_pure_cpu(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    cases = [
        (
            builtin_cross_entropy_spec(),
            2048,
            32003,
            {"logits": "bf16", "targets": "i64"},
            '''
import torch, torch.nn.functional as F
def fused_cross_entropy(logits, targets, label_smoothing=0.1, ignore_index=-100):
    return F.cross_entropy(logits.float(), targets.long(), ignore_index=ignore_index, label_smoothing=label_smoothing, reduction="none")
''',
            "(torch.randn(7, 77, dtype=torch.bfloat16), torch.tensor([0, 76, -100, 12, 33, -100, 5], dtype=torch.int64))",
        ),
        (
            builtin_rmsnorm_residual_spec(),
            2048,
            3584,
            {"x": "bf16", "residual": "bf16", "weight": "bf16"},
            '''
import torch
def fused_rmsnorm_residual(x, residual, weight, eps=1e-6):
    h = x.float() + residual.float()
    return (h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)
''',
            "(torch.randn(7, 77, dtype=torch.bfloat16), torch.randn(7, 77, dtype=torch.bfloat16), torch.randn(77, dtype=torch.bfloat16))",
        ),
        (
            builtin_log_softmax_spec(),
            2048,
            4099,
            {"x": "bf16"},
            '''
import torch, torch.nn.functional as F
def fused_log_softmax(x):
    return F.log_softmax(x.float(), dim=-1).to(x.dtype)
''',
            "(torch.randn(7, 77, dtype=torch.bfloat16),)",
        ),
    ]

    for spec, m, n, dtypes, ref_src, inputs_expr in cases:
        res = synthesize_and_select_zero_llm(
            spec,
            sample_m=m,
            sample_n=n,
            sample_dtypes=dtypes,
            gpu_preset="rtx5090",
            max_survivors=4,
            out_dir=tmp_path / spec.op_name,
        )
        assert res["total_candidates"] >= 3, f"{spec.op_name}: too few schedules"
        assert res["survivors"], f"{spec.op_name}: no Pareto survivors"
        best = res["best_zero_gpu_candidate"]
        assert best is not None and best["ok"] is True
        assert (best["n_spills"] or 0) == 0, f"{spec.op_name}: synthesized kernel has spills!"

        # Independently verify the synthesized kernel through our zero-config triton_judge (AST+Z3 + Black-Box PBT + 0-GPU PTX)
        ref_p = tmp_path / f"{spec.op_name}_ref.py"
        ref_p.write_text(ref_src, encoding="utf-8")
        j = judge_triton_file(
            Path(best["path"]),
            ref_path=ref_p,
            fn_name=spec.fn_name,
            inputs_expr=inputs_expr,
            gpu_preset="rtx5090",
        )
        assert j["ready_for_gpu"] is True, f"{spec.op_name} failed triton_judge: {j}"
        assert j["dynamic_and_ptx"]["triton_kernel_simulated"] is True
