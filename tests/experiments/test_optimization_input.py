"""A live adapter adds runtime identity, not a second optimization algorithm."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

import proofline as pl
from proofline.host.frontends import capture_input

Record = dict[str, Any]


class ReusedProjection(torch.nn.Module):
    calls: int = 0

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(32, 32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ReusedProjection.calls += 1
        return torch.relu(x @ self.weight) @ self.weight


def test_optimizer_consumes_one_observation_with_or_without_runtime() -> None:
    model = ReusedProjection()
    sample = torch.ones(8, 32)
    target = pl.compile_constraints("h100")
    observed = capture_input(model, sample, gpu=target, dtype="bf16")
    saved = pl.SemanticInput(json.loads(json.dumps(observed.document)))
    ReusedProjection.calls = 0
    direct: Record = pl.optimize_module(
        model, sample, target, dtype="bf16", depth="kernel"
    )
    replay: Record = pl.optimize_module(saved, gpu=target, dtype="bf16", depth="kernel")
    assert ReusedProjection.calls == 1
    assert direct["workload_identity"]["schema"] == "proofline.workload.v2"
    assert replay["workload_identity"]["semantic_revision"] == saved.revision
    for field in (
        "semantic_revision",
        "binding_revision",
        "constraint_revision",
        "workload_revision",
        "bounds_summary_us",
        "kernel_schedules",
        "non_gemm_schedules",
        "canonical_stats",
        "counterfactual_plans",
    ):
        assert direct[field] == replay[field], field


def test_module_checkpoint_resumes_offline_and_reprices_both_sides(
    tmp_path: Path,
) -> None:
    model = ReusedProjection()
    sample = torch.ones(8, 32)
    ReusedProjection.calls = 0
    path = tmp_path / "session.json"
    initial = pl.OptimizationSession.create(
        path,
        baseline_model=model,
        example_input=sample,
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert ReusedProjection.calls == 1
    assert initial.semantic_baseline is not None
    # A worker has no model class or source. Its only inputs are the checkpoint
    # and a physical target; the saved observation supplies the baseline ABI.
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                """
import json,sys
sys.modules["torch"]=sys.modules["numpy"]=None
from proofline import OptimizationSession, compile_constraints
session = OptimizationSession.load(sys.argv[1])
trial = session.semantic_baseline
alternate = compile_constraints("a100")
ranked = session.prune([trial],gpu_override=alternate)
preview = session.evaluate_candidate("control",trial,plan_only=True,force_skip_prune=True)
print(json.dumps([ranked,preview["record"],session.summary(),alternate.revision()]))
""",
                str(path),
            ],
            text=True,
        )
    )
    ranked, preview, summary, alternate = result
    assert ranked["constraint_revision"] == alternate != summary["constraint_revision"]
    assert (
        ranked["kept"][0]["workload_revision"]
        == preview["workload_revision"]
        == summary["workload_revision"]
    )
    assert preview["status"] == "PLANNED" and preview["measured_median_us"] is None
    assert summary["iterations"] == 0 and summary["baseline_measured_us"] is None


def test_autoloop_attention_candidates_preserve_the_mask_alignment() -> None:
    problem: Record = {
        "batch": 1,
        "num_q_heads": 4,
        "num_kv_heads": 4,
        "q_len": 16,
        "kv_len": 1024,
        "head_dim": 64,
        "causal": True,
        "causal_alignment": "top_left",
    }
    result = pl.prune_and_rank_candidates(
        {"T_stage_fwd_us": 1000, "kind": "attention", "problem": problem},
        [
            {"id": "same", "kind": "attention", "problem": problem},
            {
                "id": "different",
                "kind": "attention",
                "problem": {**problem, "causal_alignment": "bottom_right"},
            },
        ],
        gpu=pl.compile_constraints("h100"),
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert [row["id"] for row in result["kept"]] == ["same"]
    assert result["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"
    assert "causal_alignment" in result["pruned"][0]["prune_detail"]
