"""Fusion across detached semantic and physical images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.compiler.fusion_blueprint import plan_fusion_blueprint
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.host.ir import SemanticInput
from proofline.serving.ir import compile_serving_ir
from proofline.serving.models import LLMConfig
from proofline.source import from_spec


def test_replay_training_cut_and_rematerialization(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source: Path = tmp_path / "projection.py"
    image: Path = tmp_path / "model.json"
    device: Path = tmp_path / "device.json"
    page: Path = tmp_path / "plan.html"
    source.write_text(
        "import torch\n"
        "from torch import nn\n"
        "class Projection(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.a = nn.Parameter(torch.randn(16, 256))\n"
        "        self.b = nn.Parameter(torch.randn(256, 16))\n"
        "    def forward(self, x):\n"
        "        return torch.relu(x @ self.a) @ self.b\n"
    )
    main(["source", "compile", str(source), "-o", str(image)])
    source.unlink()
    main(["constraints", "--gpu", "h100", "-o", str(device)])
    main(
        [
            "blueprint",
            "--from",
            "ir",
            str(image),
            "--entry",
            "Projection",
            "--input",
            "x=B,T,16:bf16",
            "--constraints",
            str(device),
            "--batch-size",
            "2",
            "--prompt-len",
            "128",
            "--dtype",
            "bf16",
            "--backward",
            "--recompute",
            "recompute_cheap",
            "--mem-budget-mb",
            "0.05",
            "--emit-tensorlean",
            "--html",
            str(page),
            "--json",
        ]
    )
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["n_ops_unfused"] == 3
    assert report["phase"] == "train_fwd_bwd"
    assert report["cut_edges"] and report["backward_kernels"]
    assert report["training_step_summary"]["memory_budget_mb"] == 0.05
    assert report["training_step_summary"]["all_kernels_acyclic"]
    assert any(
        saved["bytes"] == 2 * 128 * 256 * 2 for saved in report["saved_activations"]
    )
    assert (
        "Spec.KernelSpec" in report["tensorlean_spec"]
        and "flowchart LR" in report["mermaid"]
    )
    assert "Projection" in page.read_text()

    payload: dict[str, Any] = {
        "target": json.loads(image.read_text())["program"],
        "constraints": json.loads(device.read_text()),
        "entry": "Projection",
        "inputs": {"x": {"shape": ["B", "T", 16], "dtype": "bf16"}},
        "batch_size": 2,
        "prompt_len": 128,
        "dtype": "bf16",
        "include_backward": True,
        "recompute_policy": "recompute_cheap",
        "memory_budget_mb": 0.05,
        "emit_tensorlean": True,
    }
    image.unlink()
    device.unlink()
    wire: dict[str, Any] = dispatch("proofline_blueprint", payload)
    assert json.loads(json.dumps(wire)) == report


def test_saved_weight_hoist_and_hardware_replay() -> None:
    subject: SemanticInput = SemanticInput(
        from_spec(
            {
                "name": "factorized",
                "inputs": {"x": ["B", 128]},
                "parameters": {"left": [128, 32], "right": [32, 64]},
                "nodes": [
                    {"op": "matmul", "inputs": ["left", "right"], "name": "weight"},
                    {"op": "matmul", "inputs": ["x", "weight"], "name": "y"},
                ],
            }
        )
    )
    machine: ConstraintIR = compile_constraints("h100")
    plan: dict[str, Any] = plan_fusion_blueprint(
        subject, gpu=machine, batch_size=1024, dtype="bf16"
    )
    cached: dict[str, Any] = plan["eval_cached_subgraphs"][0]
    assert cached["cache_footprint_bytes"] == 128 * 64 * 2
    assert cached["tensor_version_sig"] == "bind-at-weight-load"
    assert plan["n_kernels_fused"] == 1
    assert plan["constraint_revision"] == machine.revision()
    alternate: dict[str, Any] = plan_fusion_blueprint(
        subject.document,
        gpu=compile_constraints("a100"),
        batch_size=1024,
        dtype="bf16",
    )
    assert (
        alternate["semantic_revision"] == plan["semantic_revision"] == subject.revision
    )
    assert alternate["constraint_revision"] != plan["constraint_revision"]
    assert alternate["T_fused_est_us"] != plan["T_fused_est_us"]


def test_saved_decoder_attention_uses_joint_planner() -> None:
    config: LLMConfig = LLMConfig(
        name="tiny-gqa",
        n_layers=1,
        n_q_heads=8,
        n_kv_heads=2,
        d_head=64,
        d_model=512,
        d_ff=1024,
        vocab_size=1024,
    )
    image: dict[str, Any] = compile_serving_ir(config)
    result: dict[str, Any] = plan_fusion_blueprint(
        image,
        gpu=compile_constraints("h100"),
        prompt_len=256,
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    assert result["n_flash_attention_kernels"] == 1
    assert any(
        kernel["bwd_role"] == "attn_bwd" for kernel in result["backward_kernels"]
    )
    assert any(item["shape"] == [1, 8, 256] for item in result["saved_activations"])
