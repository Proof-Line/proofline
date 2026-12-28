"""Train and pack one saved entry against independent physical revisions."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.fleet.training_and_concurrency import (
    ConcurrentWorkloadSpec,
    analyze_training_saturation,
    sweep_optimal_job_packing,
    workload_from_module,
)
from proofline.fleet.training_policy import saturation
from proofline.hardware.constraints import compile_constraints
from proofline.host.ir import SemanticInput, physical
from proofline.serving.ir import compile_serving_ir
from proofline.source import from_spec

Record = dict[str, Any]


def _projection(shape: list[int | str]) -> SemanticInput:
    return SemanticInput(
        from_spec(
            {
                "name": "project",
                "inputs": {"x": shape},
                "parameters": {"w": [128, 128]},
                "nodes": [
                    {"op": "matmul", "inputs": ["x", "w"], "name": "hidden"},
                    {"op": "matmul", "inputs": ["hidden", "w"], "name": "out"},
                ],
            }
        )
    )


def test_symbolic_training_reuses_weights_and_replays_its_seed() -> None:
    subject: SemanticInput = _projection(["B", "T", 128])
    query: Record = {"dtype": "bf16", "batch_size": 3, "seq_len": 128, "grad_accum_steps": 4}
    with physical(compile_constraints("h100")) as target:
        plan: Record = analyze_training_saturation(
            subject, gpu=target.gpu, lock_batch_size=True, vram_reserve_gib=1.5, **query
        )
        seed: ConcurrentWorkloadSpec = workload_from_module(
            subject, gpu=target.gpu, phase="train", fused_optimizer=True, **query
        )
        forward: ConcurrentWorkloadSpec = workload_from_module(
            subject, gpu=target.gpu, phase="forward", **query
        )
        assert plan["multi_job_packing"] == sweep_optimal_job_packing(
            seed, target.gpu, max_jobs=saturation().packing_max_jobs, vram_reserve_gib=1.5
        )
        assert plan["constraint_revision"] == target.revision
    assert plan["semantic_revision"] == subject.revision
    assert plan["batch_domain"] == "symbolic"
    assert plan["batch_size_current"] == seed.batch_size == 3
    assert plan["parameter_elements"] == plan["trainable_params"] == 128**2
    assert plan["trainable_tensors"] == 1
    assert plan["saved_activation_bytes"] > 0
    assert plan["forward_flops"] == pytest.approx(2 * 2 * 3 * 128 * 128**2)
    assert plan["backward_flops"] > plan["forward_flops"]
    assert seed.W_tc_flops > forward.W_tc_flops > 0
    assert seed.peak_vram_bytes > forward.peak_vram_bytes
    with physical(compile_constraints("v100")) as other:
        replay: Record = analyze_training_saturation(subject, gpu=other.gpu, **query)
    assert replay["semantic_revision"] == plan["semantic_revision"]
    assert replay["constraint_revision"] != plan["constraint_revision"]
    assert replay["backward_flops"] == plan["backward_flops"]
    assert replay["B_max_vram_store"] < plan["B_max_vram_store"]


def test_a_fixed_entry_preserves_its_sample_domain() -> None:
    subject: SemanticInput = _projection([8, 128])
    with physical(compile_constraints("h100")) as target:
        plan: Record = analyze_training_saturation(subject, gpu=target.gpu, dtype="bf16")
        assert plan["batch_domain"] == "fixed"
        assert plan["batch_size_current"] == plan["B_saturation"] == 8
        assert plan["B_max_vram_remat"] == plan["B_max_vram_store"] == 8
        assert all(
            action["action"] != "increase_micro_batch_to_saturate"
            for action in plan["prescriptions"]
        )
        with pytest.raises(ValueError, match="batch"):
            analyze_training_saturation(subject, gpu=target.gpu, batch_size=3)


def test_decoder_training_accounts_for_all_token_logits() -> None:
    subject: SemanticInput = SemanticInput(compile_serving_ir("llama3-8b"))
    with physical(compile_constraints("h100")) as target:
        plan: Record = analyze_training_saturation(
            subject, gpu=target.gpu, dtype="bf16", batch_size=1, seq_len=128
        )
    assert plan["batch_domain"] == "symbolic"
    assert 7e9 < plan["trainable_params"] < 9e9
    assert plan["forward_flops"] > 2 * 128 * 7.4e9
    assert plan["backward_flops"] > plan["forward_flops"]
    assert plan["vram_static_weights_grads_opt_GiB"] > 80
    assert not plan["fits_vram_without_wddm_spill"]
    assert not plan["recommend_activation_checkpointing"]
    assert plan["external_input_bytes"] == 128 * 8
    assert plan["total_bytes"] == plan["static_bytes"] + plan["saved_activation_bytes"]
