"""A recorded experiment owns its physical target and format conventions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from proofline import ConstraintIR, OptimizationSession, compile_constraints, use_config

Record = dict[str, Any]
_PIN: Record = {
    "catalogs": {
        "architectures": {"sm90": {"max_smem_per_cta_kb": 2}},
        "formats": {"fp32": {"aliases": ["lab32"]}},
    }
}
_OTHER: Record = {
    "catalogs": {
        "architectures": {"sm90": {"max_smem_per_cta_kb": 1}},
        "formats": {"fp16": {"aliases": ["float16", "half", "lab32"]}},
    }
}
_TILE: Record = {
    "id": "tile",
    "kind": "triton_config",
    "standalone_kernel": True,
    "problem": {"M": 8, "N": 8, "K": 8},
    "config": {
        "BLOCK_M": 16,
        "BLOCK_N": 16,
        "BLOCK_K": 16,
        "num_warps": 2,
        "num_stages": 1,
    },
}


def test_pinned_target_wins_over_the_new_catalog_and_rejects_a_different_revision(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "replay.json"
    target: ConstraintIR = compile_constraints("h100", config=_PIN)
    model = torch.nn.Linear(8, 8)
    x = torch.ones(8, 8)
    session: OptimizationSession = OptimizationSession.create(
        path,
        baseline_model=model,
        example_input=x,
        gpu=target,
        dtype="lab32",
        memory_budget_mb=0,
    )
    before: Record = session.prune([_TILE], min_expected_speedup_x=0.01)
    assert before["kept"][0]["metrics"]["shared_bytes"] == 2048
    assert session.state["baseline"]["workload_identity"]["dtype_canonical"] == "fp32"
    with use_config(_OTHER):
        other: ConstraintIR = compile_constraints("h100")
        assert other.canonical_format("lab32") == "fp16"
        restored: OptimizationSession = OptimizationSession.load(path)
        assert restored.summary()["constraint_revision"] == target.revision()
        assert restored._gpu().constraint_ir() == target
        equivalent: ConstraintIR = ConstraintIR.from_dict(target.to_dict())
        assert (
            restored.diagnose(gpu_override=equivalent)["constraint_revision"]
            == target.revision()
        )
        assert restored.prune([_TILE], min_expected_speedup_x=0.01) == before
        with pytest.raises(ValueError, match="conflicts with session gpu"):
            restored.diagnose(gpu_override="h100")
        with pytest.raises(ValueError, match="conflicts with session gpu"):
            restored.evaluate_candidate(
                "bad", model, baseline_model=model, example_input=x, gpu_override=other
            )
        # A captured observation can be repriced without importing the module again.
        detached: Record = restored.prune([_TILE], gpu_override=other)
        # A supplied baseline still authenticates its concrete call before pricing.
        retarget: Record = restored.prune(
            [_TILE], gpu_override=other, baseline_model=model, example_input=x
        )
        assert retarget == detached
        assert retarget["constraint_revision"] == other.revision()
        assert retarget["pruned"][0]["prune_reason"] == "PRUNED_INFEASIBLE_SMEM"
        assert OptimizationSession.load(path)._gpu().constraint_ir() == target
        assert compile_constraints("h100") == other


def test_replay_checks_image_pair_and_preserves_profile_only_sessions(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "image.json"
    with use_config(_PIN):
        session: OptimizationSession = OptimizationSession.create(
            path,
            baseline_model=torch.nn.Linear(8, 8),
            example_input=torch.ones(8, 8),
            gpu="h100",
            dtype="fp32",
        )
    data: Record = json.loads(path.read_text())
    cfg: Record = data["config"]
    assert cfg["gpu_spec"] == "h100"
    assert cfg["gpu_profile"]["name"] == session._gpu().name
    assert (
        OptimizationSession.load(path)._gpu().constraint_ir().capacity().shared_bytes
        == 2048
    )
    cfg["constraint_ir"] = compile_constraints("h100").to_dict()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="constraint_revision"):
        OptimizationSession.load(path)
    del cfg["constraint_ir"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="constraint_ir"):
        OptimizationSession.load(path)
    del cfg["constraint_revision"]
    # Original 2.1 sessions saved the runtime identity but not the observed path.
    cfg.pop("invocation")
    for field in (
        "semantic_ir",
        "semantic_revision",
        "semantic_options",
        "semantic_interface",
        "workload_revision",
        "binding_revision",
    ):
        data["baseline"].pop(field)
    path.write_text(json.dumps(data))
    old: OptimizationSession = OptimizationSession.load(path)
    assert old._gpu().name == cfg["device_name"]
    assert old.summary()["constraint_revision"] is None
    with pytest.raises(ValueError, match="pass baseline_model and example_input"):
        old.prune([_TILE], gpu_override="a100")
    with pytest.raises(ValueError, match="conflicts with session gpu"):
        old._gpu("cpu_epyc_9654")


def test_cpu_worker_uses_the_saved_alias_for_identity_and_measurement(
    tmp_path: Path,
) -> None:
    target: ConstraintIR = compile_constraints("cpu_epyc_9654", config=_PIN)
    model = torch.nn.Linear(8, 8)
    x = torch.ones(8, 8)
    path: Path = tmp_path / "cpu.json"
    OptimizationSession.create(
        path, baseline_model=model, example_input=x, gpu=target, dtype="lab32"
    )
    with use_config(_OTHER):
        session: OptimizationSession = OptimizationSession.load(path)
        result: Record = session.evaluate_candidate(
            "same",
            model,
            baseline_model=model,
            example_input=x,
            backend="cpu",
            warmup=1,
            iters=3,
            force_skip_prune=True,
            gpu_override=ConstraintIR.from_dict(target.to_dict()),
        )
    assert result["record"]["parity_passed"]
    assert session.state["latest_diagnosis"]["constraint_revision"] == target.revision()
    assert OptimizationSession.load(path).summary()["iterations"] == 1
