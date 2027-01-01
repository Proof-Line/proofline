"""Follow row ownership through an observation, a new offer and its emitted code."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    OperatorOptSession,
    compile_constraints,
    mutate_kernel_from_evidence,
    synthesize_kernel_scaffold,
    use_config,
)
from proofline.compiler.tuning.search import _config_signature, schedule_coordinates

Record = dict[str, Any]
_SHAPE: Record = {"op_kind": "rmsnorm", "num_rows": 4, "hidden_dim": 16384}
_SPEC: Record = {"family": "reduction", **_SHAPE}
_SLOW: Path = (
    Path(__file__).resolve().parents[2] / "examples/physical_rows/low-bandwidth.toml"
)


def _measure_initial(path: Path, target: ConstraintIR) -> list[Record]:
    session: OperatorOptSession = OperatorOptSession.create(
        path, _SPEC, target, dtype="bf16", max_rounds=24
    )
    trials: list[Record] = session.next_batch(12)
    assert {row["backend"] for row in trials} == {"triton", "pytorch_eager"}
    observations: list[Record] = [
        {
            "trial_key": row["trial_key"],
            "measured_us": 12.0 + index,
            "parity_passed": True,
        }
        for index, row in enumerate(trials)
    ]
    receipt: Record = session.observe(observations)
    assert all(item["spawned_candidate_id"] is None for item in receipt["receipts"])
    with use_config({"catalogs": {"nongemm": {"reduction": {"splits": [1]}}}}):
        resumed: OperatorOptSession = OperatorOptSession.load(path)
        assert resumed.observe(observations)["accepted"] == 0
        batch: Record = resumed.request_batch(10)
        assert resumed.status()["constraint_revision"] == target.revision()
        assert batch["constraint_revision"] == target.revision()
        assert all(
            trial["constraint_revision"] == target.revision()
            for trial in batch["proposed_candidates"]
        )
        return batch["proposed_candidates"]


@pytest.mark.parametrize("slow", [False, True])
def test_row_neighbors_reprice_real_ownership_after_reload(
    tmp_path: Path, slow: bool
) -> None:
    target: ConstraintIR = compile_constraints("h100", config=_SLOW if slow else None)
    proposals: list[Record] = _measure_initial(tmp_path / "session.json", target)
    assert {row["config"]["split_row"] > 1 for row in proposals} == {True, False}
    assert len({row["config_signature"] for row in proposals}) == len(proposals)
    for row in proposals:
        cfg: Record = row["config"]
        assert row["backend"] == cfg["backend"] == "triton"
        assert not {"persistent", "swizzle_xor", "num_stages", "split_k"} & cfg.keys()
        assert _config_signature(cfg) == row["config_signature"]
        direct: Record = synthesize_kernel_scaffold(
            "reduction",
            target,
            **_SHAPE,
            dtype="bf16",
            backend="triton",
            max_regs_per_thread=cfg["max_regs_per_thread"],
            config_overrides=cfg,
        )
        assert direct["override_in_domain"] and direct["code"] == row["code"]
        assert schedule_coordinates(direct["schedule_summary"]) == schedule_coordinates(
            cfg
        )
        chain: Record = direct["launch_plan"]
        assert row["launch_mode"] == cfg["launch_mode"] == chain["recommended_regime"]
        assert row["predicted_wall_us"] == chain["recommended_wall_us"]
        assert row["smem_kb"] * 1024 == direct["schedule_summary"]["shared_bytes"]
        if cfg["split_row"] == 1:
            assert (
                chain["num_kernels_in_chain"] == 1
                and row["launch_mode"] != "pdl_cuda_graph_chain"
            )
        else:
            assert (
                chain["num_kernels_in_chain"] == 2
                and f"SPLITS={cfg['split_row']}," in row["code"]
            )


def test_manual_team_intersects_the_row_policy_before_ranking(tmp_path: Path) -> None:
    target: ConstraintIR = compile_constraints("h100")
    with use_config(
        {
            "catalogs": {
                "tuning": {"default": {"warps": [4, 8], "autotune_limit": 1}},
                "nongemm": {"reduction": {"threads": [32, 128]}},
            }
        }
    ):
        proposals: list[Record] = _measure_initial(tmp_path / "narrow.json", target)
    assert {row["config"]["num_warps"] for row in proposals} == {4}
    assert {row["config"]["split_row"] > 1 for row in proposals} == {True, False}


def test_feedback_switches_row_chain_and_applies_register_evidence(
    tmp_path: Path,
) -> None:
    target: ConstraintIR = compile_constraints("h100", config=_SLOW)
    session: OperatorOptSession = OperatorOptSession.create(
        tmp_path / "feedback.json", _SPEC, target, dtype="bf16", max_rounds=24
    )
    parent: Record = next(
        row for row in session.next_batch(12) if row["backend"] == "triton"
    )
    cfg: Record = parent["config"]
    assert cfg["entry_point"] == "launch_proofline_reduction"
    assert cfg["split_row"] > 1
    spill: str = (
        "ptxas info : Compiling entry function 'row' for 'sm_90'\n"
        "ptxas info : Used 168 registers, 256 bytes stack frame, 64 bytes spill stores, 64 bytes spill loads\n"
    )
    edited: Record = mutate_kernel_from_evidence(
        _SPEC,
        cfg,
        target,
        dtype="bf16",
        floor_us=8.0,
        measured_us=15.0,
        ptxas_log=spill,
    )
    assert edited["forge_iteration"]["launch_plan"]["kernel_exec_floor_us"] == 8.0
    assert edited["mutated_config"]["entry_point"] == cfg["entry_point"]
    assert "num_stages" not in edited["mutated_config"]
    assert edited["maxnreg"] < 168 and f"maxnreg={edited['maxnreg']}" in edited["code"]
    repair: Record = mutate_kernel_from_evidence(
        _SPEC,
        cfg,
        target,
        dtype="bf16",
        measured_us=15.0,
        error_report={"summary": {"primary_root_cause": "NONDETERMINISM_OR_RACE"}},
    )
    measured: Record = repair["forge_iteration"]["launch_plan"]
    assert measured["num_kernels_in_chain"] == 2
    assert not next(
        row for row in measured["regimes"] if row["regime"] == "persistent_megakernel"
    )["feasible"]
    assert (
        repair["mutated_config"]["split_row"]
        == repair["launch_plan"]["num_kernels_in_chain"]
        == 1
    )
    assert repair["mutated_config"]["launch_mode"] == "cuda_graph_capture"
    assert repair["schedule_summary"]["workspace_bytes"] == 0
    assert repair["predicted_wall_us"] == repair["launch_plan"]["recommended_wall_us"]
    assert "split_k" not in repair["mutated_config"]
    wave: Record = mutate_kernel_from_evidence(
        _SPEC,
        repair["mutated_config"],
        target,
        dtype="bf16",
        measured_us=12.0,
        schedule_hint={"wave_efficiency": 0.03},
    )
    assert (
        wave["forge_iteration"]["launch_plan"]["kernel_exec_floor_us"]
        == repair["schedule_summary"]["est_effective_us"]
    )
    assert wave["mutated_config"] == cfg
    assert wave["config_signature"] == parent["config_signature"]
    assert wave["predicted_wall_us"] == parent["predicted_wall_us"]
    assert "split_row" in wave["forge_iteration"]["next_iteration_prompt"]
    receipt: Record = session.observe(
        [
            {
                "trial_key": parent["trial_key"],
                "measured_us": 15.0,
                "parity_passed": True,
                "ptxas_log": spill,
            }
        ]
    )
    child: Record = session.state["candidates"][
        receipt["receipts"][0]["spawned_candidate_id"]
    ]
    assert child["config"] == edited["mutated_config"]
    assert (
        child["config_signature"]
        == edited["config_signature"]
        == _config_signature(child["config"])
    )
    assert child["code"] == edited["code"]


@pytest.mark.parametrize(
    "config", [{"backend": "cuda"}, {"backend": "triton", "num_warps": 3}]
)
def test_template_or_inadmissible_row_has_no_priced_mutation(config: Record) -> None:
    feedback: Record = mutate_kernel_from_evidence(
        _SPEC,
        config,
        "h100",
        dtype="bf16",
        measured_us=15.0,
        schedule_hint={"wave_efficiency": 0.1},
    )
    assert feedback["applied_changes"] == []
    assert feedback["predicted_wall_us"] is feedback["code"] is None


def test_execute_proposed_single_and_split_rmsnorm(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("requires NVIDIA BF16 support")
    target: ConstraintIR = compile_constraints("h100", config=_SLOW)
    proposals: list[Record] = _measure_initial(tmp_path / "physical.json", target)
    x = (torch.arange(4 * 16384, device="cuda") % 17 - 8).reshape(4, 16384).bfloat16()
    weight = torch.linspace(-1.0, 1.0, 16384, device="cuda").bfloat16()
    expected = (
        x.float()
        * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6)
        * weight.float()
    )
    for split in (False, True):
        trial: Record = next(
            row for row in proposals if (row["config"]["split_row"] > 1) == split
        )
        code: Path = tmp_path / f"row_{split}.py"
        code.write_text(trial["code"], encoding="utf-8")
        actual = runpy.run_path(str(code))["launch_proofline_reduction"](x, weight)
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=0.008, atol=0.001)
