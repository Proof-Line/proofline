"""Follow a byte budget through solver selection, feedback and detached replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    Engine,
    OperatorOptSession,
    SemanticInput,
    compile_constraints,
    mutate_kernel_from_evidence,
    use_config,
)

Record = dict[str, Any]
_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_SLOW = _EXAMPLES / "physical_rows/low-bandwidth.toml"
_GEMM: Record = {"family": "gemm", "m": 64, "n": 128, "k": 65536}
_ATTENTION: Record = {
    "family": "attention",
    "q_len": 1,
    "kv_len": 32768,
    "head_dim": 128,
    "num_q_heads": 1,
    "num_kv_heads": 1,
    "batch": 1,
    "causal": False,
}
_ROW: Record = {
    "family": "reduction",
    "num_rows": 4,
    "hidden_dim": 16384,
    "op_kind": "rmsnorm",
}


@pytest.mark.parametrize(
    ("spec", "axis", "unit", "owners"),
    [
        (_GEMM, "split_k", 32768, 3),
        (_ATTENTION, "split_kv", 516, 3),
        (_ROW, "split_row", 16, 4),
    ],
)
@pytest.mark.parametrize("zero", [False, True])
def test_session_budget_applies_before_ranking_and_after_feedback(
    tmp_path: Path, spec: Record, axis: str, unit: int, owners: int, zero: bool
) -> None:
    target: ConstraintIR = compile_constraints(
        "h100", config=_SLOW if axis == "split_row" else None
    )
    limit: int = 0 if zero else unit * owners
    path: Path = tmp_path / "workspace.json"
    session: OperatorOptSession = OperatorOptSession.create(
        path,
        {**spec, "max_workspace_bytes": limit},
        target,
        dtype="bf16",
        max_rounds=24,
        patience=24,
    )
    trials: list[Record] = session.next_batch(12)
    seed: Record = next(
        row for row in trials if row["strategy"] == "solver_optimal_triton"
    )
    assert seed["config"][axis] == (1 if zero else owners)
    assert seed["workspace_bytes"] == limit
    measurements: list[Record] = [
        {
            "trial_key": trial["trial_key"],
            "measured_us": 100.0 + idx,
            "parity_passed": True,
        }
        for idx, trial in enumerate(trials)
    ]
    assert session.observe(measurements)["accepted"] == len(measurements)
    with use_config({"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 1}}}}):
        resumed: OperatorOptSession = OperatorOptSession.load(path)
        assert resumed.state["spec"]["max_workspace_bytes"] == limit
        assert ConstraintIR.from_dict(resumed.state["constraint_ir"]) == target
        assert resumed.observe(measurements)["accepted"] == 0
        children: list[Record] = resumed.next_batch(10)
    assert children and all(row["backend"] != "pytorch_eager" for row in children)
    for row in [*trials, *children]:
        if row["backend"] == "pytorch_eager":
            continue
        split: int = row["config"][axis]
        assert row["max_workspace_bytes"] == limit
        assert row["workspace_bytes"] == (split * unit if split > 1 else 0)
        assert row["workspace_bytes"] <= limit
        if axis == "split_kv":
            assert "persistent" not in row["config"]


def test_linked_workspace_limit_survives_projection_and_reload(tmp_path: Path) -> None:
    from proofline.source import compile_files

    subject = SemanticInput(
        compile_files(_EXAMPLES / "physical/model.py"),
        entry="Projection",
        inputs=["x=64,65536:bf16", "weight=65536,128:bf16"],
    )
    engine = Engine("h100", dtype="bf16")
    plan = engine.autoopt(subject, region=0, max_workspace_bytes=0)
    assert plan["spec"]["max_workspace_bytes"] == 0
    path = tmp_path / "linked.json"
    engine.operator_session(subject, path, region=0, max_workspace_bytes=0)
    session = OperatorOptSession.load(path)
    assert session.state["spec"] == plan["spec"]
    assert session.state["workload_revision"] == plan["workload_revision"]
    offers = [c for c in session.next_batch(12) if c["backend"] != "pytorch_eager"]
    assert offers and all(c["workspace_bytes"] == 0 for c in offers)


def test_external_budget_can_only_tighten_operator_controls() -> None:
    engine = Engine("h100", "bf16")
    spec = {**_GEMM, "max_workspace_bytes": 0}
    plan = engine.autoopt(spec, max_workspace_bytes=1024)
    assert plan["spec"]["max_workspace_bytes"] == 0
    assert spec["max_workspace_bytes"] == 0
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        engine.autoopt(spec, max_workspace_bytes=False)


def test_over_budget_mutation_cannot_enter_ranking(tmp_path: Path) -> None:
    target: ConstraintIR = compile_constraints("h100")
    spec: Record = {**_GEMM, "max_workspace_bytes": 0}
    session: OperatorOptSession = OperatorOptSession.create(
        tmp_path / "closed.json", spec, target, dtype="bf16"
    )
    seed: Record = next(
        row
        for row in session.next_batch(12)
        if row["strategy"] == "solver_optimal_triton"
    )
    result: Record = mutate_kernel_from_evidence(
        spec,
        {**seed["config"], "max_workspace_bytes": 10**8},
        target,
        measured_us=100.0,
        schedule_hint={"wave_efficiency": 0.1},
    )
    assert result["mutated_config"]["split_k"] > 1
    assert result["override_in_domain"] is False
    assert result["predicted_wall_us"] is None
