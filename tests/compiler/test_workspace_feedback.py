"""Follow a byte budget through solver selection, feedback and detached replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    OperatorOptSession,
    compile_constraints,
    mutate_kernel_from_evidence,
    use_config,
)

Record = dict[str, Any]
_SLOW: Path = (
    Path(__file__).resolve().parents[2] / "examples/physical_rows/low-bandwidth.toml"
)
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
