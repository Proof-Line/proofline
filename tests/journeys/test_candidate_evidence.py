"""A candidate can evolve without silently transferring unrelated observations."""

from dataclasses import replace
from pathlib import Path

import pytest

import proofline as pl
from proofline.source import compile_files


@pytest.fixture
def study():
    model = pl.SemanticInput(
        compile_files(
            Path(__file__).resolve().parents[2] / "examples/physical/model.py"
        ),
        entry="Projection",
        inputs=["x=T,1024:fp32", "weight=1024,64:fp32"],
    )
    return pl.Engine("h100").study(
        model, region=0, domain=[pl.WorkloadAxes(prompt_len=256)]
    )


def _triton(study):
    return next(row for row in study.propose() if row.backend == "triton")


def test_proposals_bind_the_selected_schedule_source_and_boundary(study) -> None:
    proposals = study.propose()
    rows = study.autoopt()["surviving_candidates"]
    assert [p.origin for p in proposals] == [row["candidate_id"] for row in rows]
    assert len({p.comparison_revision for p in proposals}) == 1
    assert len({p.revision for p in proposals}) == len(rows)
    for candidate, row in zip(proposals, rows, strict=True):
        assert candidate.problem == study.problem
        assert candidate.boundary.to_dict()["kind"] == "standalone_kernel"
        assert candidate.precision == "fp32"
        assert candidate.source == row["code"]
        assert candidate.workload_revision == study.case().workload_revision
        cost = next(e for e in candidate.evidence if e.claim == "cost")
        assert cost.kind == "estimate" and cost.stage == "schedule"
        assert cost.details.to_dict()["latency_us"] == row["predicted_wall_us"]
        assert "target_timing" in candidate.open_questions
        assert "implementation_equivalence" in candidate.open_questions
    generated = _triton(study)
    assert (
        generated.entry_point == study.forge()["entry_point"] == "launch_proofline_gemm"
    )
    assert generated.source == study.forge()["code"]
    assert generated.implementation_revision
    baseline = next(p for p in proposals if p.backend == "pytorch_eager")
    assert baseline.implementation_revision is None
    with pytest.raises(ValueError, match="entry point"):
        baseline.record("implementation", "cost", "reported", "worker", {})


def test_revision_survives_evidence_and_budget_but_not_a_different_case(study) -> None:
    original = _triton(study)
    budget = pl.SearchBudget(max_trials=0, gpu_seconds=0)
    paused = replace(study, problem=replace(study.problem, budget=budget))
    assert _triton(paused).revision == original.revision
    with pytest.raises(ValueError, match="outside"):
        replace(original, workload_revision="unknown")
    with pytest.raises(ValueError, match="Stale schedule"):
        replace(original, precision="bf16")
    with pytest.raises(ValueError, match="Stale implementation"):
        replace(original, entry_point="other")
    with pytest.raises(ValueError, match="context"):
        original.record("implementation", "cost", "measured_gpu", "timer", {})
    with pytest.raises(ValueError, match="implementation"):
        original.record(
            "schedule", "cost", "compiled", "ptxas", {}, context_revision="toolchain"
        )


def test_new_source_reuses_prediction_not_implementation_claims(study) -> None:
    parent = _triton(study)
    details = {"worker": {"reported_us": 2.0}}
    annotated = parent.record(
        "implementation",
        "cost",
        "reported",
        "external",
        details,
        context_revision="synthetic-example",
    )
    item = annotated.evidence[-1]
    assert annotated.revision == parent.revision
    assert item.matches(annotated, context_revision="synthetic-example")
    assert not item.matches(annotated)
    assert not item.matches(annotated, context_revision="another-machine")
    details["worker"]["reported_us"] = 3.0
    item.details.to_dict()["worker"]["reported_us"] = 4.0
    assert item.details.to_dict()["worker"]["reported_us"] == 2.0
    for child in (
        annotated.variant(source=parent.source + "\n# edited"),
        annotated.variant(entry_point="other"),
    ):
        assert child.parents == (parent.revision,)
        assert child.revision != parent.revision
        assert child.schedule_revision == parent.schedule_revision
        assert child.implementation_revision != parent.implementation_revision
        assert [e.kind for e in child.evidence] == ["estimate"]

    schedule = parent.schedule.to_dict()
    edited = annotated.variant(schedule=pl.FrozenFacts({**schedule, "num_warps": 8}))
    assert edited.algorithm_revision == parent.algorithm_revision
    assert not edited.evidence
    assert edited.schedule_revision != parent.schedule_revision


def test_facts_cannot_conflate_string_and_integer_keys() -> None:
    with pytest.raises(TypeError, match="keys"):
        pl.FrozenFacts({"nested": [{1: "x"}]})
    with pytest.raises(ValueError):
        pl.FrozenFacts({"latency": float("nan")})
