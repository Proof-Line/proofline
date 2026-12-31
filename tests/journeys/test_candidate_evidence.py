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


def test_one_site_can_expose_two_different_work_boundaries(tmp_path: Path) -> None:
    from runpy import run_path

    import torch
    import torch.nn.functional as F

    path = tmp_path / "network.py"
    path.write_text(
        """import torch
import torch.nn.functional as F

class Chain(torch.nn.Module):
    def forward(self, x, w, v, b):
        return F.linear(x @ w, v, b)
""",
        encoding="utf-8",
    )
    model = pl.SemanticInput(
        compile_files(path),
        entry="Chain",
        inputs=["x=T,11:fp32", "w=11,13:fp32", "v=5,13:fp32", "b=5:fp32"],
    )
    study = pl.Engine("h100", "fp32").study(
        model, region=1, domain=[pl.WorkloadAxes(prompt_len=9)]
    )
    kernel = study.propose()[0]
    assert kernel.boundary.to_dict()["spec"]["epilogue_ops"] == ["bias"]
    contractions = study.propose(via="einsum")
    assert len(contractions) == 2
    assert len({c.comparison_revision for c in contractions}) == 1

    generator = torch.Generator().manual_seed(27)
    x, w, v = [
        torch.randn(shape, generator=generator)
        for shape in ((9, 11), (11, 13), (5, 13))
    ]
    bias = torch.arange(5, dtype=x.dtype)
    for candidate in contractions:
        assert candidate.workload_revision == kernel.workload_revision
        assert candidate.comparison_revision != kernel.comparison_revision
        boundary = candidate.boundary.to_dict()
        assert boundary["sites"] == [0, 1]
        assert boundary["external_bias"]
        assert boundary["operands"][-1]["shape"] == [13, 5]
        derivation = candidate.derivation.to_dict()
        proof = next(e for e in candidate.evidence if e.kind == "algebraic_proof")
        assert proof.stage == "algorithm" and proof.claim == "real_sum_product"
        assert proof.details.to_dict() == pl.verify_contraction_tree(
            boundary["equation"], derivation["steps"]
        )
        assert proof.matches(candidate.variant(source=candidate.source + "\n# edit"))
        assert not proof.matches(kernel)
        assert all(e.kind != "sample" for e in candidate.evidence)

        module = tmp_path / "contraction.py"
        module.write_text(candidate.source, encoding="utf-8")
        run = run_path(str(module))[candidate.entry_point]
        # CPU semantic check; no timing of the target GPU.
        torch.testing.assert_close(run(x, w, v.T) + bias, F.linear(x @ w, v, bias))


def test_changed_machine_keeps_the_sum_identity_not_the_price(study) -> None:
    cpu = pl.Engine("cpu_avx512").study(
        study.program,
        region=0,
        domain=[study.case().axes],
        budget=pl.SearchBudget(max_candidates=1),
    )
    (one,) = cpu.propose(via="einsum")
    other = study.propose(via="einsum")[0]
    assert one.algorithm_revision == other.algorithm_revision
    assert one.schedule_revision != other.schedule_revision
    assert [e.kind for e in one.evidence if e.matches(other)] == ["algebraic_proof"]
    with pytest.raises(ValueError, match="proposal source"):
        study.propose(via="invalid")


def test_facts_cannot_conflate_string_and_integer_keys() -> None:
    with pytest.raises(TypeError, match="keys"):
        pl.FrozenFacts({"nested": [{1: "x"}]})
    with pytest.raises(ValueError):
        pl.FrozenFacts({"latency": float("nan")})
