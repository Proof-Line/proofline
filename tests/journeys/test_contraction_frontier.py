"""Arithmetic identity, evaluation order and logical storage in one linked study."""

from weakref import ref

import pytest
import torch

import proofline as pl
from proofline.source import compile_files


def _chain(tmp_path, sizes=(3, 9, 7, 11, 4, 3)):
    path = tmp_path / "chain.py"
    path.write_text(
        """import torch

class Chain(torch.nn.Module):
    def forward(self, a, b, c, d, e):
        return a @ b @ c @ d @ e
""",
        encoding="utf-8",
    )
    return pl.SemanticInput(
        compile_files(path),
        entry="Chain",
        inputs=[
            f"{name}={m},{n}:fp32"
            for name, m, n in zip("abcde", sizes[:-1], sizes[1:], strict=True)
        ],
    )


def test_reordering_branches_preserves_only_the_algorithm(tmp_path):
    chain = _chain(tmp_path, (16, 16, 2, 9, 64, 32))
    study = pl.Engine("h100", "fp32").study(
        chain, region=3, semantics=pl.ObservationContract(atol=1e-3)
    )
    run = study.research(via="einsum")
    _, first = run.ids
    left = run.verify(first, seed=27)
    assert left.evidence[-1].kind == "sample"
    # (a b) ((c d) e): same operand roles, different postorders.
    joins = [(2, 3), (5, 4), (0, 1), (7, 6)]
    right = run.transform(first, joins=joins)
    assert right.algorithm_revision == left.algorithm_revision
    assert right.schedule_revision != left.schedule_revision
    assert right.implementation_revision != left.implementation_revision
    assert right.derivation == left.derivation
    assert right.schedule.to_dict()["evaluation_order"] == [1, 2, 0, 3]
    assert run.estimate(first)["peak_live_intermediate_bytes"] == 896
    assert run.estimate(right.revision)["peak_live_intermediate_bytes"] == 768
    assert [e.kind for e in left.evidence if e.matches(right)] == ["algebraic_proof"]
    assert not any(e.kind == "sample" for e in right.evidence)
    proof = run.evidence(run.explain(right.revision)["evidence"]["algorithm"])
    assert proof.details.to_dict() == pl.verify_contraction_tree(
        right.boundary.to_dict()["equation"], right.derivation.to_dict()["steps"]
    )
    observed = run.verify(right.revision, seed=27)
    assert observed.evidence[-1].kind == "sample"
    assert run.transform(first, joins=joins) is observed
    assert run.transform(first, joins=[(0, 1), (2, 3), (6, 4), (5, 7)]) is left

    interleaved = run.transform(first, joins=[(2, 3), (0, 1), (5, 4), (6, 7)])
    assert interleaved.origin == right.origin
    assert interleaved.algorithm_revision == right.algorithm_revision
    assert interleaved.schedule_revision != right.schedule_revision
    assert interleaved.schedule.to_dict()["evaluation_order"] == [1, 0, 2, 3]
    sample = observed.evidence[-1]
    assert not sample.matches(interleaved, context_revision=sample.context_revision)

    swapped = run.transform(first, joins=[*joins[:-1], (6, 7)])
    assert swapped.algorithm_revision != left.algorithm_revision
    assert not proof.matches(swapped)


def test_frontier_reuses_issued_paths_and_runs_the_new_order(tmp_path, monkeypatch):
    from proofline.discovery import contractions

    study = pl.Engine("h100", "fp32").study(
        _chain(tmp_path),
        region=3,
        semantics=pl.ObservationContract(atol=1e-3),
        budget=pl.SearchBudget(max_candidates=3, max_trials=3),
    )
    default = study.research(via="einsum")
    assert default.search_summary is None
    peaks = [default.estimate(k)["peak_live_intermediate_bytes"] for k in default.ids]
    assert peaks == [216, 244]
    calls = []
    solve = contractions.solve_einsum_and_hbl_io

    def count(*args, **kwargs):
        calls.append(kwargs["search_frontier"])
        return solve(*args, **kwargs)

    monkeypatch.setattr(contractions, "solve_einsum_and_hbl_io", count)
    run = study.research(via="einsum", search_frontier=True)
    summary = run.search_summary
    assert summary["complete"] and summary["stop"] == "exhausted"
    assert summary["candidate_limit"] == 3
    peaks = [p["peak_live_intermediate_bytes"] for p in summary["paths"]]
    assert peaks == [196, 216, 244]
    key, baseline, fastest = [p["candidate_id"] for p in summary["paths"]]
    assert (baseline, fastest) == default.ids
    assert run.ids == (fastest, baseline, key)
    assert all(not p["exclusions"] for p in summary["paths"])
    summary["paths"].clear()
    assert len(run.search_summary["paths"]) == 3
    assert run.inspect(key).origin == "einsum_binary_frontier"
    assert not run.inspect(key).parents
    assert run.inspect(key).entry_point == "run_frontier_einsum"
    assert run.explain(key)["next"] == "verify"

    # Observe actual FP32 factor lifetimes inside the generated entry.
    # The reference expression uses all five operands and is not a tree step.
    live = []
    factors = []
    einsum = torch.einsum

    def track(expression, *args):
        result = einsum(expression, *args)
        if len(args) == 2:
            if len(live) % 4 != 3:
                factors.append((ref(result), result.numel() * result.element_size()))
            live.append(sum(size for tensor, size in factors if tensor() is not None))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(torch, "einsum", track)
        observed = run.execute(key, seed=27, warmup=1, iters=2)
    assert live == [112, 196, 168, 168] * 4
    assert run.transform(baseline, joins=[(2, 3), (5, 4), (0, 1), (7, 6)]) is observed
    context = observed.evidence[-1].context_revision
    for other in (baseline, fastest):
        timed = run.execute(other, seed=27, warmup=1, iters=2)
        assert timed.evidence[-1].context_revision == context
    assert set(run.compare(context_revision=context)["ranked_ids"]) == set(run.ids)
    assert run.trials_used == 3 and calls == [True]


def test_search_scope_is_not_the_shortlist_budget(tmp_path):
    study = pl.Engine("h100", "fp32").study(
        _chain(tmp_path), region=3, budget=pl.SearchBudget(max_candidates=1)
    )
    run = study.research(via="einsum", search_frontier=True)
    assert run.search_summary["complete"] and len(run.ids) == 1
    small, middle, large = run.search_summary["paths"]
    assert large["candidate_id"] == run.ids[0] and not large["exclusions"]
    for point in (small, middle):
        assert point["candidate_id"] is None
        assert point["exclusions"] == ["candidate_budget"]
    assert study.propose(via="einsum", search_frontier=True) == (
        run.inspect(run.ids[0]),
    )
    with pytest.raises(ValueError, match="search_frontier"):
        study.research(via="einsum", search_frontier=1)
    with pytest.raises(ValueError, match="einsum"):
        study.propose(search_frontier=True)

    with pl.use_config({"catalogs": {"algebra": {"hbl": {"exact_operand_limit": 4}}}}):
        limited = pl.Engine("h100", "fp32").study(study.program, region=3)
    stopped = limited.research(via="einsum", search_frontier=True)
    assert stopped.search_summary["stop"] == "operand_limit"
    assert not stopped.search_summary["complete"]
    assert not stopped.search_summary["paths"]
    assert stopped.ids == limited.research(via="einsum").ids


def test_frontier_paths_are_not_duplicate_portfolio_configs(tmp_path):
    path = tmp_path / "six.py"
    path.write_text(
        """import torch

class Six(torch.nn.Module):
    def forward(self, a, b, c, d, e, f):
        return a @ b @ c @ d @ e @ f
""",
        encoding="utf-8",
    )
    model = pl.SemanticInput(
        compile_files(path),
        entry="Six",
        inputs=["a=22,25", "b=25,19", "c=19,26", "d=26,23", "e=23,36", "f=36,23"],
    )
    study = pl.Engine("h100", "fp32").study(
        model, region=4, budget=pl.SearchBudget(max_candidates=4)
    )
    run = study.research(via="einsum", search_frontier=True)
    assert len(run.ids) == 4
    assert [run.estimate(k)["peak_live_intermediate_bytes"] for k in run.ids] == [
        5612,
        5444,
        4484,
        4312,
    ]
    assert {run.inspect(k).origin for k in run.ids} == {"einsum_binary_frontier"}
    assert len({run.inspect(k).source for k in run.ids}) == 4
