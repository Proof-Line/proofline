"""Arithmetic identity, evaluation order and logical storage in one linked study."""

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
