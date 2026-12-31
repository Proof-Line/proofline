"""Incremental observations over an engine-issued set of proposals."""

from pathlib import Path

import pytest

import proofline as pl
from proofline.source import compile_files


def _model() -> pl.SemanticInput:
    return pl.SemanticInput(
        compile_files(
            Path(__file__).resolve().parents[2] / "examples/physical/model.py"
        ),
        entry="Projection",
        inputs=["x=129,17:fp16", "weight=17,67:fp16"],
    )


def test_only_catalogued_entries_are_available() -> None:
    session = pl.Engine("h100").study(_model(), region=0).research(via="einsum")
    original = session.inspect(session.ids[0])
    child = original.variant(source="raise AssertionError('not a catalogued body')")
    with pytest.raises(ValueError, match="Unknown candidate"):
        session.inspect_build(child.revision)
    with pytest.raises(ValueError, match="Triton contraction"):
        session.inspect_build(original.revision)
    assert session.inspect(original.revision) == original


def test_build_does_not_overwrite_predictions_or_imply_a_measurement() -> None:
    pytest.importorskip("triton", minversion="3.4")
    study = pl.Engine("h100").study(
        _model(), region=0, budget=pl.SearchBudget(gpu_seconds=0)
    )
    session = study.research(via="einsum")
    key = next(k for k in session.ids if session.inspect(k).backend == "triton")
    original = session.inspect(key)
    estimate = next(e for e in original.evidence if e.kind == "estimate")
    assert estimate.details.to_dict()["shared_kib"] == 6

    built = session.inspect_build(key)
    assert key == built.revision == original.revision
    assert built == session.inspect(key)
    assert built.evidence[:-1] == original.evidence
    compiled = built.evidence[-1]
    assert compiled.kind == "compiled"
    assert compiled.stage == "implementation"
    assert compiled.context_revision
    assert compiled.matches(built, context_revision=compiled.context_revision)
    assert not compiled.matches(built)
    details = compiled.details.to_dict()
    assert details["shared_bytes"] > 0 and details["within_shared_limit"]
    assert details["build"]["arch"] == "sm90"
    assert details["build"]["signature"]["b_ptr"] == "*fp16"
    assert details["build"]["constexprs"]["BLOCK_K"] == 16
    assert len(details["build"]["ptx_sha256"]) == 64
    assert len(details["build"]["cubin_sha256"]) == 64
    assert "target_timing" in built.open_questions
    assert not any(e.kind.startswith("measured") for e in built.evidence)
    assert all(
        e.kind != "compiled"
        for other in session.ids
        if other != key
        for e in session.inspect(other).evidence
    )
