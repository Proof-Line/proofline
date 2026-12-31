"""Incremental observations over an engine-issued set of proposals."""

from pathlib import Path

import pytest
import torch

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


def _chain(tmp_path: Path) -> pl.SemanticInput:
    path = tmp_path / "chain.py"
    path.write_text(
        """import torch

class Chain(torch.nn.Module):
    def forward(self, x, w, v):
        return x @ w @ v
""",
        encoding="utf-8",
    )
    return pl.SemanticInput(
        compile_files(path),
        entry="Chain",
        inputs=["x=9,11:fp32", "w=11,13:fp32", "v=13,5:fp32"],
    )


def test_real_floating_counterexample_to_an_algebraically_valid_tree(
    tmp_path: Path,
) -> None:
    engine = pl.Engine("h100", "fp32")
    chain = _chain(tmp_path)
    study = engine.study(chain, region=1)
    run = study.research(via="einsum")
    results = [run.execute(k, seed=27, warmup=1, iters=3) for k in run.ids]
    assert len(results) == 2
    checks = [
        next(e for e in p.evidence if e.claim == "prepared_operands") for p in results
    ]
    assert checks[0].context_revision == checks[1].context_revision
    # The original equation can itself be planned differently by opt_einsum.
    # Neither tree may claim success solely on the strength of the real identity.
    failures = [e for e in checks if e.kind == "counterexample"]
    assert failures
    for p, e in zip(results, checks, strict=True):
        assert any(i.kind == "algebraic_proof" for i in p.evidence)
        assert e.matches(p, context_revision=e.context_revision)
        if e.kind == "counterexample":
            details = e.details.to_dict()
            assert details["calls_checked"] == 1
            assert details["last_comparison"]["max_abs_diff"] > 0
            assert not any(i.kind.startswith("measured") for i in p.evidence)

    relaxed = engine.study(chain, region=1, semantics=pl.ObservationContract(atol=1e-4))
    other = relaxed.research(via="einsum")
    for k in other.ids:
        observed = other.execute(k, seed=27, warmup=1, iters=3)
        sample, timing = observed.evidence[-2:]
        assert (sample.kind, timing.kind) == ("sample", "measured_cpu")
        assert (
            timing.context_revision
            == sample.context_revision
            != checks[0].context_revision
        )
        assert sample.details.to_dict()["calls_checked"] == 5
        assert (
            sample.details.to_dict()["context"]["inputs"]
            == checks[0].details.to_dict()["context"]["inputs"]
        )
        assert timing.details.to_dict()["summary"]["n"] == 3
        assert all(t > 0 for t in timing.details.to_dict()["samples_us"])
        assert "target_timing" in observed.open_questions
        child = observed.variant(source=observed.source + "\n# edited")
        assert not any(e.stage == "implementation" for e in child.evidence)


def test_portable_samples_reproduce_the_research_input_digests(tmp_path: Path) -> None:
    from proofline.experiments.measurement.samples import cpu_operands, hash_u8_chunks

    run = (
        pl.Engine("cpu_avx512", "fp32")
        .study(_chain(tmp_path), region=1)
        .research(via="einsum")
    )
    observation = run.verify(run.ids[0], seed=27).evidence[-1]
    context = observation.details.to_dict()["context"]
    samples = cpu_operands([(9, 11), (11, 13), (13, 5)], torch.float32, 27)
    for arg, saved in zip(samples, context["inputs"], strict=True):
        assert hash_u8_chunks(arg.view(-1).view(torch.uint8)) == saved["sha256"]
        assert arg.untyped_storage().resizable()
    assert not any(
        context["environment"][key] for key in ("autocast", "grad", "inference_mode")
    )


def test_execution_consumes_trials_not_global_rng() -> None:
    budget = pl.SearchBudget(max_trials=3, gpu_seconds=0, cost_usd=0)
    study = pl.Engine("h100").study(_model(), region=0, budget=budget)
    run = study.research(via="einsum")
    with pytest.raises(ValueError, match="Torch contraction"):
        run.verify(next(k for k in run.ids if run.inspect(k).backend == "triton"))
    key = next(k for k in run.ids if run.inspect(k).backend == "pytorch_eager")
    with pytest.raises(ValueError, match="seed"):
        run.verify(key, seed=False)
    with pytest.raises(ValueError, match="iters"):
        run.execute(key, warmup=1, iters=0)
    assert not run.trials_used

    state = torch.get_rng_state()
    with torch.inference_mode(), torch.autocast("cpu"):
        seen = run.verify(key, seed=42)
    assert seen.evidence[-1].kind == "sample"
    assert run.verify(key, seed=42) == seen
    changed = run.verify(key, seed=43)
    assert changed.evidence[-1].context_revision != seen.evidence[-1].context_revision
    assert torch.equal(state, torch.get_rng_state())
    assert run.trials_used == 3
    with pytest.raises(ValueError, match="Trial budget"):
        run.execute(key, seed=42, warmup=0, iters=1)
    assert run.inspect(key) == changed


def test_a_late_error_discards_the_whole_window(tmp_path: Path, monkeypatch) -> None:
    from proofline.host import research

    study = pl.Engine("cpu_avx512").study(
        _chain(tmp_path), region=1, semantics=pl.ObservationContract(atol=1e-4)
    )
    run = study.research(via="einsum")
    key = run.ids[0]
    original = research.load_source_file

    def instrument(path):
        module = original(path)
        name = run.inspect(key).entry_point
        entry = getattr(module, name)
        count = 0

        def faulty(*args):
            nonlocal count
            count += 1
            result = entry(*args)
            if count == 4:
                # Same bits after the write, but an observable version bump.
                args[0].copy_(args[0])
                torch.rand(1)
            return result

        setattr(module, name, faulty)
        return module

    monkeypatch.setattr(research, "load_source_file", instrument)
    state = torch.get_rng_state()
    result = run.execute(key, seed=4, warmup=1, iters=3)
    assert torch.equal(state, torch.get_rng_state())
    witness = result.evidence[-1]
    assert witness.kind == "counterexample"
    details = witness.details.to_dict()
    assert details["last_comparison"]["passed"]
    assert details["calls_checked"] == 4
    assert details["inputs_changed"] and details["rng_changed"]
    assert not any(i.kind == "measured_cpu" for i in result.evidence)
