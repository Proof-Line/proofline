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
    comparisons = (
        run.compare(),
        run.compare(context_revision=checks[0].context_revision),
    )
    for report in comparisons:
        for row, check in zip(report["rows"], checks, strict=True):
            if check.kind == "counterexample":
                assert row["candidate_id"] not in report["ranked_ids"]
                assert "counterexample_on_record" in row["exclusions"]
                assert row["counterexample_ids"] == [check.revision]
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


def test_prescribed_order_uses_the_same_cost_model_and_a_fresh_body(
    tmp_path, monkeypatch
):
    import proofline.discovery.contractions as solver

    study = pl.Engine("h100", "fp32").study(
        _chain(tmp_path),
        region=1,
        semantics=pl.ObservationContract(atol=1e-4),
        budget=pl.SearchBudget(max_candidates=3, max_trials=2),
    )
    run = study.research(via="einsum")
    first, other = run.ids
    parent = run.execute(first, seed=27, warmup=1, iters=3)
    original = run.estimate(first)
    assert parent.boundary.to_dict()["equation"] == "mk,kl,ln->mn"

    def no_search(*args, **kwargs):
        pytest.fail("A prescribed order must not repeat the portfolio search")

    monkeypatch.setattr(solver, "solve_einsum_and_hbl_io", no_search)
    assert run.transform(first, joins=[(0, 1), (3, 2)]) is parent
    # Explicitly transpose the intermediate and reverse operand roles.
    child = run.transform(first, joins=[(2, 1, "nk"), (3, 0)])
    assert child.parents == (first,) and child.origin == "prescribed_contraction"
    assert child.comparison_revision == parent.comparison_revision
    assert child.algorithm_revision != parent.algorithm_revision
    assert run.ids == (first, other, child.revision)
    assert run.inspect(first) is parent and run.estimate(first) == original
    assert not any(e.kind in ("sample", "measured_cpu") for e in child.evidence)
    proof = next(e for e in child.evidence if e.kind == "algebraic_proof")
    assert proof.details.to_dict()["summed_indices"] == ["l", "k"]
    assert "ln,kl->nk" in child.source and "nk,mk->mn" in child.source
    estimate = run.estimate(child.revision)
    assert estimate["latency_us"] == original["latency_us"] == 20
    assert estimate["flops"] == 2 * (5 * 13 * 11 + 5 * 11 * 9)
    assert estimate["peak_intermediate_bytes"] == 5 * 11 * 4
    assert estimate["peak_live_intermediate_bytes"] == 5 * 11 * 4
    assert estimate["peak_live_step"] == 0 and estimate["workspace_bytes"] is None
    assert estimate["flops"] < original["flops"]
    assert run.propose()["proposed"][0]["candidate_id"] in (other, child.revision)
    observed = run.execute(child.revision, seed=27, warmup=1, iters=3)
    context = parent.evidence[-1].context_revision
    assert set(run.compare(context_revision=context)["ranked_ids"]) == {
        first,
        child.revision,
    }
    assert run.transform(first, joins=[[2, 1], [3, 0]]) is observed
    with pytest.raises(ValueError, match="Candidate budget"):
        run.transform(first, joins=[(1, 0, "lm"), (3, 2)])
    assert run.trials_used == 2


def test_transform_refuses_foreign_entries_and_invalid_derivations_atomically(tmp_path):
    run = pl.Engine("h100").study(_chain(tmp_path), region=1).research(via="einsum")
    ids, original = run.ids, run.compare()
    for joins in (
        [(0, 1)],
        [(0, 0), (3, 2)],
        [(0, 1), (0, 2)],
        [(3, 2), (0, 1)],
        [(0, 1, "m"), (3, 2)],
        [(0, 1), (3, 2, "nm")],
        [(False, 1), (3, 2)],
        [(-1, 1), (3, 2)],
        [(0, 1, "bad code"), (3, 2)],
    ):
        with pytest.raises(ValueError):
            run.transform(ids[0], joins=joins)
    assert run.ids == ids and run.compare() == original and not run.trials_used
    kernels = pl.Engine("h100").study(_model(), region=0).research()
    with pytest.raises(ValueError, match="Unknown candidate"):
        kernels.transform(ids[0], joins=[(0, 1)])
    with pytest.raises(ValueError, match="prepared contraction"):
        kernels.transform(kernels.ids[0], joins=[(0, 1)])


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


def test_model_comparison_preserves_ties_prices_and_unknown_workspace() -> None:
    engine = pl.Engine("h100")
    study = engine.study(_model(), region=0, objective="cost_usd")
    run = study.research(via="einsum")
    result = run.compare()
    assert result["basis"] == "estimate" and not result["deployment_authorized"]
    assert set(result["best_ids"]) == set(run.ids)
    row = run.estimate(run.ids[0])
    assert row["model"] == "contraction_roofline"
    assert (
        row["objective_value"] == row["latency_us"] / 3.6e9 * engine.device.hourly_usd
    )
    assert row["throughput_per_s"] == 1e6 / row["latency_us"]
    assert row["flops"] == 2 * 129 * 17 * 67
    assert row["workspace_bytes"] is None and row["peak_intermediate_bytes"] == 0
    assert row["peak_live_intermediate_bytes"] == 0 and row["peak_live_step"] is None
    assert run.compare() == result

    strict = engine.study(
        _model(),
        region=0,
        limits=pl.OptimizationLimits(max_latency_us=0, max_workspace_bytes=0),
    ).research(via="einsum")
    assert not strict.compare()["ranked_ids"]
    assert set(strict.estimate(strict.ids[0])["exclusions"]) == {
        "latency_above_limit",
        "workspace_unknown",
    }
    # A geometry-only CUDA estimate and unpriced library workspace cannot
    # outrank the known workspace of the generated Triton program.
    kernels = engine.study(_model(), region=0, objective="workspace_bytes").research()
    (key,) = kernels.compare()["best_ids"]
    assert kernels.inspect(key).backend == "triton"
    assert kernels.estimate(key)["objective_value"] == 0
    assert any(
        "geometry_only" in row["exclusions"] for row in kernels.compare()["rows"]
    )


@pytest.mark.parametrize("m", [1024, 1027])
def test_contraction_latency_limits_use_the_native_price(m: int) -> None:
    from math import nextafter

    engine = pl.Engine("h100", "fp32")
    subject = _model().bind(inputs=[f"x={m},{m}:fp32", f"weight={m},{m}:fp32"])
    # A single compute-bound step. Four-place display rounding goes up
    # at 1024 and down at 1027. Neither should change a hard decision.
    raw = 2 * m**3 / engine.device.peak_flops("fp32") * 1e6
    assert (round(raw, 4) > raw) == (m == 1024)
    for cap, allowed in ((raw, True), (nextafter(raw, 0), False)):
        study = engine.study(
            subject, region=0, limits=pl.OptimizationLimits(max_latency_us=cap)
        )
        run = study.research(via="einsum", search_frontier=True)
        expected = [] if allowed else ["latency_above_limit"]
        assert run.ids and bool(run.compare()["ranked_ids"]) is allowed
        assert bool(run.propose()["proposed"]) is allowed
        for key in run.ids:
            row = run.estimate(key)
            assert row["latency_us"] == raw
            assert row["exclusions"] == expected
            assert run.explain(key)["latency_us"] == raw
        assert run.trials_used == 0


@pytest.mark.parametrize(("size", "dispatch_us"), [(1024, 1.0), (1027, 2.05)])
def test_kernel_limit_tracks_the_full_schedule_and_launch_price(size, dispatch_us):
    from math import nextafter

    engine = pl.Engine("h100", "fp32")
    subject = _model().bind(
        inputs=[f"x={size},{size}:fp32", f"weight={size},{size}:fp32"]
    )
    scaffold = engine.study(subject, region=0).forge(backend="triton")
    # One graph launch, or graph + a node step and PDL drain for split K.
    raw = scaffold["schedule_summary"]["est_effective_us"] + dispatch_us
    assert raw != round(raw, 3)
    assert scaffold["launch_plan"]["recommended_wall_us"] == raw
    origin = "gemm_triton_" + scaffold["launch_plan"]["recommended_regime"]
    for cap, allowed in ((raw, True), (nextafter(raw, 0), False)):
        run = engine.study(
            subject, region=0, limits=pl.OptimizationLimits(max_latency_us=cap)
        ).research()
        key = next(k for k in run.ids if run.inspect(k).origin == origin)
        assert run.estimate(key)["latency_us"] == raw
        assert (key in run.compare()["ranked_ids"]) is allowed


def test_compare_requires_one_exact_trial_context_and_never_borrows_a_price(
    tmp_path: Path,
):
    study = pl.Engine("h100", "fp32").study(
        _chain(tmp_path),
        region=1,
        objective="throughput_per_s",
        semantics=pl.ObservationContract(atol=1e-4),
    )
    run = study.research(via="einsum")
    a, b = run.ids
    model = run.compare()
    with pytest.raises(ValueError, match="Unknown CPU trial context"):
        run.compare(context_revision="other")
    first = run.execute(a, seed=27, warmup=1, iters=3).evidence[-1]
    other = run.execute(b, seed=28, warmup=1, iters=3).evidence[-1]
    assert first.context_revision != other.context_revision
    result = run.compare(context_revision=first.context_revision)
    assert result["best_ids"] == result["ranked_ids"] == [a]
    assert result["basis"] == "measured_cpu"
    assert result["environment"]["device"] == "cpu"
    assert not result["deployment_authorized"]
    winner, missing = result["rows"]
    assert winner["latency_us"] == first.details.to_dict()["summary"]["median_us_raw"]
    assert winner["worst_us"] == max(first.details.to_dict()["samples_us"])
    assert winner["timed_calls"] == 3
    assert winner["cost_usd"] is None and winner["hourly_usd"] is None
    assert "no_timing_in_context" in missing["exclusions"]
    assert missing["objective_value"] is None
    run.execute(b, seed=27, warmup=1, iters=3)
    both = run.compare(context_revision=first.context_revision)
    assert result["decision_id"] != both["decision_id"]
    assert set(both["ranked_ids"]) == {a, b}
    assert max(r["objective_value"] for r in both["rows"]) == next(
        r["objective_value"]
        for r in both["rows"]
        if r["candidate_id"] in both["best_ids"]
    )
    assert run.compare() == model


def test_latency_limit_covers_the_worst_sample_not_only_the_median() -> None:
    from proofline.optimization.objectives import EntryCost

    problem = (
        pl.Engine("h100")
        .study(
            _model(),
            region=0,
            limits=pl.OptimizationLimits(max_latency_us=5),
        )
        .problem
    )
    assert not EntryCost(latency_us=4, worst_us=5).assess(problem)["exclusions"]
    assert EntryCost(latency_us=4, worst_us=6).assess(problem)["exclusions"] == [
        "latency_above_limit"
    ]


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


def test_explanation_has_scoped_evidence_and_launch_sensitivity_not_source(tmp_path):
    import json

    run = (
        pl.Engine("h100")
        .study(_chain(tmp_path), region=1, semantics=pl.ObservationContract(atol=1e-4))
        .research(via="einsum")
    )
    a, b = run.ids
    first = run.explain(a)
    assert first["assumptions"]["most_sensitive"] == ["dispatch"]
    assert first["assumptions"]["extra_us_if_twice_as_slow"] == {
        "compute": 0,
        "bandwidth": 0,
        "dispatch": 20,
    }
    assert first["implementation"] == "unknown" and first["next"] == "verify"
    assert (
        first["algorithm"] == "algebraic_proof" and not first["deployment_authorized"]
    )
    proof = run.evidence(first["evidence"]["algorithm"])
    assert proof.matches(run.inspect(a)) and not proof.matches(run.inspect(b))
    assert proof.details.to_dict()["scope"] == "real_sum_product"
    with pytest.raises(ValueError, match="Unknown evidence"):
        run.evidence(a)
    assert first == run.explain(a)
    probe = run.profile_cpu(gemm_n=128)
    run.verify(a, seed=27)
    checked = run.explain(a)
    assert checked["candidate_id"] == first["candidate_id"] == a
    assert checked["explanation_id"] != first["explanation_id"]
    assert checked["implementation"] == "sample" and checked["next"] == "execute"
    result = run.execute(a, seed=27, warmup=1, iters=31)
    local = run.explain(a, profile_id=probe["profile_id"])
    assert local["basis"] == "cpu_estimate"
    assert (
        local["latency_us"]
        == run.estimate(a, profile_id=probe["profile_id"])["latency_us"]
    )
    assert local["evidence"]["timing"] == result.evidence[-1].revision
    assert run.evidence(local["evidence"]["timing"]) == result.evidence[-1]
    assert local["context_revision"] == result.evidence[-1].context_revision
    assert local["next"] == "learn"
    assert not any(
        field in json.dumps(local) for field in ("torch.einsum", "samples_us", "sha256")
    )
    assert run.trials_used == 3


@pytest.mark.parametrize(
    ("m", "k", "binding"), [(2048, 2048, "compute"), (4096, 1, "bandwidth")]
)
def test_sensitivity_uses_the_actual_demand(m, k, binding):
    subject = _model().bind(inputs=[f"x={m},{k}:fp32", f"weight={k},{m}:fp32"])
    run = pl.Engine("h100", "fp32").study(subject, region=0).research(via="einsum")
    report = run.explain(run.ids[0])
    assert report["assumptions"]["most_sensitive"] == [binding]
    stress = report["assumptions"]["extra_us_if_twice_as_slow"]
    assert stress[binding] == report["latency_us"]
    assert not run.trials_used


def test_no_contraction_sensitivity_for_partial_geometry():
    run = pl.Engine("h100").study(_model(), region=0).research()
    key = next(k for k in run.ids if run.estimate(k)["scope"] == "geometry_only")
    report = run.explain(key)
    assert report["assumptions"] is None and "geometry_only" in report["exclusions"]
    assert report["implementation"] == "unknown"
    assert not report["deployment_authorized"]


def test_a_nonfinite_pointwise_budget_cannot_issue_a_timing(tmp_path):
    run = pl.Engine("h100", "fp32").study(
        _chain(tmp_path),
        region=1,
        semantics=pl.ObservationContract(rtol=torch.finfo(torch.float64).max),
    ).research(via="einsum")
    result = run.execute(run.ids[0], seed=27, warmup=0, iters=1)
    check = result.evidence[-1]
    assert check.kind == "counterexample"
    assert "tolerance overflow" in check.details.to_dict()["last_comparison"]["reason"]
    assert not any(item.kind == "measured_cpu" for item in result.evidence)


@pytest.mark.parametrize("fault", ["return_input", "view_input", "freeze_storage"])
def test_value_tolerance_does_not_waive_the_operand_contract(fault, monkeypatch):
    from proofline.host import models

    study = pl.Engine("h100", "fp32").study(
        _model().bind(inputs=["x=8,4:fp32", "weight=4,4:fp32"]),
        region=0,
        semantics=pl.ObservationContract(atol=1e6),
    )
    run = study.research(via="einsum")
    key = next(k for k in run.ids if run.inspect(k).backend == "pytorch_eager")
    load = models.load_source_file

    def instrument(path):
        module = load(path)
        name = run.inspect(key).entry_point
        entry = getattr(module, name)

        def faulty(x, w):
            out = entry(x, w)
            if fault == "return_input":
                return x
            if fault == "view_input":
                return x.view_as(out)
            x.numpy()
            return out

        setattr(module, name, faulty)
        return module

    monkeypatch.setattr(models, "load_source_file", instrument)
    result = run.execute(key, seed=11, warmup=0, iters=1)
    check = result.evidence[-1]
    assert check.kind == "counterexample"
    details = check.details.to_dict()
    # Returning x itself can also violate the reference's output view kind.
    assert details["calls_checked"] == 1
    assert details["last_comparison"]["max_norm_violation"] < 1
    assert details["inputs_changed"] is (fault == "freeze_storage")
    assert details["output_aliases_match"] is (fault == "freeze_storage")
    assert not any(item.kind == "measured_cpu" for item in result.evidence)


def test_a_late_error_discards_the_whole_window(tmp_path: Path, monkeypatch) -> None:
    from proofline.host import models

    study = pl.Engine("cpu_avx512").study(
        _chain(tmp_path), region=1, semantics=pl.ObservationContract(atol=1e-4)
    )
    run = study.research(via="einsum")
    key = run.ids[0]
    original = models.load_source_file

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

    monkeypatch.setattr(models, "load_source_file", instrument)
    state = torch.get_rng_state()
    result = run.execute(key, seed=4, warmup=1, iters=3)
    assert torch.equal(state, torch.get_rng_state())
    witness = result.evidence[-1]
    assert witness.kind == "counterexample"
    report = run.explain(key)
    assert report["implementation"] == "counterexample"
    assert report["next"] == "inspect_counterexample"
    assert run.evidence(report["evidence"]["implementation"]) == witness
    details = witness.details.to_dict()
    assert details["last_comparison"]["passed"]
    assert details["calls_checked"] == 4
    assert details["inputs_changed"] and details["rng_changed"]
    assert not any(i.kind == "measured_cpu" for i in result.evidence)
