"""CPU probe, local roofline and feedback never replace a target prediction."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import proofline as pl
from proofline.source import compile_files


def _run(tmp_path: Path, *, device="h100", trials=6, atol=1e-4, max_latency_us=None):
    path = tmp_path / "chain.py"
    path.write_text(
        """import torch

class Chain(torch.nn.Module):
    def forward(self, a, b, c):
        return (a @ b) @ c
""",
        encoding="utf-8",
    )
    chain = pl.SemanticInput(
        compile_files(path),
        entry="Chain",
        inputs=["a=9,11:fp32", "b=11,13:fp32", "c=13,5:fp32"],
    )
    return (
        pl.Engine(device, "fp32")
        .study(
            chain,
            region=1,
            semantics=pl.ObservationContract(atol=atol),
            limits=pl.OptimizationLimits(max_latency_us=max_latency_us),
            budget=pl.SearchBudget(max_trials=trials, gpu_seconds=0, cost_usd=0),
        )
        .research(via="einsum")
    )


def test_actual_cpu_probe_is_a_separate_pricing_domain(tmp_path):
    run = _run(tmp_path, trials=3)
    a, b = run.ids
    target = run.compare()
    before = run.verify(a, seed=27).evidence[-1]
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="gemm_n"):
        run.profile_cpu(gemm_n=0)
    with torch.inference_mode(), torch.autocast("cpu"):
        probe = run.profile_cpu(gemm_n=128)
    assert torch.equal(state, torch.get_rng_state())
    assert run.trials_used == 2
    assert not probe["environment"]["autocast"]
    assert probe["environment"]["device"] == "cpu"
    assert probe["rates"]["backend"] == "cpu"
    local = run.estimate(b, profile_id=probe["profile_id"])
    assert local["basis"] == "cpu_estimate"
    assert local["latency_us"] > 0 and local["cost_usd"] is None
    rates = probe["rates"]
    cost = next(e for e in run.inspect(b).evidence if e.claim == "cost")
    demand = cost.details.to_dict()["steps"]
    # Check every standalone time, then price only the demand that binds.
    work = traffic = launches = 0
    for i, (step, row) in enumerate(zip(demand, local["steps"], strict=True)):
        times = {
            "compute": step["flops"] / rates["F_fp32"],
            "memory": step["hbm_bytes"] / rates["BW"],
            "serial": rates["tau_eager"],
        }
        binding = max(times, key=times.__getitem__)
        assert row == {"step": i, "binding": binding, "us": times[binding] * 1e6}
        if binding == "compute":
            work += step["flops"]
        elif binding == "memory":
            traffic += step["hbm_bytes"]
        else:
            launches += 1
    assert local["latency_us"] == math.fsum(
        (
            work / rates["F_fp32"] * 1e6,
            traffic / rates["BW"] * 1e6,
            launches * (rates["tau_eager"] * 1e6),
        )
    )
    rates["tau_eager"] = 1000
    assert run.estimate(b, profile_id=probe["profile_id"]) == local
    with pytest.raises(ValueError, match="Unknown CPU profile"):
        run.estimate(b, profile_id="elsewhere")
    probe["environment"]["threads"] = 1000
    after = run.verify(a, seed=27).evidence[-1]
    assert before.context_revision != after.context_revision
    assert after.details.to_dict()["context"]["profile_id"] == probe["profile_id"]
    assert run.compare() == target
    with pytest.raises(ValueError, match="Trial budget"):
        run.profile_cpu(gemm_n=128)


@pytest.mark.parametrize(("bandwidth", "allowed"), [(1e9, True), (3.7e9, False)])
def test_identical_rates_give_identical_limits_and_sensitivity(
    tmp_path, monkeypatch, bandwidth, allowed
):
    from proofline.hardware import measure_machine

    # With these rates the two divisions round in opposite directions
    # relative to pricing the full 1436 + 908 bytes at once.
    raw = 2344 / bandwidth * 1e6
    limit = raw if allowed else math.nextafter(raw, 0)
    rates = {"BW": bandwidth, "tau_eager": 1e-7, "F_fp32": 1e12}
    target = replace(pl.GPU_PRESETS["h100"], **rates)
    run = _run(tmp_path, device=target, max_latency_us=limit)
    key = next(
        k for k in run.ids if run.inspect(k).origin == "einsum_left_to_right_baseline"
    )

    def probe(device, *, n):
        return {"backend": "cpu", **rates}

    monkeypatch.setattr(measure_machine, "measure", probe)
    profile_id = run.profile_cpu(gemm_n=128)["profile_id"]
    local = run.estimate(key, profile_id=profile_id)
    assert [s["binding"] for s in local["steps"]] == ["memory", "memory"]
    assert local["latency_us"] == run.estimate(key)["latency_us"] == raw
    expected = [] if allowed else ["latency_above_limit"]
    for profile in (None, profile_id):
        card = run.explain(key, profile_id=profile)
        assert card["exclusions"] == expected
        assert card["assumptions"]["extra_us_if_twice_as_slow"] == {
            "bandwidth": raw,
            "compute": 0,
            "dispatch": 0,
        }


def test_a_probe_does_not_apply_to_another_thread_count(tmp_path, monkeypatch):
    from proofline.experiments import contractions

    run = _run(tmp_path)
    probe = run.profile_cpu(gemm_n=128)
    env = probe["environment"]
    monkeypatch.setattr(
        contractions, "cpu_environment", lambda: {**env, "threads": env["threads"] + 1}
    )
    observation = run.verify(run.ids[0]).evidence[-1]
    assert observation.details.to_dict()["context"]["profile_id"] is None


def test_started_but_failed_probe_consumes_a_trial_and_restores_rng(
    tmp_path, monkeypatch
):
    from proofline.hardware import measure_machine

    run = _run(tmp_path, trials=1)
    state = torch.get_rng_state()

    def failed(*args, **kwargs):
        torch.rand(3)
        raise RuntimeError("probe failed")

    monkeypatch.setattr(measure_machine, "measure", failed)
    with pytest.raises(RuntimeError, match="probe failed"):
        run.profile_cpu(gemm_n=64)
    assert run.trials_used == 1 and torch.equal(state, torch.get_rng_state())
    assert run.propose()["stop_reason"] == "trial_budget"


@pytest.fixture
def controlled_clock(monkeypatch):
    """Synthetic clock and rates; the generated code still runs every call."""
    from proofline.experiments import contractions
    from proofline.hardware import measure_machine

    def rates(device, *, n):
        assert device == "cpu"
        return {"backend": "cpu", "F_fp32": 1e12, "BW": 1e12, "tau_eager": 5e-6}

    monkeypatch.setattr(measure_machine, "measure", rates)

    def execute(run, key, samples, seed=27):
        times = iter(value for us in [10, *samples] for value in (0, us * 1000))
        monkeypatch.setattr(contractions, "perf_counter_ns", lambda: next(times))
        result = run.execute(key, seed=seed, warmup=0, iters=len(samples))
        return result.evidence[-1].context_revision

    return execute


def test_feedback_keeps_the_baseline_and_reuses_a_fit_on_a_new_tree(
    tmp_path, controlled_clock
):
    run = _run(tmp_path)
    a, b = run.ids
    probe = run.profile_cpu(gemm_n=128)
    target = run.compare()
    context = controlled_clock(run, a, [30] * 9)
    controlled_clock(run, a, [32] * 9)
    controlled_clock(run, b, [35] * 9, seed=28)
    single = run.learn(context_revision=context)
    (model,) = single["models"].values()
    assert model["fit"]["status"] == "uncalibrated"
    assert model["fit"]["n_samples"] == 1  # not 18 calls, nor two windows
    assert single["rows"][0]["measured_us"] == 31
    assert single["rows"][1]["measured_us"] is None
    assert run.compare()["decision_id"] == target["decision_id"]
    assert controlled_clock(run, b, [33] * 9) == context
    calibrated = run.learn(context_revision=context)
    (model_id,) = calibrated["models"]
    fit = calibrated["models"][model_id]["fit"]
    assert fit["n_samples"] == 2 and fit["mode"] == "median_scale"
    assert fit["alpha"] == pytest.approx(3.2)
    assert fit["loo_mape_pct"] < fit["raw_mape_pct"]
    assert calibrated["rows"][0]["residual_us"] == 21
    assert calibrated["rows"][0]["prediction_role"] == "in_sample"
    assert len(calibrated["rows"][0]["timing_ids"]) == 2
    assert run.compare() == target
    child = run.transform(a, joins=[(2, 1, "nk"), (3, 0)])
    refreshed = run.learn(context_revision=context)
    assert refreshed["models"] == calibrated["models"]
    assert refreshed["decision_id"] != calibrated["decision_id"]
    forecast = refreshed["rows"][-1]
    assert forecast["candidate_id"] == child.revision
    assert forecast["model_id"] == model_id
    assert forecast["prediction_role"] == "forecast"
    assert forecast["measured_us"] is None and forecast["raw_us"] == 10
    assert forecast["latency_us"] == pytest.approx(32)
    assert (
        run.estimate(child.revision, profile_id=probe["profile_id"])["latency_us"] == 10
    )
    assert run.estimate(child.revision)["latency_us"] == 20
    assert run.learn(context_revision=context) == refreshed
    assert run.trials_used == 5


def test_learning_needs_a_profiled_context_and_distinct_reliable_trials(
    tmp_path, controlled_clock
):
    run = _run(tmp_path, device="cpu_avx512")
    a, b = run.ids
    unprofiled = controlled_clock(run, a, [20] * 9)
    run.profile_cpu(gemm_n=64)
    with pytest.raises(ValueError, match="profile"):
        run.learn(context_revision=unprofiled)
    with pytest.raises(ValueError, match="Unknown CPU trial context"):
        run.learn(context_revision="foreign")
    context = controlled_clock(run, a, [1, 1, 1, 50, 50, 50, 77, 80, 99])
    assert controlled_clock(run, b, [20] * 9) == context
    result = run.learn(context_revision=context)
    noisy = result["rows"][0]
    assert "noisy_window" in noisy["training_exclusions"]
    assert noisy["relative_iqr"] > result["max_relative_iqr"]
    (model,) = result["models"].values()
    assert model["fit"]["n_samples"] == 1 and not model["fit"]["improved"]
    tiny = controlled_clock(run, a, [10, 10])
    small = run.learn(context_revision=tiny)
    assert "insufficient_timing_calls" in small["rows"][0]["training_exclusions"]
    assert next(iter(small["models"].values()))["fit"]["n_samples"] == 0


def test_a_slow_outlier_cannot_be_hidden_by_the_forecast(tmp_path, controlled_clock):
    run = _run(tmp_path, max_latency_us=50)
    run.profile_cpu(gemm_n=128)
    a, b = run.ids
    context = controlled_clock(run, a, [20] * 8 + [100])
    controlled_clock(run, b, [20] * 9)
    result = run.learn(context_revision=context)
    assert result["ranked_ids"] == [b]
    assert result["rows"][0]["exclusions"] == ["latency_above_limit"]
    assert result["rows"][0]["measured_us"] == 20
    assert next(iter(result["models"].values()))["fit"]["n_samples"] == 1


def test_identical_paths_cannot_replace_independent_samples(controlled_clock):
    subject = pl.SemanticInput(
        compile_files(
            Path(__file__).resolve().parents[2] / "examples/physical/model.py"
        ),
        entry="Projection",
        inputs=["x=9,11:fp32", "weight=11,13:fp32"],
    )
    run = pl.Engine("h100").study(subject, region=0).research(via="einsum")
    run.profile_cpu(gemm_n=128)
    a, b = run.ids
    context = controlled_clock(run, a, [20] * 9)
    controlled_clock(run, b, [21] * 9)
    result = run.learn(context_revision=context)
    assert "duplicate_path" in result["rows"][1]["training_exclusions"]
    assert next(iter(result["models"].values()))["fit"]["n_samples"] == 1


def test_no_gain_keeps_identity_and_another_regime_gets_no_fit(
    tmp_path, controlled_clock, monkeypatch
):
    from proofline.hardware import measure_machine

    # The two ordinary trees are dispatch-bound; a large outer product isn't.
    def rates(device, *, n):
        return {"backend": "cpu", "F_fp32": 1e12, "BW": 1e9, "tau_eager": 5e-6}

    monkeypatch.setattr(measure_machine, "measure", rates)
    run = _run(tmp_path)
    run.profile_cpu(gemm_n=128)
    a, b = run.ids
    context = controlled_clock(run, a, [10] * 9)
    controlled_clock(run, b, [10] * 9)
    run.transform(a, joins=[(0, 2), (3, 1)])
    result = run.learn(context_revision=context)
    serial, memory = result["models"].values()
    assert serial["fit"]["status"] == "identity_kept"
    assert serial["fit"]["n_samples"] == 2
    assert memory["fit"]["n_samples"] == 0
    assert memory["scope"]["bindings"] == ["memory", "memory"]
    assert all(row["latency_us"] == row["raw_us"] for row in result["rows"])


def test_feedback_changes_the_next_trial_without_repricing_the_target(
    tmp_path, controlled_clock, monkeypatch
):
    from proofline.hardware import measure_machine

    def rates(device, *, n):
        return {"backend": "cpu", "F_fp32": 1e12, "BW": 2e9, "tau_eager": 5e-6}

    monkeypatch.setattr(measure_machine, "measure", rates)
    run = _run(tmp_path)
    a, b = run.ids
    run.profile_cpu(gemm_n=128)
    sibling = run.transform(a, joins=[(2, 1, "nk"), (3, 0)]).revision
    outer = run.transform(a, joins=[(0, 2), (3, 1)]).revision
    original = run.compare()
    context = controlled_clock(run, a, [30] * 9)
    controlled_clock(run, b, [32] * 9)
    controlled_clock(run, outer, [45] * 9, seed=42)

    # By raw price the sibling looks best: 10 us vs ~26 us. On this
    # context its dispatch model now predicts 31 us. The other seed is
    # neither a training point nor a reason to skip the unseen regime.
    assert run.propose()["proposed"][0]["candidate_id"] == sibling
    feedback = run.learn(context_revision=context)
    plan = run.propose(context_revision=context)
    assert plan["comparison_id"] == feedback["decision_id"]
    assert plan["basis"] == "cpu_prediction"
    assert plan["trial"] == {"seed": 27, "warmup": 0, "iters": 9}
    assert plan["proposed"][0]["candidate_id"] == outer
    assert plan["excluded"][sibling] == ["batch_full"]
    assert run.trials_used == 4
    with pytest.raises(ValueError, match="local CPU"):
        run.propose(quotes={}, context_revision=context)
    controlled_clock(run, outer, [24] * 9)
    assert (
        run.propose(context_revision=context)["proposed"][0]["candidate_id"] == sibling
    )
    assert run.compare() == original


def test_local_trial_selection_rechecks_the_profile_and_timing_window(
    tmp_path, controlled_clock, monkeypatch
):
    from proofline.experiments import contractions

    run = _run(tmp_path)
    original = run.profile_cpu(gemm_n=128)
    a, _ = run.ids
    check = run.verify(a).evidence[-1].context_revision
    with pytest.raises(ValueError, match="timing window"):
        run.propose(context_revision=check)
    context = controlled_clock(run, a, [15] * 9)
    assert run.propose(context_revision=context)["proposed"]
    env = original["environment"]
    with monkeypatch.context() as patch:
        patch.setattr(
            contractions,
            "cpu_environment",
            lambda: {**env, "threads": env["threads"] + 1},
        )
        with pytest.raises(ValueError, match="environment"):
            run.propose(context_revision=context)
    old = run.learn(context_revision=context)
    run.profile_cpu(gemm_n=256)
    assert run.learn(context_revision=context) == old
    with pytest.raises(ValueError, match="active profile"):
        run.propose(context_revision=context)
    assert run.trials_used == 4


def test_a_counterexample_cannot_be_a_training_point(tmp_path, controlled_clock):
    run = _run(tmp_path, atol=0)
    run.profile_cpu(gemm_n=128)
    contexts = {controlled_clock(run, key, [12] * 9) for key in run.ids}
    (context,) = contexts
    result = run.learn(context_revision=context)
    failures = [
        r for r in result["rows"] if "counterexample_on_record" in r["exclusions"]
    ]
    assert failures
    for row in failures:
        assert "counterexample_on_record" in row["training_exclusions"]
        assert row["candidate_id"] not in result["ranked_ids"]
        assert row["measured_us"] is None
    assert sum(m["fit"]["n_samples"] for m in result["models"].values()) == 2 - len(
        failures
    )
