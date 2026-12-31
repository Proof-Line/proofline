"""CPU probe, local roofline and feedback never replace a target prediction."""

from pathlib import Path

import pytest
import torch

import proofline as pl
from proofline.source import compile_files


def _run(tmp_path: Path, *, device="h100", trials=6, atol=1e-4):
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
    assert local["latency_us"] == sum(s["us"] for s in local["steps"])
    assert local["steps"][0]["binding"] in {"compute", "memory", "serial"}
    rates = probe["rates"]
    # The raw CPU price uses only the measured rates and the step demand.
    cost = next(e for e in run.inspect(b).evidence if e.claim == "cost")
    demand = cost.details.to_dict()["steps"]
    assert local["latency_us"] == pytest.approx(
        sum(
            max(
                s["flops"] / rates["F_fp32"],
                s["hbm_bytes"] / rates["BW"],
                rates["tau_eager"],
            )
            * 1e6
            for s in demand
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
