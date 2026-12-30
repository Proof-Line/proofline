"""Tests for Pillar 3: stochastic queuing, network calculus, and P99 serving bounds."""

from __future__ import annotations

import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from proofline.serving.queuing import (
    ArrivalEnvelope,
    DeploymentCandidate,
    LatencyRateCurve,
    TrafficProfile,
    _evaluate_traffic_on_params,
    analyze_stochastic_serving,
    compare_burst_deployments,
    concat_latency_rate_curves,
    erlang_c_probability,
    kingman_wait_s,
    pd_pipeline_snc_bounds,
    snc_bounds,
    to_pcc_queuing_kwargs,
)


def _require_native_serving() -> tuple[Any, Any]:
    try:
        from proofline.serving.economics import analyze_serving_slo
        from proofline.serving.models import resolve_llm_config
    except ImportError as exc:
        pytest.skip(f"native serving extension unavailable in this interpreter: {exc}")
    return analyze_serving_slo, resolve_llm_config


def _frac(pair: list[int]) -> Fraction:
    assert isinstance(pair, list) and len(pair) == 2
    num, den = pair
    assert isinstance(num, int) and isinstance(den, int) and den > 0
    return Fraction(num, den)


def test_zero_external_top_level_imports() -> None:
    """Importing proofline.serving.queuing must never pull in z3, numpy, or torch."""
    repo_root = str(Path(__file__).resolve().parents[2])
    code = (
        "import sys\n"
        "for banned in ('z3', 'numpy', 'torch'):\n"
        "    sys.modules[banned] = None\n"
        "import proofline.serving.queuing as q\n"
        "assert hasattr(q, 'TrafficProfile')\n"
        "assert hasattr(q, 'analyze_stochastic_serving')\n"
        "assert hasattr(q, 'compare_burst_deployments')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={
            **dict(__import__("os").environ),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": repo_root
            + (
                __import__("os").pathsep + __import__("os").environ["PYTHONPATH"]
                if __import__("os").environ.get("PYTHONPATH")
                else ""
            ),
        },
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"


def test_deterministic_limit_recovers_steady_state_floors() -> None:
    """At CV_a = CV_prompt = CV_gen = 0 (and sigma=0), queuing & tail inflation vanish."""
    analyze_serving_slo, resolve_llm_config = _require_native_serving()
    cfg = resolve_llm_config("llama3-70b")
    slo_ref = analyze_serving_slo(
        cfg,
        "h100",
        num_gpus=1,
        prompt_len=4096,
        gen_len=512,
        quant="fp8",
        kv_pool_util=0.90,
        ttft_slo_ms=2000.0,
        tpot_slo_ms=50.0,
    )
    floor_ttft = slo_ref["batch_sweep"][0]["TTFT_ms"]
    floor_tpot = slo_ref["batch_sweep"][0]["TPOT_ms"]

    # Low traffic (E[B] < 1): recovers unloaded B=1 TTFT and TPOT floors identically.
    tp_low = TrafficProfile(
        arrival_rate_rps=0.05,
        arrival_cv=0.0,
        prompt_len=4096,
        gen_len=512,
        prompt_cv=0.0,
        gen_cv=0.0,
        burst_tokens_sigma=0.0,
        ttft_p99_slo_ms=2000.0,
        tpot_p99_slo_ms=50.0,
    )
    res_low = analyze_stochastic_serving(
        cfg, "h100", tp_low, quant="fp8", num_gpus=1, kv_pool_util=0.90
    )
    assert res_low["is_stable"] is True
    assert res_low["meets_p99_slo"] is True
    assert res_low["ttft_physical_floor_ms"] == pytest.approx(floor_ttft, rel=1e-9)
    assert res_low["ttft_mean_ms"] == pytest.approx(floor_ttft, rel=1e-9)
    assert res_low["ttft_p95_ms"] == pytest.approx(floor_ttft, rel=1e-9)
    assert res_low["ttft_p99_ms"] == pytest.approx(floor_ttft, rel=1e-9)
    assert res_low["ttft_snc_bound_ms"] == pytest.approx(floor_ttft, rel=1e-9)
    assert res_low["tpot_physical_floor_ms"] == pytest.approx(floor_tpot, rel=1e-9)
    assert res_low["tpot_mean_ms"] == pytest.approx(floor_tpot, rel=1e-9)
    assert res_low["tpot_p99_ms"] == pytest.approx(floor_tpot, rel=1e-9)

    # Moderate deterministic traffic (1 < E[B] < B_max): zero queuing wait, TPOT_p99 == TPOT_mean.
    tp_mid = TrafficProfile(
        arrival_rate_rps=0.35,
        arrival_cv=0.0,
        prompt_len=4096,
        gen_len=512,
        prompt_cv=0.0,
        gen_cv=0.0,
        ttft_p99_slo_ms=2000.0,
        tpot_p99_slo_ms=50.0,
    )
    res_mid = analyze_stochastic_serving(
        cfg, "h100", tp_mid, quant="fp8", num_gpus=1, kv_pool_util=0.90
    )
    assert res_mid["is_stable"] is True
    assert res_mid["expected_kv_concurrency"] > 1.0
    assert res_mid["ttft_mean_ms"] == pytest.approx(floor_ttft, rel=1e-9)
    assert res_mid["ttft_p99_ms"] == pytest.approx(floor_ttft, rel=1e-9)
    assert res_mid["tpot_p99_ms"] == pytest.approx(res_mid["tpot_mean_ms"], rel=1e-9)
    assert res_mid["tpot_mean_ms"] > floor_tpot


def test_instability_detection_compute_and_kv_saturation() -> None:
    """Violating compute stability (rho >= 1) or KV slot cap (lambda * E[R] >= B_max) marks unstable."""
    _, resolve_llm_config = _require_native_serving()
    cfg = resolve_llm_config("llama3-70b")

    # 1xH100 (0.85) has B_max = 1 -> mu_service ~ 0.0907 req/s.
    # Arrival rate 0.15 req/s exceeds B_max = 1 (E[B] ~ 1.65 > 1) and compute capacity.
    tp_over_kv = TrafficProfile(
        arrival_rate_rps=0.15,
        arrival_cv=1.0,
        prompt_len=4096,
        gen_len=512,
    )
    res_over_kv = analyze_stochastic_serving(
        cfg, "h100", tp_over_kv, quant="fp8", num_gpus=1, kv_pool_util=0.85
    )
    assert res_over_kv["max_kv_batch_per_replica"] == 1
    assert res_over_kv["expected_kv_concurrency"] > 1.0
    assert res_over_kv["utilization_rho"] >= 1.0
    assert res_over_kv["is_stable"] is False
    assert res_over_kv["meets_p99_slo"] is False
    assert math.isinf(res_over_kv["ttft_mean_ms"])
    assert math.isinf(res_over_kv["ttft_p99_ms"])
    assert res_over_kv["rational_witness"]["is_stable"] is False

    # 1xH100 (0.90) has B_max = 7 -> mu_service ~ 0.585 req/s; lambda = 0.70 must be unstable.
    tp_over_7 = TrafficProfile(
        arrival_rate_rps=0.70,
        arrival_cv=0.0,
        prompt_len=4096,
        gen_len=512,
        prompt_cv=0.0,
        gen_cv=0.0,
    )
    res_over_7 = analyze_stochastic_serving(
        cfg, "h100", tp_over_7, quant="fp8", num_gpus=1, kv_pool_util=0.90
    )
    assert res_over_7["max_kv_batch_per_replica"] == 7
    assert res_over_7["is_stable"] is False
    assert res_over_7["meets_p99_slo"] is False
    assert res_over_7["rational_witness"]["is_stable"] is False

    # 2xH100 TP=2 has mu_prefill ~ 6.26 req/s (compute-bound before B_max=96); lambda = 7.0 is unstable.
    tp_over_compute = TrafficProfile(
        arrival_rate_rps=7.0,
        arrival_cv=1.0,
        prompt_len=4096,
        gen_len=512,
    )
    res_over_compute = analyze_stochastic_serving(
        cfg, "h100", tp_over_compute, quant="fp8", num_gpus=2, kv_pool_util=0.85
    )
    assert res_over_compute["rho_compute"] > 1.0
    assert res_over_compute["is_stable"] is False
    assert res_over_compute["meets_p99_slo"] is False


def test_monotonicity_in_lambda_cv_a_cv_s_and_sigma() -> None:
    """Verify strict monotonicity across arrival rate, CV_a, prompt/gen CV_s, and SNC burst sigma."""
    _, resolve_llm_config = _require_native_serving()
    cfg = resolve_llm_config("llama3-70b")

    # 1) Strict monotonicity in arrival rate lambda (and realized cost strictly decreases!)
    rates = [0.05, 0.15, 0.25, 0.40]
    by_rate = [
        analyze_stochastic_serving(
            cfg,
            "h100",
            TrafficProfile(arrival_rate_rps=r, arrival_cv=1.0, prompt_len=4096, gen_len=512),
            quant="fp8",
            num_gpus=1,
            kv_pool_util=0.90,
        )
        for r in rates
    ]
    for prev, curr in zip(by_rate, by_rate[1:], strict=False):
        assert prev["is_stable"] and curr["is_stable"]
        assert prev["expected_kv_concurrency"] < curr["expected_kv_concurrency"]
        assert prev["ttft_physical_floor_ms"] <= prev["ttft_mean_ms"] <= prev["ttft_p95_ms"] <= prev["ttft_p99_ms"]
        assert prev["ttft_mean_ms"] < curr["ttft_mean_ms"]
        assert prev["ttft_p95_ms"] < curr["ttft_p95_ms"]
        assert prev["ttft_p99_ms"] < curr["ttft_p99_ms"]
        assert prev["tpot_p99_ms"] < curr["tpot_p99_ms"]
        assert curr["realized_usd_per_1m_output_tokens"] < prev["realized_usd_per_1m_output_tokens"]
        assert curr["realized_usd_per_1m_output_tokens"] > curr["saturated_usd_per_1m_output_tokens"]

    # 2) Strict monotonicity in arrival burstiness CV_a
    cvs = [0.0, 0.5, 1.0, 2.0, 3.0]
    by_ca = [
        analyze_stochastic_serving(
            cfg,
            "h100",
            TrafficProfile(
                arrival_rate_rps=0.20,
                arrival_cv=cv,
                prompt_len=4096,
                gen_len=512,
                prompt_cv=0.5,
                gen_cv=0.5,
            ),
            quant="fp8",
            num_gpus=1,
            kv_pool_util=0.90,
        )
        for cv in cvs
    ]
    for prev, curr in zip(by_ca, by_ca[1:], strict=False):
        assert prev["ttft_mean_ms"] < curr["ttft_mean_ms"]
        assert prev["ttft_p95_ms"] < curr["ttft_p95_ms"]
        assert prev["ttft_p99_ms"] < curr["ttft_p99_ms"]
        assert prev["tpot_p99_ms"] < curr["tpot_p99_ms"]
        assert curr["goodput_rps"] <= prev["goodput_rps"]

    # 3) Strict monotonicity in service variability CV_s (both prompt_cv and gen_cv)
    prompt_cvs = [0.0, 0.25, 0.5, 1.0, 1.5]
    by_pcv = [
        analyze_stochastic_serving(
            cfg,
            "h100",
            TrafficProfile(
                arrival_rate_rps=0.20,
                arrival_cv=1.0,
                prompt_len=4096,
                gen_len=512,
                prompt_cv=pcv,
                gen_cv=0.5,
            ),
            quant="fp8",
            num_gpus=1,
            kv_pool_util=0.90,
        )
        for pcv in prompt_cvs
    ]
    for prev, curr in zip(by_pcv, by_pcv[1:], strict=False):
        assert prev["effective_service_cv"] < curr["effective_service_cv"]
        assert prev["ttft_mean_ms"] < curr["ttft_mean_ms"]
        assert prev["ttft_p99_ms"] < curr["ttft_p99_ms"]
        assert prev["tpot_p99_ms"] < curr["tpot_p99_ms"]

    gen_cvs = [0.0, 0.25, 0.5, 1.0, 1.5]
    by_gcv = [
        analyze_stochastic_serving(
            cfg,
            "h100",
            TrafficProfile(
                arrival_rate_rps=0.20,
                arrival_cv=1.0,
                prompt_len=4096,
                gen_len=512,
                prompt_cv=0.5,
                gen_cv=gcv,
            ),
            quant="fp8",
            num_gpus=1,
            kv_pool_util=0.90,
        )
        for gcv in gen_cvs
    ]
    for prev, curr in zip(by_gcv, by_gcv[1:], strict=False):
        assert prev["effective_service_cv"] < curr["effective_service_cv"]
        assert prev["ttft_mean_ms"] < curr["ttft_mean_ms"]
        assert prev["ttft_p99_ms"] < curr["ttft_p99_ms"]
        assert prev["tpot_p99_ms"] < curr["tpot_p99_ms"]

    # 4) Strict linear monotonicity in SNC burst tokens sigma
    sigmas = [0.0, 4096.0, 16384.0, 32768.0]
    by_sigma = [
        analyze_stochastic_serving(
            cfg,
            "h100",
            TrafficProfile(
                arrival_rate_rps=0.15,
                arrival_cv=0.0,
                prompt_len=4096,
                gen_len=512,
                prompt_cv=0.0,
                gen_cv=0.0,
                burst_tokens_sigma=sig,
            ),
            quant="fp8",
            num_gpus=1,
            kv_pool_util=0.90,
        )
        for sig in sigmas
    ]
    for prev, curr in zip(by_sigma, by_sigma[1:], strict=False):
        assert prev["ttft_snc_bound_ms"] < curr["ttft_snc_bound_ms"]
        assert prev["ttft_p99_ms"] < curr["ttft_p99_ms"]
        assert prev["snc_backlog_bound_tokens"] < curr["snc_backlog_bound_tokens"]


def test_kingman_and_erlang_c_exact_properties() -> None:
    """Verify Kingman regime hierarchy (D/D/1 < M/D/1 < M/M/1 < bursty) and Erlang-C identities."""
    rho = 0.6
    es = 0.5
    dd1 = kingman_wait_s(rho, 0.0, 0.0, es)
    md1 = kingman_wait_s(rho, 1.0, 0.0, es)
    mm1 = kingman_wait_s(rho, 1.0, 1.0, es)
    bursty = kingman_wait_s(rho, 2.25, 1.0, es)
    assert dd1 == 0.0
    assert dd1 < md1 < mm1 < bursty
    assert mm1 == pytest.approx(2.0 * md1, rel=1e-12)
    assert math.isinf(kingman_wait_s(1.0, 1.0, 1.0, es))

    # Erlang-C at c=1 equals offered load rho exactly; at c=2, a=1 equals 1/3 exactly.
    assert erlang_c_probability(1, 0.37) == pytest.approx(0.37, rel=1e-12)
    assert erlang_c_probability(2, 1.0) == pytest.approx(1.0 / 3.0, rel=1e-12)
    # Overflow safety at huge c = 512
    p_large = erlang_c_probability(512, 200.0)
    assert 0.0 <= p_large < 1e-6


def test_llama3_70b_h100_crossover_low_traffic_vs_high_load_and_burst() -> None:
    """Real Llama-3-70B FP8 4096+512 comparison: 1xH100(0.85), 1xH100(0.90), 2xH100(TP=2).

    Verifies:
    - 1xH100 (0.90) wins at low traffic (E[B] <= 7) on realized $/1M tok (half the cost of 2xH100),
    - 2xH100 (TP=2) wins past crossover arrival rate lambda*,
    - At fixed arrival rate near the crossover, high burst CV_a flips winner from 1xH100(0.90) to 2xH100(TP=2)!
    """
    _, resolve_llm_config = _require_native_serving()
    cfg = resolve_llm_config("llama3-70b")
    candidates = [
        DeploymentCandidate(
            label="1xH100 (0.85)", gpu="h100", num_gpus=1, quant="fp8", kv_pool_util=0.85
        ),
        DeploymentCandidate(
            label="1xH100 (0.90)", gpu="h100", num_gpus=1, quant="fp8", kv_pool_util=0.90
        ),
        DeploymentCandidate(
            label="2xH100 (TP=2)", gpu="h100", num_gpus=2, quant="fp8", kv_pool_util=0.85
        ),
    ]

    traffic_grid = [
        # Deterministic low -> high
        TrafficProfile(arrival_rate_rps=0.10, arrival_cv=0.0, prompt_len=4096, gen_len=512, prompt_cv=0.0, gen_cv=0.0),
        TrafficProfile(arrival_rate_rps=0.50, arrival_cv=0.0, prompt_len=4096, gen_len=512, prompt_cv=0.0, gen_cv=0.0),
        TrafficProfile(arrival_rate_rps=1.00, arrival_cv=0.0, prompt_len=4096, gen_len=512, prompt_cv=0.0, gen_cv=0.0),
        # Poisson (CV_a = 1.0)
        TrafficProfile(arrival_rate_rps=0.10, arrival_cv=1.0, prompt_len=4096, gen_len=512, prompt_cv=0.5, gen_cv=0.5),
        TrafficProfile(arrival_rate_rps=0.21, arrival_cv=1.0, prompt_len=4096, gen_len=512, prompt_cv=0.5, gen_cv=0.5),
        TrafficProfile(arrival_rate_rps=0.40, arrival_cv=1.0, prompt_len=4096, gen_len=512, prompt_cv=0.5, gen_cv=0.5),
        TrafficProfile(arrival_rate_rps=2.00, arrival_cv=1.0, prompt_len=4096, gen_len=512, prompt_cv=0.5, gen_cv=0.5),
        # High burst (CV_a = 2.5) at the SAME arrival rate lambda = 0.21 req/s!
        TrafficProfile(arrival_rate_rps=0.21, arrival_cv=2.5, prompt_len=4096, gen_len=512, prompt_cv=0.5, gen_cv=0.5),
        TrafficProfile(arrival_rate_rps=0.50, arrival_cv=2.5, prompt_len=4096, gen_len=512, prompt_cv=0.5, gen_cv=0.5),
    ]

    comp = compare_burst_deployments(cfg, candidates, traffic_grid)

    # Confirm Proofline physical KV capacities match exact native values
    by_label = {c["label"]: c for c in comp["candidates"]}
    assert by_label["1xH100 (0.85)"]["max_kv_batch_fleet"] == 1
    assert by_label["1xH100 (0.90)"]["max_kv_batch_fleet"] == 7
    assert by_label["2xH100 (TP=2)"]["max_kv_batch_fleet"] == 96
    assert by_label["2xH100 (TP=2)"]["tp_degree"] == 2

    rows = comp["grid_results"]
    # Deterministic: 1xH100 (0.90) wins at low load (lam=0.10, 0.50), 2xH100 wins at lam=1.00
    assert rows[0]["winner"] == "1xH100 (0.90)"
    assert rows[1]["winner"] == "1xH100 (0.90)"
    assert rows[1]["evaluations"]["1xH100 (0.90)"]["expected_kv_concurrency"] <= 7.0
    assert rows[2]["winner"] == "2xH100 (TP=2)"

    # Poisson (CV_a = 1.0): 1xH100 (0.90) wins at low traffic (0.10 and 0.21) at half the $/1M cost!
    assert rows[3]["winner"] == "1xH100 (0.90)"
    assert rows[3]["evaluations"]["1xH100 (0.90)"]["realized_usd_per_1m_output_tokens"] == pytest.approx(
        0.5 * rows[3]["evaluations"]["2xH100 (TP=2)"]["realized_usd_per_1m_output_tokens"],
        rel=1e-6,
    )
    assert rows[4]["winner"] == "1xH100 (0.90)"  # lam=0.21, CV_a=1.0
    # Past crossover lambda* (~0.227): 2xH100 (TP=2) wins!
    assert rows[5]["winner"] == "2xH100 (TP=2)"  # lam=0.40, CV_a=1.0
    assert rows[6]["winner"] == "2xH100 (TP=2)"  # lam=2.00, CV_a=1.0

    # High burst (CV_a = 2.5) at SAME lam=0.21: 1xH100 (0.90) breaches P99 TTFT SLO -> 2xH100 (TP=2) wins!
    assert rows[7]["evaluations"]["1xH100 (0.90)"]["meets_p99_slo"] is False
    assert rows[7]["winner"] == "2xH100 (TP=2)"
    assert rows[8]["winner"] == "2xH100 (TP=2)"

    # Verify crossover arrival rate lambda* shrinks monotonically as burstiness CV_a grows!
    cross_det = comp["crossover_by_cv"][0.0][0]
    cross_pois = comp["crossover_by_cv"][1.0][0]
    cross_burst = comp["crossover_by_cv"][2.5][0]
    assert cross_det["from_candidate"] == "1xH100 (0.90)"
    assert cross_det["to_candidate"] == "2xH100 (TP=2)"
    # Paying for all prompts saturates service before the seven KV slots fill.
    limited = by_label["1xH100 (0.90)"]
    assert limited["service_capacity_rps"] == pytest.approx(limited["saturated_output_tok_per_s"] / 512)
    assert cross_det["crossover_arrival_rate_rps"] == pytest.approx(limited["service_capacity_rps"])
    assert cross_det["crossover_concurrency_b"] == pytest.approx(6.187, abs=1e-3)
    assert cross_burst["crossover_arrival_rate_rps"] < cross_pois["crossover_arrival_rate_rps"] < cross_det["crossover_arrival_rate_rps"]
    assert cross_pois["crossover_concurrency_b"] < 7.0


def test_pd_two_stage_snc_concatenation_matches_lean_theorem() -> None:
    """Verify PD min-plus service-curve concatenation matches Lean theorems exactly.

    Checks:
    1. (R_1, T_1) ⊗ (R_2, T_2) == (min(R_1, R_2), T_1 + T_2),
    2. Exact min-plus infimum attainment across split points v ∈ [0, u],
    3. Exact backlog B* = σ + ρ*(T_1 + T_2) and delay D* = (T_1 + T_2) + σ / min(R_1, R_2),
    4. "Pay Bursts Only Once" strict improvement with exact savings σ / max(R_1, R_2),
    5. Instability when ρ > min(R_1, R_2).
    """
    prefill = LatencyRateCurve(rate=12000.0, latency_s=0.16)
    decode = LatencyRateCurve(rate=4500.0, latency_s=0.025)
    combined = concat_latency_rate_curves(prefill, decode)

    # 1) Exact (min(R_1, R_2), T_1 + T_2)
    assert combined.rate == min(prefill.rate, decode.rate)
    assert combined.latency_s == pytest.approx(prefill.latency_s + decode.latency_s, rel=1e-12)

    # 2) Direct pointwise verification of min_v (β_1(v) + β_2(u - v)) == β_{combined}(u)
    for u in [0.0, 0.10, 0.185, 0.25, 0.50, 2.0]:
        splits = [u * i / 400.0 for i in range(401)]
        # Include exact Lean attainment witnesses: min(u, T1), T1, u - T2 (when in [0, u])
        for w in (min(u, prefill.latency_s), prefill.latency_s, u - decode.latency_s):
            if 0.0 <= w <= u:
                splits.append(w)
        lhs = combined.evaluate(u)
        rhs_vals = [prefill.evaluate(v) + decode.evaluate(u - v) for v in splits]
        assert all(lhs <= val + 1e-12 for val in rhs_vals)
        assert min(rhs_vals) == pytest.approx(lhs, abs=1e-9)

    # 3) Exact rational backlog, delay, and Pay Bursts Only Once savings
    env = ArrivalEnvelope(sigma=8192.0, rho=3000.0)
    res = pd_pipeline_snc_bounds(env, prefill, decode)
    assert res["is_stable"] is True
    rat = res["rational"]
    sig_q = _frac(rat["sigma"])
    rho_q = _frac(rat["rho"])
    r1_q = _frac(rat["prefill_rate"])
    t1_q = _frac(rat["prefill_latency_s"])
    r2_q = _frac(rat["decode_rate"])
    t2_q = _frac(rat["decode_latency_s"])
    r_min_q = min(r1_q, r2_q)
    r_max_q = max(r1_q, r2_q)

    assert _frac(rat["rate"]) == r_min_q
    assert _frac(rat["latency_s"]) == t1_q + t2_q
    assert _frac(rat["backlog_bound"]) == sig_q + rho_q * (t1_q + t2_q)
    assert _frac(rat["delay_bound_s"]) == (t1_q + t2_q) + sig_q / r_min_q
    assert _frac(rat["pay_bursts_only_once_savings_s"]) == sig_q / r_max_q
    assert res["delay_bound_s"] < res["naive_sum_delay_s"]
    assert res["naive_sum_delay_s"] - res["delay_bound_s"] == pytest.approx(
        float(sig_q / r_max_q), rel=1e-12
    )

    # 4) Single-stage SNC stability check & unstable PD pipeline check
    single = snc_bounds(env, decode)
    assert single["is_stable"] is True
    assert single["backlog_bound"] == pytest.approx(8192.0 + 3000.0 * 0.025, rel=1e-12)
    assert single["delay_bound_s"] == pytest.approx(0.025 + 8192.0 / 4500.0, rel=1e-12)

    unstable_env = ArrivalEnvelope(sigma=8192.0, rho=5000.0)  # > min(12000, 4500)
    unstable_res = pd_pipeline_snc_bounds(unstable_env, prefill, decode)
    assert unstable_res["is_stable"] is False
    assert math.isinf(unstable_res["delay_bound_s"])
    assert math.isinf(unstable_res["backlog_bound"])


def test_rational_witness_exact_consistency_for_pillar5() -> None:
    """Verify Pillar 5 QueuingStabilityWitness rational dictionary has exact Fraction invariants."""
    _, resolve_llm_config = _require_native_serving()
    cfg = resolve_llm_config("llama3-70b")
    tp = TrafficProfile(
        arrival_rate_rps=0.15,
        arrival_cv=1.0,
        prompt_len=4096,
        gen_len=512,
        burst_tokens_sigma=4096.0,
        ttft_p99_slo_ms=2000.0,
        tpot_p99_slo_ms=50.0,
    )
    res: dict[str, Any] = analyze_stochastic_serving(
        cfg, "h100", tp, quant="fp8", num_gpus=1, kv_pool_util=0.90
    )
    w = res["rational_witness"]
    assert w["schema_version"] == "pcc-v1"
    assert w["claim_kind"] == "queuing_stability"
    assert w["arrival_units"] == "requests_per_s"
    assert w["snc_units"] == "prompt_tokens"
    assert w["is_stable"] is True
    assert w["snc_meets_slo"] is True

    lam = _frac(w["arrival_rps"])
    mu = _frac(w["service_cap_rps"])
    rho = _frac(w["utilization_rho"])
    eb = _frac(w["kv_concurrency_expected"])
    bmax = _frac(w["kv_batch_cap"])
    t_srv = _frac(w["snc_latency_s"])
    sigma = _frac(w["snc_burst"])
    r_srv = _frac(w["snc_rate"])
    rho_arr = _frac(w["snc_arrival_rate"])
    d_bound = _frac(w["snc_delay_bound_s"])
    d_slo = _frac(w["slo_delay_s"])
    realized = _frac(w["realized_usd_per_1m_output_tokens"])
    saturated = _frac(w["saturated_usd_per_1m_output_tokens"])

    assert lam >= 0 and mu > 0 and lam < mu
    assert rho == lam / mu
    assert eb < bmax
    assert rho_arr == lam * 4096
    assert rho_arr <= r_srv
    assert d_bound == t_srv + sigma / r_srv
    assert d_bound <= d_slo
    assert realized > saturated

    kwargs = to_pcc_queuing_kwargs(res)
    assert kwargs["arrival_rps"] == lam
    assert kwargs["service_cap_rps"] == mu
    assert kwargs["snc_arrival_rate"] == rho_arr
    assert kwargs["snc_burst"] == sigma
    assert kwargs["snc_rate"] == r_srv
    assert kwargs["snc_latency_s"] == t_srv
    assert kwargs["slo_delay_s"] == d_slo


def test_near_boundary_exact_fraction_zero_witness_divergence() -> None:
    """Bug 3A regression: <=1e-9 gaps below B_max or mu_service must NEVER flip witness stability."""
    # Synthetic physical params: B_max=2, TTFT=100ms, TPOT=10ms, gen_len=90 -> E[R]=1.0s, mu=2.0 req/s
    params = {
        "fits_vram": True,
        "dp_replicas": 1,
        "tp_degree": 1,
        "max_kv_batch_per_replica": 2,
        "b_max": 2,
        "fleet_hourly_usd": 2.8,
        "sweep": [
            {"active_concurrency_fleet": 1, "TTFT_ms": 100.0, "TPOT_ms": 10.0, "output_tok_per_s": 100.0},
            {"active_concurrency_fleet": 2, "TTFT_ms": 100.0, "TPOT_ms": 10.0, "output_tok_per_s": 200.0},
        ],
        "ttft_floor_ms": 100.0,
        "tpot_floor_ms": 10.0,
        "saturated_output_tok_per_s": 200.0,
        "saturated_usd_per_1m": (2.8 * 1e6) / (3600.0 * 200.0),
        "mu_prefill_rps": 10.0,
        "mu_decode_rps": 200.0 / 90.0,
        "mu_compute_rps": 200.0 / 90.0,
        "mu_kv_rps": 2.0,
        "mu_service_rps": 2.0,
        "chunked_prefill": True,
        "prompt_len": 4096,
        "gen_len": 90,
    }
    slo_stub = {"model": "synthetic", "device": "h100", "quant_label": "fp8", "num_gpus": 1}

    # Test margins from 1e-8 down to 1 ULP (nextafter) below B_max = 2.0 / mu = 2.0
    near_lams = [
        2.0 - 1e-8,
        2.0 - 2e-10,  # eb = 1.9999999998 (exact Bug 3A reproducer!)
        2.0 - 1e-12,
        math.nextafter(2.0, 0.0),
    ]
    for lam in near_lams:
        tp = TrafficProfile(
            arrival_rate_rps=lam,
            arrival_cv=0.0,
            prompt_len=4096,
            gen_len=90,
            prompt_cv=0.0,
            gen_cv=0.0,
        )
        res = _evaluate_traffic_on_params(params, slo_stub, tp, compute_goodput=False)
        w = res["rational_witness"]
        assert res["is_stable"] is True, f"failed float stability at lam={lam!r}"
        assert w["is_stable"] is True, f"witness flipped at lam={lam!r}"
        assert _frac(w["arrival_rps"]) < _frac(w["service_cap_rps"])
        assert _frac(w["kv_concurrency_expected"]) < _frac(w["kv_batch_cap"])
        assert _frac(w["snc_arrival_rate"]) <= _frac(w["snc_rate"])

    # Exactly at boundary (2.0) and 1 ULP above must BOTH be False
    for lam in (2.0, math.nextafter(2.0, math.inf)):
        tp = TrafficProfile(
            arrival_rate_rps=lam,
            arrival_cv=0.0,
            prompt_len=4096,
            gen_len=90,
            prompt_cv=0.0,
            gen_cv=0.0,
        )
        res = _evaluate_traffic_on_params(params, slo_stub, tp, compute_goodput=False)
        assert res["is_stable"] is False
        assert res["rational_witness"]["is_stable"] is False


def test_snc_token_rate_dimensional_mismatch_rejected() -> None:
    """Bug 3B regression: arrival_rps=2 < service_cap=5 with prompt_len=4096 gives
    snc_arrival_rate=8192 tok/s > snc_rate=4096 tok/s and MUST be rejected as SNC-unstable."""
    arrival_rps = 2.0
    prompt_len = 4096
    snc_arrival_rate_tok_s = arrival_rps * prompt_len  # 8192 tok/s
    snc_rate_tok_s = 4096.0  # 1 prompt/s in token units

    # Pure SNC check rejects 8192 > 4096 even though 2 <= 4096 numerically!
    env = ArrivalEnvelope(sigma=4096.0, rho=snc_arrival_rate_tok_s)
    srv = LatencyRateCurve(rate=snc_rate_tok_s, latency_s=0.1)
    snc = snc_bounds(env, srv)
    assert snc["is_stable"] is False
    assert math.isinf(snc["delay_bound_s"])
    assert math.isinf(snc["backlog_bound"])

    # Even if a synthetic system had mu_service=5 req/s > arrival_rps=2 req/s,
    # explicit token-unit comparison snc_arrival_rate <= snc_rate catches token-rate overload.
    params_mismatch = {
        "fits_vram": True,
        "dp_replicas": 1,
        "tp_degree": 1,
        "max_kv_batch_per_replica": 8,
        "b_max": 8,
        "fleet_hourly_usd": 2.8,
        "sweep": [
            {"active_concurrency_fleet": 1, "TTFT_ms": 100.0, "TPOT_ms": 10.0, "output_tok_per_s": 500.0},
            {"active_concurrency_fleet": 8, "TTFT_ms": 100.0, "TPOT_ms": 10.0, "output_tok_per_s": 4000.0},
        ],
        "ttft_floor_ms": 100.0,
        "tpot_floor_ms": 10.0,
        "saturated_output_tok_per_s": 4000.0,
        "saturated_usd_per_1m": (2.8 * 1e6) / (3600.0 * 4000.0),
        "mu_prefill_rps": 1.0,  # 1 prompt/s = 4096 tok/s < 8192 tok/s!
        "mu_decode_rps": 5.0,
        "mu_compute_rps": 1.0,
        "mu_kv_rps": 5.0,
        "mu_service_rps": 5.0,  # artificially high to isolate SNC token-rate check
        "chunked_prefill": True,
        "prompt_len": 4096,
        "gen_len": 10,
    }
    tp = TrafficProfile(
        arrival_rate_rps=2.0,
        arrival_cv=0.0,
        prompt_len=4096,
        gen_len=10,
        prompt_cv=0.0,
        gen_cv=0.0,
        burst_tokens_sigma=4096.0,
        ttft_p99_slo_ms=2000.0,
    )
    res = _evaluate_traffic_on_params(
        params_mismatch,
        {"model": "synthetic", "device": "h100", "quant_label": "fp8", "num_gpus": 1},
        tp,
        compute_goodput=False,
    )
    w = res["rational_witness"]
    assert _frac(w["arrival_rps"]) == Fraction(2, 1)
    assert _frac(w["snc_arrival_rate"]) == Fraction(8192, 1)
    assert _frac(w["snc_rate"]) == Fraction(4096, 1)
    assert w["snc_meets_slo"] is False

    # Cross-check with Pillar 5 emit_queuing_stability_cert when snc_arrival_rate is supported
    try:
        import inspect
        from proofline.graph.certificates import emit_queuing_stability_cert, verify_certificate
    except ImportError:
        return
    if "snc_arrival_rate" in inspect.signature(emit_queuing_stability_cert).parameters:
        cert = emit_queuing_stability_cert(**to_pcc_queuing_kwargs(res))
        ver = verify_certificate(cert.to_dict())
        assert ver.verified is False


def test_zero_arrival_and_prefill_only_edge_cases() -> None:
    """Zero arrival rate and prefill-only (gen_len=0) work cleanly without division errors."""
    _, resolve_llm_config = _require_native_serving()
    cfg = resolve_llm_config("llama3-8b")

    tp_zero = TrafficProfile(
        arrival_rate_rps=0.0,
        arrival_cv=0.0,
        prompt_len=1024,
        gen_len=128,
        prompt_cv=0.0,
        gen_cv=0.0,
    )
    res_zero = analyze_stochastic_serving(cfg, "h100", tp_zero, quant="fp8", num_gpus=1)
    assert res_zero["is_stable"] is True
    assert res_zero["meets_p99_slo"] is True
    assert res_zero["ttft_mean_ms"] == pytest.approx(res_zero["ttft_physical_floor_ms"], rel=1e-9)
    assert math.isinf(res_zero["realized_usd_per_1m_output_tokens"])
    assert res_zero["rational_witness"]["realized_usd_per_1m_output_tokens"] is None
    assert res_zero["goodput_rps"] > 0.0

    tp_prefill = TrafficProfile(
        arrival_rate_rps=1.0,
        arrival_cv=1.0,
        prompt_len=2048,
        gen_len=0,
        prompt_cv=0.5,
        gen_cv=0.0,
    )
    res_pre = analyze_stochastic_serving(cfg, "h100", tp_prefill, quant="fp8", num_gpus=1)
    assert res_pre["is_stable"] is True
    assert res_pre["ttft_mean_ms"] >= res_pre["ttft_physical_floor_ms"]
    assert res_pre["ttft_p99_ms"] >= res_pre["ttft_mean_ms"]
    assert math.isinf(res_pre["realized_usd_per_1m_output_tokens"])


def test_vram_oom_returns_infeasible_witness() -> None:
    """An OOM configuration (Llama-3-70B BF16 on 1xH100) cleanly reports unstable/infeasible."""
    _require_native_serving()
    tp = TrafficProfile(arrival_rate_rps=0.1, arrival_cv=1.0, prompt_len=4096, gen_len=512)
    res = analyze_stochastic_serving("llama3-70b", "h100", tp, quant="bf16", num_gpus=1)
    assert res["fits_vram"] is False
    assert res["is_stable"] is False
    assert res["meets_p99_slo"] is False
    assert res["goodput_rps"] == 0.0
    assert res["rational_witness"]["is_stable"] is False
    assert res["rational_witness"]["service_cap_rps"] == [0, 1]


def test_string_model_and_dict_candidate_ergonomics() -> None:
    """String model names and dict-based candidates/traffic grids coerce cleanly."""
    _require_native_serving()
    comp = compare_burst_deployments(
        "llama3-70b",
        [
            {"label": "single_90", "gpu": "h100", "num_gpus": 1, "quant": "fp8", "kv_pool_util": 0.90},
            {"label": "dual_tp2", "gpu": "h100", "num_gpus": 2, "quant": "fp8", "kv_pool_util": 0.85},
        ],
        [
            {"arrival_rate_rps": 0.10, "arrival_cv": 1.0, "prompt_len": 4096, "gen_len": 512},
            {"arrival_rate_rps": 0.50, "arrival_cv": 1.0, "prompt_len": 4096, "gen_len": 512},
        ],
    )
    assert comp["grid_results"][0]["winner"] == "single_90"
    assert comp["grid_results"][1]["winner"] == "dual_tp2"


def test_input_validation_guards() -> None:
    """Invalid negative/non-finite parameters are rejected early with ValueError."""
    with pytest.raises(ValueError):
        TrafficProfile(arrival_rate_rps=-0.1)
    with pytest.raises(ValueError):
        TrafficProfile(arrival_rate_rps=0.1, arrival_cv=-1.0)
    with pytest.raises(ValueError):
        TrafficProfile(arrival_rate_rps=0.1, prompt_len=0)
    with pytest.raises(ValueError):
        TrafficProfile(arrival_rate_rps=0.1, ttft_p99_slo_ms=0.0)
    with pytest.raises(ValueError):
        TrafficProfile(arrival_rate_rps=0.1, burst_tokens_sigma=-5.0)
    with pytest.raises(ValueError):
        LatencyRateCurve(rate=0.0, latency_s=0.1)
    with pytest.raises(ValueError):
        ArrivalEnvelope(sigma=-1.0, rho=1.0)
    with pytest.raises(ValueError):
        kingman_wait_s(-0.1, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        erlang_c_probability(0, 1.0)

