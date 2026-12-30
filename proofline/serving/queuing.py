"""Stochastic queuing, network calculus, and P99 tail-latency serving bounds (Pillar 3).

Provides 4-level bound separation built strictly on top of Proofline's physical
`analyze_serving_slo` kernel timings:
1. Unloaded physical floor (`ttft_physical_floor_ms`, `tpot_physical_floor_ms`),
2. Mean stochastic queuing (`ttft_mean_ms`, `tpot_mean_ms`),
3. Stochastic heavy-traffic P95/P99 tail + deterministic Network Calculus `(σ, ρ)`
   worst-case delay bound (`ttft_p95_ms`, `ttft_p99_ms`, `ttft_snc_bound_ms`),
4. Traffic-adjusted realized `$/1M output tokens`, SLO-constrained goodput, and
   exact cluster crossover analysis across arrival rates and burstiness `CV_a`.

Zero top-level external dependencies (`z3`, `numpy`, `torch` are never imported).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.serving.ir import FitTarget, ModelInput
    from proofline.serving.quantization import LLMQuantSpec

_Z_95: float = 1.6448536269514722
_Z_99: float = 2.3263478740408408
_NEG_LN_05: float = -math.log(0.05)  # 2.995732273553991
_NEG_LN_01: float = -math.log(0.01)  # 4.605170185988091


def _to_rat_pair(value: float | int | Fraction) -> list[int]:
    """Convert a finite real or Fraction into an exact canonical `[num, den]` pair (`den > 0`).

    Uses exact IEEE-754 dyadic `Fraction(float)` (zero `limit_denominator` rounding)
    so strict ordering inequalities `a < b` are preserved down to 1 ULP.
    """
    frac = _to_fraction(value)
    return [frac.numerator, frac.denominator]


def _to_fraction(value: float | int | Fraction) -> Fraction:
    """Losslessly convert an int, Fraction, or finite float into an exact `Fraction`."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Fraction(value, 1)
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"cannot convert non-finite value {f!r} to Fraction")
    return Fraction(f)


def _validate_nonneg_finite(name: str, value: float) -> float:
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return f


def _validate_pos_finite(name: str, value: float) -> float:
    f = float(value)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return f


@dataclass(frozen=True, slots=True)
class TrafficProfile:
    """Stochastic arrival and length-variability profile for LLM serving analysis."""

    arrival_rate_rps: float
    arrival_cv: float = 1.0
    prompt_len: int = 4096
    gen_len: int = 512
    prompt_cv: float = 0.5
    gen_cv: float = 0.5
    burst_tokens_sigma: float | None = None
    ttft_p99_slo_ms: float = 2000.0
    tpot_p99_slo_ms: float = 50.0

    def __post_init__(self) -> None:
        _validate_nonneg_finite("arrival_rate_rps", self.arrival_rate_rps)
        _validate_nonneg_finite("arrival_cv", self.arrival_cv)
        _validate_nonneg_finite("prompt_cv", self.prompt_cv)
        _validate_nonneg_finite("gen_cv", self.gen_cv)
        _validate_pos_finite("ttft_p99_slo_ms", self.ttft_p99_slo_ms)
        _validate_pos_finite("tpot_p99_slo_ms", self.tpot_p99_slo_ms)
        if not isinstance(self.prompt_len, int) or isinstance(self.prompt_len, bool) or self.prompt_len < 1:
            raise ValueError(f"prompt_len must be an int >= 1, got {self.prompt_len!r}")
        if not isinstance(self.gen_len, int) or isinstance(self.gen_len, bool) or self.gen_len < 0:
            raise ValueError(f"gen_len must be an int >= 0, got {self.gen_len!r}")
        if self.burst_tokens_sigma is not None:
            _validate_nonneg_finite("burst_tokens_sigma", self.burst_tokens_sigma)


@dataclass(frozen=True, slots=True)
class DeploymentCandidate:
    """One candidate hardware/KV/quantization deployment for burst comparison."""

    label: str
    gpu: GPU | str | FitTarget | ConstraintIR | None = None
    quant: LLMQuantSpec | str | None = "fp8"
    num_gpus: int = 1
    kv_pool_util: float | None = None
    vram_reserve_gib: float | None = None
    hourly_usd: float | None = None
    prefix_cache_hit_rate: float | None = None
    chunked_prefill: bool | None = None
    allow_pd_disagg: bool | None = None


@dataclass(frozen=True, slots=True)
class LatencyRateCurve:
    """Deterministic Network Calculus latency-rate service curve `β_{R, T}(u) = max(0, R * (u - T))`."""

    rate: float
    latency_s: float

    def __post_init__(self) -> None:
        _validate_pos_finite("rate", self.rate)
        _validate_nonneg_finite("latency_s", self.latency_s)

    def evaluate(self, u_s: float) -> float:
        return max(0.0, self.rate * (float(u_s) - self.latency_s))


@dataclass(frozen=True, slots=True)
class ArrivalEnvelope:
    """Deterministic Network Calculus affine leaky-bucket arrival curve `α(u) = σ + ρ * u`."""

    sigma: float
    rho: float

    def __post_init__(self) -> None:
        _validate_nonneg_finite("sigma", self.sigma)
        _validate_nonneg_finite("rho", self.rho)


def concat_latency_rate_curves(
    prefill: LatencyRateCurve,
    decode: LatencyRateCurve,
) -> LatencyRateCurve:
    """Exact min-plus concatenation `(R_1, T_1) ⊗ (R_2, T_2) = (min(R_1, R_2), T_1 + T_2)`.

    Matches `PerfRuler.StochasticQueuing.pd_pipeline_service_curve_concat` in Lean 4.
    """
    return LatencyRateCurve(
        rate=min(prefill.rate, decode.rate),
        latency_s=prefill.latency_s + decode.latency_s,
    )


def snc_bounds(
    envelope: ArrivalEnvelope,
    service: LatencyRateCurve,
) -> dict[str, Any]:
    """Compute exact Network Calculus worst-case backlog `B*` and delay `D*` bounds.

    Matches `nc_worst_case_backlog_bound` and `nc_worst_case_delay_bound` in Lean 4:
    when `ρ ≤ R`, `B* = σ + ρ * T` and `D* = T + σ / R`.
    """
    sigma_q = _to_fraction(envelope.sigma)
    rho_q = _to_fraction(envelope.rho)
    rate_q = _to_fraction(service.rate)
    lat_q = _to_fraction(service.latency_s)
    is_stable = rho_q <= rate_q
    if is_stable:
        backlog_q = sigma_q + rho_q * lat_q
        delay_q = lat_q + sigma_q / rate_q
        backlog = float(backlog_q)
        delay_s = float(delay_q)
    else:
        backlog_q = None
        delay_q = None
        backlog = math.inf
        delay_s = math.inf
    return {
        "is_stable": is_stable,
        "backlog_bound": backlog,
        "delay_bound_s": delay_s,
        "delay_bound_ms": delay_s * 1000.0 if math.isfinite(delay_s) else math.inf,
        "rational": {
            "sigma": _to_rat_pair(sigma_q),
            "rho": _to_rat_pair(rho_q),
            "rate": _to_rat_pair(rate_q),
            "latency_s": _to_rat_pair(lat_q),
            "backlog_bound": _to_rat_pair(backlog_q) if backlog_q is not None else None,
            "delay_bound_s": _to_rat_pair(delay_q) if delay_q is not None else None,
        },
    }


def pd_pipeline_snc_bounds(
    envelope: ArrivalEnvelope,
    prefill: LatencyRateCurve,
    decode: LatencyRateCurve,
) -> dict[str, Any]:
    """End-to-end two-stage Prefill -> Decode SNC bounds via min-plus concatenation.

    Matches `pd_pipeline_e2e_bounds_and_pay_bursts_once` in Lean 4, including exact
    "Pay Bursts Only Once" delay savings over naive per-stage delay summation.
    """
    combined = concat_latency_rate_curves(prefill, decode)
    sigma_q = _to_fraction(envelope.sigma)
    rho_q = _to_fraction(envelope.rho)
    r1_q = _to_fraction(prefill.rate)
    t1_q = _to_fraction(prefill.latency_s)
    r2_q = _to_fraction(decode.rate)
    t2_q = _to_fraction(decode.latency_s)
    r_min_q = min(r1_q, r2_q)
    r_max_q = max(r1_q, r2_q)
    t_sum_q = t1_q + t2_q

    is_stable = rho_q <= r_min_q
    if is_stable:
        backlog_q = sigma_q + rho_q * t_sum_q
        delay_q = t_sum_q + sigma_q / r_min_q
        naive_delay_q = (t1_q + sigma_q / r1_q) + (t2_q + sigma_q / r2_q)
        savings_q = sigma_q / r_max_q
        backlog = float(backlog_q)
        delay_s = float(delay_q)
        naive_delay_s = float(naive_delay_q)
        pboo_savings_s = float(savings_q)
    else:
        backlog_q = None
        delay_q = None
        savings_q = None
        backlog = math.inf
        delay_s = math.inf
        naive_delay_s = math.inf
        pboo_savings_s = 0.0

    return {
        "combined_curve": combined,
        "is_stable": is_stable,
        "backlog_bound": backlog,
        "delay_bound_s": delay_s,
        "delay_bound_ms": delay_s * 1000.0 if math.isfinite(delay_s) else math.inf,
        "naive_sum_delay_s": naive_delay_s,
        "pay_bursts_only_once_savings_s": pboo_savings_s,
        "rational": {
            "sigma": _to_rat_pair(sigma_q),
            "rho": _to_rat_pair(rho_q),
            "rate": _to_rat_pair(r_min_q),
            "latency_s": _to_rat_pair(t_sum_q),
            "backlog_bound": _to_rat_pair(backlog_q) if backlog_q is not None else None,
            "delay_bound_s": _to_rat_pair(delay_q) if delay_q is not None else None,
            "prefill_rate": _to_rat_pair(r1_q),
            "prefill_latency_s": _to_rat_pair(t1_q),
            "decode_rate": _to_rat_pair(r2_q),
            "decode_latency_s": _to_rat_pair(t2_q),
            "pay_bursts_only_once_savings_s": (
                _to_rat_pair(savings_q) if savings_q is not None else None
            ),
        },
    }


def kingman_wait_s(
    rho: float,
    ca2: float,
    cs2: float,
    mean_service_s: float,
) -> float:
    """Exact Kingman G/G/1 (and Pollaczek–Khinchine M/G/1 at `ca2=1`) mean wait time.

    `W_q = (ρ / (1 - ρ)) * ((C_a^2 + C_s^2) / 2) * E[S]`.
    """
    if rho < 0.0:
        raise ValueError(f"rho must be >= 0, got {rho!r}")
    if rho >= 1.0:
        return math.inf
    if rho == 0.0 or (ca2 == 0.0 and cs2 == 0.0) or mean_service_s == 0.0:
        return 0.0
    return (rho / (1.0 - rho)) * (0.5 * (ca2 + cs2)) * mean_service_s


def erlang_c_probability(servers: int, offered_load: float) -> float:
    """Overflow-safe exact Erlang-C delay probability `P(wait > 0)` for `c` parallel servers."""
    if servers < 1:
        raise ValueError(f"servers must be >= 1, got {servers!r}")
    if offered_load <= 0.0:
        return 0.0
    if offered_load >= float(servers):
        return 1.0
    # Compute Erlang-B iteratively (bounded in [0, 1], never overflows for large c).
    b = 1.0
    for k in range(1, servers + 1):
        ab = offered_load * b
        b = ab / (float(k) + ab)
    denom = float(servers) - offered_load * (1.0 - b)
    if denom <= 0.0:
        return 1.0
    c_prob = (float(servers) * b) / denom
    return min(1.0, max(0.0, c_prob))


def _gamma_quantile_factor(cv: float, z_p: float) -> float:
    """Upper-tail multiplicative factor `Q_p / mean` for a Gamma(shape=1/cv^2) duration.

    Exact `1.0` at `cv == 0`, Wilson–Hilferty cube-root approximation for moderate CV,
    and strictly monotone Cornish–Fisher continuation for extreme heavy tails.
    """
    if cv <= 0.0:
        return 1.0
    # Smoothly monotone over all cv > 0: Wilson-Hilferty is accurate to <0.5% for cv <= 1.25;
    # beyond cv > 1.25 (shape k < 0.64), blend smoothly with strictly monotone Cornish-Fisher.
    wh_inner = 1.0 - (cv * cv) / 9.0 + z_p * cv / 3.0
    if cv <= 1.25 and wh_inner > 0.0:
        return max(1.0, wh_inner**3)
    # Continuous, strictly increasing continuation matching value & slope at cv = 1.25
    c0 = 1.25
    wh0 = (1.0 - (c0 * c0) / 9.0 + z_p * c0 / 3.0) ** 3
    cf_slope = z_p + ((z_p * z_p - 1.0) / 3.0) * (cv + c0)
    return max(1.0, wh0 + cf_slope * (cv - c0))


def _wait_quantile_s(
    mean_wait_s: float,
    wait_prob: float,
    quantile: float,
) -> float:
    """Conservative heavy-traffic + conditional exponential tail bound for queueing wait.

    Combines the unconditional heavy-traffic exponential tail `W_q * (-ln(1 - p))` with
    the exact conditional M/M/c / Kingman tail `(W_q / P_wait) * ln(P_wait / (1 - p))`
    so the bound never underestimates moderate-utilization conditional tail inflation
    and stays strictly monotone in arrival rate, CV, and quantile.
    """
    if mean_wait_s <= 0.0:
        return 0.0
    if not math.isfinite(mean_wait_s):
        return math.inf
    tail_prob = 1.0 - quantile
    uncond = mean_wait_s * (-math.log(tail_prob))
    if wait_prob > tail_prob:
        cond_mean = mean_wait_s / wait_prob
        cond = cond_mean * math.log(wait_prob / tail_prob)
        return max(uncond, cond)
    return uncond


def _interpolate_tpot_ms(sweep: Sequence[Mapping[str, Any]], concurrency: float) -> float:
    """Piecewise-linear monotone interpolation of `TPOT_ms` over Proofline's `batch_sweep`."""
    if not sweep:
        return math.inf
    b0 = float(sweep[0]["active_concurrency_fleet"])
    t0 = float(sweep[0]["TPOT_ms"])
    if concurrency <= b0 or len(sweep) == 1:
        return t0
    b_last = float(sweep[-1]["active_concurrency_fleet"])
    t_last = float(sweep[-1]["TPOT_ms"])
    if concurrency >= b_last:
        return t_last
    for idx in range(len(sweep) - 1):
        bl = float(sweep[idx]["active_concurrency_fleet"])
        bh = float(sweep[idx + 1]["active_concurrency_fleet"])
        if bl <= concurrency <= bh:
            tl = float(sweep[idx]["TPOT_ms"])
            th = float(sweep[idx + 1]["TPOT_ms"])
            if bh <= bl:
                return th
            frac = (concurrency - bl) / (bh - bl)
            return tl + frac * (th - tl)
    return t_last


def _extract_physical_params(
    slo_report: Mapping[str, Any],
    *,
    prompt_len: int,
    gen_len: int,
    chunked_prefill: bool,
) -> dict[str, Any]:
    """Extract invariant physical serving capacities from a Proofline `analyze_serving_slo` report."""
    fits_vram = bool(slo_report.get("fits_vram", False))
    sweep_raw = slo_report.get("batch_sweep") or []
    sweep = sorted(sweep_raw, key=lambda r: float(r["active_concurrency_fleet"]))
    dp_replicas = max(1, int(slo_report.get("dp_replicas") or 1))
    tp_degree = max(1, int(slo_report.get("tp_degree") or 1))
    max_kv_per_replica = int(slo_report.get("max_kv_batch_per_replica") or 0)
    b_max = max_kv_per_replica * dp_replicas
    fleet_hourly_usd = float(slo_report.get("fleet_hourly_usd") or 0.0)

    if not fits_vram or b_max <= 0 or not sweep:
        return {
            "fits_vram": False,
            "dp_replicas": dp_replicas,
            "tp_degree": tp_degree,
            "max_kv_batch_per_replica": max_kv_per_replica,
            "b_max": 0,
            "fleet_hourly_usd": fleet_hourly_usd,
            "sweep": [],
            "ttft_floor_ms": math.inf,
            "tpot_floor_ms": math.inf,
            "saturated_output_tok_per_s": 0.0,
            "saturated_usd_per_1m": math.inf,
            "mu_prefill_rps": 0.0,
            "mu_decode_rps": 0.0,
            "mu_compute_rps": 0.0,
            "mu_kv_rps": 0.0,
            "mu_service_rps": 0.0,
            "chunked_prefill": chunked_prefill,
            "prompt_len": prompt_len,
            "gen_len": gen_len,
        }

    ttft_floor_ms = float(sweep[0]["TTFT_ms"])
    tpot_floor_ms = float(sweep[0]["TPOT_ms"])
    ttft_floor_s = ttft_floor_ms / 1000.0
    tpot_bmax_s = _interpolate_tpot_ms(sweep, float(b_max)) / 1000.0
    saturated_output_tok_per_s = float(sweep[-1].get("output_tok_per_s") or 0.0)
    if saturated_output_tok_per_s <= 0.0 and gen_len > 0 and tpot_bmax_s > 0.0:
        saturated_output_tok_per_s = float(b_max) / tpot_bmax_s

    mu_prefill_rps = float(dp_replicas) / ttft_floor_s if ttft_floor_s > 0.0 else math.inf
    if gen_len > 0:
        mu_decode_rps = (
            saturated_output_tok_per_s / float(gen_len)
            if saturated_output_tok_per_s > 0.0
            else 0.0
        )
        mean_exec_at_bmax_s = ttft_floor_s + float(gen_len) * tpot_bmax_s
    else:
        mu_decode_rps = math.inf
        mean_exec_at_bmax_s = ttft_floor_s

    mu_compute_rps = min(mu_prefill_rps, mu_decode_rps)
    mu_kv_rps = float(b_max) / mean_exec_at_bmax_s if mean_exec_at_bmax_s > 0.0 else 0.0
    mu_service_rps = min(mu_compute_rps, mu_kv_rps)

    if gen_len > 0 and saturated_output_tok_per_s > 0.0 and fleet_hourly_usd >= 0.0:
        saturated_usd_per_1m = (fleet_hourly_usd * 1e6) / (
            3600.0 * saturated_output_tok_per_s
        )
    else:
        saturated_usd_per_1m = math.inf

    return {
        "fits_vram": True,
        "dp_replicas": dp_replicas,
        "tp_degree": tp_degree,
        "max_kv_batch_per_replica": max_kv_per_replica,
        "b_max": b_max,
        "fleet_hourly_usd": fleet_hourly_usd,
        "sweep": sweep,
        "ttft_floor_ms": ttft_floor_ms,
        "tpot_floor_ms": tpot_floor_ms,
        "saturated_output_tok_per_s": saturated_output_tok_per_s,
        "saturated_usd_per_1m": saturated_usd_per_1m,
        "mu_prefill_rps": mu_prefill_rps,
        "mu_decode_rps": mu_decode_rps,
        "mu_compute_rps": mu_compute_rps,
        "mu_kv_rps": mu_kv_rps,
        "mu_service_rps": mu_service_rps,
        "chunked_prefill": chunked_prefill,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
    }


def _evaluate_traffic_on_params(
    params: Mapping[str, Any],
    slo_report: Mapping[str, Any],
    traffic: TrafficProfile,
    *,
    compute_goodput: bool = True,
) -> dict[str, Any]:
    """Evaluate stochastic queuing, P95/P99 tails, SNC bounds, and economics on extracted params."""
    lam = float(traffic.arrival_rate_rps)
    ca = float(traffic.arrival_cv)
    cp = float(traffic.prompt_cv)
    cg = float(traffic.gen_cv)
    ca2 = ca * ca
    cp2 = cp * cp
    cg2 = cg * cg
    prompt_len = int(traffic.prompt_len)
    gen_len = int(traffic.gen_len)
    is_deterministic = (
        ca == 0.0
        and cp == 0.0
        and cg == 0.0
        and (traffic.burst_tokens_sigma is None or traffic.burst_tokens_sigma == 0.0)
    )

    if not params["fits_vram"] or params["b_max"] <= 0 or params["mu_service_rps"] <= 0.0:
        witness = {
            "schema_version": "pcc-v1",
            "claim_kind": "queuing_stability",
            "arrival_units": "requests_per_s",
            "snc_units": "prompt_tokens",
            "arrival_rps": _to_rat_pair(lam),
            "service_cap_rps": [0, 1],
            "utilization_rho": None,
            "kv_concurrency_expected": None,
            "kv_batch_cap": [0, 1],
            "snc_latency_s": None,
            "snc_burst": _to_rat_pair(traffic.burst_tokens_sigma or 0.0),
            "snc_rate": [0, 1],
            "snc_arrival_rate": _to_rat_pair(_to_fraction(lam) * Fraction(prompt_len, 1)),
            "snc_delay_bound_s": None,
            "slo_delay_s": _to_rat_pair(traffic.ttft_p99_slo_ms / 1000.0),
            "is_stable": False,
            "snc_meets_slo": False,
            "realized_usd_per_1m_output_tokens": None,
            "saturated_usd_per_1m_output_tokens": None,
        }
        return {
            "model": slo_report.get("model"),
            "device": slo_report.get("device"),
            "quant_label": slo_report.get("quant_label"),
            "num_gpus": slo_report.get("num_gpus"),
            "tp_degree": params["tp_degree"],
            "dp_replicas": params["dp_replicas"],
            "fits_vram": False,
            "fleet_hourly_usd": params["fleet_hourly_usd"],
            "max_kv_batch_per_replica": params["max_kv_batch_per_replica"],
            "max_kv_batch_fleet": 0,
            "arrival_rate_rps": lam,
            "service_capacity_rps": 0.0,
            "rho_compute": math.inf if lam > 0.0 else 0.0,
            "rho_kv": math.inf if lam > 0.0 else 0.0,
            "utilization_rho": math.inf if lam > 0.0 else 0.0,
            "expected_kv_concurrency": math.inf if lam > 0.0 else 0.0,
            "mean_service_time_s": math.inf,
            "effective_service_cv": 0.0,
            "kv_wait_probability": 1.0,
            "is_stable": False,
            "meets_p99_slo": False,
            "meets_ttft_p99_slo": False,
            "meets_tpot_p99_slo": False,
            "ttft_physical_floor_ms": math.inf,
            "ttft_mean_ms": math.inf,
            "ttft_p95_ms": math.inf,
            "ttft_p99_ms": math.inf,
            "ttft_stochastic_p95_ms": math.inf,
            "ttft_stochastic_p99_ms": math.inf,
            "ttft_snc_bound_ms": math.inf,
            "tpot_physical_floor_ms": math.inf,
            "tpot_mean_ms": math.inf,
            "tpot_p99_ms": math.inf,
            "realized_output_tok_per_s": 0.0,
            "saturated_output_tok_per_s": 0.0,
            "realized_usd_per_1m_output_tokens": math.inf,
            "saturated_usd_per_1m_output_tokens": math.inf,
            "goodput_rps": 0.0,
            "snc_service_rate_tok_per_s": 0.0,
            "snc_burst_tokens": float(traffic.burst_tokens_sigma or 0.0),
            "snc_backlog_bound_tokens": math.inf,
            "rational_witness": witness,
            "slo_report": slo_report,
        }

    sweep = params["sweep"]
    b_max = int(params["b_max"])
    dp_replicas = int(params["dp_replicas"])
    fleet_hourly_usd = float(params["fleet_hourly_usd"])
    ttft_floor_ms = float(params["ttft_floor_ms"])
    tpot_floor_ms = float(params["tpot_floor_ms"])
    ttft_floor_s = ttft_floor_ms / 1000.0
    mu_prefill_rps = float(params["mu_prefill_rps"])
    mu_compute_rps = float(params["mu_compute_rps"])
    mu_kv_rps = float(params["mu_kv_rps"])
    mu_service_rps = float(params["mu_service_rps"])
    saturated_output_tok_per_s = float(params["saturated_output_tok_per_s"])
    saturated_usd_per_1m = float(params["saturated_usd_per_1m"])

    # Fixed-point solution for active KV concurrency E[B] = λ * E[R_srv(E[B])]
    b_active = lam * (ttft_floor_s + float(gen_len) * (tpot_floor_ms / 1000.0))
    for _ in range(12):
        tpot_cur_s = _interpolate_tpot_ms(sweep, min(float(b_max), max(1.0, b_active))) / 1000.0
        mean_srv_s = ttft_floor_s + float(gen_len) * tpot_cur_s
        b_next = lam * mean_srv_s
        if abs(b_next - b_active) <= 1e-12 * max(1.0, b_next):
            b_active = b_next
            break
        b_active = b_next

    tpot_mean_ms = _interpolate_tpot_ms(sweep, min(float(b_max), max(1.0, b_active)))
    tpot_mean_s = tpot_mean_ms / 1000.0
    prefill_mean_s = ttft_floor_s
    decode_mean_s = float(gen_len) * tpot_mean_s
    mean_srv_s = prefill_mean_s + decode_mean_s
    expected_kv_concurrency = lam * mean_srv_s

    rho_compute = lam / mu_compute_rps if mu_compute_rps > 0.0 else math.inf
    rho_kv = expected_kv_concurrency / float(b_max)
    rho_service = lam / mu_service_rps if mu_service_rps > 0.0 else math.inf
    utilization_rho = max(rho_compute, rho_kv, rho_service)

    # Correlation-free Cauchy-Schwarz sound upper bound on effective service CV^2:
    # w_pre * prompt_cv^2 + w_dec * gen_cv^2 (exact when prompt_cv == gen_cv or gen_len == 0).
    if mean_srv_s > 0.0:
        w_pre = prefill_mean_s / mean_srv_s
        w_dec = decode_mean_s / mean_srv_s
    else:
        w_pre, w_dec = 1.0, 0.0
    cs2_eff = w_pre * cp2 + w_dec * cg2
    effective_service_cv = math.sqrt(cs2_eff)

    # Exact dyadic rationals computed up-front so float stability and Pillar 5 witness agree to 1 ULP.
    lam_q = _to_fraction(lam)
    mu_q = _to_fraction(mu_service_rps)
    mu_compute_q = _to_fraction(mu_compute_rps) if math.isfinite(mu_compute_rps) else None
    mu_prefill_q = _to_fraction(mu_prefill_rps) if math.isfinite(mu_prefill_rps) else None
    eb_q = _to_fraction(expected_kv_concurrency)
    bmax_q = Fraction(b_max, 1)
    prompt_q = Fraction(prompt_len, 1)

    # Exact-Fraction SNC token rate so lam_q < mu_q ALWAYS guarantees snc_arr_q < snc_rate_q (zero ULP flip).
    r_kv_tok_q = bmax_q * mu_q * prompt_q
    snc_rate_q = (
        min(mu_prefill_q * prompt_q, r_kv_tok_q)
        if mu_prefill_q is not None
        else r_kv_tok_q
    )
    r_ttft_tok = float(snc_rate_q)
    snc_arr_q = lam_q * prompt_q
    snc_arrival_tok_per_s = float(snc_arr_q)

    # Stability requires strict λ < μ_service and strict KV concurrency E[B] < B_max in exact Q.
    is_stable = (lam_q >= 0) and (mu_q > 0) and (lam_q < mu_q) and (eb_q < bmax_q)

    if traffic.burst_tokens_sigma is not None:
        sigma_eff = float(traffic.burst_tokens_sigma)
    elif is_deterministic:
        sigma_eff = 0.0
    else:
        sigma_eff = ca * float(prompt_len)

    if not is_stable:
        kv_wait_prob = 1.0
        ttft_mean_ms = math.inf
        ttft_stochastic_p95_ms = math.inf
        ttft_stochastic_p99_ms = math.inf
        ttft_snc_bound_ms = (
            1000.0 * (ttft_floor_s + sigma_eff / r_ttft_tok)
            if snc_arrival_tok_per_s <= r_ttft_tok and r_ttft_tok > 0.0
            else math.inf
        )
        ttft_p95_ms = math.inf
        ttft_p99_ms = math.inf
        tpot_p99_ms = math.inf
        snc_backlog_bound_tokens = (
            sigma_eff + snc_arrival_tok_per_s * ttft_floor_s
            if snc_arrival_tok_per_s <= r_ttft_tok
            else math.inf
        )
    else:
        # 1) Multi-server G/G/c KV-slot admission queue (c = B_max slots; reduces to exact Kingman at c = 1)
        kv_wait_prob = erlang_c_probability(b_max, expected_kv_concurrency)
        var_factor_kv = 0.5 * (ca2 + cs2_eff)
        one_minus_rho_kv = float((bmax_q - eb_q) / bmax_q)
        if expected_kv_concurrency <= 0.0 or var_factor_kv <= 0.0:
            w_q_kv_s = 0.0
        else:
            w_q_kv_s = (
                kv_wait_prob
                * var_factor_kv
                * (mean_srv_s / (float(b_max) * one_minus_rho_kv))
            )

        # 2) Prefill compute queue among admitted requests (when B_max > 1)
        rho_pre = lam / mu_prefill_rps if mu_prefill_rps > 0.0 else 0.0
        var_factor_pre = 0.5 * (ca2 + cs2_eff)
        one_minus_rho_compute = (
            float((mu_compute_q - lam_q) / mu_compute_q)
            if mu_compute_q is not None
            else 1.0
        )
        if b_max == 1 or rho_pre <= 0.0 or var_factor_pre <= 0.0:
            w_q_pre_s = 0.0
        else:
            w_q_pre_s = (
                (rho_pre / one_minus_rho_compute)
                * var_factor_pre
                * (ttft_floor_s / float(dp_replicas))
            )

        total_w_q_s = w_q_kv_s + w_q_pre_s
        ttft_mean_ms = ttft_floor_ms + total_w_q_s * 1000.0

        # Tail wait bounds (heavy-traffic exponential + conditional Erlang-C/Kingman tail)
        w_q_kv_p95_s = _wait_quantile_s(w_q_kv_s, kv_wait_prob, 0.95)
        w_q_kv_p99_s = _wait_quantile_s(w_q_kv_s, kv_wait_prob, 0.99)
        pre_wait_prob = min(1.0, max(rho_pre, rho_compute))
        w_q_pre_p95_s = _wait_quantile_s(w_q_pre_s, pre_wait_prob, 0.95)
        w_q_pre_p99_s = _wait_quantile_s(w_q_pre_s, pre_wait_prob, 0.99)

        # Service-time prompt length upper-tail (Gamma quantile; exact 1.0 when prompt_cv == 0)
        prefill_p95_ms = ttft_floor_ms * _gamma_quantile_factor(cp, _Z_95)
        prefill_p99_ms = ttft_floor_ms * _gamma_quantile_factor(cp, _Z_99)

        ttft_stochastic_p95_ms = prefill_p95_ms + (w_q_kv_p95_s + w_q_pre_p95_s) * 1000.0
        ttft_stochastic_p99_ms = prefill_p99_ms + (w_q_kv_p99_s + w_q_pre_p99_s) * 1000.0

        # Deterministic SNC (σ, ρ) burst delay bound D* = T + σ / R
        ttft_snc_bound_ms = 1000.0 * (ttft_floor_s + sigma_eff / r_ttft_tok)
        snc_backlog_bound_tokens = sigma_eff + snc_arrival_tok_per_s * ttft_floor_s

        if traffic.burst_tokens_sigma is not None:
            ttft_p95_ms = max(ttft_stochastic_p95_ms, ttft_snc_bound_ms)
            ttft_p99_ms = max(ttft_stochastic_p99_ms, ttft_snc_bound_ms)
        else:
            ttft_p95_ms = ttft_stochastic_p95_ms
            ttft_p99_ms = ttft_stochastic_p99_ms

        # TPOT P99: concurrent-batch occupancy fluctuation + chunked-prefill / length-variance jitter
        if is_deterministic:
            tpot_p99_ms = tpot_mean_ms
        else:
            # Index of dispersion for active resident batch size under G/G/B_max
            batch_disp = 0.5 * (ca2 + cg2)
            b_p99 = min(
                float(b_max),
                max(
                    1.0,
                    expected_kv_concurrency
                    + _Z_99 * math.sqrt(max(0.0, expected_kv_concurrency * batch_disp)),
                ),
            )
            tpot_batch_p99_ms = _interpolate_tpot_ms(sweep, b_p99)
            chunk_ratio = (
                min(1.0, 512.0 / float(prompt_len))
                if bool(params["chunked_prefill"])
                else 1.0
            )
            cv_jitter = math.sqrt(ca2 + cp2 + 0.5 * cg2)
            prefill_chunk_jitter_ms = (
                min(1.0, utilization_rho)
                * chunk_ratio
                * ttft_floor_ms
                * 0.25
                * cv_jitter
            )
            tpot_p99_ms = max(tpot_mean_ms, tpot_batch_p99_ms + prefill_chunk_jitter_ms)

    meets_ttft_p99_slo = is_stable and (ttft_p99_ms <= traffic.ttft_p99_slo_ms)
    meets_tpot_p99_slo = is_stable and (tpot_p99_ms <= traffic.tpot_p99_slo_ms)
    meets_p99_slo = meets_ttft_p99_slo and meets_tpot_p99_slo

    # Traffic-adjusted realized $/1M output tokens (strictly >= saturated $/1M below saturation)
    if gen_len > 0 and lam > 0.0:
        realized_output_tok_per_s = min(lam * float(gen_len), saturated_output_tok_per_s)
        realized_usd_per_1m = (fleet_hourly_usd * 1e6) / (
            3600.0 * realized_output_tok_per_s
        )
    else:
        realized_output_tok_per_s = 0.0
        realized_usd_per_1m = math.inf

    # Exact goodput_rps via monotone binary search over λ ∈ [0, μ_service)
    if compute_goodput:
        goodput_rps = _compute_goodput_rps(params, slo_report, traffic)
    else:
        goodput_rps = 0.0

    # Exact rational witness dictionary aligned with Pillar 5 `QueuingStabilityWitness`
    # Request-level queue rates (`arrival_rps`, `service_cap_rps`) are in req/s;
    # SNC envelope & curve (`snc_arrival_rate`, `snc_burst`, `snc_rate`) are explicitly in prompt-token units.
    rho_q = lam_q / mu_q
    snc_lat_q = _to_fraction(ttft_floor_s)
    snc_burst_q = _to_fraction(sigma_eff)
    snc_delay_q = snc_lat_q + (snc_burst_q / snc_rate_q)
    slo_delay_q = _to_fraction(traffic.ttft_p99_slo_ms) / Fraction(1000, 1)
    witness_stable = is_stable
    witness_snc_ok = (
        (snc_arr_q >= 0)
        and (snc_rate_q > 0)
        and (snc_arr_q <= snc_rate_q)
        and (snc_delay_q <= slo_delay_q)
    )

    rational_witness: dict[str, Any] = {
        "schema_version": "pcc-v1",
        "claim_kind": "queuing_stability",
        "arrival_units": "requests_per_s",
        "snc_units": "prompt_tokens",
        "arrival_rps": _to_rat_pair(lam_q),
        "service_cap_rps": _to_rat_pair(mu_q),
        "utilization_rho": _to_rat_pair(rho_q),
        "kv_concurrency_expected": _to_rat_pair(eb_q),
        "kv_batch_cap": _to_rat_pair(bmax_q),
        "snc_latency_s": _to_rat_pair(snc_lat_q),
        "snc_burst": _to_rat_pair(snc_burst_q),
        "snc_rate": _to_rat_pair(snc_rate_q),
        "snc_arrival_rate": _to_rat_pair(snc_arr_q),
        "snc_delay_bound_s": _to_rat_pair(snc_delay_q),
        "slo_delay_s": _to_rat_pair(slo_delay_q),
        "is_stable": witness_stable,
        "snc_meets_slo": witness_snc_ok,
        "realized_usd_per_1m_output_tokens": (
            _to_rat_pair(realized_usd_per_1m)
            if math.isfinite(realized_usd_per_1m)
            else None
        ),
        "saturated_usd_per_1m_output_tokens": (
            _to_rat_pair(saturated_usd_per_1m)
            if math.isfinite(saturated_usd_per_1m)
            else None
        ),
    }

    return {
        "model": slo_report.get("model"),
        "device": slo_report.get("device"),
        "quant_label": slo_report.get("quant_label"),
        "num_gpus": slo_report.get("num_gpus"),
        "tp_degree": params["tp_degree"],
        "dp_replicas": dp_replicas,
        "fits_vram": True,
        "fleet_hourly_usd": fleet_hourly_usd,
        "max_kv_batch_per_replica": params["max_kv_batch_per_replica"],
        "max_kv_batch_fleet": b_max,
        "arrival_rate_rps": lam,
        "service_capacity_rps": mu_service_rps,
        "rho_compute": rho_compute,
        "rho_kv": rho_kv,
        "utilization_rho": utilization_rho,
        "expected_kv_concurrency": expected_kv_concurrency,
        "mean_service_time_s": mean_srv_s,
        "effective_service_cv": effective_service_cv,
        "kv_wait_probability": kv_wait_prob,
        "is_stable": is_stable,
        "meets_p99_slo": meets_p99_slo,
        "meets_ttft_p99_slo": meets_ttft_p99_slo,
        "meets_tpot_p99_slo": meets_tpot_p99_slo,
        # 4-level explicit bound separation
        "ttft_physical_floor_ms": ttft_floor_ms,
        "ttft_mean_ms": ttft_mean_ms,
        "ttft_p95_ms": ttft_p95_ms,
        "ttft_p99_ms": ttft_p99_ms,
        "ttft_stochastic_p95_ms": ttft_stochastic_p95_ms,
        "ttft_stochastic_p99_ms": ttft_stochastic_p99_ms,
        "ttft_snc_bound_ms": ttft_snc_bound_ms,
        "tpot_physical_floor_ms": tpot_floor_ms,
        "tpot_mean_ms": tpot_mean_ms,
        "tpot_p99_ms": tpot_p99_ms,
        # Traffic-adjusted economics
        "realized_output_tok_per_s": realized_output_tok_per_s,
        "saturated_output_tok_per_s": saturated_output_tok_per_s,
        "realized_usd_per_1m_output_tokens": realized_usd_per_1m,
        "saturated_usd_per_1m_output_tokens": saturated_usd_per_1m,
        "goodput_rps": goodput_rps,
        # SNC parameters
        "snc_service_rate_tok_per_s": r_ttft_tok,
        "snc_burst_tokens": sigma_eff,
        "snc_backlog_bound_tokens": snc_backlog_bound_tokens,
        # Pillar 5 exact rational witness
        "rational_witness": rational_witness,
        "slo_report": slo_report,
    }


def _compute_goodput_rps(
    params: Mapping[str, Any],
    slo_report: Mapping[str, Any],
    template: TrafficProfile,
) -> float:
    """Binary search for maximum sustainable arrival rate `λ` meeting P99 TTFT + P99 TPOT + stability."""
    if not params["fits_vram"] or params["mu_service_rps"] <= 0.0:
        return 0.0
    zero_profile = TrafficProfile(
        arrival_rate_rps=0.0,
        arrival_cv=template.arrival_cv,
        prompt_len=template.prompt_len,
        gen_len=template.gen_len,
        prompt_cv=template.prompt_cv,
        gen_cv=template.gen_cv,
        burst_tokens_sigma=template.burst_tokens_sigma,
        ttft_p99_slo_ms=template.ttft_p99_slo_ms,
        tpot_p99_slo_ms=template.tpot_p99_slo_ms,
    )
    zero_eval = _evaluate_traffic_on_params(
        params, slo_report, zero_profile, compute_goodput=False
    )
    if not zero_eval["meets_p99_slo"]:
        return 0.0
    lo = 0.0
    hi = float(params["mu_service_rps"]) * (1.0 - 1e-9)
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        probe = TrafficProfile(
            arrival_rate_rps=mid,
            arrival_cv=template.arrival_cv,
            prompt_len=template.prompt_len,
            gen_len=template.gen_len,
            prompt_cv=template.prompt_cv,
            gen_cv=template.gen_cv,
            burst_tokens_sigma=template.burst_tokens_sigma,
            ttft_p99_slo_ms=template.ttft_p99_slo_ms,
            tpot_p99_slo_ms=template.tpot_p99_slo_ms,
        )
        res = _evaluate_traffic_on_params(
            params, slo_report, probe, compute_goodput=False
        )
        if res["is_stable"] and res["meets_p99_slo"]:
            lo = mid
        else:
            hi = mid
    return lo


def _resolve_model_input(cfg: ModelInput | str) -> ModelInput:
    if isinstance(cfg, str):
        from proofline.serving.models import resolve_llm_config

        return resolve_llm_config(cfg)
    return cfg


def to_pcc_queuing_kwargs(
    result_or_witness: Mapping[str, Any],
    *,
    subject: str | None = None,
) -> dict[str, Any]:
    """Extract exact-rational keyword args for Pillar 5 `emit_queuing_stability_cert`.

    Preserves dimensional consistency between request-rate stability (`arrival_rps < service_cap_rps`)
    and prompt-token SNC stability (`snc_arrival_rate <= snc_rate`, `snc_latency_s + snc_burst / snc_rate <= slo_delay_s`).
    """
    w = (
        result_or_witness["rational_witness"]
        if "rational_witness" in result_or_witness
        else result_or_witness
    )

    def _pair_to_frac(key: str) -> Fraction:
        val = w.get(key)
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise ValueError(f"missing or non-finite rational witness field {key!r}")
        return Fraction(int(val[0]), int(val[1]))

    kwargs: dict[str, Any] = {
        "arrival_rps": _pair_to_frac("arrival_rps"),
        "service_cap_rps": _pair_to_frac("service_cap_rps"),
        "snc_latency_s": _pair_to_frac("snc_latency_s"),
        "snc_burst": _pair_to_frac("snc_burst"),
        "snc_rate": _pair_to_frac("snc_rate"),
        "slo_delay_s": _pair_to_frac("slo_delay_s"),
        "snc_arrival_rate": _pair_to_frac("snc_arrival_rate"),
    }
    if subject is not None:
        kwargs["subject"] = subject
    elif "model" in result_or_witness and "device" in result_or_witness:
        kwargs["subject"] = f"{result_or_witness['model']}@{result_or_witness['device']}"
    return kwargs


def analyze_stochastic_serving(
    cfg: ModelInput | str,
    gpu: GPU | str | FitTarget | ConstraintIR | None,
    traffic: TrafficProfile,
    *,
    quant: LLMQuantSpec | str | None = "fp8",
    num_gpus: int = 1,
    kv_pool_util: float | None = None,
    vram_reserve_gib: float | None = None,
    hourly_usd: float | None = None,
    prefix_cache_hit_rate: float | None = None,
    chunked_prefill: bool | None = None,
    allow_pd_disagg: bool | None = None,
) -> dict[str, Any]:
    """Analyze stochastic queuing, P95/P99 TTFT/TPOT bounds, goodput, and realized cost.

    Delegates physical memory, compute, and KV-capacity computation directly to
    `proofline.serving.economics.analyze_serving_slo` so all floors and batch sweeps
    stay 100% consistent with Proofline's compiled native serving model.
    """
    from proofline.serving.economics import analyze_serving_slo
    from proofline.serving.generation import serving_policy

    model_cfg = _resolve_model_input(cfg)
    slo_report = analyze_serving_slo(
        model_cfg,
        gpu,
        num_gpus=num_gpus,
        prompt_len=traffic.prompt_len,
        gen_len=traffic.gen_len,
        quant=quant,
        ttft_slo_ms=traffic.ttft_p99_slo_ms,
        tpot_slo_ms=traffic.tpot_p99_slo_ms,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        kv_pool_util=kv_pool_util,
        hourly_usd=hourly_usd,
        chunked_prefill=chunked_prefill,
        allow_pd_disagg=allow_pd_disagg,
        vram_reserve_gib=vram_reserve_gib,
    )
    eff_chunked = (
        serving_policy().chunked_prefill
        if chunked_prefill is None
        else bool(chunked_prefill)
    )
    params = _extract_physical_params(
        slo_report,
        prompt_len=traffic.prompt_len,
        gen_len=traffic.gen_len,
        chunked_prefill=eff_chunked,
    )
    return _evaluate_traffic_on_params(params, slo_report, traffic, compute_goodput=True)


def _coerce_candidate(item: DeploymentCandidate | Mapping[str, Any], idx: int) -> DeploymentCandidate:
    if isinstance(item, DeploymentCandidate):
        return item
    if isinstance(item, Mapping):
        label = str(item.get("label") or f"candidate_{idx}")
        return DeploymentCandidate(
            label=label,
            gpu=item.get("gpu"),
            quant=item.get("quant", "fp8"),
            num_gpus=int(item.get("num_gpus", 1)),
            kv_pool_util=item.get("kv_pool_util"),
            vram_reserve_gib=item.get("vram_reserve_gib"),
            hourly_usd=item.get("hourly_usd"),
            prefix_cache_hit_rate=item.get("prefix_cache_hit_rate"),
            chunked_prefill=item.get("chunked_prefill"),
            allow_pd_disagg=item.get("allow_pd_disagg"),
        )
    raise TypeError(f"candidate must be DeploymentCandidate or Mapping, got {type(item).__name__}")


def _coerce_traffic(item: TrafficProfile | Mapping[str, Any]) -> TrafficProfile:
    if isinstance(item, TrafficProfile):
        return item
    if isinstance(item, Mapping):
        return TrafficProfile(**dict(item))
    raise TypeError(f"traffic grid item must be TrafficProfile or Mapping, got {type(item).__name__}")


def compare_burst_deployments(
    cfg: ModelInput | str,
    candidates: Sequence[DeploymentCandidate | Mapping[str, Any]],
    traffic_grid: Sequence[TrafficProfile | Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare candidate serving deployments across arrival rates `λ` and burstiness `CV_a`.

    Computes per-point SLO-feasible winners on realized `$/1M output tokens` and exact
    crossover arrival rates `λ*` and concurrent-request thresholds `E[B]` where higher-capacity
    deployments overtake lower-tariff deployments under P99 SLOs.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if not traffic_grid:
        raise ValueError("traffic_grid must be non-empty")

    from proofline.serving.economics import analyze_serving_slo
    from proofline.serving.generation import serving_policy

    model_cfg = _resolve_model_input(cfg)
    cand_list = [_coerce_candidate(c, i) for i, c in enumerate(candidates)]
    grid_list = [_coerce_traffic(t) for t in traffic_grid]

    # Cache physical SLO reports by (candidate_idx, prompt_len, gen_len, ttft_slo, tpot_slo)
    slo_cache: dict[tuple[int, int, int, float, float], tuple[dict[str, Any], dict[str, Any]]] = {}
    default_chunked = serving_policy().chunked_prefill

    def _get_physical(c_idx: int, tp: TrafficProfile) -> tuple[dict[str, Any], dict[str, Any]]:
        key = (c_idx, tp.prompt_len, tp.gen_len, tp.ttft_p99_slo_ms, tp.tpot_p99_slo_ms)
        if key not in slo_cache:
            c = cand_list[c_idx]
            slo_rep = analyze_serving_slo(
                model_cfg,
                c.gpu,
                num_gpus=c.num_gpus,
                prompt_len=tp.prompt_len,
                gen_len=tp.gen_len,
                quant=c.quant,
                ttft_slo_ms=tp.ttft_p99_slo_ms,
                tpot_slo_ms=tp.tpot_p99_slo_ms,
                prefix_cache_hit_rate=c.prefix_cache_hit_rate,
                kv_pool_util=c.kv_pool_util,
                hourly_usd=c.hourly_usd,
                chunked_prefill=c.chunked_prefill,
                allow_pd_disagg=c.allow_pd_disagg,
                vram_reserve_gib=c.vram_reserve_gib,
            )
            eff_chunked = default_chunked if c.chunked_prefill is None else bool(c.chunked_prefill)
            params = _extract_physical_params(
                slo_rep,
                prompt_len=tp.prompt_len,
                gen_len=tp.gen_len,
                chunked_prefill=eff_chunked,
            )
            slo_cache[key] = (params, slo_rep)
        return slo_cache[key]

    # Cache goodput per (candidate_idx, regime_key) so binary search runs once per regime
    goodput_cache: dict[tuple[int, tuple[Any, ...]], tuple[float, float]] = {}

    def _regime_key(tp: TrafficProfile) -> tuple[Any, ...]:
        return (
            tp.arrival_cv,
            tp.prompt_len,
            tp.gen_len,
            tp.prompt_cv,
            tp.gen_cv,
            tp.burst_tokens_sigma,
            tp.ttft_p99_slo_ms,
            tp.tpot_p99_slo_ms,
        )

    def _get_goodput_and_b(c_idx: int, tp: TrafficProfile) -> tuple[float, float]:
        rkey = _regime_key(tp)
        ckey = (c_idx, rkey)
        if ckey not in goodput_cache:
            params, slo_rep = _get_physical(c_idx, tp)
            gp = _compute_goodput_rps(params, slo_rep, tp)
            if gp > 0.0:
                at_gp = _evaluate_traffic_on_params(
                    params,
                    slo_rep,
                    TrafficProfile(
                        arrival_rate_rps=gp,
                        arrival_cv=tp.arrival_cv,
                        prompt_len=tp.prompt_len,
                        gen_len=tp.gen_len,
                        prompt_cv=tp.prompt_cv,
                        gen_cv=tp.gen_cv,
                        burst_tokens_sigma=tp.burst_tokens_sigma,
                        ttft_p99_slo_ms=tp.ttft_p99_slo_ms,
                        tpot_p99_slo_ms=tp.tpot_p99_slo_ms,
                    ),
                    compute_goodput=False,
                )
                b_at_gp = float(at_gp["expected_kv_concurrency"])
            else:
                b_at_gp = 0.0
            goodput_cache[ckey] = (gp, b_at_gp)
        return goodput_cache[ckey]

    # Build candidate summaries using first traffic point's prompt/gen lengths
    first_tp = grid_list[0]
    candidate_summaries: list[dict[str, Any]] = []
    model_name: str | None = None
    for idx, c in enumerate(cand_list):
        params, slo_rep = _get_physical(idx, first_tp)
        if model_name is None:
            model_name = slo_rep.get("model")
        candidate_summaries.append(
            {
                "label": c.label,
                "device": slo_rep.get("device"),
                "num_gpus": c.num_gpus,
                "tp_degree": params["tp_degree"],
                "dp_replicas": params["dp_replicas"],
                "kv_pool_util": c.kv_pool_util,
                "fits_vram": params["fits_vram"],
                "max_kv_batch_fleet": params["b_max"],
                "fleet_hourly_usd": params["fleet_hourly_usd"],
                "service_capacity_rps": params["mu_service_rps"],
                "saturated_output_tok_per_s": params["saturated_output_tok_per_s"],
                "saturated_usd_per_1m_output_tokens": params["saturated_usd_per_1m"],
            }
        )

    # Evaluate every traffic grid point
    grid_results: list[dict[str, Any]] = []
    unique_regimes: dict[tuple[Any, ...], TrafficProfile] = {}
    for tp in grid_list:
        rkey = _regime_key(tp)
        if rkey not in unique_regimes:
            unique_regimes[rkey] = tp

        evals: dict[str, dict[str, Any]] = {}
        feasible: list[tuple[float, float, float, str]] = []
        for idx, c in enumerate(cand_list):
            params, slo_rep = _get_physical(idx, tp)
            ev = _evaluate_traffic_on_params(
                params, slo_rep, tp, compute_goodput=False
            )
            gp, _ = _get_goodput_and_b(idx, tp)
            ev["goodput_rps"] = gp
            if gp > 0.0 and tp.arrival_rate_rps > 0.0:
                min_replicas = max(1, math.ceil(tp.arrival_rate_rps / gp))
                if tp.gen_len > 0:
                    fleet_scaled_usd_per_1m = (
                        float(min_replicas) * float(params["fleet_hourly_usd"]) * 1e6
                    ) / (3600.0 * tp.arrival_rate_rps * float(tp.gen_len))
                else:
                    fleet_scaled_usd_per_1m = math.inf
            else:
                min_replicas = 0
                fleet_scaled_usd_per_1m = math.inf
            ev["min_replicas_for_slo"] = min_replicas
            ev["fleet_scaled_usd_per_1m_output_tokens"] = fleet_scaled_usd_per_1m
            evals[c.label] = ev
            if ev["is_stable"] and ev["meets_p99_slo"]:
                feasible.append(
                    (
                        float(ev["realized_usd_per_1m_output_tokens"]),
                        float(ev["ttft_p99_ms"]),
                        -gp,
                        c.label,
                    )
                )

        if feasible:
            feasible.sort()
            winner_label = feasible[0][3]
            winner_usd_per_1m = feasible[0][0]
        else:
            winner_label = None
            winner_usd_per_1m = math.inf

        grid_results.append(
            {
                "arrival_rate_rps": tp.arrival_rate_rps,
                "arrival_cv": tp.arrival_cv,
                "prompt_len": tp.prompt_len,
                "gen_len": tp.gen_len,
                "burst_tokens_sigma": tp.burst_tokens_sigma,
                "winner": winner_label,
                "winner_usd_per_1m_output_tokens": winner_usd_per_1m,
                "evaluations": evals,
            }
        )

    # Exact crossover envelope per distinct burstiness/SLO regime:
    # Sort candidates by fleet_hourly_usd ascending (tie-break by goodput descending).
    # Keep only the Pareto frontier of (hourly_usd ascending -> goodput strictly increasing).
    crossovers: list[dict[str, Any]] = []
    crossover_by_cv: dict[float, list[dict[str, Any]]] = {}
    for tp_rep in unique_regimes.values():
        ranked_cands: list[tuple[float, float, float, int]] = []
        for idx in range(len(cand_list)):
            params, _ = _get_physical(idx, tp_rep)
            gp, b_at_gp = _get_goodput_and_b(idx, tp_rep)
            if gp > 0.0:
                ranked_cands.append(
                    (float(params["fleet_hourly_usd"]), -gp, b_at_gp, idx)
                )
        ranked_cands.sort()

        frontier: list[tuple[int, float, float, float]] = []
        best_gp = 0.0
        for hourly, neg_gp, b_at_gp, idx in ranked_cands:
            gp = -neg_gp
            if gp > best_gp + 1e-12:
                frontier.append((idx, hourly, gp, b_at_gp))
                best_gp = gp

        regime_crossovers: list[dict[str, Any]] = []
        for pos in range(len(frontier) - 1):
            idx_a, hourly_a, gp_a, b_a = frontier[pos]
            idx_b, hourly_b, gp_b, _ = frontier[pos + 1]
            multi_rep_cross = (
                (hourly_b / hourly_a) * gp_a if hourly_a > 0.0 else gp_a
            )
            record = {
                "arrival_cv": tp_rep.arrival_cv,
                "prompt_len": tp_rep.prompt_len,
                "gen_len": tp_rep.gen_len,
                "from_candidate": cand_list[idx_a].label,
                "to_candidate": cand_list[idx_b].label,
                "from_hourly_usd": hourly_a,
                "to_hourly_usd": hourly_b,
                "crossover_arrival_rate_rps": gp_a,
                "crossover_concurrency_b": b_a,
                "to_candidate_goodput_rps": gp_b,
                "multi_replica_cost_crossover_rps": multi_rep_cross,
            }
            crossovers.append(record)
            regime_crossovers.append(record)

        crossover_by_cv.setdefault(tp_rep.arrival_cv, []).extend(regime_crossovers)

    return {
        "model": model_name,
        "candidates": candidate_summaries,
        "grid_results": grid_results,
        "crossovers": crossovers,
        "crossover_by_cv": crossover_by_cv,
    }


__all__ = [
    "ArrivalEnvelope",
    "DeploymentCandidate",
    "LatencyRateCurve",
    "TrafficProfile",
    "analyze_stochastic_serving",
    "compare_burst_deployments",
    "concat_latency_rate_curves",
    "erlang_c_probability",
    "kingman_wait_s",
    "pd_pipeline_snc_bounds",
    "snc_bounds",
    "to_pcc_queuing_kwargs",
]
