"""Host projection of native serving decisions to the established report schema."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from proofline._native import deployment, inference
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.serving.deployment import Offer, Study, prepare_study
from proofline.serving.generation import PREFILL_ONLY
from proofline.serving.ir import FitTarget, ModelInput
from proofline.serving.quantization import LLMQuantSpec


def _display(value: float, digits: int) -> float:
    # Preserve the normal precision for comparable results. A small positive
    # measurement/price is distinct from a missing rate or an idle program.
    return round(value, digits) or value


def _scale_device_for_tp(device: GPU, tp: int) -> GPU:
    """Aggregate resources within one replica; collectives are charged separately."""
    if tp <= 1:
        return device

    def scaled(rate: float | None) -> float | None:
        return None if rate is None else float(rate) * tp

    return replace(
        device,
        name=f"{tp}x{device.name}",
        F=float(device.F) * tp,
        BW=float(device.BW) * tp,
        F_fp32=scaled(device.F_fp32),
        F_tf32=scaled(device.F_tf32),
        F_fp8=scaled(device.F_fp8),
        F_int8=scaled(device.F_int8),
        F_fp4=scaled(device.F_fp4),
        sram_bytes=float(device.sram_bytes) * tp,
        vram_gb=float(device.vram_gb) * tp,
        usable_vram_gb=scaled(device.usable_vram_gb),
        hourly_usd=float(device.hourly_usd) * tp,
        sm_count=device.sm_count * tp,
        format_rates=tuple((key, rate * tp) for key, rate in device.format_rates),
    )


def _batch(row: deployment.Batch, replicas: int, generated: int) -> dict[str, Any]:
    point: inference.BatchPoint = row.latency
    output: deployment.Rate = row.output
    total: deployment.Rate = row.total
    data: dict[str, Any] = {
        "batch_per_replica": point.batch,
        "active_concurrency_fleet": point.batch * replicas,
        "TTFT_ms": _display(point.ttft_ms, 2),
        "TPOT_ms": _display(point.tpot_ms, 3),
        "pure_decode_TPOT_ms": point.pure_tpot_ms,
        "batch_prefill_ms": point.batch_prefill_ms,
        "batch_service_ms": point.batch_prefill_ms + generated * point.pure_tpot_ms,
        "meets_slo": row.meets_slo,
        "output_tok_per_s": output.tokens_per_second,
        "total_tok_per_s": total.tokens_per_second
        if generated
        else _display(total.tokens_per_second, 1),
        "usd_per_1m_output_tokens": _display(output.usd_per_million, 4),
        "usd_per_1m_total_tokens": _display(total.usd_per_million, 4),
    }
    if not generated:
        data.update(
            output_metrics_status=PREFILL_ONLY,
            input_tok_per_s=data["total_tok_per_s"],
            usd_per_1m_input_tokens=data["usd_per_1m_total_tokens"],
        )
    return data


def _split(split: deployment.Split | None) -> dict[str, Any] | None:
    if split is None:
        return None
    point: inference.BatchPoint = split.decode
    return {
        "prefill_replicas": split.prefill_replicas,
        "decode_replicas": split.decode_replicas,
        "prefill_gpus": split.prefill_replicas * split.degree,
        "decode_gpus": split.decode_replicas * split.degree,
        "decode_batch_per_replica": point.batch,
        "TTFT_ms": _display(point.ttft_ms, 2),
        "TPOT_ms": _display(point.pure_tpot_ms, 3),
        "output_tok_per_s": split.output.tokens_per_second,
        "usd_per_1m_output_tokens": _display(split.output.usd_per_million, 4),
    }


def _summary(study: Study, offer: Offer, result: deployment.Outcome) -> dict[str, Any]:
    generated: int = study.scenario.generated
    rate: deployment.Rate = result.objective
    throughput: float = _display(rate.tokens_per_second, 1)
    price: float = _display(rate.usd_per_million, 4)
    data: dict[str, Any] = {
        "quant_label": offer.label,
        "num_gpus": offer.request.devices,
        "tp_degree": result.degree,
        "dp_replicas": result.replicas,
        "fits_vram": result.fits_vram,
        "meets_slo": result.meets_slo,
        "recommended_mode": result.mode.name,
        "throughput_scope": "full_requests" if generated else "prefill_only",
        "evidence_level": "analytical_model",
        "vram_weights_GiB": _display(result.weights_bytes / 1024**3, 3),
        "best_output_tok_per_s": rate.tokens_per_second if generated else 0.0,
        "best_usd_per_1m_output_tokens": price if generated else 0.0,
    }
    if isinstance(study.request, deployment.TensorStudy):
        probe: int = study.request.probe_batch
        peak: float = study.request.peak_activation_bytes(
            probe, offer.request.precision.activation_bytes
        )
        data.update(
            activation_peak_per_request_MiB=peak / probe / 1024**2,
            max_batch_per_replica=result.max_batch,
            best_requests_per_s=rate.tokens_per_second
            / (generated or study.scenario.prompt),
        )
    else:
        data["kv_per_seq_MiB"] = _display(result.cache_bytes / 1024**2, 3)
    if not generated:
        best: deployment.Batch | None = result.colocated
        data.update(
            output_metrics_status=PREFILL_ONLY,
            best_input_tok_per_s=throughput,
            best_usd_per_1m_input_tokens=price,
            best_prefill_ms=_display(best.latency.ttft_ms, 2)
            if best is not None
            else None,
        )
    return data


def report(study: Study, offer: Offer, result: deployment.Outcome) -> dict[str, Any]:
    scenario: deployment.Scenario = study.scenario
    chosen: deployment.Batch | None = result.colocated
    replicas: int = result.replicas
    generated: int = scenario.generated
    facts: dict[str, Any]
    if isinstance(study.request, deployment.TensorStudy):
        work: dict[str, float] = study.request.work()
        facts = {"tensor_work": work, "tensor_work_batch": study.request.probe_batch}
        if not work["stages"]:
            facts["throughput_status"] = "no_device_work"
    else:
        facts = {
            "max_kv_batch_per_replica": result.max_batch,
            "geometry": study.cfg.geometry,
        }
    if study.explicit_context:
        facts["context_len"] = scenario.prompt
        if not isinstance(study.request, deployment.TensorStudy):
            facts["prefix_cached_tokens"] = scenario.prompt - study.request.new_tokens
    return {
        **dict(study.identity),
        "semantic_kind": study.cfg.kind,
        "constraint_revision": offer.constraint_revision,
        "model": study.model,
        "device": offer.device,
        "prompt_len": study.request.new_tokens
        if study.explicit_context
        else scenario.prompt,
        "gen_len": generated,
        "prefix_cache_hit_rate": scenario.prefix_hit,
        "ttft_slo_ms": scenario.ttft_ms,
        "tpot_slo_ms": scenario.tpot_ms,
        "fleet_hourly_usd": _display(result.fleet_hourly_usd, 3),
        **_summary(study, offer, result),
        **facts,
        "colocated_best": _batch(chosen, replicas, generated)
        if chosen is not None
        else None,
        "pd_disaggregated_best": _split(result.disaggregated),
        "batch_sweep": [_batch(point, replicas, generated) for point in result.grid],
    }


def sweep_report(
    study: Study,
    offers: Sequence[Offer],
    results: Sequence[deployment.Outcome],
    count: int,
) -> tuple[list[dict[str, Any]], str]:
    scope: str = "single_gpu" if count == 1 else "multi_gpu_cluster"
    return [
        {
            **_summary(study, offer, outcome),
            "weight_fmt": offer.fmt,
            **({"kv_dtype": offer.kv_dtype} if offer.kv_dtype else {}),
            "group_size": offer.group_size,
            "sweep_scope": scope,
        }
        for offer, outcome in zip(offers, results, strict=True)
    ], scope


def analyze_serving_slo(
    cfg: ModelInput,
    gpu: GPU | str | FitTarget | ConstraintIR | None = None,
    *,
    num_gpus: int = 1,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    prefix_cache_hit_rate: float | None = None,
    kv_pool_util: float | None = None,
    hourly_usd: float | None = None,
    chunked_prefill: bool | None = None,
    allow_pd_disagg: bool | None = None,
    vram_reserve_gib: float | None = None,
    max_concurrency: int | None = None,
) -> dict[str, Any]:
    """Rank fleet layouts using raw native timings against TTFT and TPOT targets."""
    study: Study = prepare_study(
        cfg,
        prompt_len=prompt_len,
        gen_len=gen_len,
        ttft_slo_ms=ttft_slo_ms,
        tpot_slo_ms=tpot_slo_ms,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        kv_pool_util=kv_pool_util,
        vram_reserve_gib=vram_reserve_gib,
        allow_pd_disagg=allow_pd_disagg,
        chunked_prefill=chunked_prefill,
        max_concurrency=max_concurrency,
    )
    offer: Offer = study.offer(gpu, quant, num_gpus=num_gpus, hourly_usd=hourly_usd)
    return report(study, offer, study.request.assess(offer.request))


def compare_serving_economics(
    cfg: ModelInput,
    device_specs: Sequence[str | GPU | FitTarget | ConstraintIR],
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    prefix_cache_hit_rate: float | None = None,
    hourly_usd: float | None = None,
    max_concurrency: int | None = None,
) -> list[dict[str, Any]]:
    """Compare SLO-constrained Goodput and `$/1M output tokens` across multiple GPU/cluster specs."""
    study: Study = prepare_study(
        cfg,
        prompt_len=prompt_len,
        gen_len=gen_len,
        ttft_slo_ms=ttft_slo_ms,
        tpot_slo_ms=tpot_slo_ms,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        max_concurrency=max_concurrency,
    )
    offers: list[Offer] = [
        study.offer(device, quant, hourly_usd=hourly_usd) for device in device_specs
    ]
    ranked: list[deployment.Comparison] = study.request.compare(
        [offer.request for offer in offers]
    )
    return [report(study, offers[row.offer], row.outcome) for row in ranked]
