"""Native decisions across the catalog, public SDK, and host report boundary."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from proofline._native import deployment
from proofline.commands.fitting import FitRequest, ServingPlan, fit
from proofline.config import use_config
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.serving.deployment import Offer, Study, prepare_study
from proofline.serving.economics import (
    analyze_serving_slo,
    compare_serving_economics,
    report,
)
from proofline.serving.generation import analyze_llm_generation, llm_quantization_sweep
from proofline.serving.models import LLMConfig, resolve_llm_config
from proofline.serving.quantization import LLMQuantSpec


def test_prepared_study_pins_the_request_scope_across_offer_binding() -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    with use_config(
        {
            "catalogs": {
                "devices": {
                    "private_rack": {
                        "extends": "h100",
                        "name": "Private rack",
                        "hourly_usd": 3.125,
                    }
                },
                "serving": {"inference": {"tp_degrees": [2]}},
            },
            "defaults": {
                "fit": {"gpu": "6xprivate_rack", "quant": "w8a16", "gen_len": 0}
            },
        }
    ):
        study: Study = prepare_study(
            cfg,
            prompt_len=None,
            gen_len=None,
            ttft_slo_ms=None,
            tpot_slo_ms=None,
            prefix_cache_hit_rate=None,
        )
        expected: dict[str, Any] = analyze_serving_slo(cfg)
    # Defer the catalog lookup until after leaving the defining scope.
    offer: Offer = study.offer(None, None)
    assessment: deployment.Outcome = study.request.assess(offer.request)
    assert assessment.mode == deployment.Mode.prefill_only
    assert (assessment.degree, assessment.replicas) == (2, 3)
    assert assessment.fleet_hourly_usd == 18.75
    assert report(study, offer, assessment) == expected


def test_pricing_only_changes_tariff_and_stable_ranking() -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    gpu: GPU = GPU_PRESETS["h100"]
    offers: list[GPU] = [
        replace(gpu, name=name, hourly_usd=price)
        for name, price in (("unpriced", 0), ("high", 8), ("A", 2), ("B", 2))
    ]
    results: list[dict[str, Any]] = compare_serving_economics(cfg, offers)
    assert [row["device"] for row in results] == ["A", "B", "high", "unpriced"]
    assert len({row["best_output_tok_per_s"] for row in results}) == 1
    assert results[2]["best_usd_per_1m_output_tokens"] == pytest.approx(
        4 * results[0]["best_usd_per_1m_output_tokens"], abs=0.00025
    )


@pytest.mark.parametrize("generated", [0, 64])
def test_sweep_reuses_single_replica_accounting(generated: int) -> None:
    cfg: LLMConfig = resolve_llm_config("qwen3.8-flash-next")
    gpu: GPU = GPU_PRESETS["v100"]
    choices: list[LLMQuantSpec] = [
        LLMQuantSpec("w4a16", group_size=128, lm_head_dtype="fp16"),
        LLMQuantSpec("bf16"),
        LLMQuantSpec("fp8", kv_dtype="bf16", sparse_24=True),
    ]
    rows: list[dict[str, Any]] = llm_quantization_sweep(
        cfg, gpu, formats=choices, gen_len=generated
    )
    assert [row["kv_dtype"] for row in rows] == ["fp16", "fp16", "bf16"]
    for row, choice in zip(rows, choices, strict=True):
        reference: dict[str, Any] = analyze_llm_generation(
            cfg, gpu, gen_len=generated, quant=choice
        )
        assert row.items() >= reference.items()
        assert (
            row["e2e_speedup_vs_bf16"]
            == rows[1]["T_e2e_total_ms"] / row["T_e2e_total_ms"]
        )
        assert row["decode_speedup_vs_bf16"] == (
            rows[1]["T_decode_total_ms"] / row["T_decode_total_ms"]
            if generated
            else 1.0
        )


def test_whole_fit_combines_primary_and_offer_comparison() -> None:
    req: FitRequest = FitRequest(
        "llama3-8b", "h100", 4096, 512, "w4a16", 1000, 50, 0, ["h200", "h100", "h200"]
    )
    result: ServingPlan = fit(req)
    assert result.economics is not None
    assert len(result.economics) == 3
    assert result.economics[1:] == [result.economics[1]] * 2
    assert result.economics[0] == result.slo
    assert (
        result.slo["best_usd_per_1m_output_tokens"]
        < result.economics[1]["best_usd_per_1m_output_tokens"]
    )
    # The same workload is exercised by cpp/tests/planning/catalog.cpp.
    assert result.slo["max_kv_batch_per_replica"] == 111
    assert result.slo["best_output_tok_per_s"] == pytest.approx(2378.0, abs=0.05)
    assert result.slo["best_usd_per_1m_output_tokens"] == 0.3271


@pytest.mark.parametrize("chunked", [False, True])
def test_full_service_includes_every_prefill_even_at_batch_one(chunked: bool) -> None:
    # Near the tensor roof a rate rounded to 0.1 would exceed it.
    gpu = GPU_PRESETS["b200"]
    cfg = resolve_llm_config("llama3-70b")
    args: dict[str, Any] = dict(prompt_len=512, gen_len=128, quant="fp8")
    result = analyze_serving_slo(cfg, gpu, chunked_prefill=chunked, **args)
    assert result["throughput_scope"] == "full_requests"
    assert result["evidence_level"] == "analytical_model"
    assert result["batch_sweep"][0]["batch_per_replica"] == 1
    for row in [*result["batch_sweep"], result["colocated_best"]]:
        batch = row["batch_per_replica"]
        independent = analyze_llm_generation(cfg, gpu, batch_size=batch, **args)
        service = independent["TTFT_ms"] + independent["T_decode_total_ms"]
        assert row["batch_prefill_ms"] == pytest.approx(independent["TTFT_ms"])
        assert row["batch_service_ms"] == pytest.approx(service)
        assert row["output_tok_per_s"] == pytest.approx(batch * 128e3 / service)
        assert row["total_tok_per_s"] == pytest.approx(row["output_tok_per_s"] * 5)
        assert row["output_tok_per_s"] * 88_425_445_195_776 <= 128 * gpu.peak_flops(
            "fp8"
        ) * (1 + 1e-12)
