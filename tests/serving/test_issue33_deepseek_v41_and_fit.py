"""Regression tests for Issue #33: DeepSeek-V4.1, --hourly-usd in compare-gpus, gb300, and --max-concurrency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.hardware.devices import GPU_PRESETS
from proofline.host.serving import FitRequest, fit
from proofline.serving.deployment import parse_device_price_spec
from proofline.serving.economics import analyze_serving_slo, compare_serving_economics
from proofline.serving.ir import compile_serving_ir, decoder_config, prepare_serving_ir
from proofline.serving.models import load_hf_config, resolve_llm_config

DS41_CONFIG: dict[str, Any] = {
    "architectures": ["DeepseekV41ForCausalLM"],
    "model_type": "deepseek_v41",
    "dtype": "bfloat16",
    "quantization_config": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    },
    "text_config": {
        "model_type": "deepseek_v41_text",
        "vocab_size": 129280,
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "n_routed_experts": 384,
        "n_shared_experts": 1,
        "num_experts_per_tok": 6,
        "sliding_window": 128,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_topk": 512,
        "engram_layer_ids": [1, 14],
        "engram_num_embeddings": [384006168, 384016682],
        "engram_max_ngram_size": 4,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "num_nextn_predict_layers": 3,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    },
    "vision_config": {
        "model_type": "deepseek_v41_vision",
        "num_hidden_layers": 32,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "intermediate_size": 2816,
        "patch_size": 14,
    },
}


def test_gb300_preset_present_and_inherits_b300() -> None:
    b300 = GPU_PRESETS["b300"]
    gb300 = GPU_PRESETS["gb300"]
    assert gb300.name == "GB300"
    assert gb300.arch == b300.arch == "sm100"
    assert gb300.vram_gb == 288.0
    assert gb300.BW == b300.BW == 8e12
    assert gb300.host_bw_gbs == 450.0
    assert gb300.interconnect_bw_gbs == 900.0
    assert gb300.hourly_usd > b300.hourly_usd


def test_parse_device_price_spec() -> None:
    assert parse_device_price_spec("2xb300=9.75") == ("2xb300", 9.75)
    assert parse_device_price_spec("4xb200") == ("4xb200", None)
    assert parse_device_price_spec("gb300=0") == ("gb300", 0.0)
    with pytest.raises(ValueError):
        parse_device_price_spec("2xb300=-1")


def test_deepseek_v41_engram_dspark_mixed_quant_and_hybrid_kv(tmp_path: Path) -> None:
    cfg_path = tmp_path / "ds41.json"
    cfg_path.write_text(json.dumps(DS41_CONFIG), encoding="utf-8")
    cfg = load_hf_config(cfg_path)

    expected_engram = (384006168 + 384016682) * 256
    assert cfg.ngram_params == expected_engram
    assert cfg.resident_aux_params == expected_engram
    assert cfg.mtp_params > 10_000_000_000
    assert cfg.non_expert_dtype == "fp8"
    assert cfg.num_full_layers == 4
    assert cfg.num_sliding_layers == 36
    assert cfg.sparse_attn_kv_budget == 512

    # Round-trip through proofline.source.v1 preserves resident_aux_params & non_expert_dtype.
    ir_doc = compile_serving_ir(cfg)
    reopened = decoder_config(prepare_serving_ir(ir_doc))
    assert reopened.resident_aux_params == cfg.resident_aux_params
    assert reopened.non_expert_dtype == "fp8"
    assert reopened.num_full_layers == 4
    assert reopened.num_sliding_layers == 36

    # Native MXFP4/FP8 weights should reflect ~462-485 GiB (not ~283.68 GiB),
    # so 4x RTX PRO 6000 (384 GiB VRAM) must report fits_vram=False while 2x B300 fits.
    slo_2xb300 = analyze_serving_slo(
        cfg,
        "2xb300",
        prompt_len=32768,
        gen_len=512,
        quant="mxfp4",
        tpot_slo_ms=10.0,
        ttft_slo_ms=1000.0,
        prefix_cache_hit_rate=0.85,
    )
    assert 460.0 <= slo_2xb300["vram_weights_GiB"] <= 485.0
    assert slo_2xb300["fits_vram"] is True

    slo_4xrtx = analyze_serving_slo(
        cfg,
        "4xrtx_pro_6000",
        prompt_len=32768,
        gen_len=512,
        quant="mxfp4",
        tpot_slo_ms=10.0,
        ttft_slo_ms=1000.0,
        prefix_cache_hit_rate=0.85,
    )
    assert slo_4xrtx["fits_vram"] is False

    # KV/seq must scale with prompt length (not stay stuck at constant 5.00 MiB).
    slo_8k = analyze_serving_slo(
        cfg, "2xb300", prompt_len=8192, gen_len=512, quant="mxfp4"
    )
    slo_32k = analyze_serving_slo(
        cfg, "2xb300", prompt_len=32768, gen_len=512, quant="mxfp4"
    )
    assert slo_8k["kv_per_seq_MiB"] > 20.0
    assert slo_32k["kv_per_seq_MiB"] > 3.0 * slo_8k["kv_per_seq_MiB"]


def test_fit_hourly_usd_propagate_compare_price_and_max_concurrency(tmp_path: Path) -> None:
    cfg_path = tmp_path / "ds41.json"
    cfg_path.write_text(json.dumps(DS41_CONFIG), encoding="utf-8")

    plan = fit(
        FitRequest(
            target=str(cfg_path),
            gpu="2xb300",
            prompt_len=32768,
            gen_len=512,
            quant="mxfp4",
            kv_dtype="fp8",
            ttft_slo_ms=1000.0,
            tpot_slo_ms=10.0,
            prefix_cache_hit_rate=0.85,
            hourly_usd=9.75,
            compare_gpus=["2xb300", "4xrtx_pro_6000", "4xb200=5.0", "2xgb300"],
        )
    )
    # Native 2x B300 fits in VRAM without offloading; 1x GB300 triggers tiered offload
    # reporting the ~183 GiB Engram host table over NVLink-C2C.
    assert plan.slo["fits_vram"] is True
    assert plan.slo["fleet_hourly_usd"] == pytest.approx(19.5)
    assert plan.economics is not None

    plan_1xgb300 = fit(
        FitRequest(
            target=str(cfg_path),
            gpu="1xgb300",
            prompt_len=32768,
            gen_len=512,
            quant="mxfp4",
            kv_dtype="fp8",
            ttft_slo_ms=1000.0,
            tpot_slo_ms=10.0,
            prefix_cache_hit_rate=0.85,
            compare_gpus=None,
        )
    )
    assert plan_1xgb300.offload is not None
    assert plan_1xgb300.offload["ngram_host_table_GiB"] > 150.0

    by_key = {(row["device"], row["num_gpus"]): row for row in plan.economics}
    b300_row = by_key[("B300", 2)]
    assert b300_row["fleet_hourly_usd"] == pytest.approx(19.5)
    assert b300_row["best_usd_per_1m_output_tokens"] == pytest.approx(
        plan.slo["best_usd_per_1m_output_tokens"]
    )
    assert by_key[("B200", 4)]["fleet_hourly_usd"] == pytest.approx(20.0)
    assert by_key[("RTX-PRO-6000", 4)]["fits_vram"] is False
    assert by_key[("GB300", 2)]["fits_vram"] is True

    # Bounded concurrency cap should strictly limit active_concurrency_fleet <= max_concurrency.
    capped = fit(
        FitRequest(
            target=str(cfg_path),
            gpu="2xb300",
            prompt_len=32768,
            gen_len=512,
            quant="mxfp4",
            kv_dtype="fp8",
            ttft_slo_ms=1000.0,
            tpot_slo_ms=10.0,
            prefix_cache_hit_rate=0.85,
            hourly_usd=9.75,
            compare_gpus=["2xb300", "2xgb300"],
            max_concurrency=8,
        )
    )
    assert capped.slo["max_kv_batch_per_replica"] * capped.slo["dp_replicas"] <= 8
    assert capped.slo["colocated_best"]["active_concurrency_fleet"] <= 8
    assert capped.economics is not None
    for row in capped.economics:
        if row["meets_slo"] and row["colocated_best"] is not None:
            assert row["colocated_best"]["active_concurrency_fleet"] <= 8

    # Direct compare_serving_economics supports =USD and max_concurrency too.
    rows = compare_serving_economics(
        resolve_llm_config("llama3-8b"),
        ["1xh100=4.0", "2xh100=4.0"],
        prompt_len=2048,
        gen_len=256,
        quant="fp8",
        max_concurrency=4,
    )
    for row in rows:
        if row["colocated_best"] is not None:
            assert row["colocated_best"]["active_concurrency_fleet"] <= 4
        assert row["fleet_hourly_usd"] == pytest.approx(4.0 * row["num_gpus"])


def test_qwen3_8_flash_next_preserves_host_offload_semantics() -> None:
    q38 = resolve_llm_config("qwen3.8-flash-next")
    assert q38.ngram_params == 51_200_000_000
    assert q38.resident_aux_params == 0
    assert q38.non_expert_dtype is None
