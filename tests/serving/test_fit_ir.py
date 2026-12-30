"""Replay detached model and machine images against the published fit behavior."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from proofline import Engine, compile_constraints
from proofline._native.serving_ir import Model
from proofline.config import use_config
from proofline.hardware.constraints import ConstraintIR
from proofline.host.serving import ServingPlan
from proofline.serving.ir import FitTarget, compile_serving_ir, prepare_serving_ir
from proofline.source import from_ir

Record = dict[str, Any]


def _machine(name: str) -> ConstraintIR:
    return ConstraintIR.from_dict(
        json.loads(json.dumps(compile_constraints(name).to_dict()))
    )


@pytest.mark.parametrize(
    "model,gpu,count,quant,prompt,generated,hit,rate",
    [
        ("llama3-8b", "h100", 1, "w4a16", 4096, 512, 0, 2378.0),
        ("deepseek-v3", "b200", 8, "fp8", 4096, 512, 0.25, 32948.0),
        ("qwen3.8-flash-next", "h200", 4, "w4a16", 2048, 1024, 0.75, 59276.4),
        ("gemma3-27b", "h100", 2, "fp8", 4096, 0, 0.5, 152311.4),
    ],
)
def test_reopen_catalog_workloads(
    model: str,
    gpu: str,
    count: int,
    quant: str,
    prompt: int,
    generated: int,
    hit: float,
    rate: float,
) -> None:
    image: Record = json.loads(json.dumps(compile_serving_ir(model)))
    assert image["schema"] == "proofline.source.v1"
    query: Record = {
        "quant": quant,
        "prompt_len": prompt,
        "gen_len": generated,
        "prefix_cache_hit_rate": hit,
    }
    original: ServingPlan = Engine(f"{count}x{gpu}").fit(model, **query)
    detached: ServingPlan = Engine(_machine(gpu)).fit(
        from_ir(image),
        num_gpus=count,
        hourly_usd=Engine(gpu).device.hourly_usd,
        **query,
    )
    objective: str = "best_output_tok_per_s" if generated else "best_input_tok_per_s"
    assert detached.slo[objective] == pytest.approx(rate, abs=0.05)
    assert detached.slo["batch_sweep"] == original.slo["batch_sweep"]
    assert (
        detached.slo["pd_disaggregated_best"] == original.slo["pd_disaggregated_best"]
    )
    assert detached.sweep == original.sweep
    assert detached.launch == original.launch


def test_semantic_edit_changes_capacity_while_catalog_is_out_of_scope() -> None:
    with use_config(
        {
            "catalogs": {
                "models": {
                    "private": {"extends": "llama3-8b", "mlp_type": "local_gate"}
                },
                "model_formats": {"native": {"mlp_matrices": {"local_gate": 3}}},
            }
        }
    ):
        image: Record = compile_serving_ir("private")
    engine: Engine = Engine(_machine("h100"))
    pinned: Model = prepare_serving_ir(image["program"])
    before: ServingPlan = engine.fit(pinned, tpot_slo_ms=10, hourly_usd=2.8)
    assert before.slo["vram_weights_GiB"] == 3.739
    assert before.slo["kv_per_seq_MiB"] == 576
    assert before.slo["max_kv_batch_per_replica"] == 111
    assert before.slo["colocated_best"]["batch_per_replica"] == 50
    assert before.slo["best_output_tok_per_s"] == pytest.approx(2310.3, abs=0.05)
    assert before.slo["best_usd_per_1m_output_tokens"] == 0.3367
    terms: list[Record] = image["program"]["functions"][0]["terms"]
    mixer: Record = next(t for t in terms if t["op"] == "decoder.mixer")
    mixer["attributes"]["n_kv_heads"] = "4"
    after: ServingPlan = engine.fit(image, tpot_slo_ms=10, hourly_usd=2.8)
    assert after.slo["kv_per_seq_MiB"] == 288
    assert after.slo["max_kv_batch_per_replica"] > 222
    assert after.slo["vram_weights_GiB"] < before.slo["vram_weights_GiB"]
    repriced: ServingPlan = engine.fit(pinned, tpot_slo_ms=10, hourly_usd=1.4)
    assert repriced.slo["kv_per_seq_MiB"] == 576
    assert repriced.slo["best_output_tok_per_s"] == before.slo["best_output_tok_per_s"]
    assert repriced.slo["best_usd_per_1m_output_tokens"] == 0.1683


def test_comparison_respects_each_pinned_layout_and_tariff() -> None:
    image: Record = compile_serving_ir("llama3-8b")
    fast: ConstraintIR = _machine("h100")
    with use_config(
        {
            "catalogs": {
                "devices": {"h100": {"BW": 0.5e12}},
                "formats": {"w4a16": {"storage_bytes": 0.75, "aliases": ["compact"]}},
            }
        }
    ):
        slow: ConstraintIR = _machine("h100")
    assert slow.profile.name == fast.profile.name and slow.revision() != fast.revision()
    aliased: ServingPlan = Engine(slow).fit(image, quant="compact")
    assert aliased.slo["vram_weights_GiB"] == 5.609
    assert "--quantization awq_marlin" in aliased.launch["vllm"]
    targets: list[FitTarget | str] = [
        FitTarget(slow, 1, 2.8),
        FitTarget(fast, 1, 0),
        "h100",
        FitTarget(fast, 1, 2.8),
    ]
    for primary in (slow, fast):
        result: ServingPlan = Engine(primary).fit(image, compare=targets)
        assert result.economics is not None
        cheapest, duplicate, slower, unknown = result.economics
        assert cheapest["batch_sweep"] == duplicate["batch_sweep"]
        assert cheapest["fleet_hourly_usd"] == duplicate["fleet_hourly_usd"] == 2.8
        assert (
            cheapest["best_output_tok_per_s"]
            == unknown["best_output_tok_per_s"]
            == pytest.approx(2378.0, abs=0.05)
        )
        assert unknown["fleet_hourly_usd"] == 0
        assert slower["vram_weights_GiB"] == 5.609
        assert slower["best_output_tok_per_s"] == pytest.approx(580.5, abs=0.05)
        selected = slower if primary == slow else cheapest
        assert result.slo["best_output_tok_per_s"] == selected["best_output_tok_per_s"]


def test_query_changes_split_or_tiered_placement() -> None:
    target: ConstraintIR = _machine("h100")
    with use_config({"catalogs": {"serving": {"inference": {"tp_degrees": [1]}}}}):
        split: ServingPlan = Engine(target).fit(
            compile_serving_ir("llama3-8b"),
            num_gpus=8,
            prompt_len=8192,
            gen_len=1024,
            tpot_slo_ms=2,
        )
    assert split.slo["recommended_mode"] == "pd_disaggregated"
    pd: Record = split.slo["pd_disaggregated_best"]
    assert (pd["prefill_gpus"], pd["decode_gpus"], pd["output_tok_per_s"]) == (
        2,
        6,
        pytest.approx(6661.5, abs=0.05),
    )
    image: Record = compile_serving_ir("deepseek-v3")
    for ram, pinned in ((512, True), (8, False)):
        plan: ServingPlan = Engine(target).fit(
            image,
            prompt_len=1024,
            gen_len=256,
            prefix_cache_hit_rate=0.25,
            host_ram_gb=ram,
        )
        assert plan.offload is not None
        assert plan.offload["host_ram_required_GiB"] == 235.054
        assert plan.offload["fits_tiered_vram_plus_host"] is pinned
        assert ("-ot" in shlex.split(plan.launch["llama_cpp"])) is pinned


def test_detached_hf_hints_and_launch_reference(tmp_path: Path) -> None:
    config: Path = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "_name_or_path": "Museum",
                "model_type": "llama",
                "num_hidden_layers": 16,
                "hidden_size": 2048,
                "intermediate_size": 8192,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "vocab_size": 65536,
                "tie_word_embeddings": False,
                "torch_dtype": "bfloat16",
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "ignore": ["lm_head"],
                },
            }
        )
    )
    image: Path = tmp_path / "model.json"
    image.write_text(json.dumps(compile_serving_ir(str(config))))
    config.unlink()
    engine: Engine = Engine(_machine("v100"))
    ref: str = "served models/checkpoint"
    plan: ServingPlan = engine.fit(image, model_ref=ref)
    assert plan.slo["model"] == "Museum"
    assert plan.slo["quant_label"] == "W4A16/KV-FP16"
    assert plan.slo["vram_weights_GiB"] == 0.953
    assert shlex.split(plan.launch["vllm"])[2] == ref
    packed: ServingPlan = engine.fit(
        image, lm_head_dtype="w4a16", embed_dtype="w4a16", kv_dtype="int8"
    )
    assert plan.slo["vram_weights_GiB"] - packed.slo[
        "vram_weights_GiB"
    ] == pytest.approx(2 * 65536 * 2048 * (2 - 0.5) / 1024**3)
    assert packed.slo["kv_per_seq_MiB"] == 72


def test_offload_uses_bound_precision_independently_of_launch_reference() -> None:
    engine: Engine = Engine(_machine("rtx4090"))
    image: Record = compile_serving_ir("deepseek-v3")
    image["program"]["functions"][0]["attributes"]["reference"] = ""
    query: Record = {"prompt_len": 512, "gen_len": 30, "host_ram_gb": 292}
    compact: ServingPlan = engine.fit(image, **query)
    mixed: ServingPlan = engine.fit(
        image,
        **query,
        kv_dtype="int8",
        lm_head_dtype="bf16",
        embed_dtype="fp16",
        model_ref="owner/weights",
    )
    assert compact.launch == {}
    assert compact.offload is not None and mixed.offload is not None
    assert compact.offload["fits_tiered_vram_plus_host"]
    assert not mixed.offload["fits_tiered_vram_plus_host"]
    assert "-ot" not in shlex.split(mixed.launch["llama_cpp"])
    assert mixed.offload["quant_label"] == mixed.slo["quant_label"] == "W4A16/KV-INT8"
    # Two independent W4 tables become 16-bit. Each retained MLA latent
    # and rotary column shrinks from two bytes to one across all 61 layers.
    delta: float = 2 * 7168 * 129280 * (2 - 0.5) - 61 * (512 + 64) * (512 + 30)
    for metric in ("pinned_backbone_and_kv_GiB", "host_ram_required_GiB"):
        assert mixed.offload[metric] - compact.offload[metric] == pytest.approx(
            delta / 1024**3, abs=0.001
        )
