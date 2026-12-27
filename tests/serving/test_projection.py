"""Public serving frontends must consume the same pinned native projections."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import proofline as pl
from proofline._native import serving_ir
from proofline.host.frontends import decoder_input
from proofline.serving.deployment import Study, prepare_study
from proofline.serving.generation import architecture, lower_target
from proofline.serving.models import MODEL_PRESETS, LLMConfig
from proofline.serving.quantization import LLMQuantSpec

Record = dict[str, Any]


def _study(model: LLMConfig | pl.SemanticInput | serving_ir.Model) -> Study:
    return prepare_study(
        model,
        prompt_len=7,
        context_len=4096,
        gen_len=16,
        ttft_slo_ms=1000,
        tpot_slo_ms=50,
        prefix_cache_hit_rate=None,
    )


def test_one_native_projection_from_every_decoder_frontend() -> None:
    name: str = "llama3-8b"
    record: LLMConfig = MODEL_PRESETS[name]
    bound: pl.SemanticInput = decoder_input(record)
    assert _study(record).cfg is _study(bound).cfg is _study(bound.model).cfg
    assert architecture(record) is architecture(bound) is architecture(bound.model)
    # Mutating a public document does not mutate the cached catalog translation.
    detached: Record = pl.compile_serving_ir(name)
    detached["program"]["functions"][0]["attributes"]["reference"] = "elsewhere/weights"
    subject: pl.SemanticInput = pl.SemanticInput(detached)
    assert subject.revision == bound.revision
    engine: pl.Engine = pl.Engine("h100", "w4a16")
    query: Record = {"prompt_len": 7, "context_len": 4096, "gen_len": 16}
    estimates: list[Record] = [
        engine.fit(model, quant="w4a16", **query).slo
        for model in (name, record, bound, detached, subject)
    ]
    assert all(row == estimates[0] for row in estimates)
    check: Record = engine.check(name, quant="w4a16", **query).payload()
    solve: Record = engine.solve(subject, **query)
    for key in (
        "semantic_revision",
        "binding_revision",
        "constraint_revision",
        "workload_revision",
    ):
        assert check[key] == solve[key] == estimates[0][key]
    assert estimates[0]["prefix_cached_tokens"] == 4089


def test_private_formats_survive_offload_generation_and_launch() -> None:
    # V100 has no native BF16. An unquantized table follows the decoder hint
    # and physical fallback; an explicit table layout still takes precedence.
    model: LLMConfig = replace(
        MODEL_PRESETS["deepseek-v3"],
        unquantized_embeddings=True,
        unquantized_lm_head=True,
        base_dtype="bf16",
    )
    machine: pl.ConstraintIR = pl.compile_constraints(
        "v100",
        config={
            "catalogs": {
                "formats": {
                    "w4a16": {"storage_bytes": 0.75, "aliases": ["ice4"]},
                }
            }
        },
    )
    subject: pl.SemanticInput = pl.SemanticInput(
        json.loads(json.dumps(pl.compile_serving_ir(model)))
    )
    query: Record = dict(prompt_len=97, gen_len=7, quant="ice4")
    with pl.use_config({"catalogs": {"formats": {"fp32": {"aliases": ["ice4"]}}}}):
        estimates: list[Record] = [
            pl.analyze_llm_generation(item, machine, **query)
            for item in (model, subject, subject.model)
        ]
        assert estimates[0] == estimates[1] == estimates[2]
        row: Record = estimates[0]
        assert row["weight_bytes_per_elem"] == 0.75
        assert row["lm_head_dtype"] == row["embed_dtype"] == "fp16"
        with pl.physical(machine) as target:
            spec: LLMQuantSpec = LLMQuantSpec("ice4", lm_head_dtype="fp32")
            bound = lower_target(target.gpu, spec, subject)
            assert bound.head_bytes == 4 and bound.embed_bytes == 2
            assert spec.for_model(model, target.gpu).embed_dtype == "fp16"
            price = _study(subject).offer(machine, spec)
            assert price.request.precision.head_bytes == bound.head_bytes
            assert price.request.precision.embed_bytes == bound.embed_bytes
        # Direct convenience methods resolve the image's aliases even when
        # the caller's catalog assigns the same spelling to an FP32 format.
        assert spec.tensor_core_flops(machine) == bound.machine.tensor_rate
        assert spec.software_dequant(machine) is bound.software
        plan = pl.Engine(machine).fit(subject, **query)
        assert plan.slo == pl.analyze_serving_slo(model, machine, **query)
        assert plan.offload == pl.analyze_moe_offload_placement(model, machine, **query)
        launch: Record = pl.emit_launch_configs(model, machine, **query)
        assert launch == plan.launch
        assert "--quantization awq_marlin" in launch["vllm"]
        assert pl.prove_llm_trajectory_z3(subject, machine, **query)["proven"]


def test_prepared_decoder_separates_catalog_matrix_counts() -> None:
    record: LLMConfig = replace(MODEL_PRESETS["llama3-8b"], mlp_type="local")
    with pl.use_config(
        {"catalogs": {"model_formats": {"native": {"mlp_matrices": {"local": 4}}}}}
    ):
        first: pl.SemanticInput = decoder_input(record)
        saved: Record = pl.analyze_llm_generation(record, "h100")
    with pl.use_config(
        {"catalogs": {"model_formats": {"native": {"mlp_matrices": {"local": 2}}}}}
    ):
        second: pl.SemanticInput = decoder_input(record)
        assert first.revision != second.revision
        assert pl.analyze_llm_generation(first, "h100") == saved
        assert pl.analyze_llm_generation(record, "h100") == pl.analyze_llm_generation(
            second, "h100"
        )
        assert (
            saved["vram_weights_GB"]
            > pl.analyze_llm_generation(record, "h100")["vram_weights_GB"]
        )
