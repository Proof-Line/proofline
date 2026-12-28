"""A compiled decoder preserves model facts under independent query catalogs."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, replace
from typing import Any

import pytest

from proofline import compile_serving_ir, prepare_serving_ir, use_config
from proofline.host.ir import SemanticInput
from proofline.serving.ir import decoder_config
from proofline.serving.models import MODEL_PRESETS, LLMConfig
from proofline.source import from_spec


@pytest.mark.parametrize("name", list(MODEL_PRESETS))
def test_preserve_compact_geometry(name: str) -> None:
    original = MODEL_PRESETS[name]
    image = compile_serving_ir(original)
    assert (
        image["program"]["functions"][0]["attributes"].pop("decoder.mlp_type")
        == original.mlp_type
    )
    # Images written before activation provenance was added have the
    # resolved count, but never specified which activation name produced it.
    model = prepare_serving_ir(json.loads(json.dumps(image))["program"])
    pinned = decoder_config(model)
    assert asdict(pinned) == {
        **asdict(original),
        "mlp_type": f"matrices:{original.mlp_matrix_count}",
    }
    assert (
        model.decoder_fields
        == prepare_serving_ir(compile_serving_ir(pinned)).decoder_fields
    )
    assert SemanticInput(image).decoder() == pinned


def test_rebind_training_and_table_hints() -> None:
    with use_config(
        {"catalogs": {"model_formats": {"native": {"mlp_matrices": {"private": 4}}}}}
    ):
        cfg: LLMConfig = replace(
            MODEL_PRESETS["deepseek-v3"],
            mlp_type="private",
            unquantized_embeddings=True,
            unquantized_lm_head=True,
            base_dtype="fp16",
            vision_flops_per_image=1024.5,
        )
        image = compile_serving_ir(cfg)
    model = prepare_serving_ir(image)
    with use_config(
        {
            "catalogs": {
                "model_formats": {
                    "native": {"mlp_matrices": {"private": 2, "default": 5}}
                }
            }
        }
    ):
        restored: LLMConfig = decoder_config(model)
        assert restored.mlp_matrix_count == 4
        assert restored.unquantized_embeddings and restored.unquantized_lm_head
        assert (
            restored.base_dtype == "fp16" and restored.vision_flops_per_image == 1024.5
        )
        training = replace(restored, prefill_full_logits=True)
        assert training.mlp_matrix_count == 4
        assert (
            compile_serving_ir(training)["program"]["functions"][0]["terms"][4][
                "attributes"
            ]["mlp_matrices"]
            == "4"
        )
    assert pickle.loads(pickle.dumps(restored)).mlp_matrix_count == 4
    assert restored.mlp_matrix_count == 4


def test_require_decoder() -> None:
    image = from_spec(
        {
            "inputs": {"x": ["B", 8]},
            "nodes": [{"op": "relu", "inputs": ["x"], "name": "y"}],
        }
    )
    with pytest.raises(ValueError, match="expected a decoder"):
        decoder_config(prepare_serving_ir(image))


def test_decoder_sites_and_training_shape() -> None:
    cfg = replace(MODEL_PRESETS["llama3-8b"], n_layers=2, tie_word_embeddings=True)
    subject = SemanticInput(compile_serving_ir(cfg))
    rows: list[dict[str, Any]] = subject.sites(
        batch_size=2, prompt_len=7, context_len=13
    )
    sites = {row["receiver"]: row for row in rows}
    sdpa = sites["layers.1.attention.sdpa"]
    assert sdpa["input_shapes"] == [[2, 32, 7, 128], [2, 8, 13, 128], [2, 8, 13, 128]]
    assert sdpa["attributes"]["bottom_right"] == "True"
    assert (
        sites["lm_head"]["inputs"][1]["storage"]
        == sites["embed_tokens"]["inputs"][1]["storage"]
    )
    assert sites["lm_head"]["output_shape"] == [2, cfg.vocab_size]
    training = subject.sites(batch_size=2, prompt_len=7, training=True)
    assert training[-1]["output_shape"] == [2, 7, cfg.vocab_size]
    dag = subject.dag("bf16", batch_size=2, prompt_len=7, training=True)
    assert dag.param_bytes == 2 * (
        2 * (cfg.full_attn_param_count() + 3 * cfg.d_model * cfg.d_ff)
        + cfg.vocab_size * cfg.d_model
    )
    assert dag.output_bytes == 2 * 2 * 7 * cfg.vocab_size
