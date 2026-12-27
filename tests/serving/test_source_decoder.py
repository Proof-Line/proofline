"""Shape inference from an ordinary checkout, after deleting the checkout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline import Engine, compile_constraints
from proofline.host.serving import ServingPlan
from proofline.source import compile_files

_SOURCE: str = """from torch import nn
from torch.nn import functional as F

class Cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(512, 512, bias=False)
        self.b = nn.Linear(512, 128, bias=False)
        self.c = nn.Linear(512, 128, bias=False)
        self.d = nn.Linear(512, 512, bias=False)
        self.e = nn.Linear(512, 1536, bias=False)
        self.f = nn.Linear(512, 1536, bias=False)
        self.g = nn.Linear(1536, 512, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        q = self.a(x).view(batch, length, 8, 64).transpose(1, 2)
        k = self.b(x).view(batch, length, 2, 64).transpose(1, 2)
        v = self.c(x).view(batch, length, 2, 64).transpose(1, 2)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        y = x + self.d(h.transpose(1, 2).reshape(batch, length, width))
        return y + self.g(F.silu(self.e(y)) * self.f(y))


class Text(nn.Module):
    def __init__(self, depth=3):
        super().__init__()
        self.first = nn.Embedding(32768, 512)
        self.body = nn.ModuleList(Cell() for _ in range(depth))
        self.last = nn.Linear(512, 32768, bias=False)
        self.last.weight = self.first.weight

    def forward(self, ids):
        hidden = self.first(ids)
        for block in self.body:
            hidden = block(hidden)
        return self.last(hidden[:, -1:, :])
"""


@pytest.mark.parametrize("depth", [3, 5])
def test_linked_source_prices_the_same_decoder(tmp_path: Path, depth: int) -> None:
    source: Path = tmp_path / "custom.py"
    source.write_text(_SOURCE)
    image: dict[str, Any] = json.loads(json.dumps(compile_files(source)))
    source.unlink()
    engine: Engine = Engine(compile_constraints("h100"))
    query: dict[str, Any] = {
        "prompt_len": 1536,
        "gen_len": 512,
        "quant": "bf16",
        "hourly_usd": 2.8,
    }
    linked: ServingPlan = engine.fit(
        image,
        entry="Text",
        inputs={"ids": {"shape": ["B", "T"], "dtype": "int64"}},
        bindings={"depth": depth},
        **query,
    )
    assert linked.slo["semantic_kind"] == "source_decoder"
    geometry: dict[str, Any] = linked.slo["geometry"]
    assert geometry["n_layers"] == depth
    assert geometry["n_q_heads"] == 8
    assert geometry["n_kv_heads"] == 2
    assert geometry["d_head"] == 64
    assert geometry["mlp_matrices"] == 3
    assert geometry["d_ff"] == 1536
    assert geometry["tie_word_embeddings"]
    assert not geometry["prefill_full_logits"]
    # Per layer: 2048 positions × K and V × 128 lanes × 2 bytes.
    assert linked.slo["kv_per_seq_MiB"] == depth
    reference: ServingPlan = engine.fit(
        f"n_layers={depth},d_model=512,n_q_heads=8,n_kv_heads=2,d_head=64,"
        "d_ff=1536,mlp_type=swiglu,vocab_size=32768,tie_word_embeddings=true",
        **query,
    )
    assert linked.slo["batch_sweep"] == reference.slo["batch_sweep"]
    assert linked.slo["colocated_best"] == reference.slo["colocated_best"]
    assert linked.sweep == reference.sweep
    inferred: ServingPlan = engine.fit(
        image, entry="Text", bindings={"depth": depth}, **query
    )
    assert inferred.slo == linked.slo


def test_decoder_projection_requires_a_complete_execution(tmp_path: Path) -> None:
    source: Path = tmp_path / "conditional.py"
    engine: Engine = Engine("h100")
    inputs: dict[str, Any] = {"ids": {"shape": ["B", "T"], "dtype": "int64"}}

    def compile_branch(condition: str) -> dict[str, Any]:
        source.write_text(
            _SOURCE.replace(
                "        h = F.scaled",
                f"        if {condition}:\n            return x\n        h = F.scaled",
            )
        )
        return compile_files(source)

    evaluation: dict[str, Any] = compile_branch("self.training")
    assert (
        engine.fit(evaluation, entry="Text", inputs=inputs).slo["semantic_kind"]
        == "source_decoder"
    )
    dynamic: dict[str, Any] = compile_branch("x.sum() > 0")
    with pytest.raises(ValueError):
        engine.fit(dynamic, entry="Text", inputs=inputs)
    evaluation["program"]["functions"][-1]["attributes"]["trace.scope"] = "prefix"
    with pytest.raises(ValueError, match="partial trace"):
        engine.fit(evaluation, entry="Text", inputs=inputs)
