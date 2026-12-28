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
    inferred: ServingPlan = engine.fit(image, entry="Text", bindings={"depth": depth}, **query)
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
        engine.fit(evaluation, entry="Text", inputs=inputs).slo["semantic_kind"] == "source_decoder"
    )
    dynamic: dict[str, Any] = compile_branch("x.sum() > 0")
    with pytest.raises(ValueError):
        engine.fit(dynamic, entry="Text", inputs=inputs)
    evaluation["program"]["functions"][-1]["attributes"]["trace.scope"] = "prefix"
    with pytest.raises(ValueError, match="partial trace"):
        engine.fit(evaluation, entry="Text", inputs=inputs)


def test_inferred_token_input_replays_training_and_parallel_plans(tmp_path: Path) -> None:
    from proofline import SemanticInput, compile_system
    from proofline.config import settings

    source: Path = tmp_path / "custom.py"
    source.write_text(_SOURCE)
    image: dict[str, Any] = compile_files(source)
    source.unlink()
    model: SemanticInput = SemanticInput(image, entry="Text", bindings={"depth": 3})
    explicit: SemanticInput = model.bind(inputs={"ids": {"shape": ["B", "T"], "dtype": "int64"}})
    engine: Engine = Engine(compile_system("h100"), dtype="bf16")
    train: dict[str, Any] = engine.plan(model, mode="train", batch_size=2)
    assert train["external_input_bytes"] == 2 * settings("serving")["prompt_len"] * 8
    assert train["parameter_elements"] == 32768 * 512 + 3 * (2 * 512 * (512 + 128) + 3 * 512 * 1536)
    for query in (
        {"mode": "train", "batch_size": 2},
        {"mode": "parallel", "phase": "train", "batch_size": 8, "seq_len": 64, "world_size": 4},
        {"mode": "parallel", "phase": "decode", "batch_size": 4, "strategy": {"tp": 2}},
        {"mode": "lora", "base_quant": "w4a16"},
        {"mode": "grpo", "world_size": 2},
    ):
        assert engine.plan(model, **query) == engine.plan(explicit, **query)


def test_linked_source_cached_prompt_advice_and_certificate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("z3")
    from proofline import SemanticInput
    from proofline.cli import main
    from proofline.commands.mcp.registry import dispatch

    source: Path = tmp_path / "custom.py"
    source.write_text(_SOURCE)
    image: dict[str, Any] = compile_files(source)
    source.unlink()
    model: SemanticInput = SemanticInput(image, entry="Text", bindings={"depth": 1})
    engine: Engine = Engine(compile_constraints("h100"), dtype="bf16")
    axes: dict[str, int] = {"batch_size": 2, "prompt_len": 1, "context_len": 4096}
    checked = engine.check(
        model, as_decoder=True, quant="bf16", gen_len=7, advise=True, formal_z3=True, **axes
    )
    path: Path = tmp_path / "source.json"
    path.write_text(json.dumps(image))
    main(
        [
            "check",
            "--from",
            "ir",
            str(path),
            "--entry",
            "Text",
            "--bind",
            "depth=1",
            "--as-decoder",
            "--gpu",
            "h100",
            "--dtype",
            "bf16",
            "--quant",
            "bf16",
            "--batch-size",
            "2",
            "--prompt-len",
            "1",
            "--context-len",
            "4096",
            "--gen-len",
            "7",
            "--json",
        ]
    )
    cli: dict[str, Any] = json.loads(capsys.readouterr().out)
    for key in ("T_e2e_total_ms", "workload_revision", "prefix_cached_tokens", "semantic_kind"):
        assert cli[key] == checked.report[key]
    solved = engine.solve(model, gen_len=7, **axes)
    metrics: dict[str, float] = solved["rows"][0]["metrics"]
    assert checked.report["semantic_kind"] == "source_decoder"
    assert checked.report["workload_revision"] == solved["workload_revision"]
    assert checked.report["T_e2e_total_ms"] == pytest.approx(metrics["latency_s"] * 1e3)
    assert checked.report["kv_bytes_per_sequence"] == 2 * 2 * 64 * 2 * (4096 + 7)
    assert checked.certificate and checked.certificate["proven"]
    assert checked.advice
    another = dispatch(
        "proofline_advise",
        {
            **axes,
            "target": image,
            "entry": "Text",
            "bindings": {"depth": 1},
            "gpu": "h100",
            "as_decoder": True,
            "dtype": "bf16",
            "gen_len": 11,
        },
    )
    for scope in (checked.certificate, checked.advice, another):
        assert scope["workload_revision"] == model.workload_revision(**axes)
        assert scope["graph_scope"] == {"phase": "prompt_forward", "dtype": "bf16", **axes}
        assert scope["workload_revision"] != checked.report["workload_revision"]
