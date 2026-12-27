"""Serve existing Semantic IR, including programs with no LLM configuration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline import Engine, FitTarget, compile_constraints, prepare_serving_ir
from proofline.host.serving import FitRequest, ServingPlan, fit
from proofline.source import compile_files, from_spec

Record = dict[str, Any]


def _projection(x: list[int | str], w: list[int | str]) -> Record:
    return from_spec(
        {
            "name": "project",
            "inputs": {"x": x},
            "parameters": {"w": w},
            "nodes": [{"op": "matmul", "inputs": ["x", "w"], "name": "y"}],
        }
    )


def test_legacy_records_resume_with_defaults() -> None:
    # Mimic a pre-IR pickle restoring the original positional slot sequence.
    request: FitRequest = FitRequest.__new__(FitRequest)
    request.__setstate__(
        [
            "llama3-8b",
            "h100",
            4096,
            512,
            "w4a16",
            1000,
            50,
            0,
            [],
            None,
            False,
            None,
            None,
            None,
            None,
            None,
        ]
    )
    actual: ServingPlan = fit(request)
    assert actual.slo["colocated_best"]["batch_per_replica"] == 111
    old: ServingPlan = ServingPlan.__new__(ServingPlan)
    old.__setstate__(
        [
            actual.gpu,
            1,
            actual.slo,
            actual.sweep,
            actual.scope,
            None,
            actual.launch,
            None,
        ]
    )
    assert old.peak_tflops == old.bw_gbs == 0
    assert old.cli_payload() == actual.cli_payload()


def test_link_one_graph_across_hardware_and_requests(tmp_path: Path) -> None:
    root: Path = Path(__file__).resolve().parents[2]
    image: Path = tmp_path / "source.json"
    image.write_text(json.dumps(compile_files(root / "examples/source_ir")))
    graph = prepare_serving_ir(image, entry="Projection", inputs={"x": ["B", "T", 16]})
    image.unlink()
    engine: Engine = Engine(compile_constraints("h100"))
    query: Record = {"prompt_len": 128, "gen_len": 0, "quant": "bf16", "num_gpus": 2}
    one: ServingPlan = engine.fit(graph, **query)
    work: Record = one.slo["tensor_work"]
    assert one.slo["semantic_kind"] == "tensor"
    assert work["tensor_flops"] == 128 * 2 * 16 * 256 * 2
    assert work["peak_activations"] == 128 * (16 + 256)
    assert work["parameters"] == work["weight_reads"] == 16 * 256 * 2
    assert one.slo["dp_replicas"] == 2 and one.slo["tp_degree"] == 1
    assert one.slo["vram_weights_GiB"] == 8192 * 2 / 1024**3
    assert "kv_per_seq_MiB" not in one.slo and "max_kv_batch_per_replica" not in one.slo
    assert all("kv_dtype" not in row for row in one.sweep)
    assert not one.launch and one.offload is None
    short: ServingPlan = engine.fit(graph, prefix_cache_hit_rate=0.5, **query)
    assert short.slo["tensor_work"]["tensor_flops"] == work["tensor_flops"] / 2
    assert short.slo["max_batch_per_replica"] >= 2 * one.slo["max_batch_per_replica"]
    other: ServingPlan = Engine(compile_constraints("v100")).fit(graph, **query)
    assert other.slo["tensor_work"] == work
    assert other.slo["constraint_revision"] != one.slo["constraint_revision"]
    assert other.slo["max_batch_per_replica"] < one.slo["max_batch_per_replica"]
    priced: FitTarget = FitTarget(compile_constraints("h100"), 2, 1.4)
    rerun: ServingPlan = Engine(priced).fit(
        graph, gen_len=0, prompt_len=128, quant="bf16"
    )
    assert rerun.slo["fleet_hourly_usd"] == 2.8
    assert rerun.slo["best_requests_per_s"] == one.slo["best_requests_per_s"]


def test_context_growth_and_peak_are_not_a_cached_decoder() -> None:
    image: Record = from_spec(
        {
            "inputs": {
                "q": ["B", 4, "T", 8],
                "k": ["B", 4, "S", 8],
                "v": ["B", 4, "S", 8],
            },
            "nodes": [
                {
                    "op": "scaled_dot_product_attention",
                    "inputs": ["q", "k", "v"],
                    "name": "y",
                }
            ],
        }
    )
    plan: ServingPlan = Engine("h100").fit(
        image, quant="bf16", prompt_len=10, gen_len=7, prefix_cache_hit_rate=0.3
    )
    # A seven-token uncached prompt attends to ten tokens. The final decode
    # requires two 17-row operands and a single query and output.
    assert plan.slo["tensor_work"]["tensor_flops"] == 4 * 4 * 7 * 10 * 8
    assert plan.slo["tensor_work"]["scalar_flops"] == 5 * 4 * 7 * 10
    assert (
        plan.slo["activation_peak_per_request_MiB"]
        == (2 * 17 + 2) * 4 * 8 * 2 / 1024**2
    )


def test_static_and_discrete_batch_domains_preserve_small_prices() -> None:
    cap = compile_constraints("h100")
    engine = Engine(cap)
    graph: Record = _projection([8, 16], [16, 32])
    plan: ServingPlan = engine.fit(
        graph["program"],
        gen_len=0,
        compare=[FitTarget(cap, 1, price) for price in (4.0, 2.0, 0.0)],
    )
    assert plan.slo["max_batch_per_replica"] == 1
    assert plan.slo["best_prefill_ms"] == pytest.approx(0.001)
    assert plan.economics is not None
    assert [row["fleet_hourly_usd"] for row in plan.economics] == [2.0, 4.0, 0.0]
    assert 0 < plan.economics[0]["best_usd_per_1m_input_tokens"] < 1e-4
    batched: ServingPlan = engine.fit(
        _projection(["B", "T", 16], [4, 16, 8]), gen_len=0
    )
    assert [row["batch_per_replica"] for row in batched.slo["batch_sweep"]] == [1, 4]
    with pytest.raises(ValueError, match="project.*--bind H"):
        engine.fit(_projection(["B", "T", "H"], ["H", 32]), gen_len=0)


def test_tied_tensor_state_counts_storage_once_and_reads_twice(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text("""from torch import nn
class Reuse(nn.Module):
    def __init__(self):
        self.f = nn.Linear(512, 512, bias=False)
        self.g = nn.Linear(512, 512, bias=False)
        self.g.weight = self.f.weight

    def forward(self, x):
        return self.g(self.f(x))
""")
    plan: ServingPlan = Engine("h100").fit(
        compile_files(path), inputs={"x": ["B", "T", 512]}, gen_len=0
    )
    work: Record = plan.slo["tensor_work"]
    assert work["parameters"] == 512**2
    assert work["weight_reads"] == 2 * 512**2
