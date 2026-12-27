"""The CLI and MCP must reach the same native study using only two saved images."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.hardware.constraints import compile_constraints


def test_fit_images_cli_and_inline_mcp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model: Path = tmp_path / "model.json"
    device: Path = tmp_path / "machine.json"
    html: Path = tmp_path / "cost.html"
    reference: str = "local weights/decoder"
    main(["source", "compile", "--from", "llm", "llama3-8b", "-o", str(model)])
    main(["constraints", "--gpu", "h100", "-o", str(device)])
    main(
        [
            "fit",
            "--from",
            "ir",
            str(model),
            "--constraints",
            str(device),
            "--num-gpus",
            "2",
            "--hourly-usd",
            "2.8",
            "--model-ref",
            reference,
            "--compare-gpus",
            "h200",
            "--compare-constraints",
            f"4x{device}=3.5",
            "--compare-constraints",
            str(device),
            "--html",
            str(html),
            "--json",
        ]
    )
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["fleet_hourly_usd"] == 5.6
    assert report["num_gpus"] == 2 and report["sweep_scope"] == "multi_gpu_cluster"
    assert shlex.split(report["launch_configs"]["vllm"])[2] == reference
    assert report["economics"][-1]["fleet_hourly_usd"] == 0
    assert any(row["fleet_hourly_usd"] == 14 for row in report["economics"])
    page: str = html.read_text()
    assert "H100" in page and "throughput by batch per replica" in page
    assert "best_usd_per_1m_output_tokens" in page and "<td>unknown</td>" in page
    assert "Serving economics" in page and "Precision sweep" in page
    image: dict[str, Any] = json.loads(device.read_text())
    payload: dict[str, Any] = {
        "target": json.loads(model.read_text()),
        "constraints": image,
        "num_gpus": 2,
        "hourly_usd": 2.8,
        "model_ref": reference,
        "compare_gpus": [
            "h200",
            {"constraints": image, "num_gpus": 4, "hourly_usd": 3.5},
            {"constraints": image},
        ],
    }
    device.unlink()
    model.unlink()
    wire: dict[str, Any] = dispatch("proofline_fit", payload)
    assert wire["launch_configs"] == report["launch_configs"]
    assert wire["quant_sweep"] == report["sweep"]
    assert wire["economics_comparison"] == report["economics"]
    assert wire["slo"]["batch_sweep"] == report["batch_sweep"]


def test_fit_source_invocation_without_checkout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model: Path = tmp_path / "program.json"
    source: Path = tmp_path / "module.py"
    source.write_text(
        "from torch import nn\n"
        "class Projection(nn.Module):\n"
        "    def forward(self, x, w):\n"
        "        return x @ w\n"
    )
    main(["source", "compile", str(source), "-o", str(model)])
    source.unlink()
    args: list[str] = [
        "fit",
        "--from",
        "ir",
        str(model),
        "--gpu",
        "h100",
        "--entry",
        "Projection",
        "--input",
        "x=T,H:bf16",
        "--input",
        "w=H,16:bf16",
        "--bind",
        "H=32",
        "--gen-len",
        "0",
        "--prompt-len",
        "128",
    ]
    main(args)
    text: str = capsys.readouterr().out
    assert "Graph throughput=" in text and "Peak activations/request" in text
    assert "vLLM" not in text and "KV/seq" not in text
    main([*args, "--json"])
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["semantic_kind"] == "tensor" and report["best_requests_per_s"] > 0
    assert report["best_prefill_ms"] > 0 and "Prefill=0.000 ms" not in text
    assert report["launch_configs"] == {}
    wire: dict[str, Any] = dispatch(
        "proofline_fit",
        {
            "target": json.loads(model.read_text())["program"],
            "gpu": "h100",
            "entry": "Projection",
            "inputs": {
                "x": {"shape": ["T", "H"], "dtype": "bf16"},
                "w": {"shape": ["H", 16], "dtype": "bf16"},
            },
            "bindings": {"H": 32},
            "gen_len": 0,
            "prompt_len": 128,
        },
    )
    assert wire["slo"]["tensor_work"] == report["tensor_work"]


def test_exclusive_targets_and_invalid_prices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    device: Path = tmp_path / "gpu.json"
    image: dict[str, Any] = compile_constraints("h100").to_dict()
    device.write_text(json.dumps(image))
    with pytest.raises(SystemExit):
        main(["fit", "llama3-8b", "--gpu", "h100", "--constraints", str(device)])
    assert "--constraints" in capsys.readouterr().err
    with pytest.raises(ValueError, match="hourly_usd"):
        dispatch(
            "proofline_fit",
            {
                "target": "llama3-8b",
                "compare_gpus": [{"constraints": image, "hourly_usd": -1}],
            },
        )


def test_fit_rejects_broken_operand_and_recovers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["source", "compile", "--from", "llm", "llama3-8b", "--json"])
    image: dict[str, Any] = json.loads(capsys.readouterr().out)
    path: Path = tmp_path / "edited.json"
    term: dict[str, Any] = image["program"]["functions"][0]["terms"][1]
    inputs: list[int] = term["inputs"]
    term["inputs"] = [999]
    path.write_text(json.dumps(image))
    with pytest.raises(SystemExit):
        main(["fit", "--from", "ir", str(path), "--gpu", "h100"])
    assert "unknown operand %999" in capsys.readouterr().err
    term["inputs"] = inputs
    path.write_text(json.dumps(image))
    html: Path = tmp_path / "frontier.html"
    main(
        [
            "fit",
            "--from",
            "ir",
            str(path),
            "--gpu",
            "h100",
            "--tpot-slo-ms",
            "10",
            "--html",
            str(html),
        ]
    )
    page: str = html.read_text()
    assert "Selected batch / replica" in page and 'class="kpi-v">50<' in page
    assert "Max batch / replica" in page and "<dd>111</dd>" in page
    assert "9.879 ms / 10 ms budget" in page and "576 MiB" in page
    assert '<svg id="roofline"' not in page
    text: str = capsys.readouterr().out
    assert "Batch/replica=50" in text and "TPOT=9.879 ms" in text


def test_fit_identity_reports_memory_without_timing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from proofline.source import from_spec

    image: Path = tmp_path / "identity.json"
    image.write_text(
        json.dumps(
            from_spec({"inputs": {"x": [32, 64]}, "nodes": [], "outputs": ["x"]})
        )
    )
    report: Path = tmp_path / "identity.html"
    main(
        [
            "fit",
            "--from",
            "ir",
            str(image),
            "--gpu",
            "h100",
            "--gen-len",
            "0",
            "--html",
            str(report),
        ]
    )
    assert "no device work" in capsys.readouterr().out
    page: str = report.read_text()
    assert "Metadata-only graph" in page and "Peak activations / request" in page
    assert "SLO missed" not in page and "Graph requests/s" not in page


def test_exact_cached_prefix_in_a_priced_study(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import jsonschema

    import proofline as pl
    from proofline.commands.mcp.fit import description

    decoder = pl.compile_serving_ir("llama3-8b")
    machine = pl.compile_constraints("h100")
    model_path: Path = tmp_path / "model.json"
    device_path: Path = tmp_path / "device.json"
    model_path.write_text(json.dumps(decoder))
    device_path.write_text(json.dumps(machine.to_dict()))
    query: dict[str, int] = {"prompt_len": 1, "context_len": 4096, "gen_len": 7}
    args: dict[str, Any] = {
        "target": decoder,
        "constraints": machine.to_dict(),
        "quant": "w4a16",
        **query,
    }
    schema = description()["inputSchema"]
    jsonschema.validate(args, schema)
    with pl.use_config({"defaults": {"fit": {"prefix_hit": 0.5}}}):
        engine: pl.Engine = pl.Engine(machine)
        plan = engine.fit(decoder, quant="w4a16", **query)
        main(
            [
                "fit",
                "--from",
                "ir",
                str(model_path),
                "--constraints",
                str(device_path),
                "--quant",
                "w4a16",
                "--prompt-len",
                "1",
                "--context-len",
                "4096",
                "--gen-len",
                "7",
                "--json",
            ]
        )
        assert json.loads(capsys.readouterr().out) == plan.cli_payload()
        assert dispatch("proofline_fit", args) == plan.mcp_payload()
    checked = engine.check(decoder, quant="w4a16", **query).payload()
    solved = engine.solve(decoder, dtype="w4a16", **query)
    assert plan.slo["prefix_cached_tokens"] == 4095
    assert plan.slo["prefix_cache_hit_rate"] == 4095 / 4096
    assert (
        plan.slo["workload_revision"]
        == checked["workload_revision"]
        == solved["workload_revision"]
    )
    assert plan.slo["batch_sweep"][0]["TTFT_ms"] == pytest.approx(
        checked["TTFT_ms"], abs=0.005
    )
    assert plan.slo["kv_per_seq_MiB"] * 2**20 == checked["kv_bytes_per_sequence"]
    conflict = {**args, "prefix_cache_hit_rate": 0.0}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(conflict, schema)
    with pytest.raises(ValueError, match="context_len or prefix_cache_hit_rate"):
        dispatch("proofline_fit", conflict)
    with pytest.raises(ValueError, match="includes all new"):
        engine.fit(decoder, prompt_len=4, context_len=3)


@pytest.mark.parametrize(("tokens", "context"), [(7, 3), (3, 73)])
def test_tensor_query_and_context_lengths_are_independent(
    tokens: int, context: int
) -> None:
    import proofline as pl
    from proofline.source import from_spec

    subject = pl.SemanticInput(
        from_spec(
            {
                "name": "scores",
                "inputs": {"query": ["B", "T", 16], "keys": ["B", 16, "S"]},
                "nodes": [
                    {"op": "matmul", "inputs": ["query", "keys"], "name": "scores"}
                ],
            }
        )
    )
    engine = pl.Engine("h100", "bf16")
    query = {"prompt_len": tokens, "context_len": context}
    plan = engine.fit(subject, quant="bf16", gen_len=0, **query).slo
    solved = engine.solve(subject, **query)
    assert plan["tensor_work"]["tensor_flops"] == 2 * tokens * 16 * context
    assert plan["workload_revision"] == solved["workload_revision"]
