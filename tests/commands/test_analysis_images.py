"""One saved workload through graph checks, advice, proof and comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.config import use_config
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.host.analysis import check_model, diff_models
from proofline.host.ir import SemanticInput
from proofline.mcp_server import handle_mcp_message
from proofline.serving.ir import compile_serving_ir
from proofline.serving.models import LLMConfig
from proofline.source import from_spec

Record = dict[str, Any]


def _call(name: str, args: Record) -> Record:
    response: Record | None = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }
    )
    assert response and response["id"] == 13
    result: Record = response["result"]
    text: str = result["content"][0]["text"]
    assert not result["isError"], text
    return json.loads(text)


def _write(tmp_path: Path, name: str, data: Record) -> str:
    path: Path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data))
    return str(path)


@pytest.fixture
def machine() -> ConstraintIR:
    return compile_constraints(
        "h100",
        config={
            "catalogs": {
                "devices": {"h100": {"BW": 4e11}},
                "formats": {
                    "w4a16": {"aliases": ["compact"], "storage_bytes": 0.75},
                    "fp8": {"aliases": ["cache"]},
                },
            }
        },
    )


def test_graph_advice_and_certificate_price_same_bound_invocation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    machine: ConstraintIR,
) -> None:
    pytest.importorskip("z3")
    image: Record = from_spec(
        {
            "name": "project",
            "inputs": {"x": {"shape": ["rows", 512], "dtype": "bf16"}},
            "parameters": {"w": {"shape": [512, 512], "dtype": "bf16"}},
            "nodes": [
                {"name": "p", "op": "matmul", "inputs": ["x", "w"]},
                {"name": "y", "op": "relu", "inputs": ["p"]},
            ],
            "outputs": ["y"],
        }
    )
    subject: SemanticInput = SemanticInput(image, bindings={"rows": 32})
    main(
        [
            "check",
            "--from",
            "ir",
            _write(tmp_path, "program", image),
            "--constraints",
            _write(tmp_path, "target", machine.to_dict()),
            "--bind",
            "rows=32",
            "--dtype",
            "compact",
            "--stages",
            "--advise",
            "--backward",
            "--formal-z3",
            "--json",
        ]
    )
    report: Record = json.loads(capsys.readouterr().out)
    args: Record = {
        "target": image["program"],
        "bindings": {"rows": 32},
        "constraints": machine.to_dict(),
        "dtype": "compact",
    }
    wire: Record = _call(
        "proofline_check",
        {**args, "advise": True, "backward": True, "stages": True, "formal_z3": True},
    )
    advice: Record = _call("proofline_advise", {**args, "include_backward": True})
    for result in (report, wire, advice, report["z3_certificate"], wire["z3_certificate"]):
        for key, value in subject.identity(machine).items():
            assert result[key] == value
    for result in (report, wire):
        assert result["ok"] and result["z3_certificate"]["proven"]
        assert result["backward_summary"]["n_bwd_kernels"] > 0
        assert result["prescriptions"] == advice["prescriptions"]
        assert result["backward_summary"] == advice["backward_summary"]
        assert result["z3_certificate"]["Q_min_io_MB"] == pytest.approx(
            (2 * 32 * 512 * 2 + 512**2 * 0.75) / 1e6
        )
        assert result["Q_min_io_MB"] == pytest.approx(result["z3_certificate"]["Q_min_io_MB"])
    assert report["stages"] == wire["stages"]


def _decoder(layers: int) -> Record:
    return compile_serving_ir(
        LLMConfig(
            name=f"mini-{layers}",
            n_layers=layers,
            d_model=256,
            d_head=64,
            n_q_heads=4,
            n_kv_heads=2,
            d_ff=1024,
            vocab_size=4096,
        )
    )


def test_decoder_generation_and_prompt_proof_have_distinct_scopes(
    machine: ConstraintIR,
) -> None:
    pytest.importorskip("z3")
    image: Record = _decoder(1)
    args: Record = {
        "prompt_len": 16,
        "gen_len": 8,
        "batch_size": 2,
        "quant": "compact",
        "dtype": "bf16",
        "kv_dtype": "cache",
        "lm_head_dtype": "fp32",
        "embed_dtype": "bf16",
    }
    checked: Record = check_model(image, machine, formal_z3=True, advise=True, **args).payload()
    prompt: Record = _call(
        "proofline_advise", {"target": image, "constraints": machine.to_dict(), **args}
    )
    assert checked["z3_certificate"]["proven"]
    assert (
        prompt["graph_scope"]
        == checked["graph_scope"]
        == checked["z3_certificate"]["graph_scope"]
        == {
            "phase": "prompt_forward",
            "dtype": "bf16",
            "batch_size": 2,
            "prompt_len": 16,
        }
    )
    assert checked["T_decode_total_ms"] > 0
    assert checked["weight_bytes_per_elem"] == 0.75
    assert checked["lm_head_bytes"] == 4096 * 256 * 4
    assert checked["embed_bytes"] == 4096 * 256 * 2
    assert checked["kv_bytes_per_sequence"] == 24 * 2 * 2 * 64


def test_counterfactual_resolves_each_alias_in_its_own_target(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    machine: ConstraintIR,
) -> None:
    a: Record = _decoder(2)
    b: Record = _decoder(3)
    machine_path: str = _write(tmp_path, "gpu", machine.to_dict())
    a_path: str = _write(tmp_path, "a", a)
    b_path: str = _write(tmp_path, "b", b)
    options: Record = {
        "prompt_len": 32,
        "context_len": 8192,
        "gen_len": 64,
        "quant": "compact",
        "kv_dtype": "cache",
        "lm_head_dtype": "fp16",
        "embed_dtype": "fp32",
    }
    flags: list[str] = [
        item
        for key, value in options.items()
        for item in (f"--{key.replace('_', '-')}", str(value))
    ]
    with use_config(
        {"catalogs": {"formats": {"bf16": {"aliases": ["compact", "cache", "bfloat16"]}}}}
    ):
        main(["check", "--from", "ir", a_path, "--constraints", machine_path, *flags, "--json"])
        first: Record = json.loads(capsys.readouterr().out)
        assert first == _call(
            "proofline_check", {"target": a, "constraints": machine.to_dict(), **options}
        )
        main(
            [
                "diff",
                "--from",
                "ir",
                a_path,
                b_path,
                "--constraints-a",
                machine_path,
                "--gpu-b",
                "h100",
                "--counterfactual",
                *flags,
                "--json",
            ]
        )
        report: Record = json.loads(capsys.readouterr().out)
        mcp: Record = _call(
            "proofline_diff",
            {
                "target_a": a,
                "target_b": b,
                "constraints_a": machine.to_dict(),
                "gpu_b": "h100",
                "counterfactual": True,
                **options,
            },
        )
        result: Record = diff_models(
            a, b, machine, target_b="h100", counterfactual=True, **options
        ).report
        assert result == report == {k: v for k, v in mcp.items() if k != "markdown"}
        expected: list[Record] = [
            check_model(image, target, **options).payload()
            for target in (machine, "h100")
            for image in (a, b)
        ]
    assert [row["weight_bytes_per_elem"] for row in expected] == [0.75, 0.75, 2, 2]
    assert [row["kv_bytes_per_elem"] for row in expected] == [1, 1, 2, 2]
    assert report["constraint_revision_a"] != report["constraint_revision_b"]
    assert report["binding_revision_a"] == first["binding_revision"]
    attribution: Record = report["counterfactual"]
    assert attribution["status"] == "complete"
    assert attribution["metric"] == "TPOT_mean_ms"
    for tag, row in zip(("t00", "t10", "t01", "t11"), expected, strict=True):
        assert attribution[tag] == row["TPOT_mean_ms"]
    assert attribution["model"] + attribution["hardware"] + attribution[
        "interaction"
    ] == pytest.approx(expected[-1]["TPOT_mean_ms"] - expected[0]["TPOT_mean_ms"])


def test_live_counterfactual_executes_each_unique_input_once(tmp_path: Path) -> None:
    marker: Path = tmp_path / "executions"
    source: Path = tmp_path / "mutable.py"
    source.write_text(
        "from pathlib import Path\n"
        "from torch import nn\n"
        "class Block(nn.Linear):\n"
        "    def forward(self, x):\n"
        f"        with Path({str(marker)!r}).open('a') as f:\n"
        "            f.write('x')\n"
        "        return super().forward(x)\n"
    )
    selector: str = f"{source}:Block(128,128,bias=False)"
    result: Record = diff_models(
        selector, selector, "v100", target_b="h100", input_spec="256,128", counterfactual=True
    ).report
    assert marker.read_text() == "x"
    assert result["semantic_revision_a"] == result["semantic_revision_b"]
    effects: Record = result["counterfactual"]
    assert effects["status"] == "complete"
    assert effects["model"] == effects["interaction"] == 0
    assert effects["total"] == effects["hardware"]
    work: Record = next(row for row in effects["metrics"] if row["key"] == "W_GFLOP")
    assert work["t00"] == work["t11"] == pytest.approx(2 * 256 * 128**2 / 1e9)


def test_passthrough_certificate_is_strict_json(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("z3")
    main(["check", "torch.nn:Identity", "--input", "2,3", "--formal-z3", "--json"])
    report: Record = json.loads(capsys.readouterr().out)
    wire: Record = _call(
        "proofline_check", {"target": "torch.nn:Identity", "input_spec": "2,3", "formal_z3": True}
    )
    for result in (report, wire):
        certificate: Record = result["z3_certificate"]
        assert certificate["proven"] and certificate["T_abs_floor_us"] == 0
        assert certificate["max_throughput_hz"] is None
        assert certificate["throughput_status"] == "unbounded"


def test_hardware_diff_of_passthrough_path() -> None:
    report: Record = diff_models(
        "torch.nn:Identity",
        "torch.nn:Identity",
        "h100",
        target_b="v100",
        input_spec="2,3",
        counterfactual=True,
    ).report
    attribution: Record = report["counterfactual"]
    assert attribution["status"] == "complete"
    assert attribution["total"] == attribution["t00"] == attribution["t11"] == 0


@pytest.mark.parametrize("generated", [0, 7])
def test_one_new_token_and_long_cached_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], machine: ConstraintIR, generated: int
) -> None:
    from proofline import Engine

    engine: Engine = Engine(machine)
    image: Record = _decoder(2)
    query: Record = {
        "prompt_len": 1,
        "context_len": 4096,
        "gen_len": generated,
        "batch_size": 2,
        "kv_dtype": "cache",
        "lm_head_dtype": "fp16",
        "embed_dtype": "fp32",
    }
    cli: list[str] = [
        "check",
        "--from",
        "ir",
        _write(tmp_path, "program", image),
        "--constraints",
        _write(tmp_path, "gpu", machine.to_dict()),
        "--quant",
        "compact",
        "--prompt-len",
        "1",
        "--context-len",
        "4096",
        "--gen-len",
        str(generated),
        "--batch-size",
        "2",
        "--kv-dtype",
        "cache",
        "--lm-head-dtype",
        "fp16",
        "--embed-dtype",
        "fp32",
    ]
    main([*cli, "--json"])
    row: Record = json.loads(capsys.readouterr().out)
    assert row == engine.check(image, quant="compact", **query).payload()
    assert row == _call(
        "proofline_check",
        {"target": image["program"], "constraints": machine.to_dict(), "quant": "compact", **query},
    )
    solved: Record = engine.solve(image, dtype="compact", **query)
    metrics: Record = solved["rows"][0]["metrics"]
    assert row["workload_revision"] == solved["workload_revision"]
    assert row["prompt_len"] == 1
    assert row["context_len"] == 4096
    assert row["prefix_cached_tokens"] == 4095
    assert row["prefix_cache_hit_rate"] == 4095 / 4096
    assert row["kv_bytes_per_sequence"] == (4096 + generated) * 2 * 2 * 2 * 64
    assert row["kv_bytes_per_sequence"] * 2 == metrics["ir_cache_bytes"]
    assert row["Q_prefill_MB"] + row["Q_decode_total_MB"] == pytest.approx(
        metrics["ir_traffic_bytes"] / 1e6
    )
    assert row["T_prefill_us"] == pytest.approx(metrics["duration_ir_prefill"] * 1e6)
    assert row["T_decode_total_ms"] == pytest.approx(metrics.get("duration_ir_decode", 0) * 1e3)
    assert row["T_e2e_total_ms"] == pytest.approx(metrics["latency_s"] * 1e3)
    if not generated:
        assert row["input_tokens_per_sec"] == pytest.approx(2e6 / row["T_prefill_us"])
        main(cli)
        assert "T=1, S=4096, cached=4095" in capsys.readouterr().out
    with pytest.raises(ValueError, match="context_len"):
        engine.check(image, prompt_len=32, context_len=31)


def test_explicit_context_and_legacy_prefix_policy() -> None:
    from proofline.serving.generation import (
        analyze_llm_generation,
        llm_quantization_sweep,
        serving_policy,
    )

    cfg: LLMConfig = LLMConfig(
        name="gqa",
        n_layers=2,
        d_model=256,
        d_head=64,
        n_q_heads=4,
        n_kv_heads=2,
        d_ff=1024,
        vocab_size=4096,
    )
    query: Record = {"gpu": "h100", "quant": "bf16", "gen_len": 3}
    legacy: Record = analyze_llm_generation(
        cfg, prompt_len=4096, prefix_cache_hit_rate=1.0, **query
    )
    direct: Record = analyze_llm_generation(cfg, prompt_len=1, context_len=4096, **query)
    (sweep,) = llm_quantization_sweep(
        cfg, gpu="h100", formats=["bf16"], prompt_len=1, context_len=4096, gen_len=3
    )
    assert legacy["prefix_cache_hit_rate"] == serving_policy().prefix_hit_cap
    assert legacy["W_prefill_GFLOP"] > direct["W_prefill_GFLOP"]
    assert sweep["T_e2e_total_ms"] == direct["T_e2e_total_ms"]
    assert legacy["T_decode_total_ms"] == direct["T_decode_total_ms"]
    assert legacy["kv_bytes_per_sequence"] == direct["kv_bytes_per_sequence"]
