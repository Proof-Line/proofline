"""Replay algebra and precision on one invocation after deleting its source."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

import proofline as pl
from proofline.cli import main
from proofline.commands.mcp import discover, pareto
from proofline.commands.mcp.registry import dispatch
from proofline.source import compile_files

Record = dict[str, Any]


@pytest.fixture
def network(tmp_path: Path) -> pl.SemanticInput:
    source: Path = tmp_path / "chain.py"
    source.write_text(
        """import torch
from torch import nn

class Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(64, 64))

    def forward(self, x):
        y = x @ self.weight
        z = y @ self.weight
        return torch.softmax(z, dim=-1)
"""
    )
    document: Record = compile_files(source)
    source.unlink()
    return pl.SemanticInput(document, entry="Chain", inputs={"x": {"shape": [12, 64], "dtype": "bf16"}})


@pytest.fixture
def machine() -> pl.ConstraintIR:
    with pl.use_config(
        {
            "catalogs": {
                "devices": {"exported": {"extends": "h100", "name": "Offline GPU", "BW": 1.5e10}},
                "formats": {
                    "bf16": {"aliases": ["kept16"]},
                    "w4a16": {"aliases": ["compact"], "storage_bytes": 0.75},
                },
            }
        }
    ):
        return pl.compile_constraints("exported")


@pytest.mark.parametrize(
    ("command", "action", "options", "extra"),
    [
        ("discover", "egraph", {"region": 1, "dtype": "kept16"}, ["--region", "1", "--dtype", "kept16"]),
        ("discover", "expr", {"region": "softmax"}, ["--region", "softmax"]),
        ("discover", "einsum", {}, []),
        ("discover", "einsum", {"search_frontier": True}, ["--frontier"]),
        ("discover", "semiring", {}, []),
        (
            "discover",
            "monoid",
            {"verify_z3": False, "verify_cpu": False},
            ["--no-z3", "--no-verify-cpu"],
        ),
        ("pareto", "operator", {"region": 1}, ["--region", "1"]),
        ("pareto", "module", {}, []),
    ],
)
def test_paired_search(
    network: pl.SemanticInput,
    machine: pl.ConstraintIR,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    action: str,
    options: Record,
    extra: list[str],
) -> None:
    program: Path = tmp_path / "program.json"
    device: Path = tmp_path / "target.json"
    program.write_text(json.dumps(network.document))
    device.write_text(json.dumps(machine.to_dict()))
    module: bool = action == "module"
    original: list[str] = ["--from", "ir", str(program)] if module else ["--ir", str(program)]
    main(
        [
            command,
            "op" if action == "operator" else action,
            *original,
            "--entry",
            "Chain",
            "--input",
            "x=12,64:bf16",
            "--constraints",
            str(device),
            *extra,
            "--json",
        ]
    )
    cli: Record = json.loads(capsys.readouterr().out)
    args: Record = {
        "action": action,
        "target" if module else "ir": network.document["program"],
        "entry": "Chain",
        "inputs": network.inputs,
        "constraints": machine.to_dict(),
        **options,
    }
    program.unlink()
    device.unlink()
    schema: Record = (discover if command == "discover" else pareto).description()["inputSchema"]
    jsonschema.validate(args, schema)
    wire: Record = dispatch(f"proofline_{command}", args)
    engine: pl.Engine = pl.Engine(machine)
    result: Record = getattr(engine, command)(network, action=action, **options)
    assert cli == json.loads(json.dumps(wire)) == json.loads(json.dumps(result))
    assert cli["device"] == "Offline GPU"
    assert cli["constraint_revision"] == machine.revision()
    assert cli["semantic_revision"] == network.revision
    if action == "egraph":
        assert cli["site_ids"] == [0, 1] and cli["site_id"] == 1
        assert cli["baseline"]["flops"] == 2 * 2 * 12 * 64 * 64
        assert cli["numerical_equivalence_witness"]["verified"]
        assert sum(t["const"] for t in cli["symbols"].values()) == 1
    elif action == "expr":
        assert cli["site_ids"] == [0, 1, 2]
    elif action == "einsum":
        assert cli["equation"] == "mk,kl,ln->mn"
        assert cli["dimensions"] == {"m": 12, "k": 64, "l": 64, "n": 64}
        if options.get("search_frontier"):
            assert cli["binary_frontier"]["paths"][0]["peak_live_intermediate_bytes"] == 12 * 64 * 2
        else:
            assert "binary_frontier" not in cli
    elif action in ("semiring", "monoid"):
        assert cli["dimensions"] == {"num_rows": 12, "hidden_dim": 64}
        assert cli["associative" if action == "semiring" else "exact_monoid_found"]
    elif action == "operator":
        assert cli["spec"]["m"] == 12 and cli["spec"]["n"] == cli["spec"]["k"] == 64
    else:
        assert cli["n_layers"] == 1 and cli["cast_edges"] == 0
        (layer,) = cli["layers"]
        assert layer["site_ids"] == [0, 1] and layer["call_count"] == 2
        assert all(row["measured_e2e_rms_rel_err"] is None for row in cli["uniform_baselines"])


def test_select_invocations_and_reject_conflicting_geometry(network: pl.SemanticInput) -> None:
    with pytest.raises(ValueError, match="Ambiguous"):
        pl.discover_ir(network, "h100", region="matmul")
    with pytest.raises(ValueError, match="Ambiguous"):
        pl.pareto_ir(network, "h100", action="operator", op_family="gemm")
    with pytest.raises(ValueError, match="einsum only"):
        pl.discover_ir(network, "h100", action="egraph", search_frontier=True)
    with pytest.raises(ValueError, match="conflicts"):
        pl.pareto_ir(network, "h100", action="operator", region=0, m=32)
    inner: Record = pl.discover_ir(network, "h100", action="einsum", region=0)
    assert inner["equation"] == "mk,kn->mn"
    larger: pl.SemanticInput = network.bind(inputs={"x": [128, 64]})
    outer: Record = pl.discover_ir(larger, "h100", action="einsum")
    assert outer["dimensions"]["m"] == 128
    assert inner["binding_revision"] != outer["binding_revision"]


def test_decoder_axes_and_dependent_expert_banks(machine: pl.ConstraintIR) -> None:
    with pl.use_config(
        {"catalogs": {"models": {"tiny": {"extends": "qwen3-235b-a22b", "n_layers": 2}}}}
    ):
        model = pl.SemanticInput(pl.compile_serving_ir("tiny"))
    axes: Record = {"batch_size": 2, "prompt_len": 3, "context_len": 67}
    attn: Record = pl.pareto_ir(model, machine, action="operator", region="decoder.attention", **axes)
    assert attn["spec"]["valid_pairs"] == 65 + 66 + 67
    assert attn["spec"]["causal_alignment"] == "bottom_right"
    moe: Record = pl.pareto_ir(model, machine, action="operator", region="decoder.moe", **axes)
    assert moe["op_family"] == "moe"
    assert moe["spec"]["total_tokens"] == 6 and moe["spec"]["top_k_experts"] == 8
    whole: Record = pl.pareto_ir(model, machine, **axes)
    assert any(layer["shape_spec"].get("weight_copies") == 48 for layer in whole["layers"])
    query: Record = pl.discover_ir(model, machine, action="einsum", region="decoder.query", **axes)
    assert query["dimensions"]["b"] == 2 and query["dimensions"]["m"] == 3


def test_masked_attention_projection(tmp_path: Path, machine: pl.ConstraintIR) -> None:
    source: Path = tmp_path / "attention.py"
    source.write_text(
        """import torch
from torch import nn
import torch.nn.functional as F

class Attend(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
"""
    )
    model = pl.SemanticInput(
        compile_files(source),
        entry="Attend",
        inputs={"q": [1, 2, 3, 64], "k": [1, 2, 67, 64], "v": [1, 2, 67, 64]},
    )
    row: Record = pl.pareto_ir(model, machine, action="operator", region=0)
    assert row["spec"]["valid_pairs"] == 1 + 2 + 3
    assert row["spec"]["causal_alignment"] == "top_left"
    assert row["all_recipes"][0]["w_gflop"] == round(4 * 2 * 6 * 64 / 1e9, 6)


def test_detached_contraction_runner_and_online_reduction(
    network: pl.SemanticInput, machine: pl.ConstraintIR, tmp_path: Path
) -> None:
    import runpy

    import torch

    plan: Record = pl.discover_ir(network, machine, action="einsum", emit_code=True)
    file: Path = tmp_path / "contraction.py"
    file.write_text(plan["code"])
    runner = runpy.run_path(str(file))["run_optimal_einsum"]
    x: torch.Tensor = torch.arange(12 * 64, dtype=torch.float64).reshape(12, 64)
    w: torch.Tensor = torch.arange(64**2, dtype=torch.float64).reshape(64, 64) / 4096
    torch.testing.assert_close(runner(x, w, w), x @ w @ w)
    reduction: Record = pl.discover_ir(
        network, machine, action="monoid", verify_z3=False, verify_cpu=True, emit_triton=True
    )
    assert reduction["cpu_parity"]["verified"]
    assert reduction["triton_emit"]["code"]


def test_private_device_and_literal_preset_remain_composable(
    machine: pl.ConstraintIR, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path: Path = tmp_path / "gpu.json"
    path.write_text(json.dumps(machine.to_dict()))
    main(
        ["discover", "egraph", "lora_linear", "--constraints", str(path), "--dtype", "kept16", "--json"]
    )
    result: Record = json.loads(capsys.readouterr().out)
    args: Record = {
        "action": "egraph",
        "preset": "lora_linear",
        "constraints": machine.to_dict(),
        "dtype": "kept16",
    }
    assert dispatch("proofline_discover", args) == result
    assert result["constraint_revision"] == machine.revision()
    assert result["device"] == "Offline GPU"


def test_packed_operands_keep_distinct_widths(
    network: pl.SemanticInput, machine: pl.ConstraintIR
) -> None:
    with pl.use_config({"catalogs": {"formats": {"fp16": {"aliases": ["compact"]}}}}):
        engine: pl.Engine = pl.Engine(machine, dtype="compact")
        report: Record = engine.discover(network, region=1)
        first: Record = engine.discover(network, region=0)
        alias: Record = engine.discover(network, region=1, dtype="w4a16")
    assert report["storage"] == {"weight_bytes": 0.75, "activation_bytes": 2}
    assert report["baseline"]["hbm_bytes"] == 2 * (64 * 64 * 0.75 + 2 * 12 * 64 * 2)
    assert report["stability_scope"] == "activation_arithmetic_only"
    assert report["workload_revision"] == alias["workload_revision"] != first["workload_revision"]

    contraction: Record = engine.discover(network, action="einsum")
    assert [op["element_bytes"] for op in contraction["operands"]] == [2, 0.75, 0.75]
    assert contraction["left_to_right_baseline"]["total_hbm_bytes"] == report["baseline"]["hbm_bytes"]
    assert (
        contraction["hbl_multilevel_bound"]["compulsory_bytes"] == 2 * 64 * 64 * 0.75 + 2 * 12 * 64 * 2
    )
