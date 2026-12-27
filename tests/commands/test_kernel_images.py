"""One saved invocation through scheduling, dispatch, refinement and emission."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from proofline import (
    ConstraintIR,
    Engine,
    SemanticInput,
    compile_constraints,
    compile_serving_ir,
)
from proofline.cli import main
from proofline.commands.mcp import forge, schedule
from proofline.commands.mcp.registry import dispatch
from proofline.host.kernels import forge_ir, schedule_ir
from proofline.source import compile_files

Record = dict[str, Any]


@pytest.fixture
def projection(tmp_path: Path) -> Record:
    path: Path = tmp_path / "twice.py"
    path.write_text(
        """import torch
from torch import nn

class Twice(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(64, 64))

    def forward(self, x):
        y = x @ self.weight
        return y @ self.weight
"""
    )
    image: Record = compile_files(path)
    path.unlink()
    return image


@pytest.mark.parametrize(
    "operation", ["schedule", "scaffold", "launch", "iterate", "fx_codegen"]
)
def test_detached_kernel_queries(
    operation: str,
    projection: Record,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cap: ConstraintIR = compile_constraints(
        "h100",
        config={"catalogs": {"devices": {"h100": {"name": "Worker", "BW": 8e11}}}},
    )
    machine: Path = tmp_path / "gpu.json"
    machine.write_text(json.dumps(cap.to_dict()))
    source: Path = tmp_path / "model.json"
    source.write_text(json.dumps(projection))
    query: Record = {
        "entry": "Twice",
        "inputs": {"x": {"shape": ["B", 64], "dtype": "fp16"}},
        "batch_size": 37,
        "constraints": cap.to_dict(),
    }
    options: list[str] = [
        "--entry",
        "Twice",
        "--input",
        "x=B,64:fp16",
        "--batch-size",
        "37",
        "--constraints",
        str(machine),
        "--json",
    ]
    command: str = "schedule" if operation == "schedule" else "forge"
    if command == "forge":
        query["action"] = operation
    code: Path = tmp_path / "generated.py"
    if operation == "fx_codegen":
        query["target"] = projection["program"]
        argv = ["forge", "fx-codegen", "--from", "ir", str(source), "--out", str(code)]
    else:
        query["ir"] = projection["program"]
        argv = [command]
        if command == "forge":
            argv += [operation]
        if operation in ("schedule", "scaffold"):
            argv += ["gemm", "--region", "1"]
            query.update(family="gemm", region=1)
        if operation == "scaffold":
            argv += ["--out", str(code)]
        if operation == "iterate":
            argv += ["--measured-us", "54.7"]
            query["measured_us"] = 54.7
        argv += ["--ir", str(source)]
    main([*argv, *options])
    cli: Record = json.loads(capsys.readouterr().out)
    source.unlink()
    machine.unlink()
    schema: Record = (schedule if command == "schedule" else forge).description()[
        "inputSchema"
    ]
    jsonschema.validate(query, schema)
    wire: Record = dispatch(f"proofline_{command}", query)
    assert cli == json.loads(json.dumps(wire))
    assert cli["device"] == "Worker"
    assert cli["constraint_revision"] == cap.revision()
    assert cli["semantic_revision"] == SemanticInput(projection).revision
    assert cli["workload_revision"]
    if operation in ("schedule", "scaffold"):
        assert cli["region"]["dimensions"] == {"m": 37, "n": 64, "k": 64, "batch": 1}
        assert cli["region"]["id"] == 1
        assert cli["n_feasible"] > 0
    if operation == "scaffold":
        assert code.read_text() == cli["code"]
    if operation == "fx_codegen":
        assert code.read_text() == cli["combined_code"]
        assert cli["cpu_semantic_parity"]["verified"]
    if operation in ("launch", "iterate"):
        assert cli["semantic_chain"]["timing_source"] == "site_rooflines"
        assert cli["semantic_chain"]["visits"] == 2
        assert cli["semantic_chain"]["traffic_bytes"] == 2 * (2 * 37 * 64 + 64 * 64) * 2
        if operation == "iterate":
            assert cli["measured_us"] == 54.7


def test_shape_assertions_and_rebinding(projection: Record) -> None:
    subject: SemanticInput = SemanticInput(
        projection, entry="Twice", inputs={"x": [7, 64]}
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        schedule_ir(subject, "h100", "gemm")
    first: Record = schedule_ir(subject, "h100", "gemm", region=0, m=7, dtype="bf16")
    with pytest.raises(ValueError, match="conflicts with semantic"):
        dispatch(
            "proofline_schedule",
            {
                "ir": projection,
                "entry": "Twice",
                "inputs": {"x": [7, 64]},
                "region": 0,
                "family": "gemm",
                "m": 1,
            },
        )
    candidate: Record = forge_ir(
        subject, "h100", "scaffold", region=first["region"]["name"], dtype="bf16"
    )
    assert candidate["workload_revision"] == first["workload_revision"]
    rebound: Record = schedule_ir(
        subject.bind(inputs={"x": [9, 64]}), "h100", "gemm", region=0
    )
    assert rebound["semantic_revision"] == first["semantic_revision"]
    assert rebound["workload_revision"] != first["workload_revision"]


def test_decoder_attention_and_pytorch_sdpa_use_distinct_origins(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "attention.py"
    source.write_text(
        """import torch.nn.functional as F
import torch.nn as nn
class Attend(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
"""
    )
    subject: SemanticInput = SemanticInput(
        compile_files(source),
        entry="Attend",
        inputs={"q": [2, 8, 3, 128], "k": [2, 8, 97, 128], "v": [2, 8, 97, 128]},
    )
    source.unlink()
    prompt: Record = schedule_ir(subject, "h100", "attention")
    assert prompt["region"]["dimensions"]["causal_alignment"] == "top_left"
    assert prompt["work_summary"]["active_qk_pairs_per_head"] == 1 + 2 + 3
    assert prompt["problem"]["kv_len"] == 97
    assert subject.sites()[0]["tensor_flops"] == 2 * 8 * 6 * (2 * 128 + 2 * 128)
    decode: Record = dispatch(
        "proofline_schedule",
        {
            "ir": compile_serving_ir("llama3-8b"),
            "family": "attention",
            "region": "decoder.attention",
            "gpu": "h100",
            "batch_size": 2,
            "prompt_len": 3,
            "context_len": 97,
        },
    )
    assert decode["problem"]["causal_alignment"] == "bottom_right"
    assert decode["work_summary"]["active_qk_pairs_per_head"] == 95 + 96 + 97
    assert decode["problem"]["num_kv_heads"] == 8
    assert decode["problem"]["batch"] == 2


def test_weight_only_query_preserves_dense_activation_operators() -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}}
            }
        },
    )
    decoder: SemanticInput = SemanticInput(compile_serving_ir("llama3-8b"))
    for family, role in (
        ("attention", "decoder.attention"),
        ("reduction", "decoder.norm"),
    ):
        options: Record = {
            "family": family,
            "region": role,
            "batch_size": 2,
            "prompt_len": 5,
            "context_len": 17,
            "dtype": "ice4",
        }
        schedule: Record = schedule_ir(decoder, target, **options)
        scaffold: Record = forge_ir(decoder, target, "scaffold", **options)
        assert schedule["workload_dtype"] == scaffold["workload_dtype"] == "w4a16"
        assert schedule["problem"]["dtype"] == scaffold["problem"]["dtype"] == "fp16"
        assert schedule["workload_revision"] == scaffold["workload_revision"]
        assert scaffold["status"] == "scheduled"


def test_repeated_weight_reads_use_pinned_layout(projection: Record) -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}}
            }
        },
    )
    subject: SemanticInput = SemanticInput(
        projection, entry="Twice", inputs={"x": [3, 37, 64]}
    )
    chain: Record = forge_ir(subject, target, "launch", dtype="ice4")
    assert chain["semantic_chain"]["traffic_bytes"] == 2 * (
        64 * 64 * 0.75 + 2 * 3 * 37 * 64 * 2
    )
    assert chain["num_kernels_in_chain"] == 2
    single: Record = forge_ir(
        subject, target, "iterate", region=0, dtype="ice4", measured_us=1.625
    )
    assert single["semantic_chain"]["floor_us"] == pytest.approx(
        chain["semantic_chain"]["floor_us"] / 2
    )
    assert single["measured_us"] == 1.625
    assert (
        single["workload_revision"]
        == schedule_ir(subject, target, region=0, dtype="ice4")["workload_revision"]
    )


def test_mixed_width_gemm_certificate_and_replay(projection: Record) -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}}
            }
        },
    )
    subject: SemanticInput = SemanticInput(
        projection, entry="Twice", inputs={"x": [2, 8, 64]}
    )
    options: Record = {"family": "gemm", "region": 0, "dtype": "ice4", "use_z3": True}
    mixed: Record = schedule_ir(subject, target, **options)
    assert mixed["region"]["dimensions"] == {"m": 16, "n": 64, "k": 64, "batch": 1}
    expected: float = 2 * 16 * 64 * 2 + 64 * 64 * 0.75
    assert mixed["problem"]["operand_widths"] == [2.0, 0.75, 2.0]
    certificate: Record = mixed["z3_certificate"]
    assert certificate["operand_widths"] == mixed["problem"]["operand_widths"]
    assert certificate["walls_us"]["hbm_bandwidth_wall"] == pytest.approx(
        expected / target.profile.bandwidth() * 1e6
    )
    assert mixed["best_schedule"]["est_dram_traffic_bytes"] >= expected
    assert certificate["witness_est_us"] == mixed["best_schedule"]["est_effective_us"]
    query: Record = {
        **options,
        "ir": projection["program"],
        "entry": "Twice",
        "inputs": {"x": [2, 8, 64]},
        "constraints": target.to_dict(),
    }
    assert dispatch("proofline_schedule", query) == mixed
    # The same model and dimensions, but both operands are activations.
    from proofline.source import from_spec

    product: Record = from_spec(
        {
            "name": "unweighted",
            "inputs": {"x": [16, 64], "w": [64, 64]},
            "nodes": [{"op": "matmul", "inputs": ["x", "w"], "name": "y"}],
        }
    )
    activation: Record = schedule_ir(SemanticInput(product), target, **options)
    assert activation["problem"]["operand_widths"] == [2.0, 2.0, 2.0]
    assert activation["problem"]["dtype"] == "fp16"
    assert (
        forge_ir(
            SemanticInput(product), target, "scaffold", family="gemm", dtype="ice4"
        )["status"]
        == "scheduled"
    )
    assert (
        activation["z3_certificate"]["walls_us"]["hbm_bandwidth_wall"]
        > certificate["walls_us"]["hbm_bandwidth_wall"]
    )


def test_training_logits_and_decoder_operator_selection() -> None:
    from dataclasses import replace

    from proofline.serving.models import MODEL_PRESETS

    decoder: SemanticInput = SemanticInput(
        compile_serving_ir(replace(MODEL_PRESETS["deepseek-v3"], n_layers=4))
    )
    target: ConstraintIR = compile_constraints("h100")
    axes: Record = {"batch_size": 3, "prompt_len": 7, "context_len": 13}
    trained: Record = schedule_ir(
        decoder, target, region="decoder.logits", training=True, **axes
    )
    inference: Record = schedule_ir(decoder, target, region="decoder.logits", **axes)
    assert inference["problem"]["M"] == 3
    assert trained["problem"]["M"] == 21
    assert trained["workload_revision"] != inference["workload_revision"]
    moe: Record = schedule_ir(decoder, target, "moe", region="decoder.moe", **axes)
    expert: Record = forge_ir(
        decoder, target, "scaffold", family="moe", region="decoder.moe", **axes
    )
    assert expert["region"] == moe["region"]
    assert expert["region"]["dimensions"]["total_tokens"] == 21
    assert expert["region"]["dimensions"]["num_experts"] == 256
    assert expert["status"] == "scheduled"
    latent: Record = forge_ir(
        decoder, target, "scaffold", region="decoder.attention", **axes
    )
    assert latent["status"] == "unplaced" and latent["code"] is None
    assert "latent KV" in latent["reason"]


def test_strided_left_view_keeps_batch_geometry(tmp_path: Path) -> None:
    source: Path = tmp_path / "strided.py"
    source.write_text(
        """import torch
from torch import nn
class Strided(nn.Module):
    def forward(self, x, w):
        return x.transpose(0, 1) @ w
"""
    )
    subject: SemanticInput = SemanticInput(
        compile_files(source),
        entry="Strided",
        inputs={"x": [3, 37, 64], "w": [64, 128]},
    )
    source.unlink()
    record: Record = schedule_ir(subject, "h100", family="gemm", dtype="bf16")
    dims: Record = record["region"]["dimensions"]
    assert dims == {"m": 3, "n": 128, "k": 64, "batch": 37}
    node = next(n for n in subject.dag("bf16").nodes if n.kind == "gemm")
    assert {key: node.attrs[key] for key in dims} == dims


def test_unquantized_head_layout_survives_weight_only_projection() -> None:
    from dataclasses import replace

    from proofline.serving.models import MODEL_PRESETS

    decoder: SemanticInput = SemanticInput(
        compile_serving_ir(
            replace(
                MODEL_PRESETS["llama3-8b"],
                n_layers=1,
                unquantized_lm_head=True,
                base_dtype="fp16",
            )
        )
    )
    target: ConstraintIR = compile_constraints("h100")
    report: Record = schedule_ir(
        decoder, target, region="decoder.logits", dtype="w4a16"
    )
    assert report["workload_dtype"] == "w4a16"
    assert report["problem"]["dtype"] == "fp16"
    assert report["problem"]["operand_widths"] == [2.0, 2.0, 2.0]
    trial: Record = forge_ir(
        decoder, target, "scaffold", region="decoder.logits", dtype="w4a16"
    )
    assert trial["status"] == "scheduled"
    assert report["workload_revision"] == trial["workload_revision"]
    tuning: Record = Engine(target, "w4a16").autoopt(decoder, region="decoder.logits")
    assert tuning["dtype"] == "fp16" and tuning["workload_dtype"] == "w4a16"
    assert tuning["workload_revision"] == report["workload_revision"]
    assert tuning["spec"]["operand_widths"] == [2.0, 2.0, 2.0]


def test_emitted_shared_weight_respects_strides(
    tmp_path: Path, projection: Record
) -> None:
    import os
    import runpy

    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        device: str = "cpu"
    elif torch.cuda.is_available() and torch.version.cuda is not None:
        device = "cuda"
    else:
        pytest.skip("Set TRITON_INTERPRET=1 for CPU execution or use CUDA")
    program: SemanticInput = SemanticInput(
        projection, entry="Twice", inputs={"x": [3, 37, 64]}
    )
    report: Record = forge_ir(
        program,
        "h100",
        "scaffold",
        region=0,
        dtype="fp16",
        config_overrides={
            "BLOCK_M": 32,
            "BLOCK_N": 64,
            "BLOCK_K": 32,
            "num_warps": 4,
            "num_stages": 2,
            "split_k": 1,
        },
    )
    module: Path = tmp_path / "lifted.py"
    module.write_text(report["code"])
    code: Record = runpy.run_path(str(module))
    launch: Any = code["launch_proofline_gemm"]
    kernel: Any = code["proofline_gemm_kernel"]
    calls: list[tuple[int, ...]] = []

    class Observe:
        def __getitem__(self, grid: Any) -> Any:
            def invoke(*args: Any, **kwargs: Any) -> Any:
                calls.append(tuple(args[0].shape))
                assert args[0].data_ptr() == values.data_ptr()
                return kernel[grid](*args, **kwargs)

            return invoke

    launch.__globals__["proofline_gemm_kernel"] = Observe()
    values: Any = (
        (torch.arange(3 * 37 * 64, device=device) % 7 - 3).reshape(3, 37, 64).half()
    )
    weight: Any = (torch.arange(64 * 64, device=device) % 5 - 2).reshape(64, 64).half()
    for inputs in (values, values.transpose(0, 1)):
        torch.testing.assert_close(
            launch(inputs, weight), inputs @ weight, atol=0, rtol=0
        )
    assert calls == [(1, 111, 64), (37, 3, 64)]


@pytest.mark.parametrize(
    "call", ["F.layer_norm(x, (8, 16))", "F.rms_norm(x, x.shape[-2:])"]
)
def test_functional_normalization_keeps_complete_suffix(
    tmp_path: Path, call: str
) -> None:
    from proofline.compiler.semantic_codegen import prepare_execution

    source: Path = tmp_path / "norm.py"
    source.write_text(f"""from torch import nn
import torch.nn.functional as F
class Rows(nn.Module):
    def forward(self, x):
        return {call}
""")
    subject: SemanticInput = SemanticInput(
        compile_files(source), entry="Rows", inputs={"x": ["B", 8, 16]}
    )
    source.unlink()
    engine: Engine = Engine("h100", "fp16")
    target: Record = engine.schedule(subject, family="reduction", batch_size=3)
    assert target["problem"]["num_rows"] == 3
    assert target["problem"]["hidden_dim"] == 128
    scaffold: Record = engine.forge(subject, family="reduction", batch_size=3)
    assert scaffold["region"]["dimensions"] == target["region"]["dimensions"]
    tape = prepare_execution(subject, batch_size=3)
    norm = next(
        node for node in tape.nodes if node.target in ("F.rms_norm", "F.layer_norm")
    )
    assert norm.args[1] == (8, 16)
