"""Portable compiler queries, publication and execution with lifted model state."""

from __future__ import annotations

import ast
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import torch

from proofline import (
    ConstraintIR,
    SemanticInput,
    compile_constraints,
    compile_ir,
    optimize_ir,
)
from proofline.cli import main
from proofline.commands.mcp.registry import describe_tools, dispatch
from proofline.source import compile_files

Record = dict[str, Any]
_NET: str = """import torch
from torch import nn

class Twin(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(64, 64))

    def forward(self, x):
        y = torch.relu(x @ self.weight)
        return y @ self.weight
"""


def _wire(verb: str, args: Record) -> Record:
    tool: str = "proofline_" + verb
    schema: Record = next(
        row["inputSchema"] for row in describe_tools() if row["name"] == tool
    )
    jsonschema.validate(args, schema)
    return json.loads(json.dumps(dispatch(tool, args), allow_nan=False))


def _image(root: Path, code: str = _NET) -> Record:
    source: Path = root / "twin.py"
    source.write_text(code, encoding="utf-8")
    image: Record = compile_files(source)
    source.unlink()
    return image


@pytest.mark.parametrize("verb", ["compile", "optimize"])
def test_detached_transports_and_execution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], verb: str
) -> None:
    image: Record = _image(tmp_path)
    device: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"BW": 3.2e11}}}}
    )
    model: Path = tmp_path / "model.json"
    target: Path = tmp_path / "gpu.json"
    package: Path = tmp_path / "published"
    kernels: Path = tmp_path / "kernels"
    model.write_text(json.dumps(image))
    target.write_text(json.dumps(device.to_dict()))
    main(
        [
            verb,
            "--from",
            "ir",
            str(model),
            "--constraints",
            str(target),
            "--entry",
            "Twin",
            "--input",
            "x=B,T,64:fp32",
            "--batch-size",
            "2",
            "--prompt-len",
            "32",
            "--dtype",
            "fp32",
            "--semantics",
            "numerical",
            "--atol",
            "0.03125",
            "--rtol",
            "0",
            "--backend",
            "triton",
            "--emit-source",
            str(package),
            "--emit-kernels",
            str(kernels),
            "--json",
        ]
    )
    cli: Record = json.loads(capsys.readouterr().out)
    model.unlink()
    target.unlink()
    inputs: Record = {"x": {"shape": ["B", "T", 64], "dtype": "fp32"}}
    options: Record = {
        "batch_size": 2,
        "prompt_len": 32,
        "dtype": "fp32",
        "semantics": "numerical",
        "atol": 0.03125,
        "rtol": 0.0,
        "backend": "triton",
        "emit_source": str(package),
        "emit_kernels": str(kernels),
    }
    wire: Record = _wire(
        verb,
        dict(
            target=image,
            constraints=device.to_dict(),
            entry="Twin",
            inputs=inputs,
            **options,
        ),
    )
    subject: SemanticInput = SemanticInput(image, entry="Twin", inputs=inputs)
    direct: Record = (compile_ir if verb == "compile" else optimize_ir)(
        subject, device, **options
    )
    assert cli == wire == json.loads(json.dumps(direct, allow_nan=False))
    plan: Record = cli if verb == "compile" else cli["source_plan"]
    assert cli["semantic_revision"] == plan["semantic_revision"] == subject.revision
    assert (
        cli["constraint_revision"] == plan["constraint_revision"] == device.revision()
    )
    assert plan["optimization"]["target"]["bandwidth"] == 3.2e11
    manifest: Record = json.loads((package / "proofline.json").read_text())
    assert manifest == plan["package"]
    assert manifest["state_shapes"] == {"weight": [64, 64]}
    assert manifest["input_shapes"] == {"x": [2, 32, 64]}
    assert manifest["runtime"] == "guarded_triton"
    assert manifest["replacement"]["atol"] == 0.03125
    assert manifest["replacement"]["rtol"] == 0.0
    ast.parse((package / "_triton.py").read_text())
    bundle: Record = json.loads((kernels / "kernels.json").read_text())
    assert bundle == plan["kernels"]
    (filename,) = bundle["files"]
    ast.parse((kernels / filename).read_text())
    (schedule,) = bundle["schedules"]
    assert [site["id"] for site in schedule["sites"]] == [0, 2]

    # The standalone package accepts one actual state tensor for both reads.
    run = runpy.run_path(str(package / "__init__.py"))["run_fused_module"]
    x: torch.Tensor = torch.randn(2, 32, 64)
    w: torch.Tensor = torch.randn(64, 64, requires_grad=True)
    actual: torch.Tensor = run({"weight": w}, x)
    expected: torch.Tensor = torch.relu(x @ w) @ w
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), w)[0],
        torch.autograd.grad(expected.sum(), w)[0],
    )


def test_non_square_attention_retains_upper_left_mask(tmp_path: Path) -> None:
    image: Record = _image(
        tmp_path,
        """import torch
from torch import nn
from torch.nn import functional as F
class Attention(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
""",
    )
    package: Path = tmp_path / "attention"
    report: Record = _wire(
        "compile",
        {
            "target": image["program"],
            "entry": "Attention",
            "gpu": "h100",
            "inputs": {"q": [1, 2, 1, 16], "k": [1, 2, 5, 16], "v": [1, 2, 5, 16]},
            "dtype": "fp32",
            "backend": "python",
            "emit_source": str(package),
        },
    )
    assert report["package"]["input_order"] == ["q", "k", "v"]
    run = runpy.run_path(str(package / "__init__.py"))["run_fused_module"]
    q: torch.Tensor = torch.zeros(1, 2, 1, 16)
    k: torch.Tensor = torch.zeros(1, 2, 5, 16)
    v: torch.Tensor = torch.arange(k.numel(), dtype=torch.float32).reshape_as(k)
    torch.testing.assert_close(run({}, q, k, v), v[:, :, :1])


def test_publish_saved_source_with_matching_checkout(tmp_path: Path) -> None:
    root: Path = tmp_path / "checkout"
    root.mkdir()
    source: Path = root / "model.py"
    code: str = """import torch
from torch import nn

class Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Parameter(torch.randn(16, 256))
        self.right = nn.Parameter(torch.randn(256, 16))

    def forward(self, x):
        return (x @ self.left) @ self.right
"""
    source.write_text(code)
    image: Record = compile_files(source, root=root)
    deployed: Path = tmp_path / "deployed"
    patch: Path = tmp_path / "edits.patch"
    payload: Record = {
        "target": image,
        "constraints": compile_constraints("h100").to_dict(),
        "entry": "Chain",
        "inputs": {"x": [512, 16]},
        "dtype": "fp32",
        "semantics": "algebraic",
        "objective": "memory",
        "project_root": str(root),
        "emit_source": str(deployed),
        "emit_patch": str(patch),
    }
    plan: Record = _wire("compile", payload)
    assert plan["deployment"]["changes"]
    assert source.read_text() == code
    compiled: Path = deployed / "model.py"
    assert compiled.read_text() != code
    assert patch.stat().st_size
    if shutil.which("git"):
        subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
        assert compiled.read_text() == source.read_text()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        layer = runpy.run_path(str(compiled))["Chain"]()
        x: torch.Tensor = torch.randn(512, 16)
    torch.testing.assert_close(
        layer(x), (x @ layer.left) @ layer.right, rtol=1e-4, atol=1e-4
    )


def test_detached_transformer_preserves_permutation_and_state(tmp_path: Path) -> None:
    model_file: Path = Path(__file__).parents[2] / "examples" / "quickstart_models.py"
    image: Record = _image(tmp_path, model_file.read_text())
    output: Path = tmp_path / "transformer"
    subject: SemanticInput = SemanticInput(
        image,
        entry="TransformerBlock",
        inputs={"x": {"shape": ["B", "T", 512], "dtype": "fp32"}},
    )
    plan: Record = compile_ir(
        subject, "h100", batch_size=2, prompt_len=8, emit_source=output
    )
    layer = runpy.run_path(str(model_file))["TransformerBlock"]().eval()
    state: Record = layer.state_dict()
    assert plan["package"]["state_shapes"].keys() == state.keys()
    run = runpy.run_path(str(output / "__init__.py"))["run_fused_module"]
    x: torch.Tensor = torch.randn(2, 8, 512)
    with torch.inference_mode():
        torch.testing.assert_close(run(state, x), layer(x))


def test_decoder_kernel_bundle_keeps_context_distinct(tmp_path: Path) -> None:
    from proofline import compile_serving_ir
    from proofline.serving.models import LLMConfig

    image: Record = compile_serving_ir(
        LLMConfig(
            name="tiny-gqa",
            n_layers=2,
            n_q_heads=8,
            n_kv_heads=2,
            d_head=64,
            d_model=512,
            d_ff=1024,
            vocab_size=1024,
        )
    )
    report: Record = _wire(
        "compile",
        {
            "target": image,
            "gpu": "h100",
            "backend": "cuda",
            "dtype": "bf16",
            "batch_size": 2,
            "prompt_len": 1,
            "context_len": 256,
            "emit_kernels": str(tmp_path),
        },
    )
    bundle: Record = report["kernels"]
    assert report["physical_plan"]["semantic_revision"] == bundle["semantic_revision"]
    assert bundle["files"] and all(name.endswith(".cu") for name in bundle["files"])
    attention: list[Record] = [
        row for row in bundle["schedules"] if row["family"] == "attention"
    ]
    assert attention
    for row in attention:
        assert row["region"]["dimensions"]["q_len"] == 1
        assert row["region"]["dimensions"]["kv_len"] == 256
    assert sum(site["visits"] for row in attention for site in row["sites"]) == 2

    # Training projects all tokens to logits. With these dimensions the
    # output head shares a schedule with an MLP, but retains its own identity.
    train: Record = compile_ir(
        image,
        "h100",
        dtype="bf16",
        mode="training",
        batch_size=2,
        prompt_len=32,
        emit_kernels=tmp_path / "training",
        memory_budget_mb=0.05,
    )
    assert train["workload_revision"] == train["physical_plan"]["workload_revision"]
    (head,) = [
        schedule
        for schedule in train["kernels"]["schedules"]
        if any(site["decoder_role"] == "lm_head" for site in schedule["sites"])
    ]
    assert head["region"]["dimensions"]["m"] == 2 * 32
    assert train["physical_plan"]["execution_contract"]["memory_budget_mb"] == 0.05


def test_semantic_optimization_reconciles_host_measurement(tmp_path: Path) -> None:
    from proofline import benchmark_ir

    image: Record = _image(tmp_path)
    subject: SemanticInput = SemanticInput(image, entry="Twin", inputs={"x": ["B", 64]})
    report: Record = benchmark_ir(
        subject,
        subject,
        target="h100",
        dtype="fp32",
        batch_size=4,
        backend="cpu",
        warmup=0,
        iters=12,
    )
    request: Record = {
        "target": image,
        "entry": "Twin",
        "inputs": {"x": ["B", 64]},
        "gpu": "h100",
        "dtype": "fp32",
        "depth": "graph",
        "bench_report": report,
    }
    plan: Record = _wire("optimize", {**request, "batch_size": 4})
    validation: Record = plan["external_evidence"]["paired_benchmark_validation"]
    assert validation["status"] == "cross_device"
    assert validation["observed_us"] == report["baseline_us"]["median_us_raw"]
    assert not validation["valid"]
    rebound: Record = _wire("optimize", {**request, "batch_size": 8})
    mismatch: Record = rebound["external_evidence"]["paired_benchmark_validation"]
    assert mismatch["status"] == "mismatched"
    assert "batch_size" in mismatch["reason"] and mismatch["observed_us"] is None


def test_private_storage_layout_is_shared_by_compiler_passes(tmp_path: Path) -> None:
    from proofline import Engine, use_config

    machine: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"storage_bytes": 0.75, "aliases": ["ice4"]}}
            }
        },
    )
    image: Record = _image(tmp_path)
    subject: SemanticInput = SemanticInput(image, entry="Twin", inputs={"x": ["B", 64]})
    with use_config({"catalogs": {"formats": {"fp32": {"aliases": ["ice4"]}}}}):
        engine: Engine = Engine(machine, dtype="ice4")
        plan: Record = engine.optimize(subject, batch_size=256, depth="kernel")
        blueprint: Record = engine.blueprint(subject, batch_size=256)
        compiled: Record = engine.compile(
            subject, batch_size=256, emit_source=tmp_path / "lifted"
        )
    # Two GEMMs and one ReLU each read and write a BF16 activation, while
    # both GEMMs read the same physical weight at 0.75 bytes per element.
    traffic: float = 6 * 256 * 64 * 2 + 2 * 64 * 64 * 0.75
    assert blueprint["HBM_unfused_MB"] == pytest.approx(traffic / 1e6, abs=0.0005)
    assert (
        plan["workload_revision"]
        == compiled["workload_revision"]
        == blueprint["workload_revision"]
    )
    assert plan["source_plan"]["workload_revision"] == plan["workload_revision"]
    assert plan["inter_kernel_boundary_analysis"]["dtype"] == "w4a16"
    target: Record = compiled["optimization"]["target"]
    assert target["weight_storage_bytes"] == 0.75
    assert target["activation_bytes"] == 2
    assert compiled["package"]["reference_dtype"] == "fp16"
    assert compiled["package"]["state_dtypes"] == {"weight": "torch.float16"}


def test_detached_container_state_and_concat_axis(tmp_path: Path) -> None:
    code: str = """import torch
from torch import nn
class Join(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        self.routes = nn.ModuleDict({"main": nn.Linear(32, 32)})

    def forward(self, x):
        a = self.routes["main"](self.layers(x))
        return torch.cat([x, a], dim=-1), torch.stack([x, a], dim=1)
"""
    source: Path = tmp_path / "join.py"
    source.write_text(code)
    module = runpy.run_path(str(source))["Join"]().eval()
    subject: SemanticInput = SemanticInput(
        compile_files(source), entry="Join", inputs={"x": [8, 32]}
    )
    source.unlink()
    path: Path = tmp_path / "joined"
    plan: Record = compile_ir(subject, "h100", dtype="fp32", emit_source=path)
    assert plan["package"]["state_shapes"].keys() == module.state_dict().keys()
    run = runpy.run_path(str(path / "__init__.py"))["run_fused_module"]
    x: torch.Tensor = torch.randn(8, 32)
    expected = module(x)
    torch.testing.assert_close(run(module.state_dict(), x), expected)
    torch.testing.assert_close(run(module, x), expected)


def test_triton_package_executes_fused_gelu_under_interpreter(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    image: Record = _image(
        tmp_path, _NET.replace("torch.relu", "torch.nn.functional.gelu")
    )
    subject: SemanticInput = SemanticInput(image, entry="Twin", inputs={"x": [16, 64]})
    package: Path = tmp_path / "accelerated"
    plan: Record = compile_ir(
        subject,
        "h100",
        dtype="fp32",
        backend="triton",
        semantics="numerical",
        emit_source=package,
    )
    assert plan["package"]["summary"]["n_triton_kernels"] == 2
    assert "fused gelu" in (package / "_triton.py").read_text()
    # Exercise the actual generated kernels, independently of dispatch's
    # CPU fallback. Triton selects its interpreter at import time.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import torch
from accelerated._triton import run_fused_module
torch.manual_seed(7)
x = torch.randn(16, 64)
w = torch.randn(64, 64) / 8
out = run_fused_module({"weight": w}, x)
torch.testing.assert_close(out, torch.nn.functional.gelu(x @ w) @ w, rtol=1e-4, atol=1e-5)
""",
        ],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        cwd=tmp_path,
        check=True,
    )
