"""A remote client validates requests and replays its own images over MCP stdio."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema

import proofline as pl
from proofline.source import compile_files

Record = dict[str, Any]


def _calls(tmp_path: Path, constraints: Record) -> dict[str, Record]:
    model: Path = tmp_path / "source.py"
    model.write_text(
        """import torch
from torch import nn
class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(128, 128))
    def forward(self, x):
        return x @ self.weight
""",
        encoding="utf-8",
    )
    image: Record = compile_files(model)["program"]
    model.unlink()
    kernel: Path = tmp_path / "projection_kernel.py"
    kernel.write_text(
        """@triton.jit
def inspect(X, Y, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + idx, tl.load(X + idx))
""",
        encoding="utf-8",
    )
    ptx: str = ".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry test() {\nret;\n}\n"
    trace: Record = {
        "traceEvents": [
            {
                "cat": "user_annotation",
                "name": "ProfilerStep#0",
                "ph": "X",
                "tid": "main",
                "ts": 10,
                "dur": 60,
            },
            {"cat": "kernel", "name": "gemm", "ph": "X", "tid": "stream", "ts": 11, "dur": 45},
        ]
    }
    decoder: Record = pl.compile_serving_ir("llama3-8b")
    facts: Record = {
        "constraints": constraints,
        "entry": "Projection",
        "inputs": {"x": {"shape": [64, 128], "dtype": "fp32"}},
    }
    graph: Record = {**facts, "target": image}
    region: Record = {**facts, "ir": image, "region": 0}
    pair: Record = {
        **facts,
        "baseline": image,
        "candidate": image,
        "backend": "cpu",
        "dtype": "fp32",
    }
    # One inline program per tool family. Only decoder planning needs the second image.
    return {
        "check": graph,
        "advise": graph,
        "blueprint": graph,
        "compile": graph,
        "optimize": graph,
        "diff": {**facts, "target_a": image, "target_b": image, "counterfactual": True},
        "fit": {
            "target": decoder,
            "constraints": constraints,
            "prompt_len": 64,
            "gen_len": 32,
        },
        "plan": {**graph, "mode": "fuse"},
        "cluster": {
            "model": decoder,
            "constraints": constraints,
            "action": "serve",
            "world_size": 2,
        },
        "solve": {**facts, "ir": image},
        "schedule": {**region, "family": "gemm"},
        "forge": {**region, "action": "scaffold", "family": "gemm"},
        "discover": {**region, "action": "einsum", "dtype": "client32"},
        "pareto": {**region, "action": "operator"},
        "autoopt": {**region, "action": "plan", "family": "gemm"},
        "autoloop": {**facts, "baseline": image, "action": "diagnose"},
        "bench": {**pair, "iters": 8, "warmup": 0},
        "locate_error": pair,
        "reconcile": {**graph, "trace": trace},
        "lint_triton": {
            **region,
            "target": f"{kernel}:inspect",
            "static_source": True,
            "block_sizes": {"BLOCK": 128},
        },
        "verify_ptx": {**region, "ptx_source": ptx},
    }


def _publish(tmp_path: Path, constraints: Record) -> dict[str, Record]:
    # Publishing a patch additionally requires a matching live checkout.
    root: Path = tmp_path / "checkout"
    root.mkdir()
    (root / ".git").mkdir()
    source: Path = root / "layer.py"
    source.write_text(
        """import torch
from torch import nn

class Projection(nn.Module):
    def forward(self, x, weight):
        return torch.relu(x @ weight)
""",
        encoding="utf-8",
    )
    args: Record = {
        "target": f"{source}:Projection",
        "input_spec": "256,128:client32;128,64:client32",
        "constraints": constraints,
        "dtype": "client32",
        "backend": "triton",
        "semantics": "numerical",
        "profile": {"shapes": [{"shape": [256, 128], "reference_us": 12, "kernel_us": 1}]},
    }
    return {
        "compile:live": {**args, "emit_patch": str(tmp_path / "live.patch")},
        "compile:bound": {
            **args,
            "source_ir": compile_files(source, root=root)["program"],
            "emit_patch": str(tmp_path / "bound.patch"),
        },
    }


def _client(tmp_path: Path, calls: dict[str, Record]) -> dict[str, Record]:
    messages: list[Record] = [
        {
            "id": "init",
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "replay", "version": "1"},
            },
        },
        {"method": "notifications/initialized"},
        {"id": "list", "method": "tools/list"},
        *[
            {
                "id": key,
                "method": "tools/call",
                "params": {"name": f"proofline_{key.partition(':')[0]}", "arguments": args},
            }
            for key, args in calls.items()
        ],
    ]
    text: str = "".join(
        json.dumps({"jsonrpc": "2.0", **m}, allow_nan=False) + "\n" for m in messages
    )
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-I", "-m", "proofline.cli", "mcp"],
        check=False,
        input=text,
        text=True,
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2500:]
    replies: list[Record] = [json.loads(row) for row in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == ["init", "list", *calls], proc.stdout[:400]
    schemas: dict[str, Record] = {
        tool["name"].removeprefix("proofline_"): tool["inputSchema"]
        for tool in replies[1]["result"]["tools"]
    }
    reports: dict[str, Record] = {}
    for reply in replies[2:]:
        key: str = reply["id"]
        # Independent clients validate the declaration, not just the Python adapter.
        schema: Record = schemas[key.partition(":")[0]]
        jsonschema.validate(calls[key], schema)
        selector: str = {"diff": "gpu_a", "verify_ptx": "arch"}.get(key, "gpu")
        # A detached environment and a named device are exclusive sources.
        assert not jsonschema.Draft202012Validator(schema).is_valid(
            {**calls[key], selector: "h100"}
        ), key
        result: Record = reply["result"]
        msg: str = result["content"][0]["text"]
        assert not result["isError"], (key, msg[:400])
        reports[key] = json.loads(msg)
    return reports


def test_replay_inline_images_in_fresh_server(tmp_path: Path) -> None:
    machine: pl.ConstraintIR = pl.compile_constraints(
        "h100",
        config={
            "catalogs": {
                "devices": {"h100": {"BW": 1.1e12}},
                "formats": {"fp32": {"aliases": ["client32", "float32"]}},
            }
        },
    )
    calls: dict[str, Record] = _calls(tmp_path, machine.to_dict())
    calls.update(_publish(tmp_path, machine.to_dict()))
    reports: dict[str, Record] = _client(tmp_path, calls)
    live: Record = reports.pop("compile:live")
    bound: Record = reports.pop("compile:bound")
    assert live["constraint_revision"] == bound["constraint_revision"] == machine.revision()
    assert live["semantic_revision"] == bound["semantic_revision"]
    assert live["plan_id"] == bound["plan_id"]
    assert live["patch_changed"] and bound["patch_changed"]
    assert Path(live["patch"]).read_bytes() == Path(bound["patch"]).read_bytes()

    subject: pl.SemanticInput = pl.SemanticInput(
        calls["check"]["target"], entry="Projection", inputs=calls["check"]["inputs"]
    )
    # A preset with the same spelling exists on the server. Resolve it only
    # when selected: every answer here belongs to the client's slower GPU.
    identity: dict[str, str] = subject.identity(machine)
    decoder: pl.SemanticInput = pl.SemanticInput(calls["fit"]["target"])
    for name, result in reports.items():
        if name == "diff":
            for key, value in identity.items():
                assert result[f"{key}_a"] == result[f"{key}_b"] == value
        elif name in ("bench", "locate_error"):
            for side in ("baseline", "candidate"):
                assert identity.items() <= result[side].items(), (name, side)
        elif name in ("fit", "cluster"):
            row: Record = result["slo"] if name == "fit" else result
            assert decoder.identity(machine).items() <= row.items(), name
        else:
            assert identity.items() <= result.items(), name
    assert reports["compile"]["optimization"]["target"]["bandwidth"] == 1.1e12
    assert reports["reconcile"]["evidence_comparison"]["observed_us"] == 60
    assert reports["schedule"]["region"]["dimensions"]["m"] == 64
    assert reports["bench"]["ok"] and reports["locate_error"]["passed"]
    # Different code artifacts describe the same invocation, including the
    # discovery request using a client-local alias for its floating precision.
    revision: str = subject.workload_revision(dtype="fp32", region=0)
    for name in ("schedule", "forge", "autoopt", "discover", "verify_ptx", "lint_triton"):
        assert reports[name]["workload_revision"] == revision, name
