"""Measure checked-out and detached models, then replay on another worker."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline import SemanticInput, compile_constraints
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.evidence.semantic import analyze_gap
from proofline.experiments.semantic import benchmark_ir, locate_error_ir
from proofline.source import compile_files

Record = dict[str, Any]

_SOURCE: str = """import torch
from torch import nn

class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(16, 8))
    def forward(self, x):
        return torch.relu(x @ self.weight)
"""


@pytest.fixture
def model(tmp_path: Path) -> Record:
    source: Path = tmp_path / "projection.py"
    source.write_text(_SOURCE)
    return compile_files(source)


def test_checkout_executes_verified_bytes_including_deferred_imports(tmp_path: Path, monkeypatch) -> None:
    import torch

    from proofline import source
    from proofline.experiments.semantic import materialize

    package = tmp_path / "projection"
    package.mkdir()
    (package / "__init__.py").write_text("")
    entry = package / "model.py"
    entry.write_text(
        "from torch import nn\n"
        "class Net(nn.Module):\n"
        "    def forward(self, x):\n"
        "        from .ops import scale\n"
        "        return x + scale(x)\n"
    )
    ops = package / "ops.py"
    ops.write_text("def scale(x): return x * 2\n")
    image = compile_files(package, root=tmp_path)
    model = SemanticInput(image, entry="Net", inputs={"x": [4, 4]})
    capture = source._compile_snapshot

    def change_after_parse(paths, root):
        verified = capture(paths, root)
        entry.write_text("raise AssertionError('unverified entry')\n")
        ops.write_text("raise AssertionError('unverified dependency')\n")
        return verified

    monkeypatch.setattr(source, "_compile_snapshot", change_after_parse)
    call = materialize(model, project_root=tmp_path)
    value = torch.ones(4, 4)
    assert torch.equal(call.model(value), 3 * value)
    with pytest.raises(ValueError, match="revision"):
        materialize(model, project_root=tmp_path)


def test_checkout_rejects_unverified_local_import(tmp_path: Path) -> None:
    from proofline.experiments.semantic import materialize

    entry = tmp_path / "model.py"
    entry.write_text("import custom_dep\n" + _SOURCE)
    (tmp_path / "custom_dep.py").write_text("raise AssertionError('must not run')\n")
    model = SemanticInput(compile_files(entry), entry="Projection", inputs={"x": [4, 16]})
    with pytest.raises(ValueError, match="missing from verified source image"):
        materialize(model, project_root=tmp_path)


def test_checked_source_and_detached_pair(
    model: Record, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = compile_constraints("h100")
    subject: SemanticInput = SemanticInput(
        model, entry="Projection", inputs={"x": {"shape": ["B", 16], "dtype": "fp32"}}
    )
    image: Path = tmp_path / "model.json"
    device: Path = tmp_path / "machine.json"
    image.write_text(json.dumps(model))
    device.write_text(json.dumps(machine.to_dict()))
    main(
        [
            "bench",
            "--from",
            "ir",
            str(image),
            str(image),
            "--entry",
            "Projection",
            "--input",
            "x=B,16:fp32",
            "--constraints",
            str(device),
            "--dtype",
            "fp32",
            "--backend",
            "cpu",
            "--batch-size",
            "3",
            "--warmup",
            "0",
            "--iters",
            "12",
            "--project-root",
            str(tmp_path),
            "--json",
        ]
    )
    report: Record = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["execution_scope"] == "live_host"
    assert report["baseline"]["materialization"] == "source"
    assert report["baseline"]["prediction"]["W_GFLOP"] > 0
    assert report["baseline"]["workload_revision"] == subject.workload_revision(
        batch_size=3, dtype="fp32", eval_mode=True
    )
    source: Path = tmp_path / "projection.py"
    source.write_text(_SOURCE.replace("torch.relu", "torch.sigmoid"))
    with pytest.raises(ValueError, match="revision"):
        locate_error_ir(
            subject, subject, project_root=tmp_path, backend="cpu", batch_size=3
        )
    source.unlink()
    image.unlink()
    device.unlink()
    payload: Record = dict(
        target=model,
        constraints=machine.to_dict(),
        entry="Projection",
        inputs=subject.inputs,
        dtype="fp32",
        batch_size=3,
        benchmark=report,
        side="candidate",
    )
    replay: Record = dispatch("proofline_reconcile", payload)["evidence_comparison"]
    assert replay["observed_us"] == report["candidate_us"]["median_us_raw"]
    assert replay["status"] == "cross_device"
    assert replay["predicted_us"] == pytest.approx(
        report["candidate"]["prediction"]["T_stage_fwd_us"]
    )
    mismatch: Record = dispatch("proofline_reconcile", {**payload, "batch_size": 4})[
        "evidence_comparison"
    ]
    assert mismatch["status"] == "mismatched" and mismatch["observed_us"] is None
    wire: Record = {
        k: v for k, v in payload.items() if k not in ("target", "benchmark", "side")
    }
    wire.update(baseline=model["program"], candidate=model["program"], backend="cpu")
    detached: Record = dispatch("proofline_bench", {**wire, "warmup": 0, "iters": 12})
    assert (
        detached["ok"] and detached["baseline"]["materialization"] == "tensor_program"
    )
    assert (
        detached["baseline"]["workload_revision"]
        == report["baseline"]["workload_revision"]
    )
    diagnosis: Record = dispatch("proofline_locate_error", wire)
    assert (
        not diagnosis.get("trace_error")
        and diagnosis["candidate"]["workload_revision"]
        == detached["candidate"]["workload_revision"]
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json,sys
sys.modules['torch'] = sys.modules['numpy'] = None
from proofline.commands.mcp.registry import dispatch
payload = json.load(sys.stdin)
result = dispatch('proofline_reconcile', payload)
assert result['evidence_comparison']['observed_us'] == payload['benchmark']['candidate_us']['median_us_raw']
""",
        ],
        text=True,
        input=json.dumps(payload, allow_nan=False),
        check=True,
    )


def test_signature_and_trace_identity(model: Record) -> None:
    subject = SemanticInput(model, entry="Projection")
    bound = subject.bind(inputs=["x=3,16:fp32"])
    machine = compile_constraints("h100")
    report = benchmark_ir(
        subject,
        subject,
        target=machine,
        input_spec="x=3,16:fp32",
        dtype="fp32",
        backend="cpu",
        warmup=0,
        iters=12,
    )
    assert report["baseline"]["binding_revision"] == bound.binding_revision
    assert report["baseline"]["prediction"]["W_GFLOP"] > 0
    measured = analyze_gap(bound, machine, dtype="fp32", benchmark=report)[
        "evidence_comparison"
    ]
    assert measured["observed_us"] == report["baseline_us"]["median_us_raw"]
    report["baseline"]["workload_revision"] = "another workload"
    assert (
        analyze_gap(bound, machine, dtype="fp32", benchmark=report)[
            "evidence_comparison"
        ]["status"]
        == "mismatched"
    )
    inline: Record = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "kernel",
                "name": "projection",
                "ts": 12,
                "dur": 321,
                "tid": 3,
            }
        ],
        "proofline": bound.identity(machine),
    }
    args: Record = {
        "ir": model,
        "entry": "Projection",
        "inputs": {"x": {"shape": [3, 16], "dtype": "fp32"}},
        "constraints": machine.to_dict(),
        "dtype": "fp32",
        "trace": inline,
    }
    result = dispatch("proofline_reconcile", args)
    assert result["evidence_comparison"]["observed_us"] == 321
    inline["proofline"]["semantic_revision"] = "different"
    assert (
        dispatch("proofline_reconcile", args)["evidence_comparison"]["observed_us"]
        is None
    )


def test_sdk_default_precision_and_alternative_entry(
    model: Record, tmp_path: Path
) -> None:
    from proofline import Engine

    second: Path = tmp_path / "second.py"
    second.write_text(_SOURCE.replace("Projection", "Alternate"))
    candidate: Record = compile_files(second)
    second.unlink()
    engine = Engine("h100")
    report = engine.bench(
        model,
        candidate,
        backend="cpu",
        warmup=0,
        iters=12,
        entry="Projection",
        candidate_entry="Alternate",
        inputs={"x": [2, 16]},
    )
    assert (
        report["baseline"]["workload_revision"]
        != report["candidate"]["workload_revision"]
    )
    replay = engine.gap(
        candidate,
        entry="Alternate",
        inputs={"x": [2, 16]},
        benchmark=report,
        side="candidate",
    )
    assert (
        replay["evidence_comparison"]["observed_us"]
        == report["candidate_us"]["median_us_raw"]
    )
    assert replay["workload_revision"] == report["candidate"]["workload_revision"]


def test_detached_operator_witness_under_packed_layout() -> None:
    from proofline import Engine
    from proofline.source import from_spec

    def project(op: str) -> Record:
        return from_spec(
            {
                "name": "projection",
                "inputs": {"x": [64, 32]},
                "parameters": {"weight": [32, 64]},
                "nodes": [
                    {"name": "product", "op": "matmul", "inputs": ["x", "weight"]},
                    {"name": "out", "op": op, "inputs": ["product"]},
                ],
            }
        )

    engine = Engine(
        compile_constraints(
            "h100",
            config={
                "catalogs": {
                    "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}}
                }
            },
        )
    )
    report: Record = engine.locate_error(
        project("relu"),
        project("sigmoid"),
        dtype="ice4",
        backend="cpu",
        atol=0.1,
        rtol=0.1,
    )
    assert report["ok"] and not report["passed"]
    assert report["baseline"]["requested_dtype"] == "ice4"
    assert report["baseline"]["dtype"] == "fp16"
    first: Record = report["layer_localization"]["first_divergence_layer"]
    probe: str = first["path"]
    assert report["baseline"]["site_probes"][probe]["id"] == 1
    assert report["candidate"]["site_probes"][probe]["op"] == "sigmoid"
    assert report["worst_output_witness"]["worst_index"]


def test_semantic_plan_binds_each_measured_side(model: Record) -> None:
    from proofline import Engine, attach_bench_to_plan, validate_bench_report

    machine = compile_constraints(
        {
            "name": "CPU",
            "F": 1e12,
            "BW": 1e11,
            "t": 1e-6,
            "vram_gb": 16,
            "vendor": "cpu",
            "arch": "generic",
        }
    )
    engine = Engine(machine, "fp32")
    subject = SemanticInput(model, entry="Projection", inputs={"x": ["B", 16]})
    report = engine.bench(
        subject, subject, batch_size=4, backend="cpu", iters=12, warmup=0
    )
    plan = engine.optimize(subject, depth="graph", batch_size=4, bench_report=report)
    baseline = plan["external_evidence"]["paired_benchmark_validation"]
    assert baseline["status"] == "matched" and baseline["valid"]
    assert baseline["derived_evidence_tier"] == "MEASURED_BASELINE_ONLY_BOUND"
    result = attach_bench_to_plan(plan, report, expected_candidate=subject)
    assert result["evidence_tiers"]["paired_candidate_speedup"] == "MEASURED"
    assert result["plan_workload_identity"] == plan["workload_identity"]
    assert validate_bench_report(
        report,
        expected_device="cpu",
        expected_dtype="fp32",
        expected_workload=result["workload_identity"],
        require_workload_binding=True,
    )[:2] == (True, "MEASURED")
    mismatch = attach_bench_to_plan(
        plan, report, expected_candidate=subject.bind(inputs={"x": [4, 16]})
    )
    assert (
        mismatch["evidence_tiers"]["paired_candidate_speedup"] == "UNMATCHED_WORKLOAD"
    )
    report["candidate"]["input_layout_digest"] = "0" * 24
    assert (
        validate_bench_report(report, expected_workload=result["workload_identity"])[0]
        is False
    )
