"""One program and machine, independently chosen host input spellings."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.source import from_spec

Record = dict[str, Any]


def _projection() -> pl.SemanticInput:
    return pl.SemanticInput(
        from_spec(
            {
                "name": "project",
                "inputs": {"x": ["B", 32]},
                "parameters": {"w": [32, 64]},
                "nodes": [{"name": "h", "op": "matmul", "inputs": ["x", "w"]}],
            }
        )
    )


def test_study_machine_precedes_program_catalog_and_later_overrides() -> None:
    overlay: Record = {
        "catalogs": {
            "architectures": {"sm90": {"max_smem_per_cta_kb": 16}},
            "formats": {"bf16": {"aliases": ["local_half"]}},
        }
    }
    with pl.use_config(overlay):
        engine: pl.Engine = pl.Engine("h100", "local_half")
        with pl.physical("h100", hourly_usd=1.5) as quoted:
            machine: pl.ConstraintIR = quoted.constraints

    # Both the raw GPU selector and a nested cost program used to re-resolve
    # their format table in the caller's current scope.
    program: Record = {
        "program": {"metrics": {"width": "element_bytes"}},
        "catalogs": {"formats": {"bf16": {"storage_bytes": 0.75}}},
    }
    with pl.use_config(
        {"catalogs": {"formats": {"fp32": {"aliases": ["local_half"]}}}}
    ):
        subject: pl.SemanticInput = _projection()
        check: Record = engine.check(subject, batch_size=8).payload()
        solved: Record = engine.solve(subject, batch_size=8, program=program)
        assert (
            solved["constraint_revision"]
            == check["constraint_revision"]
            == machine.revision()
        )
        metrics: Record = solved["rows"][0]["metrics"]
        assert metrics["width"] == 2
        assert metrics["ir_traffic_bytes"] == 5632
        assert check["Q_unfused_MB"] * 1e6 == pytest.approx(metrics["ir_traffic_bytes"])
        staged: Record = pl.Engine(quoted, "local_half").analyze(subject, batch_size=8)
        assert staged["Q_unfused_MB"] == check["Q_unfused_MB"]
        assert staged["constraint_revision"] == machine.revision()
        with pl.physical(quoted) as restored:
            assert restored is quoted
            assert pl.format_spec("local_half") == pl.format_spec("bf16")
        assert pl.format_spec("local_half") == pl.format_spec("fp32")
        assert quoted.gpu.hourly_usd == 1.5
        assert quoted.gpu.constraint_ir() == engine.device.constraint_ir() == machine
        for device in (machine, quoted.gpu, engine.device):
            assert pl.get_arch_capability(device).max_smem_per_cta_kb == 16
            assert pl.compute_sm_occupancy(32, 256, 32768, device)["infeasible"]
            assert pl.compute_littles_law_hiding(
                2000, device
            ) == pl.compute_littles_law_hiding(2000, machine)
            assert "sm90" in pl.recommend_async_pipeline_note(device, 3)


def test_same_operator_from_direct_dimensions_and_selected_site(tmp_path: Path) -> None:
    engine: pl.Engine = pl.Engine("h100", "bf16")
    model: pl.SemanticInput = _projection()
    problem: Record = {"family": "gemm", "m": 8, "k": 32, "n": 64, "batch": 1}
    schedule: Record = engine.schedule(**problem)
    linked: Record = engine.schedule(model, batch_size=8)
    assert linked["best_schedule"] == schedule["best_schedule"]
    assert linked["constraint_revision"] == schedule["constraint_revision"]
    direct: Record = engine.forge(**problem)
    emitted: Record = engine.forge(model, batch_size=8)
    assert direct["code"] == emitted["code"]
    assert direct["schedule_summary"] == emitted["schedule_summary"]
    spec: Record = {"mode": "family", **problem}
    plan: Record = engine.autoopt(spec, verify_numeric=False)
    selected: Record = engine.autoopt(model, batch_size=8, verify_numeric=False)
    assert plan["surviving_candidates"] == selected["surviving_candidates"]
    state: Path = tmp_path / "study.json"
    engine.operator_session(spec, state)
    assert (
        pl.OperatorOptSession.load(state).status()["constraint_revision"]
        == engine.constraints.revision()
    )


def test_exposed_trace_and_rebound_dag_are_independent_of_capture() -> None:
    import torch

    layer: torch.nn.Linear = torch.nn.Linear(32, 64, bias=False)
    engine: pl.Engine = pl.Engine("h100", "fp32")
    captured: pl.CapturedProgram = engine.capture(layer, (8, 32))
    trace: pl.CompleteTrace | pl.PartialTrace = captured.trace
    assert isinstance(trace, pl.CompleteTrace)
    trace.graph.nodes.clear()
    public: pl.ComputeDAG = captured.semantic.dag("fp32")
    assert public.nodes
    public.nodes[0].attrs.clear()
    public.nodes.clear()

    # Access neither identity nor exchange metadata until after both edits.
    image: pl.SemanticInput = pl.SemanticInput(
        json.loads(json.dumps(captured.semantic.document))
    )
    reports: list[Record] = [
        captured.analyze(),
        engine.analyze(image),
        engine.analyze(layer, (8, 32)),
        captured.sweep(["h100"])[0],
    ]
    assert all(r == reports[0] for r in reports)
    assert captured.estimate().estimate.work == 2 * 8 * 32 * 64
    assert engine.solve(image)["rows"][0]["metrics"]["ir_flops"] == 2 * 8 * 32 * 64
    assert image.revision == captured.semantic.revision
    moved: pl.CapturedProgram = replace(captured, engine=pl.Engine("v100", "fp32"))
    assert moved.semantic is captured.semantic
    assert moved.analyze() == captured.sweep(["v100"])[0]
