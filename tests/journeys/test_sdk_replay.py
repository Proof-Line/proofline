"""A study keeps its models, environment and evidence across host boundaries."""

from __future__ import annotations

import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.source import compile_files

Record = dict[str, Any]


def test_decoder_relocation_and_repricing(tmp_path: Path) -> None:
    machine: pl.ConstraintIR = pl.compile_constraints("h100")
    document: Record = pl.compile_serving_ir("llama3-8b")
    original: pl.SemanticInput = pl.SemanticInput(document)
    attrs: Record = document["program"]["functions"][0]["attributes"]
    attrs["reference"] = "workstation/checkpoint"
    moved: pl.SemanticInput = pl.SemanticInput(document["program"])
    assert original.revision == moved.revision
    assert moved.model.reference == "workstation/checkpoint"
    assert original.model.reference != moved.model.reference
    attrs["reference"] = "other-folder"
    assert (
        moved.document["program"]["functions"][0]["attributes"]["reference"]
        == "workstation/checkpoint"
    )

    path: Path = tmp_path / "device.json"
    path.write_text(json.dumps(machine.to_dict()))
    with pl.use_config({"defaults": {"hardware": {"hourly_usd": 99.0}}}):
        engine: pl.Engine = pl.Engine(path)
        # Reusing a client-side file name cannot retarget an existing study.
        path.write_text(json.dumps(pl.compile_constraints("v100").to_dict()))
        assert engine.constraints.revision() != pl.Engine(path).constraints.revision()
        path.unlink()
        assert engine.device.hourly_usd == 0
        with pl.physical(engine.device) as bound:
            assert bound.hourly_usd == 0 and bound.revision == machine.revision()
    query: Record = dict(
        prompt_len=128,
        gen_len=16,
        kv_dtype="fp8",
        lm_head_dtype="fp16",
        embed_dtype="bf16",
    )
    checked: Record = engine.check(original, quant="w4a16", **query).payload()
    fit: Record = engine.fit(moved, quant="w4a16", **query).slo
    linked: pl.CompiledProgram = engine.compile_program(moved, dtype="w4a16", **query)
    solved: Record = linked.solve()
    for key in (
        "semantic_revision",
        "binding_revision",
        "constraint_revision",
        "workload_revision",
    ):
        assert checked[key] == fit[key] == solved[key]
    metrics: Record = solved["rows"][0]["metrics"]
    assert metrics["ir_cache_bytes"] == checked["kv_bytes_per_sequence"]
    assert metrics["ir_resident_bytes"] == pytest.approx(
        checked["vram_weights_GB"] * 1e9
    )
    assert metrics["latency_s"] * 1e3 == pytest.approx(checked["T_e2e_total_ms"])
    assert fit["fleet_hourly_usd"] == 0
    priced: pl.Engine = pl.Engine(pl.FitTarget(machine, devices=2, hourly_usd=1.5))
    assert priced.fit(moved, quant="w4a16", **query).slo["fleet_hourly_usd"] == 3.0
    cost: Record = priced.solve(
        moved,
        dtype="w4a16",
        program={"metrics": {"tariff": "devices * hourly_usd"}},
        **query,
    )
    assert cost["rows"][0]["metrics"]["tariff"] == 3.0


def test_rebind_and_retarget_concurrently(tmp_path: Path) -> None:
    model: Path = tmp_path / "layer.py"
    model.write_text("""from torch import nn
class Layer(nn.Module):
    def forward(self, x, w):
        return x @ w
""")
    source: Record = compile_files(model)
    model.unlink()
    image: pl.SemanticInput = pl.SemanticInput(
        source, entry="Layer", inputs={"x": [64, 32], "w": [32, 16]}
    )
    # Force the original native projection before specializing it again.
    assert image.sites()[0]["tensor_flops"] == 2 * 64 * 32 * 16
    source.clear()
    specialized: pl.SemanticInput = image.bind(inputs=["w=32,16", "x=512,32"])
    assert specialized.revision == image.revision
    assert specialized.binding_revision != image.binding_revision
    assert image.inputs == {"x": [64, 32], "w": [32, 16]}
    half: pl.Engine = pl.Engine(
        pl.compile_constraints(
            "h100",
            config={"catalogs": {"formats": {"bf16": {"aliases": ["local_float"]}}}},
        ).to_dict(),
        "local_float",
    )
    full: pl.Engine = pl.Engine(
        pl.compile_constraints(
            "h100",
            config={"catalogs": {"formats": {"fp32": {"aliases": ["local_float"]}}}},
        ),
        "local_float",
    )
    jobs: list[tuple[pl.Engine, pl.SemanticInput]] = [
        (half, image),
        (full, specialized),
        (full, image),
        (half, specialized),
    ]

    def run(job: tuple[pl.Engine, pl.SemanticInput]) -> Record:
        engine, invocation = job
        return engine.check(invocation).payload()

    with ThreadPoolExecutor(max_workers=4) as pool:
        reports: list[Record] = list(pool.map(run, jobs))
    for (engine, invocation), result in zip(jobs, reports, strict=True):
        rows: int = 64 if invocation is image else 512
        width: int = 2 if engine is half else 4
        assert result["constraint_revision"] == engine.constraints.revision()
        assert result["binding_revision"] == invocation.binding_revision
        assert result["W_GFLOP"] == pytest.approx(2 * rows * 32 * 16 / 1e9)
        assert result["Q_unfused_MB"] == pytest.approx(
            (rows * (32 + 16) + 32 * 16) * width / 1e6
        )
        assert result["act_bytes_per_elem"] == width
    assert pl.format_spec("local_float") is None


def test_live_capture_replays_the_observed_path() -> None:
    from examples.physical.model import Projection

    engine: pl.Engine = pl.Engine("h100", "fp32")
    captured: pl.CapturedProgram = engine.capture(Projection(), "x=64,32;weight=32,16")
    baseline: Record = captured.analyze()
    observed: pl.SemanticInput = captured.semantic
    saved: pl.SemanticInput = pl.SemanticInput(
        json.loads(json.dumps(observed.document))
    )
    replay: Record = engine.check(saved).payload()
    assert replay["W_GFLOP"] == pytest.approx(baseline["W_GFLOP"])
    assert replay["Q_unfused_MB"] == pytest.approx(baseline["Q_unfused_MB"])
    assert engine.schedule(saved, family="gemm")["region"]["dimensions"] == {
        "m": 64,
        "n": 16,
        "k": 32,
        "batch": 1,
    }


def test_capture_identity_and_default_catalog_survive_a_worker_handoff() -> None:
    from examples.physical.model import Projection

    detached: pl.ConstraintIR = pl.compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}}
            }
        },
    )
    engine: pl.Engine = pl.Engine(detached, "bf16")
    model: Projection = Projection()
    shape: str = "x=16,32;weight=32,8"
    captured: pl.CapturedProgram = engine.capture(model, shape)
    subject: pl.SemanticInput = captured.semantic
    # Native projections may already have been evaluated on the first worker.
    expected: Record = engine.check(subject).payload()
    restored: pl.SemanticInput = pickle.loads(pickle.dumps(subject))
    assert restored.revision == engine.capture(model, shape).semantic.revision
    assert (
        restored.revision
        != engine.capture(model, "x=32,32;weight=32,8").semantic.revision
    )
    assert engine.check(restored).payload() == expected
    # Both presets have the same active BF16 layout as the captured image.
    # Their other formats, and thus their complete revisions, belong to the caller.
    h100, h200, original = captured.sweep(["h100", "h200", detached])
    assert original["constraint_revision"] == detached.revision()
    assert h100["constraint_revision"] == pl.compile_constraints("h100").revision()
    assert h200["constraint_revision"] == pl.compile_constraints("h200").revision()


def test_linkage_conflicts_are_visible_before_emitting_a_plan(tmp_path: Path) -> None:
    engine: pl.Engine = pl.Engine("h100")
    model: Record = compile_files(Path("examples/physical/model.py"))
    facts: Record = {
        "entry": "Projection",
        "inputs": {"x": [32, 32], "weight": [32, 16]},
        "input_spec": "x=64,32;weight=32,16",
    }
    with pytest.raises(ValueError, match="inputs or input_spec"):
        engine.check(model, **facts)
    with pytest.raises(ValueError, match="inputs or input_spec"):
        engine.diff(model, model, **facts)
    decoder: Record = pl.compile_serving_ir("llama3-8b")
    invalid: pl.SemanticInput = pl.SemanticInput(decoder, bindings={"T": 17, "B": 4})
    output: Path = tmp_path / "kernels"
    with pytest.raises(ValueError, match="fixed by"):
        engine.schedule(invalid, family="gemm", region="decoder.query")
    with pytest.raises(ValueError, match="fixed by"):
        engine.compile(invalid, emit_kernels=output)
    assert not output.exists()
    priced: pl.Engine = pl.Engine(
        pl.FitTarget(engine.constraints, devices=4, hourly_usd=1.5)
    )
    for mode in ("grpo", "parallel"):
        with pytest.raises(ValueError, match="conflicts with fleet"):
            priced.plan(decoder, mode=mode, world_size=8)
