"""Saved semantic work composes with the ordinary resource language."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

import proofline as pl
from proofline._native import deployment, inference
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.commands.mcp.solve import description
from proofline.serving.generation import serving_policy
from proofline.serving.quantization import LLMQuantSpec, native_encoding

Record = dict[str, Any]


def test_cached_decode_crosses_the_roofline() -> None:
    subject: pl.SemanticInput = pl.SemanticInput(pl.compile_serving_ir("llama3-8b"))
    machine: pl.ConstraintIR = pl.compile_constraints("h100")
    offer: deployment.Offer = subject.model.offer(
        machine, native_encoding(LLMQuantSpec("w4a16")), 1, 0.0, 0.0
    )
    plan: inference.Plan = inference.Plan(
        subject.model.shape.architecture(),
        offer.machine,
        offer.precision,
        serving_policy().coefficients(gated=subject.model.gated),
        inference.Request(128, 512, 96, 0, inference.Routing.BALANCED),
    )
    report: Record = pl.solve(
        subject,
        constraints=machine,
        batch_size=128,
        prompt_len=32,
        context_len=128,
        gen_len=512,
        dtype="w4a16",
    )
    metrics: Record = report["rows"][0]["metrics"]
    steps: list[inference.Demand] = plan.decode_steps(128)
    rates: inference.Machine = offer.machine
    # Compare against a literal per-step execution, not the integrated Plan.
    times: list[tuple[float, ...]] = [
        (
            step.tensor_flops / rates.tensor_rate,
            step.scalar_flops / rates.scalar_rate,
            step.traffic_bytes / rates.bandwidth,
            step.stages * rates.launch_seconds,
        )
        for step in steps
    ]
    duration: float = sum(map(max, times))
    assert duration > max(map(sum, zip(*times)))
    assert metrics["duration_ir_decode"] == pytest.approx(duration)
    phases: inference.PhaseDemand = plan.demand(128)
    assert metrics["ir_traffic_bytes"] == pytest.approx(
        phases.prefill.traffic_bytes + sum(step.traffic_bytes for step in steps)
    )
    assert metrics["ir_cache_bytes"] == 2 * 128 * 32 * 8 * 128 * (128 + 512) * 2
    assert metrics["latency_s"] == pytest.approx(
        phases.estimate.prefill_time + duration
    )


def test_composed_solve_through_files_and_inline_documents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    image: Record = pl.compile_serving_ir("llama3-8b")
    machine: pl.ConstraintIR = pl.compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}}
            }
        },
    )
    program: Record = {
        "name": "prefill_export",
        "cases": {"slow": {"rate": 2**20}, "fast": {"rate": 2**24}},
        "resources": {"network": "rate"},
        "inputs": {"payload": 512},
        "stages": [
            {"name": "export", "after": ["ir_done"], "demand": {"network": "payload"}}
        ],
        "metrics": {"charge": "latency_s * devices * hourly_usd / 3600"},
        "constraints": {"budget": "charge <= 1"},
        "objectives": {"charge": "min", "payload": "max"},
    }
    options: Record = {
        "dtype": "ice4",
        "kv_dtype": "int8",
        "lm_head_dtype": "bf16",
        "embed_dtype": "fp32",
        "num_gpus": 4,
        "hourly_usd": 3.25,
        "prompt_len": 128,
    }
    study: pl.CompiledProgram = pl.compile_program(
        program, semantic=image, constraints=machine, **options
    )
    overrides: Record = {"payload": [1024, 4096]}
    report: Record = study.solve(overrides)
    assert report["evaluated"] == 4
    assert report["ir_stages"] == {"ir_prefill": "prefill"}
    for row in report["rows"]:
        metrics: Record = row["metrics"]
        elapsed: float = (
            metrics["duration_ir_prefill"]
            + row["inputs"]["payload"] / row["case_values"]["rate"]
        )
        assert metrics["latency_s"] == pytest.approx(elapsed)
        assert metrics["charge"] == pytest.approx(elapsed * 4 * 3.25 / 3600)
        assert metrics["ir_cache_bytes"] == 2 * 32 * 8 * 128 * 128
        # The two vocabulary tables retain their requested widths.
        assert metrics["ir_resident_bytes"] == 32 * (
            2 * (32 + 8) * 128 * 4096 + 3 * 4096 * 14336
        ) * 0.75 + 128256 * 4096 * (2 + 4)
        assert row["constraint_revision"] == machine.revision()
        assert row["workload_revision"] == report["workload_revision"]
    assert study.solve()["rows"][0]["inputs"]["payload"] == 512
    assert study.solve(overrides, frontier_only=True)["rows"] == [
        report["rows"][i] for i in report["frontier"]
    ]
    model_path: Path = tmp_path / "model.json"
    device_path: Path = tmp_path / "device.json"
    program_path: Path = tmp_path / "program.json"
    model_path.write_text(json.dumps(image))
    device_path.write_text(json.dumps(machine.to_dict()))
    program_path.write_text(json.dumps(program))
    main(
        [
            "solve",
            str(program_path),
            "--ir",
            str(model_path),
            "--constraints",
            str(device_path),
            "--dtype",
            "ice4",
            "--kv-dtype",
            "int8",
            "--lm-head-dtype",
            "bf16",
            "--embed-dtype",
            "fp32",
            "--prompt-len",
            "128",
            "--num-gpus",
            "4",
            "--hourly-usd",
            "3.25",
            "--set",
            "payload=[1024,4096]",
            "--json",
        ]
    )
    assert json.loads(capsys.readouterr().out) == report
    args: Record = {
        "ir": image["program"],
        "program": program,
        "constraints": machine.to_dict(),
        "overrides": overrides,
        **options,
    }
    jsonschema.validate(args, description()["inputSchema"])
    assert dispatch("proofline_solve", args) == report


def test_generated_stages_can_supply_the_entire_program() -> None:
    image: Record = pl.compile_serving_ir("llama3-8b")
    program: Record = {
        "dtype": ["bf16", "w4a16"],
        "device": ["h100", "h200"],
        "metrics": {"resident": "ir_peak_bytes - ir_cache_bytes"},
    }
    schema: Record = description()["inputSchema"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"program": program}, schema)
    args: Record = {"program": program, "ir": image}
    jsonschema.validate(args, schema)
    report: Record = dispatch("proofline_solve", args)
    assert report["evaluated"] == 4
    assert "constraint_revision" not in report
    assert len({row["constraint_revision"] for row in report["rows"]}) == 2
    for row in report["rows"]:
        assert row["metrics"]["resident"] == row["metrics"]["ir_resident_bytes"]
    with pytest.raises(pl.ConfigError, match="duplicate resource memory"):
        pl.solve({"resources": {"memory": 10}}, semantic=image)
    with pytest.raises(pl.ConfigError, match="context_len"):
        pl.solve(image, prompt_len=17, context_len=16)


def test_peak_live_set_changes_with_encoding(tmp_path: Path) -> None:
    from proofline.source import compile_files

    source: Path = tmp_path / "lookup.py"
    source.write_text("""from torch import nn

class Lookup(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(256, 3)

    def forward(self, ids):
        return self.table(ids).relu()
""")
    subject: pl.SemanticInput = pl.SemanticInput(
        compile_files(source),
        inputs={"ids": {"shape": ["B", "T"], "dtype": "int64"}},
    )
    source.unlink()
    report: Record = pl.solve(
        {"dtype": ["w4a16", "fp32"]},
        semantic=subject,
        constraints=pl.compile_constraints("h100"),
        batch_size=2,
        prompt_len=16,
    )
    assert report["name"] == subject.name == "lookup.Lookup"
    assert report["ir_stages"] == {
        f"ir_{site['id']}": site["name"]
        for site in subject.sites(batch_size=2, prompt_len=16)
    }
    for row, weight, activation in zip(report["rows"], (0.5, 4), (2, 4), strict=True):
        metrics: Record = row["metrics"]
        table: float = 256 * 3 * weight
        # The table stays resident. Only selected rows are read; indices are
        # always 64-bit. With FP32 the two ReLU tensors form the larger set.
        assert metrics["ir_resident_bytes"] == table
        assert metrics["ir_peak_bytes"] == table + 32 * max(
            8 + 3 * activation, 6 * activation
        )
        assert (
            metrics["demand_memory"]
            == metrics["ir_traffic_bytes"]
            == 32 * (8 + 3 * weight + 9 * activation)
        )


def test_rebind_a_resource_body_across_raw_and_paired_frontends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same unbound program is reusable with captured physical offers."""
    from proofline._native import semantic_cost
    from proofline._native.resource_study import ResourceStudy
    from proofline.hardware.devices import DeviceSelection

    program: Record = {
        "name": "checkpoint",
        "device": ["h100", "h200", "h100"],
        "dtype": ["bf16", "w4a16"],
        "inputs": {"items": [8, 24]},
        "resources": {"bus": "bandwidth"},
        "stages": [{"name": "write", "demand": {"bus": "items * element_bytes"}}],
        "metrics": {"tariff": "devices * hourly_usd"},
    }
    image: Record = pl.compile_serving_ir("llama3-8b")
    captured: list[
        tuple[
            semantic_cost.ResourceProgram,
            tuple[semantic_cost.Offer, ...],
            semantic_cost.Projection | None,
        ]
    ] = []
    bind = semantic_cost.link

    def observe(
        body: semantic_cost.ResourceProgram,
        offers: tuple[semantic_cost.Offer, ...],
        prefix: semantic_cost.Projection | None,
    ) -> ResourceStudy:
        captured.append((body, offers, prefix))
        return bind(body, offers, prefix)

    monkeypatch.setattr(semantic_cost, "link", observe)
    with pl.use_config({"catalogs": {"devices": {"h100": {"BW": 1e12}}}}):
        plain: Record = pl.solve(program)
        paired: Record = dispatch("proofline_solve", {"program": program, "ir": image})
        selection: DeviceSelection = DeviceSelection.resolve("2xh100")
        pinned: Record = pl.solve(program, device=selection, hourly_usd=1.5)
    assert plain["evaluated"] == paired["evaluated"] == 12
    assert pinned["evaluated"] == 4
    (body, grid, none), (_, paired_grid, prefix), (_, selected, _) = captured
    assert none is None and isinstance(prefix, semantic_cost.Projection)
    assert isinstance(body, semantic_cost.ResourceProgram)
    assert all(isinstance(offer, semantic_cost.Offer) for offer in grid)
    # Swap the program fragment, not the environment. The original host
    # catalog can disappear; deleted input dictionaries cannot change a bind.
    program.clear()
    image.clear()
    with pl.use_config({"catalogs": {"devices": {"h100": {"BW": 1e8}}}}):
        replay: Record = bind(body, paired_grid, prefix).solve([], False)
        hardware_only: Record = bind(body, selected, None).solve([], False)
    assert replay["evaluated"] == 12
    for raw, composed, again in zip(
        plain["rows"], paired["rows"], replay["rows"], strict=True
    ):
        assert raw["metrics"]["duration_write"] == composed["metrics"]["duration_write"]
        assert composed["metrics"] == again["metrics"]
        assert raw["device"] == composed["device"] == again["device"]
    first: Record = hardware_only["rows"][0]["metrics"]
    assert first["duration_write"] == 16 / 1e12
    assert first["tariff"] == 3.0
