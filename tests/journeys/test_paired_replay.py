"""A tied projection on new tokens and full context, replayed on a second worker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.source import compile_files

Record = dict[str, Any]


@pytest.fixture
def projection(tmp_path: Path) -> Path:
    source: Path = tmp_path / "encoder.py"
    source.write_text(
        """import torch
from torch import nn

class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(128, 128))

    def forward(self, query, context):
        return query @ self.weight, context @ self.weight
"""
    )
    model: Path = tmp_path / "model.json"
    model.write_text(json.dumps(compile_files(source)))
    source.unlink()
    return model


def _machine() -> pl.ConstraintIR:
    return pl.compile_constraints(
        "h100",
        config={
            "catalogs": {
                "devices": {"h100": {"BW": 1e10}},
                "formats": {"w4a16": {"aliases": ["compact"], "storage_bytes": 0.75}},
            }
        },
    )


def _inputs(tokens: int | str = "T") -> Record:
    return {
        "query": {"shape": ["B", tokens, 128], "dtype": "bf16"},
        "context": {"shape": ["B", "S", 128], "dtype": "bf16"},
    }


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> Record:
    main([*args, "--json"])
    return json.loads(capsys.readouterr().out)


def test_tied_projection_costs_across_transports(
    projection: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine: pl.ConstraintIR = _machine()
    physical: Path = projection.with_name("device.json")
    physical.write_text(json.dumps(machine.to_dict()))
    subject: pl.SemanticInput = pl.SemanticInput(
        projection, entry="Project", inputs=_inputs()
    )
    # Reverse the linkage order and supply strings rather than typed facts.
    cli: list[str] = [
        "--from",
        "ir",
        str(projection),
        "--constraints",
        str(physical),
        "--entry",
        "Project",
        "--input",
        "context=B,S,128:bf16",
        "--input",
        "query=B,T,128:bf16",
        "--dtype",
        "compact",
        "--batch-size",
        "3",
        "--prompt-len",
        "5",
    ]
    inline: Record = {
        "constraints": machine.to_dict(),
        "entry": "Project",
        "inputs": _inputs(),
        "dtype": "compact",
        "batch_size": 3,
        "prompt_len": 5,
    }
    bare: Record = subject.document["program"]
    engine: pl.Engine = pl.Engine(machine)
    seen: set[str] = set()
    for context in (5, 37):
        # The default S=T spelling must identify the same workload as S=5.
        cli_context: list[str] = (
            cli if context == 5 else [*cli, "--context-len", str(context)]
        )
        mcp_context: Record = {**inline, "context_len": context}
        query: Record = {
            "dtype": "compact",
            "batch_size": 3,
            "prompt_len": 5,
            "context_len": context,
        }
        checks: list[Record] = [
            _cli(capsys, "check", *cli_context),
            dispatch("proofline_check", {**mcp_context, "target": bare}),
            engine.check(subject, **query).payload(),
        ]
        solutions: list[Record] = [
            _cli(capsys, "solve", *cli_context),
            dispatch("proofline_solve", {**mcp_context, "ir": bare}),
            engine.solve(subject, **query),
        ]
        rows: int = 3 * (5 + context)
        flops: int = 2 * rows * 128**2
        # Two independent calls, one physical allocation. Both inputs and
        # both outputs cross the execution boundary at two bytes per value.
        weights: float = 128**2 * 0.75
        traffic: float = 2 * weights + 2 * rows * 128 * 2
        revision: str = subject.workload_revision(
            batch_size=3,
            prompt_len=5,
            context_len=context,
        )
        for result in solutions:
            (answer,) = result["rows"]
            assert answer["workload_revision"] == revision
            metrics: Record = answer["metrics"]
            assert metrics["ir_resident_bytes"] == weights
            assert metrics["ir_traffic_bytes"] == traffic
            # At the second product the query result is still live alongside
            # the full context and the new context projection.
            assert metrics["ir_peak_bytes"] == weights + 3 * (5 + 2 * context) * 128 * 2
            assert metrics["demand_compute"] == flops
            assert metrics["latency_s"] == pytest.approx(traffic / 1e10)
        for report in [*checks, *solutions]:
            assert report["semantic_revision"] == subject.revision
            assert report["binding_revision"] == subject.binding_revision
            assert report["constraint_revision"] == machine.revision()
            assert report["workload_revision"] == revision
        for report in checks:
            assert report["weight_bytes_per_elem"] == 0.75
            assert report["act_bytes_per_elem"] == 2
            assert report["W_GFLOP"] == pytest.approx(flops / 1e9)
            assert report["Q_unfused_MB"] == pytest.approx(traffic / 1e6)
            assert report["T_stage_fwd_us"] == pytest.approx(traffic / 1e4)
        seen.add(revision)
    assert len(seen) == 2

    fit: Record = engine.fit(subject, quant="compact", prompt_len=5, gen_len=0).slo
    work: Record = fit["tensor_work"]
    assert work["parameters"] == 128**2
    assert work["weight_reads"] == 2 * 128**2
    assert work["tensor_flops"] == 2 * fit["tensor_work_batch"] * (5 + 5) * 128**2
    assert fit["binding_revision"] == subject.binding_revision


def test_crossed_replay_keeps_local_alias_and_independent_bindings(
    projection: Path,
) -> None:
    machine: pl.ConstraintIR = _machine()
    first: pl.SemanticInput = pl.SemanticInput(
        projection, entry="Project", inputs=_inputs(3)
    )
    second: pl.SemanticInput = first.bind(inputs=_inputs(23))
    assert first.binding_revision != second.binding_revision
    assert first.revision == second.revision
    # The worker calls the same format "compact", but means FP16. Both
    # machines have the same display name, so re-resolving it changes A.
    with pl.use_config({"catalogs": {"formats": {"fp16": {"aliases": ["compact"]}}}}):
        worker: pl.ConstraintIR = pl.compile_constraints("h100")
        pinned: pl.Engine = pl.Engine(machine)
        inline: Record = dispatch(
            "proofline_diff",
            {
                "target_a": first.document,
                "target_b": second.document["program"],
                "entry": "Project",
                "inputs_a": _inputs(3),
                "inputs_b": _inputs(23),
                "constraints_a": machine.to_dict(),
                "gpu_b": "h100",
                "counterfactual": True,
                "dtype": "compact",
                "prompt_len": 37,
            },
        )

    sdk: Record = pinned.diff(
        first,
        second,
        target_b="h100",
        dtype="compact",
        prompt_len=37,
        counterfactual=True,
    ).report
    for report in (inline, sdk):
        assert report["constraint_revision_a"] == machine.revision()
        assert report["constraint_revision_b"] == worker.revision()
        assert report["binding_revision_a"] == first.binding_revision
        assert report["binding_revision_b"] == second.binding_revision
        assert (
            report["semantic_revision_a"]
            == report["semantic_revision_b"]
            == first.revision
        )
        assert report["counterfactual"]["status"] == "complete"
        (traffic,) = (
            row
            for row in report["counterfactual"]["metrics"]
            if row["key"] == "Q_fused_MB"
        )
        # No intermediate activations are shared across the two outputs.
        # Rebinding adds 20 rows; retargeting widens just the two weight reads.
        for cell, rows, width in (
            ("t00", 3 + 37, 0.75),
            ("t10", 23 + 37, 0.75),
            ("t01", 3 + 37, 2),
            ("t11", 23 + 37, 2),
        ):
            assert traffic[cell] == pytest.approx(
                (2 * 128**2 * width + 4 * rows * 128) / 1e6
            )
    assert sdk["counterfactual"] == inline["counterfactual"]


def test_one_occurrence_survives_search_scheduling_and_tuning(projection: Path) -> None:
    subject: pl.SemanticInput = pl.SemanticInput(
        projection, entry="Project", inputs=_inputs()
    )
    machine: pl.ConstraintIR = pl.compile_constraints(
        "h100", config={"catalogs": {"formats": {"bf16": {"aliases": ["compact"]}}}}
    )
    engine: pl.Engine = pl.Engine(machine, dtype="compact")
    query: Record = {"region": 1, "batch_size": 3, "prompt_len": 5, "context_len": 37}
    # Search by ID, then address that same invocation by its stable call-site name.
    search: Record = engine.discover(subject, **query)
    site: str = search["region"]
    assert search["site_id"] == 1
    assert search["baseline"]["flops"] == 2 * 3 * 37 * 128**2
    assert search["baseline"]["hbm_bytes"] == 2 * (128**2 + 2 * 3 * 37 * 128)
    query["region"] = site
    schedule: Record = engine.schedule(subject, family="gemm", **query)
    scaffold: Record = engine.forge(subject, family="gemm", **query)
    tuning: Record = engine.autoopt(subject, **query)
    assert schedule["region"] == scaffold["region"]
    assert schedule["region"]["name"] == tuning["region"] == site
    assert schedule["region"]["input_shapes"] == [[3, 37, 128], [128, 128]]
    assert schedule["problem"] == scaffold["problem"]
    # One shared 2-D right-hand side spans all B*S rows. Scheduling B
    # independent weight matrices would charge three times its traffic.
    assert (
        schedule["best_schedule"]["est_dram_traffic_bytes"]
        == search["baseline"]["hbm_bytes"]
    )
    assert schedule["problem"]["dtype"] == search["dtype"] == "bf16"
    spec: Record = tuning["spec"]
    assert spec["m"] * spec["batch"] == 3 * 37
    assert spec["n"] == spec["k"] == 128
    assert (
        search["workload_revision"]
        == tuning["workload_revision"]
        == schedule["workload_revision"]
        == scaffold["workload_revision"]
    )
    for report in (search, schedule, scaffold, tuning):
        assert report["semantic_revision"] == subject.revision
        assert report["binding_revision"] == subject.binding_revision
        assert report["constraint_revision"] == machine.revision()
