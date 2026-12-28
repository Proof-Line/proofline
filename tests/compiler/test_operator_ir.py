"""Tuning a geometry and replaying its source site are one physical search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.commands.mcp.registry import dispatch
from proofline.source import from_spec

Record = dict[str, Any]


def _projection() -> Record:
    return from_spec(
        {
            "name": "mixed",
            "inputs": {"x": ["B", 128]},
            "parameters": {"w": [128, 256]},
            "nodes": [{"op": "matmul", "name": "y", "inputs": ["x", "w"]}],
        }
    )


def _machine() -> pl.ConstraintIR:
    return pl.compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"storage_bytes": 0.75, "aliases": ["ice4"]}}
            }
        },
    )


def test_family_spec_and_saved_region_admit_the_same_packed_trials(
    tmp_path: Path,
) -> None:
    machine: pl.ConstraintIR = _machine()
    image: Record = _projection()
    linked: Record = pl.Engine(machine, "ice4").autoopt(image, batch_size=32)
    spec: Record = {
        "mode": "family",
        "family": "gemm",
        "batch": 1,
        "m": 32,
        "k": 128,
        "n": 256,
        "operand_widths": [2.0, 0.75, 2.0],
    }
    assert linked["spec"] == spec
    direct: Record = pl.auto_optimize_operator(spec, machine, dtype="ice4")
    remote: Record = dispatch(
        "proofline_autoopt",
        {
            "action": "plan",
            "constraints": machine.to_dict(),
            "spec": spec,
            "dtype": "ice4",
        },
    )
    implicit: Record = pl.auto_optimize_operator(
        {k: v for k, v in spec.items() if k != "operand_widths"}, machine, dtype="ice4"
    )
    assert direct == remote == implicit
    assert (
        direct["constraint_revision"]
        == linked["constraint_revision"]
        == machine.revision()
    )
    assert direct["surviving_candidates"] == linked["surviving_candidates"]
    assert direct["pruned_candidates"] == linked["pruned_candidates"]
    winner: Record = direct["surviving_candidates"][0]
    assert winner["backend"] == "external" and winner["code"] is None
    direct_edit: Record = pl.mutate_kernel_from_evidence(
        spec, winner["config"], machine, dtype="ice4"
    )
    linked_edit: Record = pl.mutate_kernel_from_evidence(
        image, winner["config"], machine, dtype="ice4", batch_size=32
    )
    assert direct_edit["status"] == "external"
    assert all(linked_edit[k] == value for k, value in direct_edit.items())

    path: Path = tmp_path / "operator.json"
    app: pl.OperatorOptSession = pl.OperatorOptSession.create(
        path, spec, machine, dtype="ice4"
    )
    (proposal,) = app.next_batch(1)
    assert app.state["spec"] == linked["spec"]
    # A worker can consume the signed launch with a conflicting alias in its local catalog.
    with pl.use_config({"catalogs": {"formats": {"fp32": {"aliases": ["ice4"]}}}}):
        worker: pl.OperatorOptSession = pl.OperatorOptSession.load(path)
        reading: Record = {
            "trial_key": proposal["trial_key"],
            "measured_us": 4.0,
            "parity_passed": True,
        }
        wrong_device: str = pl.compile_constraints("v100").revision()
        with pytest.raises(ValueError, match="constraint_revision"):
            worker.observe([{**reading, "constraint_revision": wrong_device}])
        accepted: Record = worker.observe([reading])
        assert accepted["accepted"] == 1
        assert accepted["constraint_revision"] == machine.revision()
        assert pl.OperatorOptSession.load(path).observe([reading])["receipts"][0][
            "replayed"
        ]
    assert json.loads(path.read_text())["constraint_ir"] == machine.to_dict()


def test_model_precision_projects_to_the_same_weight_free_launch() -> None:
    machine: pl.ConstraintIR = _machine()
    decoder: Record = pl.compile_serving_ir("llama3-8b")
    query: Record = {"batch_size": 2, "prompt_len": 5, "context_len": 37}
    selected: Record = pl.Engine(machine, "ice4").autoopt(
        decoder, region="decoder.attention", **query
    )
    bare: Record = pl.auto_optimize_operator(selected["spec"], machine, dtype="ice4")
    assert selected["workload_dtype"] == "w4a16"
    assert selected["dtype"] == bare["dtype"] == "fp16"
    assert selected["surviving_candidates"] == bare["surviving_candidates"]
    assert selected["model_floor_us"] == bare["model_floor_us"]
