"""One lexical choice serves serialization, live guards and source publication."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from examples.source_export import DynamicProjection
from proofline import (
    Engine,
    SemanticInput,
    SourcePlan,
    compile_constraints,
    plan_source,
)
from proofline.source import compile_files

Record = dict[str, Any]


def _chain(study: Record) -> Record:
    (body,) = study["optimization"]["functions"]
    (choice,) = body["matrix_chains"]
    return choice


@pytest.mark.parametrize("objective", ["work", "target"])
def test_guard_uses_the_selected_native_order(objective: str, tmp_path: Path) -> None:
    layer: DynamicProjection = DynamicProjection()
    worker: Engine = Engine(compile_constraints("h100"), dtype="fp32")
    plan: SourcePlan = plan_source(
        layer,
        (256, 16),
        gpu=worker.constraints,
        dtype="fp32",
        semantics="algebraic",
        chain_objective=objective,
    )
    subject: SemanticInput = plan.semantic_input
    native: Record = worker.compile(
        subject,
        semantics="algebraic",
        chain_objective=objective,
        rewrite_policy="default",
    )
    assert native == plan.source_plan
    captured: SourcePlan = worker.capture(layer, (256, 16)).optimize(
        source_ir=subject, semantics="algebraic", chain_objective=objective
    )
    assert captured.source_plan == native
    assert captured.plan_id == plan.plan_id
    choice: Record = _chain(native)
    row: Record = next(
        d for d in plan.explain()["decisions"] if d["kind"] == "matrix_chain"
    )
    assert row["semantic_term"] == choice["term"]
    assert row["steps"] == [list(pair) for pair in choice["steps"]]
    assert (row["status"] == "applied") == choice["apply"] == (objective == "work")
    assert plan.explain()["semantic_revision"] == native["semantic_revision"]
    assert plan.explain()["workload_revision"] == native["workload_revision"]

    # A bare image and a live binding recover the same source locations.
    bare: Path = tmp_path / "program.json"
    bare.write_text(json.dumps(subject.document["program"]))
    replay: SourcePlan = plan_source(
        layer,
        (256, 16),
        gpu=worker.constraints,
        dtype="fp32",
        semantics="algebraic",
        chain_objective=objective,
        source_ir=bare,
    )
    assert replay.plan_id == plan.plan_id
    bound = replay.compile()
    assert bound.up is layer.up and bound.down is layer.down
    for x in (torch.ones(256, 16), -torch.ones(256, 16), -torch.ones(7, 16)):
        torch.testing.assert_close(bound(x), layer(x), rtol=1e-4, atol=1e-4)


def test_rebinding_detects_different_definitions(tmp_path: Path) -> None:
    path: Path = tmp_path / "net.py"
    path.write_text("""import torch
from torch import nn
class Layer(nn.Module):
    def forward(self, x):
        return torch.sin(x) + torch.sin(x)
""")
    image: Record = compile_files(path)
    path.write_text(path.read_text().replace("sin", "cos"))
    with pytest.raises(ValueError, match="Source changed"):
        plan_source(f"{path}:Layer", (4, 8), source_ir=image)


def test_one_native_pin_controls_the_live_guard() -> None:
    layer: DynamicProjection = DynamicProjection()
    worker: Engine = Engine("h100", dtype="fp32")
    plan: SourcePlan = plan_source(
        layer, (256, 16), gpu=worker.constraints, dtype="fp32", semantics="algebraic"
    )
    (body,) = plan.source_plan["optimization"]["functions"]
    (decision,) = body["decisions"]
    assert decision["selected"] == "work"
    pinned: SourcePlan = plan_source(
        layer,
        (256, 16),
        gpu=worker.constraints,
        dtype="fp32",
        semantics="algebraic",
        source_ir=plan.semantic_input,
        profile={"choices": {decision["site"]: "original"}},
    )
    assert not _chain(pinned.source_plan)["apply"]
    assert pinned.explain()["decisions"][0]["status"] == "skipped"


def test_rebinding_specializes_both_arguments_and_checkpoint() -> None:
    original: SourcePlan = plan_source(
        DynamicProjection(), (256, 16), gpu="h100", dtype="fp32", semantics="algebraic"
    )
    model: DynamicProjection = DynamicProjection(width=32, expansion=192)
    rebound: SourcePlan = plan_source(
        model,
        (8, 32),
        gpu="h100",
        dtype="fp32",
        semantics="algebraic",
        source_ir=original.semantic_input,
    )
    fresh: SourcePlan = plan_source(
        model, (8, 32), gpu="h100", dtype="fp32", semantics="algebraic"
    )
    assert rebound.plan_id == fresh.plan_id
    assert rebound.semantic_input.revision == original.semantic_input.revision
    assert (
        rebound.explain()["workload_revision"]
        != original.explain()["workload_revision"]
    )
    assert _chain(rebound.source_plan)["shapes"] == [[8, 32], [32, 192], [192, 32]]

    symbolic: SemanticInput = original.semantic_input.bind(
        inputs=["B,16:fp32@cuda:0"],
        bindings={"B": 256},
    )
    compact: SourcePlan = plan_source(
        DynamicProjection(),
        (8, 16),
        gpu="h100",
        dtype="fp32",
        semantics="algebraic",
        source_ir=symbolic,
    )
    assert compact.semantic_input.bindings == {"B": 8}
    assert _chain(compact.source_plan)["shapes"][0] == [8, 16]
    assert (
        compact.source_plan["linkage"]["functions"][0]["inputs"]["x"]["device"]
        == "cuda:0"
    )
