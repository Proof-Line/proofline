"""Equivalent frontends reach the same typed operation and physical snapshot."""

from __future__ import annotations

from typing import Any

import pytest

import proofline as pl
from proofline._native.semantic_search import Projection
from proofline.discovery import egraph, precision_ir
from proofline.discovery.contractions import solve_einsum_and_hbl_io
from proofline.host.ir import BoundTarget
from proofline.host.operators import Operator
from proofline.source import from_spec

Record = dict[str, Any]


def _machine() -> pl.ConstraintIR:
    with pl.use_config(
        {"catalogs": {"formats": {"w4a16": {"aliases": ["cold4"], "storage_bytes": 0.75}}}}
    ):
        return pl.compile_constraints("h100")


def _matrix() -> pl.SemanticInput:
    return pl.SemanticInput(
        from_spec(
            {
                "name": "Expanded",
                "inputs": {"x": [32, 128]},
                "parameters": {"w": [128, 256]},
                "nodes": [{"op": "matmul", "name": "scores", "inputs": ["x", "w"]}],
            }
        )
    )


def test_algebra_and_contraction_share_the_same_weighted_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    machine = _machine()
    subject = _matrix()
    projections: list[Projection] = []
    evaluate = egraph.evaluate_expression

    def track(projection: Projection, device: BoundTarget, *args: Any, **kwargs: Any) -> Record:
        assert isinstance(projection, Projection)
        assert device.constraints.revision() == machine.revision()
        projections.append(projection)
        return evaluate(projection, device, *args, **kwargs)

    monkeypatch.setattr(egraph, "evaluate_expression", track)
    supplied = pl.discover_egraph_from_expr(
        "x @ w",
        {"x": {"shape": [32, 128]}, "w": {"shape": [128, 256], "const": True}},
        machine,
        dtype="cold4",
    )
    replay = pl.Engine(machine, dtype="cold4").discover(subject)
    assert len(projections) == 2
    for field in (
        "constraint_revision",
        "storage",
        "baseline",
        "discovered",
        "egraph_stats",
        "stability_scope",
    ):
        assert replay[field] == supplied[field]
    assert replay["baseline"]["hbm_bytes"] == 2 * 32 * (128 + 256) + 0.75 * 128 * 256
    explicit = solve_einsum_and_hbl_io(
        "mk,kn->mn",
        {"m": 32, "k": 128, "n": 256},
        machine,
        dtype="cold4",
        operand_bytes=[2.0, 0.75],
    )
    replay = pl.discover_ir(subject, machine, action="einsum", dtype="cold4")
    assert all(value == replay[key] for key, value in explicit.items())


def test_operator_shape_and_site_have_one_precision_frontier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from proofline.discovery import accuracy_pareto

    operations: list[Operator] = []
    evaluate = accuracy_pareto.evaluate_operator

    def track(operator: Operator, device: BoundTarget, **options: Any) -> Record:
        operations.append(operator)
        return evaluate(operator, device, **options)

    monkeypatch.setattr(accuracy_pareto, "evaluate_operator", track)
    monkeypatch.setattr(precision_ir, "evaluate_operator", track)
    machine = _machine()
    direct = pl.analyze_operator_pareto("gemm", machine, m=32, n=256, k=128, batch=1)
    replay = pl.Engine(machine).pareto(_matrix(), region=0)
    assert len(operations) == 2 and operations[0] == operations[1]
    assert operations[0].site is None and operations[1].site is not None
    assert all(value == replay[key] for key, value in direct.items())


def test_live_tied_matrix_replays_without_the_calibration_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    class Tied(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(32, 64) * 0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x @ self.weight) @ self.weight.T

    images: list[pl.SemanticInput] = []
    evaluate = precision_ir.evaluate_program

    def track(semantic: pl.SemanticInput, device: BoundTarget, **options: Any) -> Record:
        images.append(semantic)
        return evaluate(semantic, device, **options)

    monkeypatch.setattr(precision_ir, "evaluate_program", track)
    model = Tied().train()
    machine = _machine()
    live = pl.solve_mixed_precision_pareto(
        model, (7, 32), machine, max_rel_error=0.1, verify_end_to_end_cpu=True
    )
    assert model.training and not model._forward_hooks
    del model
    assert live["requested_budget"]["measured_e2e_cpu"] is not None
    replay = pl.Engine(machine).pareto(images[0].document, max_rel_error=0.1)
    assert len(images) == 2
    assert live["semantic_revision"] == replay["semantic_revision"]
    assert live["fp32_total_us"] == replay["fp32_total_us"]
    for result in (live, replay):
        assert result["n_layers"] == 1
        assert result["layers"][0]["call_count"] == 2
        assert result["layers"][0]["site_ids"] == [0, 1]
    assert replay["requested_budget"]["measured_e2e_cpu"] is None
    assert [row["t_total_us"] for row in live["uniform_baselines"]] == [
        row["t_total_us"] for row in replay["uniform_baselines"]
    ]


def test_observed_cast_boundaries_follow_dependencies_not_registration_order() -> None:
    import torch

    class Fork(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(8, 16)
            self.b = torch.nn.Linear(8, 16)
            self.c = torch.nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.relu(self.a(x))
            z = self.b(x)
            return self.c(y) + z

    result = pl.precision_pareto_sweep(Fork(), (3, 8), gpu=_machine(), verify_end_to_end_cpu=True)
    assert result["cast_edges"] == 1
    assert [row["layer"] for row in result["layers"]] == ["a", "b", "c"]


def test_zero_sensitivity_keeps_local_observations() -> None:
    import torch

    model = torch.nn.Linear(8, 8)
    limits = {"minimum_sensitivity": 0.0, "maximum_sensitivity": 0.0}
    with pl.use_config({"catalogs": {"precision_probes": {"calibration": limits}}}):
        plan = pl.solve_mixed_precision_pareto(
            model, (3, 8), "h100", error_budgets=[0.1], verify_end_to_end_cpu=False
        )
    assert plan["layers"][0]["sensitivity"] == 0
    assert all(row["predicted_err"] == 0 for row in plan["uniform_baselines"])
