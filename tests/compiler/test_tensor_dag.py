"""Actual Torch calls for frozen logical graphs and physical placements."""

from __future__ import annotations

import pytest
import torch

import proofline as pl
from proofline.compiler.forge.tensor_dag import (
    DAG_ENTRY,
    UnsupportedDag,
    lower_tensor_dag,
)
from proofline.host.models import generated_module


def _plans(expr, tensors):
    with pl.use_config(
        {"catalogs": {"algebra": {"egraph": {"max_schedule_trials": 8}}}}
    ):
        report = pl.discover_egraph_from_expr(expr, tensors, "h100", dtype="fp32")
    for graph, cost in (("baseline_dag", "baseline"), ("selected_dag", "discovered")):
        yield lower_tensor_dag(report[graph], report[cost]["steps"], tuple(tensors))


def _execute(plan, args, monkeypatch):
    operations = []
    with generated_module(plan.source(), DAG_ENTRY) as module:

        def observe(name):
            operation = getattr(torch, name)

            def call(*inputs):
                operations.append(name)
                return operation(*inputs)

            return call

        with monkeypatch.context() as patch:
            for name in ("matmul", "add", "addmm", "transpose", "softmax"):
                patch.setattr(torch, name, observe(name))
            cache = module.prepare_tensor_dag(*args)
            setup = tuple(operations)
            operations.clear()
            for _ in range(2):
                result = module.run_tensor_dag(*args, *cache)
    return setup, operations, result


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("(X @ W + b) + (X @ W + c)", ["addmm", "addmm", "add"]),
        ("X @ W + (X @ W + b)", ["matmul", "addmm", "add"]),
    ],
)
def test_recompute_only_the_products_charged_to_each_use(expr, expected, monkeypatch):
    # The ABI order deliberately differs from both graphs' postorders.
    shapes = {"c": (512,), "W": (4, 512), "b": (512,), "X": (512, 4)}
    if "+ c" not in expr:
        del shapes["c"]
    tensors = {k: {"shape": list(v), "const": k != "X"} for k, v in shapes.items()}
    generator = torch.Generator().manual_seed(27)
    args = [torch.randn(s, generator=generator) for s in shapes.values()]
    w, b, x = args[-3:]
    product = x @ w
    reference = (
        (product + b) + (product + args[0])
        if "+ c" in expr
        else product + (product + b)
    )
    baseline, selected = _plans(expr, tensors)
    separate = ["matmul"] + ["add"] * (3 if "+ c" in expr else 2)
    for plan, calls in ((baseline, separate), (selected, expected)):
        setup, observed, result = _execute(plan, args, monkeypatch)
        assert not setup
        assert observed == calls * 2
        torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)


def test_fold_transposed_weights_once_outside_the_entry(monkeypatch):
    shapes = {"X": (64, 4), "W": (64, 4), "V": (64, 4)}
    tensors = {k: {"shape": list(v), "const": k != "X"} for k, v in shapes.items()}
    _, plan = _plans("(X @ W.T) @ V", tensors)
    x, w, v = [torch.ones(s) for s in shapes.values()]
    setup, observed, result = _execute(plan, (x, w, v), monkeypatch)
    assert setup == ("transpose", "matmul")
    assert observed == ["matmul", "matmul"]
    torch.testing.assert_close(result, x @ w.T @ v)


def test_shared_product_is_emitted_once_after_reassociation(monkeypatch):
    shapes = {"X": (64, 4), "Y": (4, 4), "Z": (4, 4), "W": (4, 4)}
    tensors = {k: {"shape": list(v)} for k, v in shapes.items()}
    _, plan = _plans("X @ (Y @ Z) + Softmax(X @ (Y @ W))", tensors)
    x, y, z, w = [torch.ones(s) for s in shapes.values()]
    setup, observed, result = _execute(plan, (x, y, z, w), monkeypatch)
    assert not setup and observed == (["matmul"] * 3 + ["softmax", "add"]) * 2
    torch.testing.assert_close(result, x @ (y @ z) + torch.softmax(x @ (y @ w), -1))


def test_a_cost_recipe_with_an_extra_launch_is_not_a_single_addmm():
    tensors = {
        "X": {"shape": [3, 4]},
        "W": {"shape": [4, 3]},
        "b": {"shape": [3], "const": True},
    }
    with pl.use_config({"catalogs": {"egraph_costs": {"bias_add": {"kernels": 1}}}}):
        report = pl.discover_egraph_from_expr(
            "X @ W + b", tensors, "h100", eval_mode=True
        )
    cost = report["baseline"]
    assert cost["steps"][-1]["kernels"] == cost["kernels"] == 2
    with pytest.raises(UnsupportedDag, match="single rank-two"):
        lower_tensor_dag(report["baseline_dag"], cost["steps"], tuple(tensors))


def test_do_not_invent_calls_for_an_unbound_algorithm_or_omitted_use():
    report = pl.discover_egraph_from_expr(
        "X @ Y + X @ Y", {"X": {"shape": [3, 4]}, "Y": {"shape": [4, 3]}}, "h100"
    )
    graph = report["baseline_dag"]
    steps = report["baseline"]["steps"]
    with pytest.raises(UnsupportedDag, match="operand"):
        lower_tensor_dag(graph, steps, ("X",))
    with pytest.raises(UnsupportedDag, match="materialized"):
        lower_tensor_dag(
            graph, [*steps[:2], dict(steps[2], action="inline"), steps[3]], ("X", "Y")
        )
    graph["terms"][2]["op"] = "strassen_matmul"
    with pytest.raises(UnsupportedDag, match="strassen_matmul"):
        lower_tensor_dag(graph, steps, ("X", "Y"))
