"""A bias epilogue needs a producer in the priced DAG, not just a constant RHS."""

from __future__ import annotations

import pytest

import proofline as pl

TENSORS = {
    "X": {"shape": [64, 64]},
    "W": {"shape": [64, 64], "const": True},
    "b": {"shape": [64], "const": True},
    "c": {"shape": [64], "const": True},
    "d": {"shape": [64]},
}

MATRIX = 64 * 64 * 2
BIAS = 64 * 0.5
PRODUCT = 2 * MATRIX + 64 * 64 * 0.5
STANDALONE = 2 * MATRIX + BIAS
ADD = 3 * MATRIX


@pytest.mark.parametrize(
    "expr,kernels,traffic",
    [
        ("X + b", 1, STANDALONE),
        ("b + X.T", 1, STANDALONE),
        ("X + b + b", 2, 2 * STANDALONE),
        ("X @ W + b", 1, PRODUCT + BIAS),
        ("X @ W + d", 2, PRODUCT + 2 * MATRIX + 64 * 2),
        ("X @ W + b + c", 2, PRODUCT + BIAS + STANDALONE),
        ("(X @ W + b) + X @ W", 3, PRODUCT + STANDALONE + ADD),
        ("(X @ W + b) + (X @ W + c)", 4, PRODUCT + 2 * STANDALONE + ADD),
        ("(X @ W + b) + (X @ W + b)", 2, PRODUCT + BIAS + ADD),
        ("X @ (W @ W + b)", 1, PRODUCT),
    ],
)
def test_materialization_depends_on_the_selected_product_uses(expr, kernels, traffic):
    result = pl.discover_egraph_from_expr(
        expr, TENSORS, "h100", dtype="w4a16", eval_mode=True
    )
    for price in (result["baseline"], result["discovered"]):
        assert price["kernels"] == kernels
        assert price["hbm_bytes"] == traffic
        assert price["wall_us"] > 0
    assert result["extraction_witness"]["verified"]


def test_frozen_schedule_identifies_where_the_fused_demand_was_charged():
    report = pl.discover_egraph_from_expr(
        "X @ (W @ W).T + b", TENSORS, "h100", dtype="w4a16", eval_mode=True
    )
    steps = report["baseline"]["steps"]
    assert [row["action"] for row in steps] == [
        "input",
        "input",
        "precompute",
        "view",
        "inline",
        "input",
        "epilogue",
    ]
    assert [row["element_bytes"] for row in steps] == [2, 0.5, 0.5, 0.5, 2, 0.5, 2]
    assert all(not row["kernels"] and not row["hbm_bytes"] for row in steps[:-1])
    assert steps[-1]["flops"] == 2 * 64**3 + 64**2
    assert steps[-1]["hbm_bytes"] == PRODUCT + BIAS
    for key, graph in (("baseline", "baseline_dag"), ("discovered", "selected_dag")):
        cost = report[key]
        assert len(cost["steps"]) == len(report[graph]["terms"])
        for field in ("flops", "hbm_bytes", "kernels"):
            assert sum(s[field] for s in cost["steps"]) == cost[field]


def test_joint_extraction_can_expose_a_fusable_producer():
    # In isolation either orientation of this product has the same price.
    # Only the second one can write the biased output directly.
    for trials, chosen in ((0, 2), (512, 1)):
        with pl.use_config(
            {"catalogs": {"algebra": {"egraph": {"max_joint_trials": trials}}}}
        ):
            result = pl.discover_egraph_from_expr(
                "(W.T @ X.T).T + b", TENSORS, "h100", dtype="w4a16", eval_mode=True
            )
        assert result["baseline"]["kernels"] == 2
        assert result["baseline"]["hbm_bytes"] == PRODUCT + STANDALONE
        assert result["discovered"]["kernels"] == chosen
        assert result["baseline"]["steps"][-1]["action"] == "compute"
        assert result["discovered"]["steps"][-1]["action"] == (
            "epilogue" if trials else "compute"
        )
        assert result["egraph_stats"]["selection_source"] == (
            "joint" if trials else "local"
        )
        assert result["extraction_witness"]["verified"]


def test_changing_weights_or_a_multikernel_product_require_a_separate_bias():
    result = pl.discover_egraph_from_expr(
        "X @ W + b", TENSORS, "h100", dtype="w4a16", eval_mode=False
    )
    assert result["discovered"]["hbm_bytes"] == PRODUCT + STANDALONE
    with pl.use_config({"catalogs": {"egraph_costs": {"matmul": {"kernels": 2}}}}):
        result = pl.discover_egraph_from_expr(
            "X @ W + b", TENSORS, "h100", dtype="w4a16", eval_mode=True
        )
    assert result["discovered"]["kernels"] == 3
    assert result["discovered"]["hbm_bytes"] == PRODUCT + STANDALONE


def test_absorbed_batched_bias_charges_every_prepared_row_once():
    result = pl.discover_egraph_from_expr(
        "LayerNorm(X, g, b) @ W",
        {
            **TENSORS,
            "g": TENSORS["b"],
            "X": {"shape": [3, 2, 64]},
            "W": {"shape": [3, 64, 8], "const": True},
        },
        "h100",
        dtype="w4a16",
    )
    dag = result["selected_dag"]
    root = dag["terms"][dag["root"]]
    assert root["op"] == "bias_add"
    assert dag["terms"][root["inputs"][1]]["shape"] == [3, 1, 8]
    price = result["discovered"]
    assert price["kernels"] == 2
    norm = 2 * 3 * 2 * 64 * 2
    product = 3 * (2 * 64 * 2 + 64 * 8 * 0.5 + 2 * 8 * 2)
    assert price["hbm_bytes"] == norm + product + 3 * 8 * 0.5
