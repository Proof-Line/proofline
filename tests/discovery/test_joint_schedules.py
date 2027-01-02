"""Recomputation is a physical choice, not a new algebraic identity."""

from __future__ import annotations

import pytest

import proofline as pl
from proofline.config import ConfigError

EXPR = "(X @ W + b) + (X @ W + c)"


def _problem(m=64, k=64, n=64):
    return {
        "X": {"shape": [m, k]},
        "W": {"shape": [k, n], "const": True},
        "b": {"shape": [n], "const": True},
        "c": {"shape": [n], "const": True},
    }


def _search(trials, expr=EXPR, tensors=None, **joint):
    config = {"max_schedule_trials": trials, **joint}
    with pl.use_config({"catalogs": {"algebra": {"egraph": config}}}):
        return pl.discover_egraph_from_expr(
            expr, tensors or _problem(), "h100", dtype="bf16", eval_mode=True
        )


@pytest.mark.parametrize(
    "trials,stop",
    [
        (0, "disabled"),
        (1, "trial_limit"),
        (2, "trial_limit"),
        (3, "exhausted"),
        (64, "exhausted"),
    ],
)
def test_shared_product_can_be_recomputed_at_each_consumer(trials, stop):
    report = _search(trials)
    assert report["baseline_dag"] == report["selected_dag"]
    assert report["egraph_stats"]["joint_search"]["stop"] == "unique"
    search = report["egraph_stats"]["schedule_search"]
    assert search["stop"] == stop
    assert search["complete"] == (stop == "exhausted")
    assert search["trials"] == min(trials, 3)
    base, chosen = report["baseline"], report["discovered"]
    assert base["kernels"] == 4
    assert base["flops"] == 2 * 64**3 + 3 * 64**2
    assert base["hbm_bytes"] == (3 + 4 + 3) * 64**2 * 2 + 2 * 64 * 2
    if not trials:
        assert chosen == base
        return
    assert search["selected_alternative"]
    assert report["rewrite_improved"]
    assert chosen["kernels"] == 3
    assert chosen["flops"] == 4 * 64**3 + 3 * 64**2
    assert chosen["hbm_bytes"] == (6 + 3) * 64**2 * 2 + 2 * 64 * 2
    assert chosen["wall_us"] < base["wall_us"]
    assert [step["action"] for step in chosen["steps"]] == [
        "input",
        "input",
        "inline",
        "input",
        "epilogue",
        "input",
        "epilogue",
        "compute",
    ]
    sample = report["extraction_witness"]
    assert sample["reference_revision"] == sample["selected_revision"]


def test_recomputation_is_not_a_free_fusion():
    # One use still requires a stored product. An epilogue on the other
    # use would then have to pay for an additional matrix multiplication.
    for expr, shape, trials in (
        ("X @ W + (X @ W + b)", _problem(), 1),
        (EXPR, _problem(4096, 4096, 4096), 3),
    ):
        report = _search(512, expr, shape)
        assert report["egraph_stats"]["schedule_search"]["trials"] == trials
        assert report["discovered"] == report["baseline"]
        assert not report["egraph_stats"]["schedule_search"]["selected_alternative"]


def test_raw_value_can_coexist_with_one_recomputed_epilogue():
    result = _search(1, "X @ W + (X @ W + b)", _problem(512, 4, 512))
    base, chosen = result["baseline"], result["discovered"]
    assert chosen["kernels"] == base["kernels"] == 3
    assert chosen["flops"] - base["flops"] == 2 * 512 * 4 * 512
    assert base["hbm_bytes"] - chosen["hbm_bytes"] == 2 * (512 * 512 - 2 * 512 * 4)
    assert chosen["steps"][2]["action"] == "compute"
    assert chosen["steps"][4]["action"] == "epilogue"


def test_no_word_size_or_exponential_allocation_for_a_small_budget():
    ts = _problem()
    branches = []
    for i in range(70):
        ts[f"b{i}"] = ts["b"]
        branches.append(f"(X @ W + b{i})")
    report = _search(1, " + ".join(branches), ts)
    search = report["egraph_stats"]["schedule_search"]
    assert search["trials"] == 1 and search["stop"] == "trial_limit"
    assert len(report["discovered"]["steps"]) == len(report["selected_dag"]["terms"])


def test_reconsider_a_single_consumer_when_a_fused_recipe_is_expensive():
    with pl.use_config(
        {
            "catalogs": {
                "egraph_costs": {
                    "bias_add": {
                        "traffic": "1e10 if fused else 2 * out * item + width * rhs_item"
                    }
                }
            }
        }
    ):
        result = _search(1, "X @ W + b")
    assert result["baseline"]["kernels"] == 1
    assert result["discovered"]["kernels"] == 2
    assert result["discovered"]["wall_us"] < result["baseline"]["wall_us"]


def test_placement_budget_is_shared_across_reassociations():
    tensors = {**_problem(), "A": {"shape": [64, 64]}}
    expr = "(X @ W @ A + b) + (X @ W @ A + c)"
    for limit in (4, 9, 32):
        report = _search(limit, expr, tensors)
        stats = report["egraph_stats"]
        assignments = stats["joint_search"]["scored"]
        assert assignments == 3
        # Two placement decisions at each root, excluding its default.
        # The local solution is one of the assignments, not a fourth one.
        assert stats["schedule_search"]["trials"] == min(3 * assignments, limit)
        assert stats["schedule_search"]["complete"] is (limit >= 3 * assignments)


def test_incomplete_graph_search_does_not_certify_all_schedules():
    report = _search(32, "(W.T @ X.T).T + b", max_joint_trials=0)
    search = report["egraph_stats"]["schedule_search"]
    assert search["stop"] == "assignment_incomplete" and not search["complete"]
    report = _search(32, "(W.T @ X.T).T + b")
    search = report["egraph_stats"]["schedule_search"]
    assert search["trials"] == 1 and search["complete"]
    with pytest.raises(ConfigError, match="max_schedule_trials"):
        _search(-1)
