"""Recheck saved trees independently of solver prices, ordering and budgets."""

import json

import pytest

import proofline as pl


def _steps():
    return [
        {"pair": ["ab", "bc"], "inputs": ["t0", "t1"], "out_var": "x", "out": "abc"},
        {"pair": ["abc", "bd"], "inputs": ["x", "t2"], "out_var": "out", "out": "acd"},
    ]


def test_all_factors_must_be_consumed_once() -> None:
    with pytest.raises(ValueError, match="single final factor"):
        pl.verify_contraction_tree("ab,bc,bd->acd", _steps()[:1])
    with pytest.raises(ValueError, match="factor operation"):
        pl.verify_contraction_tree("ab,bc,bd->acd", [None])


def test_sum_over_a_shared_axis_must_wait_for_its_last_factor() -> None:
    steps = _steps()
    certificate = pl.verify_contraction_tree("ab,bc,bd->acd", steps)
    assert certificate["summed_indices"] == ["", "b"]
    steps[0]["out"] = steps[1]["pair"][0] = "ac"
    with pytest.raises(ValueError, match="index 'b' is still needed"):
        pl.verify_contraction_tree("ab,bc,bd->acd", steps)


@pytest.mark.parametrize(
    ("step", "change", "reason"),
    [
        (0, {"inputs": ["t0", "t0"]}, "not live"),
        (0, {"pair": ["ba", "bc"]}, "axis order"),
        (0, {"out": "abcq"}, "new index"),
        (0, {"out": "abcc"}, "subscripts"),
        (0, {"out_var": "t2"}, "fresh"),
        (0, {"out": "bc"}, "still needed"),
        (1, {"out": "adc"}, "output order"),
        (1, {"out_var": "x"}, "fresh"),
    ],
)
def test_invalid_tree_is_not_an_algebraic_certificate(step, change, reason) -> None:
    steps = _steps()
    steps[step].update(change)
    with pytest.raises(ValueError, match=reason):
        pl.verify_contraction_tree("ab,bc,bd->acd", steps)


@pytest.mark.parametrize(
    "equation", ["ii->i", "ii,jj->", "ij->ji", "ij,jk,kl->l", "aa,ab,bc,cd->da"]
)
def test_certificate_survives_json_and_is_independent_of_cost(equation) -> None:
    sizes = {axis: 5 for axis in equation if axis.isalpha()}
    report = pl.solve_einsum_and_hbl_io(equation, sizes, "h100", verify_z3=False)
    for key in ("left_to_right_baseline", "flop_optimal_tree", "hardware_optimal_tree"):
        path = json.loads(json.dumps(report[key]))
        path["steps"][0]["wall_us"] = 999
        checked = pl.verify_contraction_tree(equation, path["steps"])
        assert checked["scope"] == "real_sum_product"
        assert path["algebraic_certificate"] == checked
