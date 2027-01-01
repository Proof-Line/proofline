"""Separate package demonstrations from evidence about a selected tensor expression."""

from __future__ import annotations

import pytest

import proofline as pl
from proofline.config import use_config
from proofline.discovery import witnesses


def test_presets_compare_the_selected_operators_not_only_a_known_identity(monkeypatch):
    report = pl.discover_egraph_rewrites("norm_linear_chain", "h100")
    assert report["numerical_equivalence_witness"]["scope"] == "preset_example"
    sample = report["extraction_witness"]
    assert sample["scope"] == "synthetic_tensor_identity"
    assert sample["verified"] and sample["seed"] == 101
    assert sample["reference_revision"] == report["baseline_dag"]["revision"]
    assert sample["selected_revision"] == report["selected_dag"]["revision"]
    assert sample["reference_revision"] != sample["selected_revision"]

    # Omit only the absorbed scale in the evaluator. An independent package
    # demonstration would continue to pass for this broken extraction.
    evaluate = witnesses._eval_enode_concrete

    def missing_scale(index, nodes, *args, **kwargs):
        if nodes[index].op == "scale_rows":
            index = nodes[index].children[1]
        return evaluate(index, nodes, *args, **kwargs)

    monkeypatch.setattr(witnesses, "_eval_enode_concrete", missing_scale)
    broken = pl.discover_egraph_rewrites("norm_linear_chain", "h100")
    assert broken["numerical_equivalence_witness"]["verified"] is True
    assert broken["extraction_witness"]["verified"] is False
    assert broken["extraction_witness"]["max_abs_diff_fp64"] > 0.01
    assert "selected DAG: verified=False" in pl.format_discover_report(broken)

    with use_config({"catalogs": {"algebra": {"egraph": {"enabled_rules": []}}}}):
        same = pl.discover_egraph_rewrites("norm_linear_chain", "h100")
    assert same["extraction_witness"]["verified"] is True
    assert same["selected_dag"]["revision"] == sample["reference_revision"]


def test_template_demos_have_numerical_results_even_without_a_dag_interpreter():
    for preset in ("conv_winograd_stability", "strassen_check"):
        report = pl.discover_egraph_rewrites(preset, "h100")
        example = report["numerical_equivalence_witness"]
        assert example["verified"] and example["max_abs_diff_fp64"] < 1e-12
        assert example["scope"] == "preset_example"
    conv = pl.discover_egraph_rewrites("conv_winograd_stability", "h100", kernel_size=7)
    assert conv["extraction_witness"]["verified"] is None
    assert "3x3" in conv["numerical_equivalence_witness"]["witness"]
    off = pl.discover_egraph_rewrites("mla_decode", verify_numeric=False)
    assert off["extraction_witness"]["verified"] is None
    assert off["numerical_equivalence_witness"]["verified"] is None


def test_non_square_kronecker_extraction_has_a_real_dense_reference():
    report = pl.discover_egraph_from_expr(
        "Kronecker(A, B, X)",
        {"A": {"shape": [45, 64]}, "B": {"shape": [16, 32]}, "X": {"shape": [32, 64]}},
        "h100",
    )
    assert report["extraction_witness"]["verified"]
    assert report["baseline_dag"]["revision"] != report["selected_dag"]["revision"]
    assert report["extraction_witness"] == report["numerical_equivalence_witness"]


def test_unused_symbols_and_declaration_order_do_not_change_extraction_sample():
    tensors = {
        "X": {"shape": [48, 32]},
        "A": {"shape": [32, 48]},
        "B": {"shape": [48, 32]},
    }
    extra = {"unused": {"shape": [2] * 20}, **dict(reversed(tensors.items()))}
    expected = pl.discover_egraph_from_expr("(X @ A) @ B", tensors, "h100")
    actual = pl.discover_egraph_from_expr("(X @ A) @ B", extra, "h100")
    assert actual["extraction_witness"]["verified"]
    assert actual["extraction_witness"] == expected["extraction_witness"]


def test_nonfinite_value_cannot_hide_behind_an_equal_first_element():
    with pytest.raises(ValueError, match="finite"):
        witnesses._nd_max_diff([1.0, 1.0], [1.0, float("nan")])
