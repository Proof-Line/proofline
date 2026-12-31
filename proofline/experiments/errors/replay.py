"""Check consistency of a locator report, not the provenance of its inputs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline.experiments.measurement.records import _finite_nonneg_num

Record = Mapping[str, Any]
PASS_CAUSES = ("NONE_PASSED", "WITHIN_TOLERANCE", "NONE", "PASS", "MATCH")


def comparison_fields(summary: Record, *, reference: bool) -> dict[str, Any]:
    """The two locator summaries expose different projections of the same metrics."""
    names = ("max_abs_diff", "max_rel_diff", "max_norm_violation")
    if reference:
        names += ("nan_count", "inf_count", "nonfinite_mismatch_count")
    return {"passed": bool(summary["passed"]), **{k: summary[k] for k in names}}


def _finite_match(leaf: Record) -> bool:
    if leaf.get("passed") is not True:
        return False
    counts = (
        "nan_count",
        "inf_count",
        "ref_nan_count",
        "ref_inf_count",
        "nonfinite_mismatch_count",
        "ref_finite_cand_nonfinite_count",
        "n_fail_finite",
        "fraction_failing",
    )
    if any(_finite_nonneg_num(leaf.get(name, 0)) != 0 for name in counts):
        return False
    violation = _finite_nonneg_num(leaf.get("max_norm_violation"))
    return (
        violation is not None
        and violation <= 1
        and _finite_nonneg_num(leaf.get("max_abs_diff")) is not None
        and _finite_nonneg_num(leaf.get("max_rel_diff")) is not None
    )


def _outputs(report: Record, summary: Record, *, reference: bool) -> bool:
    from proofline.experiments.errors.trees import _aggregate_witnesses

    prefix = "" if reference else "same_dtype_"
    leaves = report.get(prefix + "output_leaf_witnesses")
    if not isinstance(leaves, list) or not leaves:
        return False
    if any(not isinstance(w, Mapping) or not _finite_match(w) for w in leaves):
        return False
    combined = _aggregate_witnesses(leaves)
    expected = comparison_fields(combined, reference=reference)
    reported = summary.get("vs_fp32_ref" if reference else "vs_same_dtype")
    return (
        isinstance(reported, Mapping)
        and reported.get("passed") is True
        and reported == expected
        and report.get(prefix + "worst_output_witness") == combined["worst_witness"]
    )


def consistent_pass(report: Record) -> bool:
    """Require both numerical comparisons and repeat checks to agree.

    Forge also accepts a short diagnostic hint with only a passing cause.
    A partially populated detailed report is not that legacy hint.
    """
    summary = report.get("summary")
    if report.get("passed") is not True or not isinstance(summary, Mapping):
        return False
    if summary.get("primary_root_cause") not in PASS_CAUSES:
        return False
    if set(report) == {"passed", "summary"}:
        return (
            summary.keys() <= {"primary_root_cause", "primary_culprit_op"}
            and summary.get("primary_culprit_op") is None
        )

    from proofline.experiments.errors.static import static_issues

    static = report.get("static_ulp_cross_check")
    if static is not None and (
        not isinstance(static, Mapping) or any(static_issues(static))
    ):
        return False
    if report.get("ok") is not True or report.get("root_cause_attribution") != []:
        return False
    if not all(
        summary.get(name) is True
        for name in (
            "deterministic",
            "cand_fp32_deterministic",
            "baseline_deterministic",
            "baseline_low_deterministic",
            "fp32_promotion_passed",
        )
    ):
        return False
    if summary.get("shared_nonfinite_detected") is not False:
        return False
    if not isinstance(report.get("tolerances"), Mapping):
        return False
    if any(
        _finite_nonneg_num(report["tolerances"].get(k)) is None
        for k in ("atol", "rtol")
    ):
        return False
    if summary.get("fp32_promotion_tolerances") != report.get("tolerances"):
        return False
    return _outputs(report, summary, reference=True) and _outputs(
        report, summary, reference=False
    )
