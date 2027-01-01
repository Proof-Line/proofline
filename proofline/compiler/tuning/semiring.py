"""Project scan decisions, not unrelated scaffolds, into the tuning catalog."""

from __future__ import annotations

from typing import Any

from proofline.compiler.tuning.recipes import recipe
from proofline.compiler.tuning.semantic import TuningQuery
from proofline.discovery.recurrence import evaluate_recurrence
from proofline.discovery.stability import _norm_dtype, check_algebraic_stability

Record = dict[str, Any]


def _online(report: Record, direct: Record) -> list[Record]:
    prefix = f"monoid_{report['op_kind']}"
    return [
        recipe(
            f"{prefix}_naive",
            "multi_pass_naive",
            "multi_pass",
            report["naive_wall_us"],
            direct,
            {"model": "online_monoid", "passes": report["naive_hbm_passes"]},
        ),
        recipe(
            f"{prefix}_online_single_pass",
            "online_associative_monoid",
            "single_pass",
            report["online_wall_us"],
            report["stability"],
            {"model": "online_monoid", "passes": report["online_hbm_passes"]},
            reasons=() if report["associative"] else ("ASSOCIATIVITY_SAMPLE_FAILED",),
        ),
    ]


def _nonlinear(report: Record, direct: Record) -> list[Record]:
    plan = report["launch_plan"]
    modes = {row["regime"]: row for row in plan["regimes"]}
    rows = []
    for launch in dict.fromkeys(("eager_triton_python", plan["recommended_regime"])):
        eager = launch == "eager_triton_python"
        basis = {"model": "nonlinear", "depth": report["serial_depth_steps"]}
        if launch == "persistent_megakernel":
            basis["scratch_bytes"] = report["persistent_scratch_bytes"]
        rows.append(
            recipe(
                "nonlinear_seq_eager" if eager else f"nonlinear_{launch}",
                "sequential_eager" if eager else launch,
                launch,
                modes[launch]["total_wall_us"],
                direct,
                basis,
            )
        )
    return rows


def _scan(report: Record, direct: Record) -> list[Record]:
    rows = []
    for option in report["algorithms"]:
        name = option["algorithm"]
        scheme = option["scheme"]
        serial = scheme == "sequential"
        reasons = []
        if not option["feasible"]:
            reasons.append("INFEASIBLE_SCAN")
        if not serial and not report["associative"]:
            reasons.append("ASSOCIATIVITY_SAMPLE_FAILED")
        coordinates = {}
        if scheme == "chunkwise_ssd":
            coordinates["optimal_chunk_size"] = report["optimal_chunk_size"]
        rows.append(
            recipe(
                f"semiring_{name}",
                name,
                option["launch_mode"] or scheme,
                option["wall_us"],
                direct if serial else report["stability"],
                {
                    "model": scheme,
                    "depth": option["depth"],
                    "scratch_bytes": option["scratch_bytes"],
                },
                coordinates=coordinates,
                reasons=tuple(reasons),
            )
        )
    return rows


def recurrence_offers(
    query: TuningQuery,
) -> tuple[Record, float, list[Record], list[Record]]:
    """First row in each family is the serial or multi-pass reference."""
    dtype = _norm_dtype(query.dtype)
    report = evaluate_recurrence(
        query.operation, query.target, dtype, emit_scaffold=False
    )
    direct = check_algebraic_stability("direct", dtype)
    if query.operation.family == "online_monoid":
        rows = _online(report, direct)
    elif query.operation.family == "nonlinear_recurrence":
        rows = _nonlinear(report, direct)
    else:
        rows = _scan(report, direct)
    return (
        report,
        rows[0]["predicted_wall_us"],
        [row for row in rows if not row.get("prune_reasons")],
        [row for row in rows if row.get("prune_reasons")],
    )
