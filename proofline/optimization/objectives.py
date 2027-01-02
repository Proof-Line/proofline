"""Screen one complete invocation, not an entire search or a serving queue."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from proofline._utils import strict_float
from proofline.optimization.problem import OptimizationProblem


@dataclass(frozen=True, slots=True, kw_only=True)
class EntryCost:
    """One cost basis. Do not complete a partial measurement with model facts."""

    latency_us: float | None
    workspace_bytes: float | None = None
    hourly_usd: float | None = None
    worst_us: float | None = None

    def __post_init__(self) -> None:
        for name in ("latency_us", "workspace_bytes", "hourly_usd", "worst_us"):
            value = getattr(self, name)
            if value is not None:
                strict_float(value, name, min_val=0)
        if self.worst_us is not None and (
            self.latency_us is None or self.worst_us < self.latency_us
        ):
            raise ValueError("The worst call must cover the reported latency")

    def assess(
        self, problem: OptimizationProblem, *, logical_peak_bytes: float | None = None
    ) -> dict[str, Any]:
        """Rank by typical time, but never hide a limit violation in its median."""
        time = self.latency_us
        values = {
            "latency_us": time,
            "workspace_bytes": self.workspace_bytes,
            "throughput_per_s": 1e6 / time if time else None,
            "cost_usd": (
                time / 3.6e9 * self.hourly_usd
                if time is not None and self.hourly_usd is not None
                else None
            ),
        }
        reasons = []
        checked = self.worst_us if self.worst_us is not None else time
        for name, value, limit in (
            ("workspace", self.workspace_bytes, problem.limits.max_workspace_bytes),
            ("latency", checked, problem.limits.max_latency_us),
        ):
            if limit is None:
                continue
            if value is None:
                reasons.append(f"{name}_unknown")
            elif value > limit:
                reasons.append(f"{name}_above_limit")
        score = values[problem.objective]
        # A static schedule property, not a measured cost or an allocator bound.
        schedule = {}
        if problem.limits.max_live_intermediate_bytes is not None:
            schedule["logical_storage"] = {
                "peak_bytes": logical_peak_bytes,
                "limit_bytes": problem.limits.max_live_intermediate_bytes,
            }
            reason = problem.limits.live_intermediate_exclusion(logical_peak_bytes)
            if reason:
                reasons.append(reason)
        if score is None:
            reasons.append("objective_unknown")
        return {
            **values,
            **schedule,
            "hourly_usd": self.hourly_usd,
            "worst_us": self.worst_us,
            "objective_value": score,
            "exclusions": reasons,
        }


def rank_entries(
    problem: OptimizationProblem, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Preserve unresolved ties and exclusions rather than declaring a winner."""
    ranked = sorted(
        (row for row in rows if not row["exclusions"]),
        key=lambda row: row["objective_value"],
        reverse=problem.objective == "throughput_per_s",
    )
    best = ranked[0]["objective_value"] if ranked else None
    return {
        "objective": problem.objective,
        "ranked_ids": [row["candidate_id"] for row in ranked],
        "best_ids": [
            row["candidate_id"] for row in ranked if row["objective_value"] == best
        ],
        "rows": rows,
    }
