"""What counts as a solution, independently of which engine searches for one."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, get_args

from proofline._revision import revision
from proofline._utils import strict_float, strict_int

Objective = Literal["latency_us", "workspace_bytes", "throughput_per_s", "cost_usd"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationContract:
    """Finite output error: abs(actual - reference) <= atol + rtol * abs(reference)."""

    atol: float = 0.0
    rtol: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "atol", strict_float(self.atol, "atol", min_val=0))
        object.__setattr__(self, "rtol", strict_float(self.rtol, "rtol", min_val=0))


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizationLimits:
    """Requirements on the resulting implementation, not on the optimizer."""

    max_workspace_bytes: int | None = None
    max_latency_us: float | None = None
    max_live_intermediate_bytes: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_workspace_bytes", "max_live_intermediate_bytes"):
            size = getattr(self, name)
            if size is not None:
                object.__setattr__(self, name, strict_int(size, name, min_val=0))
        if self.max_latency_us is not None:
            time = strict_float(self.max_latency_us, "max_latency_us", min_val=0)
            object.__setattr__(self, "max_latency_us", time)

    def live_intermediate_exclusion(self, peak_bytes: float | None) -> str | None:
        """Screen the logical schedule, independent of any runtime workspace."""
        limit = self.max_live_intermediate_bytes
        if limit is None:
            return None
        if peak_bytes is None:
            return "live_intermediate_unknown"
        strict_float(peak_bytes, "logical_peak_bytes", min_val=0)
        return "live_intermediate_above_limit" if peak_bytes > limit else None


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchBudget:
    """Run limits. Zero disables a resource; None leaves it to the local solver."""

    max_candidates: int | None = None
    max_trials: int | None = None
    gpu_seconds: float | None = None
    cost_usd: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_candidates", "max_trials"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, strict_int(value, name, min_val=0))
        for name in ("gpu_seconds", "cost_usd"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, strict_float(value, name, min_val=0))


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizationProblem:
    """A content-addressed query. The calling adapter owns the referenced objects.

    Each domain member identifies one bound input/state specification, not a
    sample claiming to cover every possible value. A case may be shared by
    multiple studies, even when the objectives or budgets differ.
    """

    program_revision: str
    domain: tuple[str, ...]
    constraint_revision: str
    semantics: ObservationContract = ObservationContract()
    objective: Objective = "latency_us"
    limits: OptimizationLimits = OptimizationLimits()
    budget: SearchBudget = SearchBudget()

    def __post_init__(self) -> None:
        if not isinstance(self.domain, (tuple, list)) or not self.domain:
            raise ValueError("domain must contain at least one workload revision")
        for key in (self.program_revision, self.constraint_revision, *self.domain):
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Each revision must be a nonempty string")
        if len(set(self.domain)) != len(self.domain):
            raise ValueError("Duplicate workload revision in domain")
        # Order is useful for presentation, but has no meaning in a set of inputs.
        object.__setattr__(self, "domain", tuple(sorted(self.domain)))
        if self.objective not in get_args(Objective):
            raise ValueError(f"Unknown optimization objective: {self.objective!r}")
        for value, kind in (
            (self.semantics, ObservationContract),
            (self.limits, OptimizationLimits),
            (self.budget, SearchBudget),
        ):
            if not isinstance(value, kind):
                raise TypeError(f"Expected {kind.__name__}")

    @property
    def revision(self) -> str:
        """A budget change affects search, not what constitutes a solution."""
        limits = asdict(self.limits)
        # Preserve the existing problem wire identity unless the cap is set.
        if self.limits.max_live_intermediate_bytes is None:
            del limits["max_live_intermediate_bytes"]
        return revision(
            "problem",
            {
                "program": self.program_revision,
                "domain": self.domain,
                "machine": self.constraint_revision,
                "semantics": asdict(self.semantics),
                "objective": self.objective,
                "limits": limits,
            },
        )

    @property
    def search_revision(self) -> str:
        return revision(
            "search", {"problem": self.revision, "budget": asdict(self.budget)}
        )
