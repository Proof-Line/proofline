"""Allocate experiments, not deployments. Quotes are caps, not measurements."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from proofline._utils import strict_float, strict_int
from proofline.optimization.problem import SearchBudget


@dataclass(frozen=True, slots=True, kw_only=True)
class TrialQuote:
    """Maximum resources for one attempt, including preparation and checks."""

    gpu_seconds: float
    cost_usd: float

    def __post_init__(self) -> None:
        for name in ("gpu_seconds", "cost_usd"):
            value = strict_float(getattr(self, name), name, min_val=0)
            object.__setattr__(self, name, value)


LOCAL = TrialQuote(gpu_seconds=0, cost_usd=0)


@dataclass(frozen=True, slots=True)
class Allowance:
    """Immutable balance. Debit decimal quotes exactly, never with an epsilon."""

    trials: int | None
    gpu_seconds: Fraction | None
    cost_usd: Fraction | None

    @classmethod
    def start(cls, budget: SearchBudget) -> Allowance:
        def cap(value: float | None) -> Fraction | None:
            return None if value is None else Fraction(str(value))

        return cls(budget.max_trials, cap(budget.gpu_seconds), cap(budget.cost_usd))

    def as_dict(self) -> dict[str, int | float | None]:
        return {
            "trials": self.trials,
            "gpu_seconds": None
            if self.gpu_seconds is None
            else float(self.gpu_seconds),
            "cost_usd": None if self.cost_usd is None else float(self.cost_usd),
        }

    def blockers(self, quote: TrialQuote) -> list[str]:
        reasons = []
        if self.trials == 0:
            reasons.append("trial_budget")
        if (
            self.gpu_seconds is not None
            and Fraction(str(quote.gpu_seconds)) > self.gpu_seconds
        ):
            reasons.append("gpu_seconds_budget")
        if self.cost_usd is not None and Fraction(str(quote.cost_usd)) > self.cost_usd:
            reasons.append("cost_usd_budget")
        return reasons

    def debit(self, quote: TrialQuote) -> Allowance:
        failures = self.blockers(quote)
        if failures:
            raise ValueError("Trial budget exhausted: " + ", ".join(failures))
        return Allowance(
            None if self.trials is None else self.trials - 1,
            None
            if self.gpu_seconds is None
            else self.gpu_seconds - Fraction(str(quote.gpu_seconds)),
            None
            if self.cost_usd is None
            else self.cost_usd - Fraction(str(quote.cost_usd)),
        )

    def share(self, quote: TrialQuote, slots: int) -> Fraction:
        """Largest fraction of a scarce resource consumed by this one trial."""
        count = slots if self.trials is None else min(slots, self.trials)
        shares = [Fraction(1, count)]
        if self.gpu_seconds:
            shares.append(Fraction(str(quote.gpu_seconds)) / self.gpu_seconds)
        if self.cost_usd:
            shares.append(Fraction(str(quote.cost_usd)) / self.cost_usd)
        return max(shares)


@dataclass(frozen=True, slots=True)
class Experiment:
    candidate_id: str
    quote: TrialQuote
    questions: frozenset[str]


def allocate(
    ranked: list[Experiment], allowance: Allowance, limit: int
) -> tuple[list[dict[str, Any]], dict[str, list[str]], Allowance]:
    """Greedy marginal coverage per resource share; model rank breaks ties.

    A question denotes one distinct uncertainty a trial could probe, not a
    claim of statistical independence or Shannon information. Diminishing
    returns apply inside the batch as well as across completed observations.
    """
    limit = min(len(ranked), strict_int(limit, "limit", min_val=1))
    selected: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = {}
    covered: set[str] = set()
    pending = {request.candidate_id: request for request in ranked}
    if len(pending) != len(ranked):
        raise ValueError("Duplicate candidate in experiment pool")
    while pending:
        slots = limit - len(selected)
        best = None
        best_score = Fraction(0)
        for key, request in pending.items():
            reasons = allowance.blockers(request.quote)
            gain = len(request.questions - covered)
            if not gain:
                reasons.append("no_new_questions")
            if reasons or not slots:
                excluded[key] = reasons or ["batch_full"]
                continue
            score = gain / allowance.share(request.quote, slots)
            if score > best_score:
                best, best_score = request, score
        if best is None:
            break
        selected.append(
            {
                "candidate_id": best.candidate_id,
                "quote": asdict(best.quote),
                "new_questions": sorted(best.questions - covered),
                "coverage_per_share": float(best_score),
            }
        )
        covered.update(best.questions)
        allowance = allowance.debit(best.quote)
        del pending[best.candidate_id]
    return selected, excluded, allowance
