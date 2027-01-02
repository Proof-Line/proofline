"""Content-addressed proposals and scoped observations, not execution authority."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from typing import Any, Literal, get_args

from proofline._revision import revision
from proofline.optimization.problem import OptimizationProblem

Stage = Literal["algorithm", "schedule", "implementation"]
EvidenceKind = Literal[
    "formal_proof",
    "algebraic_proof",
    "exhaustive",
    "sample",
    "counterexample",
    "unknown",
    "estimate",
    "bound",
    "static",
    "compiled",
    "measured_cpu",
    "measured_gpu",
    "reported",
]


@dataclass(frozen=True, slots=True, init=False)
class FrozenFacts:
    """A portable snapshot of structured data. Readers receive their own copy."""

    _json: str

    def __init__(self, facts: Mapping[str, Any]) -> None:
        if not isinstance(facts, Mapping):
            raise TypeError("Expected a mapping of facts")

        # JSON silently stringifies integer keys. Refuse ambiguous snapshots.
        def check_keys(value: Any) -> None:
            if isinstance(value, dict):
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise TypeError("Fact keys must be strings")
                    check_keys(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    check_keys(item)

        record = dict(facts)
        check_keys(record)
        encoded = json.dumps(
            record, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        object.__setattr__(self, "_json", encoded)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._json)


def _name(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {label}")


@dataclass(frozen=True, slots=True, kw_only=True)
class ScopedEvidence:
    """One claim about one subject. Its label is not a checked certificate."""

    stage: Stage
    subject_revision: str
    claim: str
    kind: EvidenceKind
    method: str
    details: FrozenFacts
    context_revision: str | None = None

    def __post_init__(self) -> None:
        if self.stage not in get_args(Stage) or self.kind not in get_args(EvidenceKind):
            raise ValueError("Unknown evidence stage or kind")
        _name(self.subject_revision, "subject revision")
        _name(self.claim, "claim")
        _name(self.method, "method")
        if not isinstance(self.details, FrozenFacts):
            raise TypeError("Expected frozen evidence details")
        if self.context_revision is not None:
            _name(self.context_revision, "context revision")
        if self.kind in ("compiled", "measured_cpu", "measured_gpu"):
            if self.stage != "implementation" or self.context_revision is None:
                raise ValueError(
                    "Builds and measurements require an implementation and context"
                )
        if (
            self.kind in ("exhaustive", "sample", "counterexample")
            and not self.context_revision
        ):
            raise ValueError("Identify the checked input domain or witness context")

    @property
    def revision(self) -> str:
        return revision("evidence", self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "details": self.details.to_dict()}

    def matches(
        self, candidate: OptimizationCandidate, *, context_revision: str | None = None
    ) -> bool:
        """Structural applicability only. Never silently widen an observed domain."""
        return (
            candidate.subject(self.stage) == self.subject_revision
            and self.context_revision == context_revision
        )


@dataclass(frozen=True, kw_only=True)
class OptimizationCandidate:
    """A derivation for a particular workload and computation boundary.

    The algorithm, its physical schedule and its concrete entry are separate
    subjects. A new body invalidates a compilation, not a proof of the same
    sum identity. A new schedule invalidates the old timing prediction.
    """

    problem: OptimizationProblem
    workload_revision: str
    boundary: FrozenFacts
    precision: str
    origin: str
    derivation: FrozenFacts
    backend: str
    schedule: FrozenFacts
    entry_point: str | None = None
    source: str | None = field(default=None, repr=False)
    parents: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    open_questions: tuple[str, ...] = ()
    evidence: tuple[ScopedEvidence, ...] = ()

    def __post_init__(self) -> None:
        if self.workload_revision not in self.problem.domain:
            raise ValueError("Candidate workload is outside the problem domain")
        for label in ("origin", "precision", "backend"):
            _name(getattr(self, label), label)
        for facts in (self.boundary, self.derivation, self.schedule):
            if not isinstance(facts, FrozenFacts):
                raise TypeError("Expected frozen candidate facts")
        for label in ("parents", "conditions", "open_questions"):
            values = getattr(self, label)
            if not isinstance(values, tuple):
                raise TypeError(f"Expected a tuple of {label}")
            for value in values:
                _name(value, label)
        if self.entry_point is not None:
            _name(self.entry_point, "entry point")
        if self.source is not None:
            _name(self.source, "source")
        if not isinstance(self.evidence, tuple):
            raise TypeError("Expected a tuple of evidence records")
        for item in self.evidence:
            if item.subject_revision != self.subject(item.stage):
                raise ValueError(f"Stale {item.stage} evidence")

    @cached_property
    def comparison_revision(self) -> str:
        """The same problem can contain non-comparable subcomputations."""
        return revision(
            "comparison",
            (
                self.problem.revision,
                self.workload_revision,
                self.boundary.to_dict(),
            ),
        )

    @cached_property
    def algorithm_revision(self) -> str:
        return revision(
            "algorithm",
            (
                self.problem.program_revision,
                self.workload_revision,
                self.boundary.to_dict(),
                asdict(self.problem.semantics),
                self.precision,
                self.derivation.to_dict(),
            ),
        )

    @cached_property
    def schedule_revision(self) -> str:
        return revision(
            "schedule",
            (
                self.algorithm_revision,
                self.problem.constraint_revision,
                self.backend,
                self.schedule.to_dict(),
                self.conditions,
            ),
        )

    @cached_property
    def implementation_revision(self) -> str | None:
        if self.source is None or self.entry_point is None:
            return None
        return revision(
            "implementation", (self.schedule_revision, self.entry_point, self.source)
        )

    def subject(self, stage: Stage) -> str | None:
        if stage == "algorithm":
            return self.algorithm_revision
        if stage == "schedule":
            return self.schedule_revision
        if stage == "implementation":
            return self.implementation_revision
        raise ValueError(f"Unknown stage: {stage!r}")

    @cached_property
    def revision(self) -> str:
        """Stable across new evidence, unresolved questions and budget changes."""
        return revision(
            "candidate",
            (
                self.comparison_revision,
                self.origin,
                self.parents,
                self.schedule_revision,
                self.entry_point,
                self.source,
            ),
        )

    def record(
        self,
        stage: Stage,
        claim: str,
        kind: EvidenceKind,
        method: str,
        details: Mapping[str, Any],
        *,
        context_revision: str | None = None,
    ) -> OptimizationCandidate:
        subject = self.subject(stage)
        if subject is None:
            raise ValueError(
                "Evidence needs an identified implementation and entry point"
            )
        item = ScopedEvidence(
            stage=stage,
            subject_revision=subject,
            claim=claim,
            kind=kind,
            method=method,
            details=FrozenFacts(details),
            context_revision=context_revision,
        )
        if item in self.evidence:
            return self
        return replace(self, evidence=(*self.evidence, item))

    def variant(self, **changes: Any) -> OptimizationCandidate:
        """Fork the proposal, retaining only observations of unchanged subjects."""
        child = replace(self, parents=(self.revision,), evidence=(), **changes)
        retained = tuple(
            item
            for item in self.evidence
            if child.subject(item.stage) == item.subject_revision
        )
        return replace(child, evidence=retained)
