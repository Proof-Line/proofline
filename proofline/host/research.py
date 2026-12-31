"""A local research notebook over one engine-issued set of comparable offers."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from proofline._utils import strict_bool, strict_int
from proofline.compiler.forge.einsum import MATRIX_ENTRY
from proofline.host.experiment_plan import cpu_entry, plan_experiments
from proofline.host.models import load_source_file
from proofline.optimization.experiments import LOCAL, Allowance, TrialQuote

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from types import ModuleType

    from proofline.host.study import OptimizationStudy, ProposalSource
    from proofline.host.workload import WorkloadAxes
    from proofline.optimization.candidate import (
        FrozenFacts,
        OptimizationCandidate,
        ScopedEvidence,
    )


class OptimizationResearch:
    """Resolve IDs in the local study, never import a submitted source artifact."""

    def __init__(
        self, study: OptimizationStudy, axes: WorkloadAxes | None, via: ProposalSource
    ) -> None:
        offers = study.propose(axes, via=via)
        self._config = study.engine.config
        self._candidate_limit = study._candidate_limit()
        self._machine = study.engine.constraints
        self._problem = study.problem
        # A detached constraint image can carry no price. Do not turn its
        # zero placeholder into a claim that execution is free.
        self._hourly_usd = study.engine.device.hourly_usd or None
        self._remaining = Allowance.start(study.problem.budget)
        self._gpu = study.engine.device.vendor != "cpu"
        self._reserved: set[str] = set()
        self._used = 0
        self._profiles: dict[str, FrozenFacts] = {}
        self._active_profile: FrozenFacts | None = None
        self._offers = {item.revision: item for item in offers}
        if len({item.comparison_revision for item in offers}) > 1:
            raise ValueError("The proposed work boundaries differ")

    @property
    def ids(self) -> tuple[str, ...]:
        """Initial model rank order, followed by accepted edits in insertion order."""
        return tuple(self._offers)

    def inspect(self, candidate_id: str) -> OptimizationCandidate:
        """Read one proposal with its source, decision inputs and current evidence."""
        if candidate_id not in self._offers:
            raise ValueError("Unknown candidate in this study")
        return self._offers[candidate_id]

    def evidence(self, evidence_id: str) -> ScopedEvidence:
        """Expand just one observation without returning generated source."""
        for candidate in self._offers.values():
            for item in candidate.evidence:
                if item.revision == evidence_id:
                    return item
        raise ValueError("Unknown evidence in this study")

    def explain(
        self, candidate_id: str, *, profile_id: str | None = None
    ) -> dict[str, Any]:
        """Return one decision card and the most sensitive modeled assumptions."""
        from proofline.host.research_explain import explain

        candidate = self.inspect(candidate_id)
        price = self.estimate(candidate_id, profile_id=profile_id)
        return explain(candidate, self._machine, price, self._remaining.trials)

    def transform(
        self, candidate_id: str, *, joins: Sequence[Sequence[int | str]]
    ) -> OptimizationCandidate:
        """Try a binary contraction order, optionally specifying intermediate axes.

        Inputs are numbered from zero. Join i produces operand n+i. Repeat
        proposals return the existing eager tree, including its observations.
        """
        from proofline.config import use_config
        from proofline.host.proposals import transform_contraction

        parent = self.inspect(candidate_id)
        with use_config(self._config):
            result = transform_contraction(
                parent, self._machine, joins, self._offers, self._candidate_limit
            )
        self._offers[result.revision] = result
        return result

    def estimate(
        self, candidate_id: str, *, profile_id: str | None = None
    ) -> dict[str, Any]:
        """Read the original target price or reprice demand on a measured local CPU."""
        from proofline.host.research_reports import cpu_estimate, estimate

        candidate = self.inspect(candidate_id)
        if profile_id is None:
            return estimate(candidate, self._hourly_usd)
        if profile_id not in self._profiles:
            raise ValueError("Unknown CPU profile in this study")
        return cpu_estimate(candidate, self._profiles[profile_id])

    def profile_cpu(self, *, gemm_n: int) -> dict[str, Any]:
        """Spend a local trial to measure rates for subsequent CPU experiments."""
        from proofline.config import use_config
        from proofline.experiments.contractions import probe_cpu

        n = strict_int(gemm_n, "gemm_n", min_val=1)
        if not any(cpu_entry(item) for item in self._offers.values()):
            raise ValueError("No supported local CPU entry in this study")
        self._start_local()
        with use_config(self._config):
            profile = probe_cpu(n)
        report = profile.to_dict()
        self._profiles[report["profile_id"]] = profile
        self._active_profile = profile
        return report

    def compare(self, *, context_revision: str | None = None) -> dict[str, Any]:
        """Rank the model shortlist or timings from one explicit CPU sample context."""
        from proofline.host.research_reports import compare

        return compare(
            self._problem,
            tuple(self._offers.values()),
            self._hourly_usd,
            context_revision,
        )

    def learn(self, *, context_revision: str) -> dict[str, Any]:
        """Fit and apply local residuals in one exact profiled CPU context."""
        from proofline.config import use_config
        from proofline.host.research_feedback import learn

        observed = self.compare(context_revision=context_revision)
        profile = self._profiles.get(observed["profile_id"])
        if profile is None:
            raise ValueError("Feedback requires a CPU profile from before the trial")
        with use_config(self._config):
            return learn(self._problem, self._offers, profile, observed)

    def propose(
        self,
        limit: int = 1,
        *,
        context_revision: str | None = None,
        quotes: Mapping[str, TrialQuote] | None = None,
        reserve: bool = False,
    ) -> dict[str, Any]:
        """Preview local experiments or allocate quoted target trials.

        Explicit target reservations debit their full caps before handoff.
        They do not submit work or enter observations. Local trials are
        always charged by verify/execute, never by a preview.
        """
        strict_bool(reserve, "reserve")
        if reserve and quotes is None:
            raise ValueError("Only quoted target experiments can be reserved")
        if context_revision is None:
            comparison = self.compare()
        else:
            from proofline.experiments.contractions import require_cpu_environment

            if quotes is not None:
                raise ValueError("CPU predictions apply only to local CPU experiments")
            comparison = self.learn(context_revision=context_revision)
            if not comparison["trial"]["iters"]:
                raise ValueError("Select a context with a timing window")
            profile = self._profiles[comparison["profile_id"]]
            if profile is not self._active_profile:
                raise ValueError("The timing context needs the active profile")
            require_cpu_environment(profile)
        report, remaining = plan_experiments(
            self._offers,
            comparison,
            self._remaining,
            limit,
            quotes=quotes,
            gpu=self._gpu,
            reserved=self._reserved,
        )
        if reserve:
            self._reserved.update(item["candidate_id"] for item in report["proposed"])
            self._remaining = remaining
        return {**report, "reserved": reserve and bool(report["proposed"])}

    @property
    def trials_used(self) -> int:
        """Count started executions in this session, including failed attempts."""
        return self._used

    def _start_local(self) -> None:
        self._remaining = self._remaining.debit(LOCAL)
        self._used += 1

    def verify(self, candidate_id: str, *, seed: int = 0) -> OptimizationCandidate:
        """Check a fresh CPU sample without recording timing."""
        return self._trial(candidate_id, seed, 0, 0)

    def execute(
        self, candidate_id: str, *, seed: int = 0, warmup: int, iters: int
    ) -> OptimizationCandidate:
        """Time the generated entry on CPU, checking every call."""
        count = strict_int(iters, "iters", min_val=1)
        return self._trial(candidate_id, seed, warmup, count)

    def _trial(
        self, candidate_id: str, seed: int, warmup: int, iters: int
    ) -> OptimizationCandidate:
        from proofline.experiments.contractions import CpuTrial, run_tree

        candidate = self.inspect(candidate_id)
        if not cpu_entry(candidate):
            raise ValueError("Local execution requires a generated Torch contraction")
        trial = CpuTrial(seed, warmup, iters)
        self._start_local()
        with _generated_module(candidate) as module:
            updated = run_tree(module, candidate, trial, profile=self._active_profile)
        self._offers[candidate_id] = updated
        return updated

    def inspect_build(self, candidate_id: str) -> OptimizationCandidate:
        """Add compiled resource facts, without treating them as runtime evidence."""
        from proofline.compiler.forge.offline import inspect_matrix

        candidate = self.inspect(candidate_id)
        if candidate.entry_point != MATRIX_ENTRY:
            raise ValueError(
                "Offline inspection currently requires a Triton contraction"
            )
        with _generated_module(candidate) as module:
            updated = inspect_matrix(module, candidate, self._machine)
        self._offers[candidate_id] = updated
        return updated


@contextmanager
def _generated_module(candidate: OptimizationCandidate) -> Iterator[ModuleType]:
    """Keep the trusted source file alive for JIT inspection; discard it afterwards."""
    if not candidate.source or not candidate.entry_point:
        raise ValueError("The candidate needs a generated implementation")
    with TemporaryDirectory(prefix="proofline-study-") as directory:
        path = Path(directory) / "implementation.py"
        path.write_text(candidate.source, encoding="utf-8", newline="\n")
        module = load_source_file(str(path))
        if not callable(getattr(module, candidate.entry_point, None)):
            raise ValueError("Missing generated entry point")
        yield module
