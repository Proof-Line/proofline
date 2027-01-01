"""Bind a set of linked invocations once, then use the existing SDK operations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from proofline._utils import strict_bool
from proofline.config import use_config
from proofline.host.ir import SemanticInput
from proofline.host.kernels import site_dtype
from proofline.host.regions import all_sites, select_site
from proofline.host.workload import WorkloadAxes
from proofline.optimization.problem import (
    Objective,
    ObservationContract,
    OptimizationLimits,
    OptimizationProblem,
    SearchBudget,
)

if TYPE_CHECKING:
    from proofline.host.proposals import Shortlist
    from proofline.host.research import OptimizationResearch
    from proofline.optimization.candidate import OptimizationCandidate
    from proofline.sdk import Engine
    from proofline.semantics import RegionExecution


ProposalSource = Literal["kernel", "einsum"]


@dataclass(frozen=True, slots=True)
class SiteCase:
    """A resolved occurrence, not an operator family or an executable."""

    axes: WorkloadAxes
    region: int
    dtype: str
    workload_revision: str

    def options(self) -> dict[str, Any]:
        return {**self.axes.options(), "region": self.region, "dtype": self.dtype}


@dataclass(frozen=True, slots=True)
class OptimizationStudy:
    """Host-side inputs to a finite-domain problem. No execution on construction."""

    engine: Engine
    program: SemanticInput
    problem: OptimizationProblem
    cases: tuple[SiteCase, ...]

    def __post_init__(self) -> None:
        if self.program.revision != self.problem.program_revision:
            raise ValueError("Program revision differs from the problem")
        if self.engine.constraints.revision() != self.problem.constraint_revision:
            raise ValueError("Machine revision differs from the problem")
        cases = tuple(self.cases)
        if tuple(sorted(c.workload_revision for c in cases)) != self.problem.domain:
            raise ValueError("Cases differ from the problem domain")
        for case in cases:
            if self.program.site_revision(**case.options()) != case.workload_revision:
                raise ValueError("Case does not describe the bound program")
        object.__setattr__(self, "cases", cases)

    @classmethod
    def bind(
        cls,
        engine: Engine,
        program: SemanticInput,
        *,
        region: int | str | None,
        domain: Sequence[WorkloadAxes],
        dtype: str | None,
        semantics: ObservationContract,
        objective: Objective,
        limits: OptimizationLimits,
        budget: SearchBudget,
    ) -> OptimizationStudy:
        target = engine.constraints
        requested = engine.dtype if dtype is None else dtype
        if requested is not None and not isinstance(requested, str):
            raise TypeError("dtype must be a format name")
        cases: list[SiteCase] = []
        formats = target.layouts
        with use_config(engine.config):
            for axes in domain:
                if not isinstance(axes, WorkloadAxes):
                    raise TypeError("domain entries must be WorkloadAxes")
                site = select_site(all_sites(program, **axes.options()), region)
                precision = site_dtype(site, target, requested, "analysis")
                if precision not in formats:
                    raise ValueError(
                        f"Unknown format {precision!r} in constraint image"
                    )
                key = program.site_revision(site["id"], precision, **axes.options())
                cases.append(SiteCase(axes, site["id"], precision, key))

        problem = OptimizationProblem(
            program_revision=program.revision,
            domain=tuple(case.workload_revision for case in cases),
            constraint_revision=target.revision(),
            semantics=semantics,
            objective=objective,
            limits=limits,
            budget=budget,
        )
        return cls(engine, program, problem, tuple(cases))

    def case(self, axes: WorkloadAxes | None = None) -> SiteCase:
        if axes is None:
            if len(self.cases) != 1:
                raise ValueError("Choose one workload from this multi-case study")
            return self.cases[0]
        if not isinstance(axes, WorkloadAxes):
            raise TypeError("Expected WorkloadAxes")
        selected = axes.resolved()
        for case in self.cases:
            if case.axes.resolved() == selected:
                return case
        raise ValueError("Workload is outside the study domain")

    def _report(self, case: SiteCase, result: dict[str, Any]) -> dict[str, Any]:
        expected = {
            "semantic_revision": self.problem.program_revision,
            "binding_revision": self.program.binding_revision,
            "constraint_revision": self.problem.constraint_revision,
            "workload_revision": case.workload_revision,
        }
        for key, value in expected.items():
            if result.get(key) != value:
                raise ValueError(f"Study handoff changed {key}")
        return {**result, "problem_revision": self.problem.revision}

    def execution(
        self,
        axes: WorkloadAxes | None = None,
        *,
        waves: Sequence[Sequence[int]] | None = None,
    ) -> RegionExecution:
        """Inspect or check the enclosing graph, not just the selected kernel."""
        from proofline.semantics import capture_dag, plan_execution

        case = self.case(axes)
        with use_config(self.engine.config):
            graph = self.program.dag(case.dtype, **case.axes.options())
        return plan_execution(capture_dag(graph), waves)

    def discover(
        self,
        axes: WorkloadAxes | None = None,
        *,
        action: str = "egraph",
        **options: Any,
    ) -> dict[str, Any]:
        case = self.case(axes)
        result = self.engine.discover(
            self.program, action=action, **case.options(), **options
        )
        return self._report(case, result)

    def schedule(self, axes: WorkloadAxes | None = None) -> dict[str, Any]:
        case = self.case(axes)
        options = case.options()
        workspace = self.problem.limits.max_workspace_bytes
        if workspace is not None:
            options["max_workspace_bytes"] = workspace
        result = self.engine.schedule(self.program, **options)
        return self._report(case, result)

    def forge(
        self, axes: WorkloadAxes | None = None, *, backend: str | None = None
    ) -> dict[str, Any]:
        case = self.case(axes)
        result = self.engine.forge(
            self.program,
            **case.options(),
            backend=backend,
            max_workspace_bytes=self.problem.limits.max_workspace_bytes,
        )
        return self._report(case, result)

    def propose(
        self,
        axes: WorkloadAxes | None = None,
        *,
        via: ProposalSource = "kernel",
        search_frontier: bool = False,
    ) -> tuple[OptimizationCandidate, ...]:
        """Rank one work boundary: the root kernel or its prepared contraction."""
        return self._shortlist(axes, via, search_frontier).candidates

    def _shortlist(
        self, axes: WorkloadAxes | None, via: ProposalSource, search_frontier: bool
    ) -> Shortlist:
        from proofline.host.proposals import (
            Shortlist,
            contraction_candidates,
            kernel_offers,
        )

        strict_bool(search_frontier, "search_frontier")
        if via == "kernel":
            if search_frontier:
                raise ValueError("search_frontier requires via='einsum'")
            if self.problem.limits.max_live_intermediate_bytes is not None:
                raise ValueError(
                    "max_live_intermediate_bytes requires via='einsum'; "
                    "the kernel portfolio has no logical intermediate schedule"
                )
            return Shortlist(kernel_offers(self.problem, self.autoopt(axes)))
        if via == "einsum":
            limit = self._candidate_limit()
            report = self.discover(
                axes,
                action="einsum",
                emit_code=True,
                dispatch="eager",
                search_frontier=search_frontier,
            )
            with use_config(self.engine.config):
                return contraction_candidates(
                    self.problem, report, self.engine.constraints, limit
                )
        raise ValueError(f"Unknown proposal source: {via!r}")

    def research(
        self,
        axes: WorkloadAxes | None = None,
        *,
        via: ProposalSource = "kernel",
        search_frontier: bool = False,
    ) -> OptimizationResearch:
        """Keep a ranked proposal set and acquire more evidence by ID."""
        from proofline.host.research import OptimizationResearch

        return OptimizationResearch(self, axes, via, search_frontier=search_frontier)

    def _candidate_limit(self) -> int:
        limit = self.engine.config.effective_settings("autoopt")["max_candidates"]
        if self.problem.budget.max_candidates is not None:
            limit = min(limit, self.problem.budget.max_candidates)
        if limit == 0:
            raise ValueError("Candidate budget exhausted")
        return limit

    def autoopt(self, axes: WorkloadAxes | None = None) -> dict[str, Any]:
        """Respect both the study budget and the local portfolio limit."""
        case = self.case(axes)
        limit = self._candidate_limit()
        result = self.engine.autoopt(
            self.program,
            **case.options(),
            max_workspace_bytes=self.problem.limits.max_workspace_bytes,
            max_candidates=limit,
        )
        return self._report(case, result)
