from collections.abc import Mapping, Sequence

from . import analysis, emission, graph, profile, semantic_graph, specialization
from .constraints import ConstraintIR

class Workload:
    def __init__(
        self,
        scenarios: Sequence[specialization.Scenario],
        dispatch_us: float,
        setup_us: float,
        reuse: int,
        max_variants: int,
        hot_threshold: int,
    ) -> None: ...

class Compilation:
    @property
    def target_revision(self) -> str: ...
    @property
    def constraint_revision(self) -> str: ...
    @property
    def decisions(self) -> list[specialization.Portfolio]: ...
    @property
    def source(self) -> str: ...

class Engine:
    def __init__(self, target: profile.ResourceProfile | ConstraintIR, /) -> None: ...
    @property
    def constraints(self) -> ConstraintIR: ...
    @property
    def target(self) -> profile.ResourceProfile: ...
    def analyze(
        self, plan: graph.Plan, format: str, phase: graph.Phase, sram_ratio: float
    ) -> analysis.Analysis: ...
    def analyze_program(
        self, program: semantic_graph.Program, format: str, dimensions: Mapping[str,float],
        phase: graph.Phase = ..., sram_ratio: float = ...,
    ) -> analysis.Analysis: ...
    def compile(
        self,
        sites: Sequence[tuple[str, emission.KernelProgram, int]],
        workloads: Sequence[Workload],
        backend: str,
        dtype: str,
        semantics: str,
        mode: str,
        dynamic: bool,
        autograd: bool = False,
    ) -> Compilation: ...
