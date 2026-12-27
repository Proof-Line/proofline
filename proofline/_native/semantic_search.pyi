from collections.abc import Mapping, Sequence

from proofline._native.dispatch import LaunchPolicy, LaunchTarget
from proofline._native.equality import Discovery, ErrorBudget, SearchPolicy
from proofline._native.semantic_graph import Program
from proofline.discovery.tensor_expression import EClassMeta, ENode

class Contraction:
    equation: str
    dimensions: dict[str, int]
    operands: list[int]
    bias_epilogue: bool

class Projection:
    def __init__(self, terms: Sequence[ENode], metadata: Sequence[EClassMeta], root: int, /) -> None: ...
    sites: list[int]
    boundaries: set[int]
    labels: dict[str, str]
    root: int
    terms: list[tuple[str, tuple[int, ...], str, tuple[int, ...], bool]]
    def contract(self) -> Contraction: ...
    def discover(
        self,
        policy: SearchPolicy,
        budget: ErrorBudget,
        precompute: bool,
        max_nodes: int,
        throughput: float,
        bandwidth: float,
        element_bytes: float,
        target: LaunchTarget,
        launch: LaunchPolicy,
        weight_bytes: float | None = None,
        /,
    ) -> Discovery: ...

class Space:
    def __init__(self, program: Program, dimensions: Mapping[str, float], /) -> None: ...
    def candidates(self, products: bool, maximal: bool, /) -> list[int]: ...
    def project(self, root: int, /) -> Projection: ...
