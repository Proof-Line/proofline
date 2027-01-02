from collections.abc import Mapping, Sequence
from typing import Any

from proofline._native.dispatch import LaunchPolicy, LaunchTarget
from proofline.discovery.policies import NodeCost, StabilityModel
from proofline.discovery.tensor_expression import EClassMeta, ENode

class ErrorBudget:
    def __init__(
        self,
        eps: float,
        accum_eps: float,
        max_finite: float,
        tolerance: float,
        matrix_size: float,
        condition: float,
        ratio: float,
        dtype: str,
        /,
    ) -> None: ...
    storage_epsilon: float
    tolerance: float
    format: str

class Stability:
    algorithm: str
    amplification: float
    relative_error: float
    overflow: bool
    stable: bool

def assess(
    model: StabilityModel, algorithm: str, budget: ErrorBudget, leaf_size: float, /
) -> Stability: ...

class Assessment:
    steps: list[dict[str, Any]]
    rescheduled: bool
    work: float
    traffic: float
    kernels: float
    wall_us: float
    kernel_us: float
    launch_overhead_us: float
    regime: int | None
    stability: Stability

class Rejected:
    op: str
    unstable: bool
    assessment: Assessment

class JointStats:
    stop: str
    trials: int
    scored: int
    visits: int
    cycles: int
    peak_depth: int
    improved_local: bool
    schedule_trials: int
    schedule_limit: bool
    schedule_deadline: bool

class Discovery:
    joint: JointStats
    rounds: int
    node_limit_hit: bool
    fixed_point: bool
    retained_input: bool
    candidate: Assessment
    baseline: Assessment
    baseline_dag: dict[str, Any]
    selected_dag: dict[str, Any]
    rejected: list[Rejected]
    classes: int
    nodes: int
    applications: int
    root: int
    terms: list[tuple[str, tuple[int, ...], str, tuple[int, ...], bool]]

class SearchPolicy:
    def __init__(
        self,
        rules: Mapping[str, Any],
        costs: Mapping[str, NodeCost],
        amplification: Mapping[str, StabilityModel],
        /,
    ) -> None: ...
    def discover(
        self,
        terms: Sequence[ENode],
        metadata: Sequence[EClassMeta],
        root: int,
        budget: ErrorBudget,
        precompute: bool,
        max_nodes: int,
        throughput: float,
        bandwidth: float,
        element_bytes: float,
        target: LaunchTarget,
        launch: LaunchPolicy,
        /,
    ) -> Discovery: ...
