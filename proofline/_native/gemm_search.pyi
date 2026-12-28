from typing import Any, TypeAlias, overload

from proofline._native.constraints import ConstraintIR
from proofline._native.schedule import Failure
from proofline.hardware.arch_specs import ArchCapability
from proofline.scheduling.gemm_domain import Machine
from proofline.scheduling.layout_policy import LayoutPolicy
from proofline.scheduling.policies import GemmBackend, GemmPolicy

Ranking: TypeAlias = tuple[
    list[dict[str, Any]],
    list[Failure],
    dict[str, int],
    int,
    int,
    int,
    tuple[int, float, float, float, float, float, float],
]

class GemmRequest:
    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        batch: int,
        max_registers: int,
        top_k: int,
        split: bool,
        stream: bool,
        specialize: bool,
        exhaustive: bool,
        backend: GemmBackend = "model",
        max_workspace_bytes: int | None = None,
    ) -> None: ...

class GemmDomain:
    witness: int | None
    attempted: int
    feasible: int
    histogram: dict[str, int]
    def __len__(self) -> int: ...
    def points(self) -> list[tuple[float, float, int, float]]: ...
    def candidate(self, index: int, /) -> tuple[dict[str, Any], float]: ...

class FxGemmPlanner:
    def __init__(
        self,
        constraints: ConstraintIR,
        dtype: str,
        policy: GemmPolicy,
        shared: LayoutPolicy,
        /,
    ) -> None: ...

class GemmPlanner:
    @overload
    def __init__(
        self,
        constraints: ConstraintIR,
        dtype: str,
        policy: GemmPolicy,
        shared: LayoutPolicy,
        /,
    ) -> None: ...
    @overload
    def __init__(
        self,
        machine: Machine,
        capability: ArchCapability,
        atom: tuple[int, int, int],
        element: float,
        mma_rate: float,
        cache_rate: float,
        cache_bytes: float,
        tmem_bytes: float,
        policy: GemmPolicy,
        shared: LayoutPolicy,
        /,
    ) -> None: ...
    def solve(
        self, request: GemmRequest, operand_widths: tuple[float, float, float] | None = None
    ) -> tuple[
        Ranking,
        int,
        int,
        tuple[int, int] | None,
        dict[int, dict[str, Any]],
        dict[str, Any],
    ]: ...
    def inspect(
        self,
        request: GemmRequest,
        bm: int,
        bn: int,
        bk: int,
        warps: int,
        mode: str,
        split_k: int,
        operand_widths: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]: ...
    def search(
        self,
        m: int,
        n: int,
        k: int,
        batch: int,
        max_registers: int,
        top_k: int,
        split: bool,
        stream: bool,
        specialize: bool,
        exhaustive: bool,
        /,
    ) -> tuple[Ranking, int, int, tuple[int, int] | None, dict[int, dict[str, Any]]]: ...
    def certificate(
        self,
        m: int,
        n: int,
        k: int,
        batch: int,
        registers: int,
        minimum_occupancy: float,
        walls_us: tuple[float, float, float],
        target_us: float | None,
        backend: GemmBackend = "model",
        max_workspace_bytes: int | None = None,
        operand_widths: tuple[float, float, float] | None = None,
    ) -> GemmDomain: ...
    def feasibility(
        self,
        m: int,
        n: int,
        k: int,
        batch: int,
        registers: int,
        minimum_occupancy: float,
        floor_us: float,
        target_us: float | None,
        backend: GemmBackend = "model",
        max_workspace_bytes: int | None = None,
    ) -> GemmDomain: ...
