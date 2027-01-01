from collections.abc import Mapping, Sequence

class Machine:
    def __init__(
        self, element_bytes: float, throughput: float, bandwidth: float, step_seconds: float
    ) -> None: ...

class Cost:
    @property
    def work(self) -> float: ...
    @property
    def traffic(self) -> float: ...
    @property
    def wall_us(self) -> float: ...

class Step:
    @property
    def lhs(self) -> int: ...
    @property
    def rhs(self) -> int | None: ...
    @property
    def output(self) -> str: ...
    @property
    def cost(self) -> Cost: ...
    @property
    def temporary_bytes(self) -> float: ...

class Path:
    @property
    def steps(self) -> list[Step]: ...
    @property
    def total(self) -> Cost: ...
    @property
    def intermediate_bytes(self) -> float: ...
    @property
    def width(self) -> int: ...
    @property
    def peak_live_bytes(self) -> float: ...
    @property
    def peak_live_step(self) -> int | None: ...

def contract(
    operands: Sequence[str], output: str, dimensions: Mapping[str, float], machine: Machine, exact: bool
) -> list[Path]: ...
class Join:
    def __init__(self, lhs: int, rhs: int, output: str | None = ...) -> None: ...

def price_joins(
    operands: Sequence[str],
    output: str,
    dimensions: Mapping[str, float],
    machine: Machine,
    operand_bytes: Sequence[float],
    joins: Sequence[Join],
) -> Path: ...
def balance_tiles(
    tiles: Sequence[float],
    limits: Sequence[float],
    projections: Sequence[Sequence[int]],
    budgets: Sequence[float],
    fill_rounds: int,
    balance_rounds: int,
    tolerance: float,
) -> list[float]: ...
def projection_lp(
    axes: int, projections: Sequence[Sequence[int]], capacities: Sequence[int], limit: int
) -> tuple[list[int], list[int], int, int]: ...
