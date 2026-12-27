from collections.abc import Sequence

from . import constraints as _constraints
from . import (
    encoding,
    inference,
    program,
    resource_study,
    semantic_graph,
    serving_ir,
)

class Workload:
    def __init__(
        self, batch: int, prompt: int, generated: int, context: int | None, /
    ) -> None: ...

class Projection:
    def __init__(
        self, model: semantic_graph.Program | serving_ir.Model, workload: Workload, /
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def origins(self) -> dict[str, str]: ...
    @property
    def resources(self) -> list[program.Capacity]: ...
    @property
    def stages(self) -> list[resource_study.StudyStage]: ...
    @property
    def metrics(self) -> list[program.Formula]: ...
    @property
    def constraints(self) -> list[program.Formula]: ...
    def fields(
        self,
        target: _constraints.ConstraintIR,
        count: int,
        price: float,
        fmt: encoding.Encoding,
        costs: inference.Coefficients,
        routing: inference.Routing,
        /,
    ) -> dict[str, float]: ...

def machine_fields(
    target: _constraints.ConstraintIR, count: int, price: float, format: str, /
) -> dict[str, float]: ...

class Pricing:
    def __init__(
        self,
        encoding: encoding.Encoding,
        costs: inference.Coefficients,
        routing: inference.Routing,
        /,
    ) -> None: ...

class Offer:
    def __init__(
        self,
        target: _constraints.ConstraintIR,
        count: int,
        price: float,
        label: str,
        precision: str | Pricing,
        /,
    ) -> None: ...

class ResourceProgram:
    def __init__(
        self,
        name: str,
        case_fields: Sequence[str],
        cases: Sequence[resource_study.NamedAxis],
        inputs: Sequence[resource_study.NamedAxis],
        definitions: Sequence[program.Formula],
        requirements: Sequence[program.Formula],
        resources: Sequence[program.Capacity],
        stages: Sequence[resource_study.StudyStage],
        metrics: Sequence[program.Formula],
        constraints: Sequence[program.Formula],
        objectives: Sequence[tuple[str, resource_study.Goal]],
    ) -> None: ...

def link(
    body: ResourceProgram, offers: Sequence[Offer], projection: Projection | None, /
) -> resource_study.ResourceStudy: ...
