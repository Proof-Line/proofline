from . import (
    constraints,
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
        target: constraints.ConstraintIR,
        count: int,
        price: float,
        fmt: encoding.Encoding,
        costs: inference.Coefficients,
        routing: inference.Routing,
        /,
    ) -> dict[str, float]: ...

def machine_fields(
    target: constraints.ConstraintIR, count: int, price: float, format: str, /
) -> dict[str, float]: ...
