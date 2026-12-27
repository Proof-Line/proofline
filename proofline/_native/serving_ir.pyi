from typing import Any

from . import constraints, deployment, encoding, inference, model_shape

class Model:
    def __init__(
        self, document: dict[str, Any], options: dict[str, Any], /
    ) -> None: ...
    @property
    def kind(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def reference(self) -> str: ...
    @property
    def geometry(self) -> dict[str, Any]: ...
    @property
    def decoder_fields(self) -> dict[str, Any]: ...
    @property
    def shape(self) -> model_shape.ModelShape | None: ...
    @property
    def n_layers(self) -> int: ...
    @property
    def is_moe(self) -> bool: ...
    @property
    def gated(self) -> bool: ...
    def study(
        self,
        costs: inference.Coefficients,
        scenario: deployment.Scenario,
        policy: deployment.Policy,
        new_tokens: int | None = None,
        /,
    ) -> deployment.Study | deployment.TensorStudy: ...
    def offer(
        self,
        target: constraints.ConstraintIR,
        precision: encoding.Encoding,
        devices: int,
        hourly_usd: float,
        reserve_gib: float,
        /,
    ) -> deployment.Offer: ...

def decoder(
    shape: model_shape.ModelShape,
    name: str,
    reference: str,
    base_dtype: str,
    head: bool,
    embeddings: bool,
    /,
) -> dict[str, Any]: ...
