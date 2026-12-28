"""One lexical compilation. The checkout is a capability for applying its results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from proofline.config import Configuration, current_config, use_config
from proofline.host.ir import SemanticInput

if TYPE_CHECKING:
    from proofline.export.api import SourcePlan
    from proofline.export.lexical import Image
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection

Record = dict[str, Any]
Product = TypeVar("Product")


@dataclass(frozen=True, slots=True)
class CompilationRequest(Generic[Product]):
    """The same study supplies an IR report or a guarded live implementation."""

    subject: SemanticInput
    target: ConstraintIR
    options: Record
    materialize: Callable[[SemanticInput, Record], Product]
    snapshot: Configuration = field(default_factory=current_config, repr=False)

    def execute(self) -> Product:
        from proofline.compiler.semantic import compile_ir

        # The publisher interprets dtype aliases and numerical tolerances too.
        # Keep the binding in effect through the last implementation decision.
        with use_config(self.snapshot):
            study: Record = compile_ir(self.subject, self.target, **self.options)
            return self.materialize(self.subject, study)


def compile_model(
    model: SemanticInput | str,
    target: str | GPU | DeviceSelection | ConstraintIR,
    *,
    input_spec: str | None = None,
    source_ir: Image | None = None,
    emit_source: str | Path | None = None,
    emit_patch: str | Path | None = None,
    **options: Any,
) -> Record:
    """Bind the frontend before planning; choose the publisher by its capabilities."""
    request: CompilationRequest[SourcePlan] | CompilationRequest[Record]
    if isinstance(model, str):
        from proofline.export.api import bind_source

        request = bind_source(
            model, input_spec, gpu=target, source_ir=source_ir, **options
        )
    else:
        from proofline.hardware.constraints import compile_constraints

        if input_spec is not None or source_ir is not None:
            raise ValueError(
                "Supply the saved entry and input bindings on the semantic program"
            )
        request = CompilationRequest(
            model,
            compile_constraints(target),
            {**options, "emit_source": emit_source, "emit_patch": emit_patch},
            lambda _program, study: study,
        )
    product: SourcePlan | Record = request.execute()
    return (
        product
        if isinstance(product, dict)
        else product.export(emit_source, patch=emit_patch).as_dict()
    )
