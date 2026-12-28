"""One program to optimize, optionally carrying concrete execution capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.experiments.semantic import RuntimeCall
from proofline.host.ir import SemanticInput

if TYPE_CHECKING:
    from torch import nn

    from proofline.hardware.devices import GPU


@dataclass(frozen=True, slots=True)
class OptimizationInput:
    """The graph comes from subject. Runtime state serves evidence and publication only."""

    subject: SemanticInput
    runtime: RuntimeCall | None = None

    @classmethod
    def bind(
        cls,
        model: OptimizationInput
        | nn.Module
        | RuntimeCall
        | SemanticInput
        | Path
        | Mapping[str, Any],
        example_input: Any = None,
        *,
        gpu: GPU,
        dtype: str,
        eval_mode: bool,
        include_backward: bool,
        runtime: RuntimeCall | None = None,
        label: str | None = None,
    ) -> OptimizationInput:
        if isinstance(model, (OptimizationInput, SemanticInput, Mapping, Path)):
            if example_input is not None:
                raise ValueError(
                    "Bind semantic inputs on SemanticInput, not example_input"
                )
            if isinstance(model, OptimizationInput):
                return model
            return cls(SemanticInput.coerce(model), runtime)
        if isinstance(model, RuntimeCall):
            if model.subject is not None:
                return cls(model.subject, model)
            example_input, label = model.inputs, model.label
            module: object = model.model
        else:
            module = model

        from torch import nn

        from proofline.host.frontends import capture_input

        if not isinstance(module, nn.Module):
            raise TypeError(
                f"Expected an nn.Module or SemanticInput, got {type(module).__name__}"
            )
        subject: SemanticInput = capture_input(
            module,
            example_input,
            gpu=gpu,
            dtype=dtype,
            input_requires_grad=include_backward or not eval_mode,
            eval_mode=eval_mode,
            enable_grad=include_backward,
        )
        return cls(
            subject,
            RuntimeCall.live(
                module,
                example_input,
                label or type(module).__qualname__,
                subject=subject,
            ),
        )

    @property
    def live_model(self) -> nn.Module | None:
        if self.runtime is None:
            return None
        from torch import nn

        return self.runtime.model if isinstance(self.runtime.model, nn.Module) else None

    def runtime_identity(
        self,
        dtype: str,
        eval_mode: bool,
        phase_scope: str = "fwd",
    ) -> dict[str, Any] | None:
        """Old paired reports identify runtime object structure and input layout."""
        if self.runtime is None:
            return None
        from proofline.experiments.bench import build_workload_identity
        from proofline.experiments.semantic import runtime_dtype

        return build_workload_identity(
            self.runtime.model,
            self.runtime.inputs,
            dtype=runtime_dtype(dtype),
            eval_mode=eval_mode,
            phase_scope=phase_scope,
        )
