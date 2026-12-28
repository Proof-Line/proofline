"""Convert host observations and model selectors into the semantic input of a query.

Only capture needs an eager framework. Callers with an existing observation
transfer that path directly; compiling another copy could select a different
branch or mutate the model a second time.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn

    from proofline.graph.ir import ComputeDAG
    from proofline.graph.trace import TraceResult
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput
    from proofline.serving.models import LLMConfig


def decoder_input(model: str | LLMConfig, *, online: bool = False) -> SemanticInput:
    from proofline.serving.ir import decoder_input as resolve

    return resolve(model, online=online)


def trace_input(trace: ComputeDAG | TraceResult) -> SemanticInput:
    """Snapshot a previously exposed, mutable graph or diagnostic prefix."""
    from copy import deepcopy

    from proofline.host.ir import SemanticInput

    return SemanticInput._from_trace(deepcopy(trace))


def capture_input(
    model: nn.Module,
    inputs: object,
    *,
    dtype: Any,
    gpu: GPU | ConstraintIR | str | None,
    input_requires_grad: bool | Sequence[bool] | None = None,
    eval_mode: bool = True,
    decompose_refs: bool = True,
    **trace_options: Any,
) -> SemanticInput:
    """Sample a concrete invocation once, under its machine's format vocabulary."""
    from proofline.graph.autodiff_bounds import dag_from_torch_module
    from proofline.graph.custom_ops import decompose_custom_refs_context
    from proofline.host.ir import SemanticInput, physical

    with physical(gpu) as target, decompose_custom_refs_context(decompose_refs):
        observed: ComputeDAG = dag_from_torch_module(
            model,
            inputs,
            dtype=dtype,
            gpu=target.gpu,
            input_requires_grad=False
            if input_requires_grad is None
            else input_requires_grad,
            eval_mode=eval_mode,
            **trace_options,
        )

        # This graph has never escaped, so it can move into the input.
        return SemanticInput._from_trace(observed)
