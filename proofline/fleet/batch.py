"""Bind an already captured program or a runtime capable of sampling more microbatches."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proofline._native.analysis import TraceCheck
    from proofline.graph.ir import ComputeDAG
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput
    from proofline.serving.models import LLMConfig


def decoder_subject(model: SemanticInput | LLMConfig | str) -> SemanticInput:
    from proofline.host.frontends import decoder_input
    from proofline.host.ir import SemanticInput
    from proofline.serving.models import LLMConfig

    if isinstance(model, (str, LLMConfig)):
        return decoder_input(model)
    return SemanticInput.coerce(model)


def has_decoder(subject: SemanticInput) -> bool:
    # A sampled path cannot imply arbitrary decode trajectories. Avoid
    # compiling observations solely to recover this fact about their domain.
    return subject.is_decoder or (subject.frontend != "trace" and subject.graph.is_decoder)


def stage_check(dag: ComputeDAG, device: GPU, dtype: Any) -> TraceCheck:
    """Supply raw SI estimates to planners without serializing an analysis report."""
    from proofline.graph.stage_checks import prepare
    from proofline.graph.trace import require_complete_dag

    require_complete_dag(dag)
    return prepare(dag, dtype).check(device)


def infer_leading_batch(input_spec: Any) -> int:
    import torch

    if torch.is_tensor(input_spec) and input_spec.dim() >= 1:
        return max(1, int(input_spec.shape[0]))
    if isinstance(input_spec, Mapping) and input_spec:
        return infer_leading_batch(next(iter(input_spec.values())))
    if isinstance(input_spec, (tuple, list)) and input_spec:
        if all(isinstance(x, int) and not isinstance(x, bool) for x in input_spec):
            return max(1, int(input_spec[0]))
        return infer_leading_batch(input_spec[0])
    return 1
