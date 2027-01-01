"""Local trials of generated Torch contraction trees, not replacements."""

from __future__ import annotations

from types import ModuleType

import torch

from proofline.experiments.prepared import (
    CpuTrial,
    Reference,
    probe_cpu as probe_cpu,
    require_cpu_environment as require_cpu_environment,
    run_prepared,
)
from proofline.optimization.candidate import FrozenFacts, OptimizationCandidate


def run_tree(
    module: ModuleType,
    candidate: OptimizationCandidate,
    trial: CpuTrial,
    *,
    profile: FrozenFacts | None = None,
) -> OptimizationCandidate:
    # Use the original equation, not either emitted sequence of steps.
    equation = candidate.boundary.to_dict()["equation"]
    reference = Reference(
        "torch.einsum",
        {"equation": equation},
        lambda *args: torch.einsum(equation, *args),
    )
    return run_prepared(module, candidate, trial, reference, profile=profile)
