"""Proofline 0-LLM Deterministic Kernel Synthesis Engine (Algebraic IR -> Schedule Space -> 0-GPU PTX Pareto -> Baked Triton)."""

from proofline.synthesis.monoid_reduction import (
    MonoidDef,
    OutputSpec,
    RowMonoidSpec,
    ScheduleCandidate,
    TensorInputSpec,
    builtin_cross_entropy_spec,
    builtin_log_softmax_spec,
    builtin_rmsnorm_residual_spec,
    enumerate_schedules,
    synthesize_and_select_zero_llm,
    synthesize_triton_module,
)
from proofline.synthesis.paged_gqa_synth import (
    PagedGqaSchedule,
    enumerate_paged_gqa_schedules,
    synthesize_paged_gqa_module,
    synthesize_paged_gqa_zero_llm,
)
from proofline.synthesis.ssd_chunk_synth import (
    SsdSchedule,
    enumerate_ssd_schedules,
    synthesize_ssd_module,
    synthesize_ssd_zero_llm,
)

__all__ = [
    "MonoidDef",
    "OutputSpec",
    "PagedGqaSchedule",
    "RowMonoidSpec",
    "ScheduleCandidate",
    "SsdSchedule",
    "TensorInputSpec",
    "builtin_cross_entropy_spec",
    "builtin_log_softmax_spec",
    "builtin_rmsnorm_residual_spec",
    "enumerate_paged_gqa_schedules",
    "enumerate_schedules",
    "enumerate_ssd_schedules",
    "synthesize_and_select_zero_llm",
    "synthesize_paged_gqa_module",
    "synthesize_paged_gqa_zero_llm",
    "synthesize_ssd_module",
    "synthesize_ssd_zero_llm",
    "synthesize_triton_module",
]
