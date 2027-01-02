"""Proofline 0-LLM Deterministic Kernel Synthesis Engine (Algebraic IR -> Schedule Space -> 0-GPU PTX Pareto -> Baked Triton)."""

from proofline.synthesis.cli import (
    recognize_algebraic_family,
    synthesize_from_ref_file,
    wrap_dropin_module,
)
from proofline.synthesis.deltanet_wy_synth import (
    DeltaNetSchedule,
    enumerate_deltanet_schedules,
    synthesize_deltanet_module,
    synthesize_deltanet_zero_llm,
)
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
    "DeltaNetSchedule",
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
    "enumerate_deltanet_schedules",
    "enumerate_paged_gqa_schedules",
    "enumerate_schedules",
    "enumerate_ssd_schedules",
    "recognize_algebraic_family",
    "synthesize_and_select_zero_llm",
    "synthesize_deltanet_module",
    "synthesize_deltanet_zero_llm",
    "synthesize_from_ref_file",
    "synthesize_paged_gqa_module",
    "synthesize_paged_gqa_zero_llm",
    "synthesize_ssd_module",
    "synthesize_ssd_zero_llm",
    "synthesize_triton_module",
    "wrap_dropin_module",
]
