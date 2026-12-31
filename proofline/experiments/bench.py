"""Interleaved paired benchmarking of materialized torch modules and callables."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from proofline._tensor_snapshot import _snapshot_issue
from proofline.config import effective_settings
from proofline.experiments.measurement.aliases import (
    _collect_module_alias_topology as _collect_module_alias_topology,
    _has_dangling_tensor_alias as _has_dangling_tensor_alias,
)
from proofline.experiments.measurement.code_inspection import (
    _CALL_OPNAMES as _CALL_OPNAMES,
    _SAFE_NON_CALLABLE_CLASS_DUNDERS as _SAFE_NON_CALLABLE_CLASS_DUNDERS,
    _SAFE_TORCH_CLASS_ATTRS as _SAFE_TORCH_CLASS_ATTRS,
    _UNSAFE_SHARED_META_ATTRS as _UNSAFE_SHARED_META_ATTRS,
    _class_has_unisolated_state as _class_has_unisolated_state,
    _fn_has_mutable_closure_or_defaults as _fn_has_mutable_closure_or_defaults,
    _has_any_unisolated_reachable_class_state as _has_any_unisolated_reachable_class_state,
    _inspect_fn_unisolated_and_writes as _inspect_fn_unisolated_and_writes,
    _is_genuine_std_function as _is_genuine_std_function,
    _is_safe_annotations_dict as _is_safe_annotations_dict,
    _is_safe_class_metadata_dunder as _is_safe_class_metadata_dunder,
    _is_safe_dataclass_recursive_repr as _is_safe_dataclass_recursive_repr,
    _is_safe_torch_class_attr as _is_safe_torch_class_attr,
    _is_safe_type_annotation as _is_safe_type_annotation,
)
from proofline.experiments.measurement.compact import (
    _compact_cattrs_changed as _compact_cattrs_changed,
    _compact_container_structure_mutated as _compact_container_structure_mutated,
    _compact_tensor_snapshot_status as _compact_tensor_snapshot_status,
    _snapshot_container_structure_compact as _snapshot_container_structure_compact,
    _snapshot_single_tensor_post as _snapshot_single_tensor_post,
)
from proofline.experiments.measurement.comparison import (
    _float_bit_eq as _float_bit_eq,
    _other_attrs_equal as _other_attrs_equal,
    _safe_eq as _safe_eq,
    _tensors_bit_identical as _tensors_bit_identical,
)
from proofline.experiments.measurement.continuity import (
    _collect_before_identity_maps as _collect_before_identity_maps,
    _post_call_input_continuity_bundle as _post_call_input_continuity_bundle,
)
from proofline.experiments.measurement.contracts import (
    _BENCH_SCHEMA_VERSION as _BENCH_SCHEMA_VERSION,
    _BOUND_MODULE_IDENTITY_KINDS as _BOUND_MODULE_IDENTITY_KINDS,
    _CUDA_IDLE_OK_RE as _CUDA_IDLE_OK_RE,
    _CUDA_IDLE_SKIPPED_RE as _CUDA_IDLE_SKIPPED_RE,
    _FP32_REFERENCE_SCOPE as _FP32_REFERENCE_SCOPE,
    _OFFICIAL_BOOTSTRAP_RESAMPLES as _OFFICIAL_BOOTSTRAP_RESAMPLES,
    _OFFICIAL_BOOTSTRAP_SEED as _OFFICIAL_BOOTSTRAP_SEED,
    _REFERENCE_PRECISION_POLICY as _REFERENCE_PRECISION_POLICY,
    _TIMING_PRECISION_SCOPE as _TIMING_PRECISION_SCOPE,
    _VALID_BACKEND_RE as _VALID_BACKEND_RE,
    _VALID_EVIDENCE_TIERS as _VALID_EVIDENCE_TIERS,
    _VALID_FP32_STATUSES as _VALID_FP32_STATUSES,
    MIN_INFERENCE_BLOCKS as MIN_INFERENCE_BLOCKS,
    MIN_INFERENCE_ITERS as MIN_INFERENCE_ITERS,
    _default_tolerances,
    _require_bool,
    _require_finite,
    _require_nonneg_finite,
)
from proofline.experiments.measurement.copy_policy import (
    _BUILTIN_SAFE_COPY_HOOK_IMPLS as _BUILTIN_SAFE_COPY_HOOK_IMPLS,
    _COPY_PROTOCOL_HOOKS as _COPY_PROTOCOL_HOOKS,
    _EXACT_IMMUTABLE_SCALAR_TYPES as _EXACT_IMMUTABLE_SCALAR_TYPES,
    _EXACT_SAFE_COPY_TYPES as _EXACT_SAFE_COPY_TYPES,
    _EXACT_STD_DICT_CONTAINERS as _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS as _EXACT_STD_SEQ_CONTAINERS,
    _GLOBAL_NN_HOOK_REGISTRIES as _GLOBAL_NN_HOOK_REGISTRIES,
    _HOOK_DICT_ATTRS as _HOOK_DICT_ATTRS,
    _SAFE_COPY_PROTOCOL_MODULES as _SAFE_COPY_PROTOCOL_MODULES,
    _SAFE_ENUM_INTERNAL_ATTRS as _SAFE_ENUM_INTERNAL_ATTRS,
    _UNSAFE_BUILTIN_ESCAPE_NAMES as _UNSAFE_BUILTIN_ESCAPE_NAMES,
    _UNSAFE_BUILTIN_ESCAPE_OBJS as _UNSAFE_BUILTIN_ESCAPE_OBJS,
    _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS as _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS,
    _clone_ndarray_preserve_layout as _clone_ndarray_preserve_layout,
    _has_global_nn_module_hooks as _has_global_nn_module_hooks,
    _is_clean_immutable_enum_member as _is_clean_immutable_enum_member,
    _is_exact_immutable_scalar as _is_exact_immutable_scalar,
    _is_safe_std_module as _is_safe_std_module,
    _is_safe_unbound_builtin as _is_safe_unbound_builtin,
    _is_strictly_immutable as _is_strictly_immutable,
    _is_trusted_immutable_type as _is_trusted_immutable_type,
    _is_trusted_module_obj as _is_trusted_module_obj,
    _np_dtype_has_unsafe_metadata as _np_dtype_has_unsafe_metadata,
    _serialize_np_dtype_metadata_safe as _serialize_np_dtype_metadata_safe,
)
from proofline.experiments.measurement.device import (
    _gpu_devices_match as _gpu_devices_match,
    _normalize_gpu_model_tokens as _normalize_gpu_model_tokens,
    _strip_single_trailing_vram as _strip_single_trailing_vram,
)
from proofline.experiments.measurement.freeze import (
    _capture_input_origin_map as _capture_input_origin_map,
    _freeze_to_cpu as _freeze_to_cpu,
    _is_exact_np_scalar as _is_exact_np_scalar,
    _numpy_storage_and_offset as _numpy_storage_and_offset,
    _unify_phys_recs as _unify_phys_recs,
)
from proofline.experiments.measurement.frozen import (
    _MASKED_ARRAY_INTERNAL_ATTRS as _MASKED_ARRAY_INTERNAL_ATTRS,
    _collect_key_leaf_witnesses as _collect_key_leaf_witnesses,
    _collect_np_dtype_witnesses as _collect_np_dtype_witnesses,
    _extract_scalar_subclass_base as _extract_scalar_subclass_base,
    _FrozenBytearray as _FrozenBytearray,
    _FrozenContainer as _FrozenContainer,
    _FrozenCustomObj as _FrozenCustomObj,
    _FrozenCycle as _FrozenCycle,
    _FrozenNdarray as _FrozenNdarray,
    _FrozenNdarraySubclass as _FrozenNdarraySubclass,
    _FrozenScalarSubclass as _FrozenScalarSubclass,
    _FrozenTensor as _FrozenTensor,
    _typed_key as _typed_key,
    _typed_key_merkle_digest as _typed_key_merkle_digest,
    _typed_key_sort_key as _typed_key_sort_key,
)
from proofline.experiments.measurement.history import (
    _budget_pinned_tensor_delta as _budget_pinned_tensor_delta,
    _budget_retained_delta as _budget_retained_delta,
    _compute_history_budget_bytes as _compute_history_budget_bytes,
    _detect_externally_retained_mutable_roots as _detect_externally_retained_mutable_roots,
    _estimate_compact_snap_payload_bytes as _estimate_compact_snap_payload_bytes,
    _estimate_non_tensor_bytes as _estimate_non_tensor_bytes,
    _estimate_strong_history_entry_bytes as _estimate_strong_history_entry_bytes,
    _extract_orig_snaps_for_history as _extract_orig_snaps_for_history,
    _finalize_history_audit_entry as _finalize_history_audit_entry,
    _history_entry_mutated as _history_entry_mutated,
    _history_entry_status as _history_entry_status,
    _subtree_has_mutable_non_tensor as _subtree_has_mutable_non_tensor,
)
from proofline.experiments.measurement.inputs import (
    _check_no_cycles_and_collect_storage_dtypes as _check_no_cycles_and_collect_storage_dtypes,
    _clone_graph as _clone_graph,
    _clone_tensor_preserve_storage as _clone_tensor_preserve_storage,
    _collect_storage_view_counts as _collect_storage_view_counts,
    _derive_view_from_base as _derive_view_from_base,
    _materialize_meta_tensor_preserve_layout as _materialize_meta_tensor_preserve_layout,
    _materialize_seeded_graph as _materialize_seeded_graph,
    _new_empty_like_container as _new_empty_like_container,
    _reapply_lazy_view_flags as _reapply_lazy_view_flags,
    _validate_supported_input_graph,
    _verify_input_clone_disjoint as _verify_input_clone_disjoint,
)
from proofline.experiments.measurement.inspection import (
    _INTERNAL_MEMBER_DESCRIPTOR_CLASSES as _INTERNAL_MEMBER_DESCRIPTOR_CLASSES,
    _NN_INTERNAL_DICT_KEYS as _NN_INTERNAL_DICT_KEYS,
    _class_has_writable_slots as _class_has_writable_slots,
    _has_inspectable_python_state as _has_inspectable_python_state,
    _iter_instance_attr_items as _iter_instance_attr_items,
    _iter_numpy_object_elements as _iter_numpy_object_elements,
    _object_has_custom_instance_attrs_or_slots as _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen as _static_deque_maxlen,
    _static_dict_items as _static_dict_items,
    _static_instance_dict as _static_instance_dict,
    _static_len as _static_len,
    _static_module_registry as _static_module_registry,
    _static_named_buffers as _static_named_buffers,
    _static_named_modules as _static_named_modules,
    _static_named_parameters as _static_named_parameters,
    _static_namedtuple_fields as _static_namedtuple_fields,
    _static_seq_iter as _static_seq_iter,
)
from proofline.experiments.measurement.isolate import (
    _attr_has_unisolated_state as _attr_has_unisolated_state,
    _cast_module_preserve_complex as _cast_module_preserve_complex,
    _collect_live_tensor_identities as _collect_live_tensor_identities,
    _prepare_isolated_target as _prepare_isolated_target,
    _verify_module_clone_disjoint as _verify_module_clone_disjoint,
    _verify_module_clone_isolation as _verify_module_clone_isolation,
)
from proofline.experiments.measurement.mutation import (
    _input_mutated as _input_mutated,
    _tensor_custom_attrs_mutated_strong as _tensor_custom_attrs_mutated_strong,
    _tensor_snapshot_mutated as _tensor_snapshot_mutated,
)
from proofline.experiments.measurement.parity import (
    _compare_output_trees as _compare_output_trees,
    _scalar_to_exact_fraction as _scalar_to_exact_fraction,
)
from proofline.experiments.measurement.precision import (
    _FP32_ALLOWED_COMPLEX as _FP32_ALLOWED_COMPLEX,
    _FP32_ALLOWED_FLOATS as _FP32_ALLOWED_FLOATS,
    _all_float_and_complex_leaves_at_least as _all_float_and_complex_leaves_at_least,
    _all_float_leaves_are_fp32 as _all_float_leaves_are_fp32,
    _all_float_leaves_are_fp64 as _all_float_leaves_are_fp64,
    _check_live_inputs_precision as _check_live_inputs_precision,
    _collect_tensor_devices as _collect_tensor_devices,
    _numpy_dtype_meets_precision as _numpy_dtype_meets_precision,
)
from proofline.experiments.measurement.probe import Probe, probe_targets
from proofline.experiments.measurement.reachability import (
    _canonical_set_member_sort_key as _canonical_set_member_sort_key,
    _collect_all_reachable_modules as _collect_all_reachable_modules,
    _collect_all_reachable_ndarrays as _collect_all_reachable_ndarrays,
    _collect_all_reachable_tensors as _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.result import report
from proofline.experiments.measurement.runtime import (
    _device_context,
    _isolated_rng_context,
    _saved_torch_global_defaults,
    _disable_all_autocast as _disable_all_autocast,
    _is_fp32_unsupported_error as _is_fp32_unsupported_error,
    _is_reduced_fp32_active as _is_reduced_fp32_active,
    _strict_fp32_precision as _strict_fp32_precision,
)
from proofline.experiments.measurement.snapshots import (
    _collect_other_internal_aliases as _collect_other_internal_aliases,
    _CompactAttrBudgetExceeded as _CompactAttrBudgetExceeded,
    _grad_compact_sig as _grad_compact_sig,
    _hash_u8_chunks as _hash_u8_chunks,
    _hidden_base_mutated as _hidden_base_mutated,
    _hidden_base_tensor_mutated as _hidden_base_tensor_mutated,
    _ndarray_content_sha256 as _ndarray_content_sha256,
    _np_ndarray_compact_sig as _np_ndarray_compact_sig,
    _other_internal_aliases_match as _other_internal_aliases_match,
    _safe_tensor_version as _safe_tensor_version,
    _snapshot_hidden_base_meta as _snapshot_hidden_base_meta,
    _snapshot_input_state as _snapshot_input_state,
    _snapshot_tensor_custom_attrs_compact as _snapshot_tensor_custom_attrs_compact,
    _storage_raw_sha256 as _storage_raw_sha256,
    _tensor_content_sha256 as _tensor_content_sha256,
)
from proofline.experiments.measurement.statistics import (
    _evaluate_bench_decision as _evaluate_bench_decision,
    _exact_two_sided_sign_test_p as _exact_two_sided_sign_test_p,
    _median_exact_frac as _median_exact_frac,
    _paired_bootstrap_stats as _paired_bootstrap_stats,
    _paired_bootstrap_stats_with_exact as _paired_bootstrap_stats_with_exact,
    _quantile as _quantile,
    _safe_mean as _safe_mean,
    _summarize_samples as _summarize_samples,
)
from proofline.experiments.measurement.storage import (
    _clone_tensor_preserve_storage_layout as _clone_tensor_preserve_storage_layout,
    _contains_tensor as _contains_tensor,
    _device_matches_target as _device_matches_target,
    _has_meta_tensors,
    _has_overlapping_distinct_storages as _has_overlapping_distinct_storages,
    _meta_storage_identity_key as _meta_storage_identity_key,
    _numpy_byte_intervals as _numpy_byte_intervals,
    _storage_byte_interval as _storage_byte_interval,
    _storage_identity_key as _storage_identity_key,
    _storage_key_from_raw as _storage_key_from_raw,
    _tensor_or_base_has_grad as _tensor_or_base_has_grad,
    _tensor_will_clone_storage as _tensor_will_clone_storage,
)
from proofline.experiments.measurement.timing import Collector, Samples
from proofline.experiments.measurement.trial import (
    Device,
    Template,
    Trial,
    prepare_inputs,
    resolve_device,
)
from proofline.experiments.measurement.type_inspection import (
    _class_has_custom_copy_hooks as _class_has_custom_copy_hooks,
    _class_has_shadowed_slots as _class_has_shadowed_slots,
    _collect_module_slot_state as _collect_module_slot_state,
    _collect_orig_mutable_ids as _collect_orig_mutable_ids,
    _has_custom_copy_protocol as _has_custom_copy_protocol,
    _has_custom_metaclass_getattribute as _has_custom_metaclass_getattribute,
    _instance_has_custom_copy_hooks as _instance_has_custom_copy_hooks,
    _is_clean_namedtuple_class as _is_clean_namedtuple_class,
    _safe_type_dict as _safe_type_dict,
    _safe_type_mro as _safe_type_mro,
    _static_cls_attr as _static_cls_attr,
)
from proofline.experiments.measurement.validation import (
    _finite_nonneg_num as _finite_nonneg_num,
    _finite_num as _finite_num,
    _finite_pos_num as _finite_pos_num,
    _safe_parse_bounded_int as _safe_parse_bounded_int,
    _validate_leaf_parity_record as _validate_leaf_parity_record,
    attach_bench_to_plan as attach_bench_to_plan,
    format_bench_report as format_bench_report,
    validate_bench_report as validate_bench_report,
)
from proofline.experiments.measurement.workload import (
    _canonical_elem_sort_key as _canonical_elem_sort_key,
    _canonical_input_signature as _canonical_input_signature,
    _factory_signature as _factory_signature,
    _module_structure_fingerprint as _module_structure_fingerprint,
    _parse_bench_dtype_strict,
    build_workload_identity,
    _to_json_lists as _to_json_lists,
)
from proofline.experiments.policy import (
    _DEFAULT,
    DEFAULT_HISTORY_BYTES,
    MeasurementPolicy,
    _Default,
    measurements,
)
from proofline.experiments.semantic import RuntimeCall, RuntimePair, execute_pair
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.ir import BoundTarget

_HISTORY_STRONG_BUDGET_BYTES: int = DEFAULT_HISTORY_BYTES


def benchmark_pair(
    baseline: RuntimeCall | nn.Module | Callable[..., Any],
    candidate: RuntimeCall | nn.Module | Callable[..., Any],
    example_input: Any,
    *,
    dtype: str | torch.dtype | _Default = _DEFAULT,
    backend: str | None = None,
    warmup: int | _Default = _DEFAULT,
    iters: int | _Default = _DEFAULT,
    flush_l2: bool = True,
    flush_l2_mb: float | None = None,
    allow_shared_gpu: bool = False,
    allow_unisolated_module: bool = False,
    check_parity: bool = True,
    rtol: float | None = None,
    atol: float | None = None,
    seed: int | _Default = _DEFAULT,
    eval_mode: bool = True,
    max_regression_pct: float | None = None,
    label_baseline: str = "baseline",
    label_candidate: str = "candidate",
    target: str | GPU | ConstraintIR | BoundTarget | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> dict[str, Any]:
    """Run an interleaved, L2-perturbed paired benchmark with strict parity, isolation, and workload fingerprinting."""
    defaults: dict[str, Any] = effective_settings("bench")
    if dtype is _DEFAULT:
        dtype = defaults["dtype"]
    if warmup is _DEFAULT:
        warmup = defaults["warmup"]
    if iters is _DEFAULT:
        iters = defaults["iters"]
    resolved_seed: int = defaults["seed"] if isinstance(seed, _Default) else seed
    return execute_pair(
        _measure,
        baseline,
        candidate,
        example_input,
        target=target,
        batch_size=batch_size,
        prompt_len=prompt_len,
        context_len=context_len,
        dtype=dtype,
        backend=backend,
        warmup=warmup,
        iters=iters,
        flush_l2=flush_l2,
        flush_l2_mb=flush_l2_mb,
        allow_shared_gpu=allow_shared_gpu,
        allow_unisolated_module=allow_unisolated_module,
        check_parity=check_parity,
        rtol=rtol,
        atol=atol,
        seed=resolved_seed,
        eval_mode=eval_mode,
        max_regression_pct=max_regression_pct,
        label_baseline=label_baseline,
        label_candidate=label_candidate,
    )


def _measure(
    pair: RuntimePair,
    *,
    warmup: int,
    iters: int,
    flush_l2: bool,
    flush_l2_mb: float | None,
    allow_shared_gpu: bool,
    allow_unisolated_module: bool,
    check_parity: bool,
    rtol: float | None,
    atol: float | None,
    max_regression_pct: float | None,
) -> dict[str, Any]:
    baseline: Callable[..., Any] = pair.baseline.model
    candidate: Callable[..., Any] = pair.candidate.model
    backend: str | None = pair.backend
    dtype: str | torch.dtype = pair.dtype
    eval_mode: bool = pair.eval_mode
    seed: int = pair.seed
    example_input: Any = pair.inputs
    label_baseline: str = pair.baseline.label
    label_candidate: str = pair.candidate.label

    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be an integer >= 0, got {warmup!r}")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError(f"iters must be an integer >= 1, got {iters!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > (2**63 - 1):
        raise ValueError(f"seed must be an integer in [0, 2^63-1], got {seed!r}")
    if not isinstance(label_baseline, str) or not label_baseline.strip():
        raise ValueError(f"label_baseline must be a non-empty string, got {label_baseline!r}")
    if not isinstance(label_candidate, str) or not label_candidate.strip():
        raise ValueError(f"label_candidate must be a non-empty string, got {label_candidate!r}")
    flush_l2_b = _require_bool(flush_l2, "flush_l2")
    allow_shared_b = _require_bool(allow_shared_gpu, "allow_shared_gpu")
    allow_uniso_mod_b = _require_bool(allow_unisolated_module, "allow_unisolated_module")
    check_parity_b = _require_bool(check_parity, "check_parity")
    eval_mode_b = _require_bool(eval_mode, "eval_mode")

    eff_rtol_in = _require_nonneg_finite(rtol, "rtol") if rtol is not None else None
    eff_atol_in = _require_nonneg_finite(atol, "atol") if atol is not None else None
    max_reg_f: float | None = (
        _require_finite(max_regression_pct, "max_regression_pct") if max_regression_pct is not None else None
    )
    measurement: MeasurementPolicy = measurements["paired"]
    if flush_l2_mb is not None:
        fl_mb_f = _require_nonneg_finite(flush_l2_mb, "flush_l2_mb")
        if fl_mb_f <= 0.0:
            raise ValueError(f"flush_l2_mb must be finite and > 0, got {flush_l2_mb!r}")
        # Cap BEFORE byte multiplication so huge finite floats like 1e308 never overflow.
        flush_l2_mb_capped: float | None = min(fl_mb_f, measurement.cache_cap_mib)
    else:
        flush_l2_mb_capped = None

    if _has_meta_tensors(baseline) or _has_meta_tensors(candidate):
        raise ValueError("benchmark_pair requires materialized weights (not meta tensors).")
    # Validate input graph (cycles, container subclasses, overlapping external buffers) BEFORE workload fingerprinting.
    _validate_supported_input_graph(example_input)
    # Fingerprints and cross-boundary alias checks can touch pointers
    # even before either module is prepared for its first forward.
    for t in _collect_all_reachable_tensors((baseline, candidate)):
        if issue := _snapshot_issue(t):
            return {
                "ok": False,
                "reason": f"UNISOLATED_REFUSED_MUTATION: Cannot snapshot {issue}",
                "target_isolation": "UNISOLATED_CALLABLE",
                "evidence_tier": "UNAVAILABLE",
                "gate_passed": False,
            }

    device: Device | dict[str, Any] = resolve_device(backend, allow_shared_b)
    if isinstance(device, dict):
        return device

    tdt, dk = _parse_bench_dtype_strict(dtype)
    def_rtol, def_atol = _default_tolerances(tdt)
    eff_rtol = eff_rtol_in if eff_rtol_in is not None else def_rtol
    eff_atol = eff_atol_in if eff_atol_in is not None else def_atol

    workload_identity = build_workload_identity(
        baseline,
        example_input,
        dtype=dtype,
        eval_mode=eval_mode_b,
        phase_scope="fwd",
        candidate=candidate,
        label_baseline=label_baseline,
        label_candidate=label_candidate,
    )

    trial: Trial = Trial(
        baseline=baseline,
        candidate=candidate,
        example_input=example_input,
        identity=workload_identity,
        device=device,
        dtype=dtype,
        dtype_key=dk,
        torch_dtype=tdt,
        eval_mode=eval_mode_b,
        rtol=eff_rtol,
        atol=eff_atol,
        check_parity=check_parity_b,
        allow_shared=allow_shared_b,
        allow_unisolated=allow_uniso_mod_b,
        flush_l2=flush_l2_b,
        flush_l2_mb=flush_l2_mb_capped,
        seed=seed,
        warmup=warmup,
        iters=iters,
        label_baseline=label_baseline,
        label_candidate=label_candidate,
        regression_limit=max_reg_f,
        policy=measurement,
    )
    with (
        torch.inference_mode(False),
        _saved_torch_global_defaults(),
        _device_context(device.target, device.index),
        _isolated_rng_context(device.target, device.index, seed=None, tracker=trial.rng_tracker),
    ):
        template: Template | dict[str, Any] = prepare_inputs(trial)
        if isinstance(template, dict):
            return template
        probe: Probe | dict[str, Any] = probe_targets(trial, template)
        if isinstance(probe, dict):
            return probe
        samples: Samples | dict[str, Any] = Collector(trial, template, probe).collect()
        if isinstance(samples, dict):
            return samples

    return report(trial, probe, samples)
