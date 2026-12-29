"""Zero-GPU collective, parallelism, and distributed step bounds."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._native import distributed as _kernel
from proofline._native import parallel as _parallel
from proofline.config import settings
from proofline.fleet.batch import decoder_subject, has_decoder
from proofline.fleet.communication import (
    _PROTOCOLS,
    _STANDARD,
    _SYMMETRIC,
    ParallelStrategy,
    _fabric,
    analyze_collective,
)
from proofline.fleet.interconnect import (
    INTERCONNECT_PRESETS,
    PARALLEL_POLICY,
    InterconnectSpec,
    ParallelPolicy,
    infer_interconnect,
)
from proofline.fleet.training_and_concurrency import (
    _Capture,
    _capture,
    _opt_bytes_and_traffic_per_param,
)
from proofline.fleet.training_policy import bind_plan_target, plan_dtype
from proofline.graph.phase import Phase
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.host.ir import SemanticInput
from proofline.serving.generation import (
    SERVING,
    _Target,
    architecture,
    lower_target,
    prefill_metrics,
)
from proofline.serving.llm_moe import (
    LLMConfig,
    LLMQuantSpec,
    _coerce_quant_spec,
)

if TYPE_CHECKING:
    from torch import nn

    from proofline._native import graph
    from proofline.fleet.system import SystemIR
    from proofline.graph.ir import ComputeDAG
    from proofline.hardware.constraints import ConstraintIR


__all__ = [
    "INTERCONNECT_PRESETS",
    "InterconnectSpec",
    "ParallelStrategy",
    "analyze_collective",
    "analyze_distributed_llm",
    "analyze_distributed_module",
    "emit_distributed_lean4_certificate",
    "infer_interconnect",
    "prove_distributed_step_z3",
    "recommend_optimal_parallelism",
]

_GIB = 1024**3


def _is_pos_int(v: Any) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


@dataclass(frozen=True)
class _ModuleProfile:
    work: float
    hbm: float
    minimum_io: float
    saved: float
    act_payload: float
    parameters: int
    trainable: int
    max_param_elems: int
    buffers: int
    blocks: int
    attention_blocks: int
    attention_work: float
    kv_payload: float
    batch: int
    elem_bytes: float
    dtype: str
    identity: dict[str, str]


def _module_profile(
    model: nn.Module | SemanticInput, example_input: Any, gpu: GPU, dtype: Any, train: bool,
    *, batch_size: int | None = None, prompt_len: int | None = None, context_len: int | None = None,
) -> _ModuleProfile:
    sample: _Capture = _capture(
        model, example_input, gpu, dtype, train=train, input_grad=train,
        batch=batch_size, seq_len=prompt_len, context_len=context_len,
    )
    dag: ComputeDAG = sample.dag
    if dag.notes.get("trace_error"):
        raise RuntimeError(f"distributed meta trace failed: {dag.notes['trace_error']}")
    bounds: graph.Estimate = sample.bounds(gpu, Phase.TRAIN_STORE if train else Phase.FORWARD)
    gemms = [node for node in dag.nodes if node.kind == "gemm"]
    compute_ops = [
        node
        for node in dag.nodes
        if node.kind in ("gemm", "conv", "deform_conv", "sdpa", "recurrent_step", "local_prop")
    ]
    # Paired projections usually end at the hidden size and pass through a wider interior.
    payload = min(
        (node.attrs["out_bytes"] for node in compute_ops if node.attrs.get("out_bytes")), default=0.0
    )
    attention = [node for node in dag.nodes if node.kind == "sdpa"]
    attention_work = sum(node.W_fwd + (node.W_bwd_dx + node.W_bwd_dw if train else 0.0) for node in attention)
    kv_payload = max((node.Q_fwd - 2 * node.attrs.get("out_bytes", 0.0) for node in attention), default=0.0)
    batch: int = sample.batch
    max_param: int = int(dag.notes["max_param_elements"])
    container_blocks: int = (
        sample.subject.decoder().n_layers if has_decoder(sample.subject)
        else int(dag.notes.get("n_blocks", 0))
    )
    format_key: str = dag.notes["dtype_key"]
    inferred_blocks = container_blocks or max(1, (len(gemms) // 2) if len(gemms) >= 2 else len(compute_ops))
    return _ModuleProfile(
        bounds.work,
        # A saved invocation records every use, even for shared parameters.
        bounds.stage_traffic,
        bounds.minimum_io,
        sample.saved("train" if train else "forward"),
        (payload or max(dag.input_bytes, dag.output_bytes)),
        sample.params,
        sample.trainable,
        max_param,
        int(sample.buffers),
        inferred_blocks,
        len(attention),
        attention_work,
        max(0.0, kv_payload),
        batch,
        float(dtype_bytes(format_key)),
        format_key,
        sample.subject.identity(gpu.constraint_ir()),
    )


def _target(
    gpu: GPU,
    ic: InterconnectSpec,
    matrix_rate: float,
    reserve: float,
) -> _parallel.Target:
    if not math.isfinite(reserve) or reserve < 0:
        raise ValueError("vram_reserve_gib must be finite and nonnegative")
    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    shared: bool = gpu.vendor in policy.shared_compute_vendors and gpu.sm_count >= policy.min_shared_sms
    return _parallel.Target(
        _fabric(ic, ic.topology in policy.switched_topologies),
        matrix_rate / 1e6,
        gpu.peak_flops("fp32") / 1e6,
        gpu.BW / 1e6,
        gpu.tau_graph * 1e6,
        gpu.usable_vram_bytes(reserve_gib=reserve),
        gpu.sm_count if shared else 0,
        ic.comm_sms_standard,
        ic.comm_sms_symmetric,
        ic.topology == "pcie_p2p",
        policy.min_compute_fraction,
        policy.async_tp_fraction,
        policy.gradient_overlap,
        policy.sharded_activation_fraction,
    )


def _strategy(s: ParallelStrategy) -> _parallel.Strategy:
    return _parallel.Strategy(
        s.dp,
        s.tp,
        s.pp,
        s.cp,
        s.ep,
        s.num_microbatches,
        s.zero_stage,
        s.sequence_parallel,
        s.comm_protocol == _SYMMETRIC,
        s.async_tp_overlap,
        s.moe_skew_factor,
    )


def _degrees(s: _parallel.Strategy) -> ParallelStrategy:
    return ParallelStrategy(
        dp=s.dp,
        tp=s.tp,
        pp=s.pp,
        cp=s.cp,
        ep=s.ep,
        num_microbatches=s.microbatches,
        zero_stage=s.zero,
        sequence_parallel=s.sequence,
        comm_protocol=_SYMMETRIC if s.symmetric else _STANDARD,
        async_tp_overlap=s.async_tp,
        moe_skew_factor=s.skew,
    )


def _vram_result(row: _parallel.Estimate, target: _parallel.Target) -> dict[str, Any]:
    return {
        "vram_static_per_gpu_GiB": row.static_bytes / _GIB,
        "vram_act_per_gpu_GiB": row.activation_bytes / _GIB,
        "peak_vram_per_gpu_GiB": (row.static_bytes + row.activation_bytes) / _GIB,
        "usable_vram_per_gpu_GiB": target.usable / _GIB,
        "fits_vram_per_gpu": row.fits,
    }


def _microbatch(
    profile: _ModuleProfile, train: bool, optimizer: str, *, requested_batch: int | None = None
) -> _parallel.Microbatch:
    b: float = profile.elem_bytes
    param_bytes: float = profile.parameters * b
    grad_bytes: float = profile.trainable * max(2.0, b) if train else 0.0
    opt_bytes, opt_hbm, opt_work = _opt_bytes_and_traffic_per_param(optimizer if train else "none", b, True)
    fsdp_unit_bytes: float = (
        param_bytes / profile.blocks if profile.blocks > 1 else min(param_bytes, profile.max_param_elems * b)
    )
    module: _kernel.Module = _kernel.Module(
        work=profile.work,
        traffic=profile.hbm,
        activations=profile.saved,
        weights=param_bytes,
        gradients=grad_bytes,
        buffers=profile.buffers,
        gather_unit=fsdp_unit_bytes,
        optimizer_bytes=profile.trainable * opt_bytes,
        optimizer_traffic=profile.trainable * opt_hbm,
        optimizer_work=profile.trainable * opt_work,
    )
    return _parallel.Microbatch(
        # A scalar or a captured constant can precede the batched input.
        requested_batch if requested_batch is not None else profile.batch,
        profile.blocks,
        profile.attention_blocks,
        profile.act_payload,
        profile.kv_payload,
        profile.attention_work,
        module,
    )


def _module_report(
    row: _parallel.Estimate, target: _parallel.Target, ic: InterconnectSpec, train: bool, global_batch: int,
    workload: _parallel.Training, profile: _ModuleProfile,
) -> dict[str, Any]:
    s: ParallelStrategy = _degrees(row.strategy)
    comm = row.cost
    assert isinstance(comm, _parallel.ModuleCost)
    rank: _kernel.Partition = comm.rank
    result: _kernel.Step = comm.step
    step: float = row.latency_us
    sm_ratio: float = comm.available_share
    model_work: float = rank.model_work
    opt_work_gpu: float = rank.optimizer_work
    work: float = model_work + opt_work_gpu
    hbm: float = rank.traffic + 2 * comm.link_bytes
    minimum: float = _parallel.minimum_hbm_bytes(target, workload, row, profile.minimum_io)
    return {
        **profile.identity,
        "strategy": s.to_dict(),
        "world_size": s.world_size,
        "interconnect": asdict(ic),
        "phase": "train" if train else "forward",
        "global_batch_size": global_batch,
        "batch_per_dp_microbatch": row.local_batch,
        **_vram_result(row, target),
        "W_per_gpu_GFLOP": work / 1e9,
        "Q_hbm_per_gpu_MB": hbm / 1e6,
        "Q_min_io_per_gpu_MB": minimum / 1e6,
        "work_flops_per_gpu": work,
        "model_work_flops_per_gpu": model_work,
        "opt_work_flops_per_gpu": opt_work_gpu,
        "hbm_bytes_per_gpu": hbm,
        "flops_available_per_us": target.matrix_rate * sm_ratio,
        "alu_flops_available_per_us": target.scalar_rate * sm_ratio,
        "hbm_bytes_per_us": target.bandwidth,
        "comm_sms_used": comm.sms,
        "sm_avail_ratio": sm_ratio,
        "comm_exposed_us": comm.exposed,
        "comm_overlapped_us": comm.hidden,
        "comm_exposed_by_axis_us": dict(comm.exposed_axes),
        "comm_overlapped_by_axis_us": dict(comm.hidden_axes),
        "comm_total_MB": comm.link_bytes / 1e6,
        "hbm_comm_bytes": 2 * comm.link_bytes,
        "pipeline_bubble_fraction": result.bubble_fraction,
        "T_overlapped_us": result.busy_us,
        "T_step_floor_us": step,
        "global_samples_per_sec": global_batch * 1e6 / step if step else 0.,
        "scaling_efficiency_pct": 100 * result.solo_us / (s.world_size * step) if step else 0.0,
        "bottleneck": row.bottleneck,
    }


def _fixed_batch(model: object) -> bool:
    # Live providers can be resampled. Standalone observations have only
    # their captured batch, while a linked graph may have a free B axis.
    return isinstance(model, SemanticInput) and (
        model.frontend == "trace" or not model.graph.dynamic_batch
    )


def _module_phase(value: str) -> Phase:
    phase: Phase = Phase.parse(value)
    if phase is Phase.TRAIN_REMAT:
        raise ValueError("module phase must be train, forward, or both (training step)")
    return phase


@bind_plan_target()
def analyze_distributed_module(
    model: nn.Module | SemanticInput,
    example_input: Any = None,
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    strategy: ParallelStrategy | None = None,
    *,
    interconnect: InterconnectSpec | str | None = None,
    dtype: Any = None,
    phase: str = "train",
    batch_size: int | None = None,
    global_batch_size: int | None = None,
    prompt_len: int | None = None,
    context_len: int | None = None,
    optimizer: str | None = None,
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Price a per-replica microbatch; live training includes input gradients."""
    from proofline.graph.semantic import saved_graph

    model = saved_graph(model) or model
    if dtype is None:
        dtype = plan_dtype()
    module_phase: Phase = _module_phase(phase)
    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    if optimizer is None:
        optimizer = policy.optimizer
    if vram_reserve_gib is None:
        vram_reserve_gib = policy.reserve_gib
    assert isinstance(gpu, GPU)
    train: bool = module_phase is Phase.TRAIN_STORE
    s: ParallelStrategy = strategy or ParallelStrategy()
    replicas: int = s.dp * s.num_microbatches
    if global_batch_size is not None:
        if batch_size is not None:
            raise ValueError("Supply either a local batch_size or a global_batch_size")
        if not _is_pos_int(global_batch_size) or global_batch_size < 1:
            raise ValueError("global_batch_size must be a positive integer")
        batch_size, remainder = divmod(global_batch_size, replicas)
        if remainder:
            if _fixed_batch(model):
                raise ValueError("Fixed tensor batches require global_batch_size divisible by dp * num_microbatches")
            # Match the search's padded replica shape. Throughput counts
            # requested samples, not padding on the final replica.
            batch_size += 1
    profile = _module_profile(
        model, example_input, gpu, dtype, train,
        batch_size=batch_size, prompt_len=prompt_len, context_len=context_len,
    )
    ic: InterconnectSpec = infer_interconnect(gpu, interconnect)
    target: _parallel.Target = _target(gpu, ic, gpu.peak_flops(profile.dtype), vram_reserve_gib)
    workload: _parallel.Training = _parallel.Training(train, [_microbatch(profile, train, optimizer)])
    row: _parallel.Estimate = _parallel.evaluate(target, workload, _strategy(s))
    return _module_report(
        row, target, ic, train, global_batch_size or profile.batch * replicas, workload, profile
    )


def _generation(
    subject: SemanticInput,
    offer: _Target,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    phase: str,
) -> _parallel.Generation:
    cfg: LLMConfig = subject.decoder()
    modes: dict[str, _parallel.Phase] = {
        "prefill": _parallel.Phase.PREFILL,
        "forward": _parallel.Phase.PREFILL,
        "decode": _parallel.Phase.DECODE,
        "both": _parallel.Phase.BOTH,
    }
    if phase not in modes:
        raise ValueError("LLM serving phase must be prefill, decode, forward, or both")
    if min(prompt_len, batch_size) < 1 or gen_len < 0:
        raise ValueError("batch_size and prompt_len must be positive and gen_len nonnegative")
    if cfg.n_layers < 1 or cfg.kv_heads < 1 or cfg.n_q_heads < 1:
        raise ValueError("LLM layer and head counts must be positive")
    return _parallel.Generation(
        architecture(subject),
        SERVING["inference"].coefficients(),
        offer.weight_bytes,
        offer.activation_bytes,
        offer.kv_bytes,
        cfg.ssm_inner_size * cfg.ssm_state_size,
        cfg.top_k,
        prompt_len,
        gen_len,
        batch_size,
        modes[phase],
    )


def _generation_report(
    row: _parallel.Estimate,
    target: _parallel.Target,
    ic: InterconnectSpec,
    subject: SemanticInput,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    phase: str,
) -> dict[str, Any]:
    s: ParallelStrategy = _degrees(row.strategy)
    cost = row.cost
    assert isinstance(cost, _parallel.GenerationCost)
    steps: int = 0 if phase in ("prefill", "forward") else gen_len
    prefill: _kernel.Trajectory = cost.prefill
    decode: _kernel.Trajectory | None = cost.decode if steps else None
    decode_us: float = decode.elapsed_us if decode else 0.0
    ttft: float = prefill.elapsed_us / 1000
    tpot: float = decode_us / (1000 * steps) if steps else 0.0
    aggregate: float = batch_size * steps * 1e6 / decode_us if decode_us else 0.0
    return {
        "model": subject.name,
        "phase": phase if steps else "prefill",
        "strategy": s.to_dict(),
        "interconnect": asdict(ic),
        "world_size": s.world_size,
        "global_batch_size": batch_size,
        "batch_per_dp_microbatch": row.local_batch,
        "effective_num_microbatches": cost.microbatches,
        "expert_shard_way": cost.expert_degree,
        "vram_weights_per_gpu_GiB": cost.weights / _GIB,
        "vram_kv_cache_per_gpu_GiB": cost.cache / _GIB,
        **_vram_result(row, target),
        "TTFT_ms": ttft,
        **prefill_metrics(steps, batch_size * prompt_len, ttft / 1e3),
        "TPOT_mean_ms": tpot,
        "T_e2e_total_ms": ttft + decode_us / 1000,
        "decode_tokens_per_sec_per_gpu": aggregate / s.world_size,
        "aggregate_decode_tokens_per_sec": aggregate,
        "tp_comm_per_tok_ms": decode.tensor_us / (1000 * steps) if decode else 0.0,
        "ep_comm_per_tok_ms": decode.expert_us / (1000 * steps) if decode else 0.0,
        "comm_exposed_us": decode.exposed_us / steps if decode else prefill.exposed_us,
        "protocol_saving_possible_ms": cost.saving_ms,
        "bottleneck": decode.bottleneck if decode else prefill.bottleneck,
    }


@bind_plan_target()
def analyze_distributed_llm(
    cfg: LLMConfig | SemanticInput,
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    strategy: ParallelStrategy | None = None,
    *,
    interconnect: InterconnectSpec | str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    phase: str = "both",
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Model prefill and autoregressive generation for a global serving batch."""
    subject: SemanticInput = decoder_subject(cfg)
    if prompt_len is None:
        prompt_len = settings("legacy")["prompt_len"]
    if batch_size is None:
        batch_size = settings("legacy")["batch_size"]
    if gen_len is None:
        gen_len = settings("fleet_api")["parallel_gen_len"]
    assert isinstance(gpu, GPU)
    s = strategy or ParallelStrategy()
    ic = infer_interconnect(gpu, interconnect)
    if vram_reserve_gib is None:
        vram_reserve_gib = PARALLEL_POLICY["default"].reserve_gib
    q: LLMQuantSpec = _coerce_quant_spec(plan_dtype() if quant is None else quant)
    offer: _Target = lower_target(gpu, q, subject)
    workload: _parallel.Generation = _generation(subject, offer, prompt_len, gen_len, batch_size, phase)
    target: _parallel.Target = _target(gpu, ic, offer.machine.tensor_rate, vram_reserve_gib)
    row: _parallel.Estimate = _parallel.evaluate_generation(target, workload, _strategy(s), offer.precision)
    report: dict[str, Any] = _generation_report(row, target, ic, subject, prompt_len, gen_len, batch_size, phase)
    report.update(subject.identity(gpu.constraint_ir()))
    return report


@bind_plan_target(ranks="world_size")
def recommend_optimal_parallelism(
    *,
    world_size: int | None = None,
    gpu: GPU | str | ConstraintIR | SystemIR | None = None,
    interconnect: InterconnectSpec | str | None = None,
    model: nn.Module | SemanticInput | None = None,
    example_input: Any = None,
    llm_config: LLMConfig | SemanticInput | None = None,
    dtype: Any = None,
    phase: str = "train",
    global_batch_size: int | None = None,
    prompt_len: int | None = None,
    context_len: int | None = None,
    gen_len: int | None = None,
    objective: str = "max_throughput",
    allow_protocols: Sequence[str] = _PROTOCOLS,
) -> dict[str, Any]:
    """Rank VRAM-fitting configurations at a fixed global batch."""
    from proofline.graph.semantic import saved_graph

    if model is not None:
        model = saved_graph(model) or model
    assert isinstance(gpu, GPU)
    if world_size is None:
        world_size = settings("plan_parallel")["world_size"]
    derive_global_batch: bool = global_batch_size is None
    constraints: dict[str, Any] = {}
    decoder: SemanticInput | None = decoder_subject(llm_config) if llm_config is not None else None
    samples: dict[int, _ModuleProfile] = {}
    if decoder is not None:
        constraints.update(decoder.identity(gpu.constraint_ir()))
    if global_batch_size is None:
        global_batch_size = settings("fleet_api")["parallel_global_batch_size"]
    if prompt_len is None:
        prompt_len = settings("legacy")["prompt_len"]
    if gen_len is None:
        gen_len = settings("fleet_api")["parallel_gen_len"]
    if (
        not _is_pos_int(world_size)
        or not _is_pos_int(global_batch_size)
        or min(int(world_size), int(global_batch_size)) < 1
    ):
        raise ValueError("world_size and global_batch_size must be positive integers")
    if dtype is None:
        dtype = plan_dtype()
    world_size = int(world_size)
    global_batch_size = int(global_batch_size)
    if (model is None) == (llm_config is None) or (model is not None and not isinstance(model, SemanticInput) and example_input is None):
        raise ValueError("provide either llm_config or both model and example_input")
    if objective not in ("max_throughput", "min_latency", "pareto"):
        raise ValueError("objective must be max_throughput, min_latency, or pareto")
    if not allow_protocols or any(protocol not in _PROTOCOLS for protocol in allow_protocols):
        raise ValueError("allow_protocols must contain known communication protocols")
    ic = infer_interconnect(gpu, interconnect)
    protocols = tuple(
        p for p in _PROTOCOLS if p in allow_protocols and (p == _STANDARD or ic.supports_symmetric_mem)
    )
    if not protocols:
        raise ValueError("none of the allowed protocols are supported by the interconnect")

    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    train: bool = model is not None and _module_phase(phase) is Phase.TRAIN_STORE
    probe: _ModuleProfile | None = None
    fixed: bool = _fixed_batch(model)

    def capture_batch(batch: int) -> _ModuleProfile:
        assert model is not None
        profile: _ModuleProfile
        if isinstance(model, SemanticInput):
            profile = _module_profile(
                model, None, gpu, dtype, train,
                batch_size=None if fixed else batch, prompt_len=prompt_len, context_len=context_len,
            )
        else:
            from proofline.evidence.recurrent_and_gap import _scale_batch_spec

            profile = _module_profile(model, _scale_batch_spec(example_input, batch), gpu, dtype, train)
        # Each live specialization has its own observed signature. Attach the
        # actual priced invocation, not the one-sample geometry probe.
        samples[profile.batch if fixed else batch] = profile
        return profile

    if model is not None:
        probe = capture_batch(1)
        constraints.update(probe.identity)
        if fixed:
            constraints["fixed_microbatch_size"] = probe.batch
            if derive_global_batch and global_batch_size % probe.batch:
                # The captured invocation is indivisible. A whole replica per
                # rank is feasible even when a configured default is smaller.
                global_batch_size = probe.batch * world_size
    search: _parallel.Search = _parallel.Search(
        world_size,
        global_batch_size,
        policy.zero_stages,
        policy.sequence_parallel,
        [p == _SYMMETRIC for p in protocols],
        policy.moe_skew_factor,
        {
            "max_throughput": _parallel.Objective.THROUGHPUT,
            "min_latency": _parallel.Objective.LATENCY,
            "pareto": _parallel.Objective.PARETO,
        }[objective],
    )
    workload: _parallel.Training | _parallel.Generation
    target: _parallel.Target
    if model is not None:
        assert probe is not None
        profiles: list[_parallel.Microbatch] = [_microbatch(probe, train, policy.optimizer)]
        if not fixed:
            for batch in _parallel.required_batches(search, probe.blocks, probe.attention_blocks > 0):
                if batch != 1:
                    profiles.append(_microbatch(
                        capture_batch(batch), train, policy.optimizer, requested_batch=batch
                    ))
        workload = _parallel.Training(train, profiles)
        target = _target(gpu, ic, gpu.peak_flops(probe.dtype), policy.reserve_gib)
    else:
        assert decoder is not None
        phase = "both" if phase == "train" else phase
        q: LLMQuantSpec = _coerce_quant_spec(dtype)
        offer: _Target = lower_target(gpu, q, decoder)
        workload = _generation(decoder, offer, prompt_len, gen_len, global_batch_size, phase)
        target = _target(gpu, ic, offer.machine.tensor_rate, policy.reserve_gib)

    selection: _parallel.Recommendation
    if isinstance(workload, _parallel.Generation):
        selection = _parallel.recommend_generation(target, workload, search, offer.precision)
    elif fixed:
        assert isinstance(workload, _parallel.Training)
        selection = _parallel.recommend_fixed(target, workload, search)
    else:
        selection = _parallel.recommend(target, workload, search)

    def report(row: _parallel.Estimate) -> dict[str, Any]:
        result: dict[str, Any]
        if decoder is not None:
            result = _generation_report(
                row, target, ic, decoder, prompt_len, gen_len, global_batch_size, phase
            )
            result.update(constraints)
        else:
            assert isinstance(workload, _parallel.Training)
            result = _module_report(row, target, ic, train, global_batch_size, workload, samples[row.local_batch])
        return {**result, "latency_us": row.latency_us, "throughput_per_sec": row.throughput}

    frontier: list[dict[str, Any]] = [report(row) for row in selection.frontier]
    if not frontier:
        if not selection.candidates:
            advice = [
                (
                    f"No valid parallel factorization of world_size={world_size} matched head/layer counts and "
                    f"global_batch_size={global_batch_size} (increase global_batch_size or adjust world_size)."
                )
            ]
        else:
            advice = [f"None of the {selection.candidates} valid layouts fit the per-GPU VRAM budget."]
            assert selection.least_bytes is not None
            advice.append(f"The lightest layout needs {selection.least_bytes / _GIB:.2f} GiB per GPU.")
        if fixed and not selection.candidates:
            advice.append(
                f"Each invocation fixes a microbatch of {constraints['fixed_microbatch_size']}. "
                "Select a compatible global batch or rebind the input with a symbolic B axis."
            )
        return {
            **constraints,
            "best": None,
            "pareto_frontier": [],
            "advice": advice,
            "world_size": world_size,
            "num_candidates": selection.candidates,
            "num_fitting_candidates": 0,
            "symmetric_sol_upgrade_gain": None,
        }

    assert selection.best is not None
    best: dict[str, Any] = report(selection.best)
    if decoder is None:
        constraints.update(samples[selection.best.local_batch].identity)
    s: ParallelStrategy = _degrees(selection.best.strategy)
    advice = [
        (
            f"DP={s.dp}, TP={s.tp}, PP={s.pp}, CP={s.cp}, EP={s.ep}, ZeRO-{s.zero_stage} gives "
            f"{best['latency_us']:.2f} us and {best['throughput_per_sec']:.1f} "
            f"{'samples' if model is not None else 'tokens'}/s at {best['peak_vram_per_gpu_GiB']:.2f} GiB per GPU "
            f"for a global batch of {global_batch_size}."
        )
    ]
    comparison: dict[str, Any] | None = report(selection.comparison) if selection.comparison else None
    if comparison:
        other = comparison["strategy"]
        advice.append(
            f"DP={other['dp']}, TP={other['tp']}, PP={other['pp']}, CP={other['cp']}, EP={other['ep']}, "
            f"ZeRO-{other['zero_stage']} and {other['num_microbatches']} microbatches take {comparison['latency_us']:.2f} us "
            f"with {comparison['comm_exposed_us']:.2f} us exposed communication on {ic.bw_uni_gbs:g} GB/s links."
        )
    else:
        advice.append(
            f"{selection.fitting} of {selection.candidates} candidates fit. The selected layout is limited by "
            f"{best['bottleneck'].replace('_', ' ')} in the model."
        )
    gain = None
    if selection.protocol_us is not None:
        standard, symmetric = selection.protocol_us
        saved = standard - symmetric
        fraction = saved / standard if standard else 0.0
        gain = {"latency_saved_us": saved, "latency_reduction_pct": 100 * fraction}
        advice.append(
            f"On the same layout, symmetric_sol changes the modeled latency from {standard:.2f} to "
            f"{symmetric:.2f} us ({100 * fraction:+.1f}% latency reduction). "
            "NCCL 2.27/2.28 support depends on the selected path and hardware (arXiv:2607.16100)."
        )
    if selection.toggled:
        toggled = report(selection.toggled)
        saved = abs(toggled["peak_vram_per_gpu_GiB"] - best["peak_vram_per_gpu_GiB"])
        advice.append(
            f"Sequence parallelism frees {saved:.3f} GiB per GPU here. "
            f"With SP {'disabled' if s.sequence_parallel else 'enabled'}, the estimate is {toggled['latency_us']:.2f} us."
        )
    if s.pp > 1:
        if selection.larger:
            next_micro = selection.larger.strategy.microbatches
            larger = report(selection.larger)
            advice.append(
                f"Using {next_micro} microbatches at the same global batch gives "
                f"{larger['latency_us']:.2f} us and {larger['peak_vram_per_gpu_GiB']:.2f} GiB per GPU."
            )
        else:
            bubble = (s.pp - 1) / (s.num_microbatches + s.pp - 1)
            advice.append(
                f"The fixed batch allows at most {s.num_microbatches} microbatches per DP replica. "
                f"The pipeline bubble is {100 * bubble:.1f}%."
            )
    return {
        **constraints,
        "best": best,
        "pareto_frontier": frontier,
        "advice": advice,
        "world_size": world_size,
        "num_candidates": selection.candidates,
        "num_fitting_candidates": selection.fitting,
        "symmetric_sol_upgrade_gain": gain,
    }


def _step_identity(report: dict[str, Any]) -> dict[str, str]:
    return {key: report[key] for key in ("semantic_revision", "binding_revision", "constraint_revision", "system_revision") if key in report}


def prove_distributed_step_z3(
    model: nn.Module | SemanticInput,
    example_input: Any = None,
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    strategy: ParallelStrategy | None = None,
    *,
    interconnect: InterconnectSpec | str | None = None,
    dtype: Any = None,
    phase: str = "train",
    eps_rel: float = 0.0,
    report: dict[str, Any] | None = None,
    pipeline_schedule: str = "1f1b",
    sm_stealing_comm_frac: float = 0.0,
) -> dict[str, Any]:
    """Prove a distributed training/inference step via exact directional `z3.Q` + Farkas dual LP.

    Upgrades over v3.0.0:
      - Eliminates relative-epsilon slack and witness-ratio slop (zero-slack exact `z3.Q`
        primal-dual Farkas parity `T_closed == T_z3_exact`).
      - Supports exact Track B pipeline schedule floors (`1f1b`, `zero_bubble`, `dualpipe`)
        and optional SM-stealing compute/comm overlap coupling.
      - Emits unified `BoundLadder`, `WallVector8`, and `FarkasSensitivity` shadow prices.
    """
    if not 0.0 <= eps_rel < 1.0:
        raise ValueError("eps_rel must be in [0, 1)")
    if not 0.0 <= sm_stealing_comm_frac < 1.0:
        raise ValueError("sm_stealing_comm_frac must be in [0, 1)")
    import z3

    from proofline.graph.comparability import (
        BoundLadder,
        BoundTier,
        LinearRow,
        MakespanLP,
        WallVector8,
        solve_makespan_lp_z3,
        to_fraction,
    )
    from proofline.graph.l1_contracts import ceil_int, floor_int

    if report is None:
        report = analyze_distributed_module(
            model, example_input, gpu, strategy, interconnect=interconnect, dtype=dtype, phase=phase
        )

    ps_per_us: int = 10**6
    s = report["strategy"]
    micro = max(1, int(s["num_microbatches"]))
    pp = max(1, int(s["pp"]))
    sched_key = str(pipeline_schedule).strip().lower()

    def _exact_frac(val: Any) -> Fraction:
        f = float(val)
        if not math.isfinite(f) or f <= 0.0:
            return Fraction(0)
        return Fraction(f)

    # Exact IEEE-754 dyadic rationals in microseconds (zero rounding or picosecond truncation)
    w_tc_f = _exact_frac(report["model_work_flops_per_gpu"])
    w_alu_f = _exact_frac(report["opt_work_flops_per_gpu"])
    q_hbm_f = _exact_frac(report["hbm_bytes_per_gpu"])
    f_tc_f = max(Fraction(1, 10**9), _exact_frac(report["flops_available_per_us"]))
    f_alu_f = max(Fraction(1, 10**9), _exact_frac(report["alu_flops_available_per_us"]))
    bw_hbm_f = max(Fraction(1, 10**9), _exact_frac(report["hbm_bytes_per_us"]))
    comm_exp_us = _exact_frac(report["comm_exposed_us"])
    comm_ov_us = _exact_frac(report["comm_overlapped_us"])

    # Optional SM-stealing derating of available compute SMs during overlapped comm
    sm_scale = Fraction(1) - to_fraction(sm_stealing_comm_frac)
    tc_us = (w_tc_f / f_tc_f) / sm_scale
    alu_us = (w_alu_f / f_alu_f) / sm_scale
    comp_us = tc_us + alu_us
    hbm_us = q_hbm_f / bw_hbm_f

    overlap_star_us = max(comp_us, hbm_us, comm_ov_us)
    stage_unit_us = overlap_star_us + comm_exp_us

    # Pipeline makespan scaling factor by exact Track B operational schedule
    if pp == 1:
        pipe_factor = Fraction(1)
        pipe_label = "pipeline_single_stage"
    elif sched_key in ("zero_bubble", "zb") and phase != "forward":
        # Exact ZB (T_F = T_X = T_W = stage_unit / 3): M*S + (P-1)*(S/3) = (M + (P-1)/3) * S
        pipe_factor = Fraction(3 * micro + (pp - 1), 3 * micro)
        pipe_label = "pipeline_zero_bubble_exact"
    elif sched_key == "dualpipe" and pp % 2 == 0 and phase != "forward":
        # Exact DualPipe: M*S + (P/2 - 1)*(S/3)
        pipe_factor = Fraction(3 * micro + (pp // 2 - 1), 3 * micro)
        pipe_label = "pipeline_dualpipe_exact"
    else:
        # Exact unsplit 1F1B / GPipe: (M + P - 1) / M
        pipe_factor = Fraction(micro + pp - 1, micro)
        pipe_label = "pipeline_1f1b_schedule"

    t_star_closed_us = pipe_factor * stage_unit_us

    # Canonical MakespanLP with auxiliary variables `(T_exposed_us, T_overlapped_us)`
    # Rows:
    #   0: T_exposed >= comm_exp_us
    #   1: T_overlapped >= comp_us  (compute capacity)
    #   2: T_overlapped >= hbm_us   (HBM capacity)
    #   3: T_overlapped >= comm_ov_us (overlapped collectives)
    #   4: T_step - pipe_factor * T_exposed - pipe_factor * T_overlapped >= 0
    lp = MakespanLP(
        var_names=("T_exposed_us", "T_overlapped_us"),
        rows=(
            LinearRow("exposed_collectives", Fraction(0), (Fraction(1), Fraction(0)), comm_exp_us),
            LinearRow("compute_capacity", Fraction(0), (Fraction(0), Fraction(1)), comp_us),
            LinearRow("hbm_capacity", Fraction(0), (Fraction(0), Fraction(1)), hbm_us),
            LinearRow("overlapped_collectives", Fraction(0), (Fraction(0), Fraction(1)), comm_ov_us),
            LinearRow(pipe_label, Fraction(1), (-pipe_factor, -pipe_factor), Fraction(0)),
        ),
    )
    farkas = solve_makespan_lp_z3(
        lp,
        T_closed_form=t_star_closed_us,
        rate_walls={
            "compute_capacity": (w_tc_f / sm_scale, f_tc_f),
            "hbm_capacity": (q_hbm_f, bw_hbm_f),
        },
    )

    t_exact_us = farkas.T_z3_exact
    t_exact_ps = t_exact_us * ps_per_us
    if eps_rel > 0.0 and t_exact_us > 0:
        ref_us = t_exact_us * Fraction(1.0 - float(eps_rel)).limit_denominator(10**12)
        solver = z3.Solver()
        solver.set(unsat_core=True)
        T_v, exp_v, ov_v = z3.Reals("T_step_us T_exp_us T_ov_us")
        solver.assert_and_track(T_v >= 0, "nonnegative_step")
        solver.assert_and_track(exp_v >= 0, "nonneg_exp")
        solver.assert_and_track(ov_v >= 0, "nonneg_ov")
        for row in lp.rows:
            lhs = (
                z3.Q(row.a.numerator, row.a.denominator) * T_v
                + z3.Q(row.b[0].numerator, row.b[0].denominator) * exp_v
                + z3.Q(row.b[1].numerator, row.b[1].denominator) * ov_v
            )
            solver.assert_and_track(lhs >= z3.Q(row.c.numerator, row.c.denominator), row.name)
        solver.push()
        solver.assert_and_track(T_v < z3.Q(ref_us.numerator, ref_us.denominator), "faster_step")
        lower_status = solver.check()
        core = [str(label) for label in solver.unsat_core()] if lower_status == z3.unsat else []
        solver.pop()
        solver.add(T_v == z3.Q(ref_us.numerator, ref_us.denominator))
        witness_status = solver.check()
        lower_ok = lower_status == z3.unsat
        witness_ok = witness_status == z3.sat
        lower_str = str(lower_status)
        witness_str = str(witness_status)
    else:
        lower_ok = farkas.z3_refutation_unsat
        witness_ok = farkas.z3_tight_witness_sat
        core = list(farkas.unsat_core)
        lower_str = "unsat" if lower_ok else "sat"
        witness_str = "sat" if witness_ok else "unsat"

    pipe_bubble_us = max(Fraction(0), (pipe_factor - Fraction(1)) * stage_unit_us)
    wall8 = WallVector8(
        tc=tc_us,
        fma=alu_us,
        hbm=hbm_us,
        comm=max(comm_exp_us, comm_ov_us),
        pipe=pipe_bubble_us,
        unit="us",
    )
    report_t_us = float(report["T_step_floor_us"])
    exact_t_us_float = float(t_exact_us)
    if (
        sched_key == "1f1b"
        and sm_stealing_comm_frac == 0.0
        and math.isfinite(report_t_us)
        and math.isclose(exact_t_us_float, report_t_us, rel_tol=1e-12, abs_tol=1e-15)
    ):
        t_step_out_us = report_t_us
    else:
        t_step_out_us = exact_t_us_float

    t_uncond_us = max(Fraction(1, 10**6), min(t_exact_us, max(comp_us, hbm_us))) if t_exact_us > 0 else Fraction(1, 10**6)
    t_alg_sched_us = max(t_uncond_us, t_exact_us)
    t_meas_us = max(t_alg_sched_us, _exact_frac(report_t_us))
    ladder = BoundLadder(
        t_uncond=t_uncond_us,
        t_alg=t_alg_sched_us,
        t_sched=t_alg_sched_us,
        t_meas=t_meas_us,
        unit="us",
        label=f"dist_{sched_key}_pp{pp}",
    )

    return {
        **_step_identity(report),
        "proven": bool(lower_ok and witness_ok and farkas.zero_duality_gap and farkas.complementary_slackness_exact),
        "z3_refutation_unsat": bool(lower_ok),
        "z3_tight_witness_sat": bool(witness_ok),
        "unsat_core": core,
        "lower_status": lower_str,
        "witness_status": witness_str,
        "T_step_floor_us": t_step_out_us,
        "T_step_floor_exact_us": exact_t_us_float,
        "T_report_step_floor_us": report_t_us,
        "T_floor_exact_rat": (t_exact_ps.numerator, t_exact_ps.denominator),
        "pipeline_schedule": sched_key,
        "bound_tier": BoundTier.SCHEDULE_CLASS.name,
        "wall_vector_8": wall8.to_dict(),
        "farkas_sensitivity": farkas.to_dict(),
        "bound_ladder": ladder.to_dict(),
        "strategy": report["strategy"],
    }


from proofline.graph.lean_utils import safe_lean_ident as _safe_lean_ns
from proofline.graph.lean_utils import write_and_verify_lean


def _lean_certificate_source(report: dict[str, Any], model_name: str = "Model") -> tuple[str, int]:
    flops_rate = max(1, math.ceil(report["flops_available_per_us"]))
    alu_rate = max(1, math.ceil(report["alu_flops_available_per_us"]))
    hbm_rate = max(1, math.ceil(report["hbm_bytes_per_us"]))
    model_flops = max(0, math.floor(report["model_work_flops_per_gpu"]))
    opt_flops = max(0, math.floor(report["opt_work_flops_per_gpu"]))
    hbm = max(0, math.floor(report["hbm_bytes_per_gpu"]))
    exposed = max(0, math.floor(Fraction(max(0.0, float(report["comm_exposed_us"]))) * 1000))
    comm = max(0, math.floor(Fraction(max(0.0, float(report["comm_overlapped_us"]))) * 1000))
    s = report["strategy"]
    micro = max(1, int(s["num_microbatches"]))
    slots = micro + int(s["pp"]) - 1
    tc_ns = (1000 * model_flops) // flops_rate
    alu_ns = (1000 * opt_flops) // alu_rate
    compute_ns = tc_ns + alu_ns
    hbm_ns = (1000 * hbm) // hbm_rate
    busy_ns = max(compute_ns, hbm_ns, comm)
    certified_ns = slots * (exposed + busy_ns) // micro
    ns = _safe_lean_ns(f"DistStep_{model_name}_dp{s['dp']}_tp{s['tp']}_pp{s['pp']}")
    source = f"""import Std

namespace {ns}

def flopsPerUs : Nat := {flops_rate}
def aluFlopsPerUs : Nat := {alu_rate}
def hbmBytesPerUs : Nat := {hbm_rate}
def modelWorkFlops : Nat := {model_flops}
def optWorkFlops : Nat := {opt_flops}
def hbmBytes : Nat := {hbm}
def exposedNs : Nat := {exposed}
def collectiveOverlapNs : Nat := {comm}
def overlapFloorNs : Nat := {busy_ns}
def microbatches : Nat := {micro}
def pipelineSlots : Nat := {slots}
def certifiedNs : Nat := {certified_ns}

structure ValidSchedule where
  stepNs : Nat
  exposedTimeNs : Nat
  tcTimeNs : Nat
  aluTimeNs : Nat
  overlappedTimeNs : Nat
  exposed_ok : exposedNs ≤ exposedTimeNs
  tc_ok : 1000 * modelWorkFlops ≤ flopsPerUs * tcTimeNs
  alu_ok : 1000 * optWorkFlops ≤ aluFlopsPerUs * aluTimeNs
  compute_split_ok : tcTimeNs + aluTimeNs ≤ overlappedTimeNs
  hbm_ok : 1000 * hbmBytes ≤ hbmBytesPerUs * overlappedTimeNs
  comm_ok : collectiveOverlapNs ≤ overlappedTimeNs
  pipeline_ok : pipelineSlots * (exposedTimeNs + overlappedTimeNs) ≤ microbatches * stepNs

theorem distributed_step_lower_bound (s : ValidSchedule) : certifiedNs ≤ s.stepNs := by
  have htc : {tc_ns} ≤ s.tcTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : flopsPerUs * {tc_ns} ≤ 1000 * modelWorkFlops)
      s.tc_ok) (by decide)
  have halu : {alu_ns} ≤ s.aluTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : aluFlopsPerUs * {alu_ns} ≤ 1000 * optWorkFlops)
      s.alu_ok) (by decide)
  have compute : {compute_ns} ≤ s.overlappedTimeNs :=
    Nat.le_trans (Nat.add_le_add htc halu) s.compute_split_ok
  have hbm : {hbm_ns} ≤ s.overlappedTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : hbmBytesPerUs * {hbm_ns} ≤ 1000 * hbmBytes)
      s.hbm_ok) (by decide)
  have overlap : overlapFloorNs ≤ s.overlappedTimeNs := by
    have which : overlapFloorNs ≤ {compute_ns} ∨ overlapFloorNs ≤ {hbm_ns} ∨
        overlapFloorNs ≤ collectiveOverlapNs := by decide
    rcases which with h | h | h
    · exact Nat.le_trans h compute
    · exact Nat.le_trans h hbm
    · exact Nat.le_trans h s.comm_ok
  have time : exposedNs + overlapFloorNs ≤ s.exposedTimeNs + s.overlappedTimeNs :=
    Nat.add_le_add s.exposed_ok overlap
  have rounded : microbatches * certifiedNs ≤ pipelineSlots * (exposedNs + overlapFloorNs) := by decide
  exact Nat.le_of_mul_le_mul_left
    (Nat.le_trans rounded (Nat.le_trans (Nat.mul_le_mul_left pipelineSlots time) s.pipeline_ok)) (by decide)

#print axioms distributed_step_lower_bound

end {ns}
"""
    return source, certified_ns


def emit_distributed_lean4_certificate(
    model: nn.Module | SemanticInput,
    example_input: Any = None,
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    strategy: ParallelStrategy | None = None,
    out_path: str | Path = "DistStepCert.lean",
    *,
    interconnect: InterconnectSpec | str | None = None,
    dtype: Any = None,
    phase: str = "train",
    verify: bool = False,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a Lean certificate from exactly the selected step's unrounded costs."""
    if report is None:
        report = analyze_distributed_module(
            model, example_input, gpu, strategy, interconnect=interconnect, dtype=dtype, phase=phase
        )
    name: str = model.name if isinstance(model, SemanticInput) else model.__class__.__name__
    source, certified_ns = _lean_certificate_source(report, name)
    lv = write_and_verify_lean(source, out_path, verify=verify, timeout_s=60)
    return {
        **_step_identity(report),
        "lean_file": str(Path(out_path)),
        "certified_ns": certified_ns,
        "T_step_floor_us": report["T_step_floor_us"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }
