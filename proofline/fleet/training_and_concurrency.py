"""
training_and_concurrency -- Full 6-Stage Training Step Saturation Planner, Multi-Program /
                            Multi-Seed Concurrent Roofline Lower Bounds, Residual GPU Envelopes,
                            and Formal Z3 + Lean 4 Multi-Stream Conservation Proofs.

Addresses two coupled real-world questions under an explicit idealized roofline/scheduling model:
  1. Single-Job Training Saturation (`analyze_training_saturation`):
     - Full 6-stage training step model: Forward + Backward (dX/dW) + Saved-Activation/Remat +
       Gradient Clipping + Optimizer State Update (`AdamW` fused vs unfused, 8-bit, SGD) +
       Host-to-Device (`H2D`) Data Pipeline overlap.
     - Exact linear VRAM budget `V_static(params, grads, master_fp32, opt_states) + B * A_sample`:
       computes maximum safe micro-batch `B_max_vram_store` / `B_max_vram_remat` (avoiding WDDM
       shared-memory PCIe paging), compute-saturating micro-batch `B_saturation`, net throughput
       gain/loss of activation checkpointing, optimal `grad_accum_steps`, and minimum DataLoader
       throughput required to prevent GPU starvation.
  2. Multi-Program / Multi-Seed Concurrent Execution (`analyze_concurrent_workloads`,
     `sweep_optimal_job_packing`, `residual_gpu_envelope`, `prove_concurrent_makespan_z3`,
     `emit_concurrent_lean4_certificate`):
     - Models `P` homogeneous or heterogeneous workloads sharing one GPU's Tensor Cores, FP32 ALUs,
       SFUs, HBM bandwidth, L2 cache capacity, VRAM capacity, and PCIe link.
     - Captures orthogonal compute+memory overlap (`T_conc < sum T_solo`), same-unit contention,
       L2 cache co-residency vs cross-job eviction cliff, VRAM sum-overflow PCIe paging cliff
       (`concurrent_slower_than_serial`), and multi-process vs single-process `vmap` / shared-weight
       packing (`P*` optimal concurrency when scientific fairness locks single-job `batch_size`).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from proofline._native import inference, training
from proofline._native import saturation as native
from proofline.config import settings
from proofline.fleet.batch import decoder_subject, has_decoder, stage_check
from proofline.fleet.concurrent_certificates import (
    emit_concurrent_lean4_certificate,
    prove_concurrent_makespan_z3,
)
from proofline.fleet.packing import (
    ConcurrentWorkloadSpec,
    _job,
    _resources,
    analyze_concurrent_workloads,
    format_packing,
    sweep_optimal_job_packing,
)
from proofline.fleet.post_training import (
    analyze_diffusion_generation,
    analyze_grpo_step,
    analyze_lora_training,
)
from proofline.fleet.training_policy import (
    Concurrency,
    Optimizer,
    Saturation,
    bind_plan_target,
    concurrency,
    optimizers,
    plan_dtype,
    saturation,
)
from proofline.graph.phase import Phase
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.serving.llm_moe import LLMConfig, LLMQuantSpec

__all__ = [
    "ConcurrentWorkloadSpec", "analyze_concurrent_workloads", "analyze_diffusion_generation",
    "analyze_grpo_step", "analyze_lora_training", "analyze_training_saturation",
    "emit_concurrent_lean4_certificate", "prove_concurrent_makespan_z3",
    "residual_gpu_envelope", "sweep_optimal_job_packing", "workload_from_llm", "workload_from_module",
]

if TYPE_CHECKING:
    from torch import nn

    from proofline._native import analysis, graph, stages
    from proofline.fleet.system import SystemIR
    from proofline.graph.ir import ComputeDAG
    from proofline.host.ir import SemanticInput


def _dag_saved_act_bytes(dag: Any, phase: str = "train") -> float:
    if phase == "forward":
        return max(
            (float(n.act_save_bytes) + float(n.attrs.get("out_bytes", 0.0)) for n in dag.nodes),
            default=float(dag.input_bytes + dag.output_bytes),
        )
    return sum(float(n.act_save_bytes) for n in dag.nodes if (n.requires_grad_in or n.requires_grad_param))


def _dag_train_eager_s(dag: ComputeDAG, ev_store: graph.Estimate, device: GPU) -> float:
    n_bwd_launches = sum(
        (1 if n.requires_grad_in else 0) + (1 if n.requires_grad_param else 0)
        for n in dag.nodes
    )
    return ev_store.stages + float(len(dag.nodes) + n_bwd_launches) * float(device.eager_tau)


def _opt_bytes_and_traffic_per_param(
    optimizer: str,
    elem_bytes: float,
    mixed_precision_master_fp32: bool,
) -> tuple[float, float, float]:
    """Return `(opt_state_vram_B_per_param, compulsory_step_hbm_B_per_param, alu_flops_per_param)`."""
    return _optimizer(optimizer).costs(elem_bytes, mixed_precision_master_fp32)


def _optimizer(optimizer: str) -> Optimizer:
    name: str = optimizer.lower().strip()
    return optimizers[name] if name in optimizers else optimizers["default"]


def _update_policy(policy: Saturation, sharing: Concurrency) -> native.UpdatePolicy:
    return native.UpdatePolicy(
        policy.eager_update_launches, policy.fused_update_launches,
        sharing.clip_flops, sharing.unfused_update_factor,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _Capture:
    dag: ComputeDAG
    batch: int
    params: int
    trainable: int
    buffers: float
    updates: int
    external_bytes: float
    fixed: bool
    subject: SemanticInput

    def saved(self, phase: str = "train") -> float:
        return _dag_saved_act_bytes(self.dag, phase)

    def bounds(self, device: GPU, phase: Phase = Phase.TRAIN_STORE) -> graph.Estimate:
        from proofline.graph.bounds import compile_dag

        return compile_dag(self.dag).estimate(device, phase)

    def load(self, width: float) -> native.Load:
        return native.Load(self.params, self.trainable, self.buffers, width, self.updates)


def _capture(
    model: nn.Module | SemanticInput,
    example_input: Any,
    device: GPU,
    dtype: Any,
    *,
    train: bool,
    input_grad: bool,
    batch: int | None,
    seq_len: int | None,
    context_len: int | None = None,
    initial_observation: SemanticInput | None = None,
    eval_mode: bool = True,
) -> _Capture:
    from proofline._utils import strict_int
    from proofline.graph.semantic import read_dag, saved_graph
    from proofline.host.frontends import capture_input
    from proofline.host.ir import SemanticInput

    count: int = 1 if batch is None else strict_int(batch, "batch_size", min_val=1)
    saved: SemanticInput | None = saved_graph(model)
    subject: SemanticInput
    if initial_observation is not None:
        subject = initial_observation
    elif saved is not None:
        subject = saved
    else:
        assert not isinstance(model, SemanticInput)
        if batch is not None:
            from proofline.evidence.recurrent_and_gap import _scale_batch_spec

            example_input = _scale_batch_spec(example_input, count)
        subject = capture_input(
            model, example_input, gpu=device, dtype=dtype, input_requires_grad=input_grad, eval_mode=eval_mode
        )
    length: int = (
        settings("serving")["prompt_len"] if has_decoder(subject) else 1
    ) if seq_len is None else strict_int(seq_len, "seq_len", min_val=1)
    dag: ComputeDAG = read_dag(
        subject, dtype, batch_size=count, prompt_len=length, context_len=context_len, training=train
    )
    facts: dict[str, Any] = dag.notes
    # A sampled trace is fixed in isolation. Its live provider, when
    # present, can supply fresh observations at other batch sizes.
    fixed: bool = saved is not None and not facts["dynamic_batch"]
    actual: int = int(facts["batch_size"])
    if batch is not None and actual != count and (fixed or initial_observation is not None):
        raise ValueError(
            f"{subject.name} fixes the input batch at {actual}; use a symbolic B axis for batch_size={count}"
        )
    return _Capture(
        dag, actual, int(facts["param_elements"]), int(facts["trainable_elements"]),
        float(facts["buffer_bytes"]), int(facts["n_trainable_tensors"]),
        float(facts["external_input_bytes"]), fixed, subject,
    )


@bind_plan_target("analysis")
def workload_from_module(
    model: nn.Module | SemanticInput,
    example_input: Any = None,
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    *,
    name: str | None = None,
    dtype: Any = None,
    phase: str = "train",
    optimizer: str | None = None,
    fused_optimizer: bool | None = None,
    grad_accum_steps: int | None = None,
    mixed_precision_master_fp32: bool | None = None,
    batch_size: int | None = None,
    seq_len: int | None = None,
    context_len: int | None = None,
) -> ConcurrentWorkloadSpec:
    """Project a module capture or bound semantic entry into a native concurrent job."""
    assert isinstance(gpu, GPU)
    device: GPU = gpu
    if dtype is None:
        dtype = settings("analysis")["dtype"]
    if fused_optimizer is None:
        fused_optimizer = settings("fleet_api")["workload_fused_optimizer"]
    if grad_accum_steps is None:
        grad_accum_steps = settings("legacy")["grad_accum"]
    if mixed_precision_master_fp32 is None:
        mixed_precision_master_fp32 = settings("fleet_api")["mixed_precision_master_fp32"]
    selected: Phase = Phase.parse(phase)
    if selected is Phase.FORWARD:
        phase = "forward"
    train: bool = phase != "forward"
    sample: _Capture = _capture(
        model, example_input, device, dtype, train=train, input_grad=False,
        batch=batch_size, seq_len=seq_len, context_len=context_len,
    )
    stage: stages.Estimate = stage_check(sample.dag, device, dtype).estimate
    ev: graph.Estimate = sample.bounds(device, selected)
    return _workload(
        sample, device, stage, ev,
        name=name or sample.subject.name,
        phase=phase, optimizer=optimizer, fused_optimizer=fused_optimizer,
        grad_accum_steps=grad_accum_steps, mixed_precision_master_fp32=mixed_precision_master_fp32,
    )


def _workload(
    sample: _Capture, device: GPU, stage: stages.Estimate, ev: graph.Estimate, *,
    name: str, phase: str, optimizer: str | None, fused_optimizer: bool,
    grad_accum_steps: int, mixed_precision_master_fp32: bool,
) -> ConcurrentWorkloadSpec:
    from proofline.hardware.microarch import _raw_unit_flops

    dag: ComputeDAG = sample.dag
    layout: str = dag.notes["dtype_key"]
    dt_str: str = dag.notes["physical_dtype"] if sample.subject.frontend == "trace" else layout
    b_elem: float = float(dtype_bytes(layout))
    is_fp32_compute: bool = dt_str in ("float32", "fp32", "float64", "fp64")
    policy: Concurrency = concurrency()
    train: bool = phase != "forward"
    operators: list[native.Operator] = []
    for node in dag.nodes:
        gemm: tuple[int, int, int] | None = None
        if node.kind == "gemm" and "m" in node.attrs and "n" in node.attrs:
            gemm = (int(node.attrs["m"]), int(node.attrs["n"]), int(node.attrs.get("batch", 1)))
        operators.append(native.Operator(
            *_raw_unit_flops(node), node.W_fwd,
            (node.W_bwd_dx if node.requires_grad_in else 0.0) + node.W_bwd_dw, gemm,
        ))
    work: native.Work = native.aggregate(
        operators, train, is_fp32_compute, policy.gemm_tile, int(device.sm_count)
    )
    load: native.Load = sample.load(b_elem)
    profile: native.ModuleProfile = native.ModuleProfile(
        work,
        stage.fused_bytes,
        stage.repeated_bytes if stage.resident else 0.0,
        sum(node.Q_bwd_store for node in dag.nodes) if train else 0.0,
        sample.saved(phase),
        0.0 if device.unified_memory else sample.external_bytes,
        ev.stages if train else stage.cached_forward,
        _dag_train_eager_s(dag, ev, device) if train else stage.eager,
        int(dag.notes["stage_summary"]["n_kernels"]),
    )
    updates: Saturation = saturation()
    optimizer = updates.default_optimizer if optimizer is None else optimizer
    update: native.Update = (
        _optimizer(optimizer).per_parameter(b_elem, mixed_precision_master_fp32)
        if train else native.Update(0, 0, 0)
    )
    projection: native.ModuleJob = native.project(
        _resources(device, 0.0), profile, load, policy.activation_fraction, train,
        update, _update_policy(updates, policy), max(1, int(grad_accum_steps)), fused_optimizer,
    )
    demand: training.Job = projection.demand
    return ConcurrentWorkloadSpec(
        name=name,
        dtype=dt_str,
        weight_layout=layout,
        phase=phase,
        batch_size=sample.batch,
        W_tc_flops=demand.tensor,
        W_alu_flops=demand.alu,
        W_sfu_flops=demand.sfu,
        Q_hbm_cold_bytes=demand.cold,
        Q_l2_reused_bytes=demand.reused,
        Q_shared_weight_bytes=demand.shared,
        Q_pcie_bytes=demand.host,
        l2_working_set_bytes=demand.working_set,
        peak_vram_bytes=demand.peak,
        shared_static_vram_bytes=demand.shared_static,
        T_crit_solo_s=demand.critical,
        T_eager_solo_s=projection.eager,
        n_kernels=int(demand.kernels),
        mean_sm_occupancy=work.mean_occupancy,
        **sample.subject.identity(device.constraint_ir()),
    )


@bind_plan_target("analysis")
def workload_from_llm(
    cfg: LLMConfig | SemanticInput,
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
    phase: str = "decode",
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int | None = None,
) -> ConcurrentWorkloadSpec:
    """Build a `ConcurrentWorkloadSpec` for an LLM Prefill or single-step Decode stream."""
    from proofline.serving.generation import _Target, lower_target, make_plan
    from proofline.serving.quantization import _coerce_quant_spec

    subject: SemanticInput = decoder_subject(cfg)
    cfg = subject.decoder()
    if quant is None:
        quant = settings("legacy")["quant"]
    if prompt_len is None:
        prompt_len = settings("legacy")["prompt_len"]
    if gen_len is None:
        gen_len = settings("fleet_api")["workload_gen_len"]
    if batch_size is None:
        batch_size = settings("legacy")["batch_size"]
    assert isinstance(gpu, GPU)
    device: GPU = gpu
    policy: Concurrency = concurrency()
    spec: LLMQuantSpec = _coerce_quant_spec(quant)
    target: _Target = lower_target(device, spec, subject)
    steps: int = max(1, int(gen_len))
    plan: inference.Plan = make_plan(subject, target, max(1, int(prompt_len)), steps)
    cost: inference.Estimate = plan.evaluate(max(1, int(batch_size)))
    w_bytes: float = cost.weights_bytes
    vram_b: float = w_bytes + cost.kv_retained + cost.state_bytes
    w_tc: float = cost.prefill_flops if phase == "prefill" else cost.decode_flops / steps
    q_hbm: float = cost.prefill_bytes if phase == "prefill" else cost.decode_bytes / steps
    t_s: float = cost.prefill_time if phase == "prefill" else cost.decode_time / steps
    return ConcurrentWorkloadSpec(
        name=f"{cfg.name}:{phase}",
        **subject.identity(device.constraint_ir()),
        # Weight sharing is independent of KV precision and prompt size.
        weight_layout=(
            f"{spec.key}/{spec.group_size}/{spec.sparse_24}/{target.head_dtype}/{target.embed_dtype}/{w_bytes}"
        ),
        # Packing and its certificates express tensor work against one BF16 roof.
        # Weight quantization already enters the stream's traffic and solo bound.
        dtype="bf16",
        phase="forward",
        batch_size=batch_size,
        W_tc_flops=w_tc * policy.llm_unit_fractions[0],
        W_alu_flops=w_tc * policy.llm_unit_fractions[1],
        W_sfu_flops=w_tc * policy.llm_unit_fractions[2],
        Q_hbm_cold_bytes=q_hbm,
        Q_l2_reused_bytes=0.0,
        Q_shared_weight_bytes=cost.step_weights_bytes,
        Q_pcie_bytes=0.0,
        l2_working_set_bytes=q_hbm,
        peak_vram_bytes=vram_b,
        shared_static_vram_bytes=w_bytes,
        T_crit_solo_s=t_s,
        T_eager_solo_s=t_s * policy.llm_eager_factor,
        n_kernels=2 * int(cfg.n_layers) + 1,
        mean_sm_occupancy=policy.small_occupancy if (phase != "prefill" and batch_size <= policy.decode_small_batch) else policy.full_occupancy,
    )


@bind_plan_target("analysis")
def residual_gpu_envelope(
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    *,
    used_vram_gb: float | None = None,
    tc_util_pct: float | None = None,
    alu_util_pct: float | None = None,
    sfu_util_pct: float = 0.0,
    bw_util_pct: float | None = None,
    pcie_util_pct: float = 0.0,
    l2_clobbered: bool = False,
) -> GPU:
    """Compute the remaining effective `GPU` envelope when background processes occupy
    a fraction of compute/bandwidth and `used_vram_gb` of device memory.
    """
    assert isinstance(gpu, GPU)
    base: GPU = gpu
    if used_vram_gb is None:
        used_vram_gb = settings("legacy")["bg_vram_gb"]
    if tc_util_pct is None:
        tc_util_pct = settings("legacy")["bg_tc_util_pct"]
    if bw_util_pct is None:
        bw_util_pct = settings("legacy")["bg_bw_util_pct"]
    policy: Concurrency = concurrency()
    alu_u = tc_util_pct if alu_util_pct is None else alu_util_pct

    def _rem(pct: float) -> float:
        return max(policy.min_residual_fraction, 1.0 - max(0.0, float(pct)) / 100.0)

    from proofline.hardware.constraints import _host_device

    # Derive from the resolved image: assembling a new GPU would re-run
    # format and architecture selection against the replay worker's catalog.
    residual: ConstraintIR = base.constraint_ir().residual(
        tensor=_rem(tc_util_pct),
        scalar=_rem(alu_u),
        special=_rem(sfu_util_pct),
        memory=_rem(bw_util_pct),
        cache=_rem(bw_util_pct * policy.l2_contention_ratio),
        host=_rem(pcie_util_pct),
        occupied_bytes=max(0.0, float(used_vram_gb)) * 1024**3,
        minimum_bytes=policy.min_residual_gib * 1024**3,
        fallback_host_bandwidth=policy.fallback_host_gbs * 1e9,
        evict_cache=l2_clobbered,
    )
    return _host_device(residual, hourly_usd=base.hourly_usd)


@bind_plan_target()
def analyze_training_saturation(
    model: nn.Module | SemanticInput,
    example_input: Any = None,
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    *,
    batch_size: int | None = None,
    seq_len: int | None = None,
    context_len: int | None = None,
    dtype: Any = None,
    optimizer: str | None = None,
    fused_optimizer: bool | None = None,
    grad_clip: bool | None = None,
    sync_free_grad_clip: bool | None = None,
    grad_accum_steps: int | None = None,
    mixed_precision_master_fp32: bool | None = None,
    host_pinned_h2d: bool | None = None,
    per_step_item_sync: bool | None = None,
    initial_observation: SemanticInput | None = None,
    cpu_data_ms_per_sample: float = 0.0,
    lock_batch_size: bool | None = None,
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Estimate training saturation for a live module or a bound Semantic IR entry
    (`B_max_vram`, `B_saturation`, activation checkpointing net throughput test, `AdamW(fused=True)`,
    `grad_accum_steps`, DataLoader floor, and multi-seed concurrency `P*` when `batch_size` is locked).
    """

    assert isinstance(gpu, GPU)
    device: GPU = gpu
    if dtype is None:
        dtype = plan_dtype()
    if grad_accum_steps is None:
        grad_accum_steps = settings("legacy")["grad_accum"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet_api")["training_reserve_gib"]
    if fused_optimizer is None:
        fused_optimizer = settings("fleet_api")["training_fused_optimizer"]
    if grad_clip is None:
        grad_clip = settings("fleet_api")["grad_clip"]
    if sync_free_grad_clip is None:
        sync_free_grad_clip = settings("fleet_api")["sync_free_grad_clip"]
    if mixed_precision_master_fp32 is None:
        mixed_precision_master_fp32 = settings("fleet_api")["mixed_precision_master_fp32"]
    if host_pinned_h2d is None:
        host_pinned_h2d = settings("fleet_api")["host_pinned_h2d"]
    if per_step_item_sync is None:
        per_step_item_sync = settings("fleet_api")["per_step_item_sync"]
    if lock_batch_size is None:
        lock_batch_size = settings("fleet_api")["lock_batch_size"]
    b_elem: float = float(dtype_bytes(dtype))
    policy: Saturation = saturation()
    optimizer = policy.default_optimizer if optimizer is None else optimizer

    current: _Capture = _capture(
        model, example_input, device, dtype, train=True, input_grad=False,
        batch=batch_size, seq_len=seq_len, context_len=context_len,
        initial_observation=initial_observation,
    )
    b_cur: int = current.batch
    dag_cur: ComputeDAG = current.dag
    m_cur: analysis.TraceCheck = stage_check(dag_cur, device, dtype)
    ev_cur_store: graph.Estimate = current.bounds(device)

    def scaling_point(batch: int) -> tuple[_Capture, graph.Estimate]:
        if current.fixed or batch == b_cur:
            return current, ev_cur_store
        probe: _Capture = _capture(
            model, example_input, device, dtype, train=True,
            input_grad=dag_cur.notes.get("input_grad_policy") == "all_float_inputs",
            eval_mode=dag_cur.notes.get("eval_mode", True),
            batch=batch, seq_len=seq_len, context_len=context_len,
        )
        return probe, probe.bounds(device)

    sample_b1, ev_b1_s = scaling_point(1)
    sample_b2, ev_b2_s = scaling_point(2)
    p_trainable: int = current.trainable
    n_param_tensors: int = max(1, current.updates)
    g_acc: int = max(1, int(grad_accum_steps))
    is_unified: bool = device.unified_memory
    t_fwd_fused_s: float = m_cur.estimate.cached_forward
    t_bwd_fused_s: float = max(0.0, ev_cur_store.stages - ev_cur_store.forward_stages)

    def _probe(sample: _Capture, estimate: graph.Estimate) -> training.Probe:
        return training.Probe(estimate.work, estimate.stage_traffic, sample.saved())

    # The seed and step must share the same differentiation boundary.
    # Re-tracing here would also execute a live provider a second time.
    wl_cur: ConcurrentWorkloadSpec = _workload(
        current, device, m_cur.estimate, ev_cur_store, name=current.subject.name, phase="train",
        optimizer=optimizer, fused_optimizer=True, grad_accum_steps=g_acc,
        mixed_precision_master_fp32=mixed_precision_master_fp32,
    )
    sharing: Concurrency = concurrency()
    request: native.Request = native.Request(
        capacity=_resources(device, vram_reserve_gib),
        compute_rate=device.peak_flops(dtype),
        unified=is_unified,
        load=current.load(b_elem),
        update=_optimizer(optimizer).per_parameter(b_elem, mixed_precision_master_fp32),
        update_policy=_update_policy(policy, sharing),
        step=native.StepProfile(
            b_cur, ev_cur_store.work, current.external_bytes,
            m_cur.stage_count, t_fwd_fused_s, t_bwd_fused_s,
            _dag_train_eager_s(dag_cur, ev_cur_store, device),
        ),
        loop=native.Loop(
            g_acc, grad_clip, sync_free_grad_clip, fused_optimizer, host_pinned_h2d,
            per_step_item_sync, lock_batch_size, float(cpu_data_ms_per_sample) * 1e-3,
        ),
        one=_probe(sample_b1, ev_b1_s),
        two=_probe(sample_b2, ev_b2_s),
        critical_steps=ev_b1_s.steps,
        scaling=native.Scaling(
            policy.candidate_batches, policy.target_fraction, policy.reference_ratio,
            policy.probe_ratio, policy.remat_min_keep, policy.remat_max_keep,
            policy.remat_work_ratio, policy.remat_extra_traffic, policy.remat_min_gain,
        ),
        overheads=native.Overheads(
            policy.sync_us * 1e-6, policy.clip_traffic_ratio, policy.optimizer_traffic_ratio,
            policy.pageable_bandwidth_fraction, policy.pageable_overhead_us * 1e-6,
            policy.compile_threshold_us * 1e-6, policy.optimizer_threshold_us * 1e-6,
            policy.packing_threshold_pct,
        ),
        seed=_job(wl_cur, device),
        packing=native.PackingPolicy(policy.packing_max_jobs, sharing.packing_min_gain),
    )
    plan: native.Plan = native.analyze_invocation(request, current.saved(), current.fixed)
    report: dict[str, Any] = _render_saturation(
        plan, wl_cur, device, p_trainable, optimizer,
        policy.eager_update_launches * n_param_tensors, t_fwd_fused_s, t_bwd_fused_s,
    )
    report.update(
        current.subject.identity(device.constraint_ir()),
        batch_domain="fixed" if current.fixed else "symbolic",
        parameter_elements=current.params,
        trainable_tensors=current.updates,
        buffer_bytes=current.buffers,
        saved_activation_bytes=current.saved(),
        external_input_bytes=current.external_bytes,
        static_bytes=plan.static_bytes,
        total_bytes=plan.total_bytes,
        usable_vram_bytes=device.usable_vram_bytes(reserve_gib=vram_reserve_gib),
        forward_flops=ev_cur_store.forward_work,
        backward_flops=ev_cur_store.backward_work,
    )
    return report


def _render_saturation(
    plan: native.Plan,
    wl_cur: ConcurrentWorkloadSpec,
    device: GPU,
    p_trainable: int,
    optimizer: str,
    update_launches: int,
    t_fwd_fused_s: float,
    t_bwd_fused_s: float,
) -> dict[str, Any]:
    """Project native decisions onto the existing report and CLI vocabulary."""
    b_cur: int = wl_cur.batch_size
    gib: float = float(1024**3)
    pack_plan: dict[str, Any] = format_packing(plan.packing, wl_cur, device)
    fit: training.BatchFit = plan.fit
    actions: native.Actions = plan.actions
    timing: native.Timing = plan.timing
    b_max_store: int = int(fit.store_limit)
    b_max_remat: int = int(fit.remat_limit)
    b_sat: int = int(fit.saturation)
    ceiling_mfu_bcur_pct: float = timing.compiled_mfu_pct
    prescriptions: list[dict[str, Any]] = []
    if actions.compile is not None:
        compile_save_us: float = actions.compile * 1e6
        graph_note = (
            ""
            if device.unified_memory
            else " (and `CUDAGraph` with `capture_error_mode='thread_local'` if static shapes; keep `DataLoader(pin_memory=False)` during capture to avoid multi-thread capture errors)"
        )
        prescriptions.append(
            {
                "action": "torch_compile_and_cudagraph",
                "saved_us_per_step": round(compile_save_us, 2),
                "detail": f"Wrap forward+backward in `torch.compile`{graph_note} to cut eager launch & unfused activation spills by {compile_save_us:.1f} us/step.",
            }
        )
    if actions.fuse_optimizer is not None:
        opt_save_us: float = actions.fuse_optimizer * 1e6
        prescriptions.append(
            {
                "action": "fused_optimizer_step",
                "saved_us_per_step": round(opt_save_us, 2),
                "detail": f"Use a fused implementation of `{optimizer}` to collapse {update_launches} per-parameter kernels into a single-pass multi-tensor update (-{opt_save_us:.1f} us/step).",
            }
        )
    if actions.remove_sync is not None:
        sync_save_us: float = actions.remove_sync * 1e6
        prescriptions.append(
            {
                "action": "eliminate_per_step_host_sync",
                "saved_us_per_step": round(sync_save_us, 2),
                "detail": "Avoid `.item()` loss printing every step (log every 50-100 steps on detached GPU tensor) and use tensor-clamped `foreach=True` grad clipping.",
            }
        )
    if actions.target_batch is not None:
        target_b: int = int(actions.target_batch)
        prescriptions.append(
            {
                "action": "increase_micro_batch_to_saturate",
                "saved_us_per_step": 0.0,
                "detail": f"Current batch B={b_cur} is below saturation B_sat={b_sat} (ceiling MFU={ceiling_mfu_bcur_pct:.1f}%); scale micro-batch to B={target_b} (safe <= B_max={b_max_store}).",
            }
        )
    if actions.checkpoint:
        prescriptions.append(
            {
                "action": "enable_activation_checkpointing_for_larger_batch",
                "saved_us_per_step": 0.0,
                "detail": f"Store-all caps batch at B_max={b_max_store} < B_sat={b_sat}; activation checkpointing raises B_max to {b_max_remat} for higher net samples/s ({fit.remat_rate:.1f} vs {fit.store_rate:.1f}).",
            }
        )
    if actions.pack_seeds:
        prescriptions.append(
            {
                "action": "pack_concurrent_seeds_or_ablations",
                "saved_us_per_step": 0.0,
                "detail": (
                    f"Single job at locked B={b_cur} leaves GPU under-utilized (ceiling MFU={ceiling_mfu_bcur_pct:.1f}%); "
                    f"co-running P={pack_plan['optimal_multiprocess_P']} processes ({pack_plan['multiprocess_gain_vs_solo_x']:.2f}x total throughput) "
                    f"or `vmap`-packing P={pack_plan['optimal_packed_vmap_P']} seeds ({pack_plan['packed_gain_vs_solo_x']:.2f}x) saturates the card safely."
                ),
            }
        )

    return {
        "model": wl_cur.name,
        "device": device.name,
        "dtype": wl_cur.dtype,
        "trainable_params": p_trainable,
        "batch_size_current": b_cur,
        "B_saturation": b_sat,
        "B_max_vram_store": b_max_store,
        "B_max_vram_remat": b_max_remat,
        "recommend_activation_checkpointing": plan.recommend_remat,
        "min_grad_accum_for_5pct_opt_overhead": int(timing.min_accumulation),
        "min_dataloader_samples_per_sec": round(timing.min_loader_rate, 1),
        "vram_static_weights_grads_opt_GiB": round(plan.static_bytes / gib, 3),
        "vram_saved_act_per_sample_MB": round(fit.activation_slope / 1e6, 3),
        "vram_current_total_GiB": round(plan.total_bytes / gib, 3),
        "fits_vram_without_wddm_spill": plan.fits,
        "T_step_current_eager_us": round(timing.current * 1e6, 2),
        "T_step_compiled_fused_us": round(timing.compiled * 1e6, 2),
        "samples_per_sec_current_ceiling": round(float(b_cur) / max(timing.current, 1e-12), 2),
        "samples_per_sec_compiled_fused_ceiling": round(float(b_cur) / max(timing.compiled, 1e-12), 2),
        "mfu_current_ceiling_pct": round(timing.current_mfu_pct, 2),
        "mfu_compiled_fused_ceiling_pct": round(ceiling_mfu_bcur_pct, 2),
        "step_breakdown_fused_us": {
            "1_fwd_us": round(t_fwd_fused_s * 1e6, 3),
            "2_bwd_us": round(t_bwd_fused_s * 1e6, 3),
            "3_grad_clip_amortized_us": round(timing.clip * 1e6, 3),
            "4_optimizer_amortized_us": round(timing.optimizer * 1e6, 3),
            "5_pinned_h2d_us": round(timing.pinned * 1e6, 3),
        },
        "multi_job_packing": pack_plan,
        "prescriptions": prescriptions,
    }
