"""Launch-aware executable kernel synthesis & closed-loop refinement engine (`proofline forge`).

Connects Proofline's low-level schedule solvers, architecture/layout analyzers, static PTX/Triton
audits, hardware evidence reconciliation (NCU/SASS/ptxas), numerical error locator, and launch/dispatch
modeling into one closed-loop kernel-writing harness (Python + native Proofline core; zero NumPy needed).

Key design principle:
  Inner-kernel FLOP/HBM micro-optimizations are priced *jointly* with host/CUDA launch overhead
  (eager Triton Python dispatch, C++/AOT launcher, CUDA Graph capture, Hopper/Blackwell Programmatic
  Dependent Launch [PDL], grouped launch coalescing, and persistent megakernel fusion).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from enum import Enum, auto
from functools import partial
from typing import Any

from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.attention import (
    _attention_override,
    _attention_resources,
    _render_attention_triton,
    plan_attention_tiles,
)
from proofline.compiler.forge.audit import _audit_generated_triton_source
from proofline.compiler.forge.common import (
    _BACKENDS,
    _FAMILIES,
    _REDUCTION_KINDS,
    _maxnreg,
    _requested_registers,
    forge_target,
)
from proofline.compiler.forge.cuda import _render_cuda_cute_scaffold, gemm_backend
from proofline.compiler.forge.launches import (
    DEVICE_BACKENDS as DEVICE_BACKENDS,
    HOST_LANGS as HOST_LANGS,
    compare_host_device_stacks as compare_host_device_stacks,
    format_host_device_report as format_host_device_report,
    plan_launch_strategy,
)
from proofline.compiler.forge.matmul import _gemm_configs, _render_gemm_triton
from proofline.compiler.forge.reduction import _render_reduction_triton
from proofline.compiler.forge.specialized import (
    _render_moe_triton,
    _render_recurrent_megakernel_triton,
)
from proofline.config import effective_settings
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.constraints import ConstraintIR, _host_device
from proofline.hardware.devices import GPU
from proofline.host.operators import (
    Operator,
    activation_spelling,
    family_operator,
    product_storage,
)
from proofline.scheduling.defaults import workspace_budget


class _Heads(Enum):
    # Explicit None selects multi-head attention; omission uses the configured KV count.
    DEFAULT = auto()


def synthesize_kernel_scaffold(
    family: str,
    gpu: GPU | str | ConstraintIR | None = None,
    *,
    dtype: str | None = None,
    backend: str | None = None,
    include_launch_wrapper: bool = True,
    static_shapes: bool = True,
    max_regs_per_thread: int | None = None,
    max_workspace_bytes: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    # GEMM / fused_mlp params
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
    batch: int | None = None,
    epilogue_ops: Sequence[str] = (),
    operand_widths: Sequence[float] | None = None,
    # Attention params
    num_q_heads: int | None = None,
    num_kv_heads: int | None | _Heads = _Heads.DEFAULT,
    q_len: int | None = None,
    kv_len: int | None = None,
    head_dim: int | None = None,
    causal: bool = True,
    causal_alignment: str = "bottom_right",
    # Reduction / recurrent params
    op_kind: str | None = None,
    num_rows: int | None = None,
    hidden_dim: int | None = None,
    recurrent_steps: int | None = None,
    # MoE params
    weight_dtype: str | None = None,
    routing_counts: Sequence[int] | None = None,
    num_experts: int | None = None,
    total_tokens: int | None = None,
    top_k_experts: int | None = None,
    ffn_dim: int | None = None,
    skew_factor: float | None = None,
    gated_mlp: bool = True,
    hbl_tile_hint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a starter for an admitted schedule, or report its rejected domain.

    Explicit config_overrides edit the starter even without a winner. In that
    case the result has code but no launch plan. Prices refer to the base
    schedule or, for a re-solved row trial, its admitted physical geometry.
    """
    supplied: dict[str, Any] = {
        "m": m, "n": n, "k": k, "batch": batch, "epilogue_ops": epilogue_ops,
        "num_q_heads": num_q_heads, "q_len": q_len, "kv_len": kv_len, "head_dim": head_dim,
        "causal": causal, "causal_alignment": causal_alignment, "op_kind": op_kind,
        "num_rows": num_rows, "hidden_dim": hidden_dim, "recurrent_steps": recurrent_steps,
        "num_experts": num_experts, "total_tokens": total_tokens, "top_k_experts": top_k_experts,
        "ffn_dim": ffn_dim, "skew_factor": skew_factor, "gated_mlp": gated_mlp,
    }
    if num_kv_heads is not _Heads.DEFAULT:
        supplied["num_kv_heads"] = num_kv_heads
    operator: Operator = family_operator(family, supplied, effective_settings("forge"))
    return scaffold_operator(
        operator, forge_target(gpu), dtype=dtype, backend=backend,
        include_launch_wrapper=include_launch_wrapper, static_shapes=static_shapes,
        max_regs_per_thread=max_regs_per_thread, max_workspace_bytes=max_workspace_bytes,
        config_overrides=config_overrides, operand_widths=operand_widths,
        weight_dtype=weight_dtype, routing_counts=routing_counts,
        hbl_tile_hint=hbl_tile_hint,
    )


def unplaced(
    operator: Operator, target: ConstraintIR, dtype: str, backend: str | None, reason: str,
) -> dict[str, Any]:
    return {
        "kind": "kernel_forge_scaffold", "status": "unplaced",
        "device": target.profile.name, "arch": target.arch, "constraint_revision": target.revision(),
        "family": operator.family, "backend": backend or effective_settings("forge")["backend"],
        "dtype": dtype, "problem": dict(operator.dimensions), "reason": reason,
        "n_candidates_evaluated": 0, "n_feasible": 0, "rejection_histogram": {"semantic_layout": 1},
        "estimate_scope": None, "schedule_summary": {}, "launch_plan": None,
        "static_audit": {"ast_syntax_valid": None, "smem_within_cta_cap": None}, "code": None,
    }


def scaffold_operator(
    operator: Operator,
    target: ConstraintIR,
    *,
    dtype: str | None = None,
    backend: str | None = None,
    include_launch_wrapper: bool = True,
    static_shapes: bool = True,
    max_regs_per_thread: int | None = None,
    max_workspace_bytes: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    operand_widths: Sequence[float] | None = None,
    weight_dtype: str | None = None,
    routing_counts: Sequence[int] | None = None,
    skew_factor: float | None = None,
    hbl_tile_hint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Implement one fully bound operation on the pinned physical target."""
    family: str = operator.family
    shape: Mapping[str, Any] = operator.dimensions
    options: dict[str, Any] = effective_settings("forge")
    dtype = options["dtype"] if dtype is None else dtype
    backend = options["backend"] if backend is None else backend
    if skew_factor is None:
        skew_factor = shape.get("skew_factor", options["skew"])
    requested: int | None = _requested_registers("forge", max_regs_per_thread)
    max_regs_per_thread = options["max_regs"] if max_regs_per_thread is None else max_regs_per_thread
    if family not in _FAMILIES:
        raise ValueError(f"family must be one of {_FAMILIES}, got {family!r}")
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
    _strict_bool(include_launch_wrapper, "include_launch_wrapper")
    _strict_bool(static_shapes, "static_shapes")
    max_regs = _strict_int(max_regs_per_thread, "max_regs_per_thread", min_val=1, max_val=255)
    max_workspace_bytes = workspace_budget(max_workspace_bytes)
    workload: str = target.canonical_format(str(dtype).removeprefix("torch."))
    if family in ("gemm", "fused_mlp"):
        from proofline.scheduling.gemm_domain import resolve_widths

        dtype, operand_widths = product_storage(target, str(dtype), resolve_widths(operand_widths))
    else:
        dtype = activation_spelling(target, str(dtype))
        if family == "moe":
            weight_dtype = workload if weight_dtype is None else target.canonical_format(weight_dtype)
            if backend == "triton" and weight_dtype != target.canonical_format(dtype):
                return unplaced(
                    operator, target, dtype, backend,
                    "The grouped Triton starter requires one pointer type for weights and activations",
                )
    dev: GPU = _host_device(target)
    cap = get_arch_capability(dev)
    ep_ops: tuple[str, ...] = ()
    sched: dict[str, Any]
    matrix_example: dict[str, Any] | None = None

    if family in ("gemm", "fused_mlp"):
        from proofline.scheduling.gemm_domain import ordered_epilogue
        from proofline.scheduling.schedule_solver import solve_gemm_schedule

        ep_ops = ordered_epilogue(shape.get("epilogue_ops", ())) or (("silu",) if family == "fused_mlp" else ())
        m_i = _strict_int(shape["m"], "m", min_val=1)
        n_i = _strict_int(shape["n"], "n", min_val=1)
        k_i = _strict_int(shape["k"], "k", min_val=1)
        b_i = _strict_int(shape["batch"], "batch", min_val=1)
        # Both starters own regular data-parallel tiles. Only Triton emits a two-stage split.
        # A nonlinear epilogue must observe the complete reduction.
        triton: bool = backend == "triton"
        knobs: Mapping[str, Any] = config_overrides or {}
        coordinates: tuple[str, ...] = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps")
        probe: tuple[int, ...] | None = (
            tuple(int(knobs[key]) for key in coordinates)
            if all(knobs.get(key) is not None for key in coordinates) else None
        )
        plan: partial[dict[str, Any]] = partial(
            solve_gemm_schedule,
            m_i, n_i, k_i, batch=b_i, dtype=dtype, device=target, epilogue_ops=ep_ops,
            max_regs_per_thread=max_regs,
            operand_widths=operand_widths,
            max_workspace_bytes=max_workspace_bytes,
            backend=gemm_backend(backend, target, str(dtype)),
            allow_stream_k=False, allow_warp_spec=False,
            allow_split_k=triton and not ep_ops,
        )
        split_edit: int | None = knobs.get("SPLIT_K") or knobs.get("split_k")
        sched = plan(inspect=probe, inspect_split_k=int(split_edit or 1) if probe else None)
        # A partial edit inherits the winner's other coordinates. Inspection
        # reuses the cached native solution, including the selected split.
        original: dict[str, Any] | None = sched["best_schedule"]
        if original and (split_edit is not None or any(
            knobs.get(key) is not None for key in (*coordinates, "num_stages")
        )):
            effective_split: int = int(split_edit or original["split_k"])
            if not probe or effective_split != int(split_edit or 1):
                probe = tuple(int(knobs.get(key) or original[key]) for key in coordinates)
                sched = plan(inspect=probe, inspect_split_k=effective_split)
        if sched["domain"]["backend"] == "cuda" and sched["best_schedule"] and not knobs:
            matrix_example = solve_gemm_schedule(
                m_i, n_i, k_i, batch=b_i, dtype=dtype, device=target, top_k=1,
                max_regs_per_thread=max_regs, backend="model", allow_stream_k=False,
                operand_widths=operand_widths,
                max_workspace_bytes=max_workspace_bytes,
                allow_warp_spec=False, allow_split_k=False,
            )["best_schedule"]
    elif family == "attention":
        sched = plan_attention_tiles(
            target, dtype, shape, max_regs, backend,
            max_workspace_bytes=max_workspace_bytes,
        )
    elif family == "reduction":
        from proofline.scheduling.non_gemm_solvers import solve_fused_reduction_schedule
        op_kind: str = shape["op_kind"]
        if op_kind not in _REDUCTION_KINDS:
            raise ValueError(f"op_kind must be one of {_REDUCTION_KINDS}, got {op_kind!r}")
        nr = _strict_int(shape["num_rows"], "num_rows", min_val=1)
        hd = _strict_int(shape["hidden_dim"], "hidden_dim", min_val=1)
        sched = solve_fused_reduction_schedule(
            op_kind=op_kind, num_rows=nr, hidden_dim=hd, dtype=dtype, device=target,
            max_regs_per_thread=max_regs, lowering="triton" if backend == "triton" else "any",
            max_workspace_bytes=max_workspace_bytes,
        )
    elif family == "moe":
        from proofline.scheduling.non_gemm_solvers import (
            solve_moe_grouped_gemm_schedule,
        )
        sched = solve_moe_grouped_gemm_schedule(
            num_experts=_strict_int(shape["num_experts"], "num_experts", min_val=1),
            total_tokens=_strict_int(shape["total_tokens"], "total_tokens", min_val=1),
            top_k_experts=_strict_int(shape["top_k_experts"], "top_k_experts", min_val=1),
            hidden_dim=_strict_int(shape["hidden_dim"], "hidden_dim", min_val=1),
            ffn_dim=_strict_int(shape["ffn_dim"], "ffn_dim", min_val=1),
            skew_factor=_strict_float(skew_factor, "skew_factor", min_val=1.0),
            routing_counts=routing_counts,
            backend="triton" if backend == "triton" else "model",
            dtype=dtype,
            weight_dtype=weight_dtype,
            gated_mlp=shape.get("gated_mlp", True),
            device=target,
            max_regs_per_thread=max_regs,
        )
        if backend == "triton":
            sched["best_schedule"] = sched["strategy_comparison"]["persistent_grouped_gemm"]
    else:  # recurrent_megakernel
        nr = _strict_int(shape["num_rows"], "num_rows", min_val=1)
        hd = _strict_int(shape["hidden_dim"], "hidden_dim", min_val=1)
        st = _strict_int(shape["recurrent_steps"], "recurrent_steps", min_val=2, max_val=256)
        from proofline.scheduling.non_gemm_solvers import solve_fused_reduction_schedule

        # The recurrence carries state across RMSNorm iterations. Its loop
        # uses the same row ownership and working tile as a streaming row,
        # not a shared-memory copy of the entire logical state vector.
        sched = solve_fused_reduction_schedule(
            op_kind="rmsnorm", num_rows=nr, hidden_dim=hd, dtype=dtype, device=target,
            max_regs_per_thread=max_regs, lowering="streaming",
            max_workspace_bytes=max_workspace_bytes,
        )
        sched["problem"] = {"num_rows": nr, "hidden_dim": hd, "recurrent_steps": st}
        if sched["best_schedule"]:
            base: dict[str, Any] = sched["best_schedule"]
            step_us: float = float(base["est_effective_us"])
            sched["best_schedule"] = {
                **base,
                "schedule_kind": "persistent_recurrent_megakernel",
                "recurrent_steps": st,
                "num_rows": nr,
                "hidden_dim": hd,
                "est_effective_us": round(step_us * st, 3),
            }

    # Launch estimates describe the solver's selected schedule. Editing a
    # scaffold is a separate operation: never manufacture a price for it.
    best: dict[str, Any] | None = sched["best_schedule"]
    rejected: dict[str, int] = sched["rejection_histogram"]
    attempts: int = sched["n_candidates_evaluated"]
    status: str = "override" if config_overrides else "scheduled" if best else "unplaced"
    report: dict[str, Any] = {
        "kind": "kernel_forge_scaffold",
        "status": status,
        "family": family,
        "backend": backend,
        "device": dev.name,
        "arch": cap.arch,
        "constraint_revision": target.revision(),
        "dtype": dtype,
        "problem": sched["problem"],
        "n_candidates_evaluated": attempts,
        "n_feasible": sched["n_feasible"],
        "rejection_histogram": rejected,
        "schedule_summary": best or {},
        "hbl_tile_hint": dict(hbl_tile_hint) if isinstance(hbl_tile_hint, Mapping) else None,
        "narrowed_autotune_configs": sched.get("triton_autotune_configs", []),
        "launch_plan": None,
        "estimate_scope": "base_schedule" if best else None,
        "static_audit": {"ast_syntax_valid": None, "smem_within_cta_cap": None},
        "code": None,
    }
    if "domain" in sched:
        report["domain"] = sched["domain"]
    knobs_for_team: Mapping[str, Any] = config_overrides or {}
    warps: int = int(knobs_for_team.get("num_warps") or (best or {}).get("num_warps", 1))
    report["requested_max_regs"] = requested
    try:
        cap_regs: int | None = _maxnreg(target, warps, requested) if best or target.capacity().warps else None
    except ValueError as exc:
        report.update(status="unplaced", reason=str(exc), estimate_scope=None, schedule_summary={})
        return _sanitize_json(report)
    report["maxnreg"] = cap_regs
    if best is None:
        reasons: str = ", ".join(f"{key}={value}" for key, value in sorted(rejected.items()))
        if family in ("gemm", "fused_mlp"):
            domain: dict[str, Any] = sched["domain"]
            window: dict[str, Any] = domain["slice"]
            detail: str = (
                f"{window['status']} at {window['BLOCK_M']}x{window['BLOCK_N']}x{window['BLOCK_K']}, "
                f"{window['num_warps']} warps: one stage needs {window['one_stage_shared_bytes']:g} B "
                f"shared, {domain['physical']['shared_bytes_per_cta']} B available; "
                f"{window['registers']} registers/thread requested, {window['register_limit']} available"
            )
            if window["status"] == "workspace":
                detail = (
                    f"{window['schedule_kind']} needs {window['workspace_bytes']:g} B "
                    f"workspace, {domain['workspace_limit_bytes']} B available"
                )
            elif domain["backend"] != "model" and domain["unavailable_reason"]:
                detail = domain["unavailable_reason"]
            reasons = f"{reasons}; {detail}" if reasons else detail
        elif family == "attention" and not reasons:
            reasons = "; ".join(sched["alerts"])
        elif family in ("moe", "reduction", "recurrent_megakernel") and not reasons:
            reasons = sched["domain"]["empty_reason"]
        report["reason"] = (
            f"No feasible {family} schedule for {dev.name} ({cap.arch}) "
            f"in the requested domain: {attempts} evaluated; "
            f"{reasons or 'no candidate matches the selected policy and target'}"
        )
        if status == "unplaced":
            return _sanitize_json(report)

    bs = dict(best or {})
    if config_overrides:
        report["config_overrides"] = dict(config_overrides)
        if family in ("gemm", "fused_mlp") and probe:
            inspected: dict[str, Any] = sched["domain"]["slice"]
            if inspected["group_m"] and not (config_overrides.get("group_m") or config_overrides.get("GROUP_M")):
                # The traversal belongs to the edited grid. Keep the
                # user's own edits separate from this derived choice.
                config_overrides = {**config_overrides, "group_m": inspected["group_m"]}
            stage: int = int(config_overrides.get("num_stages") or bs.get("num_stages", 2))
            report["override_in_domain"] = stage in inspected["stages"]
            if report["override_in_domain"]:
                report["override_resources"] = {
                    "shared_bytes": max(inspected["exchange_bytes"], inspected["stage_bytes"] * stage),
                    "registers": inspected["registers"],
                    "workspace_bytes": inspected["workspace_bytes"],
                }
        fields: tuple[str, ...] = {
            "attention": ("Br", "Bc", "num_warps", "num_stages", "split_kv"),
            "reduction": ("num_warps", "regime", "iteration_elements"),
            "recurrent_megakernel": ("num_warps", "iteration_elements"),
            "moe": ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages"),
        }.get(family, ())
        bs.update({key: config_overrides[key] for key in fields if config_overrides.get(key) is not None})
        if family == "attention" and backend == "triton":
            bs = _attention_override(sched["problem"], best or {}, config_overrides, warps)
            resources: dict[str, int] | None = _attention_resources(sched, bs)
            report["override_in_domain"] = resources is not None
            if resources is not None:
                report["override_resources"] = resources
        elif family == "reduction" and backend == "triton":
            from proofline.compiler.forge.reduction import _reduction_override

            bs, admitted = _reduction_override(
                sched["problem"], best or {}, config_overrides, warps,
                target=target, max_regs=max_regs, max_workspace_bytes=max_workspace_bytes,
            )
            report["override_in_domain"] = admitted
            if admitted:
                # The row planner can price this exact edited geometry,
                # including a change in the number of kernels in the chain.
                best = bs
                report["estimate_scope"] = "admitted_geometry"
                report["override_resources"] = {
                    "shared_bytes": bs["shared_bytes"],
                    "registers": bs["est_regs_per_thread"],
                    "workspace_bytes": bs["workspace_bytes"],
                }
        if best:
            report["schedule_summary"] = bs

    code: str
    if backend == "cuda":
        try:
            code, report["cuda"] = _render_cuda_cute_scaffold(
                family, target, bs, dtype=str(dtype), problem=sched["problem"],
                warps=warps, epilogue=ep_ops, maxnreg=cap_regs, config_overrides=config_overrides,
                matrix_example=matrix_example, requested_registers=requested,
            )
        except ValueError as exc:
            report.update(status="unplaced", reason=str(exc), estimate_scope=None, schedule_summary={})
            return _sanitize_json(report)
        # CUDA starters may use portable FMA or present a typed CuTe exercise.
        # The model priced the admitted geometry, not an instruction-level implementation.
        report["cuda"]["estimate_scope"] = "geometry_only" if best else None
    elif family in ("gemm", "fused_mlp"):
        report["narrowed_autotune_configs"] = _gemm_configs(
            bs, report["narrowed_autotune_configs"], config_overrides
        )
        for config in report["narrowed_autotune_configs"]:
            effective: int | None = _maxnreg(target, config["num_warps"], requested)
            if effective is not None:
                config["maxnreg"] = effective
        code = _render_gemm_triton(
            m_i, n_i, k_i, target.canonical_format(str(dtype)), bs, report["narrowed_autotune_configs"], ep_ops, include_launch_wrapper,
            cap=cap, sm_count=dev.sm_count, config_overrides=config_overrides,
            workspace_limit_bytes=sched["domain"]["workspace_limit_bytes"],
        )
    elif family == "attention":
        code = _render_attention_triton(
            sched["problem"], bs, include_launch_wrapper, maxnreg=cap_regs,
            config_overrides=config_overrides,
            workspace_limit_bytes=sched["domain"]["workspace_limit_bytes"],
        )
    elif family == "reduction":
        code = _render_reduction_triton(op_kind, hd, bs, include_launch_wrapper, maxnreg=cap_regs, config_overrides=config_overrides)
    elif family == "moe":
        code = _render_moe_triton(sched["problem"], bs, include_launch_wrapper, maxnreg=cap_regs, config_overrides=config_overrides)
    else:
        nw: int = int((config_overrides or {}).get("num_warps") or bs.get("num_warps", 1))
        block_d: int = int(bs.get("iteration_elements", 1 << (hd - 1).bit_length()))
        code = _render_recurrent_megakernel_triton(
            hd, st, nw, block_d, include_launch_wrapper, maxnreg=cap_regs, config_overrides=config_overrides
        )

    smem_u: float | None = None
    if best is not None:
        n_chain: int = 1
        if family in ("gemm", "fused_mlp"):
            n_chain = 2 if int(best.get("split_k", 1)) > 1 or family == "fused_mlp" else 1
        elif family == "attention":
            n_chain = 2 if int(best.get("split_kv", 1)) > 1 else 1
        elif family == "reduction":
            n_chain = 2 if int(best.get("split_row", 1)) > 1 else 1
        elif family == "moe":
            n_chain = max(2, int(sched["problem"]["active_experts"]))
        else:
            n_chain = st
        labels: dict[str, str] = {
            "gemm": "FusedGemm", "fused_mlp": "FusedMlp", "attention": "FlashAttn",
            "reduction": "FusedReduction", "moe": "PersistentMoE",
            "recurrent_megakernel": "PersistentRecurrentLoop",
        }
        smem_u = float(best["shared_bytes"]) / 1024
        time_us: float = (
            float(best["estimated_seconds"]) * 1e6
            if "estimated_seconds" in best and family == "reduction" else float(best["est_effective_us"])
        )
        report["launch_plan"] = plan_launch_strategy(
            step_us if family == "recurrent_megakernel" else time_us / n_chain,
            target,
            num_kernels_in_chain=n_chain,
            static_shapes=static_shapes,
            homogeneous_batch_launches=family == "moe",
            # A split reduction needs a grid-wide handoff of the partials.
            can_fuse_megakernel=family == "recurrent_megakernel" or (family == "reduction" and n_chain == 1),
            smem_union_kb=smem_u,
            regs_union=int(best["est_regs_per_thread"]),
            fn_name=labels[family],
        )
    if config_overrides:
        marker: str = "#" if backend == "triton" else "//"
        code = f"{marker} Explicit starter overrides: launch resources require verification.\n" + code
    audit: dict[str, Any] = (
        _audit_generated_triton_source(code, smem_kb=smem_u, smem_cap_kb=cap.max_smem_per_cta_kb)
        if backend == "triton"
        else {"ast_syntax_valid": True, "has_launch_optimization_wrapper": ("cudaGraph" in code or "cudaLaunchKernelEx" in code), "smem_within_cta_cap": smem_u is not None and smem_u <= cap.max_smem_per_cta_kb}
    )
    if config_overrides:
        audit["smem_within_cta_cap"] = None
    # A named CUDA template is not a callable device body.
    entry_point: str | None = audit.get("entry_point")
    if backend == "cuda" and not report["cuda"]["requires_device_body"]:
        entry_point = report["cuda"]["symbol"]
    report.update(
        code=code,
        entry_point=entry_point,
        static_audit=audit,
        falsification_checklist=[
            "Run FP32 numerical parity check (`proofline locate-error` if parity fails) before benchmarking speed.",
            "Verify compiled `ptxas --verbose` reports 0 spill stores and register count <= occupancy cliff.",
            "Benchmark with `proofline bench` (interleaved A/B-B/A, L2 flush, 95% CI) using the recommended launch regime.",
        ],
        provenance="UNVERIFIED_OVERRIDE" if config_overrides else "DERIVED_AND_ESTIMATED",
    )
    return _sanitize_json(report)


def forge_iterate(
    kernel_floor_us: float,
    gpu: GPU | str | ConstraintIR | None = None,
    *,
    measured_us: float | None = None,
    current_launch_mode: str | None = None,
    num_kernels_in_chain: int | None = None,
    static_shapes: bool = True,
    homogeneous_batch_launches: bool = False,
    can_fuse_megakernel: bool = False,
    target_efficiency: float | None = None,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    ncu_csv: Any = None,
    sass_dump: Any = None,
    error_report: Mapping[str, Any] | None = None,
    bench_report: Mapping[str, Any] | None = None,
    schedule_hint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Single closed-loop kernel refinement step: Soundness -> Parity -> Launch Tax -> Microarch Mutations -> Stop Gate.

    Consumes any subset of static/compiled/measured evidence and emits priority-ordered concrete
    kernel & launch mutations plus an agent-ready `next_iteration_prompt`.
    """
    from proofline.compiler.forge.refinement import refine_kernel

    return refine_kernel(
        {},
        kernel_floor_us,
        gpu,
        measured_us=measured_us,
        current_launch_mode=current_launch_mode,
        num_kernels_in_chain=num_kernels_in_chain,
        static_shapes=static_shapes,
        homogeneous_batch_launches=homogeneous_batch_launches,
        can_fuse_megakernel=can_fuse_megakernel,
        target_efficiency=target_efficiency,
        ptx_source=ptx_source,
        ptxas_log=ptxas_log,
        ncu_csv=ncu_csv,
        sass_dump=sass_dump,
        error_report=error_report,
        bench_report=bench_report,
        schedule_hint=schedule_hint,
    )[1]


def format_forge_report(report: Mapping[str, Any]) -> str:
    """Format any `kernel_forge` report (`launch`, `scaffold`, `iterate`) for terminal display."""
    kind = str(report.get("kind", ""))
    if kind == "kernel_launch_plan":
        roi = report["kernel_vs_launch_roi"]
        lines = [
            f"[Kernel Launch Plan] {report['device']} ({report['arch']}) | kernels={report['num_kernels_in_chain']} | exec_floor={report['kernel_exec_floor_us']:.2f} us",
            f"  Recommended: {report['recommended_regime']} -> {report['recommended_wall_us']:.2f} us ({report['recommended_speedup_vs_eager_x']:.2f}x vs eager Triton)",
            f"  ROI Check  : 20% faster inner kernel under eager = +{roi['inner_kernel_20pct_faster_under_eager_gain_pct']:.1f}% | "
            f"launch upgrade = +{roi['launch_regime_upgrade_gain_pct']:.1f}% -> {roi['priority_verdict']}",
            f"  {'Regime':<24} {'Wall(us)':>10} {'Launch(us)':>11} {'Tax%':>7} {'Speedup':>9} {'Status'}",
            "  " + "-" * 78,
        ]
        for r in report["regimes"]:
            st = "OK" if r["feasible"] else f"NO ({r['infeasible_reason']})"
            lines.append(
                f"  {r['regime']:<24} {r['total_wall_us']:>10.2f} {r['launch_overhead_us']:>11.2f} {r['launch_tax_pct']:>6.1f}% {r['speedup_vs_eager_triton_x']:>8.2f}x {st}"
            )
        return "\n".join(lines)

    if kind == "kernel_forge_scaffold":
        lp = report["launch_plan"]
        sa = report["static_audit"]
        heading: str = (
            f"[Kernel Forge Scaffold] family={report['family']} backend={report['backend']} "
            f"on {report['device']} ({report['arch']}, {report['dtype']})"
        )
        if "cuda" in report:
            cuda: Mapping[str, Any] = report["cuda"]
            heading += (
                f"\n  CUDA: {cuda['implementation']}, {cuda['threads']} threads/CTA. "
                "Estimates describe the model geometry only."
            )
        if lp is None:
            detail: str = f"{heading}\n  {report['reason']}"
            if report["code"] is not None:
                detail += f"\n  Explicit starter override (unverified)\n{report['code']}"
            return detail
        if report.get("status") == "override":
            scope: str = "admitted geometry" if report.get("estimate_scope") == "admitted_geometry" else "base schedule"
            heading += f"\n  Explicit starter override (unverified); estimates refer to the {scope}."
        lines = [
            heading,
            f"  Schedule   : {report['schedule_summary'].get('schedule_kind')} | exec_floor={lp['kernel_exec_floor_us']:.2f} us | "
            f"launch={lp['recommended_regime']} ({lp['recommended_wall_us']:.2f} us, {lp['recommended_speedup_vs_eager_x']:.2f}x vs eager)",
            f"  Static Gate: syntax_ok={sa.get('ast_syntax_valid')} | masked={sa.get('has_masked_memory_ops')} | "
            f"fp32_acc={sa.get('has_fp32_accumulation')} | launch_wrapper={sa.get('has_launch_optimization_wrapper')} | smem_ok={sa.get('smem_within_cta_cap')}",
            "  Generated Scaffold:",
            "-" * 80,
            str(report["code"]),
        ]
        return "\n".join(lines)

    if kind == "kernel_forge_iterate":
        lines = [
            f"[Kernel Forge Iterate] {report['device']} ({report['arch']}) | verdict={report['verdict']} | should_stop={report['should_stop']}",
            f"  Timing     : floor={report['kernel_floor_us']:.2f} us | best_wall_floor={report['modeled_best_wall_floor_us']:.2f} us | "
            f"measured={report['measured_us']} us | eff={report['efficiency_vs_model_floor']}",
        ]
        for b in report.get("blockers", []):
            lines.append(f"  [BLOCKER] {b}")
        for i, m in enumerate(report.get("mutations", [])[:6], 1):
            lines.append(f"  #{i} [P{m['priority']} {m['provenance']}] {m['mutation_id']}: {m['action']}")
        lines.append(f"  Next       : {report['next_iteration_prompt']}")
        return "\n".join(lines)

    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
