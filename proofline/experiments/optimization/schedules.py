"""Schedule selectors and hardware feasibility checks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from functools import partial
from typing import Any, SupportsFloat, SupportsIndex, get_args

from proofline._native import hardware
from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline._utils import strict_bool as _strict_bool
from proofline.config import Configuration, current_config, settings, use_config
from proofline.experiments.optimization.runtime import (
    _normalize_bound_label,
    _strict_int,
    as_mapping,
    option_values,
)
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.operators import Product
from proofline.scheduling.defaults import workspace_budget, workspace_domain
from proofline.scheduling.gemm_domain import prepare_gemm_planner
from proofline.scheduling.non_gemm_solvers import (
    solve_attention_schedule,
    solve_fused_reduction_schedule,
    solve_moe_grouped_gemm_schedule,
)
from proofline.scheduling.policies import (
    GemmBackend,
    GemmPolicy,
    RowLowering,
    resolve_policy,
)
from proofline.scheduling.schedule_solver import solve_gemm_schedule

_VALID_SCHEDULE_CANDIDATE_KINDS = frozenset(
    {"gemm", "attention", "reduction", "moe", "triton_config"}
)
_MIB_TO_MB = (1024.0**2) / 1e6
_SOLVER_CONTROL_CFG_KEYS = frozenset(
    {
        "backend",
        "lowering",
        "policy",
        "max_regs_per_thread",
        "max_workspace_bytes",
        "allow_split_k",
        "allow_stream_k",
        "allow_warp_spec",
        "epilogue_ops",
        "mla_kv_lora_rank",
        "mla_rope_dim",
        "paged_kv_block_size",
        "kv_dtype",
        "v_head_dim",
        "skew_factor",
        "gated_mlp",
        "routing_counts",
        "weight_dtype",
        "op_kind",
    }
)
_CFG_SELECTOR_ALIASES = {
    "BLOCK_SIZE_M": ("BLOCK_SIZE_M", "BLOCK_M"),
    "BLOCK_M": ("BLOCK_M", "BLOCK_SIZE_M"),
    "BLOCK_SIZE_N": ("BLOCK_SIZE_N", "BLOCK_N"),
    "BLOCK_N": ("BLOCK_N", "BLOCK_SIZE_N"),
    "BLOCK_SIZE_K": ("BLOCK_SIZE_K", "BLOCK_K"),
    "BLOCK_K": ("BLOCK_K", "BLOCK_SIZE_K"),
    "GROUP_SIZE_M": ("GROUP_SIZE_M", "group_m"),
    "GROUP_M": ("GROUP_SIZE_M", "group_m"),
    "SPLIT_K": ("SPLIT_K", "split_k"),
    "split_k": ("split_k", "SPLIT_K"),
}


def _optional_dim(value: object, key: str) -> int | None:
    return None if value is None else _strict_int(value, key, min_val=1)


def _routing_counts(value: object) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError(  # noqa: TRY004 - legacy candidate diagnostics
            "routing_counts must be a sequence of non-negative integers, not str/bytes"
        )
    return tuple(
        _strict_int(count, f"routing_counts[{i}]", min_val=0)
        for i, count in enumerate(option_values(value, "routing_counts"))
    )


def _skew_factor(value: object) -> float:
    if isinstance(value, (str, bytes, bytearray, memoryview, SupportsFloat, SupportsIndex)):
        return float(value)
    raise ValueError(f"skew_factor must be numeric, got {value!r}")


def _schedule_matches_selector(sched: Mapping[str, Any], selectors: Mapping[str, Any]) -> bool:
    tc: Mapping[str, object] = as_mapping(sched.get("triton_config"))
    for sk, sval in selectors.items():
        aliases = _CFG_SELECTOR_ALIASES.get(sk, (sk,))
        found = False
        matched = False
        for ak in aliases:
            if ak in sched:
                found = True
                matched = (
                    sched[ak] == sval or str(sched[ak]).strip().lower() == str(sval).strip().lower()
                )
                break
            if ak in tc:
                found = True
                matched = tc[ak] == sval or str(tc[ak]).strip().lower() == str(sval).strip().lower()
                break
        if not found or not matched:
            return False
    return True


def _workspace_limit(memory_mb: float | None, config: Mapping[str, Any]) -> int | None:
    """Invert bytes / 1_000_000 without admitting the preceding float.

    A rounded product can differ by one byte in either direction. The upper
    midpoint of the MB float's rounding interval bounds every byte count
    whose MB representation fits; check the tie with round-to-even division.
    """
    cap: int | None = workspace_budget(config.get("max_workspace_bytes"))
    if memory_mb is None:
        return cap
    edge: Fraction = (Fraction(memory_mb) + Fraction(math.ulp(memory_mb)) / 2) * 1_000_000
    count: int = int(edge)
    if (
        edge.denominator == 1
        and (Fraction(memory_mb) / Fraction(math.ulp(memory_mb))).numerator % 2
    ):
        count -= 1
    return count if cap is None else min(count, cap)


def _extract_schedule_ws_mb(best: Mapping[str, Any]) -> float | None:
    # A rounded MiB display can hide entire statistics planes.
    for raw in ("workspace_bytes", "_raw_ws_alloc_b"):
        if best.get(raw) is not None:
            size: float | None = _opt_finite_nonneg(best[raw])
            return size / 1e6 if size is not None else None
    for mib_key in ("stream_k_workspace_mib", "split_k_workspace_mib", "split_kv_workspace_mib"):
        if best.get(mib_key) is not None:
            v_mib = _opt_finite_nonneg(best.get(mib_key))
            if v_mib is None:
                return None
            return v_mib * _MIB_TO_MB
    if best.get("workspace_mb") is not None:
        v_mb = _opt_finite_nonneg(best.get("workspace_mb"))
        if v_mb is None:
            return None
        return v_mb
    for sk_k in ("split_k", "split_kv", "split_row"):
        if best.get(sk_k) is not None:
            sk_num = _opt_finite_nonneg(best.get(sk_k))
            if sk_num is None or sk_num > 1.0:
                return None
    skind = str(best.get("schedule_kind") or "").lower()
    if any(tok in skind for tok in ("split_k", "split_kv", "stream_k", "stream-k")):
        return None
    return 0.0


def _selector_count(selectors: Mapping[str, Any], key: str) -> int | None:
    for name in _CFG_SELECTOR_ALIASES.get(key, (key,)):
        if name in selectors:
            number: Any = selectors[name]
            if isinstance(number, str) and number.strip().isdecimal():
                number = int(number)
            return _strict_int(number, name, min_val=1)
    return None


def _selector_scope(
    kind: str,
    policy: str,
    backend: str,
    target: ConstraintIR,
    selectors: Mapping[str, Any],
    query_length: int | None,
) -> Configuration | dict[str, Any]:
    """Restrict the family before ranking; a shortlist is not its domain."""
    config: Configuration = current_config()
    if not selectors or kind == "reduction":
        return config
    catalog: str = "schedules" if kind == "gemm" else "nongemm"
    source: Mapping[str, Any] = config.catalog(catalog).get(policy, {})
    if source.get("kind") != kind:
        raise ValueError(f"Unknown {kind} policy {policy!r}")
    facts: dict[str, Any] = target.architecture_facts()
    asynchronous: bool = backend != "cuda" and (facts["has_cp_async"] or facts["has_tma"])
    axes: dict[str, Any] = {}

    def pin(name: str, value: Any) -> None:
        # A conflicting explicit policy stays in force. Final matching then
        # reports the unavailable request rather than relaxing that policy.
        domain: Any = source.get(name)
        if value is not None and (domain == "derive" or domain and value in domain):
            axes[name] = [value]

    pin("async_stages" if asynchronous else "sync_stages", _selector_count(selectors, "num_stages"))
    warps: int | None = _selector_count(selectors, "num_warps")
    if kind == "attention":
        decode: bool = query_length is not None and query_length <= source["decode_max_rows"]
        prefix: str = "decode_" if decode else ""
        pin(prefix + "rows", _selector_count(selectors, "Br"))
        pin(prefix + "columns", _selector_count(selectors, "Bc"))
        pin(prefix + "splits", _selector_count(selectors, "split_kv"))
        pin("decode_warps" if decode and not facts["has_wgmma"] else "warps", warps)
    else:
        bm: int | None = _selector_count(selectors, "BLOCK_M")
        bn: int | None = _selector_count(selectors, "BLOCK_N")
        pin("block_k", _selector_count(selectors, "BLOCK_K"))
        pin("warps", warps)
        if kind == "moe":
            pin("block_m", bm)
            pin("block_n", bn)
        else:
            if bm is not None and bn is not None:
                pin("tiles", (bm, bn))
            if warps is not None and warps > source["producer_warps"]:
                pin("specialized_warps", warps)
            pin("group_m", _selector_count(selectors, "GROUP_M"))
            mode: str | None = selectors.get("schedule_kind")
            split: int | None = _selector_count(selectors, "split_k")
            if split is not None and split > 1:
                pin("split_k", split)
                mode = "split_k_two_stage"
            if split == 1 and mode is None:
                unsplit: list[str] = [
                    name for name in source["modes"] if name != "split_k_two_stage"
                ]
                if unsplit:
                    axes["modes"] = unsplit
            else:
                pin("modes", mode)
    return {"catalogs": {catalog: {policy: axes}}} if axes else config


def _schedule_metrics(row: Mapping[str, Any], backend: str, lowering: str | None) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "backend": backend,
        "schedule_kind": row.get("schedule_kind"),
        "occupancy_pct": row.get("occupancy_pct"),
        "staged_smem_kb": row.get("staged_smem_kb"),
        "est_regs_per_thread": row.get("est_regs_per_thread"),
    }
    if lowering is not None:
        metrics["lowering"] = lowering
    for name in (
        "shared_bytes",
        "workspace_bytes",
        "num_warps",
        "num_stages",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "group_m",
        "split_k",
        "Br",
        "Bc",
        "split_kv",
        "schedule_order",
        "gqa_packed_heads",
        "split_row",
        "iteration_elements",
        "vector_elems",
        "chunk_hidden_dim",
    ):
        if name in row:
            metrics[name] = row[name]
    return metrics


def _evaluate_triton_config(
    cfg: Mapping[str, object],
    prob: Mapping[str, Any],
    target: ConstraintIR,
    dtype: str,
    backend: str,
    policy: str,
    eff_reg_cap: int,
    max_workspace_bytes: int | None,
) -> dict[str, Any]:
    """Admit one concrete Triton launch, then apply AutoLoop's wave timing convention."""
    from proofline._native.gemm_search import GemmRequest

    dimensions: Mapping[str, Any] = settings("optimization_shapes")["triton_config"]
    tiles: Mapping[str, Any] = settings("optimization_tiles")
    raw_epi_tr = (
        cfg.get("epilogue_ops") if cfg.get("epilogue_ops") is not None else prob.get("epilogue_ops")
    )
    if raw_epi_tr:
        epi_norm = (
            (raw_epi_tr,)
            if isinstance(raw_epi_tr, str)
            else option_values(raw_epi_tr, "epilogue_ops")
        )
        if epi_norm:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_UNSUPPORTED_TRITON_EPILOGUE",
                "prune_detail": (
                    f"triton_config analytical evaluator does not model epilogue_ops={epi_norm!r}; "
                    "use kind='gemm' schedule solver or evaluate a module candidate."
                ),
                "est_latency_us": None,
                "est_mem_mb": None,
                "binding": "unsupported_triton_epilogue",
            }
    bm = _strict_int(
        cfg.get("BLOCK_M", cfg.get("BLOCK_SIZE_M", tiles["BLOCK_M"])), "BLOCK_M", min_val=16
    )
    bn = _strict_int(
        cfg.get("BLOCK_N", cfg.get("BLOCK_SIZE_N", tiles["BLOCK_N"])), "BLOCK_N", min_val=16
    )
    bk = _strict_int(
        cfg.get("BLOCK_K", cfg.get("BLOCK_SIZE_K", tiles["BLOCK_K"])), "BLOCK_K", min_val=16
    )
    nw = _strict_int(cfg.get("num_warps", tiles["num_warps"]), "num_warps", min_val=1)
    ns = _strict_int(cfg.get("num_stages", tiles["num_stages"]), "num_stages", min_val=1)
    product: Product = Product(
        m=_strict_int(prob.get("M", dimensions["M"]), "problem.M", min_val=1),
        n=_strict_int(prob.get("N", dimensions["N"]), "problem.N", min_val=1),
        k=_strict_int(prob.get("K", dimensions["K"]), "problem.K", min_val=1),
        batch=_strict_int(prob.get("batch", dimensions["batch"]), "problem.batch", min_val=1),
    )
    split_k = _strict_int(
        cfg.get("SPLIT_K", cfg.get("split_k", tiles["split_k"])), "split_k", min_val=1
    )
    metrics: dict[str, Any] = {
        "backend": "triton",
        **workspace_domain(target.profile.usable_vram_bytes() or None, max_workspace_bytes),
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "num_stages": ns,
        "num_warps": nw,
        "split_k": split_k,
    }
    ws_mb: float = 0.0

    def reject(reason: str, detail: str, binding: str) -> dict[str, Any]:
        return {
            "feasible": False,
            "prune_reason": reason,
            "prune_detail": detail,
            "est_latency_us": None,
            "est_mem_mb": ws_mb,
            "binding": binding,
            "metrics": metrics,
        }

    if not target.limits.supported:
        return reject(
            "PRUNED_UNSUPPORTED_OCCUPANCY_BACKEND",
            f"Occupancy model unsupported for {target.arch}",
            "occupancy_unsupported",
        )
    mode: str = "split_k_two_stage" if split_k > 1 else "data_parallel"
    if backend != "triton" or cfg.get("schedule_kind", mode) != mode or cfg.get("warp_specialized"):
        return reject(
            "PRUNED_INVALID_TRITON_CONFIG",
            f"This emitter requires a Triton {mode} schedule",
            "triton_config",
        )
    # A concrete launch supplies its own axes. Pinned K tiles may mask
    # a tail and pinned stages pay for all buffers even on short K.
    pinned: GemmPolicy = replace(
        resolve_policy(policy, GemmPolicy),
        modes=(mode,),
        tiles=((bm, bn),),
        block_k=(bk,),
        warps=(nw,),
        async_stages=(ns,),
        sync_stages=(ns,),
        split_k=(split_k,) if split_k > 1 else (),
        max_split_waves=0,
    )
    planner = prepare_gemm_planner(target, dtype, pinned)
    request = GemmRequest(
        product.m, product.n, product.k, product.batch, eff_reg_cap, 1, True, False, False, False, "triton",
        max_workspace_bytes,
    )
    window: dict[str, Any] = planner.inspect(request, bm, bn, bk, nw, mode, split_k)
    ws_mb = window["workspace_bytes"] / 1e6
    shared: float = max(window["stage_bytes"] * ns, window["exchange_bytes"])
    est_regs: int = window["registers"]
    metrics.update(
        schedule_kind=mode,
        shared_bytes=shared,
        workspace_bytes=window["workspace_bytes"],
        stage_bytes=window["stage_bytes"],
        exchange_bytes=window["exchange_bytes"],
        staged_smem_kb=round(shared / 1024, 2),
        est_regs_per_thread=est_regs,
        register_limit=window["register_limit"],
        max_warps=window["max_warps"],
    )
    status: str = window["status"]
    if status == "workspace":
        return reject(
            "PRUNED_EXCEEDS_MEMORY_BUDGET",
            f"split_k workspace={int(window['workspace_bytes'])} B exceeds "
            f"limit={metrics['workspace_limit_bytes']} B",
            "memory_budget",
        )
    if status == "shared_memory" or shared > 0 and ns > window["storage_stages"]:
        return reject(
            "PRUNED_INFEASIBLE_SMEM",
            f"Requested {shared:g} B shared; capacity {target.capacity().shared_bytes} B",
            "smem_limit",
        )
    if status == "registers":
        return reject(
            "PRUNED_INFEASIBLE_REGS",
            f"Requested {est_regs} registers/thread; grant {window['register_limit']}",
            "register_limit",
        )
    if status != "feasible" or ns not in window["stages"]:
        return reject(
            "PRUNED_INVALID_TRITON_CONFIG",
            f"Triton {mode} rejected {bm}x{bn}x{bk}, {nw} warps, {ns} stages, split={split_k}: {status}; team limit {window['max_warps']}",
            "triton_config",
        )
    occ = target.evaluate_launch(nw * target.limits.warp_size, est_regs, shared)
    res_ctas: int = occ["resident_ctas"] or 0
    if not res_ctas:
        return reject(
            "PRUNED_ZERO_RESIDENT_CTAS", f"0 resident CTAs/SM: {occ['limiters']}", "occupancy_zero"
        )
    # Wave-quantized effective latency estimate (compute vs HBM with tail-wave factor)
    n_ctas = product.batch * math.ceil(product.m / bm) * math.ceil(product.n / bn) * split_k
    sm_count = max(1, int(target.device_facts()["sms"]))
    cap_wave = max(1, sm_count * res_ctas)
    n_waves = math.ceil(n_ctas / cap_wave)
    wave_eff = float(n_ctas) / float(n_waves * cap_wave)
    total_flops: float = float(product.flops)
    # Split-K workspace partials are written by split-K CTAs AND read back by the reduction stage (>= 2x workspace traffic).
    b_elem: float = target.profile.storage_bytes(target.canonical_format(dtype))
    total_bytes: float = (
        product.compulsory_bytes((b_elem, b_elem, b_elem))
        + 2.0 * window["workspace_bytes"]
    )
    # Wave occupancy derates the hardware floor. Dispatch is paid once,
    # independent of the number of waves in the launch.
    throughput: float = target.profile.peak_flops(target.canonical_format(dtype))
    seconds: float
    binding: str
    _, seconds, binding, _ = hardware.rank(
        [(total_flops, total_bytes, 0.0, throughput)], target.profile.bandwidth(), 0.0
    )[0]
    eff_us: float = (
        seconds / max(wave_eff, tiles["wave_floor"]) + target.profile.graph_seconds()
    ) * 1e6
    return {
        "feasible": True,
        "prune_reason": None,
        "prune_detail": None,
        "est_latency_us": eff_us,
        "est_mem_mb": ws_mb,
        "binding": binding,
        "metrics": {
            **metrics,
            "traffic_bytes": total_bytes,
            "occupancy_pct": round(float(occ["occupancy_pct"] or 0.0), 2),
            "resident_ctas_per_sm": res_ctas,
            "wave_efficiency": round(wave_eff, 4),
            "n_ctas": n_ctas,
        },
    }


def _evaluate_schedule_candidate(
    cand: Mapping[str, Any],
    gpu: GPU | ConstraintIR,
    dtype: str,
    *,
    max_regs_per_thread: int,
    memory_budget_mb: float | None,
) -> dict[str, Any]:
    kind = str(cand.get("kind") or "").strip().lower()
    if kind not in _VALID_SCHEDULE_CANDIDATE_KINDS:
        raise ValueError(
            f"Unsupported schedule candidate kind={kind!r}; expected one of {sorted(_VALID_SCHEDULE_CANDIDATE_KINDS)}"
        )
    prob = cand.get("problem")
    if not isinstance(prob, Mapping):
        raise ValueError(f"Schedule candidate {cand.get('id')!r} requires a 'problem' dict")  # noqa: TRY004 - legacy candidate diagnostics
    cfg: Mapping[str, object] = as_mapping(cand.get("config"))
    dimensions: Mapping[str, Any] = settings("optimization_shapes")[kind]
    tiles: Mapping[str, Any] = settings("optimization_tiles")
    target: ConstraintIR = gpu if isinstance(gpu, ConstraintIR) else gpu.constraint_ir()
    cand_max_regs = _strict_int(
        cfg.get("max_regs_per_thread", max_regs_per_thread),
        "max_regs_per_thread",
        min_val=1,
        max_val=255,
    )
    eff_reg_cap = min(
        cand_max_regs, max_regs_per_thread, target.limits.max_registers_per_thread or cand_max_regs
    )
    default_backend: str = (
        "triton"
        if kind == "triton_config" or cfg.get("lowering") in ("streaming", "triton")
        else "model"
    )
    backend: Any = cfg.get("backend", default_backend)
    lowering: Any = cfg.get("lowering", "triton" if backend == "triton" else "any")
    if kind == "reduction":
        if lowering not in get_args(RowLowering) or backend != (
            "model" if lowering == "any" else "triton"
        ):
            raise ValueError(
                "Reduction requires backend model/triton and lowering any/streaming/triton"
            )
    elif (
        "lowering" in cfg
        or backend not in get_args(GemmBackend)
        or (backend == "cuda" and kind != "gemm")
    ):
        raise ValueError(f"Unknown backend or lowering for {kind}: {backend!r}, {lowering!r}")
    family: str = "gemm" if kind == "triton_config" else kind
    policy: str = str(
        cfg.get("policy")
        or current_config().effective_settings("schedule")[f"{family}_policy"]
        or family
    )

    if kind in ("triton_config", "gemm"):
        raw_wd_eval = (
            cfg.get("weight_dtype")
            if cfg.get("weight_dtype") is not None
            else prob.get("weight_dtype")
        )
        if raw_wd_eval is not None:
            wd_norm = target.canonical_format(str(raw_wd_eval))
            act_norm = target.canonical_format(dtype)
            if wd_norm != act_norm:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNSUPPORTED_MIXED_WEIGHT_DTYPE",
                    "prune_detail": (
                        f"{kind} schedule solver does not model mixed weight_dtype={wd_norm!r} != "
                        f"activation dtype={act_norm!r}; supply homogeneous dtype or evaluate empirically."
                    ),
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "unsupported_mixed_dtype",
                }

    max_workspace: int | None = _workspace_limit(memory_budget_mb, cfg)
    if kind == "triton_config":
        return _evaluate_triton_config(
            cfg, prob, target, dtype, backend, policy, eff_reg_cap, max_workspace
        )

    selectors: dict[str, Any] = {
        str(k): v for k, v in cfg.items() if str(k) not in _SOLVER_CONTROL_CFG_KEYS
    }
    solver_top_k = tiles["selector_pool_size"] if selectors else 1
    query_length: int | None = (
        _strict_int(prob.get("q_len", dimensions["q_len"]), "problem.q_len", min_val=1)
        if kind == "attention"
        else None
    )
    scope = _selector_scope(kind, policy, backend, target, selectors, query_length)
    solve: partial[dict[str, Any]]
    if kind == "gemm":
        for req_dim in ("M", "N", "K"):
            if req_dim not in prob:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_INVALID_SCHEDULE_SPEC",
                    "prune_detail": f"GEMM schedule missing required problem.{req_dim}",
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "invalid_spec",
                }
        solve = partial(
            solve_gemm_schedule,
            _strict_int(prob["M"], "problem.M", min_val=1),
            _strict_int(prob["N"], "problem.N", min_val=1),
            _strict_int(prob["K"], "problem.K", min_val=1),
            batch=_strict_int(prob.get("batch", dimensions["batch"]), "problem.batch", min_val=1),
            dtype=dtype,
            device=target,
            policy=policy,
            backend=backend,
            epilogue_ops=tuple(
                str(op)
                for op in option_values(
                    cfg.get("epilogue_ops", prob.get("epilogue_ops", ())), "epilogue_ops"
                )
            ),
            top_k=solver_top_k,
            allow_split_k=_strict_bool(cfg.get("allow_split_k", True), "config.allow_split_k"),
            allow_stream_k=_strict_bool(cfg.get("allow_stream_k", True), "config.allow_stream_k"),
            allow_warp_spec=_strict_bool(
                cfg.get("allow_warp_spec", True), "config.allow_warp_spec"
            ),
            max_regs_per_thread=eff_reg_cap,
        )
    elif kind == "attention":
        assert query_length is not None
        raw_vhd_e = cfg.get("v_head_dim")
        if raw_vhd_e is None:
            raw_vhd_e = prob.get("v_head_dim")
        raw_kvd_e = cfg.get("kv_dtype")
        if raw_kvd_e is None:
            raw_kvd_e = prob.get("kv_dtype")
        raw_mla_r_e = cfg.get("mla_kv_lora_rank")
        if raw_mla_r_e is None:
            raw_mla_r_e = prob.get("mla_kv_lora_rank")
        raw_mla_rope_e = cfg.get("mla_rope_dim")
        if raw_mla_rope_e is None:
            raw_mla_rope_e = prob.get("mla_rope_dim", dimensions["mla_rope_dim"])
        raw_paged_e = cfg.get("paged_kv_block_size")
        if raw_paged_e is None:
            raw_paged_e = prob.get("paged_kv_block_size")
        solve = partial(
            solve_attention_schedule,
            batch=_strict_int(prob.get("batch", dimensions["batch"]), "problem.batch", min_val=1),
            num_q_heads=_strict_int(
                prob.get("num_q_heads", dimensions["num_q_heads"]),
                "problem.num_q_heads",
                min_val=1,
            ),
            num_kv_heads=prob.get("num_kv_heads"),
            q_len=query_length,
            kv_len=_strict_int(
                prob.get("kv_len", dimensions["kv_len"]), "problem.kv_len", min_val=1
            ),
            head_dim=_strict_int(
                prob.get("head_dim", dimensions["head_dim"]), "problem.head_dim", min_val=1
            ),
            v_head_dim=_optional_dim(raw_vhd_e, "v_head_dim"),
            causal=_strict_bool(prob.get("causal", dimensions["causal"]), "problem.causal"),
            causal_alignment=str(cfg.get("causal_alignment", prob.get("causal_alignment", "bottom_right"))),
            dtype=dtype,
            kv_dtype=raw_kvd_e,
            device=target,
            policy=policy,
            backend=backend,
            mla_kv_lora_rank=_optional_dim(raw_mla_r_e, "mla_kv_lora_rank"),
            mla_rope_dim=_strict_int(raw_mla_rope_e, "mla_rope_dim", min_val=1),
            paged_kv_block_size=_optional_dim(raw_paged_e, "paged_kv_block_size"),
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )
    elif kind == "reduction":
        raw_opk_c = cfg.get("op_kind")
        raw_opk_p = prob.get("op_kind")
        if (
            raw_opk_c is not None
            and raw_opk_p is not None
            and str(raw_opk_c).strip().lower() != str(raw_opk_p).strip().lower()
        ):
            raise ValueError(
                f"Conflicting reduction op_kind: problem.op_kind={raw_opk_p!r} != config.op_kind={raw_opk_c!r}"
            )
        eff_opk = (
            raw_opk_c
            if raw_opk_c is not None
            else (raw_opk_p if raw_opk_p is not None else dimensions["op_kind"])
        )
        solve = partial(
            solve_fused_reduction_schedule,
            num_rows=_strict_int(
                prob.get("num_rows", dimensions["num_rows"]), "problem.num_rows", min_val=1
            ),
            hidden_dim=_strict_int(
                prob.get("hidden_dim", dimensions["hidden_dim"]),
                "problem.hidden_dim",
                min_val=1,
            ),
            op_kind=str(eff_opk),
            dtype=dtype,
            device=target,
            policy=policy,
            lowering=lowering,
            _trial=(
                _selector_count(selectors, "num_warps") or 0,
                _selector_count(selectors, "split_row") or 0,
                _selector_count(selectors, "iteration_elements") or 0,
                _selector_count(selectors, "vector_elems") or 0,
                _selector_count(selectors, "chunk_hidden_dim") or 0,
            ),
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )
    else:  # moe
        solve = partial(
            solve_moe_grouped_gemm_schedule,
            num_experts=_strict_int(
                prob.get("num_experts", dimensions["num_experts"]),
                "problem.num_experts",
                min_val=1,
            ),
            total_tokens=_strict_int(
                prob.get("total_tokens", dimensions["total_tokens"]),
                "problem.total_tokens",
                min_val=1,
            ),
            top_k_experts=_strict_int(
                prob.get("top_k_experts", dimensions["top_k_experts"]),
                "problem.top_k_experts",
                min_val=1,
            ),
            hidden_dim=_strict_int(
                prob.get("hidden_dim", dimensions["hidden_dim"]),
                "problem.hidden_dim",
                min_val=1,
            ),
            ffn_dim=_strict_int(
                prob.get("ffn_dim", dimensions["ffn_dim"]), "problem.ffn_dim", min_val=1
            ),
            routing_counts=_routing_counts(cfg.get("routing_counts", prob.get("routing_counts"))),
            skew_factor=_skew_factor(
                cfg.get("skew_factor", prob.get("skew_factor", dimensions["skew_factor"]))
            ),
            gated_mlp=_strict_bool(
                cfg.get("gated_mlp", prob.get("gated_mlp", dimensions["gated_mlp"])),
                "gated_mlp",
            ),
            dtype=dtype,
            weight_dtype=cfg.get("weight_dtype", prob.get("weight_dtype")),
            device=target,
            policy=policy,
            backend=backend,
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )
    # Bound generation, not the displayed top-k. If the intersection is
    # empty, replay exactly the same selector without the caller cap solely
    # to explain an otherwise admissible point. The target stays pinned.
    attempts: tuple[int | None, ...] = (
        (max_workspace, None) if max_workspace is not None and kind != "moe" else (None,)
    )
    best: Mapping[str, Any] | None = None
    with use_config(scope):
        for limit in attempts:
            rep: dict[str, Any] = solve() if limit is None else solve(max_workspace_bytes=limit)
            # Regime winners describe feasible alternatives even when every ranked
            # row uses the same ownership protocol. Keep solver order for ties.
            pool: list[Mapping[str, Any]] = [
                row
                for row in (
                    rep.get("best_schedule"),
                    *rep.get("top_candidates", ()),
                    *rep.get("alternatives", ()),
                    *rep.get("regime_comparison", {}).values(),
                    *rep.get("strategy_comparison", {}).values(),
                )
                if isinstance(row, Mapping)
            ]
            best = next((row for row in pool if _schedule_matches_selector(row, selectors)), None)
            if best is not None:
                break

    if best is None:
        return {
            "feasible": False,
            "prune_reason": "PRUNED_UNMATCHED_OR_INFEASIBLE_CONFIG"
            if selectors
            else "PRUNED_NO_FEASIBLE_SCHEDULE",
            "prune_detail": f"No feasible {kind} schedule matches config={selectors} under reg_cap={eff_reg_cap}",
            "est_latency_us": None,
            "est_mem_mb": None,
            "binding": "infeasible",
        }

    row_lowering: str | None = lowering if kind == "reduction" else None
    metrics: dict[str, Any] = _schedule_metrics(best, backend, row_lowering)
    metrics.update(workspace_domain(target.profile.usable_vram_bytes() or None, max_workspace))
    est_us = _opt_finite_nonneg(best.get("est_effective_us"))
    ws_mb = _extract_schedule_ws_mb(best)
    if max_workspace is not None:
        raw = best.get("workspace_bytes")
        unknown: bool = ws_mb is None
        over_budget: bool = (
            raw > max_workspace
            if raw is not None
            else ws_mb is not None and ws_mb > max_workspace / 1e6
        )
        if unknown or over_budget:
            detail: str = (
                f"Unknown workspace under {max_workspace} B budget"
                if unknown
                else f"workspace={ws_mb:g} MB > budget={max_workspace / 1e6:g} MB ({max_workspace} B)"
            )
            return {
                "feasible": False,
                "metrics": metrics,
                "prune_reason": "PRUNED_UNKNOWN_MEMORY"
                if unknown
                else "PRUNED_EXCEEDS_MEMORY_BUDGET",
                "prune_detail": detail,
                "est_latency_us": est_us,
                "est_mem_mb": ws_mb,
                "binding": "memory_budget",
            }
        if limit is None and kind != "moe":
            return {
                "feasible": False,
                "prune_reason": "PRUNED_UNMATCHED_OR_INFEASIBLE_CONFIG",
                "prune_detail": f"Bounded {kind} domain contains no matching schedule",
                "est_latency_us": None,
                "est_mem_mb": None,
                "binding": "infeasible",
            }
    if est_us is None or est_us <= 0.0:
        return {
            "feasible": False,
            "prune_reason": "PRUNED_NONFINITE_ESTIMATE",
            "prune_detail": "Solver returned missing or non-positive est_effective_us",
            "est_latency_us": None,
            "est_mem_mb": ws_mb,
            "binding": "unknown",
        }
    return {
        "feasible": True,
        "prune_reason": None,
        "prune_detail": None,
        "est_latency_us": est_us,
        "est_mem_mb": ws_mb,
        "binding": _normalize_bound_label(best.get("binding")),
        "metrics": metrics,
    }
