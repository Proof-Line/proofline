"""MCP schema and request adapter for proofline_cluster."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import (
    _opt_strict_bool,
    _reject_unknown_keys,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.physical import ENVIRONMENT, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import (
    _OBJ,
    _STR_OBJ_ARR,
    _act_branch,
    _b,
    _i,
    _n,
    _ns,
    _s,
)
from proofline.commands.mcp.semantic import fields, read
from proofline.config import effective_settings

if TYPE_CHECKING:
    from proofline.fleet.system import SystemIR
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput


def description() -> dict[str, Any]:
    from proofline.fleet.serving_evidence import CONTEXT_COUNTS, CONTEXT_LABELS

    policy: dict[str, Any] = effective_settings("cluster")
    models: dict[str, Any] = fields("model")
    properties: dict[str, Any] = {
        "action": _s(enum=list(_ACTIONS)),
        **models,
        "constraints": ENVIRONMENT,
        "hourly_usd": _n(0, desc="USD per GPU-hour; zero means unknown"),
        "gpu": _ns(default=policy["gpu"]),
        "topology": _ns(),
        "storage": _ns(),
        "world_size": _i(1, default=policy["world_size"]),
        "quant": _ns(),
        "prompt_len": _i(1),
        "kv_dtype": _ns(),
        "cross_dc_rtt_ms": _n(gt=0.0),
        "dp": _i(1),
        "tp": _i(1),
        "pp": _i(1),
        "cp": _i(1),
        "ep": _i(1),
        "zero_stage": _i(0, 3),
        "seq_len": _i(1),
        "global_batch_seqs": _i(1),
        "micro_batch_seqs": _i(1),
        "pipeline_schedule": _s(enum=["1f1b", "interleaved_1f1b", "zero_bubble", "dualpipe"]),
        "vpp_chunks": _i(1),
        "deepep_overlap": _b(),
        "sequence_parallel": _b(),
        "activation_checkpointing": _ns("Named policy from catalogs.fleet.training.activation"),
        "moe_skew_factor": _n(1.0),
        "checkpoint_mode": _s(
            enum=["async_local_nvme", "async_parallel_fs", "sync_parallel_fs", "sync_object_store"]
        ),
        "checkpoint_interval_min": _n(gt=0),
        "gpu_afr": _n(0.0, 20.0),
        "restart_recovery_min": _n(0.0),
        "rank_jitter_cv": _n(0.0, 1.0),
        "use_z3": _b(),
        "min_goodput_mfu_pct": _n(0.0, 100.0),
        "min_ettr": _n(0.0, 1.0),
        "top_k": _i(1, 20),
        "mode": _s(enum=["auto", "colocated", "pd_disaggregated"]),
        "prefill_tp": _i(1),
        "prefill_ep": _i(1),
        "decode_tp": _i(1),
        "decode_ep": _i(1),
        "prompt_len_cv": _n(0.0, 5.0),
        "gen_len": _i(1),
        "gen_len_cv": _n(0.0, 5.0),
        "request_mix": {"type": "array", "minItems": 1, "items": _OBJ},
        "serving_context": {
            "type": "object",
            "properties": {**{k: _ns() for k in CONTEXT_LABELS}, **{k: _i(1) for k in CONTEXT_COUNTS}},
            "required": list(CONTEXT_LABELS + CONTEXT_COUNTS),
            "additionalProperties": False,
        },
        "arrival_qps": _n(gt=0.0),
        "ttft_p99_slo_ms": _n(gt=0.0),
        "tpot_p99_slo_ms": _n(gt=0.0),
        "base_prefix_hit_rate": _n(0.0, 0.99),
        "prefix_router": _s(enum=["kv_aware_hash", "round_robin"]),
        "kv_transfer_path": _s(enum=["auto", "scale_up_nvlink", "leaf_rdma_nixl", "spine_rdma_nixl"]),
        "layerwise_kv_transfer": _b(),
        "chunked_prefill": _b(),
        "loop_depth_dist": {"type": "object", "minProperties": 1},
        "depth_batching_mode": _s(enum=["compare", "synchronous", "continuous_depth"]),
        "prediction": _OBJ,
        "nccl_trace": _STR_OBJ_ARR,
        "flight_recorder": _STR_OBJ_ARR,
        "training_log": _STR_OBJ_ARR,
        "serving_log": _STR_OBJ_ARR,
        "tolerance_pct": _n(gt=0.0, hi=200.0),
    }

    return {
        "description": (
            "Production-scale (1k-10k+ GPU) AI cluster analyzer: Jeff-Dean-style AI-cluster latency hierarchy ('numbers'), "
            "4-tier Clos/NVL72 training goodput with DualPipe/DeepEP/straggler/ETTR & Z3 ('train', 'recommend_train'), "
            "PD-disaggregated inference with KV transfer fabric, P99 G/G/c queuing & adaptive-depth batching ('serve'), "
            "and production NCCL/Flight-Recorder/training/serving telemetry reconciliation ('reconcile'). "
            "Supply inline Semantic IR as model and device or system Constraint IR as constraints."
        ),
        "inputSchema": {
            "type": "object",
            **EXCLUSIVE_TARGET,
            "properties": properties,
            "required": ["action"],
            "allOf": [
                _act_branch(
                    "numbers",
                    properties,
                    [
                        *models,
                        "constraints",
                        "gpu",
                        "topology",
                        "storage",
                        "world_size",
                        "prompt_len",
                        "kv_dtype",
                        "cross_dc_rtt_ms",
                    ],
                ),
                _act_branch(
                    "train",
                    properties,
                    [
                        *models,
                        "constraints",
                        "hourly_usd",
                        "gpu",
                        "topology",
                        "storage",
                        "world_size",
                        "dp",
                        "tp",
                        "pp",
                        "cp",
                        "ep",
                        "zero_stage",
                        "seq_len",
                        "global_batch_seqs",
                        "micro_batch_seqs",
                        "quant",
                        "pipeline_schedule",
                        "vpp_chunks",
                        "deepep_overlap",
                        "sequence_parallel",
                        "activation_checkpointing",
                        "moe_skew_factor",
                        "checkpoint_mode",
                        "checkpoint_interval_min",
                        "gpu_afr",
                        "restart_recovery_min",
                        "rank_jitter_cv",
                        "use_z3",
                        "min_goodput_mfu_pct",
                        "min_ettr",
                    ],
                    req=["model"],
                ),
                _act_branch(
                    "recommend_train",
                    properties,
                    [
                        *models,
                        "constraints",
                        "hourly_usd",
                        "gpu",
                        "topology",
                        "storage",
                        "world_size",
                        "seq_len",
                        "global_batch_seqs",
                        "quant",
                        "top_k",
                        "checkpoint_mode",
                        "checkpoint_interval_min",
                        "gpu_afr",
                        "restart_recovery_min",
                        "rank_jitter_cv",
                    ],
                    req=["model"],
                ),
                _act_branch(
                    "serve",
                    properties,
                    [
                        *models,
                        "constraints",
                        "hourly_usd",
                        "gpu",
                        "topology",
                        "world_size",
                        "quant",
                        "mode",
                        "prefill_tp",
                        "prefill_ep",
                        "decode_tp",
                        "decode_ep",
                        "prompt_len",
                        "prompt_len_cv",
                        "gen_len",
                        "gen_len_cv",
                        "request_mix",
                        "serving_context",
                        "arrival_qps",
                        "ttft_p99_slo_ms",
                        "tpot_p99_slo_ms",
                        "base_prefix_hit_rate",
                        "prefix_router",
                        "kv_transfer_path",
                        "layerwise_kv_transfer",
                        "chunked_prefill",
                        "moe_skew_factor",
                        "rank_jitter_cv",
                        "loop_depth_dist",
                        "depth_batching_mode",
                    ],
                    req=["model"],
                    extra={"dependentRequired": {"serving_context": ["arrival_qps"]}},
                ),
                _act_branch(
                    "reconcile",
                    properties,
                    [
                        "prediction",
                        "nccl_trace",
                        "flight_recorder",
                        "training_log",
                        "serving_log",
                        "tolerance_pct",
                    ],
                    req=[],
                    extra={
                        "anyOf": [
                            {"required": [k]}
                            for k in ("nccl_trace", "flight_recorder", "training_log", "serving_log")
                        ]
                    },
                ),
            ],
        },
    }


def _inputs(
    args: dict[str, Any], policy: dict[str, Any], *, model_default: str | None = None
) -> tuple[SemanticInput | str, GPU | ConstraintIR | SystemIR]:
    from proofline.fleet.system import read_environment
    from proofline.host.analysis import _parse_single_gpu_spec

    target: str | ConstraintIR | SystemIR = selector(args, policy["gpu"], loader=read_environment)
    machine: GPU | ConstraintIR | SystemIR = (
        _parse_single_gpu_spec(target, command="proofline_cluster") if isinstance(target, str) else target
    )
    semantic: SemanticInput | None = read(args, "model")
    if semantic is not None:
        return semantic, machine
    model: str = _req_nonempty_str(args, "model", model_default)
    return model, machine


def _price(args: dict[str, Any]) -> float | None:
    return _req_strict_float(args, "hourly_usd", 0.0, min_val=0) if "hourly_usd" in args else None


def _numbers(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.fleet.cluster_scale import cluster_latency_numbers

    policy: dict[str, Any] = effective_settings("cluster")
    cfg, gpu_o = _inputs(args, policy, model_default=policy["model"])
    topo_s = _req_nonempty_str(args, "topology") if "topology" in args else None
    stor_s = _req_nonempty_str(args, "storage") if "storage" in args else None
    return cluster_latency_numbers(
        gpu_o,
        topology=topo_s,
        storage=stor_s,
        world_size=_req_strict_int(args, "world_size", policy["world_size"], min_val=1),
        llm_config=cfg,
        prompt_len=_req_strict_int(args, "prompt_len", policy["prompt_len"], min_val=1),
        kv_dtype=_req_nonempty_str(args, "kv_dtype", policy["kv_dtype"]),
        cross_dc_rtt_ms=_req_strict_float(
            args, "cross_dc_rtt_ms", policy["cross_dc_rtt_ms"], min_val=0.0, exclusive_min=True
        ),
    )


def _reliability(args: dict[str, Any]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if "gpu_afr" in args:
        overrides["gpu_afr"] = _req_strict_float(args, "gpu_afr", 0.0, min_val=0.0, max_val=20.0)
    if "restart_recovery_min" in args:
        overrides["restart_recovery_min"] = _req_strict_float(args, "restart_recovery_min", 0.0, min_val=0.0)
    if "checkpoint_mode" in args:
        overrides["checkpoint_mode"] = _req_nonempty_str(args, "checkpoint_mode")
    if "rank_jitter_cv" in args:
        overrides["rank_jitter_cv"] = _req_strict_float(args, "rank_jitter_cv", 0.0, min_val=0.0, max_val=1.0)
    if "checkpoint_interval_min" in args:
        overrides["checkpoint_interval_min"] = _req_strict_float(
            args, "checkpoint_interval_min", 0.0, min_val=0.0, exclusive_min=True
        )
    return overrides


def _train(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.fleet.cluster_scale import cluster_query, prove_cluster_training_z3

    policy: dict[str, Any] = effective_settings("cluster")
    cfg, gpu_o = _inputs(args, policy)
    rep = cluster_query(
        "train",
        cfg,
        gpu_o,
        hourly_usd=_price(args),
        world_size=_req_strict_int(args, "world_size", policy["world_size"], min_val=1),
        dp=_req_strict_int(args, "dp", 1, min_val=1) if "dp" in args else None,
        tp=_req_strict_int(args, "tp", policy["tp"], min_val=1),
        pp=_req_strict_int(args, "pp", policy["pp"], min_val=1),
        cp=_req_strict_int(args, "cp", policy["cp"], min_val=1),
        ep=_req_strict_int(args, "ep", policy["ep"], min_val=1),
        zero_stage=_req_strict_int(args, "zero_stage", policy["zero_stage"], min_val=0, max_val=3),
        seq_len=_req_strict_int(args, "seq_len", policy["seq_len"], min_val=1),
        global_batch_seqs=_req_strict_int(args, "global_batch_seqs", policy["global_batch_seqs"], min_val=1),
        micro_batch_seqs=_req_strict_int(args, "micro_batch_seqs", policy["micro_batch_seqs"], min_val=1),
        quant=_req_nonempty_str(args, "quant", policy["quant"]),
        topology=_req_nonempty_str(args, "topology") if "topology" in args else None,
        storage=_req_nonempty_str(args, "storage") if "storage" in args else None,
        **_reliability(args),
        pipeline_schedule=_req_nonempty_str(args, "pipeline_schedule", policy["schedule"]),
        vpp_chunks=_req_strict_int(args, "vpp_chunks", policy["vpp_chunks"], min_val=1),
        deepep_overlap=_opt_strict_bool(args, "deepep_overlap"),
        sequence_parallel=_opt_strict_bool(args, "sequence_parallel"),
        activation_checkpointing=_req_nonempty_str(args, "activation_checkpointing", policy["act_ckpt"]),
        moe_skew_factor=_req_strict_float(args, "moe_skew_factor", policy["moe_skew"], min_val=1.0),
    )
    if _req_strict_bool(args, "use_z3", False):
        rep["z3"] = prove_cluster_training_z3(
            rep,
            min_goodput_mfu_pct=_req_strict_float(
                args, "min_goodput_mfu_pct", policy["min_goodput_mfu"], min_val=0.0, max_val=100.0
            ),
            min_ettr=_req_strict_float(args, "min_ettr", policy["min_ettr"], min_val=0.0, max_val=1.0),
        )
    return rep


def _recommend_train(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.fleet.cluster_scale import cluster_query

    policy: dict[str, Any] = effective_settings("cluster")
    cfg, gpu_o = _inputs(args, policy)
    return cluster_query(
        "recommend_train",
        cfg,
        gpu_o,
        hourly_usd=_price(args),
        world_size=_req_strict_int(args, "world_size", policy["world_size"], min_val=1),
        seq_len=_req_strict_int(args, "seq_len", policy["seq_len"], min_val=1),
        global_batch_seqs=_req_strict_int(args, "global_batch_seqs", policy["global_batch_seqs"], min_val=1),
        quant=_req_nonempty_str(args, "quant", policy["quant"]),
        topology=_req_nonempty_str(args, "topology") if "topology" in args else None,
        storage=_req_nonempty_str(args, "storage") if "storage" in args else None,
        **_reliability(args),
        top_k=_req_strict_int(args, "top_k", policy["top_k"], min_val=1, max_val=20),
    )


def _serve(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.fleet.cluster_scale import analyze_cluster_inference

    policy: dict[str, Any] = effective_settings("cluster")
    cfg, gpu_o = _inputs(args, policy)
    req_mix = args.get("request_mix")
    if "request_mix" in args:
        if not isinstance(req_mix, list) or not req_mix:
            raise ValueError("request_mix must be a non-empty list of request bucket objects")
        for idx_m, item_m in enumerate(req_mix):
            if not isinstance(item_m, dict):
                raise ValueError(f"request_mix[{idx_m}] must be an object")  # noqa: TRY004
            _reject_unknown_keys(item_m, {"weight", "prompt_len", "gen_len"}, f"request_mix[{idx_m}]")
            if "prompt_len" not in item_m or "gen_len" not in item_m:
                raise ValueError(f"request_mix[{idx_m}] requires 'prompt_len' and 'gen_len'")
            _req_strict_int(item_m, "prompt_len", 1, min_val=1)
            _req_strict_int(item_m, "gen_len", 1, min_val=1)
            if "weight" in item_m:
                _req_strict_float(item_m, "weight", 1.0, min_val=0.0, exclusive_min=True)
    ld_dist = args.get("loop_depth_dist")
    if "loop_depth_dist" in args:
        if not isinstance(ld_dist, dict) or not ld_dist:
            raise ValueError(
                "loop_depth_dist must be a non-empty object mapping positive step counts to probabilities"
            )
        for k_d, v_d in ld_dist.items():
            if isinstance(k_d, bool):
                raise ValueError("loop_depth_dist keys must be positive integers")  # noqa: TRY004
            try:
                di_k = int(str(k_d).strip(), 10)
            except ValueError as exc:
                raise ValueError(f"invalid loop_depth_dist key {k_d!r}") from exc
            if di_k < 1:
                raise ValueError(f"loop_depth_dist depth must be >= 1, got {di_k}")
            if (
                isinstance(v_d, bool)
                or not isinstance(v_d, (int, float))
                or not math.isfinite(float(v_d))
                or float(v_d) < 0.0
            ):
                raise ValueError(f"loop_depth_dist[{k_d!r}] must be a finite non-negative number")
    return analyze_cluster_inference(
        cfg,
        gpu_o,
        hourly_usd=_price(args),
        world_size=_req_strict_int(args, "world_size", policy["world_size"], min_val=1),
        topology=_req_nonempty_str(args, "topology") if "topology" in args else None,
        quant=_req_nonempty_str(args, "quant", policy["serve_quant"]),
        mode=_req_nonempty_str(args, "mode", policy["mode"]),
        prefill_tp=_req_strict_int(args, "prefill_tp", 1, min_val=1) if "prefill_tp" in args else None,
        prefill_ep=_req_strict_int(args, "prefill_ep", policy["prefill_ep"], min_val=1),
        decode_tp=_req_strict_int(args, "decode_tp", 1, min_val=1) if "decode_tp" in args else None,
        decode_ep=_req_strict_int(args, "decode_ep", 1, min_val=1) if "decode_ep" in args else None,
        prompt_len_mean=_req_strict_int(args, "prompt_len", policy["prompt_len"], min_val=1),
        prompt_len_cv=_req_strict_float(args, "prompt_len_cv", policy["prompt_cv"], min_val=0.0, max_val=5.0),
        gen_len_mean=_req_strict_int(args, "gen_len", policy["gen_len"], min_val=1),
        gen_len_cv=_req_strict_float(args, "gen_len_cv", policy["gen_cv"], min_val=0.0, max_val=5.0),
        request_mix=req_mix,
        serving_context=args.get("serving_context"),
        arrival_qps=_req_strict_float(args, "arrival_qps", 1.0, min_val=0.0, exclusive_min=True)
        if "arrival_qps" in args
        else None,
        ttft_p99_slo_ms=_req_strict_float(
            args, "ttft_p99_slo_ms", policy["ttft_p99_slo_ms"], min_val=0.0, exclusive_min=True
        ),
        tpot_p99_slo_ms=_req_strict_float(
            args, "tpot_p99_slo_ms", policy["tpot_p99_slo_ms"], min_val=0.0, exclusive_min=True
        ),
        base_prefix_hit_rate=_req_strict_float(
            args, "base_prefix_hit_rate", policy["prefix_hit"], min_val=0.0, max_val=0.99
        ),
        prefix_router=_req_nonempty_str(args, "prefix_router", policy["prefix_router"]),
        kv_transfer_path=_req_nonempty_str(args, "kv_transfer_path", policy["kv_path"]),
        layerwise_kv_transfer=_opt_strict_bool(args, "layerwise_kv_transfer"),
        chunked_prefill=_opt_strict_bool(args, "chunked_prefill"),
        moe_skew_factor=_req_strict_float(args, "moe_skew_factor", policy["moe_skew"], min_val=1.0),
        rank_jitter_cv=_req_strict_float(
            args, "rank_jitter_cv", 0.0, min_val=0.0, max_val=1.0
        ) if "rank_jitter_cv" in args else None,
        loop_depth_dist=ld_dist,
        depth_batching_mode=_req_nonempty_str(args, "depth_batching_mode", policy["depth_mode"]),
    )


def _reconcile(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.fleet.cluster_scale import reconcile_cluster_evidence

    policy: dict[str, Any] = effective_settings("cluster")
    pred_v = args.get("prediction")
    if "prediction" in args and not isinstance(pred_v, dict):
        raise ValueError("prediction must be an object if provided")
    ev_keys = ("nccl_trace", "flight_recorder", "training_log", "serving_log")
    ev_vals: dict[str, Any] = {}
    for ek in ev_keys:
        if ek in args:
            ev_raw = args[ek]
            if isinstance(ev_raw, str):
                if not ev_raw.strip():
                    raise ValueError(f"{ek} must be a non-empty string, object, or list")
            elif not isinstance(ev_raw, (dict, list)):
                raise ValueError(f"{ek} must be a non-empty string, object, or list")
            ev_vals[ek] = ev_raw
        else:
            ev_vals[ek] = None
    if all(v is None for v in ev_vals.values()):
        raise ValueError(
            "reconcile requires at least one of nccl_trace, flight_recorder, training_log, serving_log"
        )
    return reconcile_cluster_evidence(
        pred_v,
        nccl_trace=ev_vals["nccl_trace"],
        flight_recorder=ev_vals["flight_recorder"],
        training_log=ev_vals["training_log"],
        serving_log=ev_vals["serving_log"],
        tolerance_pct=_req_strict_float(
            args, "tolerance_pct", policy["tolerance_pct"], min_val=0.0, exclusive_min=True, max_val=200.0
        ),
    )


_ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "numbers": _numbers,
    "train": _train,
    "recommend_train": _recommend_train,
    "serve": _serve,
    "reconcile": _reconcile,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    return _ACTIONS[_req_nonempty_str(args, "action")](args)
