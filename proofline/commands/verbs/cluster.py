"""Proofline cluster command support."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import TYPE_CHECKING, Any

from proofline.commands.options import (
    CommandParser,
    add_ir_input,
    add_physical_target,
    ir_input,
)
from proofline.commands.verbs.arguments import (
    _parse_cli_float_bounds,
    _parse_cli_ge1_float,
    _parse_cli_int_bounds,
    _parse_cli_nonempty_str,
    _parse_cli_nonneg_float,
    _parse_cli_pos_float,
    _parse_cli_pos_int,
)
from proofline.config import effective_settings
from proofline.host.analysis import _parse_single_gpu_spec
from proofline.host.targets import Target, resolve_target

if TYPE_CHECKING:
    from proofline.fleet.system import SystemIR
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput
    from proofline.serving.models import LLMConfig


def _parse_loop_depth_cli(raw: str) -> dict[int, float]:
    s: str = raw.strip()
    if not s:
        raise argparse.ArgumentTypeError("loop-depth-dist cannot be empty")
    if s.startswith("{"):
        try:
            obj: Any = json.loads(s)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(f"invalid JSON for --loop-depth-dist: {exc}") from exc
        if not isinstance(obj, dict) or not obj:
            raise argparse.ArgumentTypeError("--loop-depth-dist JSON must be a non-empty object")
        out_j: dict[int, float] = {}
        for k, v in obj.items():
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                or float(v) < 0.0
            ):
                raise argparse.ArgumentTypeError(f"invalid probability for depth {k!r}: {v!r}")
            try:
                dk: int = int(str(k).strip(), 10)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(f"invalid integer depth key {k!r}") from exc
            if dk < 1:
                raise argparse.ArgumentTypeError(f"loop depth must be >= 1, got {dk}")
            out_j[dk] = float(v)
        return out_j
    out: dict[int, float] = {}
    for seg in s.split(","):
        k, sep, v = seg.partition(":")
        if not sep:
            raise argparse.ArgumentTypeError(f"expected depth:prob entries, got {seg!r}")
        try:
            dk = int(k.strip(), 10)
            pv: float = float(v.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid depth:prob entry {seg!r}") from exc
        if dk < 1 or not math.isfinite(pv) or pv < 0.0:
            raise argparse.ArgumentTypeError(f"invalid depth:prob entry {seg!r}")
        out[dk] = pv
    return out


def _parse_args(argv: list[str]) -> argparse.Namespace:
    from proofline.commands.verbs.constraints import _environment
    from proofline.fleet.cluster_scale import (
        CLUSTER_STORAGE_PRESETS,
        CLUSTER_TOPOLOGY_PRESETS,
    )

    p: CommandParser = CommandParser(
        section="cluster",
        prog="proofline cluster",
        description="1k-10k+ GPU production cluster latency hierarchy, training ETTR, disaggregated serving, and trace reconciliation.",
        allow_abbrev=False,
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="cluster_action", required=True)

    policy: dict[str, Any] = effective_settings("cluster")

    def _add_shared(sp: CommandParser, *, include_storage: bool = True, numbers: bool = False) -> None:
        add_physical_target(sp, default=policy["gpu"], loader=_environment)
        add_ir_input(sp, positional=not numbers)
        if not numbers:
            sp.add_argument(
                "--hourly-usd", type=_parse_cli_nonneg_float,
                help="USD per GPU-hour (detached targets default to unknown price)",
            )
        sp.add_argument(
            "--topology",
            default=None,
            help=f"4-tier fabric preset: {', '.join(sorted(CLUSTER_TOPOLOGY_PRESETS))}",
        )
        if include_storage:
            sp.add_argument(
                "--storage",
                default=None,
                help=f"Storage preset: {', '.join(sorted(CLUSTER_STORAGE_PRESETS))}",
            )
        sp.add_argument(
            "--world-size",
            type=_parse_cli_pos_int,
            setting="world_size",
            help="Cluster GPU count (e.g. 1024, 8192, 16384)",
        )
        sp.add_argument(
            "--html",
            type=_parse_cli_nonempty_str,
            default=None,
            help="Optional output path for self-contained interactive HTML report",
        )
        sp.add_argument("--json", action="store_true", help="Emit strict machine-readable JSON")

    p_num: CommandParser = sub.add_parser(
        "numbers", help="Jeff-Dean-style AI-cluster latency & bandwidth hierarchy", allow_abbrev=False
    )
    _add_shared(p_num, numbers=True)
    p_num.add_argument(
        "--model", type=_parse_cli_nonempty_str, help="Reference LLM preset or config.json for KV & checkpoint sizing"
    )
    p_num.add_argument("--prompt-len", type=_parse_cli_pos_int, setting="prompt_len")
    p_num.add_argument("--kv-dtype", setting="kv_dtype")
    p_num.add_argument("--cross-dc-rtt-ms", type=_parse_cli_pos_float, setting="cross_dc_rtt_ms")

    p_tr: CommandParser = sub.add_parser(
        "train", help="1k-10k+ GPU training step, straggler tail, ETTR & ROI levers", allow_abbrev=False
    )
    _add_shared(p_tr)
    p_tr.add_argument(
        "model", help="LLM preset (e.g. deepseek-v3, llama3-70b), HF config.json, key=val spec or Semantic IR (--from ir)"
    )
    p_tr.add_argument("--dp", type=_parse_cli_pos_int, default=None)
    p_tr.add_argument("--tp", type=_parse_cli_pos_int, setting="tp")
    p_tr.add_argument("--pp", type=_parse_cli_pos_int, setting="pp")
    p_tr.add_argument("--cp", type=_parse_cli_pos_int, setting="cp")
    p_tr.add_argument("--ep", type=_parse_cli_pos_int, setting="ep")
    p_tr.add_argument(
        "--zero-stage", type=lambda v: _parse_cli_int_bounds(v, min_val=0, max_val=3), setting="zero_stage"
    )
    p_tr.add_argument("--seq-len", type=_parse_cli_pos_int, setting="seq_len")
    p_tr.add_argument("--global-batch-seqs", type=_parse_cli_pos_int, setting="global_batch_seqs")
    p_tr.add_argument("--micro-batch-seqs", type=_parse_cli_pos_int, setting="micro_batch_seqs")
    p_tr.add_argument("--quant", setting="quant")
    p_tr.add_argument(
        "--schedule", choices=("1f1b", "interleaved_1f1b", "zero_bubble", "dualpipe"), setting="schedule"
    )
    p_tr.add_argument("--vpp-chunks", type=_parse_cli_pos_int, setting="vpp_chunks")
    p_tr.add_argument("--deepep", action=argparse.BooleanOptionalAction, default=None, help="Enable DeepEP async dispatch/combine overlap")
    p_tr.add_argument("--sp", action=argparse.BooleanOptionalAction, default=None, help="Sequence parallelism")
    p_tr.add_argument(
        "--act-ckpt",
        type=_parse_cli_nonempty_str,
        setting="act_ckpt",
        help="Checkpoint policy in catalogs.fleet.training.activation",
    )
    p_tr.add_argument("--moe-skew", type=_parse_cli_ge1_float, setting="moe_skew")
    p_tr.add_argument("--z3", action="store_true", help="Run Z3 SMT feasibility / UNSAT conflict-core check")
    p_tr.add_argument(
        "--min-goodput-mfu",
        type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=100.0),
        setting="min_goodput_mfu",
    )
    p_tr.add_argument(
        "--min-ettr", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=1.0), setting="min_ettr"
    )

    p_rec: CommandParser = sub.add_parser(
        "recommend-train",
        help="Search 6D cluster training layouts for peak wall-clock goodput",
        allow_abbrev=False,
    )
    _add_shared(p_rec)
    p_rec.add_argument("model", help="LLM preset, HF config.json or Semantic IR (--from ir)")
    p_rec.add_argument("--seq-len", type=_parse_cli_pos_int, setting="seq_len")
    p_rec.add_argument("--global-batch-seqs", type=_parse_cli_pos_int, setting="global_batch_seqs")
    p_rec.add_argument("--quant", setting="quant")
    p_rec.add_argument(
        "--top-k", type=lambda v: _parse_cli_int_bounds(v, min_val=1, max_val=20), setting="top_k"
    )

    for sp in (p_tr, p_rec):
        sp.add_argument(
            "--ckpt-mode",
            choices=("async_local_nvme", "async_parallel_fs", "sync_parallel_fs", "sync_object_store"),
            default=None,
        )
        sp.add_argument(
            "--gpu-afr", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=20.0), default=None
        )
        sp.add_argument("--restart-min", type=_parse_cli_nonneg_float, default=None)
        sp.add_argument(
            "--jitter-cv", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=1.0), default=None
        )
        sp.add_argument("--ckpt-interval-min", type=_parse_cli_pos_float, default=None)

    p_srv: CommandParser = sub.add_parser(
        "serve",
        help="64-10k+ GPU production serving (PD disagg, KV fabric, P99 queuing, adaptive depth)",
        allow_abbrev=False,
    )
    _add_shared(p_srv, include_storage=False)
    p_srv.add_argument("model", help="LLM preset, HF config.json or Semantic IR (--from ir)")
    p_srv.add_argument("--quant", setting="serve_quant")
    p_srv.add_argument("--mode", choices=("auto", "colocated", "pd_disaggregated"), setting="mode")
    p_srv.add_argument("--prefill-tp", type=_parse_cli_pos_int, default=None)
    p_srv.add_argument("--prefill-ep", type=_parse_cli_pos_int, setting="prefill_ep")
    p_srv.add_argument("--decode-tp", type=_parse_cli_pos_int, default=None)
    p_srv.add_argument("--decode-ep", type=_parse_cli_pos_int, default=None)
    p_srv.add_argument("--prompt-len", type=_parse_cli_pos_int, setting="prompt_len")
    p_srv.add_argument(
        "--prompt-cv",
        type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=5.0),
        setting="prompt_cv",
    )
    p_srv.add_argument("--gen-len", type=_parse_cli_pos_int, setting="gen_len")
    p_srv.add_argument(
        "--gen-cv", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=5.0), setting="gen_cv"
    )
    p_srv.add_argument("--request-mix", type=json.loads, metavar="JSON",
                       help="Array of {prompt_len, gen_len, weight} request buckets")
    p_srv.add_argument("--arrival-qps", type=_parse_cli_pos_float, default=None)
    p_srv.add_argument("--ttft-p99-slo-ms", type=_parse_cli_pos_float, setting="ttft_p99_slo_ms")
    p_srv.add_argument("--tpot-p99-slo-ms", type=_parse_cli_pos_float, setting="tpot_p99_slo_ms")
    p_srv.add_argument(
        "--prefix-hit",
        type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=0.99),
        setting="prefix_hit",
    )
    p_srv.add_argument("--prefix-router", choices=("kv_aware_hash", "round_robin"), setting="prefix_router")
    p_srv.add_argument(
        "--kv-path",
        choices=("auto", "scale_up_nvlink", "leaf_rdma_nixl", "spine_rdma_nixl"),
        setting="kv_path",
    )
    p_srv.add_argument("--layerwise-kv", action=argparse.BooleanOptionalAction, default=None)
    p_srv.add_argument("--chunked-prefill", action=argparse.BooleanOptionalAction, default=None)
    p_srv.add_argument("--moe-skew", type=_parse_cli_ge1_float, setting="moe_skew")
    p_srv.add_argument(
        "--jitter-cv", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=1.0), default=None
    )
    p_srv.add_argument(
        "--loop-depth-dist",
        type=_parse_loop_depth_cli,
        default=None,
        help="Adaptive-depth dist e.g. '1:0.7,4:0.2,8:0.08,16:0.02'",
    )
    p_srv.add_argument(
        "--depth-mode", choices=("compare", "synchronous", "continuous_depth"), setting="depth_mode"
    )

    p_ev: CommandParser = sub.add_parser(
        "reconcile",
        help="Reconcile cluster model against NCCL trace, Flight Recorder, training/serving logs",
        allow_abbrev=False,
    )
    p_ev.add_argument(
        "--prediction",
        type=_parse_cli_nonempty_str,
        default=None,
        help="Optional saved Proofline cluster JSON report path",
    )
    p_ev.add_argument(
        "--nccl-trace",
        type=_parse_cli_nonempty_str,
        default=None,
        help="Kineto / NCCL Chrome trace JSON path",
    )
    p_ev.add_argument(
        "--flight-recorder",
        type=_parse_cli_nonempty_str,
        default=None,
        help="PyTorch Flight Recorder JSON dump path",
    )
    p_ev.add_argument(
        "--training-log",
        type=_parse_cli_nonempty_str,
        default=None,
        help="Training step/ETTR JSON/JSONL/CSV log path",
    )
    p_ev.add_argument(
        "--serving-log",
        type=_parse_cli_nonempty_str,
        default=None,
        help="Serving TTFT/TPOT JSON/JSONL/CSV log path",
    )
    p_ev.add_argument(
        "--tolerance-pct",
        type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=200.0, exclusive_min=True),
        setting="tolerance_pct",
    )
    p_ev.add_argument("--html", type=_parse_cli_nonempty_str, default=None, help="Optional HTML output path")
    p_ev.add_argument("--json", action="store_true")

    args: argparse.Namespace = p.parse_args(argv)
    if args.cluster_action == "numbers":
        if args.ir is not None and args.model is not None:
            p.error("Supply either --ir or --model for cluster numbers")
        if args.ir is None and args.model is None:
            args.model = policy["model"]
    return args


def _solve_cluster(a: argparse.Namespace) -> dict[str, Any]:
    from proofline.fleet.cluster_scale import (
        analyze_cluster_inference,
        cluster_latency_numbers,
        cluster_query,
        prove_cluster_training_z3,
        reconcile_cluster_evidence,
    )
    from proofline.serving.models import resolve_llm_config

    if a.cluster_action == "reconcile":
        pred_obj: dict[str, Any] | None = None
        if a.prediction:
            if not os.path.isfile(a.prediction):
                raise ValueError(f"--prediction file not found: {a.prediction!r}")
            try:
                with open(a.prediction, "r", encoding="utf-8") as fh:
                    pred_obj = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"failed to load --prediction JSON {a.prediction!r}: {exc}") from exc
            if not isinstance(pred_obj, dict):
                raise ValueError("--prediction JSON root must be an object")
        return reconcile_cluster_evidence(
            pred_obj,
            nccl_trace=a.nccl_trace,
            flight_recorder=a.flight_recorder,
            training_log=a.training_log,
            serving_log=a.serving_log,
            tolerance_pct=a.tolerance_pct,
        )

    semantic: SemanticInput | None = ir_input(a) if a.cluster_action == "numbers" else ir_input(a, a.model)
    cfg: SemanticInput | LLMConfig
    if semantic is not None:
        cfg = semantic
    else:
        target: Target = resolve_target(a.model, None)
        cfg = resolve_llm_config(target.spec)
    gpu: GPU | ConstraintIR | SystemIR = (
        a.constraints if a.constraints is not None
        else _parse_single_gpu_spec(a.gpu, command=f"cluster {a.cluster_action}")
    )
    if a.cluster_action == "numbers":
        return cluster_latency_numbers(
            gpu,
            topology=a.topology,
            storage=a.storage,
            world_size=a.world_size,
            llm_config=cfg,
            prompt_len=a.prompt_len,
            kv_dtype=a.kv_dtype,
            cross_dc_rtt_ms=a.cross_dc_rtt_ms,
        )
    if a.cluster_action in ("train", "recommend-train"):
        overrides: dict[str, Any] = {
            "gpu_afr": a.gpu_afr,
            "restart_recovery_min": a.restart_min,
            "checkpoint_mode": a.ckpt_mode,
            "checkpoint_interval_min": a.ckpt_interval_min,
            "rank_jitter_cv": a.jitter_cv,
        }
        policy: dict[str, Any] = {k: v for k, v in overrides.items() if v is not None}
    if a.cluster_action == "train":
        rep: dict[str, Any] = cluster_query(
            "train",
            cfg,
            gpu,
            hourly_usd=a.hourly_usd,
            world_size=a.world_size,
            dp=a.dp,
            tp=a.tp,
            pp=a.pp,
            cp=a.cp,
            ep=a.ep,
            zero_stage=a.zero_stage,
            seq_len=a.seq_len,
            global_batch_seqs=a.global_batch_seqs,
            micro_batch_seqs=a.micro_batch_seqs,
            quant=a.quant,
            topology=a.topology,
            storage=a.storage,
            **policy,
            pipeline_schedule=a.schedule,
            vpp_chunks=a.vpp_chunks,
            deepep_overlap=a.deepep,
            sequence_parallel=a.sp,
            activation_checkpointing=a.act_ckpt,
            moe_skew_factor=a.moe_skew,
        )
        if a.z3:
            rep["z3"] = prove_cluster_training_z3(
                rep, min_goodput_mfu_pct=a.min_goodput_mfu, min_ettr=a.min_ettr
            )
        return rep
    if a.cluster_action == "recommend-train":
        return cluster_query(
            "recommend_train",
            cfg,
            gpu,
            hourly_usd=a.hourly_usd,
            world_size=a.world_size,
            seq_len=a.seq_len,
            global_batch_seqs=a.global_batch_seqs,
            quant=a.quant,
            topology=a.topology,
            storage=a.storage,
            top_k=a.top_k,
            **policy,
        )
    if a.cluster_action == "serve":
        return analyze_cluster_inference(
            cfg,
            gpu,
            hourly_usd=a.hourly_usd,
            world_size=a.world_size,
            topology=a.topology,
            quant=a.quant,
            mode=a.mode,
            prefill_tp=a.prefill_tp,
            prefill_ep=a.prefill_ep,
            decode_tp=a.decode_tp,
            decode_ep=a.decode_ep,
            prompt_len_mean=a.prompt_len,
            prompt_len_cv=a.prompt_cv,
            gen_len_mean=a.gen_len,
            gen_len_cv=a.gen_cv,
            arrival_qps=a.arrival_qps,
            request_mix=a.request_mix,
            ttft_p99_slo_ms=a.ttft_p99_slo_ms,
            tpot_p99_slo_ms=a.tpot_p99_slo_ms,
            base_prefix_hit_rate=a.prefix_hit,
            prefix_router=a.prefix_router,
            kv_transfer_path=a.kv_path,
            layerwise_kv_transfer=a.layerwise_kv,
            chunked_prefill=a.chunked_prefill,
            moe_skew_factor=a.moe_skew,
            rank_jitter_cv=a.jitter_cv,
            loop_depth_dist=a.loop_depth_dist,
            depth_batching_mode=a.depth_mode,
        )
    raise ValueError(f"Unknown cluster action: {a.cluster_action!r}")


def _cmd_cluster(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    rep: dict[str, Any] = _solve_cluster(a)
    if a.html:
        from proofline.presentation.reporting import render_cluster_html_report

        render_cluster_html_report(rep, out_path=a.html)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        from proofline.fleet.cluster_scale import format_cluster_report

        print(format_cluster_report(rep))
