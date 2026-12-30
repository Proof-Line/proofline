"""Serving and device comparisons, backed by the common fitting orchestration."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.commands.options import (
    CommandParser,
    add_physical_target,
    add_semantic_bindings,
)
from proofline.config import effective_settings
from proofline.config.domains import validate_option
from proofline.host.serving import FitRequest, ServingPlan, fit
from proofline.presentation._numbers import _fmt_num

if TYPE_CHECKING:
    from proofline.serving.ir import FitTarget


def _comparison(spec: str) -> FitTarget:
    from proofline.hardware.constraints import load_constraints
    from proofline.serving.ir import FitTarget

    # Permit literal '=' and leading digits in paths; an existing file wins.
    path: str = spec
    price: float | None = None
    count: int = 1
    try:
        if "=" in path and not Path(path).is_file():
            path, raw_price = path.rsplit("=", 1)
            price = float(raw_price)
        prefix: re.Match[str] | None = re.match(r"(\d+)[xX]", path)
        if prefix and not Path(path).is_file():
            count = int(prefix[1])
            path = path[prefix.end() :]
        return FitTarget(load_constraints(path), count, price)
    except (OSError, ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(f"{spec}: {exc}") from exc


def _cmd_fit(argv: list[str]) -> None:
    p = CommandParser(
        section="fit",
        prog="proofline fit",
        description="Size a decoder or tensor graph against GPU memory, latency goals and rental prices.",
        epilog=(
            "Example: proofline fit --from ir model.json --constraints gpu.json "
            "--num-gpus 2 --hourly-usd 2.8. For tensor programs, leave B (batch), T (new tokens), "
            "S (context length) symbolic and use --gen-len 0 for one forward pass."
        ),
    )
    p.add_target(
        "target",
        help="LLM preset, @recipe, HF config.json/dir, repo ID (with --online), key=val spec or saved IR (--from ir)",
    )
    p.add_argument(
        "--from",
        dest="frontend",
        choices=("llm", "ir"),
        default="llm",
        help="Use ir for a Semantic IR document saved by proofline source compile",
    )
    add_semantic_bindings(p)
    p.add_argument(
        "--model-ref", help="Model path or repository used in launch commands"
    )
    add_physical_target(p, default=effective_settings("fit")["gpu"])
    p.add_argument(
        "--num-gpus",
        type=int,
        help="Fleet size for the primary device (also accepts Nx in --gpu)",
    )
    p.add_argument(
        "--hourly-usd",
        type=float,
        help="USD per GPU-hour; detached device prices default to unknown",
    )
    p.add_argument(
        "--compare-gpus",
        help="Comma-separated [Nx]DEVICE[=USD] specs, e.g. 2xb300=9.75,4xb200",
    )
    p.add_argument(
        "--compare-constraints",
        action="append",
        type=_comparison,
        metavar="[Nx]FILE[=USD]",
        help="Rank another Constraint IR fleet at USD per GPU-hour (repeatable)",
    )
    p.add_argument("--prompt-len", type=int, setting="prompt_len")
    p.add_argument(
        "--gen-len",
        type=int,
        setting="gen_len",
        help="Output tokens; 0 ranks prefill by input tokens and TTFT",
    )
    p.add_argument("--quant", setting="quant")
    p.add_argument(
        "--kv-dtype",
        default=None,
        help="Explicit KV cache dtype override (e.g. fp16, bf16, fp8, int8)",
    )
    p.add_argument(
        "--lm-head-dtype",
        default=None,
        help="Explicit lm_head weight dtype override (e.g. fp16, bf16, fp32)",
    )
    p.add_argument(
        "--embed-dtype",
        default=None,
        help="Explicit embed_tokens weight dtype override (e.g. fp16, bf16, fp32)",
    )
    p.add_argument(
        "--sweep",
        setting="sweep",
        help="Named catalogs.quantization_sweeps search domain",
    )
    p.add_argument("--ttft-slo-ms", type=float, setting="ttft_slo_ms")
    p.add_argument("--tpot-slo-ms", type=float, setting="tpot_slo_ms")
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Optional cap on concurrent requests across the fleet for bounded-concurrency $/1M rankings",
    )
    prefix: argparse._MutuallyExclusiveGroup = p.add_mutually_exclusive_group()
    prefix.add_argument(
        "--prefix-hit", type=float, help="Expected prefix/Radix cache hit rate"
    )
    prefix.add_argument(
        "--context-len",
        type=int,
        help="Full context S. With this option --prompt-len denotes T new tokens.",
    )
    p.add_argument("--host-ram-gb", type=float, setting="host_ram_gb")
    p.add_argument("--host-bw-gbs", type=float, setting="host_bw_gbs")
    p.add_argument("--online", action="store_true")
    p.add_argument("--html", default=None)
    p.add_argument("--json", action="store_true")
    a: argparse.Namespace = p.parse_args(argv)
    validate_option("fit", "prefix_hit", a.prefix_hit)

    if a.frontend == "ir" and a.online:
        p.error("--online applies to --from llm")
    specs: list[str | FitTarget] | None = None
    if a.compare_gpus or a.compare_constraints:
        specs = [s.strip() for s in (a.compare_gpus or "").split(",") if s.strip()]
        specs.extend(a.compare_constraints or ())
    request: FitRequest = FitRequest(
        target=Path(a.target) if a.frontend == "ir" else a.target,
        gpu=a.constraints or a.gpu,
        num_gpus=a.num_gpus,
        hourly_usd=a.hourly_usd,
        entry=a.entry,
        inputs=a.inputs,
        members=a.members,
        bindings=a.bindings,
        model_ref=a.model_ref,
        prompt_len=a.prompt_len,
        context_len=a.context_len,
        gen_len=a.gen_len,
        quant=a.quant,
        sweep=a.sweep,
        ttft_slo_ms=a.ttft_slo_ms,
        tpot_slo_ms=a.tpot_slo_ms,
        prefix_cache_hit_rate=a.prefix_hit,
        compare_gpus=specs,
        online=a.online,
        host_ram_gb=a.host_ram_gb,
        host_bw_gbs=a.host_bw_gbs,
        kv_dtype=a.kv_dtype,
        lm_head_dtype=a.lm_head_dtype,
        embed_dtype=a.embed_dtype,
        max_concurrency=a.max_concurrency,
    )
    try:
        result: ServingPlan = fit(request)
    except (
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        IndexError,
        OverflowError,
    ) as exc:
        p.error(str(exc))
    gpu, n_gpu, slo = result.gpu, result.count, result.slo
    launch, offload, econ = result.launch, result.offload, result.economics
    bundle = result.cli_payload()
    if a.html:
        from proofline.presentation.reporting import render_html_report

        render_html_report(
            bundle,
            out_path=a.html,
            title=f"Proofline Fit — {slo['model']} on {n_gpu}x{gpu.name}",
            peak_tflops=result.peak_tflops,
            bw_gbs=result.bw_gbs,
        )

    if a.json:
        print(
            json.dumps(
                bundle, indent=2, ensure_ascii=False, default=str, allow_nan=False
            )
        )
        return

    prefill_only: bool = slo["gen_len"] == 0
    rate: str = "best_input_tok_per_s" if prefill_only else "best_output_tok_per_s"
    cost: str = (
        "best_usd_per_1m_input_tokens"
        if prefill_only
        else "best_usd_per_1m_output_tokens"
    )
    unit: str = "input" if prefill_only else "out"
    target: str = f"TTFT<={a.ttft_slo_ms:g}ms"
    if not prefill_only:
        target += f", TPOT<={a.tpot_slo_ms:g}ms"
    print(
        f"[Fit] {slo['model']} on {n_gpu}x{gpu.name} ({slo['quant_label']}, "
        f"L0={slo.get('context_len', a.prompt_len)}, gen={a.gen_len}, SLO: {target})"
    )
    tensor: bool = slo.get("semantic_kind") == "tensor"
    footprint: str = (
        f"Peak activations/request={_fmt_num(slo['activation_peak_per_request_MiB'])} MiB"
        if tensor
        else f"KV/seq={_fmt_num(slo['kv_per_seq_MiB'])} MiB"
    )
    print(
        f"  VRAM weights={_fmt_num(slo['vram_weights_GiB'])} GiB | {footprint} | "
        f"TP={slo['tp_degree']} DP={slo['dp_replicas']} | fits={slo['fits_vram']} | mode={slo['recommended_mode']}"
    )
    if slo.get("throughput_status") == "no_device_work":
        print("  Metadata-only graph: no device work to time.")
    elif slo["meets_slo"]:
        split: bool = slo["recommended_mode"] == "pd_disaggregated"
        point: dict[str, Any] = (
            slo["pd_disaggregated_best"] if split else slo["colocated_best"]
        )
        batch: int = (
            point["decode_batch_per_replica"] if split else point["batch_per_replica"]
        )
        latency: str = (
            f"Prefill={_fmt_num(slo['best_prefill_ms'], '.3f')} ms"
            if prefill_only
            else f"TTFT={_fmt_num(point['TTFT_ms'])} ms | TPOT={_fmt_num(point['TPOT_ms'], '.3f')} ms"
        )
        print(f"  {'Decode batch' if split else 'Batch'}/replica={batch} | {latency}")
        if tensor:
            print(
                f"  Graph throughput={_fmt_num(slo['best_requests_per_s'], '.1f')} requests/s"
            )
        charge: str = (
            f"${_fmt_num(slo[cost], '.4f')}/1M {unit} tok (fleet ${_fmt_num(slo['fleet_hourly_usd'])}/hr)"
            if slo["fleet_hourly_usd"]
            else "unknown (supply --hourly-usd)"
        )
        print(f"  Goodput={slo[rate]:.1f} {unit} tok/s | Cost={charge}")
    if not prefill_only and slo.get("pd_disaggregated_best"):
        pd = slo["pd_disaggregated_best"]
        pd_price: str = (
            f"${_fmt_num(pd['usd_per_1m_output_tokens'], '.4f')}/1M out tok"
            if slo["fleet_hourly_usd"]
            else "unknown price"
        )
        print(
            f"  PD Split: {pd['prefill_gpus']}P + {pd['decode_gpus']}D -> "
            f"{pd['output_tok_per_s']:.1f} out tok/s ({pd_price})"
        )
    if offload is not None:
        memory: str = (
            f"  MoE Offload: pinned={offload['pinned_backbone_and_kv_GiB']:.1f} GiB | "
            f"experts={offload['routed_expert_pool_GiB']:.1f} GiB"
        )
        if prefill_only:
            print(
                f"{memory} | host required={offload['host_ram_required_GiB']:.1f} GiB | fits={offload['fits_tiered_vram_plus_host']}"
            )
        else:
            print(
                f"{memory} | DDR5 ceiling={offload['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s"
            )
    if econ is not None:
        print("\n[Serving Economics Ranking]")
        line: str = "%-20s %4s %6s %16s %12s %12s"
        print(
            line
            % (
                "Device",
                "GPUs",
                "SLO?",
                "Mode",
                f"{unit.title()}(tok/s)",
                f"$/1M {unit}",
            )
        )
        print("-" * 75)
        for row in econ:
            print(
                line
                % (
                    row["device"][:20],
                    row["num_gpus"],
                    "yes" if row["meets_slo"] else "NO",
                    row["recommended_mode"],
                    f"{row[rate]:.1f}" if row["meets_slo"] else "—",
                    _fmt_num(row[cost], ".4f")
                    if row["meets_slo"] and row["fleet_hourly_usd"]
                    else "—",
                )
            )
    if launch:
        print(
            "\n[Ready-to-Run Commands]"
            if slo["meets_slo"]
            else "\n[Launch templates — SLO unmet]"
        )
        print(f"  vLLM     : {launch['vllm']}")
        print(f"  SGLang   : {launch['sglang']}")
        print(f"  llama.cpp: {launch['llama_cpp']}")

        for backend, command in launch.get("commands", {}).items():
            if backend not in ("vllm", "sglang", "llama_cpp"):
                print(f"  {backend:<9}: {command}")
    elif tensor:
        print(
            "  Graph invocation estimate; backend launch commands require a decoder model."
        )
    else:
        print(
            "  Supply --model-ref with the deployable model path to render launch commands."
        )
    if a.html:
        print(f"\n[HTML] wrote interactive report to {a.html}")
