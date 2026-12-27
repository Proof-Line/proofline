"""The check command: syntax and rendering; computation is transport-neutral."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys

from proofline.commands.options import (
    CommandParser,
    add_ir_input,
    add_physical_target,
    ir_input,
)
from proofline.commands.summaries import _print_llm_summary
from proofline.config import effective_settings
from proofline.graph.trace import report_error
from proofline.host.analysis import (
    CheckRequest,
    CheckResult,
    _suppress_faketensor_logs,
    check,
)


def _cmd_check(argv: list[str]) -> None:
    p = CommandParser(
        section="check", prog="proofline check", description="One-shot zero-GPU bottleneck check."
    )
    p.add_target(
        "target",
        help="@recipe, PyTorch spec ('file.py:Model'), HF config.json/repo, LLM preset, .gguf, or .onnx",
    )
    policy = effective_settings("check")
    add_ir_input(p)
    add_physical_target(p, default=policy["gpu"])
    p.add_argument(
        "--as-decoder",
        action="store_true",
        help="Use generation metrics for a linked source decoder, including any cached prefix",
    )
    p.add_argument("--stages", action="store_true", help="Include individual graph stages in JSON")
    p.add_argument("--dtype", setting="dtype")
    p.add_argument("--prompt-len", type=int, setting="prompt_len", help="New prompt tokens T")
    p.add_argument(
        "--context-len",
        type=int,
        help="Full context S (default T); a decoder reuses S - T cached tokens before generation",
    )
    p.add_argument(
        "--gen-len", type=int, setting="gen_len", help="Output tokens; 0 models prefill only"
    )
    p.add_argument("--batch-size", type=int, setting="batch_size")
    p.add_argument("--quant", setting="quant")
    p.add_argument("--kv-dtype", help="Decoder or GGML KV cache format")
    p.add_argument("--lm-head-dtype", help="Decoder output projection weight format")
    p.add_argument("--embed-dtype", help="Decoder input embedding weight format")
    p.add_argument("--advise", action="store_true", help="include ranked optimization waterfall")
    p.add_argument(
        "--backward",
        action="store_true",
        help="include backward-pass and rematerialization advice with --advise",
    )
    p.add_argument("--formal-z3", action="store_true", help="verify lower bound with Z3 SMT")
    p.add_argument(
        "--online", action="store_true", help="allow fetching config.json from HuggingFace Hub"
    )
    p.add_argument("--html", default=None, help="write standalone interactive HTML report to path")
    p.add_argument("--json", action="store_true")
    a: argparse.Namespace = p.parse_args(argv)

    live_input: str | None = None
    if a.frontend == "original":
        live_input = a.inputs[-1] if a.inputs else policy["input"]
        a.inputs = None
    request: CheckRequest = CheckRequest(
        target=ir_input(a, a.target) or a.target,
        gpu=a.constraints or a.gpu,
        dtype=a.dtype,
        input_spec=live_input,
        as_decoder=a.as_decoder,
        prompt_len=a.prompt_len,
        context_len=a.context_len,
        gen_len=a.gen_len,
        batch_size=a.batch_size,
        quant=a.quant,
        kv_dtype=a.kv_dtype,
        lm_head_dtype=a.lm_head_dtype,
        embed_dtype=a.embed_dtype,
        online=a.online,
        formal_z3=a.formal_z3,
        advise=a.advise,
        backward=a.backward,
    )
    with (
        contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext(),
        _suppress_faketensor_logs(),
    ):
        result: CheckResult = check(request)
        if a.html:
            from proofline.presentation.reporting import render_html_report

            render_html_report(
                result.payload(stages=True),
                out_path=a.html,
                peak_tflops=result.peak_tflops(request),
                bw_gbs=result.gpu.BW / 1e9,
            )
    error: str | None = report_error(result.report)
    if a.json:
        print(
            json.dumps(
                result.payload(stages=a.stages),
                indent=2,
                ensure_ascii=False,
                default=str,
                allow_nan=False,
            )
        )
    if error is not None:
        print(f"error: incomplete trace for {a.target}: {error}", file=sys.stderr)
        raise SystemExit(1)
    if not a.json:
        _print_check(a, result)


def _print_check(a: argparse.Namespace, result: CheckResult) -> None:
    kind, gpu, rep = result.kind, result.gpu, result.report
    advice_rep, z3_rep = result.advice, result.certificate
    if kind in ("llm", "gguf"):
        _print_llm_summary(rep)
    elif kind == "onnx":
        print(
            f"[ONNX] {rep['model']} on {rep['device']} ({rep['dtype']}): "
            f"nodes={rep['n_compute_nodes']} (+{rep['n_view_nodes']} views) | params={rep['total_params'] / 1e6:.2f}M"
        )
        print(
            f"  W={rep['W_GFLOP']:.3f} GF | Q_min={rep['Q_min_MB']:.2f} MB | "
            f"T_abs={rep['T_abs_floor_us']:.2f} us | T_uArch={rep['T_microarch_us']:.2f} us | "
            f"WaveEff={rep['wave_efficiency'] * 100:.1f}% | wall={rep['dominant_wall']}"
        )
    else:
        label: str = rep["model"] if kind == "tensor" else a.target
        print(
            f"[Check] {label} on {gpu.name} ({a.dtype}): "
            f"T_fwd={rep['T_stage_fwd_us']:.2f} us | T_trn={rep['T_stage_train_us']:.2f} us | "
            f"T_abs={rep['T_abs_floor_fwd_us']:.2f} us | T_eag={rep['T_eager_us']:.2f} us | "
            f"binding={rep['binding']}"
        )
        print(
            f"  W={rep['W_GFLOP']:.3f} GF | Q_fused={rep['Q_fused_MB']:.2f} MB | "
            f"AI={rep['arithmetic_intensity']:.1f} FLOP/B | stages={rep['n_stages']}"
        )
    for note in rep.get("runtime_caveats", []):
        print(f"  Note: {note}")
    if "graph_scope" in rep:
        print(f"  Graph: prompt forward ({rep['graph_scope']['dtype']})")
    if advice_rep is not None:
        from proofline.compiler.advisor import print_graph_advice

        print_graph_advice(advice_rep)
    if z3_rep is not None:
        print(
            f"[Z3] proven={z3_rep['proven']} T_abs={z3_rep['T_abs_floor_us']:.2f} us core={z3_rep['unsat_core']}"
        )
    if a.html:
        print(f"[HTML] wrote interactive report to {a.html}")
