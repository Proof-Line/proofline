"""Compare like-for-like checks; a partial trace cannot pass a regression gate."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from proofline.commands.options import (
    CommandParser,
    _saved_target,
    add_ir_input,
    ir_input,
)
from proofline.config import effective_settings
from proofline.host.analysis import (
    CheckRequest,
    Comparison,
    _suppress_faketensor_logs,
    diff,
)

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput


def _side(
    args: argparse.Namespace, suffix: str, default_input: str | None
) -> tuple[SemanticInput | str, str | None]:
    target: str = getattr(args, f"target_{suffix}")
    values: dict[str, Any] = {}
    for key in ("frontend", "entry", "inputs", "members", "bindings"):
        own: Any = getattr(args, f"{key}_{suffix}")
        values[key] = own if own is not None else getattr(args, key)
    live_input: str | None = None
    if values["frontend"] == "original":
        live_input = values["inputs"][-1] if values["inputs"] else default_input
        values["inputs"] = None
    return ir_input(argparse.Namespace(**values), target) or target, live_input


def _cmd_diff(argv: list[str]) -> None:
    from proofline.presentation.reporting import (
        format_diff_markdown,
        render_html_report,
    )

    p = CommandParser(
        section="diff",
        prog="proofline diff",
        description="Compare two models or GPUs and optionally fail CI on latency regressions.",
    )
    p.add_target("target_a", help="Baseline target or @recipe")
    p.add_target("target_b", help="Candidate target or @recipe")
    policy: dict[str, Any] = effective_settings("diff")
    add_ir_input(p)
    for side in ("a", "b"):
        p.add_argument(f"--from-{side}", dest=f"frontend_{side}", choices=("original", "ir"))
        p.add_argument(f"--entry-{side}")
        for flag, key in (("input", "inputs"), ("member", "members"), ("bind", "bindings")):
            p.add_argument(f"--{flag}-{side}", action="append", dest=f"{key}_{side}")
    physical_a = p.add_mutually_exclusive_group()
    physical_a.add_argument("--gpu", "--gpu-a", default=policy["gpu"])
    physical_a.add_argument("--constraints", "--constraints-a", type=_saved_target, metavar="FILE")
    physical_b = p.add_mutually_exclusive_group()
    physical_b.add_argument("--gpu-b", help="Optional second GPU to compare hardware A vs B")
    physical_b.add_argument("--constraints-b", type=_saved_target, metavar="FILE")
    p.add_argument(
        "--as-decoder",
        action="store_true",
        help="Use generation metrics for linked source decoders, including any cached prefix",
    )
    p.add_argument(
        "--counterfactual",
        action="store_true",
        help="Attribute the delta to model, hardware and interaction using all four pairings",
    )
    p.add_argument("--dtype", setting="dtype")
    p.add_argument("--prompt-len", type=int, setting="prompt_len", help="New prompt tokens T")
    p.add_argument(
        "--context-len",
        type=int,
        help="Full context S (default T); a decoder reuses S - T cached tokens before generation",
    )
    p.add_argument(
        "--gen-len", type=int, setting="gen_len", help="Output tokens; 0 compares prefill only"
    )
    p.add_argument("--batch-size", type=int, setting="batch_size")
    p.add_argument("--quant", setting="quant")
    p.add_argument("--kv-dtype", help="Decoder or GGML KV cache format")
    p.add_argument("--lm-head-dtype", help="Decoder output projection weight format")
    p.add_argument("--embed-dtype", help="Decoder input embedding weight format")
    p.add_argument("--fail-on-regression", type=float, setting="fail_on_regression", metavar="PCT")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--online", action="store_true")
    p.add_argument("--html", default=None)
    p.add_argument("--json", action="store_true")
    a: argparse.Namespace = p.parse_args(argv)

    target_a, inputs_a = _side(a, "a", policy["input"])
    target_b, inputs_b = _side(a, "b", policy["input"])
    second = a.constraints_b or a.gpu_b or (None if a.constraints else policy.get("gpu_b"))
    baseline: CheckRequest = CheckRequest(
        target=target_a,
        gpu=a.constraints or a.gpu,
        input_spec=inputs_a,
        as_decoder=a.as_decoder,
        dtype=a.dtype,
        prompt_len=a.prompt_len,
        context_len=a.context_len,
        gen_len=a.gen_len,
        batch_size=a.batch_size,
        quant=a.quant,
        kv_dtype=a.kv_dtype,
        lm_head_dtype=a.lm_head_dtype,
        embed_dtype=a.embed_dtype,
        online=a.online,
    )
    candidate: CheckRequest = replace(
        baseline, target=target_b, gpu=second or baseline.gpu, input_spec=inputs_b
    )
    with (
        contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext(),
        _suppress_faketensor_logs(),
    ):
        result: Comparison = diff(
            baseline,
            candidate,
            max_regression_pct=a.fail_on_regression,
            include_gpu=bool(second)
            or not isinstance(target_a, str)
            or not isinstance(target_b, str),
            counterfactual=a.counterfactual,
        )
        d = result.report
        la, lb = d["label_a"], d["label_b"]
        if a.html:
            render_html_report(
                {**result.candidate.payload(stages=True), **d},
                out_path=a.html,
                title=f"Proofline Diff — {la} vs {lb}",
                peak_tflops=result.candidate.peak_tflops(candidate),
                bw_gbs=result.candidate.gpu.BW / 1e9,
            )

    if a.json:
        print(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False))
    elif a.markdown:
        print(format_diff_markdown(d), end="")
    else:
        print(f"[Diff] {la} vs {lb} | gate={'PASS' if d['gate_passed'] else 'FAIL'}")
        if not d["gate_passed"]:
            print(f"  Status: {d['gate_status']}")
        print(f"{'Metric':24} {'Baseline':>12} {'Candidate':>12} {'Delta':>10}")
        print("-" * 62)
        for r in d["metrics"]:
            dp_txt = f"{r['delta_pct']:+9.2f}%" if r.get("delta_pct") is not None else "   n/a(0b)"
            label: str = f"{r['metric']} ({r['unit']})"
            print(f"{label:24} {r['baseline']:12.3g} {r['candidate']:12.3g} {dp_txt:>10}")
        for note in d["runtime_caveats"]:
            print(f"  Note: {note}")

    if not d["gate_passed"]:
        raise SystemExit(1)
