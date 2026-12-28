"""Proofline bench command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import Any

from proofline.commands.options import CommandParser
from proofline.commands.runtime import add_pair, cli_pair, run_pair


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="bench",
        prog="proofline bench",
        description="Optional paired idle-GPU (or CPU) benchmark with L2 flush, interleaved A/B-B/A 95% CI, and FP32 numerical parity gate.",
    )
    p.add_argument(
        "baseline", help="Baseline PyTorch model/callable spec ('file.py:Class(k=v)')"
    )
    p.add_argument(
        "candidate", help="Candidate PyTorch model/callable spec ('file.py:Class(k=v)')"
    )
    add_pair(p)
    p.add_argument("--dtype", setting="dtype")
    p.add_argument("--backend", choices=("cuda", "cpu", "mps"), default=None)
    p.add_argument("--warmup", type=int, setting="warmup")
    p.add_argument("--iters", type=int, setting="iters")
    p.add_argument("--no-flush-l2", action="store_true")
    p.add_argument("--flush-l2-mb", type=float, default=None)
    p.add_argument("--allow-shared-gpu", action="store_true")
    p.add_argument(
        "--no-parity",
        action="store_true",
        help="Skip numerical equivalence check (for comparing distinct architectures)",
    )
    p.add_argument("--rtol", type=float, default=None)
    p.add_argument("--atol", type=float, default=None)
    p.add_argument("--seed", type=int, setting="seed")
    p.add_argument("--train", action="store_true")
    p.add_argument("--fail-on-regression", type=float, default=None, metavar="PCT")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def _cmd_bench(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    from proofline.experiments.bench import format_bench_report

    pair: dict[str, Any] = cli_pair(a)
    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        rep = run_pair(
            "bench",
            **pair,
            dtype=a.dtype,
            backend=a.backend,
            seed=a.seed,
            eval_mode=not a.train,
            rtol=a.rtol,
            atol=a.atol,
            warmup=a.warmup,
            iters=a.iters,
            flush_l2=not a.no_flush_l2,
            flush_l2_mb=a.flush_l2_mb,
            allow_shared_gpu=a.allow_shared_gpu,
            check_parity=not a.no_parity,
            max_regression_pct=a.fail_on_regression,
        )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_bench_report(rep))
    if not rep.get("gate_passed"):
        raise SystemExit(1)
