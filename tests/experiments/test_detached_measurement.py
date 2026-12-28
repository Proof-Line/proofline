"""A CPU host measures a pair; a separate analytics host replays only JSON."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import torch

from proofline.experiments.bench import benchmark_pair

_REPLAY: str = """
import json
import sys

sys.modules["torch"] = sys.modules["numpy"] = None
from proofline import (
    attach_bench_to_plan, format_bench_report, validate_bench_report,
)

for alias, report in json.load(sys.stdin).items():
    workload = report["workload_identity"]
    plan = {"device": "cpu", "dtype": alias, "workload_identity": workload}
    result = attach_bench_to_plan(plan, report)
    evidence = result["external_evidence"]["paired_benchmark_validation"]
    assert evidence["valid"], evidence
    assert evidence["derived_evidence_tier"] == report["evidence_tier"]
    assert report["verdict"] in format_bench_report(report)
    mismatch = "fp64" if alias == "float" else "fp32"
    assert validate_bench_report(report, expected_dtype=mismatch)[:2] == (False, "UNMATCHED_WORKLOAD")
    report["candidate_us"]["median_us_raw"] += 1.0
    assert validate_bench_report(report) == (
        False, "UNMEASURED", "candidate_us_median_us_raw_inconsistent_with_raw_samples"
    )
"""


def test_paired_cpu_reports_replay_without_tensor_runtime() -> None:
    reports: dict[str, dict[str, Any]] = {}
    sample: torch.Tensor = torch.arange(-8.0, 8.0)
    for alias, dtype in (
        ("float", torch.float32),
        ("torch.double", torch.float64),
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
    ):
        reports[alias] = benchmark_pair(
            torch.nn.ReLU(), torch.nn.ReLU(), sample, dtype=dtype, backend="cpu", warmup=0, iters=12
        )
        assert reports[alias]["ok"], reports[alias]
    subprocess.run(
        [sys.executable, "-c", _REPLAY],
        input=json.dumps(reports, allow_nan=False),
        text=True,
        check=True,
    )
