"""Harness for op_autoopt."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from proofline.compiler.forge.policy import harness_parameters
from proofline.compiler.portable import inline_imports
from proofline.config import effective_settings


def emit_operator_bench_harness(
    spec: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    dtype: str | None = None,
    warmup: int | None = None,
    iters: int | None = None,
    l2_flush_mb: int | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    identity: Mapping[str, Any] | None = None,
) -> str:
    """Emit a Torch-only paired worker, checking preflight, warmup and timing.

    A failed pair invalidates the whole timing window. The CLI entry prints
    metadata; executing trusted callables requires an explicit Python call.
    """
    options: dict[str, Any] = effective_settings("autoopt")
    dtype = options["dtype"] if dtype is None else dtype
    wu, it, l2_mb, rtol, atol = harness_parameters(
        warmup, iters, l2_flush_mb, rtol, atol
    )
    cand_ids: list[str] = [
        str(c.get("candidate_id", f"cand_{i}")) for i, c in enumerate(candidates)
    ]

    header = f'''"""Proofline AutoOpt interleaved benchmark harness."""
import json

OPERATOR_SPEC = {dict(spec)!r}
OPERATOR_IDENTITY = {dict(identity or {})!r}
CANDIDATE_IDS = {cand_ids!r}
TARGET_DTYPE = {str(dtype)!r}
'''
    ast.parse(header)
    return header + _worker(wu, it, l2_mb, rtol, atol)


@lru_cache(maxsize=32)
def _worker(wu: int, it: int, l2_mb: int, rtol: float, atol: float) -> str:
    """Bundle ordinary Python source, pinning just the public entry's defaults."""
    root = Path(__file__).parent
    measurement = root.parents[1] / "experiments/measurement"
    sources = {
        "proofline.experiments.measurement.operands": measurement / "operands.py",
        "proofline.experiments.measurement.samples": measurement / "samples.py",
        "proofline.experiments.measurement.values": measurement / "values.py",
        ".worker_protocol": root / "worker_protocol.py",
    }
    body = inline_imports(root / "worker.py", sources)
    wrapper = f"""
def benchmark_candidate(ref_fn, cand_fn, inputs, *, warmup={wu}, iters={it}, l2_flush_mb={l2_mb}, rtol={rtol}, atol={atol}, trial_key=None):
    result = _benchmark_candidate(
        ref_fn, cand_fn, inputs, warmup=warmup, iters=iters,
        l2_flush_mb=l2_flush_mb, rtol=rtol, atol=atol, trial_key=trial_key,
    )
    result["execution"] = {{
        "kind": "external_callable",
        "protocol": WORKER_PROTOCOL,
        "tolerances": {{"rtol": rtol, "atol": atol}},
        "window": result.pop("window", None),
    }}
    return {{**OPERATOR_IDENTITY, **result}}


_PROGRAMS = {{}}


def benchmark_trial(trial_key, *, seed=0, warmup={wu}, iters={it}):
    result = _benchmark_trial(_PROGRAMS, trial_key, seed=seed, warmup=warmup, iters=iters)
    return {{**OPERATOR_IDENTITY, **result}}


if __name__ == "__main__":
    print(json.dumps({{
        **OPERATOR_IDENTITY,
        "spec": OPERATOR_SPEC,
        "candidates": CANDIDATE_IDS,
        "status": "harness_ready",
    }}, indent=2))
"""
    code = body + wrapper
    ast.parse(code)
    return code
