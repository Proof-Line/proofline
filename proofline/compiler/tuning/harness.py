"""Harness for op_autoopt."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib.resources import files
from typing import Any

from proofline.compiler.forge.policy import harness_parameters
from proofline.config import effective_settings

WORKER_PROTOCOL = 5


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
    """Emit a standalone pure-tensor parity and paired timing worker."""
    options: dict[str, Any] = effective_settings("autoopt")
    dtype = options["dtype"] if dtype is None else dtype
    wu, it, l2_mb, rtol, atol = harness_parameters(
        warmup, iters, l2_flush_mb, rtol, atol
    )
    cand_ids: list[str] = [
        str(c.get("candidate_id", f"cand_{i}")) for i, c in enumerate(candidates)
    ]

    header: str = (
        '"""Proofline AutoOpt worker: submit keyed results through autoopt observe."""\n'
        "import json\n"
        f"OPERATOR_SPEC = {dict(spec)!r}\n"
        f"OPERATOR_IDENTITY = {dict(identity or {})!r}\n"
        f"CANDIDATE_IDS = {cand_ids!r}\n"
        f"TARGET_DTYPE = {str(dtype)!r}\n\n"
    )
    ast.parse(header)
    return header + _worker(wu, it, l2_mb, rtol, atol)


def worker_defaults(state: Mapping[str, Any]) -> dict[str, Any]:
    """Read the pinned literal defaults without executing saved worker code."""
    options: dict[str, Any] = {}
    for node in ast.parse(state.get("bench_harness_code", "")).body:
        if isinstance(node, ast.FunctionDef) and node.name == "benchmark_candidate":
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
                if arg.arg in ("rtol", "atol", "warmup", "iters", "l2_flush_mb") and isinstance(default, ast.Constant):
                    options[arg.arg] = default.value
    return options


def upgrade_harness(state: Mapping[str, Any], identity: Mapping[str, Any]) -> str:
    options = worker_defaults(state)
    return emit_operator_bench_harness(
        state["spec"], list(state["candidates"].values()), dtype=state["dtype"], identity=identity, **options
    )


@lru_cache(maxsize=32)
def _worker(wu: int, it: int, l2_mb: int, rtol: float, atol: float) -> str:
    body = files("proofline.compiler.tuning").joinpath("worker.py").read_text(encoding="utf-8")
    # Keep one implementation of state isolation for FX and workers. The
    # exported script must still run with just Torch and the standard library.
    (dependency,) = (
        n for n in ast.parse(body).body
        if isinstance(n, ast.ImportFrom) and n.module == "proofline._tensor_snapshot"
    )
    snapshot = files("proofline").joinpath("_tensor_snapshot.py").read_text(encoding="utf-8")
    lines = body.splitlines(keepends=True)
    lines[dependency.lineno - 1 : dependency.end_lineno] = [snapshot]
    body = "".join(lines)
    code = body + f'''

def benchmark_candidate(ref_fn, cand_fn, inputs, *, warmup={wu}, iters={it}, l2_flush_mb={l2_mb},
                        rtol={rtol}, atol={atol}, trial_key=None, cases=(), input_factory=None):
    """Time the primary inputs. Use cases for tails and input_factory(seed) for extra samples."""
    if rtol > {rtol} or atol > {atol}:
        raise ValueError("cannot relax the worker's pinned tolerances")
    row = _measure(ref_fn, cand_fn, inputs, warmup, iters, l2_flush_mb, rtol, atol, cases, input_factory)
    row.update(worker_protocol={WORKER_PROTOCOL}, worker_spec=OPERATOR_SPEC, worker_dtype=TARGET_DTYPE, timed_pairs=iters)
    if trial_key is not None:
        row["trial_key"] = dict(trial_key)
    return {{**OPERATOR_IDENTITY, **row}}


if __name__ == "__main__":
    print(json.dumps({{**OPERATOR_IDENTITY, "spec": OPERATOR_SPEC,
                      "candidates": CANDIDATE_IDS, "status": "harness_ready"}}, indent=2))
'''
    ast.parse(code)
    return code
