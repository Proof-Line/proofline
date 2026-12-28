"""MCP schema and request adapter for proofline_bench."""

from __future__ import annotations

import math
from typing import Any

from proofline.commands.mcp.schema import _INT64_MAX, _b, _i, _n, _s
from proofline.commands.runtime import pair_fields, pair_schema, run_pair, wire_pair
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("bench")
    return {
        "description": (
            "Optional paired idle-GPU (or CPU) benchmark with L2 flush, interleaved A/B-B/A 95% bootstrap CI, "
            "and FP32 numerical parity gate turning UNMEASURED speedups into MEASURED evidence."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                **pair_fields(),
                "input_spec": _s("Input shape/spec e.g. '1,256,512'"),
                "dtype": _s(default=policy["dtype"]),
                "backend": _s(enum=["cuda", "cpu", "mps"]),
                "warmup": _i(0, default=policy["warmup"]),
                "iters": _i(1, default=policy["iters"]),
                "eval_mode": _b(default=True),
                "flush_l2_mb": _n(gt=0),
                "flush_l2": _b(default=True),
                "allow_shared_gpu": _b(default=False),
                "check_parity": _b(default=True),
                "rtol": _n(0.0),
                "atol": _n(0.0),
                "seed": _i(0, _INT64_MAX, default=policy["seed"]),
                "max_regression_pct": _n(),
            },
            **pair_schema(),
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("bench")

    pair = wire_pair(args)
    seed_raw = args.get("seed", policy["seed"])
    if (
        isinstance(seed_raw, bool)
        or not isinstance(seed_raw, int)
        or seed_raw < 0
        or seed_raw > (2**63 - 1)
    ):
        raise ValueError("seed must be an integer in [0, 2^63-1]")
    dtype = args.get("dtype", policy["dtype"])
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("dtype must be a non-empty string")
    if "backend" in args and (
        not isinstance(args["backend"], str)
        or args["backend"] not in ("cuda", "cpu", "mps")
    ):
        raise ValueError("backend must be one of 'cuda', 'cpu', 'mps'")
    for bk in ("eval_mode", "flush_l2", "allow_shared_gpu", "check_parity"):
        if bk in args and not isinstance(args[bk], bool):
            raise ValueError(f"{bk} must be a boolean")
    warmup_v = args.get("warmup", policy["warmup"])
    iters_v = args.get("iters", policy["iters"])
    if isinstance(warmup_v, bool) or not isinstance(warmup_v, int) or warmup_v < 0:
        raise ValueError("warmup must be an integer >= 0")
    if isinstance(iters_v, bool) or not isinstance(iters_v, int) or iters_v < 1:
        raise ValueError("iters must be an integer >= 1")
    for fk in ("flush_l2_mb", "rtol", "atol", "max_regression_pct"):
        if fk in args:
            fv = args[fk]
            if (
                isinstance(fv, bool)
                or not isinstance(fv, (int, float))
                or not math.isfinite(float(fv))
            ):
                raise ValueError(f"{fk} must be a finite number")
            if fk == "flush_l2_mb" and fv <= 0:
                raise ValueError("flush_l2_mb must be positive")
            if fk in ("rtol", "atol") and float(fv) < 0.0:
                raise ValueError(f"{fk} must be >= 0")
    return run_pair(
        "bench",
        **pair,
        dtype=dtype,
        seed=seed_raw,
        warmup=warmup_v,
        iters=iters_v,
        **{
            k: args[k]
            for k in (
                "backend",
                "eval_mode",
                "flush_l2_mb",
                "flush_l2",
                "allow_shared_gpu",
                "check_parity",
                "rtol",
                "atol",
                "max_regression_pct",
            )
            if k in args
        },
    )
