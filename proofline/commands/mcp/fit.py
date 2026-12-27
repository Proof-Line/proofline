"""MCP adapter for the shared fit application."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _reject_unknown_keys,
    _req_nonempty_str,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _i, _n, _ns, _s
from proofline.config import effective_settings

if TYPE_CHECKING:
    from proofline.serving.ir import FitTarget


_FLEET: dict[str, Any] = {
    "constraints": CONSTRAINTS,
    "num_gpus": _i(1, desc="Device count for this physical environment"),
    "hourly_usd": _n(0, desc="USD per GPU-hour (0 means unknown)"),
}

_LIMITS: NumericFields = NumericFields(
    "fit",
    "prompt_len",
    "gen_len",
    "host_ram_gb",
    "host_bw_gbs",
    "ttft_slo_ms",
    "tpot_slo_ms",
    prefix_cache_hit_rate="prefix_hit",
)


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("fit")
    return {
        "description": (
            "Fit a saved Semantic IR or LLM selector on GPU(s) or inline Constraint IR, sweep quantizations, "
            "compute SLO Goodput & $/1M tokens, and emit ready-to-run vLLM / SGLang / llama.cpp launch commands. "
            "gen_len=0 ranks prefill by TTFT and input-token economics; output metrics are inapplicable."
        ),
        "inputSchema": {
            "type": "object",
            **EXCLUSIVE_TARGET,
            "properties": {
                **_FLEET,
                "entry": _ns("Root function or model for a saved program"),
                "model_ref": _ns("Model path or repository used in launch commands"),
                "inputs": {"type": "object", "description": "Tensor input names to shapes or typed shapes"},
                "members": {"type": "object", "description": "Model members to shapes or typed shapes"},
                "bindings": {
                    "type": "object",
                    "description": "Symbolic dimensions or constructor bindings",
                },
                "target": {
                    "anyOf": [
                        _ns("LLM preset or local model configuration"),
                        {
                            "type": "object",
                            "description": "Inline Semantic IR from proofline source compile --json",
                            "properties": {"schema": {"const": "proofline.source.v1"}},
                            "required": ["schema", "program", "files", "classes", "diagnostics"],
                        },
                        {
                            "type": "object",
                            "description": "Bare program from the Semantic IR image",
                            "required": ["models", "functions"],
                            "not": {"required": ["schema"]},
                        },
                    ]
                },
                "gpu": _s(
                    "Single or Nx multi-GPU spec like '8xh200' or '2xrtx5090_measured'",
                    default=policy["gpu"],
                ),
                "compare_gpus": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            _ns(),
                            {
                                "type": "object",
                                "properties": _FLEET,
                                "required": ["constraints"],
                                "additionalProperties": False,
                            },
                        ],
                    },
                    "description": "Optional list of GPU/cluster specs to rank by $/1M tok",
                },
                **_LIMITS.schema(policy),
                "quant": _s(default=policy["quant"]),
                "kv_dtype": _s("Optional explicit KV cache dtype override (e.g. fp16, bf16, fp8, int8)"),
                "lm_head_dtype": _s(
                    "Optional explicit lm_head weight dtype override (e.g. fp16, bf16, fp32)"
                ),
                "embed_dtype": _s(
                    "Optional explicit embed_tokens weight dtype override (e.g. fp16, bf16, fp32)"
                ),
                "sweep": _s("Named quantization sweep", default=policy["sweep"]),
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    }


def _price(args: dict[str, Any]) -> float | None:
    if "hourly_usd" in args:
        return _req_strict_float(args, "hourly_usd", 0.0, min_val=0)
    return None


def _comparison(raw: object) -> str | FitTarget:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.serving.ir import FitTarget

    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if not isinstance(raw, dict) or "constraints" not in raw:
        raise ValueError("compare_gpus expects GPU names or objects with constraints")
    _reject_unknown_keys(raw, set(_FLEET), "compare_gpus")
    target: str | ConstraintIR = selector(raw, "")
    assert not isinstance(target, str)
    return FitTarget(target, _req_strict_int(raw, "num_gpus", 1, min_val=1), _price(raw))


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.serving import FitRequest, fit

    policy: dict[str, Any] = effective_settings("fit")
    compare: list[str | FitTarget] | None = None
    if "compare_gpus" in args:
        if not isinstance(args["compare_gpus"], list):
            raise ValueError("'compare_gpus' must be a list of GPU specs")
        compare = [_comparison(item) for item in args["compare_gpus"]]
    for key in ("inputs", "members", "bindings"):
        if key in args and not isinstance(args[key], dict):
            raise ValueError(f"{key} must be an object")
    kv_dtype: str | None = _req_nonempty_str(args, "kv_dtype") if args.get("kv_dtype") is not None else None
    lm_head_dtype: str | None = (
        _req_nonempty_str(args, "lm_head_dtype") if args.get("lm_head_dtype") is not None else None
    )
    embed_dtype: str | None = (
        _req_nonempty_str(args, "embed_dtype") if args.get("embed_dtype") is not None else None
    )
    request: FitRequest = FitRequest(
        target=args["target"]
        if isinstance(args.get("target"), dict)
        else _req_nonempty_str(args, "target"),
        gpu=selector(args, policy["gpu"]),
        num_gpus=_req_strict_int(args, "num_gpus", 1, min_val=1) if "num_gpus" in args else None,
        hourly_usd=_price(args),
        entry=_opt_nonempty_str(args, "entry") or "",
        model_ref=_opt_nonempty_str(args, "model_ref"),
        inputs=args.get("inputs"),
        members=args.get("members"),
        bindings=args.get("bindings"),
        **_LIMITS.decode(args, policy),
        quant=_req_nonempty_str(args, "quant", policy["quant"]),
        compare_gpus=compare,
        sweep=_req_nonempty_str(args, "sweep", policy["sweep"]),
        kv_dtype=kv_dtype,
        lm_head_dtype=lm_head_dtype,
        embed_dtype=embed_dtype,
    )
    return fit(request).mcp_payload()
