"""MCP schema and request adapter for proofline_plan."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _b, _i, _n, _s
from proofline.commands.mcp.semantic import fields, read
from proofline.config import effective_settings

# The wire protocol predates the CLI mode names.
_MODES: dict[str, str] = {
    "train_saturate": "train",
    "lora": "lora",
    "grpo": "grpo",
    "recommend_parallel": "parallel",
    "parallel": "parallel",
    "train": "train",
    "diffusion": "diffusion",
    "fuse": "fuse",
}


def _default_mode() -> str:
    mode: str = effective_settings("plan")["mode"]
    return next((wire for wire, cli in _MODES.items() if cli == mode), "lora")


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("plan")
    return {
        "description": "Plan full fine-tuning saturation, LoRA/QLoRA, GRPO, diffusion, fusion or multi-GPU parallelism from a selector or Semantic IR.",
        "inputSchema": {
            "type": "object",
            **EXCLUSIVE_TARGET,
            "properties": {
                "mode": _s(enum=list(_MODES), default=_default_mode()),
                **fields(),
                "constraints": CONSTRAINTS,
                "input_spec": _s("Required for PyTorch module targets (e.g. '4,128,512')"),
                "gpu": _s(default=policy["gpu"]),
                "dtype": _s(default=policy["dtype"]),
                "base_quant": _s(
                    "Base weight quant for mode='lora' or rollout quant for mode='grpo' (default dtype)"
                ),
                "lora_rank": _i(0, desc="LoRA rank (>=1 for mode='lora'; >=0 for mode='grpo')"),
                "world_size": _i(1, desc="Cluster GPU count (only mode='grpo' or 'recommend_parallel')"),
                "group_size": _i(
                    1,
                    default=effective_settings("plan_grpo")["group_size"],
                    desc="GRPO group size (only mode='grpo')",
                ),
                "batch_size": _i(1, desc="Batch B, global batch for parallel, prompts per batch for GRPO"),
                "seq_len": _i(1, desc="Sequence length T (splits prompt/gen for GRPO)"),
                "prompt_len": _i(1, desc="Prompt length (GRPO)"),
                "gen_len": _i(1, desc="Generation length (GRPO)"),
                "steps": _i(1, desc="Number of denoising steps (diffusion)"),
                "train": _b("Plan training-mode fusion"),
                "backward": _b("Include joint forward/backward fusion"),
                "recompute": _s(enum=["auto","store_all","recompute_cheap"]),
                "max_regs": _i(16, 255),
                "mem_budget_mb": _n(gt=0),
                "emit_tensorlean": _b("Emit a Lean 4 KernelSpec skeleton"),
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.planning import PlanRequest

    policy: dict[str, Any] = effective_settings("plan")
    for key, value in args.items():
        if value is None:
            raise ValueError(f"'{key}' must not be null (omit the field to use default)")
    mode: str = _req_nonempty_str(args, "mode", _default_mode())
    if mode not in _MODES:
        raise ValueError(f"'mode' must be one of {list(_MODES)}, got {mode!r}")
    unexpected: list[str] = sorted(set(args) - description()["inputSchema"]["properties"].keys())
    if unexpected:
        raise ValueError(f"Argument(s) {unexpected} are not supported for proofline_plan mode={mode!r}")

    def option(key: str, minimum: int = 1) -> int | None:
        return _req_strict_int(args, key, minimum, min_val=minimum) if key in args else None

    request: PlanRequest = PlanRequest(
        mode=_MODES[mode],
        target=read(args) or _req_nonempty_str(args, 'target'),
        gpu=selector(args, policy['gpu']),
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        input_spec=_opt_nonempty_str(args, "input_spec"),
        base_quant=_opt_nonempty_str(args, "base_quant"),
        lora_rank=option("lora_rank", 0 if mode == "grpo" else 1),
        world_size=option("world_size"),
        group_size=option("group_size"),
        batch_size=option("batch_size"),
        seq_len=option("seq_len", 2 if mode == "grpo" else 1),
        prompt_len=option("prompt_len"),
        gen_len=option("gen_len"),
        steps=option("steps"),
        train=_req_strict_bool(args, "train", False),
        backward=_req_strict_bool(args, "backward", False),
        recompute=_opt_nonempty_str(args,"recompute"),
        mem_budget_mb=_req_strict_float(args,"mem_budget_mb",0.0) if "mem_budget_mb" in args else None,
        max_regs=option("max_regs",16),
        emit_tensorlean=_req_strict_bool(args,"emit_tensorlean",False),
    )
    return request.execute()
