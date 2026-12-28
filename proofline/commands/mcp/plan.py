"""MCP schema and request adapter for proofline_plan."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _opt_strict_bool,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.physical import ENVIRONMENT, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _b, _i, _n, _s
from proofline.commands.mcp.semantic import fields, read
from proofline.config import effective_settings
from proofline.host.planning import PARALLEL_PHASES

if TYPE_CHECKING:
    from proofline.fleet.communication import ParallelStrategy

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
                "constraints": ENVIRONMENT,
                "input_spec": _s("Required for PyTorch module targets (e.g. '4,128,512')"),
                "gpu": _s(default=policy["gpu"]),
                "dtype": _s(default=policy["dtype"]),
                "base_quant": _s(
                    "Base weight quant for mode='lora' or rollout quant for mode='grpo' (default dtype)"
                ),
                "lora_rank": _i(0, desc="LoRA rank (>=1 for mode='lora'; >=0 for mode='grpo')"),
                "world_size": _i(
                    1, desc="Rank count for GRPO or parallel; a fixed strategy implies its count"
                ),
                "phase": _s("Parallel workload (tensors: train, decoders: both)", enum=list(PARALLEL_PHASES)),
                "strategy": {
                    "type": "object",
                    "description": "Evaluate one fixed parallel layout. Omit to search layouts.",
                    "additionalProperties": False,
                    "properties": {
                        **{key: _i(1) for key in ("dp", "tp", "pp", "cp", "ep", "num_microbatches")},
                        "zero_stage": _i(0, 3),
                        "sequence_parallel": _b(),
                        "async_tp_overlap": _b(),
                        "comm_protocol": _s(enum=["standard_ring_tree", "symmetric_sol"]),
                        "moe_skew_factor": _n(),
                    },
                },
                "group_size": _i(
                    1,
                    default=effective_settings("plan_grpo")["group_size"],
                    desc="GRPO group size (only mode='grpo')",
                ),
                "batch_size": _i(1, desc="Batch B, global batch for parallel, prompts per batch for GRPO"),
                "seq_len": _i(1, desc="Sequence length T (splits prompt/gen for GRPO)"),
                "prompt_len": _i(1, desc="Prompt length or tensor token extent T"),
                "context_len": _i(1, desc="Tensor context extent S (defaults to T)"),
                "gen_len": _i(0, desc="Generation length (GRPO: positive; parallel decoder: nonnegative)"),
                "grad_accum_steps": _i(1, desc="Gradient accumulation for train and LoRA"),
                "vram_reserve_gib": _n(0, desc="Per-GPU reserve for train, LoRA and GRPO"),
                "lock_batch_size": _b("Keep the training batch fixed and consider concurrent jobs"),
                "steps": _i(1, desc="Number of denoising steps (diffusion)"),
                "train": _b("Plan training-mode fusion"),
                "backward": _b("Include joint forward/backward fusion"),
                "recompute": _s(enum=["auto", "store_all", "recompute_cheap"]),
                "max_regs": _i(16, 255),
                "mem_budget_mb": _n(gt=0),
                "emit_tensorlean": _b("Emit a Lean 4 KernelSpec skeleton"),
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    }


def _strategy(value: object) -> ParallelStrategy:
    from proofline.fleet.communication import ParallelStrategy

    if not isinstance(value, dict):
        raise TypeError("strategy must be an object with parallel degrees")
    for option in ("sequence_parallel", "async_tp_overlap"):
        if option in value:
            _req_strict_bool(value, option, False)
    if "moe_skew_factor" in value:
        _req_strict_float(value, "moe_skew_factor", 1.0)
    return ParallelStrategy(**value)


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.fleet.system import read_environment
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
        target=read(args) or _req_nonempty_str(args, "target"),
        gpu=selector(args, policy["gpu"], loader=read_environment),
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        input_spec=_opt_nonempty_str(args, "input_spec"),
        base_quant=_opt_nonempty_str(args, "base_quant"),
        lora_rank=option("lora_rank", 0 if mode == "grpo" else 1),
        world_size=option("world_size"),
        strategy=_strategy(args["strategy"]) if "strategy" in args else None,
        phase=_opt_nonempty_str(args, "phase"),
        group_size=option("group_size"),
        batch_size=option("batch_size"),
        seq_len=option("seq_len", 2 if mode == "grpo" else 1),
        prompt_len=option("prompt_len"),
        context_len=option("context_len"),
        gen_len=option("gen_len", 0 if _MODES[mode] == "parallel" else 1),
        steps=option("steps"),
        grad_accum_steps=option("grad_accum_steps"),
        vram_reserve_gib=_req_strict_float(args, "vram_reserve_gib", 0.0, min_val=0)
        if "vram_reserve_gib" in args
        else None,
        lock_batch_size=_opt_strict_bool(args, "lock_batch_size"),
        train=_req_strict_bool(args, "train", False),
        backward=_req_strict_bool(args, "backward", False),
        recompute=_opt_nonempty_str(args, "recompute"),
        mem_budget_mb=_req_strict_float(args, "mem_budget_mb", 0.0) if "mem_budget_mb" in args else None,
        max_regs=option("max_regs", 16),
        emit_tensorlean=_req_strict_bool(args, "emit_tensorlean", False),
    )
    return request.execute()
