"""Search for op_autoopt."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

from proofline._native import tuning
from proofline._utils import resolve_gpu as _resolve_gpu_shared
from proofline.compiler.forge.policy import TUNING, Tuning
from proofline.config import (
    Configuration,
    current_config,
    effective_settings,
    load_config,
    use_config,
)
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, DeviceSelection
from proofline.scheduling.defaults import workspace_budget

AUTOOPT_MODES: tuple[str, ...] = ("family", "einsum", "egraph", "semiring")


_SCAFFOLD_KWARGS: frozenset[str] = frozenset(
    {
        "static_shapes",
        "max_workspace_bytes",
        "m",
        "n",
        "k",
        "batch",
        "epilogue_ops",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
        "causal",
        "causal_alignment",
        "op_kind",
        "num_rows",
        "hidden_dim",
        "recurrent_steps",
        "num_experts",
        "total_tokens",
        "top_k_experts",
        "routing_counts",
        "gated_mlp",
        "ffn_dim",
        "skew_factor",
        "hbl_tile_hint",
    }
)


_PARETO_SHAPE_KWARGS: frozenset[str] = frozenset(
    {
        "m",
        "n",
        "k",
        "batch",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
        "causal",
        "causal_alignment",
        "num_rows",
        "hidden_dim",
        "num_experts",
        "total_tokens",
        "top_k_experts",
        "ffn_dim",
        "c_in",
        "c_out",
        "h",
        "w",
        "kernel_size",
        "use_cuda_graph",
    }
)


_STABILITY_SUPPORTED_DTYPES: frozenset[str] = frozenset(
    {"fp32", "fp64", "bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2", "tf32"}
)


def _resolve_gpu(gpu: str | GPU | ConstraintIR | None) -> GPU:
    if isinstance(gpu, ConstraintIR):
        return DeviceSelection.resolve(gpu).gpu
    selector: str | GPU = effective_settings("autoopt")["gpu"] if gpu is None else gpu
    return _resolve_gpu_shared(selector, single_only=True, caller="autoopt")


def _resolve_gpu_from_state(state: Mapping[str, Any]) -> GPU:
    if "constraint_ir" in state:
        return _resolve_gpu(ConstraintIR.from_dict(state["constraint_ir"]))
    gd = state.get("gpu_dict")
    if isinstance(gd, Mapping):
        valid_fields = {f.name for f in dataclasses.fields(GPU)}
        filtered = {k: v for k, v in gd.items() if k in valid_fields}
        return GPU(**filtered)
    key: str | None = state.get("gpu_spec")
    if key is None:
        key = load_config(discover=False).effective_settings("autoopt")["gpu"]
    return _resolve_gpu(key)


_GEMM: tuple[str, ...] = ("m", "n", "k", "batch")
_SHAPE_KEYS: dict[str, tuple[str, ...]] = {
    "gemm": _GEMM,
    "fused_mlp": _GEMM,
    "attention": (
        "batch",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
    ),
    "moe": (
        "num_experts",
        "total_tokens",
        "top_k_experts",
        "hidden_dim",
        "ffn_dim",
        "skew_factor",
    ),
    "reduction": ("op_kind", "num_rows", "hidden_dim"),
    "recurrent_megakernel": ("num_rows", "hidden_dim", "recurrent_steps"),
}
_FORGE_KEYS: dict[str, str] = {
    "num_q_heads": "heads",
    "num_kv_heads": "kv_heads",
    "num_experts": "experts",
    "total_tokens": "tokens",
    "hidden_dim": "hidden",
    "ffn_dim": "ffn",
    "skew_factor": "skew",
    "num_rows": "rows",
    "recurrent_steps": "steps",
}


def _resolve_spec(spec: Mapping[str, Any], *, legacy: bool = False) -> dict[str, Any]:
    """Pin workload dimensions before pricing and saving an experiment.

    Older sessions stored only explicitly supplied dimensions; recover those
    omissions from package conventions rather than today's project settings.
    """
    resolve = (
        load_config(discover=False).effective_settings if legacy else effective_settings
    )
    defaults: dict[str, Any] = resolve("autoopt")
    result: dict[str, Any] = dict(spec)
    mode: str = str(result.setdefault("mode", defaults["mode"])).strip().lower()
    if mode == "family":
        family: str = (
            str(result.setdefault("family", defaults["family"])).strip().lower()
        )
        if "max_workspace_bytes" in result:
            result["max_workspace_bytes"] = workspace_budget(result["max_workspace_bytes"])
        counts = result.get("routing_counts")
        if family == "moe" and counts is not None and not isinstance(counts, (str, bytes)):
            result["routing_counts"] = list(counts)
        shape: dict[str, Any] = resolve("forge")
        for key in _SHAPE_KEYS.get(family, ()):
            result.setdefault(key, shape[_FORGE_KEYS.get(key, key)])
    elif mode == "egraph" and "expr" not in result:
        result.setdefault("preset", defaults["preset"])
    elif mode == "semiring":
        result.setdefault("kind", defaults["kind"])
    return result


_ROW_COORDINATES: tuple[str, ...] = (
    "num_warps",
    "split_row",
    "chunk_hidden_dim",
    "iteration_elements",
    "vector_elems",
)

SCHEDULE_COORDINATES: tuple[str, ...] = (
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "Br",
    "Bc",
    *_ROW_COORDINATES,
    "num_stages",
    "split_k",
    "split_kv",
    "schedule_order",
    "gqa_packed_heads",
    "group_m",
)


def schedule_coordinates(row: Mapping[str, Any]) -> dict[str, Any]:
    """The fields jointly owning a launch must travel together through a trial."""
    return {key: row[key] for key in SCHEDULE_COORDINATES if row.get(key) is not None}


_CONFIG_SIG_KEYS: tuple[str, ...] = (
    "strategy",
    "backend",
    "launch_mode",
    "max_regs_per_thread",
    "max_workspace_bytes",
    *SCHEDULE_COORDINATES,
    "persistent",
    "warp_specialized",
    "swizzle_xor",
    "allow_tf32",
    "fp32_accum",
    "vectorize_128b",
    "coalesced_transpose",
    "fast_math_sfu",
    "quant_mode",
    "dtype",
    "recipe_id",
    "sparse_24",
    "block_size",
    "approx_alg",
    "hadamard_rotation",
    "regime",
    "expression",
    "optimal_chunk_size",
)


def _row_config(
    seed: Mapping[str, Any],
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """A row trial changes ownership, chunk, vector and team together.

    Earlier checkpoints may also contain matrix-only controls. Retain the
    original trial for replay, but publish only knobs the row emitter consumes.
    """
    controls: tuple[str, ...] = (
        "strategy",
        "backend",
        "launch_mode",
        "max_regs_per_thread",
        "max_workspace_bytes",
        "dtype",
        "recipe_id",
        "quant_mode",
        "fp32_accum",
        "fast_math_sfu",
    )
    return {
        **{key: seed[key] for key in controls if seed.get(key) is not None},
        **{key: row[key] for key in _ROW_COORDINATES if row.get(key) is not None},
    }


def _workspace_ceiling(*sources: Mapping[str, Any]) -> int | None:
    """A local trial may tighten the pinned experiment, never relax it."""
    caps: list[int] = [
        cap for source in sources
        if (cap := workspace_budget(source.get("max_workspace_bytes"))) is not None
    ]
    return min(caps, default=None)


def _workspace_fields(scaffold: Mapping[str, Any], spec: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    resources: Mapping[str, Any] = scaffold.get("override_resources", scaffold["schedule_summary"])
    return {
        "max_workspace_bytes": _workspace_ceiling(spec, cfg),
        "workspace_bytes": resources.get("workspace_bytes"),
    }


def _allowed_row_team(row: Mapping[str, Any]) -> bool:
    policy: Tuning = TUNING["default"]
    return policy.warps == "derive" or row["num_warps"] in policy.warps


def _row_choices(
    spec: Mapping[str, Any], dev: GPU, dtype: str, budget: int, controls: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Include the best of each executable ownership regime, even at top_k=1."""
    from proofline.scheduling.reduction import solve_fused_reduction_schedule

    policy: Tuning = TUNING["default"]
    config: Configuration = current_config()
    scope: Configuration | dict[str, Any] = config
    if policy.warps != "derive":
        # Restrict the family before ranking: a team outside the global top-k
        # can still be the best legal owner of the requested experiment.
        name: str = (
            config.effective_settings("schedule")["reduction_policy"] or "reduction"
        )
        allowed: Any = config.catalog("nongemm")[name]["threads"]
        width: int = dev.constraint_ir().limits.warp_size
        teams: list[int] = [
            w * width
            for w in policy.warps
            if allowed == "derive" or w * width in allowed
        ]
        if not teams:
            return []
        scope = {"catalogs": {"nongemm": {name: {"threads": teams}}}}
    with use_config(scope):
        report: dict[str, Any] = solve_fused_reduction_schedule(
            op_kind=spec["op_kind"],
            num_rows=spec["num_rows"],
            hidden_dim=spec["hidden_dim"],
            dtype=dtype,
            device=dev,
            lowering="triton",
            max_regs_per_thread=budget,
            max_workspace_bytes=_workspace_ceiling(spec, controls),
            top_k=policy.autotune_limit,
        )
    choices: list[dict[str, Any]] = list(report["top_candidates"])
    for winner in report["regime_comparison"].values():
        if winner is not None and winner not in choices:
            choices.append(winner)
    return choices


def _config_signature(cfg: Mapping[str, Any]) -> str:
    packed = {k: cfg[k] for k in _CONFIG_SIG_KEYS if k in cfg and cfg[k] is not None}
    return json.dumps(packed, sort_keys=True, separators=(",", ":"))


def _physical_config_signature(cfg: Mapping[str, Any]) -> str:
    if "split_row" in cfg and cfg.get("backend") == "triton":
        cfg = _row_config(cfg, cfg)
    packed = {
        k: cfg[k]
        for k in _CONFIG_SIG_KEYS
        if k != "strategy" and k in cfg and cfg[k] is not None
    }
    return json.dumps(packed, sort_keys=True, separators=(",", ":"))


def _register_budget(cfg: Mapping[str, Any]) -> int:
    """Query ceiling, distinct from predicted pressure and the team's assembler grant."""
    supplied: int | None = cfg.get("max_regs_per_thread")
    return int(effective_settings("forge")["max_regs"] if supplied is None else supplied)


def _allows_split_k(family: str, cfg: Mapping[str, Any], shape: Mapping[str, Any]) -> bool:
    return (
        family == "gemm"
        and cfg.get("backend", "triton") == "triton"
        and not cfg.get("persistent")
        and not shape.get("epilogue_ops")
    )


def _step_down_reg_cliff(
    cur_regs: int, target: ConstraintIR | None = None, warps: int | None = None
) -> int:
    policy: Tuning = TUNING["default"]
    if target is None:
        target = _resolve_gpu(None).constraint_ir()
    thresholds: tuple[int, ...] = policy.register_budgets(target, warps)
    return min(cur_regs, tuning.lower_registers(cur_regs, thresholds))


def _safe_stability_dtype(dtype: Any) -> str:
    s = str(dtype or "bf16").strip().lower()
    if s in _STABILITY_SUPPORTED_DTYPES:
        return s
    if s in ("fp16_accum", "fp16_acc", "fp16_fp16acc", "half_accum", "float16", "half"):
        return "fp16"
    if s in ("float32", "float"):
        return "fp32"
    if s in ("float64", "double"):
        return "fp64"
    if s in ("bfloat16",):
        return "bf16"
    if s in ("w8a16", "w4a16"):
        return "bf16"
    if s in (
        "fp8_block",
        "mxfp8",
        "mxfp6",
        "int8",
        "w4a8",
        "nvfp4",
        "mxfp4",
        "fp4",
        "int4",
    ):
        return "fp8_e4m3"
    return "bf16"


def _map_family_to_pareto(fam: str, spec: Mapping[str, Any]) -> str:
    f = fam.strip().lower()
    if f == "gemm":
        return "gemm"
    if f == "fused_mlp":
        return "mlp"
    if f == "attention":
        return "attention"
    if f == "moe":
        return "moe"
    if f == "reduction":
        ok = str(spec.get("op_kind", "")).strip().lower()
        if ok == "softmax":
            return "softmax"
        if ok == "layernorm":
            return "layernorm"
        if ok in ("rmsnorm", "rmsnorm_residual_rope"):
            return "rmsnorm"
        return "reduction"
    return "reduction"
