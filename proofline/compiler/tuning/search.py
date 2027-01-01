"""Search for op_autoopt."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from proofline._native import tuning
from proofline._utils import strict_bool
from proofline.compiler.forge.policy import TUNING, Tuning
from proofline.config import (
    Configuration,
    current_config,
    effective_settings,
    load_config,
    use_config,
)
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.ir import BoundTarget, physical
from proofline.host.operators import Operator, family_operator
from proofline.scheduling.defaults import workspace_budget

AUTOOPT_MODES: tuple[str, ...] = ("family", "einsum", "egraph", "semiring")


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


@contextmanager
def operator_target(gpu: str | GPU | ConstraintIR | None) -> Iterator[BoundTarget]:
    selector: str | GPU | ConstraintIR = effective_settings("autoopt")["gpu"] if gpu is None else gpu
    with physical(selector) as target:
        if target.count != 1:
            raise ValueError(
                f"autoopt expects a single-GPU preset, got multi-GPU spec {gpu!r} (n_gpu={target.count})"
            )
        yield target


def saved_target(state: Mapping[str, Any]) -> str | GPU | ConstraintIR:
    if "constraint_ir" in state:
        return ConstraintIR.from_dict(state["constraint_ir"])
    gd = state.get("gpu_dict")
    if isinstance(gd, Mapping):
        valid_fields = {f.name for f in dataclasses.fields(GPU)}
        filtered = {k: v for k, v in gd.items() if k in valid_fields}
        return GPU(**filtered)
    key: str | None = state.get("gpu_spec")
    if key is None:
        key = load_config(discover=False).effective_settings("autoopt")["gpu"]
    return key


def project_spec(
    spec: Mapping[str, Any], *, site: dict[str, Any] | None = None, legacy: bool = False,
) -> tuple[Operator, dict[str, Any]]:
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
    if mode not in AUTOOPT_MODES:
        raise ValueError(f"spec['mode'] must be one of {AUTOOPT_MODES}, got {mode!r}")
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
        op: Operator = family_operator(family, result, shape, site)
        # Keep each dimension solely in the operator; remaining fields
        # describe search controls and the public spelling of the request.
        for key in op.dimensions:
            result.pop(key, None)
        if result.get("operand_widths") is not None:
            result["operand_widths"] = list(result["operand_widths"])
        return op, result
    elif mode == "egraph":
        from proofline.discovery.egraph import preset_dimensions

        if ("expr" in result) != ("tensors" in result):
            raise ValueError("An e-graph expression requires both expr and tensors")
        if "expr" in result:
            if "preset" in result:
                raise ValueError("Choose an e-graph preset or expr and tensors, not both")
            graph = {"expr": result["expr"], "tensors": result["tensors"]}
        else:
            graph = preset_dimensions(result, resolve("discover"))
            graph["preset"] = result.get("preset", defaults["preset"])
            if not isinstance(graph["preset"], str) or not graph["preset"]:
                raise ValueError("Expected a non-empty e-graph preset")
        evaluation = result.get("eval_mode")
        if evaluation is None:
            evaluation = resolve("discovery_api")["eval_mode"]
        graph["eval_mode"] = strict_bool(evaluation, "eval_mode")
        if "max_rel_error_budget" in result:
            graph["max_rel_error_budget"] = result["max_rel_error_budget"]
        # The remaining request fields are not discovery keyword arguments.
        return Operator(mode, graph), {k: v for k, v in result.items() if k not in graph}
    elif mode == "semiring":
        from proofline.discovery.recurrence import recurrence_operator

        recurrence = recurrence_operator(
            result.get("kind", defaults["kind"]), result, resolve("discover")
        )
        return recurrence, {"mode": result["mode"], "kind": recurrence.family}
    controls: dict[str, Any] = {"mode": result.pop("mode")}
    return Operator(mode, result), controls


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
    "entry_point",
    "path_revision",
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
        "entry_point",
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
        with operator_target(None) as default:
            target = default.constraints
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
