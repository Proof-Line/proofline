"""Common graph-plan contract for blueprint and optimization tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

from proofline.commands.mcp.arguments import (
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.physical import CONSTRAINTS, device
from proofline.commands.mcp.schema import _RECOMPUTE_ENUM, _b, _i, _n, _s
from proofline.commands.mcp.semantic import fields, read

if TYPE_CHECKING:
    from proofline.export.api import SourcePlan
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU


class Workload(TypedDict):
    batch_size: int
    prompt_len: int
    context_len: int | None


def workload_fields() -> dict[str, Any]:
    return {
        "batch_size": _i(1, desc="Bind B for a saved program"),
        "prompt_len": _i(1, desc="Bind T for a saved program"),
        "context_len": _i(1, desc="Bind S for a saved program"),
    }


def graph_input(*saved_only: str) -> dict[str, Any]:
    saved: tuple[str, ...] = (
        "entry",
        "inputs",
        "members",
        "bindings",
        *workload_fields(),
        *saved_only,
    )
    return {
        "required": ["target"],
        "anyOf": [
            {
                "properties": {"target": {"type": "string"}},
                "required": ["input_spec"],
                "not": {"anyOf": [{"required": [key]} for key in saved]},
            },
            {
                "properties": {"target": {"type": "object"}},
                "not": {"required": ["input_spec"]},
            },
        ],
    }


GRAPH_INPUT: dict[str, Any] = graph_input()


def workload(args: dict[str, Any]) -> Workload:
    batch_size: int = _req_strict_int(args, "batch_size", 1, min_val=1)
    prompt_len: int = _req_strict_int(args, "prompt_len", 1, min_val=1)
    context_len: int | None = (
        _req_strict_int(args, "context_len", 1, min_val=1)
        if "context_len" in args
        else None
    )
    return {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "context_len": context_len,
    }


def properties(policy: dict[str, Any]) -> dict[str, Any]:
    return {
        **fields(),
        "constraints": CONSTRAINTS,
        **workload_fields(),
        "input_spec": _s("Input shape/spec e.g. '1,256,512' or '2,64,128,128'"),
        "gpu": _s(default=policy["gpu"]),
        "dtype": _s(default=policy["dtype"]),
        "eval_mode": _b("Defaults to false when include_backward=true, else true"),
        "include_backward": _b(default=False),
        "recompute_policy": _s(
            "Allowed only when include_backward=true (defaults to 'auto')",
            enum=_RECOMPUTE_ENUM,
        ),
        "memory_budget_mb": _n(gt=0.0),
        "max_regs_per_thread": _i(1, 255, default=policy["max_regs"]),
    }


@dataclass(frozen=True, slots=True)
class GraphPlan:
    model: Any
    inputs: Any
    gpu: GPU | ConstraintIR
    dtype: str
    eval_mode: bool
    include_backward: bool
    recompute_policy: str
    memory_budget_mb: float | None
    max_regs_per_thread: int
    batch_size: int
    prompt_len: int
    context_len: int | None
    prepared: SourcePlan | None = None


def graph_plan(
    args: dict[str, Any],
    policy: dict[str, Any],
    command: str,
    *,
    publication: dict[str, Any] | None = None,
) -> GraphPlan:
    """Validate all policy dependencies before importing the user model."""
    subject = read(args)
    if subject is not None and "input_spec" in args:
        raise ValueError("Use inputs to bind shapes on an inline Semantic IR target")
    if subject is None and any(
        key in args for key in ("batch_size", "prompt_len", "context_len")
    ):
        raise ValueError("Semantic bindings require an inline Semantic IR target")
    axes: Workload = workload(args)
    dtype: str = _req_nonempty_str(args, "dtype", policy["dtype"])
    include_backward: bool = _req_strict_bool(args, "include_backward", False)
    eval_mode: bool = _req_strict_bool(args, "eval_mode", not include_backward)
    if not include_backward and (
        "recompute_policy" in args or "memory_budget_mb" in args
    ):
        raise ValueError(
            "recompute_policy and memory_budget_mb require include_backward=true"
        )
    recompute: Any = args.get("recompute_policy", "auto")
    if not isinstance(recompute, str) or recompute not in _RECOMPUTE_ENUM:
        raise ValueError(
            f"recompute_policy must be one of {_RECOMPUTE_ENUM}, got {recompute!r}"
        )
    memory_budget_mb: float | None = (
        _req_strict_float(
            args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True
        )
        if "memory_budget_mb" in args
        else None
    )
    max_regs: int = _req_strict_int(
        args, "max_regs_per_thread", policy["max_regs"], min_val=1, max_val=255
    )
    prepared: SourcePlan | None = None
    model: Any = subject
    inputs: Any = None
    gpu: GPU | ConstraintIR
    if publication is not None:
        from proofline.commands.mcp.physical import selector
        from proofline.config import current_config
        from proofline.export.api import plan_source

        # A combined request gets one factory call and one live state. Do
        # not instantiate a second module to produce the analytic trace.
        prepared = plan_source(
            _req_nonempty_str(args, "target"),
            _req_nonempty_str(args, "input_spec"),
            gpu=selector(args, policy["gpu"]),
            dtype=dtype
            if "dtype" in args or current_config().has_override("optimize", "dtype")
            else None,
            memory_budget_mb=memory_budget_mb,
            **publication,
        )
        model, inputs, gpu, dtype = (
            prepared.model,
            prepared.example_inputs,
            prepared.device,
            prepared.dtype,
        )
    else:
        with device(args, policy["gpu"], command) as selected:
            gpu = selected
            if subject is None:
                from proofline.cli import _instantiate_model, parse_input_spec
                from proofline.graph.meter import _parse_dtype

                target: str = _req_nonempty_str(args, "target")
                input_spec: str = _req_nonempty_str(args, "input_spec")
                _parse_dtype(dtype)
                inputs = parse_input_spec(input_spec, default_dtype=dtype)
                _, model = _instantiate_model(target, meta_init=True)
    return GraphPlan(
        model=model,
        inputs=inputs,
        gpu=gpu,
        dtype=dtype,
        eval_mode=eval_mode,
        include_backward=include_backward,
        recompute_policy=recompute,
        memory_budget_mb=memory_budget_mb,
        max_regs_per_thread=max_regs,
        prepared=prepared,
        **axes,
    )
