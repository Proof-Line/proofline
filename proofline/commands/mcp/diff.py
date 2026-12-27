"""Two independently bound checks, optionally crossed for attribution."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from proofline.commands.mcp.arguments import _req_strict_bool
from proofline.commands.mcp.check import request_for, workload_fields
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.physical import CONSTRAINTS
from proofline.commands.mcp.schema import _b, _s
from proofline.commands.mcp.semantic import fields
from proofline.config import effective_settings

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR

_LIMIT: NumericFields = NumericFields("diff", max_regression_pct="fail_on_regression")
_LINK: tuple[str, ...] = ("entry", "inputs", "members", "bindings", "input_spec")


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("diff")
    props: dict[str, Any] = {**fields(), **workload_fields("diff", policy)}
    model: dict[str, Any] = props.pop("target")
    for suffix in ("a", "b"):
        props[f"target_{suffix}"] = model
        props[f"constraints_{suffix}"] = CONSTRAINTS
        for key in _LINK:
            props[f"{key}_{suffix}"] = props[key]
    return {
        "description": "Compare two models or inline Semantic IR images and devices. Each side can override shared bindings. Counterfactual mode attributes changes across all four pairings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **props, "constraints": CONSTRAINTS,
                "gpu_a": _s(default=policy["gpu"]),
                "gpu_b": _s(default=policy.get("gpu_b")),
                "counterfactual": _b(default=False),
                **_LIMIT.schema(policy),
            },
            "not": {"anyOf": [
                {"required": ["gpu_a", "constraints"]}, {"required": ["gpu_a", "constraints_a"]},
                {"required": ["constraints", "constraints_a"]}, {"required": ["gpu_b", "constraints_b"]},
            ]},
            "required": ["target_a", "target_b"],
            "additionalProperties": False,
        },
    }


def _side(args: dict[str, Any], suffix: str) -> dict[str, Any]:
    values: dict[str, Any] = {key: args[key] for key in (*_LINK, "dtype", "quant", "prompt_len", "gen_len", "batch_size", "as_decoder") if key in args}
    if suffix == "a" and "constraints" in args:
        if "constraints_a" in args:
            raise ValueError("Supply either constraints or constraints_a")
        values["constraints"] = args["constraints"]
    for key in ("target", "gpu", "constraints", *_LINK):
        if f"{key}_{suffix}" in args:
            values[key] = args[f"{key}_{suffix}"]
    if "target" not in values:
        raise ValueError(f"'target_{suffix}' is required")
    return values


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.analysis import CheckRequest, diff
    from proofline.presentation.reporting import format_diff_markdown

    policy: dict[str, Any] = effective_settings("diff")
    baseline: CheckRequest = request_for(_side(args, "a"), policy, section="diff")
    default_gpu: str | ConstraintIR = (
        policy.get("gpu_b") or baseline.gpu if isinstance(baseline.gpu, str) else baseline.gpu
    )
    candidate: CheckRequest = request_for(_side(args, "b"), policy, section="diff", default_gpu=default_gpu)
    report: dict[str, Any] = diff(
        baseline, candidate, include_gpu=True, counterfactual=_req_strict_bool(args, "counterfactual", False),
        **_LIMIT.decode(args, policy),
    ).report
    return {**report, "markdown": format_diff_markdown(report)}
