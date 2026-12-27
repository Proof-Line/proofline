"""Rank graph or GGUF advice on the same captured workload as check."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import _req_strict_bool
from proofline.commands.mcp.check import request_for, workload_fields
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET
from proofline.commands.mcp.schema import _b, _ns
from proofline.commands.mcp.semantic import fields
from proofline.config import effective_settings


def _policy() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("check")
    analysis: dict[str, Any] = effective_settings("analysis")
    policy.update({k: analysis[k] for k in ("gpu", "dtype")})
    policy["input"] = None
    return policy


def description() -> dict[str, Any]:
    policy: dict[str, Any] = _policy()
    inline: dict[str, Any] = effective_settings("check")
    return {
        "description": "Rank optimization actions and savings for a Semantic IR, PyTorch model or .gguf.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **fields(),
                **workload_fields("check", policy),
                "input_spec": _ns("Required for PyTorch module targets (e.g. '1,256,512')"),
                "gpu": _ns(default=policy["gpu"]),
                "constraints": CONSTRAINTS,
                "dtype": _ns(default=policy["dtype"]),
                "include_backward": _b(default=False),
            },
            "required": ["target"],
            "if": {"properties": {"target": {"type": "string"}}},
            "then": {
                "if": {"properties": {"target": {"pattern": r"\.[gG][gG][uU][fF]\s*$"}}},
                "then": {"properties": {"include_backward": {"const": False}}},
                "else": {"required": ["input_spec"]},
            },
            "else": {"properties": {key: _ns(default=inline[key]) for key in ("gpu", "dtype")}},
            **EXCLUSIVE_TARGET,
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.graph.trace import report_error
    from proofline.host.analysis import CheckRequest, CheckResult, check

    # Preserve the standalone live advisor's defaults. An inline program
    # asks for the same waterfall as check --from ir --advise.
    policy: dict[str, Any] = (
        effective_settings("check") if isinstance(args.get("target"), dict) else _policy()
    )
    request: CheckRequest = request_for(
        {**args, "advise": True, "backward": _req_strict_bool(args, "include_backward", False)},
        policy,
        section="check",
    )
    if (
        isinstance(request.target, str)
        and not request.target.lower().endswith(".gguf")
        and not request.input_spec
    ):
        raise ValueError("'input_spec' is required for PyTorch advise targets")
    result: CheckResult = check(request)
    if result.advice is None:
        raise ValueError(
            report_error(result.report) or "The selected graph requires a complete trace for advice"
        )
    return result.advice
