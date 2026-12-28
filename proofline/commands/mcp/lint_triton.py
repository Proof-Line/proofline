"""MCP schema and request adapter for proofline_lint_triton."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import _req_nonempty_str, _req_strict_bool
from proofline.commands.mcp.inspection import (
    IR_DEPENDENCIES,
    launch,
    properties,
    region_args,
)
from proofline.commands.mcp.physical import EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _s
from proofline.config import effective_settings


def description() -> dict[str, Any]:

    policy: dict[str, Any] = effective_settings("lint_triton")
    return {
        "description": "Static pre-GPU Roofline, SM-wave fill, SMEM limit, and coalescing linter for a @triton.jit kernel ('file.py:kernel_fn').",
        "inputSchema": {
            "type": "object",
            **EXCLUSIVE_TARGET,
            "properties": {
                **properties(),
                "target": _s("'file.py:kernel_fn' or 'module:kernel_fn'"),
                "gpu": _s(default=policy["gpu"]),
                "dtype": _s(default=policy["dtype"]),
            },
            "required": ["target"],
            "dependentRequired": IR_DEPENDENCIES,
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.inspection import triton_target
    from proofline.evidence.triton_lint import lint_triton_kernel
    from proofline.host.analysis import _parse_single_gpu_spec

    policy: dict[str, Any] = effective_settings("lint_triton")

    target = _req_nonempty_str(args, "target")
    binding = region_args(args)
    gpu_spec = selector(args, policy["gpu"])
    dtype = (
        _req_nonempty_str(args, "dtype", policy["dtype"])
        if "dtype" in args or not binding
        else None
    )
    gpu = (
        _parse_single_gpu_spec(gpu_spec, command="proofline_lint_triton")
        if isinstance(gpu_spec, str)
        else gpu_spec
    )
    fn = triton_target(target, _req_strict_bool(args, "static_source", False))
    return lint_triton_kernel(
        fn,
        **launch(args),
        dtype=dtype,
        gpu=gpu,
        **binding,
    )
