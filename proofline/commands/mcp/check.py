"""MCP adapter for the shared check application."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_int,
)
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _b, _i, _ns, _s
from proofline.commands.mcp.semantic import fields, read
from proofline.config import effective_settings

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.analysis import CheckRequest


_WORKLOADS: dict[str, NumericFields] = {
    name: NumericFields(name, "prompt_len", "gen_len", "batch_size") for name in ("check", "diff")
}


def workload_fields(section: str, policy: dict[str, Any]) -> dict[str, Any]:
    """Keep single-target and paired checks on the same measurement surface."""
    workload: dict[str, Any] = _WORKLOADS[section].schema(policy)
    workload["prompt_len"]["description"] = "New prompt tokens T."
    workload["gen_len"]["description"] = (
        "Output tokens; 0 selects prefill only for LLM and GGUF targets."
    )
    return {
        "input_spec": _s(
            "PyTorch input spec e.g. '1,256,512' or '1,512:long'", default=policy["input"]
        ),
        "dtype": _s(default=policy["dtype"]),
        **workload,
        "context_len": _i(
            1,
            desc="Full context S (default T); a decoder reuses S - T cached tokens before generation",
        ),
        "quant": _s(default=policy["quant"]),
        "kv_dtype": _ns("Decoder or GGML KV cache format"),
        "lm_head_dtype": _ns("Decoder output projection weight format"),
        "embed_dtype": _ns("Decoder input embedding weight format"),
        "as_decoder": _b(
            "Use generation metrics for a linked source decoder, including any cached prefix",
            default=False,
        ),
    }


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("check")
    return {
        "description": (
            "Zero-GPU latency, VRAM and bottleneck check for a saved Semantic IR, PyTorch model spec ('file.py:Class(k=v)' or "
            "'torch.nn:Linear(4096,4096)'), local HuggingFace config.json/dir, LLM preset, .gguf, or .onnx file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                **fields(),
                "constraints": CONSTRAINTS,
                "advise": _b(default=False),
                "backward": _b(default=False),
                "stages": _b(default=False),
                **workload_fields("check", policy),
                "gpu": _s(
                    "Single GPU preset (e.g. 'h200', 'rtx5090_measured') or profile .json",
                    default=policy["gpu"],
                ),
                "formal_z3": _b(default=False),
            },
            "required": ["target"],
            **EXCLUSIVE_TARGET,
            "additionalProperties": False,
        },
    }


def request_for(
    args: dict[str, Any],
    policy: dict[str, Any],
    *,
    section: str,
    default_gpu: str | GPU | DeviceSelection | ConstraintIR | None = None,
) -> CheckRequest:
    from proofline.host.analysis import CheckRequest

    subject = read(args)
    input_spec: str | None = _opt_nonempty_str(args, "input_spec")
    if subject is not None and input_spec is not None:
        if "inputs" in args:
            raise ValueError("Supply either inputs or input_spec for a saved Semantic IR")
        subject = subject.bind(inputs=[input_spec])
    selected: str | GPU | DeviceSelection | ConstraintIR = (
        default_gpu
        if default_gpu is not None and "gpu" not in args and "constraints" not in args
        else selector(args, policy["gpu"])
    )
    return CheckRequest(
        target=subject or _req_nonempty_str(args, "target"),
        gpu=selected,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        input_spec=None if subject is not None else input_spec or policy.get("input"),
        **_WORKLOADS[section].decode(args, policy),
        context_len=_req_strict_int(args, "context_len", 1, min_val=1)
        if "context_len" in args
        else None,
        quant=_req_nonempty_str(args, "quant", policy["quant"]),
        kv_dtype=_opt_nonempty_str(args, "kv_dtype"),
        lm_head_dtype=_opt_nonempty_str(args, "lm_head_dtype"),
        embed_dtype=_opt_nonempty_str(args, "embed_dtype"),
        formal_z3=_req_strict_bool(args, "formal_z3", False),
        as_decoder=_req_strict_bool(args, "as_decoder", False),
        advise=_req_strict_bool(args, "advise", False),
        backward=_req_strict_bool(args, "backward", False),
    )


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.analysis import check

    request: CheckRequest = request_for(args, effective_settings("check"), section="check")
    stages: bool = _req_strict_bool(args, "stages", False)
    return check(request).payload(stages=stages)
