"""Reconcile observations with a pinned semantic or live prediction."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _opt_str_or_map,
    _req_nonempty_str,
    _req_strict_bool,
)
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _b, _i, _ns, _s
from proofline.commands.mcp.semantic import IMAGE, fields, read
from proofline.config import effective_settings
from proofline.host.ir import SemanticInput, physical

_HARDWARE: dict[str, str] = {
    "ncu_csv": "Nsight Compute CSV",
    "sass_dump": "cuobjdump/nvdisasm SASS",
    "inductor_cache": "TorchInductor debug or Triton cache",
    "ptxas_log": "ptxas --verbose log",
}
_SELECTORS: tuple[str, ...] = ("launch_id", "launch_seq", "report_segment")
_WORKLOAD: dict[str, Any] = {
    "batch_size": _i(1),
    "prompt_len": _i(1),
    "context_len": _i(
        1, desc="Full context S including the newly supplied prompt tokens T"
    ),
    "gen_len": _i(0),
    "quant": _ns(),
    "kv_dtype": _ns(),
    "lm_head_dtype": _ns(),
    "embed_dtype": _ns(),
    "as_decoder": _b(),
    "region": {"anyOf": [_i(0), _ns()]},
    "trace": {
        "anyOf": [
            _ns("Chrome trace path"),
            {"type": "object", "required": ["traceEvents"]},
        ]
    },
    "n_steps_in_trace": _i(1),
    "benchmark": {"anyOf": [_ns("Paired report path"), {"type": "object"}]},
    "side": _s(enum=["baseline", "candidate"]),
    "eval_mode": _b(default=True),
    "inductor_code": _ns("TorchInductor output_code.py or debug directory"),
}


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("analysis")
    return {
        "description": (
            "Reconcile a semantic prediction with a profiler trace, paired benchmark, "
            "Inductor code, or hardware artifacts. Also accepts live PyTorch selectors "
            "and standalone hardware evidence."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                **fields(),
                "ir": IMAGE,
                **_WORKLOAD,
                "input_spec": _ns("Required for a live target"),
                "gpu": _ns(default=policy["gpu"]),
                "constraints": CONSTRAINTS,
                "dtype": _ns(default=policy["dtype"]),
                **{
                    k: {"anyOf": [_ns(desc), {"type": "object"}]}
                    for k, desc in _HARDWARE.items()
                },
                "target_kernel_name": _ns(
                    "Bind a kernel symbol in a multi-kernel dump"
                ),
                "launch_id": {"anyOf": [_ns(), _i()]},
                "launch_seq": _i(0),
                "report_segment": _i(0),
            },
            **EXCLUSIVE_TARGET,
            "oneOf": [
                {"required": ["trace"]},
                {"required": ["benchmark"]},
                {"required": ["inductor_code"]},
                {"anyOf": [{"required": [k]} for k in _HARDWARE]},
            ],
            "if": {
                "anyOf": [
                    {"required": ["ir"]},
                    {"required": ["target"], "properties": {"target": IMAGE}},
                ]
            },
            "then": {
                "not": {
                    "anyOf": [
                        {"required": ["input_spec"]},
                        {"required": ["ir", "target"]},
                    ]
                }
            },
            "else": {
                "dependentRequired": {
                    "target": ["input_spec"],
                    "input_spec": ["target"],
                },
                "not": {"anyOf": [{"required": [k]} for k in _WORKLOAD]},
            },
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    if "target" in args and "ir" in args:
        raise ValueError("Supply the semantic image as target or ir, once")
    subject: SemanticInput | None = read(args, "ir" if "ir" in args else "target")
    policy: dict[str, Any] = effective_settings(
        "gap" if subject is not None else "analysis"
    )
    target = selector(args, policy["gpu"])
    dtype: str = _req_nonempty_str(args, "dtype", policy["dtype"])
    artifacts: dict[str, Any] = {
        k: _opt_str_or_map(args, k, raw_text=True) for k in _HARDWARE if k in args
    }
    if "ncu_csv" not in artifacts and any(k in args for k in _SELECTORS):
        raise ValueError("Launch selectors require ncu_csv")
    selectors: dict[str, Any] = {k: args[k] for k in _SELECTORS if k in args}
    selectors["target_kernel_name"] = _opt_nonempty_str(args, "target_kernel_name")
    if subject is not None:
        from proofline.evidence.semantic import analyze_gap

        if "input_spec" in args:
            raise ValueError("Bind the semantic target using inputs")
        options: dict[str, Any] = {k: args[k] for k in _WORKLOAD if k in args}
        for key in ("trace", "benchmark"):
            if key in args:
                options[key] = _opt_str_or_map(args, key)
        for key in (
            "quant",
            "kv_dtype",
            "lm_head_dtype",
            "embed_dtype",
            "inductor_code",
            "side",
        ):
            if key in args:
                options[key] = _req_nonempty_str(args, key)
        options["as_decoder"] = _req_strict_bool(args, "as_decoder", False)
        return analyze_gap(
            subject, target, dtype=dtype, **options, **artifacts, **selectors
        )

    from proofline.evidence.hw_evidence import reconcile_hardware_evidence

    if not artifacts or any(k in args for k in _WORKLOAD):
        raise ValueError(
            "Supply hardware artifacts or an inline Semantic IR with evidence"
        )
    model: str | None = _opt_nonempty_str(args, "target")
    input_spec: str | None = _opt_nonempty_str(args, "input_spec")
    if (model is None) != (input_spec is None):
        raise ValueError(
            "target and input_spec must be provided together in proofline_reconcile"
        )
    with physical(target) as device:
        if device.count != 1:
            raise ValueError("proofline_reconcile requires one target device")
        plan: dict[str, Any] | None = None
        if model is not None and input_spec is not None:
            from proofline.compiler.optimizer import optimize_module
            from proofline.host.models import _instantiate_model, parse_input_spec

            inp = parse_input_spec(input_spec, default_dtype=dtype)
            _, mod = _instantiate_model(model, meta_init=True)
            plan = optimize_module(
                mod, inp, gpu=device.gpu, dtype=dtype, depth="kernel"
            )
        report = reconcile_hardware_evidence(
            plan, device=device.gpu, **artifacts, **selectors
        )
        if "constraints" in args:
            report["constraint_revision"] = device.revision
        return report
