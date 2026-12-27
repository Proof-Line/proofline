"""Plan a saved program or publish source on the server filesystem."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_int,
)
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.planning import workload, workload_fields
from proofline.commands.mcp.schema import _b, _i, _ns, _s
from proofline.commands.mcp.semantic import IMAGE, fields, read
from proofline.config import effective_settings
from proofline.config.export import CHOICES

_NUMBERS: NumericFields = NumericFields("compile", "atol", "rtol")
_BUDGET: NumericFields = NumericFields("compile", "memory_budget_mb")
_IR_CHOICES: dict[str, tuple[str, ...]] = {
    "dispatch": ("static", "multiversion", "adaptive"),
    "cost_model": ("auto", "legacy", "ktier"),
}
SAVED_FIELDS: dict[str, Any] = {
    "project_root": _ns("Matching checkout for editing the original source"),
    "emit_kernels": _ns("Directory for backend kernels and their site manifest"),
    "decode_steps": _i(1),
    "frozen": _b(default=False),
    **{key: _s(enum=list(choices)) for key, choices in _IR_CHOICES.items()},
}


def publication_fields() -> dict[str, Any]:
    """The same saved-program publication controls apply to optimize and compile."""
    policy: dict[str, Any] = effective_settings("compile")
    return {
        **SAVED_FIELDS,
        "emit_source": _ns("Write a source project or a lifted-state tensor package"),
        "emit_patch": _ns("Output file for a unified source diff"),
        "dynamic": _b(default=policy["dynamic"]),
        "profile": {
            "type": "object",
            "description": "Workload shape distribution and dispatch costs",
        },
        "rewrite_policy": _ns("Named policy from catalogs.rewrites"),
        "chain_objective": _s("Matrix-chain ranking", enum=["work", "target"]),
        **{
            key: _s(enum=list(choices), default=policy[key])
            for key, choices in CHOICES.items()
        },
        **_NUMBERS.schema(policy),
    }


def publication_options(args: dict[str, Any], *, saved: bool) -> dict[str, Any]:
    if "profile" in args and not isinstance(args["profile"], dict):
        raise ValueError("profile must be an object")
    policy: dict[str, Any] = effective_settings("compile")
    options: dict[str, Any] = {
        "emit_source": _opt_nonempty_str(args, "emit_source"),
        "emit_patch": _opt_nonempty_str(args, "emit_patch"),
        "dynamic": _req_strict_bool(args, "dynamic", policy["dynamic"]),
        "profile": args.get("profile"),
        **_NUMBERS.decode(args, policy),
    }
    for key, choices in (CHOICES | _IR_CHOICES).items():
        if key in args:
            value: str = _req_nonempty_str(args, key)
            if value not in choices:
                raise ValueError(f"{key} must be one of {choices}")
            options[key] = value
        elif key in CHOICES:
            options[key] = policy[key]
    if "chain_objective" in args:
        objective: str = _req_nonempty_str(args, "chain_objective")
        if objective not in ("work", "target"):
            raise ValueError("chain_objective must be work or target")
        options["chain_objective"] = objective
    if saved:
        options.update(
            project_root=_opt_nonempty_str(args, "project_root"),
            emit_kernels=_opt_nonempty_str(args, "emit_kernels"),
            frozen=_req_strict_bool(args, "frozen", False),
        )
        if "decode_steps" in args:
            options["decode_steps"] = _req_strict_int(
                args, "decode_steps", 1, min_val=1
            )
    return options


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("compile")
    return {
        "description": (
            "Compile an inline Semantic IR against saved constraints, optionally emitting kernels, "
            "an executable package or project edits. Live PyTorch selectors require an export destination."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                **fields(),
                **workload_fields(),
                **publication_fields(),
                **_BUDGET.schema(policy),
                "source_ir": IMAGE,
                "input_spec": _ns(
                    "Live tensor input shape or typed specifications",
                    default=policy["input"],
                ),
                "gpu": _ns(default=policy["gpu"]),
                "constraints": CONSTRAINTS,
                "dtype": _ns(default=policy["dtype"]),
            },
            "required": ["target"],
            **EXCLUSIVE_TARGET,
            "if": {"properties": {"target": {"type": "object"}}},
            "then": {
                "not": {
                    "anyOf": [
                        {"required": ["input_spec"]},
                        {"required": ["source_ir"]},
                    ]
                }
            },
            "else": {
                "anyOf": [{"required": ["emit_source"]}, {"required": ["emit_patch"]}],
                "not": {
                    "anyOf": [
                        {"required": [key]}
                        for key in (
                            *SAVED_FIELDS,
                            *workload_fields(),
                            "entry",
                            "inputs",
                            "members",
                            "bindings",
                        )
                    ]
                },
            },
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.compilation import compile_model
    from proofline.host.ir import SemanticInput

    subject: SemanticInput | None = read(args)
    policy: dict[str, Any] = effective_settings("compile")
    options: dict[str, Any] = publication_options(args, saved=subject is not None)
    if subject is not None:
        if "input_spec" in args:
            raise ValueError("Use inputs to bind shapes on an inline Semantic IR target")
        if "source_ir" in args:
            raise ValueError(
                "source_ir accompanies a live selector; target already contains an image"
            )
        options.update(workload(args))
    else:
        if args.keys() & (SAVED_FIELDS.keys() | workload_fields().keys()):
            raise ValueError("Saved-program options require an inline Semantic IR target")
        if "source_ir" in args and not isinstance(args["source_ir"], dict):
            raise ValueError("source_ir must be an inline Semantic IR object")
        if options["emit_source"] is None and options["emit_patch"] is None:
            raise ValueError("supply emit_source or emit_patch")
        options.update(
            input_spec=_opt_nonempty_str(args, "input_spec") or policy["input"],
            source_ir=args.get("source_ir"),
        )
    return compile_model(
        subject if subject is not None else _req_nonempty_str(args, "target"),
        selector(args, policy["gpu"]),
        dtype=_opt_nonempty_str(args, "dtype"),
        rewrite_policy=_opt_nonempty_str(args, "rewrite_policy"),
        **_BUDGET.decode(args, policy),
        **options,
    )
