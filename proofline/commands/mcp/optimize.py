"""MCP schema and request adapter for proofline_optimize."""

from __future__ import annotations

from typing import Any, TypedDict

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _opt_raw_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_int,
)
from proofline.commands.mcp.compile import (
    SAVED_FIELDS,
    publication_fields,
    publication_options,
)
from proofline.commands.mcp.physical import EXCLUSIVE_TARGET
from proofline.commands.mcp.planning import (
    GraphPlan,
    graph_input,
    graph_plan,
    properties,
)
from proofline.commands.mcp.schema import _BWD_GATE, _b, _i, _s
from proofline.commands.mcp.semantic import IMAGE
from proofline.compiler.plans.policy import VALID_DEPTHS
from proofline.config import effective_settings


class _OptimizationArtifacts(TypedDict):
    ptx_source: str | None
    ptxas_log: str | None
    inductor_code: str | None
    trace_json: str | None
    ncu_csv: str | None
    sass_dump: str | None
    inductor_cache: str | None
    target_kernel_name: str | None


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("optimize")
    publication: dict[str, Any] = {**publication_fields(), "source_ir": IMAGE}
    forms: dict[str, Any] = graph_input(*SAVED_FIELDS)
    live, saved = forms["anyOf"]
    live["anyOf"] = [
        {"required": ["emit_source"]},
        {"required": ["emit_patch"]},
        {"not": {"anyOf": [{"required": [key]} for key in publication]}},
    ]
    saved["not"] = {
        "anyOf": [{"required": ["source_ir"]}, {"required": ["input_spec"]}]
    }
    return {
        "description": (
            "Analyze a live model or optimize an inline Semantic IR with optional source publication: tensor stride/layout/coalescing audit, "
            "SMEM 32-bank conflict & XOR-swizzle analysis, competitive GEMM tile/Split-K/Stream-K solver, "
            "independent counterfactual plan comparison, optional Z3 schedule certificates, PTX/ptxas/Inductor "
            "static audits, per-metric evidence provenance, and narrowed Triton autotune configs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                **properties(policy),
                **publication,
                "depth": _s(enum=list(VALID_DEPTHS), default=policy["depth"]),
                "top_k": _i(1, 20, default=policy["top_k"]),
                "emit_triton": _b(default=False),
                "use_z3": _b(default=False),
                "bench_report": {
                    "type": "object",
                    "description": "Inline paired benchmark for this baseline",
                },
                "ptx_source": _s(),
                "ptxas_log": _s(),
                "inductor_code": _s(),
                "trace_json": _s(),
                "ncu_csv": _s(
                    "Optional Nsight Compute CSV path or raw text for MEASURED counter reconciliation"
                ),
                "sass_dump": _s("Optional cuobjdump/nvdisasm SASS path or raw text"),
                "inductor_cache": _s(
                    "Optional TorchInductor / .triton/cache directory path"
                ),
                "target_kernel_name": _s(
                    "Optional kernel name to bind identity in NCU/SASS reconciliation"
                ),
            },
            **forms,
            **EXCLUSIVE_TARGET,
            **_BWD_GATE,
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.compiler.semantic import optimize_ir

    policy: dict[str, Any] = effective_settings("optimize")

    depth_norm = _req_nonempty_str(args, "depth", policy["depth"]).lower()
    if depth_norm not in VALID_DEPTHS:
        raise ValueError(f"depth must be one of {VALID_DEPTHS}")
    top_k = _req_strict_int(args, "top_k", policy["top_k"], min_val=1, max_val=20)
    emit_triton = _req_strict_bool(args, "emit_triton", False)
    use_z3 = _req_strict_bool(args, "use_z3", False)
    artifacts: _OptimizationArtifacts = {
        "ptx_source": _opt_raw_str(args, "ptx_source"),
        "ptxas_log": _opt_raw_str(args, "ptxas_log"),
        "inductor_code": _opt_raw_str(args, "inductor_code"),
        "trace_json": _opt_raw_str(args, "trace_json"),
        "ncu_csv": _opt_raw_str(args, "ncu_csv"),
        "sass_dump": _opt_raw_str(args, "sass_dump"),
        "inductor_cache": _opt_raw_str(args, "inductor_cache"),
        "target_kernel_name": _opt_raw_str(args, "target_kernel_name"),
    }
    if "bench_report" in args and not isinstance(args["bench_report"], dict):
        raise ValueError("bench_report must be a paired benchmark object")
    saved: bool = isinstance(args.get("target"), dict)
    exporting: bool = "emit_source" in args or "emit_patch" in args
    if saved and "source_ir" in args:
        raise ValueError("An inline target already supplies the semantic program")
    if not saved and args.keys() & SAVED_FIELDS.keys():
        raise ValueError("Saved-program options require an inline Semantic IR target")
    if not (saved or exporting) and args.keys() & (
        publication_fields().keys() | {"source_ir"}
    ):
        raise ValueError("Live source options require emit_source or emit_patch")

    publication: dict[str, Any] = {}
    output: str | None = None
    patch: str | None = None
    if saved or exporting:
        publication = publication_options(args, saved=saved)
        if "mode" not in args and (
            args.get("include_backward") or args.get("eval_mode") is False
        ):
            publication["mode"] = "training"
        publication["rewrite_policy"] = _opt_nonempty_str(args, "rewrite_policy")
        if "eval_mode" not in args:
            args = {**args, "eval_mode": publication["mode"] == "inference"}
        if not saved:
            output, patch = (
                publication.pop("emit_source"),
                publication.pop("emit_patch"),
            )
            if "source_ir" in args and not isinstance(args["source_ir"], dict):
                raise ValueError("source_ir must be an inline Semantic IR object")
            publication["source_ir"] = args.get("source_ir")
    request: GraphPlan = graph_plan(
        args,
        policy,
        "proofline_optimize",
        publication=publication if exporting and not saved else None,
    )
    options: dict[str, Any] = dict(
        dtype=request.dtype,
        bench_report=args.get("bench_report"),
        depth=depth_norm,
        top_k=top_k,
        eval_mode=request.eval_mode,
        include_backward=request.include_backward,
        recompute_policy=request.recompute_policy,
        memory_budget_mb=request.memory_budget_mb,
        max_regs_per_thread=request.max_regs_per_thread
        if "max_regs_per_thread" in args
        else None,
        emit_triton=emit_triton,
        use_z3=use_z3,
        **artifacts,
    )
    if saved:
        options.update(publication)
    result: dict[str, Any] = optimize_ir(
        request.model,
        request.gpu,
        example_input=request.inputs,
        include_source_plan=saved,
        batch_size=request.batch_size,
        prompt_len=request.prompt_len,
        context_len=request.context_len,
        **options,
    )
    if request.prepared is not None:
        result["source_export"] = request.prepared.export(output, patch=patch).as_dict()
    return result
