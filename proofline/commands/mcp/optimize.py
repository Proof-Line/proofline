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
from proofline.commands.mcp.compile import publication_fields, publication_options
from proofline.commands.mcp.physical import EXCLUSIVE_TARGET
from proofline.commands.mcp.planning import (
    GraphPlan,
    graph_input,
    graph_plan,
    properties,
)
from proofline.commands.mcp.schema import _BWD_GATE, _b, _i, _s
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
    publication: dict[str, Any] = publication_fields()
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
            **graph_input(*publication),
            **EXCLUSIVE_TARGET,
            **_BWD_GATE,
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.compiler.optimizer import optimize_module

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
    if not saved and args.keys() & publication_fields().keys():
        raise ValueError(
            "Use proofline_compile for live source publication or supply an inline Semantic IR"
        )
    request: GraphPlan = graph_plan(args, policy, "proofline_optimize")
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
        from proofline.compiler.semantic import optimize_ir

        publication: dict[str, Any] = publication_options(args, saved=True)
        if "mode" not in args and (request.include_backward or not request.eval_mode):
            publication["mode"] = "training"
        if "eval_mode" not in args:
            options["eval_mode"] = publication["mode"] == "inference"
        return optimize_ir(
            request.model,
            request.gpu,
            batch_size=request.batch_size,
            prompt_len=request.prompt_len,
            context_len=request.context_len,
            rewrite_policy=_opt_nonempty_str(args, "rewrite_policy"),
            **options,
            **publication,
        )
    return optimize_module(request.model, request.inputs, gpu=request.gpu, **options)
