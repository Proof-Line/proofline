"""MCP schema and request adapter for proofline_forge."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from proofline.commands.kernel_inputs import (
    kernel_fields,
    mcp_kernel_input,
    site_options,
)
from proofline.commands.mcp.arguments import (
    _materialize_fx_inputs,
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, device
from proofline.commands.mcp.schema import (
    _FORGE_FAM_ENUM,
    _LAUNCH_MODE_ENUM,
    _OBJ,
    _RED_OP_ENUM,
    _act_branch,
    _b,
    _i,
    _n,
    _ns,
    _s,
)
from proofline.config import effective_settings
from proofline.host.kernels import forge_ir
from proofline.scheduling.microkernel import MICROKERNEL_FAMILIES

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("forge")
    region: dict[str, Any] = kernel_fields()
    entry: dict[str, Any] = kernel_fields(whole=True)
    properties: dict[str, Any] = {
        **region,
        **entry,
        "action": _s(enum=list(_ACTIONS)),
        "gpu": _ns(default=policy["gpu"]),
        "constraints": CONSTRAINTS,
        "kernel_est_us": _n(0.0),
        "kernel_floor_us": _n(gt=0.0),
        "measured_us": _n(gt=0.0),
        "num_kernels_in_chain": _i(1, default=policy["kernels"]),
        "static_shapes": _b(default=True),
        "has_host_sync": _b(default=False),
        "homogeneous_batch_launches": _b(default=False),
        "can_fuse_megakernel": _b(default=False),
        "smem_union_kb": _n(0.0),
        "regs_union": _i(1, 512),
        "family": _s(enum=_FORGE_FAM_ENUM),
        "dtype": _ns(default=policy["dtype"]),
        "backend": _s(enum=["triton", "cuda"], default=policy["backend"]),
        "include_launch_wrapper": _b(default=True),
        "max_regs_per_thread": _i(1, 255, default=policy["max_regs"]),
        "max_workspace_bytes": _i(
            0, desc="Limit split workspace before ranking (0 selects schedules without workspace)."
        ),
        "m": _i(1),
        "n": _i(1),
        "k": _i(1),
        "batch": _i(1),
        "num_q_heads": _i(1),
        "num_kv_heads": _i(1),
        "q_len": _i(1),
        "kv_len": _i(1),
        "head_dim": _i(1),
        "causal": _b(),
        "causal_alignment": _s(enum=["top_left", "bottom_right"]),
        "gated_mlp": _b(),
        "routing_counts": {"type": "array", "items": _i(0)},
        "op_kind": _s(enum=_RED_OP_ENUM),
        "num_rows": _i(1),
        "hidden_dim": _i(1),
        "recurrent_steps": _i(2, 256),
        "num_experts": _i(1),
        "total_tokens": _i(1),
        "top_k_experts": _i(1),
        "ffn_dim": _i(1),
        "skew_factor": _n(1.0),
        "current_launch_mode": _s(enum=_LAUNCH_MODE_ENUM),
        "target_efficiency": _n(0.1, 1.0),
        "ptx_source": _ns(),
        "ptxas_log": _ns(),
        "ncu_csv": _ns(),
        "sass_dump": _ns(),
        "error_report": _OBJ,
        "bench_report": _OBJ,
        "schedule_hint": _OBJ,
        "input_shape": _ns("Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'"),
        "max_rel_error": _n(
            gt=0.0, desc="Optional relative error budget for automatic mixed-precision planning"
        ),
        "fuse_fp8_epilogue": _b("Fuse blockwise FP8 quantization epilogue into GEMM kernels", default=False),
        "verify_cpu": _b("Verify lowered fused execution sequence against FP32 module on CPU", default=True),
        "out_path": _ns("Optional output file path to write combined runnable Triton Python module"),
        "microkernel_family": _s(enum=list(MICROKERNEL_FAMILIES)),
        "compare_gpus": {"type": "array", "items": _ns(), "minItems": 1},
        "phase": _s(enum=["training", "inference"]),
        "emit_sfu_offload": _b(default=True),
        "sfu_max_abs_err": _n(gt=0.0),
        "top_k": _i(1, 32, default=5),
        "source_path": _ns("Path to CUDA/HIP/Metal/Triton kernel source file to audit"),
        "source_code": _ns("Inline CUDA/HIP/Metal/Triton kernel source code to audit"),
        "filename": _ns("Optional virtual filename hint for language detection"),
    }

    return {
        "description": (
            "Launch-aware executable kernel synthesizer, multi-vendor microkernel planner & source auditor: "
            "compare 6 dispatch regimes ('launch'), synthesize AST-verified Triton/CUDA scaffolds ('scaffold'), "
            "lower PyTorch FX modules ('fx_codegen'), run closed-loop evidence mutations ('iterate'), "
            "derive cross-vendor/cross-gen fragment & multi-stage pipeline contracts with 0-SFU Estrin offload ('microkernel'), "
            "or statically audit a CUDA/HIP/Metal/Triton kernel against Constraint IR ('audit_kernel')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": ["action"],
            **EXCLUSIVE_TARGET,
            "allOf": [
                _act_branch(
                    "launch",
                    properties,
                    [
                        *region,
                        "dtype",
                        "kernel_est_us",
                        "gpu",
                        "constraints",
                        "num_kernels_in_chain",
                        "static_shapes",
                        "has_host_sync",
                        "homogeneous_batch_launches",
                        "can_fuse_megakernel",
                        "smem_union_kb",
                        "regs_union",
                    ],
                    extra={"anyOf": [{"required": ["kernel_est_us"], "not": {"required": ["dtype"]}}, {"required": ["ir"]}]},
                ),
                _act_branch(
                    "scaffold",
                    properties,
                    [
                        *region,
                        "family",
                        "gpu",
                        "constraints",
                        "dtype",
                        "backend",
                        "include_launch_wrapper",
                        "static_shapes",
                        "max_regs_per_thread",
                        "max_workspace_bytes",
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
                        "gated_mlp",
                        "routing_counts",
                        "out_path",
                        "op_kind",
                        "num_rows",
                        "hidden_dim",
                        "recurrent_steps",
                        "num_experts",
                        "total_tokens",
                        "top_k_experts",
                        "ffn_dim",
                        "skew_factor",
                    ],
                    req=["family"],
                ),
                _act_branch(
                    "iterate",
                    properties,
                    [
                        *region,
                        "dtype",
                        "kernel_floor_us",
                        "gpu",
                        "constraints",
                        "measured_us",
                        "current_launch_mode",
                        "num_kernels_in_chain",
                        "static_shapes",
                        "homogeneous_batch_launches",
                        "can_fuse_megakernel",
                        "target_efficiency",
                        "ptx_source",
                        "ptxas_log",
                        "ncu_csv",
                        "sass_dump",
                        "error_report",
                        "bench_report",
                        "schedule_hint",
                    ],
                    extra={"anyOf": [{"required": ["kernel_floor_us"], "not": {"required": ["dtype"]}}, {"required": ["ir"]}]},
                ),
                _act_branch(
                    "fx_codegen",
                    properties,
                    [
                        *entry,
                        "input_shape",
                        "gpu",
                        "constraints",
                        "dtype",
                        "max_rel_error",
                        "fuse_fp8_epilogue",
                        "verify_cpu",
                        "out_path",
                    ],
                    req=["target"],
                    extra={
                        "if": {"properties": {"target": {"type": "string"}}},
                        "then": {"required": ["input_shape"]},
                        "else": {"not": {"required": ["input_shape"]}},
                    },
                ),
                _act_branch(
                    "microkernel",
                    properties,
                    [
                        *region,
                        "microkernel_family",
                        "gpu",
                        "constraints",
                        "compare_gpus",
                        "dtype",
                        "batch",
                        "num_q_heads",
                        "q_len",
                        "kv_len",
                        "head_dim",
                        "causal",
                        "causal_alignment",
                        "op_kind",
                        "phase",
                        "emit_sfu_offload",
                        "sfu_max_abs_err",
                        "top_k",
                    ],
                    extra={"anyOf": [{"required": ["microkernel_family"]}, {"required": ["ir"]}]},
                ),
                _act_branch(
                    "audit_kernel",
                    properties,
                    [
                        *region,
                        "source_path",
                        "source_code",
                        "filename",
                        "microkernel_family",
                        "gpu",
                        "constraints",
                        "dtype",
                        "batch",
                        "num_q_heads",
                        "q_len",
                        "kv_len",
                        "head_dim",
                        "causal",
                        "causal_alignment",
                        "op_kind",
                        "phase",
                    ],
                    extra={"oneOf": [{"required": ["source_path"]}, {"required": ["source_code"]}]},
                ),
            ],
            "additionalProperties": False,
        },
    }


def _query(args: dict[str, Any], target: GPU | ConstraintIR, **params: Any) -> dict[str, Any]:
    subject, workload = mcp_kernel_input(args)
    if subject is None and "dtype" in args and args["action"] in ("launch", "iterate"):
        raise ValueError("dtype requires ir for chain pricing")
    if subject is not None:
        if "dtype" in args:
            params["dtype"] = _req_nonempty_str(args, "dtype")
        params = site_options(params, set(args))
    return forge_ir(subject, target, args["action"], **workload, **params)


def _launch(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("forge")
    if "kernel_est_us" not in args and "ir" not in args:
        raise ValueError("proofline_forge(launch) requires 'kernel_est_us'")
    return _query(
        args, target,
        kernel_est_us=_req_strict_float(args, "kernel_est_us", 0.0, min_val=0.0)
        if "kernel_est_us" in args else None,
        num_kernels_in_chain=_req_strict_int(args, "num_kernels_in_chain", policy["kernels"], min_val=1),
        static_shapes=_req_strict_bool(args, "static_shapes", True),
        has_host_sync=_req_strict_bool(args, "has_host_sync", False),
        homogeneous_batch_launches=_req_strict_bool(args, "homogeneous_batch_launches", False),
        can_fuse_megakernel=_req_strict_bool(args, "can_fuse_megakernel", False),
        smem_union_kb=_req_strict_float(args, "smem_union_kb", 0.0, min_val=0.0)
        if "smem_union_kb" in args
        else None,
        regs_union=_req_strict_int(args, "regs_union", 1, min_val=1, max_val=512)
        if "regs_union" in args
        else None,
    )


def _scaffold(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("forge")
    fam: str = _req_nonempty_str(args, "family")
    counts: Any = args.get("routing_counts")
    if "routing_counts" in args and (
        not isinstance(counts, list)
        or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in counts)
    ):
        raise ValueError("routing_counts must be a JSON array of non-negative integers")
    return _query(
        args, target, family=fam,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        backend=_req_nonempty_str(args, "backend", policy["backend"]),
        include_launch_wrapper=_req_strict_bool(args, "include_launch_wrapper", True),
        static_shapes=_req_strict_bool(args, "static_shapes", True),
        max_regs_per_thread=_req_strict_int(
            args, "max_regs_per_thread", policy["max_regs"], min_val=1, max_val=255
        ) if "max_regs_per_thread" in args else None,
        max_workspace_bytes=_req_strict_int(args, "max_workspace_bytes", 0, min_val=0)
        if "max_workspace_bytes" in args
        else None,
        m=_req_strict_int(args, "m", policy["m"], min_val=1),
        n=_req_strict_int(args, "n", policy["n"], min_val=1),
        k=_req_strict_int(args, "k", policy["k"], min_val=1),
        batch=_req_strict_int(args, "batch", policy["batch"], min_val=1),
        num_q_heads=_req_strict_int(args, "num_q_heads", policy["heads"], min_val=1),
        num_kv_heads=_req_strict_int(args, "num_kv_heads", policy["kv_heads"], min_val=1),
        q_len=_req_strict_int(args, "q_len", policy["q_len"], min_val=1),
        kv_len=_req_strict_int(args, "kv_len", policy["kv_len"], min_val=1),
        head_dim=_req_strict_int(args, "head_dim", policy["head_dim"], min_val=1),
        causal=_req_strict_bool(args, "causal", True),
        causal_alignment=_req_nonempty_str(args, "causal_alignment", "bottom_right"),
        gated_mlp=_req_strict_bool(args, "gated_mlp", True),
        routing_counts=counts,
        op_kind=_req_nonempty_str(args, "op_kind", policy["op_kind"]),
        num_rows=_req_strict_int(args, "num_rows", policy["rows"], min_val=1),
        hidden_dim=_req_strict_int(args, "hidden_dim", policy["hidden"], min_val=1),
        recurrent_steps=_req_strict_int(args, "recurrent_steps", policy["steps"], min_val=2, max_val=256),
        num_experts=_req_strict_int(args, "num_experts", policy["experts"], min_val=1),
        total_tokens=_req_strict_int(args, "total_tokens", policy["tokens"], min_val=1),
        top_k_experts=_req_strict_int(args, "top_k_experts", policy["top_k_experts"], min_val=1),
        ffn_dim=_req_strict_int(args, "ffn_dim", policy["ffn"], min_val=1),
        skew_factor=_req_strict_float(args, "skew_factor", policy["skew"], min_val=1.0),
    )


def _iterate(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("forge")
    if "kernel_floor_us" not in args and "ir" not in args:
        raise ValueError("proofline_forge(iterate) requires 'kernel_floor_us'")
    for dict_k in ("error_report", "bench_report", "schedule_hint"):
        if dict_k in args and not isinstance(args[dict_k], dict):
            raise ValueError(f"{dict_k} must be an object if provided")
    for str_k in ("ptx_source", "ptxas_log", "ncu_csv", "sass_dump"):
        if str_k in args and (not isinstance(args[str_k], str) or not args[str_k].strip()):
            raise ValueError(f"{str_k} must be a non-empty string if provided")
    return _query(
        args, target,
        kernel_floor_us=_req_strict_float(args, "kernel_floor_us", 1.0, min_val=0.0, exclusive_min=True)
        if "kernel_floor_us" in args else None,
        measured_us=_req_strict_float(args, "measured_us", 1.0, min_val=0.0, exclusive_min=True)
        if "measured_us" in args
        else None,
        current_launch_mode=_req_nonempty_str(args, "current_launch_mode", policy["launch_mode"]),
        num_kernels_in_chain=_req_strict_int(args, "num_kernels_in_chain", policy["kernels"], min_val=1),
        static_shapes=_req_strict_bool(args, "static_shapes", True),
        homogeneous_batch_launches=_req_strict_bool(args, "homogeneous_batch_launches", False),
        can_fuse_megakernel=_req_strict_bool(args, "can_fuse_megakernel", False),
        target_efficiency=_req_strict_float(
            args, "target_efficiency", policy["target_eff"], min_val=0.1, max_val=1.0
        ),
        ptx_source=args.get("ptx_source"),
        ptxas_log=args.get("ptxas_log"),
        ncu_csv=args.get("ncu_csv"),
        sass_dump=args.get("sass_dump"),
        error_report=args.get("error_report"),
        bench_report=args.get("bench_report"),
        schedule_hint=args.get("schedule_hint"),
    )


def _fx_codegen(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    from proofline.cli import _instantiate_model

    policy: dict[str, Any] = effective_settings("forge")
    from proofline.compiler.fx_triton_codegen import LiveModule

    subject, workload = mcp_kernel_input(args, whole=True)
    options: dict[str, Any] = {
        "dtype": _req_nonempty_str(args, "dtype", policy["dtype"]),
        "max_rel_error": _req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True)
        if "max_rel_error" in args
        else None,
        "fuse_fp8_epilogue": _req_strict_bool(args, "fuse_fp8_epilogue", False),
        "verify_cpu": _req_strict_bool(args, "verify_cpu", True),
    }
    if subject is None:
        _lbl, mod = _instantiate_model(_req_nonempty_str(args, "target"), meta_init=False)
        ex_in = _materialize_fx_inputs(_req_nonempty_str(args, "input_shape"))
        options["live"] = LiveModule(mod, ex_in)
    else:
        if "input_shape" in args:
            raise ValueError("Use inputs to bind a semantic target instead of input_shape")
        options = site_options(options, set(args))
    return forge_ir(subject, target, "fx_codegen", **workload, **options)


def _microkernel(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("forge")
    fam: str | None = _opt_nonempty_str(args, "microkernel_family")
    if fam is None and "ir" not in args:
        raise ValueError("proofline_forge(microkernel) requires 'microkernel_family' or 'ir'")
    cmp_gpus = args.get("compare_gpus")
    if cmp_gpus is not None:
        if not isinstance(cmp_gpus, list) or not cmp_gpus or not all(isinstance(g, str) and g.strip() for g in cmp_gpus):
            raise ValueError("compare_gpus must be a non-empty array of device names")
    return _query(
        args,
        target,
        family=fam,
        compare_gpus=cmp_gpus,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        batch=_req_strict_int(args, "batch", 4, min_val=1),
        num_q_heads=_req_strict_int(args, "num_q_heads", 12, min_val=1),
        q_len=_req_strict_int(args, "q_len", 2048, min_val=1),
        kv_len=_req_strict_int(args, "kv_len", 2048, min_val=1) if "kv_len" in args else None,
        head_dim=_req_strict_int(args, "head_dim", 64, min_val=1),
        causal=_req_strict_bool(args, "causal", True),
        causal_alignment=_req_nonempty_str(args, "causal_alignment", "bottom_right"),
        op_kind=_opt_nonempty_str(args, "op_kind"),
        phase=_opt_nonempty_str(args, "phase"),
        emit_sfu_offload=_req_strict_bool(args, "emit_sfu_offload", True),
        sfu_max_abs_err=_req_strict_float(args, "sfu_max_abs_err", 5e-5, min_val=0.0, exclusive_min=True)
        if "sfu_max_abs_err" in args
        else None,
        top_k=_req_strict_int(args, "top_k", 5, min_val=1, max_val=32),
    )


def _audit_kernel(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    from pathlib import Path

    policy: dict[str, Any] = effective_settings("forge")
    src_path = _opt_nonempty_str(args, "source_path")
    src_code = _opt_nonempty_str(args, "source_code")
    if bool(src_path) == bool(src_code):
        raise ValueError("proofline_forge(audit_kernel) requires exactly one of 'source_path' or 'source_code'")
    source_obj: Path | str = Path(src_path) if src_path is not None else str(src_code)
    if isinstance(source_obj, Path) and not source_obj.is_file():
        raise ValueError(f"source_path not found: {src_path!r}")
    return _query(
        args,
        target,
        source=source_obj,
        family=_opt_nonempty_str(args, "microkernel_family"),
        filename=_opt_nonempty_str(args, "filename"),
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        batch=_req_strict_int(args, "batch", 4, min_val=1),
        num_q_heads=_req_strict_int(args, "num_q_heads", 12, min_val=1),
        q_len=_req_strict_int(args, "q_len", 2048, min_val=1),
        kv_len=_req_strict_int(args, "kv_len", 2048, min_val=1) if "kv_len" in args else None,
        head_dim=_req_strict_int(args, "head_dim", 64, min_val=1) if "head_dim" in args else None,
        causal=_req_strict_bool(args, "causal", True),
        causal_alignment=_req_nonempty_str(args, "causal_alignment", "bottom_right"),
        op_kind=_opt_nonempty_str(args, "op_kind"),
        phase=_opt_nonempty_str(args, "phase"),
    )


_ACTIONS: dict[str, Callable[[dict[str, Any], GPU | ConstraintIR], dict[str, Any]]] = {
    "launch": _launch,
    "scaffold": _scaffold,
    "iterate": _iterate,
    "fx_codegen": _fx_codegen,
    "microkernel": _microkernel,
    "audit_kernel": _audit_kernel,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    out_path = _opt_nonempty_str(args, "out_path")
    out_abs: str | None = None
    if out_path is not None:
        out_abs = os.path.abspath(out_path)
        if os.path.isdir(out_abs):
            raise ValueError(f"'out_path' points to an existing directory: {out_path!r}")
    action: str = _req_nonempty_str(args, "action")
    key: str = "fx_gpu" if action == "fx_codegen" else "gpu"
    with device(args, effective_settings("forge")[key], "proofline_forge") as target:
        report: dict[str, Any] = _ACTIONS[action](args, target)
    if out_abs is not None and report.get("combined_code", report.get("code")) is not None:
        parent = os.path.dirname(out_abs)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_abs, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(str(report.get("combined_code", report.get("code", ""))))
        report = {**report, "out_path": out_abs}
    return report
