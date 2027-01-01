"""
fx_triton_codegen -- General PyTorch FX Fused-Subgraph to Runnable Triton Code Generator (Zero-GPU).

Checks a live evaluation sample against a private FX trace,
partitions its graph into acyclic fused executable kernel groups across 4 concrete lowering
families, applies optional per-layer mixed-precision schedules from `accuracy_pareto`,
emits AST-verified `@triton.jit` kernels + launchers + CUDA Graph runner + full stitched
`run_fused_module(...)`, estimates unfused vs fused HBM traffic and launch reductions, and
optionally checks the selected groups in a PyTorch CPU FP32 simulation.

Zero-NumPy and lazy-`torch` safe: importing this module does not import `torch` or `numpy`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any

from proofline._native.codegen import (
    MAX_ELEMENTS,
    fx_target_restriction,
)
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline.compiler.forge.common import _maxnreg, _requested_registers
from proofline.compiler.lowering.gemm import (
    _bind_gemm_tiles,
    _emit_gemm_epilogue_kernel,
)
from proofline.compiler.lowering.module import (
    _emit_combined_module,
    _emit_fx_expr_for_node,
)
from proofline.compiler.lowering.parity import _verify_cpu_semantic_parity
from proofline.compiler.lowering.partition import (
    KernelProgram,
    _node_fx_inputs,
    partition_program,
    reference_group,
)
from proofline.compiler.lowering.patterns import _extract_sample_args, _node_tensor_meta
from proofline.compiler.lowering.pointwise import _emit_pointwise_dag_kernel
from proofline.compiler.lowering.precision import (
    _extract_layer_precision_map,
    _resolve_group_precision,
)
from proofline.compiler.lowering.reduction import _emit_rowwise_reduction_kernel
from proofline.compiler.lowering.traffic import _estimate_group_hbm_and_launches
from proofline.compiler.lowering.types import (
    LOWERING_PATTERNS,
    _check_ast_valid,
    _prod,
    _resolve_dtype,
    _safe_ident,
)
from proofline.config import effective_settings
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.optimization.problem import ObservationContract
from proofline.scheduling.defaults import kernel_target


def _describe_group_ops(group: Mapping[str, Any], prec: Mapping[str, Any]) -> list[str]:
    pat = group["pattern"]
    if pat == "fused_gemm_epilogue":
        g = group["gemm"]
        ops: list[str] = [f"{g['kind']}:{g['module_name']}" if g["module_name"] else str(g["kind"])]
        if g["bias_kind"] is not None:
            ops.append("bias_add")
        ops.extend(str(st["desc"]["op"]) for st in group["epilogue"])
        if prec.get("fuse_fp8_epilogue"):
            ops.append("fp8_quant_1x128")
        return ops
    if pat == "fused_rowwise_reduction":
        r = group["reduction"]
        ops = []
        if group["residual_node"] is not None:
            ops.append("residual_add")
        base = f"{r['red_kind']}:{r['module_name']}" if r["module_name"] else f"{r['red_kind']}{'_decomposed' if r['decomposed'] else ''}"
        ops.append(base)
        ops.extend(str(st["desc"]["op"]) for st in group["epilogue"])
        return ops
    if pat == "fused_pointwise_dag":
        return [str(group["pw_descs"][n]["op"]) for n in group["nodes"]]
    node = group["node"]
    tgt = getattr(node.target, "__name__", str(node.target))
    return [f"{node.op}:{tgt}"]


def _bind_launch(group: dict[str, Any], constraints: ConstraintIR) -> None:
    pattern: str = group["pattern"]
    if pattern == "unfused_fallback":
        return
    # A fresh result can still be a view of a private allocation, e.g. a
    # batched Linear on some Torch versions. Only group exits must expose it.
    if any(node.meta.get("proofline_is_view") for node in group["out_nodes"]):
        raise ValueError("A dense output allocation cannot preserve a sampled view")
    # Geometry is pinned at every launcher port. Bound reads and writes,
    # including an outer-product output larger than either operand.
    for node in group["nodes"]:
        for value in (node, *node.all_input_nodes):
            shape, _ = _node_tensor_meta(value)
            if shape is None or not 0 < _prod(shape) <= MAX_ELEMENTS:
                raise ValueError("Group outside the dense i32 indexing domain")
    precision: dict[str, Any] = group["precision"]
    product: bool = pattern == "fused_gemm_epilogue"
    restriction: str = fx_target_restriction(
        constraints, precision["dtype"], product, bool(precision["allow_tf32"]),
        precision["fuse_fp8_epilogue"],
    )
    if restriction:
        raise ValueError(f"{constraints.arch}: {restriction}")
    requested: int | None = _requested_registers("schedule")
    if product:
        if requested is not None or constraints.limits.max_registers_per_thread < 255:
            # Empty searches still deserve the ABI diagnostic rather than
            # a generic absence of candidates.
            _maxnreg(constraints, 1, requested)
        group["launches"], group["sample_dispatch"] = _bind_gemm_tiles(
            group["gemm"], precision, constraints
        )
        group["register_limits"] = {
            key: _maxnreg(constraints, launch.warps, requested)
            for key, launch in group["launches"].items()
        }
        return
    from proofline._native.codegen import fx_vector_launch

    if pattern == "fused_pointwise_dag":
        family: str = "pointwise"
        extent: int = _prod(group["shape"])
        rows: int = 0
    elif pattern == "fused_rowwise_reduction":
        reduction: dict[str, Any] = group["reduction"]
        family, extent, rows = reduction["red_kind"], reduction["hidden_dim"], reduction["rows"]
    else:
        return
    block, warps, candidates, adjustment = fx_vector_launch(constraints, family, extent, rows, requested)
    group["launch"] = block, warps
    group["maxnreg"] = _maxnreg(constraints, warps, requested)
    group["vector_domain"] = {"candidates": candidates, "adjustment": adjustment or None}


def _launch_report(group: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the sample route separately from the launcher's live dtype domain."""
    if "launches" in group:
        return {
            "launches": {
                key: {
                    "m": tile.m, "n": tile.n, "k": tile.k, "warps": tile.warps,
                    "stages": tile.stages, "group_m": tile.group_m,
                    "maxnreg": group["register_limits"][key],
                }
                for key, tile in group["launches"].items()
            },
            "sample_dispatch": group["sample_dispatch"],
        }
    route: str = "reference" if group["pattern"] == "unfused_fallback" else "triton"
    sample: dict[str, Any] = {"dtype": str(_node_tensor_meta(group["out_node"])[1]), "route": route}
    if "launch" in group:
        sample["block"], sample["warps"] = group["launch"]
        sample["maxnreg"] = group["maxnreg"]
        return {"sample_dispatch": sample, "vector_domain": group["vector_domain"]}
    if "fallback_reason" in group:
        return {"fallback_reason": group["fallback_reason"], "sample_dispatch": sample}
    return {"sample_dispatch": sample}


def lower_fx_module_to_triton(
    model: Any,
    sample_input: Any,
    gpu: GPU | str | ConstraintIR | None = None,
    *,
    dtype: str | None = None,
    mixed_precision_plan: Mapping[str, Any] | None = None,
    max_rel_error: float | None = None,
    fuse_fp8_epilogue: bool = False,
    verify_cpu: bool = True,
    check_entry: ObservationContract | None = None,
) -> dict[str, Any]:
    """Trace an FX-compatible PyTorch `nn.Module`, partition into fused Triton kernels, and verify on CPU.

    Parameters
    ----------
    model : torch.nn.Module
        FX-traceable PyTorch module (weights are never mutated).
    sample_input : torch.Tensor | Sequence[torch.Tensor]
        Live sample tensor(s), or a positive integer shape for a seeded CPU FP32 example.
    gpu : GPU | str | ConstraintIR
        Target physical snapshot, GPU record or preset (default: `defaults.forge.fx_gpu`).
    dtype : str
        Default activation/compute precision (`"bf16"`, `"fp16"`, `"fp32"`, `"fp8_block"`, etc.).
    mixed_precision_plan : Mapping[str, Any] | None
        Optional output of `solve_mixed_precision_pareto(...)`, a single solution dict, or a
        direct `{layer_name: precision_override}` mapping applied per lowered kernel.
    max_rel_error : float | None
        Optional relative error budget; when provided and `mixed_precision_plan` is None,
        automatically invokes `solve_mixed_precision_pareto` when Linear/Conv layers exist.
    fuse_fp8_epilogue : bool
        If True, emits a fused blockwise 1x128 FP8 E4M3 scale+clamp+cast epilogue on GEMM kernels.
    verify_cpu : bool
        Request a separate CPU FP32 simulation of the selected groups, not a Triton run.
        Capture is always checked on the original evaluation bindings.
    check_entry : ObservationContract | None
        Opt in to running the emitted entry from this trusted live model twice
        on private evaluation bindings. Requires Triton. Inspect generated_execution
        for kernel coverage separately from group simulation and eager fallback.
    """
    from proofline.host.kernels import forge_ir

    cap: ConstraintIR = kernel_target(
        effective_settings("forge")["fx_gpu"] if gpu is None else gpu, caller="fx_triton_codegen"
    )
    return forge_ir(
        None, cap, "fx_codegen", live=LiveModule(model, sample_input, check_entry),
        dtype=dtype, mixed_precision_plan=mixed_precision_plan, max_rel_error=max_rel_error,
        fuse_fp8_epilogue=fuse_fp8_epilogue, verify_cpu=verify_cpu,
    )


@dataclass(frozen=True, slots=True)
class LiveModule:
    model: Any
    sample_input: Any
    check_entry: ObservationContract | None = None

    def __post_init__(self) -> None:
        if self.check_entry is not None and not isinstance(self.check_entry, ObservationContract):
            raise TypeError("check_entry requires an ObservationContract")


@dataclass(frozen=True, slots=True)
class KernelInvocation:
    """Region plus concrete evidence and state binding capabilities for one invocation."""
    program: KernelProgram
    dtype: str
    identity: dict[str, Any]
    precision_subject: Any
    verify: Callable[[Sequence[dict[str, Any]]], dict[str, Any]]
    samples: Any = None
    axes: Mapping[str, Any] | None = None


def bind_live(live: LiveModule, cap: ConstraintIR, dtype: str | None) -> KernelInvocation:
    import torch.nn as nn

    from proofline._revision import revision as _revision
    from proofline.compiler.fx_capture import capture_for_analysis
    from proofline.compiler.lowering._live import _pl_module_signature
    from proofline.host.ir import workload_revision

    model, sample_input = live.model, live.sample_input
    base_dtype: str = _resolve_dtype(effective_settings("forge")["dtype"] if dtype is None else dtype, cap)
    if not isinstance(model, nn.Module):
        raise ValueError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    raw_args = _extract_sample_args(sample_input)
    gm = capture_for_analysis(model, raw_args)
    signature = _pl_module_signature(model, assume_eval=True)
    # An unsupported live configuration always delegates to the caller's module.
    program = replace(KernelProgram.capture(gm), module_signature=signature or "")
    # The live dialect binds state by path. Value bytes and runtime object
    # identities do not participate in a structural workload revision.
    semantic: str = _revision("fx", {
        "graph": gm.code,
        "modules": {name: (type(mod).__qualname__, mod.extra_repr(), mod.training)
                    for name, mod in gm.named_modules() if name},
    })
    binding: str = _revision("binding", {
        "inputs": [(tuple(t.shape), str(t.dtype), tuple(t.stride()), t.storage_offset(), str(t.device))
                   for t in raw_args],
        "state": {key: (tuple(t.shape), str(t.dtype)) for key, t in
                  (*gm.named_parameters(), *gm.named_buffers())},
    })
    identity: dict[str, Any] = {
        "semantic_revision": semantic, "binding_revision": binding,
        "workload_revision": workload_revision(semantic, binding, dtype=base_dtype, eval_mode=True),
        "capture": gm.meta["proofline_capture"],
        "module_signature": signature,
        "deployment_authorized": False,
    }
    return KernelInvocation(
        program, base_dtype, identity, model,
        verify=lambda groups: _verify_cpu_semantic_parity(model, gm, raw_args, groups),
        samples=raw_args[0] if len(raw_args) == 1 else raw_args,
    )


def lower_program(
    program: KernelProgram,
    cap: ConstraintIR,
    base_dtype: str,
    *,
    precision_subject: Any,
    samples: Any = None,
    axes: Mapping[str, Any] | None = None,
    mixed_precision_plan: Mapping[str, Any] | None = None,
    max_rel_error: float | None,
    fuse_fp8_epilogue: bool,
    verify_cpu: bool,
    verify: Callable[[Sequence[dict[str, Any]]], dict[str, Any]],
) -> dict[str, Any]:
    """Plan precision and lower one ordered region with optional execution capabilities."""
    _strict_bool(fuse_fp8_epilogue, "fuse_fp8_epilogue")
    _strict_bool(verify_cpu, "verify_cpu")
    if max_rel_error is not None:
        max_rel_error = _strict_float(max_rel_error, "max_rel_error", min_val=0.0, exclusive_min=True)
    plan: Mapping[str, Any] | None = mixed_precision_plan
    if plan is None and max_rel_error is not None and any(
        op.opcode in ("linear", "conv2d", "matmul", "addmm") for op in program.operations.values()
    ):
        from proofline.discovery.accuracy_pareto import solve_mixed_precision_pareto

        with ExitStack() as calibration:
            if samples is not None:
                from proofline.experiments.measurement.oracle import snapshot_call
                from proofline.experiments.measurement.runtime import preserve_rng

                # A calibration forward must not seed the parity experiment.
                calibration.enter_context(preserve_rng())
                precision_subject, samples = snapshot_call(precision_subject, samples)
                precision_subject.eval()
            try:
                plan = solve_mixed_precision_pareto(
                    precision_subject, samples, gpu=cap, max_rel_error=max_rel_error,
                    error_budgets=[max_rel_error], verify_end_to_end_cpu=samples is not None,
                    **(axes or {}),
                )
            except ValueError:
                # Functional products need not correspond to calibratable module layers.
                if samples is None:
                    raise
    precision, summary = _extract_layer_precision_map(plan, max_rel_error)
    if plan:
        for layer in plan.get("layers", ()):
            if isinstance(layer, Mapping) and layer.get("layer") in precision:
                for site in layer.get("site_ids", ()):
                    precision[f"site{site}"] = precision[layer["layer"]]
    return _lower_partition(
        program, partition_program(program), cap, base_dtype, precision, summary,
        max_rel_error, fuse_fp8_epilogue, verify if verify_cpu else None,
    )


def _lower_partition(
    program: KernelProgram,
    partition: Sequence[dict[str, Any]],
    cap: ConstraintIR,
    base_dtype: str,
    layer_prec_map: Mapping[str, Mapping[str, Any]],
    mp_summary: Mapping[str, Any] | None,
    eps_budget: float | None,
    fuse_fp8_epilogue: bool,
    verify: Callable[[Sequence[dict[str, Any]]], dict[str, Any]] | None,
) -> dict[str, Any]:
    """Bind the physical implementation once, regardless of graph frontend."""
    nodes: list[Any] = program.nodes

    def precision(group: Mapping[str, Any]) -> dict[str, Any]:
        return _resolve_group_precision(
            group.get("module_names") or (),
            [node.name for node in group["nodes"]],
            base_dtype,
            layer_prec_map,
            constraints=cap,
            fuse_fp8_epilogue=fuse_fp8_epilogue,
            is_gemm=group["pattern"] == "fused_gemm_epilogue",
            is_reduction=group["pattern"] == "fused_rowwise_reduction",
            max_rel_error=eps_budget,
        )

    # Bind launches before assigning kernel IDs. A declined group expands
    # to its original framework operations, including external epilogue uses.
    groups: list[dict[str, Any]] = []
    for group in partition:
        group["precision"] = precision(group)
        try:
            _bind_launch(group, cap)
        except (ValueError, OverflowError) as issue:
            for node in group["nodes"]:
                original: dict[str, Any] = reference_group(node)
                original["precision"] = precision(original)
                original["fallback_reason"] = str(issue)
                groups.append(original)
        else:
            groups.append(group)

    # Emit kernels, validate ASTs, and account HBM/launches
    kernel_entries: list[dict[str, Any]] = []
    emitted_records: list[dict[str, Any]] = []
    total_unfused_b = 0.0
    total_fused_b = 0.0
    total_unfused_k = 0
    total_fused_k = 0
    pattern_counts: dict[str, int] = {p: 0 for p in LOWERING_PATTERNS}
    any_mp_applied = False
    any_fp8_fused = False

    for idx, g in enumerate(groups):
        pat = g["pattern"]
        pattern_counts[pat] = pattern_counts.get(pat, 0) + 1
        kid = f"k{idx}_{pat}"
        fx_node_names = [n.name for n in g["nodes"]]
        prec: dict[str, Any] = g["precision"]
        if prec["source"] == "mixed_precision_plan":
            any_mp_applied = True
        if prec["fuse_fp8_epilogue"]:
            any_fp8_fused = True

        if pat == "fused_gemm_epilogue":
            em = _emit_gemm_epilogue_kernel(g, kid, cap, prec)
            code_str = em["standalone_code"]
        elif pat == "fused_rowwise_reduction":
            em = _emit_rowwise_reduction_kernel(g, kid, cap, prec)
            code_str = em["standalone_code"]
        elif pat == "fused_pointwise_dag":
            em = _emit_pointwise_dag_kernel(g, kid, cap, prec)
            code_str = em["standalone_code"]
        else:
            node = g["node"]
            vmap = {inp: _safe_ident(inp.name, prefix="v_") for inp in _node_fx_inputs(node)}
            fallback_expr = _emit_fx_expr_for_node(node, vmap)
            in_params = ", ".join(["model", *vmap.values()])
            code_str = (
                f'"""Unfused fallback step ({kid} | {node.op}:{node.target})."""\n'
                "import torch\nimport torch.nn.functional as F\n\n"
                "def _get_attr(mod, target):\n"
                "    obj = mod\n"
                "    for atom in target.split('.'):\n"
                "        obj = getattr(obj, atom)\n"
                "    return obj\n\n"
                f"def run_{kid}({in_params}):\n"
                f"    return {fallback_expr}\n"
            )
            em = {"standalone_code": code_str, "kernel_and_launcher_code": "", "launcher_name": f"run_{kid}"}

        ast_ok, ast_err = _check_ast_valid(code_str)
        u_b, f_b, u_k, f_k = _estimate_group_hbm_and_launches(g, prec, cap, program)
        saved_b = max(0.0, u_b - f_b)
        total_unfused_b += u_b
        total_fused_b += f_b
        total_unfused_k += u_k
        total_fused_k += f_k

        out_sh, _ = _node_tensor_meta(g["out_node"])
        emitted_records.append({**em, "kernel_id": kid})
        kernel_entries.append(
            {
                "kernel_id": kid,
                **_launch_report(g),
                "pattern": pat,
                "fused_ops": _describe_group_ops(g, prec),
                "fx_nodes": fx_node_names,
                "module_names": list(g.get("module_names") or ()),
                "output_shape": list(out_sh) if out_sh is not None else [],
                "triton_code": code_str,
                "ast_valid": ast_ok,
                "ast_error": ast_err,
                "precision_config": prec,
                "hbm_unfused_bytes": int(round(u_b)),
                "hbm_fused_bytes": int(round(f_b)),
                "hbm_saved_bytes": int(round(saved_b)),
                "unfused_kernel_count": int(u_k),
                "fused_kernel_count": int(f_k),
            }
        )

    unfused_hbm_mb = total_unfused_b / 1e6
    fused_hbm_mb = total_fused_b / 1e6
    hbm_saved_mb = max(0.0, unfused_hbm_mb - fused_hbm_mb)
    hbm_red_x = (total_unfused_b / total_fused_b) if total_fused_b > 0.0 else 1.0
    launch_red_x = (float(total_unfused_k) / float(total_fused_k)) if total_fused_k > 0 else 1.0

    summary: dict[str, Any] = {
        "n_fx_nodes": len([n for n in nodes if n.op not in ("placeholder", "get_attr", "output")]),
        "n_groups": len(groups),
        "n_triton_kernels": sum(1 for k in kernel_entries if k["pattern"] != "unfused_fallback"),
        "n_fallback_ops": pattern_counts.get("unfused_fallback", 0),
        "pattern_counts": pattern_counts,
        "unfused_kernels": int(total_unfused_k),
        "fused_kernels": int(total_fused_k),
        "launch_reduction_x": round(launch_red_x, 4),
        "unfused_hbm_mb": round(unfused_hbm_mb, 6),
        "fused_hbm_mb": round(fused_hbm_mb, 6),
        "hbm_saved_mb": round(hbm_saved_mb, 6),
        "hbm_reduction_x": round(hbm_red_x, 4),
        "all_kernels_ast_valid": all(k["ast_valid"] for k in kernel_entries),
        "combined_ast_valid": True,
        "mixed_precision_applied": any_mp_applied,
        "fp8_epilogue_fused": any_fp8_fused,
    }

    combined_code = _emit_combined_module(
        nodes, groups, emitted_records, cap, base_dtype, summary,
        module_signature=program.module_signature,
    )
    comb_ok, comb_err = _check_ast_valid(combined_code)
    summary["combined_ast_valid"] = comb_ok
    if comb_err is not None:
        summary["combined_ast_error"] = comb_err

    if verify is not None:
        parity = verify(groups)
        parity_verified = isinstance(parity, Mapping) and parity.get("verified") is True
        provenance = (
            "FX_TRITON_CODEGEN+CPU_FP32_VERIFIED"
            if parity_verified
            else "FX_TRITON_CODEGEN+CPU_PARITY_FAILED"
        )
    else:
        parity = {
            "verified": None,
            "max_abs_diff": None,
            "rms_rel_err": None,
            "n_groups_verified": 0,
            "skipped": True,
        }
        provenance = "FX_TRITON_CODEGEN"

    result: dict[str, Any] = {
        "kind": "fx_triton_codegen",
        "device": cap.profile.name,
        "constraint_revision": cap.revision(),
        "arch": cap.arch,
        "dtype": base_dtype,
        "unfused_kernels": summary["unfused_kernels"],
        "fused_kernels": summary["fused_kernels"],
        "launch_reduction_x": summary["launch_reduction_x"],
        "unfused_hbm_mb": summary["unfused_hbm_mb"],
        "fused_hbm_mb": summary["fused_hbm_mb"],
        "hbm_reduction_x": summary["hbm_reduction_x"],
        "combined_ast_valid": comb_ok,
        "kernels": kernel_entries,
        "combined_code": combined_code,
        "summary": summary,
        "cpu_semantic_parity": parity,
        "mixed_precision_summary": mp_summary,
        "provenance": provenance,
    }
    return _sanitize_json(result)


def format_fx_codegen_report(report: Mapping[str, Any]) -> str:
    """Render a concise human-readable summary of `lower_fx_module_to_triton(...)` output."""
    s = report.get("summary") or {}
    p = report.get("cpu_semantic_parity") or {}
    lines: list[str] = [
        f"Proofline FX->Triton Codegen | gpu={report.get('device')} ({report.get('arch')}) | dtype={report.get('dtype')}",
        (
            f"  Kernels: {s.get('unfused_kernels', 0)} -> {s.get('fused_kernels', 0)} "
            f"({float(s.get('launch_reduction_x', 1.0)):.2f}x launch reduction) | "
            f"HBM: {float(s.get('unfused_hbm_mb', 0.0)):.4f} -> {float(s.get('fused_hbm_mb', 0.0)):.4f} MB "
            f"({float(s.get('hbm_reduction_x', 1.0)):.2f}x reduction, saved {float(s.get('hbm_saved_mb', 0.0)):.4f} MB)"
        ),
        (
            f"  AST Valid: kernels={'PASS' if s.get('all_kernels_ast_valid') else 'FAIL'} | "
            f"combined={'PASS' if s.get('combined_ast_valid') else 'FAIL'} | "
            f"mixed_precision={'yes' if s.get('mixed_precision_applied') else 'no'} | "
            f"fp8_epilogue={'yes' if s.get('fp8_epilogue_fused') else 'no'}"
        ),
    ]
    if p.get("skipped"):
        lines.append("  CPU Semantic Parity: SKIPPED")
    else:
        status = "VERIFIED" if p.get("verified") else "FAILED"
        lines.append(
            f"  CPU Semantic Parity: {status} "
            f"(max_abs_diff={p.get('max_abs_diff')}, rms_rel_err={p.get('rms_rel_err')}, "
            f"groups={p.get('n_groups_verified', 0)})"
        )
    execution = report.get("generated_execution")
    if execution:
        details = execution["details"]
        lines.append(
            f"  Generated entry: {execution['kind']} ({details['basis']}, "
            f"{details['verdict']}, calls={details['checked_calls']}, "
            f"all kernels exercised={details['all_kernels_exercised']})"
        )
    kernels = report.get("kernels") or []
    if kernels:
        lines.append("  Lowered Kernels:")
        for k in kernels:
            pc = k.get("precision_config") or {}
            ops_txt = " -> ".join(k.get("fused_ops") or [])
            saved_kb = float(k.get("hbm_saved_bytes", 0)) / 1e3
            prec_txt = (
                f"{pc.get('dtype', '?')}"
                f"{'/fp16acc' if not pc.get('fp32_accum', True) else ''}"
                f"{'/fastSFU' if pc.get('fast_math_sfu') else ''}"
                f"{'/FP8ep' if pc.get('fuse_fp8_epilogue') else ''}"
            )
            lines.append(
                f"    - {k.get('kernel_id')} [{k.get('pattern')}] | {ops_txt} | "
                f"prec={prec_txt} | saved={saved_kb:.2f} KB | ast={'ok' if k.get('ast_valid') else 'ERR'}"
            )
    return "\n".join(lines)
