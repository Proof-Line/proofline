"""Gemm for fx_triton_codegen."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Any

from proofline._native.codegen import (
    FxGemmSchedule,
    fx_gemm_schedule,
    fx_target_restriction,
)
from proofline.compiler.forge.common import _register_option
from proofline.compiler.forge.policy import TUNING, Tuning
from proofline.compiler.lowering.expressions import (
    _emit_cuda_graph_runner,
    _tensor_launch_args,
    _triton_pointwise_expr,
)
from proofline.compiler.lowering.patterns import _node_tensor_meta
from proofline.config import current_config
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.hardware.devices import GPU


def _launch_cache() -> Callable[[int, int, int, str, ConstraintIR, bool], FxGemmSchedule]:
    from proofline._native.gemm_search import FxGemmPlanner
    from proofline.scheduling.defaults import INHERIT, ScheduleDefaults
    from proofline.scheduling.layout_policy import LAYOUT
    from proofline.scheduling.policies import GemmPolicy, resolve_policy

    defaults: ScheduleDefaults = ScheduleDefaults()
    policy: GemmPolicy = resolve_policy(defaults.policy("gemm", INHERIT), GemmPolicy)
    max_regs: int = defaults.count("max_regs", INHERIT, "max_regs_per_thread")
    tuning: Tuning = TUNING["default"]

    @lru_cache(maxsize=128)
    def prepare(target: ConstraintIR, dtype: str) -> FxGemmPlanner:
        # Legacy explicit FX hints restrict the same axes as the query
        # policy, never replace an infeasible result with a fallback tile.
        pins: dict[str, Any] = {}
        if tuning.fx_tile != "derive":
            m, n, k = tuning.fx_tile
            pins.update(tiles=((m, n),), block_k=(k,))
        if tuning.fx_group_m != "derive":
            pins["group_m"] = (tuning.fx_group_m,)
        if tuning.fx_warps != "derive":
            pins["warps"] = (tuning.fx_warps,)
        if tuning.fx_stages != "derive":
            facts: dict[str, Any] = target.architecture_facts()
            asynchronous: bool = facts["has_cp_async"] or facts["has_tma"]
            pins["async_stages" if asynchronous else "sync_stages"] = (tuning.fx_stages,)
        for key, (value,) in pins.items():
            allowed = getattr(policy, key)
            if allowed != "derive" and value not in allowed:
                raise ValueError(f"FX {key}={value} is outside the GEMM policy")
        return FxGemmPlanner(target, dtype, replace(policy, **pins) if pins else policy, LAYOUT["shared_memory"])

    @lru_cache(maxsize=256)
    def launch(
        m: int, n: int, k: int, dtype: str, target: ConstraintIR, fp8: bool
    ) -> FxGemmSchedule:
        return fx_gemm_schedule(prepare(target, dtype), m, n, k, max_regs, fp8)

    return launch


def _choose_gemm_tile(
    m: int, n: int, k: int, dtype: str, dev: GPU | ConstraintIR, fp8_epilogue: bool
) -> FxGemmSchedule:
    return current_config().memoize(_launch_cache)(
        m, n, k, dtype, compile_constraints(dev), fp8_epilogue
    )


# Keys are physical pointer types, not quantization recipes. Packed
# precision plans may request a low-precision output while feeding a dot
# with the original floating-point inputs.
_POINTER_TYPES: dict[str, str] = {
    "fp16": "torch.float16",
    "bf16": "torch.bfloat16",
    "fp32": "torch.float32",
    "fp64": "torch.float64",
    "fp8": "torch.float8_e4m3fn",
}


def _bind_gemm_tiles(
    product: Mapping[str, Any], precision: Mapping[str, Any], target: ConstraintIR,
) -> tuple[dict[str, FxGemmSchedule], dict[str, str]]:
    requested: str = precision["dtype"]
    primary: str = {"tf32": "fp32", "fp16_accum": "fp16"}.get(requested, requested)
    observed: str = str(_node_tensor_meta(product["a_node"])[1])
    sampled: str = target.canonical_format(observed)
    fp8: bool = precision["fuse_fp8_epilogue"]
    launches: dict[str, FxGemmSchedule] = {}
    reason: str = ""
    # ShapeProp often uses FP32 even when deployment will pass BF16.
    # Price both independently; the epilogue owns the same scale width.
    for dtype in dict.fromkeys((primary, sampled)):
        if dtype not in _POINTER_TYPES:
            reason = f"No direct Triton GEMM pointer type for {dtype}"
            continue
        if dtype != "fp16" and not precision["fp32_accum"]:
            reason = f"FP16 accumulation requires FP16 operands, got {dtype}"
            continue
        if dtype != primary:
            reason = fx_target_restriction(target, dtype, True, bool(precision["allow_tf32"]), fp8)
            if reason:
                continue
        try:
            tile: FxGemmSchedule = _choose_gemm_tile(
                product["m"], product["n"], product["k"],
                requested if dtype == primary else dtype, target, fp8,
            )
        except (ValueError, OverflowError) as issue:
            if not launches:
                raise
            reason = str(issue)
            continue
        launches[_POINTER_TYPES[dtype]] = tile
    if not launches:
        raise ValueError(reason)
    sample: dict[str, str] = {"dtype": observed, "route": "triton"}
    if observed not in launches:
        sample.update(route="reference", reason=reason or "Input dtype outside the launch domain")
    return launches, sample


def _emit_gemm_epilogue_kernel(
    group: Mapping[str, Any],
    kernel_id: str,
    cap: ConstraintIR,
    prec: Mapping[str, Any],
) -> dict[str, Any]:
    g = group["gemm"]
    ep_steps: Sequence[Mapping[str, Any]] = group["epilogue"]
    fp32_accum = bool(prec["fp32_accum"])
    allow_tf32 = prec["allow_tf32"]
    fast_sfu = bool(prec["fast_math_sfu"])
    fp8_ep = bool(prec["fuse_fp8_epilogue"])
    eff_dtype = str(prec["dtype"])
    qmode = str(prec["quant_mode"])

    launches: dict[str, FxGemmSchedule] = group["launches"]
    tile: FxGemmSchedule = next(iter(launches.values()))
    # Triton promotes a double-precision dot to FP64. The accumulator
    # crossing the loop backedge must already have that type.
    acc_tl: str = "EP_TYPE" if fp32_accum else "tl.float16"
    dot_prec = ""
    if allow_tf32 is True:
        dot_prec = ", input_precision='tf32'"
    elif allow_tf32 is False or "torch.float32" in launches:
        # A captured FP32 alternate must not inherit Triton's implicit TF32
        # default when only the nominal low-precision variant was requested.
        dot_prec = ", input_precision='ieee'"

    has_bias = g["bias_kind"] is not None
    # Deduplicate external epilogue tensor inputs
    ext_tensors: list[tuple[Any, str, str]] = []  # (fx_node, bcast_kind, param_name)
    ext_node_to_param: dict[Any, tuple[str, str]] = {}
    for st in ep_steps:
        en = st["ext_node"]
        if en is not None and en not in ext_node_to_param:
            pname = f"ep{len(ext_tensors)}"
            ext_tensors.append((en, st["ext_bcast"], pname))
            ext_node_to_param[en] = (pname, st["ext_bcast"])

    # Build kernel signature
    sig_ptrs = ["a_ptr", "b_ptr"]
    if has_bias:
        sig_ptrs.append("bias_ptr")
    for _, _, pname in ext_tensors:
        sig_ptrs.append(f"{pname}_ptr")
    sig_ptrs.append("c_ptr")
    if fp8_ep:
        sig_ptrs.append("scale_ptr")

    sig_strides = ["stride_am", "stride_ak", "stride_bk", "stride_bn", "stride_cm", "stride_cn"]
    if fp8_ep:
        sig_strides.extend(["stride_sm", "stride_sn"])
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            sig_strides.extend([f"stride_{pname}_m", f"stride_{pname}_n"])

    ep_names = [st["desc"]["op"] for st in ep_steps]
    if fp8_ep:
        ep_names.append("fp8_quant_1x128")

    # Build epilogue body in registers
    ep_body: list[str] = []
    if has_bias:
        ep_body.append("    bias_val = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(EP_TYPE)")
        ep_body.append("    acc = acc.to(EP_TYPE) + bias_val[None, :]")
    elif ep_steps or fp8_ep:
        if not fp32_accum:
            ep_body.append("    acc = acc.to(EP_TYPE)")

    loaded_ext: set[str] = set()
    for st in ep_steps:
        en = st["ext_node"]
        ext_var = None
        if en is not None:
            pname, bcast = ext_node_to_param[en]
            ext_var = f"v_{pname}"
            if pname not in loaded_ext:
                loaded_ext.add(pname)
                if bcast == "same":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_m[:, None] * stride_{pname}_m "
                        f"+ offs_n[None, :] * stride_{pname}_n, mask=c_mask, other=0.0).to(EP_TYPE)"
                    )
                elif bcast == "last_dim":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_n, mask=n_mask, other=0.0).to(EP_TYPE)[None, :]"
                    )
                elif bcast == "row":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_m, mask=m_mask, other=0.0).to(EP_TYPE)[:, None]"
                    )
                else:
                    ep_body.append(f"    {ext_var} = tl.load({pname}_ptr).to(EP_TYPE)")

        desc = st["desc"]
        if desc["kind"] == "binary":
            if st["cur_side"] == "both":
                expr = _triton_pointwise_expr(desc, "acc", "acc", fast_math_sfu=fast_sfu)
            elif st["cur_side"] == "lhs":
                rhs_e = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                expr = _triton_pointwise_expr(desc, "acc", rhs_e, fast_math_sfu=fast_sfu)
            else:
                lhs_e = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                expr = _triton_pointwise_expr(desc, lhs_e, "acc", fast_math_sfu=fast_sfu)
        else:
            expr = _triton_pointwise_expr(desc, "acc", fast_math_sfu=fast_sfu)
        ep_body.append(f"    acc = {expr}  # fused {desc['op']}")

    # Store block (standard vs fused blockwise 1x128 FP8 scale+clamp+cast)
    store_lines: list[str] = []
    if fp8_ep:
        store_lines.extend(
            [
                "    # Fused blockwise 1x128 FP8 E4M3 quantization epilogue (scale + clamp + cast in registers)",
                "    acc_f32 = acc.to(tl.float32)",
                "    tile_amax = tl.maximum(tl.max(tl.where(c_mask, tl.abs(acc_f32), 0.0), axis=1, keep_dims=True), 1e-12)",
                "    fp8_scale = tile_amax / 448.0",
                "    acc_fp8 = tl.clamp(acc_f32 / fp8_scale, -448.0, 448.0).to(tl.float8e4nv)",
                "    tl.store(c_ptrs, acc_fp8, mask=c_mask)",
                "    scale_mask = m_mask & (pid_n < tl.cdiv(N, BLOCK_N))",
                "    tl.store(scale_ptr + offs_m * stride_sm + pid_n * stride_sn, tl.reshape(fp8_scale, (BLOCK_M,)), mask=scale_mask)",
            ]
        )
    else:
        store_lines.append("    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)")

    kfn = f"{kernel_id}_kernel"
    lfn = f"launch_{kernel_id}"
    runner_cls = f"{kernel_id.title().replace('_', '')}GraphRunner"

    # Launcher signature
    inputs = ["a", "b"]
    if has_bias:
        inputs.append("bias")
    inputs.extend(pname for _, _, pname in ext_tensors)
    l_args, resolve = _tensor_launch_args(inputs)
    if fp8_ep:
        l_args.append("return_fp8: bool = False")

    l_args.append("*, _defer: bool = False")
    # Reject unexpected pointer types before allocating outputs or invoking
    # Triton. The stitched runner can execute the original FX calls in place.
    accepted: str = ", ".join(launches)
    l_body: list[str] = [
        f"    if a.dtype is not b.dtype or a.dtype not in ({accepted},):",
        "        if _defer:",
        "            return None",
        f"        raise ValueError('Expected matching GEMM input tensors: {accepted}')",
        *resolve,
        "    orig_batch = a.shape[:-1]",
        "    K = a.shape[-1]",
        "    a_2d = a.reshape(-1, K).contiguous()",
        "    M = a_2d.shape[0]",
    ]
    if g["transpose_b"]:
        l_body.extend(
            [
                "    N = b.shape[0]",
                "    b_contig = b.contiguous()",
                "    stride_bk, stride_bn = b_contig.stride(1), b_contig.stride(0)",
            ]
        )
    else:
        l_body.extend(
            [
                "    N = b.shape[1]",
                "    b_contig = b.contiguous()",
                "    stride_bk, stride_bn = b_contig.stride(0), b_contig.stride(1)",
            ]
        )
    if has_bias:
        l_body.append("    bias_c = bias.contiguous()")

    call_args = ["a_2d", "b_contig"]
    if has_bias:
        call_args.append("bias_c")
    extra_stride_args: list[str] = []
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            l_body.append(f"    {pname}_c = {pname}.reshape(M, N).contiguous()")
            extra_stride_args.extend([f"{pname}_c.stride(0)", f"{pname}_c.stride(1)"])
        elif bcast == "last_dim":
            l_body.append(f"    {pname}_c = {pname}.reshape(N).contiguous()")
        elif bcast == "row":
            l_body.append(f"    {pname}_c = {pname}.reshape(M).contiguous()")
        else:
            l_body.append(f"    {pname}_c = {pname}.reshape(1).contiguous()")
        call_args.append(f"{pname}_c")

    if fp8_ep:
        l_body.extend(
            [
                "    c_fp8 = torch.empty((M, N), device=a.device, dtype=torch.float8_e4m3fn)",
                f"    n_scale_cols = triton.cdiv(N, {tile.n})",
                "    scales = torch.empty((M, n_scale_cols), device=a.device, dtype=torch.float32)",
            ]
        )
        call_args.extend(["c_fp8", "scales"])
        stride_call = [
            "a_2d.stride(0)",
            "a_2d.stride(1)",
            "stride_bk",
            "stride_bn",
            "c_fp8.stride(0)",
            "c_fp8.stride(1)",
            "scales.stride(0)",
            "scales.stride(1)",
            *extra_stride_args,
        ]
    else:
        l_body.append("    c = torch.empty((M, N), device=a.device, dtype=a.dtype)")
        call_args.append("c")
        stride_call = [
            "a_2d.stride(0)",
            "a_2d.stride(1)",
            "stride_bk",
            "stride_bn",
            "c.stride(0)",
            "c.stride(1)",
            *extra_stride_args,
        ]

    for index, (spelling, tile) in enumerate(launches.items()):
        indent: str = "    "
        if len(launches) > 1:
            l_body.append(f"    if a.dtype is {spelling}:" if index == 0 else "    else:")
            indent = "        "
        l_body.extend(
            [
                f"{indent}grid = (triton.cdiv(M, {tile.m}) * triton.cdiv(N, {tile.n}),)",
                f"{indent}{kfn}[grid](",
                f"{indent}    {', '.join(call_args)},",
                f"{indent}    M, N, K,",
                f"{indent}    {', '.join(stride_call)},",
                f"{indent}    BLOCK_M={tile.m}, BLOCK_N={tile.n}, BLOCK_K={tile.k}, GROUP_M={tile.group_m},",
                f"{indent}    num_warps={tile.warps}, num_stages={tile.stages}{_register_option(group['register_limits'][spelling])},",
                f"{indent})",
            ]
        )
    if fp8_ep:
        l_body.extend(
            [
                "    if return_fp8:",
                "        return c_fp8.reshape(*orig_batch, N), scales.reshape(*orig_batch, n_scale_cols)",
                f"    scale_exp = scales.repeat_interleave({tile.n}, dim=1)[:, :N]",
                "    return (c_fp8.to(torch.float32) * scale_exp).to(a.dtype).reshape(*orig_batch, N)",
            ]
        )
    else:
        l_body.append("    return c.reshape(*orig_batch, N)")

    quant_comment = f"    # quant_mode={qmode} | arch={cap.arch} | dtype={eff_dtype} | fp32_accum={fp32_accum} | allow_tf32={allow_tf32}"
    kernel_body_str = (
        f"@triton.jit\n"
        f"def {kfn}(\n"
        f"    {', '.join(sig_ptrs)},\n"
        f"    M, N, K,\n"
        f"    {', '.join(sig_strides)},\n"
        f"    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,\n"
        f"):\n"
        f"{quant_comment}\n"
        "    pid = tl.program_id(0)\n"
        "    num_pid_m = tl.cdiv(M, BLOCK_M)\n"
        "    num_pid_n = tl.cdiv(N, BLOCK_N)\n"
        "    num_pid_in_group = GROUP_M * num_pid_n\n"
        "    group_id = pid // num_pid_in_group\n"
        "    first_pid_m = group_id * GROUP_M\n"
        "    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)\n"
        "    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)\n"
        "    pid_n = (pid % num_pid_in_group) // group_size_m\n"
        "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        "    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)\n"
        "    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)\n"
        "    m_mask = offs_m < M\n"
        "    n_mask = offs_n < N\n"
        "    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak\n"
        "    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn\n"
        "    EP_TYPE: tl.constexpr = tl.float64 if a_ptr.dtype.element_ty == tl.float64 else tl.float32\n"
        f"    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype={acc_tl})\n"
        "    for kt in range(0, tl.cdiv(K, BLOCK_K)):\n"
        "        k_mask = (kt * BLOCK_K + offs_k) < K\n"
        "        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)\n"
        "        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)\n"
        f"        acc = tl.dot(a, b, acc=acc, out_dtype={acc_tl}{dot_prec})\n"
        "        a_ptrs += BLOCK_K * stride_ak\n"
        "        b_ptrs += BLOCK_K * stride_bk\n"
        "    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn\n"
        "    c_mask = m_mask[:, None] & n_mask[None, :]\n"
        + ("\n".join(ep_body) + "\n" if ep_body else "")
        + "\n".join(store_lines)
        + "\n"
    )

    launcher_str = f"def {lfn}({', '.join(l_args)}):\n" + "\n".join(l_body) + "\n"
    header = (
        f'"""Proofline FX->Triton Fused GEMM+Epilogue ({kernel_id} | {g["m"]}x{g["n"]}x{g["k"]} | '
        f'arch={cap.arch} | dtype={eff_dtype} | quant={qmode} | epilogue={ep_names})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
    )
    standalone_code = header + kernel_body_str + "\n" + launcher_str + "\n" + _emit_cuda_graph_runner(runner_cls)
    return {
        "standalone_code": standalone_code,
        "kernel_and_launcher_code": kernel_body_str + "\n" + launcher_str,
        "launcher_name": lfn,
        "ext_tensors": ext_tensors,
        "has_bias": has_bias,
        "fp8_epilogue": fp8_ep,
    }
