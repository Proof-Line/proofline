"""Matmul for kernel_forge."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from textwrap import indent
from typing import Any

from proofline.compiler.forge.common import _register_option
from proofline.compiler.forge.launches import _emit_cuda_graph_wrapper
from proofline.compiler.forge.policy import TUNING
from proofline.hardware.arch_specs import ArchCapability


def _gemm_configs(
    best: Mapping[str, Any],
    suggestions: Sequence[Mapping[str, Any]],
    overrides: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """One launcher has one workspace shape. Every autotune trial must fill it."""
    edits: Mapping[str, Any] = overrides or {}
    fields: dict[str, tuple[str, ...]] = {
        "BLOCK_SIZE_M": ("BLOCK_M",),
        "BLOCK_SIZE_N": ("BLOCK_N",),
        "BLOCK_SIZE_K": ("BLOCK_K",),
        "GROUP_SIZE_M": ("group_m", "GROUP_M"),
        "SPLIT_K": ("split_k", "SPLIT_K"),
        "num_warps": ("num_warps",),
        "num_stages": ("num_stages",),
    }
    changed: dict[str, int] = {
        key: int(edits[name])
        for key, names in fields.items()
        for name in names
        if edits.get(name) is not None
    }
    if changed or not best:
        # Only explicit starter edits may need placeholder values.
        template: dict[str, int] = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "SPLIT_K": 1,
            "num_warps": 4,
            "num_stages": 2,
        }
        return [{**template, **best.get("triton_config", {}), **changed}]
    selected: list[dict[str, Any]] = [
        dict(row) for row in suggestions if row["SPLIT_K"] == best["split_k"]
    ]
    return selected[: TUNING["default"].autotune_limit] or [dict(best["triton_config"])]


def _split_reduction(
    launch: str, split: int, limit: int | None, has_epilogue: bool
) -> str:
    """Keep the live partial planes within the bound, including on larger inputs."""
    allocate: str = (
        f"torch.empty(({split}, batch, M, N), device=a.device, dtype=torch.float32)"
    )
    if limit is None:
        return f"    c = {allocate}\n{launch}    c = c.sum(dim=0)\n"
    # Each output cell needs one FP32 value from each owner. Finish the
    # entire K reduction before reusing a slice; the K assignment is fixed.
    cells: int = limit // (split * 4)
    if not cells:
        return (
            '    raise ValueError("The edited Split-K cannot fit one FP32 '
            'partial per owner within the workspace limit")\n'
        )
    # An edited epilogue may need a full FP32 row (e.g. quantization).
    # Defer that program until all output rectangles have been assembled.
    dtype: str = "torch.float32" if has_epilogue else "a.dtype"
    return f"""    def reduce_block(a, b, c):
        batch, M, K = a.shape
        N = b.shape[-1]
{indent(launch, "    ")}        return c.sum(dim=0)

    # The planned shape runs in one grid. A larger live output reuses
    # the same storage across batches, then row and column rectangles.
    cells = {cells}
    if batch * M * N <= cells:
        c = reduce_block(a, b, {allocate})
    else:
        cols = min(N, cells)
        rows = min(M, cells // cols)
        samples = min(batch, cells // (rows * cols))
        scratch = torch.empty({split} * samples * rows * cols, device=a.device, dtype=torch.float32)
        c = torch.empty((batch, M, N), device=a.device, dtype={dtype})
        for i in range(0, batch, samples):
            for j in range(0, M, rows):
                for h in range(0, N, cols):
                    out = c[i:i+samples, j:j+rows, h:h+cols]
                    planes = scratch[:{split} * out.numel()].view({split}, *out.shape)
                    out.copy_(reduce_block(a[i:i+samples, j:j+rows], b[i:i+samples, :, h:h+cols], planes))
"""


def verify_gemm_epilogue_plan(
    split_k: int,
    kernel_ops: Sequence[str],
    host_ops: Sequence[str],
    operations: Sequence[str],
    *,
    c_is_fp32: bool,
    mode: str = "auto",
) -> Any:
    """Verify a GEMM CTA/host epilogue split through Proofline's Lean 4 TCB."""
    from proofline.tcb.client import check_tcb_request
    from proofline.tcb.fx_extractor import build_epilogue_request

    req = build_epilogue_request(split_k, kernel_ops, host_ops, operations, c_is_fp32=c_is_fp32)
    verdict = check_tcb_request(req, mode=mode)  # type: ignore[arg-type]
    if verdict.status in ("rejected", "fault_fail_closed") or (
        mode == "required" and not verdict.verified
    ):
        raise ValueError(f"Lean 4 TCB rejected GEMM epilogue plan: {verdict.raw_response}")
    return verdict


def _render_gemm_triton(
    m: int,
    n: int,
    k: int,
    dtype: str,
    bs: Mapping[str, Any],
    cfgs: Sequence[Mapping[str, Any]],
    epilogue: Sequence[str],
    include_wrapper: bool,
    *,
    cap: ArchCapability,
    sm_count: int,
    workspace_limit_bytes: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
) -> str:
    ov = dict(config_overrides or {})
    fp32_accum = bool(ov.get("fp32_accum", True))
    allow_tf32 = ov.get("allow_tf32")
    persistent = bool(ov.get("persistent", False))
    arch: str = cap.arch
    warp_spec: bool = bool(ov.get("warp_specialized", False))
    swizzle_xor = bool(ov.get("swizzle_xor", True))
    vec_128b = bool(ov.get("vectorize_128b", False))
    quant_mode = str(ov.get("quant_mode", "")).strip().lower()
    fast_math_sfu = bool(ov.get("fast_math_sfu", False))
    split: int = int(cfgs[0]["SPLIT_K"])
    cfg_lines = [
        f"    triton.Config({{'BLOCK_M': {c['BLOCK_SIZE_M']}, 'BLOCK_N': {c['BLOCK_SIZE_N']}, 'BLOCK_K': {c['BLOCK_SIZE_K']}, 'GROUP_M': {c['GROUP_SIZE_M']}, 'SPLIT_K': {c['SPLIT_K']}}}, num_warps={c['num_warps']}, num_stages={c['num_stages']}{_register_option(c.get('maxnreg'))}),"
        for c in cfgs
    ]

    # The output owner runs the whole ordered program. A Split-K partial
    # only has a subset of K, and full-row reductions (fp8_quant) span all N
    # tiles, so both defer the reduction and subsequent ops to the assembled FP32 output.
    operations: list[str] = [str(op).strip().lower() for op in epilogue]
    if split > 1:
        kernel_ops: list[str] = []
        host_ops: list[str] = list(operations)
    elif "fp8_quant" in operations:
        cut: int = operations.index("fp8_quant")
        kernel_ops = operations[:cut]
        host_ops = operations[cut:]
    else:
        kernel_ops = list(operations)
        host_ops = []

    has_bias: bool = "bias" in operations
    bias_in_kernel: bool = "bias" in kernel_ops
    shared_bias: str = " and bias.ndim == 1" if has_bias else ""
    bias_parameter: str = ", bias: torch.Tensor" if has_bias else ""
    bias_setup: str = ""
    bias_signature: str = ""
    bias_args: str = ""
    ep_lines: list[str] = []
    if has_bias:
        bias_setup = (
            "    # Broadcast a strided column bias [N], [..., N] or [..., 1, N].\n"
            "    if bias.device != a.device or bias.ndim == 0 or bias.shape[-1] != N:\n"
            "        raise ValueError('GEMM requires a bias with N columns on the input device')\n"
            "    if bias.ndim == len(batch_shape) + 2 and bias.shape[-2] == 1:\n"
            "        bias = bias.squeeze(-2)\n"
            "    bias = bias.expand(*batch_shape, N).reshape(batch, N)\n"
        )
        if bias_in_kernel:
            bias_signature = "    bias_ptr, stride_bias_b, stride_bias_n,\n"
            bias_args = "bias, bias.stride(0), bias.stride(1), "
            ep_lines.extend(
                (
                    "    bias_cols = bias_ptr + pid_b * stride_bias_b + offs_n.to(tl.int64) * stride_bias_n",
                    "    bias = tl.load(bias_cols, mask=offs_n < N, other=0.0).to(tl.float32)",
                )
            )

    sigmoid: str = (
        "tl.extra.cuda.libdevice.fast_dividef(1.0, 1.0 + tl.math.exp2(-acc * 1.4426950408889634))"
        if fast_math_sfu
        else "tl.sigmoid(acc)"
    )
    gelu: str = (
        "acc * tl.extra.cuda.libdevice.fast_dividef(1.0, 1.0 + tl.math.exp2(-1.702 * acc * 1.4426950408889634))"
        if fast_math_sfu
        else "0.5 * acc * (1.0 + tl.extra.cuda.libdevice.tanh(0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)))"
    )
    lowering: dict[str, tuple[str | None, str]] = {
        "bias": ("acc = acc + bias[None, :]", "c = c + bias[:, None, :].float()"),
        "silu": (f"acc = acc * {sigmoid}", "c = torch.nn.functional.silu(c)"),
        "relu": ("acc = tl.maximum(acc, 0.0)", "c = torch.relu(c)"),
        "gelu": (
            f"acc = {gelu}",
            "c = torch.nn.functional.gelu(c, approximate='tanh')",
        ),
        "sigmoid": (f"acc = {sigmoid}", "c = torch.sigmoid(c)"),
        "fp8_quant": (
            None,
            "c = (c * (448.0 / c.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12))).clamp(-448.0, 448.0)",
        ),
    }
    for op in operations:
        if op not in lowering:
            raise ValueError(
                f"Triton GEMM epilogue requires one of {sorted(lowering)}, got {op!r}"
            )
    if operations:
        verify_gemm_epilogue_plan(
            split,
            kernel_ops,
            host_ops,
            operations,
            c_is_fp32=bool(host_ops),
            mode="auto",
        )

    acc_tl_dtype = "tl.float32" if fp32_accum else "tl.float16"
    dot_prec = ""
    if allow_tf32 is False or (allow_tf32 is None and dtype == "fp32"):
        dot_prec = ", input_precision='ieee'"
    elif allow_tf32 is True:
        dot_prec = ", input_precision='tf32'"
    swizzle_comment = (
        "grouped_l2_cta_swizzle"
        if swizzle_xor
        else "linear_row_major"
    )
    ws_tag = f" | warp_spec={arch}" if warp_spec else ""
    q_tag = f" | quant={quant_mode}" if quant_mode else ""
    sfu_tag = " | fast_math_sfu=True" if fast_math_sfu else ""
    sfu_param = "    FAST_SFU: tl.constexpr,\n" if fast_math_sfu else ""
    sfu_arg = "        FAST_SFU=True,\n" if fast_math_sfu else ""
    wrapper = (
        ("\n\n" + _emit_cuda_graph_wrapper("FusedGemm", True))
        if include_wrapper
        else ""
    )
    for op in kernel_ops:
        kernel_expr = lowering[op][0]
        assert kernel_expr is not None, f"Epilogue op {op!r} cannot lower inside a single CTA"
        ep_lines.append("    " + kernel_expr)
    steps: list[str] = ["    " + lowering[op][1] for op in host_ops]
    if split > 1 or host_ops:
        steps.append("    return c.to(a.dtype).reshape(output_shape)")
    else:
        steps.append("    return c.reshape(output_shape)")

    # Persistent and ordinary grids assign the same linear work indices.
    # A one-dimensional grid also avoids a grid.y limit on the split factor.
    work: str = "batch * triton.cdiv(M, meta['BLOCK_M']) * triton.cdiv(N, meta['BLOCK_N']) * meta['SPLIT_K']"
    assign: str = "    tile_id = tl.program_id(0)"
    if persistent:
        work = f"min({sm_count}, {work})"
        assign = (
            "    start_pid = tl.program_id(0)\n"
            "    num_tiles = BATCH * num_pid_m * num_pid_n * SPLIT_K\n"
            f"    for tile_id in range(start_pid, num_tiles, {sm_count}):"
        )
    ep_code: str = ("\n".join(ep_lines) + "\n") if ep_lines else ""
    group_setup: str = "    num_pid_in_group = GROUP_M * num_pid_n\n" if swizzle_xor else ""
    if swizzle_xor:
        tile_coords: str = (
            "    group_id = pid // num_pid_in_group\n"
            "    first_pid_m = group_id * GROUP_M\n"
            "    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)\n"
            "    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)\n"
            "    pid_n = (pid % num_pid_in_group) // group_size_m\n"
        )
    else:
        tile_coords = (
            "    pid_m = pid // num_pid_n\n"
            "    pid_n = pid % num_pid_n\n"
        )
    if vec_128b:
        offs_code: str = (
            "    offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)\n"
            "    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N)\n"
            "    offs_k = tl.max_contiguous(tl.multiple_of(pid_k * BLOCK_K + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)\n"
        )
    else:
        offs_code = (
            "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)\n"
            "    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)\n"
            "    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)\n"
        )
    body: str = (
        "    pid = tile_id // SPLIT_K\n"
        "    pid_k = tile_id % SPLIT_K\n"
        "    if BATCH > 1:\n"
        "        pid_b = (pid // (num_pid_m * num_pid_n)).to(tl.int64)\n"
        "        pid = pid % (num_pid_m * num_pid_n)\n"
        "    else:\n"
        "        pid_b = 0\n"
        f"{tile_coords}"
        f"{offs_code}"
        "    a_ptrs = a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak\n"
        "    b_ptrs = b_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn\n"
        f"    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype={acc_tl_dtype})\n"
        "    k_tiles = tl.cdiv(K - pid_k * BLOCK_K, BLOCK_K * SPLIT_K)\n"
        "    for kt in range(0, k_tiles):\n"
        "        k_mask = (offs_k + kt * BLOCK_K * SPLIT_K) < K\n"
        "        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)\n"
        "        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)\n"
        f"        acc = tl.dot(a, b, acc=acc, out_dtype={acc_tl_dtype}{dot_prec})\n"
        "        a_ptrs += BLOCK_K * SPLIT_K * stride_ak\n"
        "        b_ptrs += BLOCK_K * SPLIT_K * stride_bk\n"
        f"{ep_code}"
        "    plane = c_ptr + (pid_k.to(tl.int64) * BATCH + pid_b) * M * stride_cm\n"
        "    c_ptrs = plane + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn\n"
        "    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)\n"
        "    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)\n"
    )
    grid_kind: str = "Persistent " if persistent else ""
    launch: str = (
        f"    grid = lambda meta: ({work},)\n"
        "    proofline_gemm_kernel[grid](\n"
        f"        a, b, c, {bias_args}M, N, K, batch, a.stride(0), b.stride(0),\n"
        "        a.stride(1), a.stride(2), b.stride(1), b.stride(2), c.stride(-2), c.stride(-1),\n"
        f"{sfu_arg}"
        "    )\n"
    )
    if split > 1:
        launch = _split_reduction(launch, split, workspace_limit_bytes, bool(host_ops))
    else:
        c_dtype: str = "torch.float32" if host_ops else "a.dtype"
        launch = f"    c = torch.empty((batch, M, N), device=a.device, dtype={c_dtype})\n" + launch
    return (
        f'"""Proofline Forge {grid_kind}GEMM scaffold ({m}x{n}x{k}, {dtype} | arch={arch} | split_k={split} | swizzle={swizzle_comment} | fp32_accum={fp32_accum}{ws_tag}{q_tag}{sfu_tag})."""\n'
        "import math\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "_PROOFLINE_AUTOTUNE_CONFIGS = [\n" + "\n".join(cfg_lines) + "\n]\n\n"
        "@triton.autotune(configs=_PROOFLINE_AUTOTUNE_CONFIGS, key=['M', 'N', 'K', 'BATCH'])\n"
        "@triton.jit\n"
        "def proofline_gemm_kernel(\n"
        "    a_ptr, b_ptr, c_ptr,\n"
        f"{bias_signature}"
        "    M, N, K, BATCH: tl.constexpr, stride_ab, stride_bb,\n"
        "    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,\n"
        "    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,\n"
        "    GROUP_M: tl.constexpr, SPLIT_K: tl.constexpr,\n"
        f"{sfu_param}"
        "):\n"
        "    num_pid_m = tl.cdiv(M, BLOCK_M)\n"
        "    num_pid_n = tl.cdiv(N, BLOCK_N)\n"
        f"{group_setup}"
        f"{assign}\n"
        + (indent(body, "    ") if persistent else body)
        + f"\ndef launch_proofline_gemm(a: torch.Tensor, b: torch.Tensor{bias_parameter}) -> torch.Tensor:\n"
        "    left_vector, right_vector = a.ndim == 1, b.ndim == 1\n"
        "    if left_vector:\n"
        "        a = a.unsqueeze(0)\n"
        "    if right_vector:\n"
        "        b = b.unsqueeze(1)\n"
        "    M, K = a.shape[-2:]\n"
        "    N = b.shape[-1]\n"
        "    if b.shape[-2] != K:\n"
        "        raise ValueError('GEMM requires matching reduction dimensions')\n"
        "    batch_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])\n"
        "    output_shape = (*batch_shape, *((M,) if not left_vector else ()), *((N,) if not right_vector else ()))\n"
        "    # One shared weight matrix spans all tokens, as in the schedule.\n"
        f"    if a.ndim > 2 and b.ndim == 2 and a.is_contiguous(){shared_bias}:\n"
        "        M *= math.prod(batch_shape)\n"
        "        batch_shape = ()\n"
        "        a = a.view(M, K)\n"
        "    batch = math.prod(batch_shape)\n"
        "    a = a.expand(*batch_shape, M, K).reshape(batch, M, K)\n"
        "    b = b.expand(*batch_shape, K, N).reshape(batch, K, N)\n"
        f"{bias_setup}"
        f"{launch}" + "\n".join(steps) + "\n" + wrapper
    )
