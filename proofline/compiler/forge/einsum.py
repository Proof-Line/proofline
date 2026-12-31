"""Lower an already selected contraction tree, without consulting a solver."""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping, Sequence
from typing import Any


def _matrix_axes(equation: str) -> tuple[str, str, str] | None:
    """The device body computes exactly [M,K] x [K,N] -> [M,N]."""
    inputs, output = equation.split("->")
    pair = inputs.split(",")
    if len(pair) != 2 or any(len(item) != 2 for item in pair):
        return None
    (m, k), (other, n) = pair
    if k != other or len({m, n, k}) != 3 or output != m + n:
        return None
    return m, n, k


def _tiles(
    hints: Mapping[str, int],
    axes: tuple[str, str, str] | None,
    policy: Mapping[str, Any],
) -> dict[str, int]:
    """Round the HBL hint to a launch shape, not a new certified bound."""
    low = policy["tile_min"]

    def nearest(value: int, high: int) -> int:
        if value <= low:
            return low
        if value >= high:
            return high
        return max(low, min(high, 1 << round(math.log2(value))))

    if axes is not None:
        # A lexical sort of index names need not preserve the matrix ABI.
        m, n, k = (hints[name] for name in axes)
    else:
        # Keep the advisory matrix template for non-matrix contractions.
        sizes = [hints[name] for name in sorted(hints)]
        m = sizes[0]
        n = sizes[1] if len(sizes) > 1 else m
        k = sizes[2] if len(sizes) > 2 else policy["tile_k_default"]
    return {
        "BLOCK_M": nearest(m, policy["tile_max"]),
        "BLOCK_N": nearest(n, policy["tile_max"]),
        "BLOCK_K": nearest(k, policy["tile_k_max"]),
    }


def _expression(step: Mapping[str, Any]) -> str:
    return f"{','.join(step['pair'])}->{step['out']}"


def _runner(equation: str, count: int, steps: Sequence[Mapping[str, Any]]) -> str:
    args = ", ".join(f"t{i}" for i in range(count))
    lines = [f"def run_optimal_einsum({args}):"]
    for step in steps:
        inputs = ", ".join(step["inputs"])
        lines.append(
            f"    {step['out_var']} = torch.einsum({_expression(step)!r}, {inputs})"
        )
    if not steps:
        lines.append(f"    out = torch.einsum({equation!r}, {args})")
    lines.append("    return out")
    return "\n".join(lines)


_MATRIX_KERNEL = """
if triton is not None:
    @triton.jit
    def proofline_hbl_einsum_kernel(
        a_ptr, b_ptr, c_ptr, M, N, K,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n = tl.cdiv(N, BLOCK_N)
        pid_m = pid // num_n
        pid_n = pid % num_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0,
            )
            b = tl.load(
                b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0,
            )
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )
"""


def _launcher(equation: str, tiles: Mapping[str, int], matrix: bool) -> str:
    if not matrix:
        args = "a, b" if "," in equation else "a"
        return f"""def launch_hbl_dominant_contraction({args}):
    return torch.einsum(DOMINANT_CONTRACTION, {args})
"""
    return f"""def launch_hbl_dominant_contraction(a, b):
    # A matrix launcher is not a general einsum. Use PyTorch for broadcasts,
    # training, unsupported layouts and non-CUDA execution.
    if not (
        triton is not None and torch.is_inference_mode_enabled()
        and type(a) is torch.Tensor and type(b) is torch.Tensor
        and a.is_cuda and a.device == b.device
        and a.dtype == b.dtype and a.dtype in (torch.float16, torch.bfloat16)
        and a.layout == b.layout == torch.strided
        and a.is_contiguous() and b.is_contiguous()
        and not a.is_neg() and not b.is_neg()
        and a.ndim == b.ndim == 2 and a.shape[1] == b.shape[0]
        and a.numel() and b.numel()
    ):
        return torch.einsum(DOMINANT_CONTRACTION, a, b)
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, {tiles["BLOCK_M"]}) * triton.cdiv(N, {tiles["BLOCK_N"]}),)
    with torch.cuda.device(a.device):
        proofline_hbl_einsum_kernel[grid](
            a, b, c, M, N, K, *a.stride(), *b.stride(), *c.stride(),
            BLOCK_M={tiles["BLOCK_M"]}, BLOCK_N={tiles["BLOCK_N"]}, BLOCK_K={tiles["BLOCK_K"]},
        )
    return c
"""


def emit_einsum(
    equation: str,
    operand_count: int,
    hw_steps: Sequence[Mapping[str, Any]],
    tile_hint: Mapping[str, Any],
    *,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Emit the selected PyTorch expression and a separate matrix scaffold."""
    dominant = max(hw_steps, key=lambda step: step["flops"], default=None)
    original = equation.replace(" ", "")
    step = _expression(dominant) if dominant is not None else original
    axes = _matrix_axes(step)
    hints = tile_hint["smem_tiles"]
    tiles = _tiles(hints, axes, policy)
    matrix = axes is not None and min(tiles.values()) >= 16
    scope = "template_only"
    if matrix:
        scope = "dominant_step"
        if (
            len(hw_steps) == 1
            and step == original
            and tuple(hw_steps[0]["inputs"]) == ("t0", "t1")
        ):
            scope = "full_contraction"

    code = f'''"""PyTorch contraction tree for {equation!r} and a separate matrix scaffold."""
import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

HBL_SMEM_TILES = {hints!r}
DOMINANT_CONTRACTION = {step!r}
MATRIX_KERNEL_SCOPE = {scope!r}

{_runner(equation, operand_count, hw_steps)}
{_MATRIX_KERNEL}
{_launcher(step, tiles, matrix)}'''
    ast.parse(code)
    return {
        "kind": "einsum_synthesized_kernel",
        "dominant_contraction": step,
        "matrix_kernel_scope": scope,
        "hbl_triton_tiles": tiles,
        "ast_syntax_valid": True,
        "code": code,
    }
