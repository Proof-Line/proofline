"""Lower an already selected contraction tree, without consulting a solver."""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping, Sequence
from typing import Any

BASELINE_ENTRY = "run_left_to_right_einsum"
TREE_ENTRY = "run_optimal_einsum"
PRESCRIBED_ENTRY = "run_prescribed_einsum"
FRONTIER_ENTRY = "run_frontier_einsum"
MATRIX_ENTRY = "run_hbl_matrix"
MATRIX_WARPS = 4
MATRIX_STAGES = 1
MATRIX_DTYPES = {"fp16": "float16", "bf16": "bfloat16"}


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


def _runner(
    name: str, equation: str, count: int, steps: Sequence[Mapping[str, Any]]
) -> str:
    operands = tuple(f"t{i}" for i in range(count))
    args = ", ".join(operands)
    lines = [f"def {name}({args}):"]
    for step in steps:
        inputs = ", ".join(step["inputs"])
        lines.append(
            f"    {step['out_var']} = torch.einsum({_expression(step)!r}, {inputs})"
        )
        # The factor checker consumes every temporary exactly once. Drop
        # the runner's reference, not storage held by views or autograd.
        consumed = [key for key in step["inputs"] if key not in operands]
        if consumed:
            lines.append(f"    del {', '.join(consumed)}")
    if not steps:
        lines.append(f"    out = torch.einsum({equation!r}, {args})")
    lines.append("    return out")
    return "\n".join(lines)


def emit_prescribed(
    equation: str,
    operand_count: int,
    steps: Sequence[Mapping[str, Any]],
    *,
    entry: str = PRESCRIBED_ENTRY,
) -> str:
    """Lower one checked path; no auxiliary search winner or GPU template."""
    if entry not in (PRESCRIBED_ENTRY, FRONTIER_ENTRY):
        raise ValueError("Expected a single-path contraction entry")
    code = "import torch\n\n" + _runner(entry, equation, operand_count, steps) + "\n"
    ast.parse(code)
    return code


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


def _launcher(
    equation: str,
    tiles: Mapping[str, int],
    shape: tuple[int, int, int] | None,
    dtype: str,
) -> str:
    if shape is None or dtype not in MATRIX_DTYPES:
        args = "a, b" if "," in equation else "a"
        return f"""def launch_hbl_dominant_contraction({args}):
    return torch.einsum(DOMINANT_CONTRACTION, {args})
"""
    m, n, k = shape
    return f"""def _matrix_inputs(a, b):
    return (
        triton is not None and torch.is_inference_mode_enabled()
        and type(a) is torch.Tensor and type(b) is torch.Tensor
        and a.is_cuda and a.device == b.device
        and a.dtype == b.dtype == torch.{MATRIX_DTYPES[dtype]}
        and a.layout == b.layout == torch.strided
        and a.is_contiguous() and b.is_contiguous()
        and not a.is_neg() and not b.is_neg()
        and tuple(a.shape) == {(m, k)!r} and tuple(b.shape) == {(k, n)!r}
        and not torch.is_autocast_enabled()
    )


def launch_hbl_dominant_contraction(a, b):
    if not _matrix_inputs(a, b):
        return torch.einsum(DOMINANT_CONTRACTION, a, b)
    return _launch_matrix(a, b)


def {MATRIX_ENTRY}(a, b):
    # A timed Triton trial must not accidentally time the PyTorch fallback.
    if not _matrix_inputs(a, b):
        raise ValueError("Outside the generated Triton matrix domain")
    return _launch_matrix(a, b)


def _launch_matrix(a, b):
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, {tiles["BLOCK_M"]}) * triton.cdiv(N, {tiles["BLOCK_N"]}),)
    with torch.cuda.device(a.device):
        proofline_hbl_einsum_kernel[grid](
            a, b, c, M, N, K, *a.stride(), *b.stride(), *c.stride(),
            BLOCK_M={tiles["BLOCK_M"]}, BLOCK_N={tiles["BLOCK_N"]}, BLOCK_K={tiles["BLOCK_K"]},
            num_warps={MATRIX_WARPS}, num_stages={MATRIX_STAGES},
        )
    return c
"""


def emit_einsum(
    equation: str,
    operand_count: int,
    hw_steps: Sequence[Mapping[str, Any]],
    baseline_steps: Sequence[Mapping[str, Any]],
    tile_hint: Mapping[str, Any],
    *,
    dim_sizes: Mapping[str, int],
    dtype: str,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Emit both complete PyTorch trees and a separate matrix scaffold."""
    dominant = max(hw_steps, key=lambda step: step["flops"], default=None)
    original = equation.replace(" ", "")
    step = _expression(dominant) if dominant is not None else original
    axes = _matrix_axes(step)
    hints = tile_hint["smem_tiles"]
    tiles = _tiles(hints, axes, policy)
    shape = None
    if axes is not None and all(t >= 16 and t.bit_count() == 1 for t in tiles.values()):
        m, n, k = (dim_sizes[name] for name in axes)
        # Launch indices and contiguous element offsets use signed i32.
        if max(m * k, k * n, m * n) < 2**31:
            shape = (m, n, k)
    scope = "template_only"
    if shape is not None:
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

{_runner(BASELINE_ENTRY, equation, operand_count, baseline_steps)}

{_runner(TREE_ENTRY, equation, operand_count, hw_steps)}
{_MATRIX_KERNEL}
{_launcher(step, tiles, shape, dtype)}'''
    ast.parse(code)
    return {
        "kind": "einsum_synthesized_kernel",
        "dominant_contraction": step,
        "dominant_inputs": list(dominant["inputs"]) if dominant is not None else ["t0"],
        "matrix_kernel_scope": scope,
        "hbl_triton_tiles": tiles,
        "ast_syntax_valid": True,
        "code": code,
    }
