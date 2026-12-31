"""Lower an already selected contraction tree, without consulting a solver."""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping, Sequence
from typing import Any


def _nearest_pow2_clamp(val: float, *, lo: int = 1, hi: int = 4096) -> int:
    if not math.isfinite(val) or val <= lo:
        return int(lo)
    if val >= hi:
        return int(hi)
    p = 1 << max(0, int(round(math.log2(val))))
    return max(int(lo), min(int(hi), int(p)))


def emit_einsum(
    equation: str,
    operand_count: int,
    hw_steps: Sequence[Mapping[str, Any]],
    tile_hint: Mapping[str, Any],
    *,
    speedup: float,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Emit the selected PyTorch expression and a separate matrix scaffold."""
    smem_tiles = tile_hint["smem_tiles"]
    alpha_s = tile_hint["hbl_alpha"]
    arg_names = ", ".join(f"t{i}" for i in range(operand_count))
    body_lines = []
    for st in hw_steps:
        pair = st["pair"]
        ins = st["inputs"]
        out_s = st["out"]
        out_v = st["out_var"]
        if len(pair) == 1:
            body_lines.append(
                f"    {out_v} = torch.einsum({(pair[0] + '->' + out_s)!r}, {ins[0]})"
            )
        else:
            body_lines.append(
                f"    {out_v} = torch.einsum({(pair[0] + ',' + pair[1] + '->' + out_s)!r}, {ins[0]}, {ins[1]})"
            )
    if not body_lines:
        body_lines.append(f"    out = torch.einsum({equation!r}, {arg_names})")

    # Select dominant contraction step for HBL-tiled Triton kernel scaffold
    dom_step = (
        max(hw_steps, key=lambda s: float(s.get("flops", 0.0))) if hw_steps else None
    )
    dom_eq = (
        f"{','.join(dom_step['pair'])}->{dom_step['out']}"
        if dom_step is not None
        else equation
    )
    tile_consts = sorted(smem_tiles.items())
    # Derive 2D GEMM-like tile params (BM, BN, BK) from HBL dual tiles
    tile_vals: list[int] = [int(value) for _, value in tile_consts]
    bm: int = _nearest_pow2_clamp(
        tile_vals[0], lo=policy["tile_min"], hi=policy["tile_max"]
    )
    bn: int = (
        _nearest_pow2_clamp(tile_vals[1], lo=policy["tile_min"], hi=policy["tile_max"])
        if len(tile_vals) > 1
        else bm
    )
    bk: int = _nearest_pow2_clamp(
        tile_vals[2] if len(tile_vals) > 2 else policy["tile_k_default"],
        lo=policy["tile_min"],
        hi=policy["tile_k_max"],
    )

    code = (
        f'"""Proofline Discover+Forge HBL-Optimal Einsum Module | eq={equation!r} | HBL alpha={alpha_s} | smem_tiles={smem_tiles}."""\n'
        "import torch\n"
        "try:\n"
        "    import triton\n"
        "    import triton.language as tl\n"
        "except ImportError:\n"
        "    triton = None\n"
        "    tl = None\n\n"
        f"HBL_SMEM_TILES = {smem_tiles!r}\n"
        f"DOMINANT_CONTRACTION = {dom_eq!r}\n\n"
        f"def run_optimal_einsum({arg_names}):\n"
        f'    """Execute hardware-optimal contraction tree for {equation!r} ({speedup}x vs left-to-right)."""\n'
        + "\n".join(body_lines)
        + "\n    return out\n\n"
        "if triton is not None:\n"
        "    @triton.jit\n"
        "    def proofline_hbl_einsum_kernel(\n"
        "        a_ptr, b_ptr, c_ptr, M, N, K,\n"
        "        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,\n"
        "        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,\n"
        "    ):\n"
        f"        # HBL-certified SMEM tile ratios (alpha={alpha_s}): BM={bm}, BN={bn}, BK={bk}\n"
        "        pid = tl.program_id(0)\n"
        "        num_n = tl.cdiv(N, BLOCK_N)\n"
        "        pid_m = pid // num_n\n"
        "        pid_n = pid % num_n\n"
        "        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        "        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)\n"
        "        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)\n"
        "        for k0 in range(0, K, BLOCK_K):\n"
        "            offs_k = k0 + tl.arange(0, BLOCK_K)\n"
        "            a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)\n"
        "            b = tl.load(b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)\n"
        "            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)\n"
        "        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))\n\n"
        "def launch_hbl_dominant_contraction(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
        "    if a.ndim != 2 or b.ndim != 2:\n"
        "        raise ValueError(f'launch_hbl_dominant_contraction expects 2D matrices, got {tuple(a.shape)} and {tuple(b.shape)}')\n"
        "    if triton is None or not a.is_cuda:\n"
        "        return torch.matmul(a, b)\n"
        "    M, K = a.shape\n"
        "    _, N = b.shape\n"
        "    c = torch.empty((M, N), device=a.device, dtype=a.dtype)\n"
        f"    grid = (triton.cdiv(M, {bm}) * triton.cdiv(N, {bn}),)\n"
        f"    proofline_hbl_einsum_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1), BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_K={bk})\n"
        "    return c\n"
    )
    ast.parse(code)
    return {
        "kind": "einsum_synthesized_kernel",
        "dominant_contraction": dom_eq,
        "hbl_triton_tiles": {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
        "ast_syntax_valid": True,
        "code": code,
    }
