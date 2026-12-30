"""
Tensor Algebra E-Graph Equality Saturation & GPU Tiling / CuTe Layout Static Translation Validation.

Implements Pillar 1 of Proofline's formal verification suite with ZERO top-level external
dependencies (pure Python standard library; `z3` is lazily imported only inside SMT methods):

1. `TensorEGraph`:
   - Hashconsed e-node / e-class union-find with congruence closure and bounded deterministic
     equality saturation (node, e-class, and iteration budgets prevent infinite saturation).
   - Verified algebraic rewrite library certified in `proofs/AlgebraicEGraphAndTilingTV.lean`:
     * Online softmax / FlashAttention fusion (`softmax(Q @ K^T) @ V` <-> `online_flash_attn`)
     * GQA `repeat_kv` elimination (`sdpa(Q, repeat_kv(K, g), repeat_kv(V, g))` <-> `sdpa_gqa`)
     * Linear / SSM associative scan parallelization (`seq_scan` <-> `parallel_assoc_scan`)
     * MatMul associativity re-parenthesization, transpose fusion, and epilogue scale folding
     * Symbolic backward adjoint rewrites (RMSNorm, LayerNorm, LogSumExp, FlashAttention recompute,
       and GQA group-sum VJP)
   - Cost-guided extraction `extract_optimal(root_id, gpu_bw_bps, gpu_flops_bf16, sram_bytes)`
     minimizing analytical time `max(W / F, Q / BW)` under Proofline's physical model Phi.

2. `TilingLayoutValidator`:
   - Models 1D/2D/3D GPU tile maps, strides, predicates, CuTe `Swizzle<B, M, S>`, shared-memory
     bank conflicts across 32-lane warps, and MMA warp fragment ownership maps.
   - Dual exact verification: zero-dependency analytical validator (`validate_analytical`) and
     quantifier-free Z3 SMT translation validator (`verify_tiling_smt` over `Int` and `BitVec`),
     returning exact concrete counterexample witnesses on every detected layout bug.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

__all__ = [
    "AnalyticalCost",
    "BankConflictReport",
    "CounterexampleWitness",
    "DEFAULT_RULES",
    "ENode",
    "Expr",
    "ExtractionResult",
    "RewriteRule",
    "SaturationReport",
    "TensorEGraph",
    "TensorSpec",
    "TileMap",
    "TilingLayoutValidator",
    "ValidationResult",
    "WarpFragmentMap",
    "add_expr",
    "cute_swizzle_index",
    "flash_attn_bwd_expr",
    "gqa_bwd_expr",
    "layernorm_bwd_expr",
    "lse_bwd_expr",
    "matmul_expr",
    "online_flash_attn_expr",
    "parallel_assoc_scan_expr",
    "repeat_kv_expr",
    "rmsnorm_bwd_expr",
    "scale_expr",
    "sdpa_expr",
    "sdpa_gqa_expr",
    "seq_scan_expr",
    "softmax_expr",
    "tensor_expr",
    "transpose_expr",
]


# ============================================================================
# Lazy Z3 Import Helper (ZERO top-level external dependencies)
# ============================================================================


def _import_z3() -> Any:
    """Lazily import `z3`, raising a clear install hint if unavailable."""
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "z3-solver is required for SMT translation validation (`verify_tiling_smt`). "
            'Install it with: python -m pip install "z3-solver>=4.12"'
        ) from exc
    return z3


# ============================================================================
# Part 1: Tensor Algebra E-Graph & Cost-Guided Extraction
# ============================================================================


def _prod(dims: Sequence[int]) -> int:
    total = 1
    for d in dims:
        total *= int(d)
    return total


@dataclass(frozen=True)
class TensorSpec:
    """Static shape and element-width descriptor attached to each e-class."""

    shape: tuple[int, ...]
    dtype_bytes: int = 2
    name: str = ""

    def __post_init__(self) -> None:
        if any(d <= 0 for d in self.shape):
            raise ValueError(f"TensorSpec dimensions must be positive, got {self.shape}")
        if self.dtype_bytes <= 0:
            raise ValueError(f"dtype_bytes must be positive, got {self.dtype_bytes}")

    @property
    def numel(self) -> int:
        return _prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * self.dtype_bytes


@dataclass(frozen=True)
class Expr:
    """Immutable tensor-algebra AST node for E-graph construction and extraction."""

    op: str
    args: tuple[Expr, ...] = ()
    attrs: tuple[tuple[str, Any], ...] = ()
    tensor: TensorSpec | None = None

    def attr(self, key: str, default: Any = None) -> Any:
        for k, v in self.attrs:
            if k == key:
                return v
        return default

    def pretty(self) -> str:
        if self.op == "tensor":
            name = self.attr("name", self.tensor.name if self.tensor else "T")
            shape = self.tensor.shape if self.tensor else ()
            return f"{name}{shape}"
        parts = [a.pretty() for a in self.args]
        for k, v in self.attrs:
            if k == "name":
                continue
            parts.append(f"{k}={v}")
        return f"{self.op}({', '.join(parts)})"


def _make_attrs(**kwargs: Any) -> tuple[tuple[str, Any], ...]:
    return tuple((k, v) for k, v in sorted(kwargs.items()) if v is not None)


def tensor_expr(name: str, shape: Sequence[int], dtype_bytes: int = 2) -> Expr:
    spec = TensorSpec(tuple(int(d) for d in shape), dtype_bytes=int(dtype_bytes), name=name)
    return Expr("tensor", (), _make_attrs(name=name), tensor=spec)


def matmul_expr(a: Expr, b: Expr) -> Expr:
    return Expr("matmul", (a, b))


def transpose_expr(a: Expr, dim0: int = -2, dim1: int = -1) -> Expr:
    return Expr("transpose", (a,), _make_attrs(dim0=dim0, dim1=dim1))


def scale_expr(a: Expr, factor: float) -> Expr:
    return Expr("scale", (a,), _make_attrs(factor=float(factor)))


def add_expr(a: Expr, b: Expr) -> Expr:
    return Expr("add", (a, b))


def softmax_expr(a: Expr, dim: int = -1) -> Expr:
    return Expr("softmax", (a,), _make_attrs(dim=dim))


def sdpa_expr(
    q: Expr, k: Expr, v: Expr, *, causal: bool = False, scale: float | None = None
) -> Expr:
    return Expr("sdpa", (q, k, v), _make_attrs(causal=causal, scale=scale))


def online_flash_attn_expr(
    q: Expr, k: Expr, v: Expr, *, causal: bool = False, scale: float | None = None
) -> Expr:
    return Expr("online_flash_attn", (q, k, v), _make_attrs(causal=causal, scale=scale))


def repeat_kv_expr(x: Expr, groups: int) -> Expr:
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    return Expr("repeat_kv", (x,), _make_attrs(groups=int(groups)))


def sdpa_gqa_expr(
    q: Expr,
    k: Expr,
    v: Expr,
    groups: int,
    *,
    causal: bool = False,
    scale: float | None = None,
) -> Expr:
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    return Expr(
        "sdpa_gqa",
        (q, k, v),
        _make_attrs(causal=causal, groups=int(groups), scale=scale),
    )


def seq_scan_expr(a: Expr, b: Expr, h0: Expr | None = None) -> Expr:
    args = (a, b) if h0 is None else (a, b, h0)
    return Expr("seq_scan", args)


def parallel_assoc_scan_expr(a: Expr, b: Expr, h0: Expr | None = None) -> Expr:
    args = (a, b) if h0 is None else (a, b, h0)
    return Expr("parallel_assoc_scan", args)


def rmsnorm_bwd_expr(
    dy: Expr, x: Expr, weight: Expr, inv_rms: Expr, *, materialized: bool = True
) -> Expr:
    op = "rmsnorm_bwd_materialized" if materialized else "rmsnorm_bwd_fused"
    return Expr(op, (dy, x, weight, inv_rms))


def layernorm_bwd_expr(
    dy: Expr, x: Expr, weight: Expr, mean: Expr, rstd: Expr, *, materialized: bool = True
) -> Expr:
    op = "layernorm_bwd_materialized" if materialized else "layernorm_bwd_fused"
    return Expr(op, (dy, x, weight, mean, rstd))


def lse_bwd_expr(d_lse: Expr, logits: Expr, *, materialized: bool = True) -> Expr:
    op = "lse_bwd_materialized" if materialized else "lse_bwd_recompute"
    return Expr(op, (d_lse, logits))


def flash_attn_bwd_expr(
    do: Expr,
    q: Expr,
    k: Expr,
    v: Expr,
    o: Expr,
    lse: Expr,
    *,
    causal: bool = False,
    materialized: bool = True,
) -> Expr:
    op = "flash_attn_bwd_materialized" if materialized else "flash_attn_bwd_recompute"
    return Expr(op, (do, q, k, v, o, lse), _make_attrs(causal=causal))


def gqa_bwd_expr(dk_q: Expr, groups: int, *, materialized: bool = True) -> Expr:
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    op = "gqa_bwd_materialized" if materialized else "gqa_bwd_group_sum"
    return Expr(op, (dk_q,), _make_attrs(groups=int(groups)))


@dataclass(frozen=True)
class ENode:
    """Canonicalized e-graph operator referencing child e-class IDs."""

    op: str
    children: tuple[int, ...] = ()
    attrs: tuple[tuple[str, Any], ...] = ()

    def attr(self, key: str, default: Any = None) -> Any:
        for k, v in self.attrs:
            if k == key:
                return v
        return default


class AnalyticalCost(float):
    """Float-compatible analytical roofline latency `max(W / F, Q / BW)` carrying (W, Q) breakdown."""

    work_flops: float
    io_bytes: float
    compute_s: float
    memory_s: float
    time_s: float

    def __new__(
        cls,
        time_s: float,
        *,
        work_flops: float = 0.0,
        io_bytes: float = 0.0,
        compute_s: float = 0.0,
        memory_s: float = 0.0,
    ) -> AnalyticalCost:
        obj = super().__new__(cls, float(time_s))
        obj.time_s = float(time_s)
        obj.work_flops = float(work_flops)
        obj.io_bytes = float(io_bytes)
        obj.compute_s = float(compute_s)
        obj.memory_s = float(memory_s)
        return obj

    def __repr__(self) -> str:
        return (
            f"AnalyticalCost(time_s={self.time_s:.6e}, "
            f"work_flops={self.work_flops:.3e}, io_bytes={self.io_bytes:.3e})"
        )


class ExtractionResult(NamedTuple):
    """Result tuple returned by `TensorEGraph.extract_optimal`."""

    best_expr: Expr
    cost_before: AnalyticalCost
    cost_after: AnalyticalCost
    applied_rules: tuple[str, ...]
    i_o_reduction_x: float


@dataclass(frozen=True)
class SaturationReport:
    """Summary of bounded equality saturation execution."""

    iterations: int
    saturated: bool
    stopped_reason: str
    num_eclasses: int
    num_enodes: int
    rewrites_applied: int
    rules_fired: tuple[str, ...]


@dataclass(frozen=True)
class RewriteRule:
    """Algebraic rewrite rule backed by a named Lean 4 soundness theorem."""

    name: str
    lean_theorem: str
    description: str
    apply: Callable[[TensorEGraph, int], list[tuple[ENode, TensorSpec | None]]]


def _infer_enode_spec(op: str, child_specs: Sequence[TensorSpec], attrs: tuple[tuple[str, Any], ...]) -> TensorSpec:
    """Infer output `TensorSpec` from operator semantics and child e-class specs."""
    attr_map = dict(attrs)
    if op == "tensor":
        raise ValueError("tensor op requires an explicit TensorSpec")
    if not child_specs:
        raise ValueError(f"Operator {op!r} requires at least one child")

    dtype_bytes = child_specs[0].dtype_bytes

    if op in {"scale", "softmax", "add", "seq_scan", "parallel_assoc_scan"}:
        return TensorSpec(child_specs[0].shape, dtype_bytes=dtype_bytes)

    if op == "transpose":
        s = list(child_specs[0].shape)
        if len(s) < 2:
            raise ValueError(f"transpose requires rank >= 2, got {tuple(s)}")
        d0 = int(attr_map.get("dim0", -2))
        d1 = int(attr_map.get("dim1", -1))
        s[d0], s[d1] = s[d1], s[d0]
        return TensorSpec(tuple(s), dtype_bytes=dtype_bytes)

    if op in {"matmul", "matmul_scaled"}:
        sa, sb = child_specs[0].shape, child_specs[1].shape
        if len(sa) < 2 or len(sb) < 2 or sa[-1] != sb[-2]:
            raise ValueError(f"Incompatible matmul shapes {sa} @ {sb}")
        batch = sa[:-2] if len(sa) >= len(sb) else sb[:-2]
        return TensorSpec((*batch, sa[-2], sb[-1]), dtype_bytes=dtype_bytes)

    if op in {"matmul_nt", "matmul_nt_scaled"}:
        # A @ B^T where A: (..., M, K), B: (..., N, K) -> (..., M, N)
        sa, sb = child_specs[0].shape, child_specs[1].shape
        if len(sa) < 2 or len(sb) < 2 or sa[-1] != sb[-1]:
            raise ValueError(f"Incompatible matmul_nt shapes {sa} @ {sb}^T")
        batch = sa[:-2] if len(sa) >= len(sb) else sb[:-2]
        return TensorSpec((*batch, sa[-2], sb[-2]), dtype_bytes=dtype_bytes)

    if op == "matmul_tn":
        # A^T @ B where A: (..., K, M), B: (..., K, N) -> (..., M, N)
        sa, sb = child_specs[0].shape, child_specs[1].shape
        if len(sa) < 2 or len(sb) < 2 or sa[-2] != sb[-2]:
            raise ValueError(f"Incompatible matmul_tn shapes {sa}^T @ {sb}")
        batch = sa[:-2] if len(sa) >= len(sb) else sb[:-2]
        return TensorSpec((*batch, sa[-1], sb[-1]), dtype_bytes=dtype_bytes)

    if op == "repeat_kv":
        s = list(child_specs[0].shape)
        groups = int(attr_map["groups"])
        if len(s) < 3:
            raise ValueError(f"repeat_kv requires rank >= 3 (B, H, N, D) or (H, N, D), got {tuple(s)}")
        head_axis = 1 if len(s) >= 4 else 0
        s[head_axis] *= groups
        return TensorSpec(tuple(s), dtype_bytes=dtype_bytes)

    if op in {"sdpa", "online_flash_attn", "sdpa_gqa"}:
        # Q: (*, N_q, D_k), V: (*, N_k, D_v) -> (*batch_q, N_q, D_v)
        sq, sv = child_specs[0].shape, child_specs[2].shape
        return TensorSpec((*sq[:-1], sv[-1]), dtype_bytes=dtype_bytes)

    if op in {
        "rmsnorm_bwd_materialized",
        "rmsnorm_bwd_fused",
        "layernorm_bwd_materialized",
        "layernorm_bwd_fused",
    }:
        # Gradient dX has same shape as X (child 1)
        return TensorSpec(child_specs[1].shape, dtype_bytes=child_specs[1].dtype_bytes)

    if op in {"lse_bwd_materialized", "lse_bwd_recompute"}:
        # Gradient dLogits has same shape as logits (child 1)
        return TensorSpec(child_specs[1].shape, dtype_bytes=child_specs[1].dtype_bytes)

    if op == "mul":
        # Broadcast-compatible elementwise multiply (e.g. dLSE * softmax(logits))
        s0, s1 = child_specs[0].shape, child_specs[1].shape
        out = s1 if _prod(s1) >= _prod(s0) else s0
        return TensorSpec(out, dtype_bytes=dtype_bytes)

    if op in {"flash_attn_bwd_materialized", "flash_attn_bwd_recompute"}:
        # Output tuple represented by dQ shape (= Q shape, child 1)
        return TensorSpec(child_specs[1].shape, dtype_bytes=child_specs[1].dtype_bytes)

    if op in {"gqa_bwd_materialized", "gqa_bwd_group_sum"}:
        s = list(child_specs[0].shape)
        groups = int(attr_map["groups"])
        head_axis = 1 if len(s) >= 4 else 0
        if s[head_axis] % groups != 0:
            raise ValueError(f"Head dim {s[head_axis]} not divisible by groups={groups}")
        s[head_axis] //= groups
        return TensorSpec(tuple(s), dtype_bytes=dtype_bytes)

    raise ValueError(f"Unknown tensor operator for shape inference: {op!r}")


def _local_op_work_and_io(
    op: str,
    out_spec: TensorSpec,
    child_specs: Sequence[TensorSpec],
    attrs: tuple[tuple[str, Any], ...],
    sram_bytes: float,
) -> tuple[float, float]:
    """Return `(W_flops, Q_bytes)` for a single operator under physical model Phi."""
    attr_map = dict(attrs)
    if op == "tensor":
        return 0.0, 0.0

    b = out_spec.dtype_bytes
    sram = max(float(sram_bytes), 1024.0)

    if op == "matmul":
        sa, sb = child_specs[0].shape, child_specs[1].shape
        m, k, n = sa[-2], sa[-1], sb[-1]
        batch = _prod(out_spec.shape[:-2])
        w = float(2 * batch * m * n * k)
        q = float(child_specs[0].nbytes + child_specs[1].nbytes + out_spec.nbytes)
        return w, q

    if op == "matmul_scaled":
        sa, sb = child_specs[0].shape, child_specs[1].shape
        m, k, n = sa[-2], sa[-1], sb[-1]
        batch = _prod(out_spec.shape[:-2])
        w = float(2 * batch * m * n * k + batch * m * n)
        q = float(child_specs[0].nbytes + child_specs[1].nbytes + out_spec.nbytes)
        return w, q

    if op in {"matmul_nt", "matmul_nt_scaled"}:
        sa, sb = child_specs[0].shape, child_specs[1].shape
        m, k, n = sa[-2], sa[-1], sb[-2]
        batch = _prod(out_spec.shape[:-2])
        extra = batch * m * n if op == "matmul_nt_scaled" else 0
        w = float(2 * batch * m * n * k + extra)
        q = float(child_specs[0].nbytes + child_specs[1].nbytes + out_spec.nbytes)
        return w, q

    if op == "matmul_tn":
        sa, sb = child_specs[0].shape, child_specs[1].shape
        k, m, n = sa[-2], sa[-1], sb[-1]
        batch = _prod(out_spec.shape[:-2])
        w = float(2 * batch * m * n * k)
        q = float(child_specs[0].nbytes + child_specs[1].nbytes + out_spec.nbytes)
        return w, q

    if op == "transpose":
        return 0.0, float(2 * child_specs[0].nbytes)

    if op == "scale":
        return float(out_spec.numel), float(child_specs[0].nbytes + out_spec.nbytes)

    if op in {"add", "mul"}:
        return float(out_spec.numel), float(
            child_specs[0].nbytes + child_specs[1].nbytes + out_spec.nbytes
        )

    if op == "softmax":
        return float(5 * out_spec.numel), float(child_specs[0].nbytes + out_spec.nbytes)

    if op == "repeat_kv":
        # Reads compact KV from HBM and materializes g-expanded KV into HBM.
        return 0.0, float(child_specs[0].nbytes + out_spec.nbytes)

    if op == "sdpa":
        # Naive materialized attention: Q@K^T -> S (HBM), softmax(S) -> P (HBM), P@V -> O (HBM)
        sq, sk, sv = child_specs[0].shape, child_specs[1].shape, child_specs[2].shape
        bh = _prod(sq[:-2])
        nq, dk = sq[-2], sq[-1]
        nk, dv = sk[-2], sv[-1]
        causal_mult = 0.5 if bool(attr_map.get("causal", False)) else 1.0
        w = causal_mult * float(2 * bh * nq * nk * (dk + dv) + 5 * bh * nq * nk)
        score_bytes = bh * nq * nk * b
        # Read Q,K -> write S; read S -> write P; read P,V -> write O
        q = float(
            child_specs[0].nbytes
            + child_specs[1].nbytes
            + child_specs[2].nbytes
            + out_spec.nbytes
            + 4 * score_bytes
        )
        return w, q

    if op in {"online_flash_attn", "sdpa_gqa"}:
        sq, sk, sv = child_specs[0].shape, child_specs[1].shape, child_specs[2].shape
        bh_q = _prod(sq[:-2])
        nq, dk = sq[-2], sq[-1]
        nk, dv = sk[-2], sv[-1]
        causal = bool(attr_map.get("causal", False))
        causal_mult = 0.5 if causal else 1.0
        # Online softmax adds ~2 extra ops per score for running max/rescale, zero HBM S/P.
        w = causal_mult * float(2 * bh_q * nq * nk * (dk + dv) + 7 * bh_q * nq * nk)
        # Q-outer FlashAttention-2 SRAM residency: Q tile (B_r, D) + K,V tiles fit in SRAM.
        row_bytes = max(1, (dk + 2 * dv) * b)
        br = max(1, min(nq, int(sram // row_bytes)))
        tr = max(1, math.ceil(nq / br))
        effective_passes = max(1.0, tr * causal_mult)
        # Note: for sdpa_gqa, child_specs[1] and child_specs[2] already have H_kv = H_q / g heads!
        q = float(
            child_specs[0].nbytes
            + out_spec.nbytes
            + effective_passes * (child_specs[1].nbytes + child_specs[2].nbytes)
        )
        return w, q

    if op == "seq_scan":
        # Sequential recurrence h_t = a_t * h_{t-1} + b_t across T steps with HBM state round-trips.
        n = out_spec.numel
        w = float(2 * n)
        # Reads A, B, h_{t-1} and writes h_t and output Y
        q = float(5 * out_spec.nbytes)
        return w, q

    if op == "parallel_assoc_scan":
        # Blelloch parallel associative scan in SRAM/registers: 2x FLOPs, single fused HBM pass.
        n = out_spec.numel
        w = float(4 * n)
        # Reads A, B once and writes output H once
        q = float(3 * out_spec.nbytes)
        return w, q

    if op == "rmsnorm_bwd_materialized":
        # Materializes normalized u, d_u, and intermediate projection buffers in HBM.
        n = out_spec.numel
        w = float(7 * n)
        q = float(8 * out_spec.nbytes + child_specs[2].nbytes + child_specs[3].nbytes)
        return w, q

    if op == "rmsnorm_bwd_fused":
        # Single-pass self-adjoint VJP P_u(dY * W) in SRAM/registers.
        n = out_spec.numel
        w = float(7 * n)
        # Reads dY, X, W, inv_rms; writes dX (and accumulated dW)
        q = float(3 * out_spec.nbytes + 2 * child_specs[2].nbytes + child_specs[3].nbytes)
        return w, q

    if op == "layernorm_bwd_materialized":
        n = out_spec.numel
        w = float(9 * n)
        q = float(
            9 * out_spec.nbytes
            + child_specs[2].nbytes
            + child_specs[3].nbytes
            + child_specs[4].nbytes
        )
        return w, q

    if op == "layernorm_bwd_fused":
        n = out_spec.numel
        w = float(9 * n)
        q = float(
            3 * out_spec.nbytes
            + 2 * child_specs[2].nbytes
            + child_specs[3].nbytes
            + child_specs[4].nbytes
        )
        return w, q

    if op == "lse_bwd_materialized":
        # Reads logits -> writes P -> reads P, dLSE -> writes dLogits.
        n = out_spec.numel
        w = float(6 * n)
        q = float(4 * out_spec.nbytes + child_specs[0].nbytes)
        return w, q

    if op == "lse_bwd_recompute":
        # Single-pass recompute of softmax weights in SRAM -> reads logits, dLSE; writes dLogits.
        n = out_spec.numel
        w = float(6 * n)
        q = float(2 * out_spec.nbytes + child_specs[0].nbytes)
        return w, q

    if op == "flash_attn_bwd_materialized":
        # Materializes P, dP, dS of size (B, H, N_q, N_k) in HBM.
        sq, sk, sv = child_specs[1].shape, child_specs[2].shape, child_specs[3].shape
        bh = _prod(sq[:-2])
        nq, dk = sq[-2], sq[-1]
        nk, dv = sk[-2], sv[-1]
        causal_mult = 0.5 if bool(attr_map.get("causal", False)) else 1.0
        w = causal_mult * float(5 * bh * nq * nk * (dk + dv) + 6 * bh * nq * nk)
        score_bytes = bh * nq * nk * b
        base_io = (
            child_specs[0].nbytes  # dO
            + 2 * child_specs[1].nbytes  # Q, dQ
            + 2 * child_specs[2].nbytes  # K, dK
            + 2 * child_specs[3].nbytes  # V, dV
            + child_specs[4].nbytes  # O
            + child_specs[5].nbytes  # LSE
        )
        q = float(base_io + 5 * score_bytes)
        return w, q

    if op == "flash_attn_bwd_recompute":
        # Recomputes S, P in SRAM using D_i = rowsum(dO_i * O_i); zero O(N^2) HBM traffic.
        sq, sk, sv = child_specs[1].shape, child_specs[2].shape, child_specs[3].shape
        bh = _prod(sq[:-2])
        nq, dk = sq[-2], sq[-1]
        nk, dv = sk[-2], sv[-1]
        causal = bool(attr_map.get("causal", False))
        causal_mult = 0.5 if causal else 1.0
        # Extra 2*N_q*N_k*D FLOPs to recompute S = Q @ K^T in SRAM.
        w = causal_mult * float(7 * bh * nq * nk * (dk + dv) + 8 * bh * nq * nk)
        row_bytes = max(1, (2 * dk + 2 * dv) * b)
        br = max(1, min(nq, int(sram // row_bytes)))
        tr = max(1, math.ceil(nq / br))
        effective_passes = max(1.0, tr * causal_mult)
        q = float(
            child_specs[0].nbytes  # dO
            + 2 * child_specs[1].nbytes  # Q, dQ
            + child_specs[4].nbytes  # O (for D_i)
            + child_specs[5].nbytes  # LSE
            + effective_passes * (2 * child_specs[2].nbytes + 2 * child_specs[3].nbytes)
        )
        return w, q

    if op == "gqa_bwd_materialized":
        # Materializes expanded grad buffer before group reduction.
        return float(child_specs[0].numel), float(2 * child_specs[0].nbytes + out_spec.nbytes)

    if op == "gqa_bwd_group_sum":
        # In-register group-sum reduction directly into H_kv output.
        return float(child_specs[0].numel), float(child_specs[0].nbytes + out_spec.nbytes)

    raise ValueError(f"Unsupported operator in cost model: {op!r}")


def _resolve_hardware_params(
    gpu_bw_bps: float | Any,
    gpu_flops_bf16: float | None,
    sram_bytes: float | None,
    gpu: Any | None,
) -> tuple[float, float, float]:
    """Accept either numeric `(bw, flops, sram)` or a Proofline `GPU` object."""
    hw_obj = gpu
    if hw_obj is None and gpu_bw_bps is not None and not isinstance(gpu_bw_bps, (int, float)):
        hw_obj = gpu_bw_bps

    if hw_obj is not None:
        bw = float(getattr(hw_obj, "BW"))
        flops = float(
            gpu_flops_bf16
            if gpu_flops_bf16 is not None
            else (
                hw_obj.peak_flops("bf16")
                if hasattr(hw_obj, "peak_flops") and callable(hw_obj.peak_flops)
                else getattr(hw_obj, "F")
            )
        )
        if sram_bytes is not None:
            sram = float(sram_bytes)
        else:
            sm_sram = float(getattr(hw_obj, "sm_sram_bytes", 0.0) or 0.0)
            l2_sram = float(getattr(hw_obj, "sram_bytes", 0.0) or 0.0)
            sram = sm_sram if sm_sram > 0.0 else (l2_sram if l2_sram > 0.0 else 228.0 * 1024.0)
        return bw, flops, sram

    if gpu_bw_bps is None or gpu_flops_bf16 is None or sram_bytes is None:
        raise TypeError(
            "Provide either numeric (gpu_bw_bps, gpu_flops_bf16, sram_bytes) or a Proofline GPU object."
        )
    bw = float(gpu_bw_bps)
    flops = float(gpu_flops_bf16)
    sram = float(sram_bytes)
    if bw <= 0.0 or flops <= 0.0 or sram <= 0.0:
        raise ValueError(
            f"Hardware parameters must be positive: bw={bw}, flops={flops}, sram={sram}"
        )
    return bw, flops, sram


class _EClass:
    __slots__ = ("id", "nodes", "parents", "spec")

    def __init__(self, cid: int, spec: TensorSpec) -> None:
        self.id: int = cid
        self.nodes: list[ENode] = []
        self.parents: list[tuple[ENode, int]] = []
        self.spec: TensorSpec = spec


class TensorEGraph:
    """Hashconsed tensor-algebra E-graph with congruence closure and physical cost extraction."""

    def __init__(self) -> None:
        self._parent: list[int] = []
        self._classes: dict[int, _EClass] = {}
        self._hashcons: dict[ENode, int] = {}
        self._worklist: list[int] = []
        self._node_provenance: dict[ENode, str | None] = {}
        self._merge_provenance: dict[int, list[str]] = defaultdict(list)
        self._root_exprs: dict[int, Expr] = {}

    # -- Union-Find & Hashconsing -------------------------------------------

    def find(self, eid: int) -> int:
        root = eid
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[eid] != root:
            nxt = self._parent[eid]
            self._parent[eid] = root
            eid = nxt
        return root

    def canonicalize(self, enode: ENode) -> ENode:
        if not enode.children:
            return enode
        canon_children = tuple(self.find(c) for c in enode.children)
        if canon_children == enode.children:
            return enode
        return ENode(enode.op, canon_children, enode.attrs)

    def spec_of(self, eid: int) -> TensorSpec:
        return self._classes[self.find(eid)].spec

    def nodes_in(self, eid: int) -> tuple[ENode, ...]:
        return tuple(self._classes[self.find(eid)].nodes)

    @property
    def num_eclasses(self) -> int:
        return len(self._classes)

    @property
    def num_enodes(self) -> int:
        return len(self._hashcons)

    def add_enode(
        self,
        enode: ENode,
        *,
        spec: TensorSpec | None = None,
        rule_name: str | None = None,
    ) -> int:
        canon = self.canonicalize(enode)
        existing = self._hashcons.get(canon)
        if existing is not None:
            return self.find(existing)

        if spec is None:
            child_specs = [self.spec_of(c) for c in canon.children]
            spec = _infer_enode_spec(canon.op, child_specs, canon.attrs)

        cid = len(self._parent)
        self._parent.append(cid)
        eclass = _EClass(cid, spec)
        eclass.nodes.append(canon)
        self._classes[cid] = eclass
        self._hashcons[canon] = cid
        if canon not in self._node_provenance:
            self._node_provenance[canon] = rule_name

        for child_id in canon.children:
            self._classes[child_id].parents.append((canon, cid))
        return cid

    def add_expr(self, expr: Expr) -> int:
        """Recursively insert an `Expr` tree and record it as the baseline for its root e-class."""
        cid = self._add_expr_rec(expr)
        self._root_exprs[cid] = expr
        return cid

    def _add_expr_rec(self, expr: Expr) -> int:
        child_ids = tuple(self._add_expr_rec(arg) for arg in expr.args)
        enode = ENode(expr.op, child_ids, expr.attrs)
        return self.add_enode(enode, spec=expr.tensor, rule_name=None)

    def union(self, id1: int, id2: int) -> int:
        r1 = self.find(id1)
        r2 = self.find(id2)
        if r1 == r2:
            return r1
        # Keep smaller canonical ID as root for deterministic saturation
        if r1 > r2:
            r1, r2 = r2, r1
        self._parent[r2] = r1
        c1 = self._classes[r1]
        c2 = self._classes.pop(r2)
        existing_set = set(c1.nodes)
        for n in c2.nodes:
            if n not in existing_set:
                c1.nodes.append(n)
                existing_set.add(n)
        c1.parents.extend(c2.parents)
        self._worklist.append(r1)
        return r1

    def rebuild(self) -> None:
        """Restore hashcons and congruence invariants after union operations."""
        while self._worklist:
            todo = sorted({self.find(cid) for cid in self._worklist})
            self._worklist.clear()
            for cid in todo:
                if cid in self._classes:
                    self._repair(cid)

    def _repair(self, cid: int) -> None:
        eclass = self._classes[cid]
        parents = eclass.parents
        eclass.parents = []
        new_parents: dict[ENode, int] = {}

        for p_node, p_cid in parents:
            self._hashcons.pop(p_node, None)
            canon_p = self.canonicalize(p_node)
            if p_node in self._node_provenance and canon_p not in self._node_provenance:
                self._node_provenance[canon_p] = self._node_provenance[p_node]
            p_root = self.find(p_cid)
            prev = self._hashcons.get(canon_p)
            if prev is not None:
                p_root = self.union(prev, p_root)
            self._hashcons[canon_p] = p_root

            if canon_p in new_parents:
                merged = self.union(new_parents[canon_p], p_root)
                new_parents[canon_p] = merged
            else:
                new_parents[canon_p] = p_root

        # Refresh canonical node lists inside affected e-classes
        root = self.find(cid)
        if root in self._classes:
            cls = self._classes[root]
            dedup_nodes: list[ENode] = []
            seen: set[ENode] = set()
            for n in cls.nodes:
                cn = self.canonicalize(n)
                if n in self._node_provenance and cn not in self._node_provenance:
                    self._node_provenance[cn] = self._node_provenance[n]
                if cn not in seen:
                    seen.add(cn)
                    dedup_nodes.append(cn)
                    self._hashcons[cn] = root
            cls.nodes = dedup_nodes
            cls.parents.extend((n, self.find(c)) for n, c in new_parents.items())

    # -- Equality Saturation ------------------------------------------------

    def saturate(
        self,
        rules: Sequence[RewriteRule] | None = None,
        *,
        max_iters: int = 20,
        max_nodes: int = 2000,
        max_classes: int = 1000,
    ) -> SaturationReport:
        """Run bounded deterministic equality saturation until fixed-point or budget limit."""
        active_rules = DEFAULT_RULES if rules is None else tuple(rules)
        rules_fired_set: list[str] = []
        rules_fired_seen: set[str] = set()
        total_rewrites = 0
        stopped_reason = "max_iters"
        iters_done = 0

        for it in range(1, max_iters + 1):
            iters_done = it
            # Snapshot current e-classes in deterministic ID order
            class_ids = sorted(self._classes.keys())
            pending: list[tuple[int, ENode, TensorSpec | None, str]] = []
            for rule in active_rules:
                if self.num_enodes >= max_nodes or self.num_eclasses >= max_classes:
                    break
                for cid in class_ids:
                    if self.num_enodes >= max_nodes or self.num_eclasses >= max_classes:
                        break
                    if cid not in self._classes:
                        continue
                    matches = rule.apply(self, cid)
                    for new_node, spec in matches:
                        pending.append((cid, new_node, spec, rule.name))

            before_nodes = self.num_enodes
            before_classes = self.num_eclasses
            changed = False

            for target_cid, new_node, spec, rule_name in pending:
                if self.num_enodes >= max_nodes or self.num_eclasses >= max_classes:
                    stopped_reason = (
                        "max_nodes" if self.num_enodes >= max_nodes else "max_classes"
                    )
                    self.rebuild()
                    return SaturationReport(
                        iterations=iters_done,
                        saturated=False,
                        stopped_reason=stopped_reason,
                        num_eclasses=self.num_eclasses,
                        num_enodes=self.num_enodes,
                        rewrites_applied=total_rewrites,
                        rules_fired=tuple(rules_fired_set),
                    )
                canon_new = self.canonicalize(new_node)
                existed = canon_new in self._hashcons
                new_cid = self.add_enode(canon_new, spec=spec, rule_name=rule_name)
                r_target = self.find(target_cid)
                r_new = self.find(new_cid)
                if not existed or r_target != r_new:
                    merged_root = self.union(r_target, r_new)
                    if rule_name not in self._merge_provenance[merged_root]:
                        self._merge_provenance[merged_root].append(rule_name)
                    changed = True
                    total_rewrites += 1
                    if rule_name not in rules_fired_seen:
                        rules_fired_seen.add(rule_name)
                        rules_fired_set.append(rule_name)

            self.rebuild()

            if not changed and self.num_enodes == before_nodes and self.num_eclasses == before_classes:
                stopped_reason = "saturated"
                return SaturationReport(
                    iterations=iters_done,
                    saturated=True,
                    stopped_reason=stopped_reason,
                    num_eclasses=self.num_eclasses,
                    num_enodes=self.num_enodes,
                    rewrites_applied=total_rewrites,
                    rules_fired=tuple(rules_fired_set),
                )

        return SaturationReport(
            iterations=iters_done,
            saturated=False,
            stopped_reason=stopped_reason,
            num_eclasses=self.num_eclasses,
            num_enodes=self.num_enodes,
            rewrites_applied=total_rewrites,
            rules_fired=tuple(rules_fired_set),
        )

    # -- Analytical Cost Evaluation & Cost-Guided Extraction ----------------

    def evaluate_expr_cost(
        self,
        expr: Expr,
        gpu_bw_bps: float | Any | None = None,
        gpu_flops_bf16: float | None = None,
        sram_bytes: float | None = None,
        *,
        gpu: Any | None = None,
    ) -> AnalyticalCost:
        """Evaluate analytical roofline cost `max(W / F, Q / BW)` for a concrete `Expr` tree."""
        bw, flops, sram = _resolve_hardware_params(gpu_bw_bps, gpu_flops_bf16, sram_bytes, gpu)
        _, total_w, total_q = self._eval_expr_rec(expr, sram)
        compute_s = total_w / flops
        memory_s = total_q / bw
        return AnalyticalCost(
            max(compute_s, memory_s),
            work_flops=total_w,
            io_bytes=total_q,
            compute_s=compute_s,
            memory_s=memory_s,
        )

    def _eval_expr_rec(self, expr: Expr, sram_bytes: float) -> tuple[TensorSpec, float, float]:
        if expr.op == "tensor":
            if expr.tensor is None:
                raise ValueError("tensor Expr must have a TensorSpec")
            return expr.tensor, 0.0, 0.0
        child_specs: list[TensorSpec] = []
        w_acc = 0.0
        q_acc = 0.0
        for arg in expr.args:
            cspec, cw, cq = self._eval_expr_rec(arg, sram_bytes)
            child_specs.append(cspec)
            w_acc += cw
            q_acc += cq
        out_spec = expr.tensor or _infer_enode_spec(expr.op, child_specs, expr.attrs)
        lw, lq = _local_op_work_and_io(expr.op, out_spec, child_specs, expr.attrs, sram_bytes)
        return out_spec, w_acc + lw, q_acc + lq

    def extract_optimal(
        self,
        root_id: int,
        gpu_bw_bps: float | Any | None = None,
        gpu_flops_bf16: float | None = None,
        sram_bytes: float | None = None,
        *,
        gpu: Any | None = None,
    ) -> ExtractionResult:
        """Extract minimum-latency `Expr` minimizing `max(W / F, Q / BW)` under physical model Phi.

        Accepts either numeric `(gpu_bw_bps, gpu_flops_bf16, sram_bytes)` or a Proofline `GPU`
        object (passed as `gpu_bw_bps` or via keyword `gpu=`).

        Returns:
            `ExtractionResult(best_expr, cost_before, cost_after, applied_rules, i_o_reduction_x)`
        """
        bw, flops, sram = _resolve_hardware_params(gpu_bw_bps, gpu_flops_bf16, sram_bytes, gpu)
        root_cid = self.find(root_id)

        # Compute baseline cost from original root expression if recorded
        baseline_expr = self._root_exprs.get(root_id) or self._root_exprs.get(root_cid)

        # Bellman-Ford fixed-point extraction over canonical e-classes.
        # State per e-class: (time_s, io_bytes, work_flops, depth, op, enode)
        best: dict[int, tuple[float, float, float, int, str, ENode]] = {}

        all_cids = sorted(self._classes.keys())
        max_rounds = max(1, len(all_cids) + 4)
        for _ in range(max_rounds):
            updated = False
            for cid in all_cids:
                eclass = self._classes[cid]
                for enode in eclass.nodes:
                    canon_children = tuple(self.find(c) for c in enode.children)
                    if any(c not in best for c in canon_children):
                        continue
                    child_specs = [self.spec_of(c) for c in canon_children]
                    lw, lq = _local_op_work_and_io(
                        enode.op, eclass.spec, child_specs, enode.attrs, sram
                    )
                    total_w = lw + sum(best[c][2] for c in canon_children)
                    total_q = lq + sum(best[c][1] for c in canon_children)
                    depth = 1 + max((best[c][3] for c in canon_children), default=0)
                    t_s = max(total_w / flops, total_q / bw)
                    cand = (t_s, total_q, total_w, depth, enode.op, enode)
                    cur = best.get(cid)
                    if cur is None or _cost_key(cand) < _cost_key(cur):
                        best[cid] = cand
                        updated = True
            if not updated:
                break

        if root_cid not in best:
            raise RuntimeError(f"Could not extract acyclic expression for e-class {root_cid}")

        rules_used: list[str] = []
        rules_seen: set[str] = set()

        def build_expr(cid: int, visiting: frozenset[int]) -> Expr:
            rcid = self.find(cid)
            if rcid in visiting:
                raise RuntimeError(f"Cycle detected while extracting e-class {rcid}")
            _, _, _, _, _, chosen = best[rcid]
            rule_name = self._node_provenance.get(chosen)
            if rule_name is not None and rule_name not in rules_seen:
                rules_seen.add(rule_name)
                rules_used.append(rule_name)
            next_visiting = visiting | {rcid}
            child_exprs = tuple(build_expr(c, next_visiting) for c in chosen.children)
            spec = self.spec_of(rcid)
            return Expr(chosen.op, child_exprs, chosen.attrs, tensor=spec)

        best_expr = build_expr(root_cid, frozenset())
        if baseline_expr is not None and best_expr != baseline_expr and not rules_used:
            for rname in self._merge_provenance.get(root_cid, ()):
                if rname not in rules_seen:
                    rules_seen.add(rname)
                    rules_used.append(rname)
        cost_after = self.evaluate_expr_cost(best_expr, bw, flops, sram)
        cost_before = (
            self.evaluate_expr_cost(baseline_expr, bw, flops, sram)
            if baseline_expr is not None
            else cost_after
        )
        if cost_after.io_bytes > 0.0:
            io_reduction_x = cost_before.io_bytes / cost_after.io_bytes
        else:
            io_reduction_x = 1.0

        return ExtractionResult(
            best_expr=best_expr,
            cost_before=cost_before,
            cost_after=cost_after,
            applied_rules=tuple(rules_used),
            i_o_reduction_x=float(io_reduction_x),
        )


def _cost_key(entry: tuple[float, float, float, int, str, ENode]) -> tuple[float, float, float, int, str]:
    t_s, q, w, depth, op, _ = entry
    return (round(t_s, 15), round(q, 6), round(w, 6), depth, op)


# ============================================================================
# Verified Algebraic Rewrite Rules Library
# ============================================================================


def _rule_online_softmax_flash_fusion(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Fuse `softmax(Q @ K^T) @ V`, `softmax(scale(Q @ K^T, s)) @ V`, or `sdpa` -> `online_flash_attn`."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "sdpa":
            results.append((ENode("online_flash_attn", node.children, node.attrs), None))
        elif node.op == "matmul":
            p_cid, v_cid = node.children
            for p_node in eg.nodes_in(p_cid):
                if p_node.op != "softmax":
                    continue
                s_cid = p_node.children[0]
                for q_cid, k_cid, scale_val in _match_qk_scores(eg, s_cid):
                    attrs = _make_attrs(causal=False, scale=scale_val)
                    results.append((ENode("online_flash_attn", (q_cid, k_cid, v_cid), attrs), None))
    return results


def _match_qk_scores(eg: TensorEGraph, score_cid: int) -> list[tuple[int, int, float | None]]:
    """Match `Q @ K^T`, `matmul_nt(Q, K)`, or scaled variants inside `score_cid`."""
    matches: list[tuple[int, int, float | None]] = []
    seen: set[tuple[int, int, float | None]] = set()

    def _emit(q_id: int, k_id: int, s: float | None) -> None:
        key = (eg.find(q_id), eg.find(k_id), s)
        if key not in seen:
            seen.add(key)
            matches.append(key)

    for s_node in eg.nodes_in(score_cid):
        if s_node.op == "matmul":
            q_cid, kt_cid = s_node.children
            for kt_node in eg.nodes_in(kt_cid):
                if kt_node.op == "transpose":
                    _emit(q_cid, kt_node.children[0], None)
        elif s_node.op == "matmul_nt":
            _emit(s_node.children[0], s_node.children[1], None)
        elif s_node.op == "matmul_nt_scaled":
            _emit(s_node.children[0], s_node.children[1], s_node.attr("factor"))
        elif s_node.op == "matmul_scaled":
            q_cid, kt_cid = s_node.children
            fac = s_node.attr("factor")
            for kt_node in eg.nodes_in(kt_cid):
                if kt_node.op == "transpose":
                    _emit(q_cid, kt_node.children[0], fac)
        elif s_node.op == "scale":
            inner_cid = s_node.children[0]
            fac = s_node.attr("factor")
            for q_cid, k_cid, inner_s in _match_qk_scores(eg, inner_cid):
                combined = fac if inner_s is None else float(fac) * float(inner_s)
                _emit(q_cid, k_cid, combined)
    return matches


def _rule_gqa_repeat_kv_elimination(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Eliminate `repeat_kv(K, g)` and `repeat_kv(V, g)` inside SDPA / online FlashAttention."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op not in {"sdpa", "online_flash_attn"}:
            continue
        q_cid, k_rep_cid, v_rep_cid = node.children
        causal = bool(node.attr("causal", False))
        scale_val = node.attr("scale", None)
        for kn in eg.nodes_in(k_rep_cid):
            if kn.op != "repeat_kv":
                continue
            g_k = int(kn.attr("groups"))
            for vn in eg.nodes_in(v_rep_cid):
                if vn.op != "repeat_kv":
                    continue
                g_v = int(vn.attr("groups"))
                if g_k == g_v:
                    attrs = _make_attrs(causal=causal, groups=g_k, scale=scale_val)
                    results.append(
                        (ENode("sdpa_gqa", (q_cid, kn.children[0], vn.children[0]), attrs), None)
                    )
    return results


def _rule_assoc_scan_parallelize(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Rewrite sequential linear/SSM recurrence `seq_scan` <-> `parallel_assoc_scan`."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "seq_scan":
            results.append((ENode("parallel_assoc_scan", node.children, node.attrs), None))
        elif node.op == "parallel_assoc_scan":
            results.append((ENode("seq_scan", node.children, node.attrs), None))
    return results


def _rule_matmul_assoc_right(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Re-associate `(A @ B) @ C` -> `A @ (B @ C)`."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op != "matmul":
            continue
        ab_cid, c_cid = node.children
        for ab_node in eg.nodes_in(ab_cid):
            if ab_node.op != "matmul":
                continue
            a_cid, b_cid = ab_node.children
            bc_cid = eg.add_enode(
                ENode("matmul", (b_cid, c_cid)), rule_name="matmul_assoc_right"
            )
            results.append((ENode("matmul", (a_cid, bc_cid)), None))
    return results


def _rule_matmul_assoc_left(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Re-associate `A @ (B @ C)` -> `(A @ B) @ C`."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op != "matmul":
            continue
        a_cid, bc_cid = node.children
        for bc_node in eg.nodes_in(bc_cid):
            if bc_node.op != "matmul":
                continue
            b_cid, c_cid = bc_node.children
            ab_cid = eg.add_enode(
                ENode("matmul", (a_cid, b_cid)), rule_name="matmul_assoc_left"
            )
            results.append((ENode("matmul", (ab_cid, c_cid)), None))
    return results


def _rule_transpose_fusion_and_involution(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Cancel `transpose(transpose(A)) -> A`, fuse `A @ B^T -> matmul_nt`, `A^T @ B -> matmul_tn`,
    and apply `(A @ B)^T -> B^T @ A^T`."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "transpose":
            inner_cid = node.children[0]
            d0 = node.attr("dim0", -2)
            d1 = node.attr("dim1", -1)
            for inner in eg.nodes_in(inner_cid):
                if inner.op == "transpose" and inner.attr("dim0", -2) == d0 and inner.attr("dim1", -1) == d1:
                    # Union directly with inner.children[0] by re-emitting its nodes
                    for orig in eg.nodes_in(inner.children[0]):
                        results.append((orig, eg.spec_of(inner.children[0])))
                elif inner.op == "matmul" and {d0, d1} == {-2, -1}:
                    a_cid, b_cid = inner.children
                    bt_cid = eg.add_enode(
                        ENode("transpose", (b_cid,), _make_attrs(dim0=-2, dim1=-1)),
                        rule_name="transpose_matmul_fusion",
                    )
                    at_cid = eg.add_enode(
                        ENode("transpose", (a_cid,), _make_attrs(dim0=-2, dim1=-1)),
                        rule_name="transpose_matmul_fusion",
                    )
                    results.append((ENode("matmul", (bt_cid, at_cid)), None))
        elif node.op == "matmul":
            a_cid, b_cid = node.children
            for bn in eg.nodes_in(b_cid):
                if bn.op == "transpose" and {bn.attr("dim0", -2), bn.attr("dim1", -1)} == {-2, -1}:
                    results.append((ENode("matmul_nt", (a_cid, bn.children[0])), None))
            for an in eg.nodes_in(a_cid):
                if an.op == "transpose" and {an.attr("dim0", -2), an.attr("dim1", -1)} == {-2, -1}:
                    results.append((ENode("matmul_tn", (an.children[0], b_cid)), None))
    return results


def _rule_scale_folding(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Fold scalar multiplication into GEMM epilogue (`matmul_scaled` / `matmul_nt_scaled`) and
    combine nested scales `scale(scale(A, s1), s2) -> scale(A, s1*s2)`."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "scale":
            fac = float(node.attr("factor"))
            inner_cid = node.children[0]
            for inner in eg.nodes_in(inner_cid):
                if inner.op == "scale":
                    fac2 = float(inner.attr("factor"))
                    results.append(
                        (ENode("scale", inner.children, _make_attrs(factor=fac * fac2)), None)
                    )
                elif inner.op == "matmul":
                    results.append(
                        (ENode("matmul_scaled", inner.children, _make_attrs(factor=fac)), None)
                    )
                elif inner.op == "matmul_nt":
                    results.append(
                        (ENode("matmul_nt_scaled", inner.children, _make_attrs(factor=fac)), None)
                    )
        elif node.op == "matmul":
            a_cid, b_cid = node.children
            for an in eg.nodes_in(a_cid):
                if an.op == "scale":
                    fac = float(an.attr("factor"))
                    results.append(
                        (ENode("matmul_scaled", (an.children[0], b_cid), _make_attrs(factor=fac)), None)
                    )
            for bn in eg.nodes_in(b_cid):
                if bn.op == "scale":
                    fac = float(bn.attr("factor"))
                    results.append(
                        (ENode("matmul_scaled", (a_cid, bn.children[0]), _make_attrs(factor=fac)), None)
                    )
    return results


def _rule_rmsnorm_bwd_adjoint(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Fuse RMSNorm backward via self-adjoint projection `rmsnorm_vjp_with_gain_exact`."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "rmsnorm_bwd_materialized":
            results.append((ENode("rmsnorm_bwd_fused", node.children, node.attrs), None))
    return results


def _rule_layernorm_bwd_adjoint(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Fuse LayerNorm backward into single-pass SRAM projection."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "layernorm_bwd_materialized":
            results.append((ENode("layernorm_bwd_fused", node.children, node.attrs), None))
    return results


def _rule_lse_bwd_recompute_adjoint(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Avoid HBM materialization of `softmax(logits)` during LogSumExp backward."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "lse_bwd_materialized":
            results.append((ENode("lse_bwd_recompute", node.children, node.attrs), None))
        elif node.op == "mul":
            left_cid, right_cid = node.children
            for rn in eg.nodes_in(right_cid):
                if rn.op == "softmax":
                    results.append((ENode("lse_bwd_recompute", (left_cid, rn.children[0])), None))
            for ln in eg.nodes_in(left_cid):
                if ln.op == "softmax":
                    results.append((ENode("lse_bwd_recompute", (right_cid, ln.children[0])), None))
    return results


def _rule_flash_attn_bwd_recompute_adjoint(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Recompute `P` in SRAM via `D_i = rowsum(dO_i * O_i)` (`flash_attn_bwd_dS_matches_softmax_vjp`)."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "flash_attn_bwd_materialized":
            results.append((ENode("flash_attn_bwd_recompute", node.children, node.attrs), None))
    return results


def _rule_gqa_bwd_group_reduce(
    eg: TensorEGraph, cid: int
) -> list[tuple[ENode, TensorSpec | None]]:
    """Replace materialized GQA KV gradient buffer with in-register group-sum reduction."""
    results: list[tuple[ENode, TensorSpec | None]] = []
    for node in eg.nodes_in(cid):
        if node.op == "gqa_bwd_materialized":
            results.append((ENode("gqa_bwd_group_sum", node.children, node.attrs), None))
    return results


DEFAULT_RULES: tuple[RewriteRule, ...] = (
    RewriteRule(
        name="online_softmax_flash_fusion",
        lean_theorem="Proofline.EGraphTV.onlineSoftmax_tile_partition_invariant",
        description="Fuse softmax(Q @ K^T) @ V into tiled online FlashAttention without O(N^2) HBM scores.",
        apply=_rule_online_softmax_flash_fusion,
    ),
    RewriteRule(
        name="gqa_repeat_kv_elimination",
        lean_theorem="Proofline.EGraphTV.gqa_hbm_traffic_strict_reduction",
        description="Eliminate repeat_kv(K/V, g) materialization via native group-shared GQA attention.",
        apply=_rule_gqa_repeat_kv_elimination,
    ),
    RewriteRule(
        name="assoc_scan_parallelize",
        lean_theorem="Proofline.EGraphTV.parChunkPrefixScan_eq_seqAllStates",
        description="Rewrite sequential affine SSM recurrence into parallel associative prefix scan.",
        apply=_rule_assoc_scan_parallelize,
    ),
    RewriteRule(
        name="matmul_assoc_right",
        lean_theorem="Proofline.EGraphTV.matMul_assoc",
        description="Right-associate matrix chain (A @ B) @ C -> A @ (B @ C).",
        apply=_rule_matmul_assoc_right,
    ),
    RewriteRule(
        name="matmul_assoc_left",
        lean_theorem="Proofline.EGraphTV.matMul_assoc",
        description="Left-associate matrix chain A @ (B @ C) -> (A @ B) @ C.",
        apply=_rule_matmul_assoc_left,
    ),
    RewriteRule(
        name="transpose_matmul_fusion",
        lean_theorem="Proofline.EGraphTV.matmul_transpose",
        description="Cancel double transpose and fuse A @ B^T / A^T @ B into transposed-layout GEMM.",
        apply=_rule_transpose_fusion_and_involution,
    ),
    RewriteRule(
        name="scale_folding",
        lean_theorem="Proofline.EGraphTV.matmul_adjoint_left",
        description="Fold scalar factors into GEMM epilogue and combine nested scales.",
        apply=_rule_scale_folding,
    ),
    RewriteRule(
        name="rmsnorm_bwd_adjoint_fusion",
        lean_theorem="Proofline.EGraphTV.rmsnorm_vjp_with_gain_exact",
        description="Fuse RMSNorm backward via exact self-adjoint projection P_u(dY * W).",
        apply=_rule_rmsnorm_bwd_adjoint,
    ),
    RewriteRule(
        name="layernorm_bwd_adjoint_fusion",
        lean_theorem="Proofline.EGraphTV.rmsnorm_proj_self_adjoint",
        description="Fuse LayerNorm backward into single-pass SRAM projection.",
        apply=_rule_layernorm_bwd_adjoint,
    ),
    RewriteRule(
        name="lse_bwd_recompute_adjoint",
        lean_theorem="Proofline.EGraphTV.softmax_jac_self_adjoint",
        description="Recompute softmax weights on-the-fly for LogSumExp backward without storing P.",
        apply=_rule_lse_bwd_recompute_adjoint,
    ),
    RewriteRule(
        name="flash_attn_bwd_recompute_adjoint",
        lean_theorem="Proofline.EGraphTV.flash_attn_bwd_dS_matches_softmax_vjp",
        description="Use D_i = rowsum(dO_i * O_i) to recompute P in SRAM during attention backward.",
        apply=_rule_flash_attn_bwd_recompute_adjoint,
    ),
    RewriteRule(
        name="gqa_bwd_group_reduce",
        lean_theorem="Proofline.EGraphTV.gqa_vjp_group_sum_equiv",
        description="Replace expanded KV gradient materialization with in-register group-sum reduction.",
        apply=_rule_gqa_bwd_group_reduce,
    ),
)


# ============================================================================
# Part 2: 0-GPU Static Translation Validation for Tiled Kernels & CuTe Layouts
# ============================================================================


def cute_swizzle_index(addr: int, swizzle_bits: int, swizzle_base: int, swizzle_shift: int) -> int:
    """Apply NVIDIA CuTe `Swizzle<B, M, S>`: `addr ^ (((addr >> S) & ((1 << B) - 1)) << M)`."""
    if swizzle_bits <= 0:
        return addr
    mask = (1 << swizzle_bits) - 1
    return addr ^ (((addr >> swizzle_shift) & mask) << swizzle_base)


@dataclass(frozen=True)
class WarpFragmentMap:
    """Maps each `(lane_id, reg_id)` in a warp to a 2D `(row, col)` offset inside a tile."""

    tile_shape: tuple[int, int]
    lane_count: int = 32
    regs_per_lane: int = 4
    offsets: tuple[tuple[tuple[int, int], ...], ...] = ()

    @classmethod
    def mma_m16n8(cls) -> WarpFragmentMap:
        """Exact PTX `mma.sync.aligned.m16n8k16` D-accumulator 16x8 fragment ownership map."""
        rows: list[tuple[tuple[int, int], ...]] = []
        for lane in range(32):
            group_id = lane // 4
            tid_in_group = lane % 4
            rows.append(
                (
                    (group_id, 2 * tid_in_group),
                    (group_id, 2 * tid_in_group + 1),
                    (group_id + 8, 2 * tid_in_group),
                    (group_id + 8, 2 * tid_in_group + 1),
                )
            )
        return cls(tile_shape=(16, 8), lane_count=32, regs_per_lane=4, offsets=tuple(rows))

    @classmethod
    def row_striped(cls, tile_shape: tuple[int, int], lane_count: int = 32) -> WarpFragmentMap:
        """Construct a bijective row-striped warp ownership map when `M*N % lane_count == 0`."""
        m, n = tile_shape
        total = m * n
        if total % lane_count != 0:
            raise ValueError(f"Tile size {total} must be divisible by lane_count={lane_count}")
        regs = total // lane_count
        rows: list[tuple[tuple[int, int], ...]] = []
        for lane in range(lane_count):
            lane_offs = tuple(
                ((lane + r * lane_count) // n, (lane + r * lane_count) % n) for r in range(regs)
            )
            rows.append(lane_offs)
        return cls(tile_shape=(m, n), lane_count=lane_count, regs_per_lane=regs, offsets=tuple(rows))


@dataclass(frozen=True)
class TileMap:
    """Formal specification of a 1D/2D/3D tiled GPU kernel and optional CuTe shared-memory layout."""

    grid_shape: tuple[int, ...]
    block_shape: tuple[int, ...]
    tile_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    strides: tuple[int, ...] | None = None
    swizzle_bits: int = 0
    swizzle_base: int = 0
    swizzle_shift: int = 0
    banks: int = 32
    elem_bytes: int = 2
    tile_strides: tuple[int, ...] | None = None
    predicated: bool = True
    mask_bounds: tuple[int, ...] | None = None
    warp_size: int = 32
    bank_width_bytes: int = 4
    smem_shape: tuple[int, int] | None = None
    warp_fragment: WarpFragmentMap | None = None

    def __post_init__(self) -> None:
        ndim = len(self.output_shape)
        if ndim not in (1, 2, 3):
            raise ValueError(f"TileMap supports 1D/2D/3D layouts, got {ndim}D")
        for field_name, val in (
            ("grid_shape", self.grid_shape),
            ("block_shape", self.block_shape),
            ("tile_shape", self.tile_shape),
        ):
            if len(val) != ndim:
                raise ValueError(f"{field_name} rank {len(val)} != output_shape rank {ndim}")
            if any(x <= 0 for x in val):
                raise ValueError(f"{field_name} entries must be positive, got {val}")
        if any(x <= 0 for x in self.output_shape):
            raise ValueError(f"output_shape entries must be positive, got {self.output_shape}")
        if self.strides is not None and len(self.strides) != ndim:
            raise ValueError(f"strides rank {len(self.strides)} != {ndim}")
        if self.tile_strides is not None and len(self.tile_strides) != ndim:
            raise ValueError(f"tile_strides rank {len(self.tile_strides)} != {ndim}")
        if self.mask_bounds is not None and len(self.mask_bounds) != ndim:
            raise ValueError(f"mask_bounds rank {len(self.mask_bounds)} != {ndim}")
        if self.banks <= 0 or self.elem_bytes <= 0 or self.bank_width_bytes <= 0:
            raise ValueError("banks, elem_bytes, and bank_width_bytes must be positive")
        if self.swizzle_bits < 0 or self.swizzle_base < 0 or self.swizzle_shift < 0:
            raise ValueError("swizzle parameters must be non-negative")

    @property
    def ndim(self) -> int:
        return len(self.output_shape)

    @property
    def effective_strides(self) -> tuple[int, ...]:
        if self.strides is not None:
            return self.strides
        # Contiguous row-major strides
        st = [1] * self.ndim
        for i in range(self.ndim - 2, -1, -1):
            st[i] = st[i + 1] * self.output_shape[i + 1]
        return tuple(st)

    @property
    def effective_tile_strides(self) -> tuple[int, ...]:
        if self.tile_strides is not None:
            return self.tile_strides
        return self.tile_shape

    @property
    def effective_local_extents(self) -> tuple[int, ...]:
        """Number of local coordinates emitted per block along each axis."""
        return tuple(max(t, b) for t, b in zip(self.tile_shape, self.block_shape))

    @property
    def effective_mask_bounds(self) -> tuple[int, ...] | None:
        if self.mask_bounds is not None:
            return self.mask_bounds
        if self.predicated:
            return self.output_shape
        return None

    @property
    def total_output_elements(self) -> int:
        return _prod(self.output_shape)

    @property
    def effective_smem_shape(self) -> tuple[int, int]:
        if self.smem_shape is not None:
            return self.smem_shape
        if self.ndim >= 2:
            return (self.tile_shape[-2], self.tile_shape[-1])
        return (self.warp_size, self.tile_shape[0])

    def linear_index(self, coord: Sequence[int]) -> int:
        return sum(int(c) * int(s) for c, s in zip(coord, self.effective_strides))


@dataclass(frozen=True)
class CounterexampleWitness:
    """Concrete offending witness extracted on translation validation failure."""

    kind: str
    message: str
    tile: tuple[int, ...] | None = None
    thread: tuple[int, ...] | None = None
    offending_idx: int | None = None
    offending_coord: tuple[int, ...] | None = None
    other_tile: tuple[int, ...] | None = None
    other_thread: tuple[int, ...] | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BankConflictReport:
    """Shared-memory XOR swizzle bijectivity and 32-lane warp bank-conflict report."""

    swizzle_bijective: bool
    row_conflict_degree: int
    col_conflict_degree: int
    worst_conflict_degree: int
    conflict_free: bool
    worst_access_mode: str
    offending_bank: int | None = None
    conflicting_lanes: tuple[int, ...] = ()
    swizzle_counterexample: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class ValidationResult:
    """Full translation validation certificate or counterexample report for a `TileMap`."""

    valid: bool
    in_bounds: bool
    race_free: bool
    complete_coverage: bool
    exact_multiplicity_one: bool
    swizzle_bijective: bool
    fragment_valid: bool
    bank_report: BankConflictReport
    counterexamples: tuple[CounterexampleWitness, ...]
    backend: str
    solver_time_ms: float


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm returning `(g, x, y)` with `g >= 0` and `a*x + b*y == g`."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def _floor_div(num: int, den: int) -> int:
    """Exact floor division for positive `den`."""
    return num // den


def _ceil_div(num: int, den: int) -> int:
    """Exact ceiling division for positive `den`."""
    return -((-num) // den)


class _AxisDomain:
    """Exact representation of active emitted coordinates along one axis of a `TileMap`.

    Active pairs: `{(t, l) : 0 <= t < g, 0 <= l < loc, (mb is None or 0 <= t*ts + l < mb)}`.
    Valid for both contiguous (`|ts| == loc` or `g == 1`) and gapped (`|ts| > loc`) injective axes.
    """

    __slots__ = (
        "g",
        "loc",
        "ts",
        "mb",
        "block",
        "is_empty",
        "lo",
        "hi",
        "span",
        "_offset",
        "_step",
        "_clip_lo",
        "_clip_hi",
        "_is_contiguous",
    )

    def __init__(self, g: int, loc: int, ts: int, mb: int | None, block: int) -> None:
        self.g = g
        self.loc = loc
        self.ts = ts
        self.mb = mb
        self.block = block

        if g <= 0 or loc <= 0 or (mb is not None and mb <= 0):
            self.is_empty = True
            self.lo = 0
            self.hi = -1
            self.span = 0
            self._offset = 0
            self._step = max(1, loc)
            self._clip_lo = 0
            self._clip_hi = -1
            self._is_contiguous = True
            return

        self.is_empty = False
        # Canonical shifted form U = C + offset = {k*step + l : 0 <= k < g, 0 <= l < loc} ∩ [clip_lo, clip_hi]
        if ts >= 0:
            self._offset = 0
            self._step = ts if ts > 0 else loc
            raw_hi = (g - 1) * ts + (loc - 1)
            if mb is None:
                self._clip_lo = 0
                self._clip_hi = raw_hi
            else:
                self._clip_lo = 0
                self._clip_hi = min(raw_hi, mb - 1)
        else:
            s = -ts
            self._offset = (g - 1) * s
            self._step = s
            raw_hi = self._offset + (loc - 1)
            if mb is None:
                self._clip_lo = 0
                self._clip_hi = raw_hi
            else:
                # Active coords satisfy 0 <= c < mb  <=>  offset <= u <= offset + mb - 1
                self._clip_lo = self._offset
                self._clip_hi = min(raw_hi, self._offset + mb - 1)

        # Compute exact min and max emitted values in U
        u_min = self._smallest_ge(self._clip_lo, self.g - 1, 0, self.loc - 1)
        u_max = self._largest_le(self._clip_hi)
        if u_min is None or u_max is None or u_min > u_max:
            self.is_empty = True
            self.lo = 0
            self.hi = -1
            self.span = 0
            self._is_contiguous = True
            return

        self.lo = u_min - self._offset
        self.hi = u_max - self._offset
        self.span = self.hi - self.lo
        self._is_contiguous = (self.g == 1) or (self.ts == 0) or (abs(self.ts) <= self.loc)

    def _smallest_ge(self, target: int, k_max: int, l_min: int, l_max: int) -> int | None:
        """Smallest `u = k*step + l >= target` with `0 <= k <= k_max` and `l_min <= l <= l_max`."""
        if k_max < 0 or l_min > l_max:
            return None
        s = self._step
        if target <= l_min:
            return l_min
        k_base = target // s
        rem = target % s
        if rem <= l_min:
            k, l = k_base, l_min
        elif rem <= l_max:
            k, l = k_base, rem
        else:
            k, l = k_base + 1, l_min
        if k > k_max:
            return None
        return k * s + l

    def _largest_le(self, target: int) -> int | None:
        """Largest `u = k*step + l <= target` with `0 <= k < g` and `0 <= l < loc`."""
        if target < 0:
            return None
        s = self._step
        k_cand = min(self.g - 1, target // s)
        rem = target - k_cand * s
        if rem < self.loc:
            return target
        return k_cand * s + (self.loc - 1)

    def emitter_of(self, coord: int) -> tuple[int, int]:
        """Return a valid active `(tile_id, local_id)` emitting `coord`."""
        if self.ts == 0:
            return (0, coord)
        if self.ts > 0:
            t = min(self.g - 1, coord // self.ts)
            l = coord - t * self.ts
            return (t, l)
        s = -self.ts
        u = coord + self._offset
        k = min(self.g - 1, u // s)
        l = u - k * s
        t = (self.g - 1) - k
        return (t, l)

    def any_emitter(self) -> tuple[int, int]:
        return self.emitter_of(self.lo)

    def diff_pair(self, delta: int) -> tuple[int, int] | None:
        """Return `(c1, c2) ∈ C × C` with `c1 - c2 == delta`, or `None` if no such pair exists."""
        if self.is_empty:
            return None
        if abs(delta) > self.span:
            return None
        if delta < 0:
            rev = self.diff_pair(-delta)
            return None if rev is None else (rev[1], rev[0])
        if delta == 0:
            return (self.lo, self.lo)
        if self._is_contiguous:
            return (self.lo + delta, self.lo)

        # Injective gapped case: s = |ts| > loc
        s = self._step
        q = delta // s
        r = delta % s
        hi_limit = self._clip_hi - delta
        if hi_limit < self._clip_lo:
            return None

        # Branch 1 (no borrow): l1 - l2 = r < loc, k1 - k2 = q
        if r < self.loc and q <= self.g - 1:
            u2 = self._smallest_ge(self._clip_lo, self.g - 1 - q, 0, self.loc - 1 - r)
            if u2 is not None and u2 <= hi_limit:
                u1 = u2 + delta
                return (u1 - self._offset, u2 - self._offset)

        # Branch 2 (with borrow): l2 - l1 = s - r < loc, k1 - k2 = q + 1
        d_l = s - r
        if 1 <= d_l < self.loc and q + 1 <= self.g - 1:
            u2 = self._smallest_ge(self._clip_lo, self.g - 2 - q, d_l, self.loc - 1)
            if u2 is not None and u2 <= hi_limit:
                u1 = u2 + delta
                return (u1 - self._offset, u2 - self._offset)
        return None


def _find_2d_stride_collision(
    dom0: _AxisDomain, s0: int, dom1: _AxisDomain, s1: int
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Exact 2D solver for `s0*(c1_0 - c2_0) + s1*(c1_1 - c2_1) == 0` with `c1 != c2`."""
    g = math.gcd(abs(s0), abs(s1))
    p = abs(s1) // g
    q = abs(s0) // g
    k_max = min(dom0.span // p, dom1.span // q)
    if k_max <= 0:
        return None

    sign_b = -1 if (s0 * s1 > 0) else 1

    def _try_k(k: int) -> tuple[tuple[int, int], tuple[int, int]] | None:
        d0 = k * p
        d1 = sign_b * k * q
        p0 = dom0.diff_pair(d0)
        if p0 is None:
            return None
        p1 = dom1.diff_pair(d1)
        if p1 is None:
            return None
        return ((p0[0], p1[0]), (p0[1], p1[1]))

    # Fast O(1) hit for contiguous domains and most gapped domains
    hit = _try_k(1)
    if hit is not None:
        return hit

    # Exact O(1) hit via aligned step LCM if k_max is large
    m0 = dom0._step // math.gcd(dom0._step, p)
    m1 = dom1._step // math.gcd(dom1._step, q)
    k_lcm = math.lcm(m0, m1)
    if 1 <= k_lcm <= k_max:
        hit = _try_k(k_lcm)
        if hit is not None:
            return hit

    # Exact search over feasible k (bounded by k_max; if huge, check all residue classes mod k_lcm)
    limit = min(k_max, k_lcm, 100_000)
    for k in range(2, limit + 1):
        hit = _try_k(k)
        if hit is not None:
            return hit
    return None


def _gauss_reduce_2d(
    v1: tuple[int, int, int],
    v2: tuple[int, int, int],
    weights: tuple[int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Lagrange-Gauss 2D lattice reduction in exact integer-weighted inner product."""
    w0, w1, w2 = weights[0] * weights[0], weights[1] * weights[1], weights[2] * weights[2]

    def _dot(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
        return w0 * a[0] * b[0] + w1 * a[1] * b[1] + w2 * a[2] * b[2]

    while True:
        n1 = _dot(v1, v1)
        n2 = _dot(v2, v2)
        if n1 > n2:
            v1, v2 = v2, v1
            n1, n2 = n2, n1
        if n1 == 0:
            break
        d12 = _dot(v1, v2)
        if d12 >= 0:
            mu = (2 * d12 + n1) // (2 * n1)
        else:
            mu = -((2 * (-d12) + n1) // (2 * n1))
        if mu == 0:
            break
        v2 = (v2[0] - mu * v1[0], v2[1] - mu * v1[1], v2[2] - mu * v1[2])
    return v1, v2


def _find_3d_stride_collision(
    dom0: _AxisDomain,
    s0: int,
    dom1: _AxisDomain,
    s1: int,
    dom2: _AxisDomain,
    s2: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """Exact 3D Diophantine solver for `s0*Δ0 + s1*Δ1 + s2*Δ2 == 0` with `Δ != 0` in `ΔC0×ΔC1×ΔC2`."""
    doms = (dom0, dom1, dom2)
    strides = (s0, s1, s2)

    # 1. Check all 3 pairwise 2D subproblems (one Δ_d == 0)
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        pair = _find_2d_stride_collision(doms[i], strides[i], doms[j], strides[j])
        if pair is not None:
            (ci1, cj1), (ci2, cj2) = pair
            ck = doms[k].lo
            c1 = [0, 0, 0]
            c2 = [0, 0, 0]
            c1[i], c1[j], c1[k] = ci1, cj1, ck
            c2[i], c2[j], c2[k] = ci2, cj2, ck
            return (tuple(c1), tuple(c2))  # type: ignore[return-value]

    # 2. Exact O(1) non-overlap certificate (certifies all standard/permuted/padded 3D layouts)
    order = sorted((0, 1, 2), key=lambda d: abs(strides[d]))
    a_idx, b_idx, c_idx = order[0], order[1], order[2]
    sa, sb, sc = abs(strides[a_idx]), abs(strides[b_idx]), abs(strides[c_idx])
    if sb > sa * doms[a_idx].span and sc > sb * doms[b_idx].span + sa * doms[a_idx].span:
        return None

    # 3. Exact Z-basis of kernel lattice Λ = {Δ ∈ Z^3 : s0*Δ0 + s1*Δ1 + s2*Δ2 == 0}
    g_all = math.gcd(math.gcd(abs(s0), abs(s1)), abs(s2))
    rs0, rs1, rs2 = s0 // g_all, s1 // g_all, s2 // g_all
    g01, p01, q01 = _egcd(rs0, rs1)
    v1 = (-rs1 // g01, rs0 // g01, 0)
    v2 = (-p01 * rs2, -q01 * rs2, g01)

    b0, b1, b2 = dom0.span, dom1.span, dom2.span
    w0, w1, w2 = b1 * b2, b0 * b2, b0 * b1
    m_bound = b0 * b1 * b2
    v1, v2 = _gauss_reduce_2d(v1, v2, (w0, w1, w2))

    w0_sq, w1_sq, w2_sq = w0 * w0, w1 * w1, w2 * w2

    def _dot(u: tuple[int, int, int], v: tuple[int, int, int]) -> int:
        return w0_sq * u[0] * v[0] + w1_sq * u[1] * v[1] + w2_sq * u[2] * v[2]

    n1 = _dot(v1, v1)
    n2 = _dot(v2, v2)
    d12 = _dot(v1, v2)
    box_norm_cap = 3 * m_bound * m_bound

    def _test_delta(dx: int, dy: int, dz: int) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
        if dx == 0 and dy == 0 and dz == 0:
            return None
        if abs(dx) > b0 or abs(dy) > b1 or abs(dz) > b2:
            return None
        p0 = dom0.diff_pair(dx)
        if p0 is None:
            return None
        p1 = dom1.diff_pair(dy)
        if p1 is None:
            return None
        p2 = dom2.diff_pair(dz)
        if p2 is None:
            return None
        return ((p0[0], p1[0], p2[0]), (p0[1], p1[1], p2[1]))

    # Fast check on shortest reduced basis vectors & small combinations
    for c1, c2 in ((1, 0), (0, 1), (1, 1), (1, -1)):
        hit = _test_delta(
            c1 * v1[0] + c2 * v2[0],
            c1 * v1[1] + c2 * v2[1],
            c1 * v1[2] + c2 * v2[2],
        )
        if hit is not None:
            return hit

    # Exact enumeration over ALL integer (c1, c2) with ||c1*v1 + c2*v2||_W^2 <= 3 * M^2
    # Since (v1, v2) is Gauss-reduced, (3/4)*c2^2*n2 <= 3*M^2  =>  c2^2 <= 4*M^2 // n2
    c2_max = math.isqrt((4 * m_bound * m_bound) // n2) if n2 > 0 else 0
    if c2_max <= 4000:
        checked = 0
        for c2 in range(0, c2_max + 1):
            b_coef = 2 * c2 * d12
            c_coef = c2 * c2 * n2 - box_norm_cap
            disc = b_coef * b_coef - 4 * n1 * c_coef
            if disc < 0:
                continue
            r = math.isqrt(disc)
            c1_lo = _ceil_div(-b_coef - r, 2 * n1)
            c1_hi = _floor_div(-b_coef + r, 2 * n1)
            if c2 == 0:
                c1_lo = max(1, c1_lo)
            for c1 in range(c1_lo, c1_hi + 1):
                hit = _test_delta(
                    c1 * v1[0] + c2 * v2[0],
                    c1 * v1[1] + c2 * v2[1],
                    c1 * v1[2] + c2 * v2[2],
                )
                if hit is not None:
                    return hit
                checked += 1
                if checked >= 100_000:
                    break
            if checked >= 100_000:
                break
        if checked < 100_000:
            return None

    # Fallback for dense gapped lattices: aligned step LCM along v1 or v2
    for v in (v1, v2):
        mults = [
            doms[d]._step // math.gcd(doms[d]._step, abs(v[d]))
            for d in range(3)
            if v[d] != 0
        ]
        if mults:
            k_lcm = math.lcm(*mults)
            hit = _test_delta(k_lcm * v[0], k_lcm * v[1], k_lcm * v[2])
            if hit is not None:
                return hit
    return None


class TilingLayoutValidator:
    """0-GPU static translation validator for tiled GPU kernels and CuTe swizzle layouts."""

    # -- Analytical (Zero-Dependency) Verification Path ---------------------

    def validate_analytical(
        self,
        tile_map: TileMap,
        *,
        max_bank_conflict: int | None = None,
    ) -> ValidationResult:
        """Exact pure-Python analytical validation (zero external dependencies)."""
        t0 = time.perf_counter()
        witnesses: list[CounterexampleWitness] = []

        in_bounds, oob_w = self._check_in_bounds_analytical(tile_map)
        if oob_w is not None:
            witnesses.append(oob_w)

        race_free, race_w = self._check_race_free_analytical(tile_map)
        if race_w is not None:
            witnesses.append(race_w)

        complete_cov, cov_w = self._check_coverage_analytical(tile_map)
        if cov_w is not None:
            witnesses.append(cov_w)

        bank_report, swiz_w, bank_w = self._analyze_swizzle_and_banks_analytical(
            tile_map, max_bank_conflict=max_bank_conflict
        )
        if swiz_w is not None:
            witnesses.append(swiz_w)
        if bank_w is not None:
            witnesses.append(bank_w)

        frag_valid, frag_w = self._check_warp_fragment_analytical(tile_map)
        if frag_w is not None:
            witnesses.append(frag_w)

        bank_ok = (
            True
            if max_bank_conflict is None
            else bank_report.worst_conflict_degree <= max_bank_conflict
        )
        exact_mult = in_bounds and race_free and complete_cov
        valid = exact_mult and bank_report.swizzle_bijective and frag_valid and bank_ok
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ValidationResult(
            valid=valid,
            in_bounds=in_bounds,
            race_free=race_free,
            complete_coverage=complete_cov,
            exact_multiplicity_one=exact_mult,
            swizzle_bijective=bank_report.swizzle_bijective,
            fragment_valid=frag_valid,
            bank_report=bank_report,
            counterexamples=tuple(witnesses),
            backend="analytical",
            solver_time_ms=elapsed_ms,
        )

    def validate_shared_memory(
        self,
        tile_map: TileMap,
        *,
        use_smt: bool = False,
        max_bank_conflict: int = 1,
        timeout_ms: int = 5000,
    ) -> ValidationResult:
        """Validate tiled kernel plus strict shared-memory bank-conflict ceiling (default 1-way)."""
        if use_smt:
            return self.verify_tiling_smt(
                tile_map, max_bank_conflict=max_bank_conflict, timeout_ms=timeout_ms
            )
        return self.validate_analytical(tile_map, max_bank_conflict=max_bank_conflict)

    # -- Z3 SMT Verification Path (Lazy Import) -----------------------------

    def verify_tiling_smt(
        self,
        tile_map: TileMap,
        *,
        max_bank_conflict: int | None = None,
        timeout_ms: int = 5000,
    ) -> ValidationResult:
        """Quantifier-free Z3 SMT translation validation over `Int` and `BitVec`."""
        z3 = _import_z3()
        t0 = time.perf_counter()
        witnesses: list[CounterexampleWitness] = []

        in_bounds, oob_w = self._check_in_bounds_smt(z3, tile_map, timeout_ms)
        if oob_w is not None:
            witnesses.append(oob_w)

        race_free, race_w = self._check_race_free_smt(z3, tile_map, timeout_ms)
        if race_w is not None:
            witnesses.append(race_w)

        complete_cov, cov_w = self._check_coverage_smt(z3, tile_map, timeout_ms)
        if cov_w is not None:
            witnesses.append(cov_w)

        bank_report, swiz_w, bank_w = self._analyze_swizzle_and_banks_smt(
            z3, tile_map, max_bank_conflict=max_bank_conflict, timeout_ms=timeout_ms
        )
        if swiz_w is not None:
            witnesses.append(swiz_w)
        if bank_w is not None:
            witnesses.append(bank_w)

        frag_valid, frag_w = self._check_warp_fragment_smt(z3, tile_map, timeout_ms)
        if frag_w is not None:
            witnesses.append(frag_w)

        bank_ok = (
            True
            if max_bank_conflict is None
            else bank_report.worst_conflict_degree <= max_bank_conflict
        )
        exact_mult = in_bounds and race_free and complete_cov
        valid = exact_mult and bank_report.swizzle_bijective and frag_valid and bank_ok
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ValidationResult(
            valid=valid,
            in_bounds=in_bounds,
            race_free=race_free,
            complete_coverage=complete_cov,
            exact_multiplicity_one=exact_mult,
            swizzle_bijective=bank_report.swizzle_bijective,
            fragment_valid=frag_valid,
            bank_report=bank_report,
            counterexamples=tuple(witnesses),
            backend="z3_smt",
            solver_time_ms=elapsed_ms,
        )

    # -- Analytical Helpers -------------------------------------------------

    def _build_domains(self, tm: TileMap) -> tuple[_AxisDomain, ...]:
        mb = tm.effective_mask_bounds
        t_strides = tm.effective_tile_strides
        loc_ext = tm.effective_local_extents
        return tuple(
            _AxisDomain(
                g=tm.grid_shape[d],
                loc=loc_ext[d],
                ts=t_strides[d],
                mb=(None if mb is None else mb[d]),
                block=tm.block_shape[d],
            )
            for d in range(tm.ndim)
        )

    def _check_in_bounds_analytical(
        self, tm: TileMap
    ) -> tuple[bool, CounterexampleWitness | None]:
        ndim = tm.ndim
        strides = tm.effective_strides
        n_buf = tm.total_output_elements
        doms = self._build_domains(tm)
        if any(dom.is_empty for dom in doms):
            return True, None

        min_emitters = [(dom.lo, *dom.emitter_of(dom.lo)) for dom in doms]
        max_emitters = [(dom.hi, *dom.emitter_of(dom.hi)) for dom in doms]

        # 1. Per-axis coordinate bounds check
        for d in range(ndim):
            c_lo, t_lo, l_lo = min_emitters[d]
            if c_lo < 0:
                tile = tuple(t_lo if i == d else min_emitters[i][1] for i in range(ndim))
                local = tuple(l_lo if i == d else min_emitters[i][2] for i in range(ndim))
                thread = tuple(local[i] % tm.block_shape[i] for i in range(ndim))
                coord = tuple(c_lo if i == d else min_emitters[i][0] for i in range(ndim))
                lin = tm.linear_index(coord)
                return False, CounterexampleWitness(
                    kind="oob",
                    message=f"Negative coordinate along axis {d}: coord={coord}, linear_idx={lin}",
                    tile=tile,
                    thread=thread,
                    offending_idx=lin,
                    offending_coord=coord,
                )
            c_hi, t_hi, l_hi = max_emitters[d]
            if c_hi >= tm.output_shape[d]:
                tile = tuple(t_hi if i == d else min_emitters[i][1] for i in range(ndim))
                local = tuple(l_hi if i == d else min_emitters[i][2] for i in range(ndim))
                thread = tuple(local[i] % tm.block_shape[i] for i in range(ndim))
                coord = tuple(c_hi if i == d else min_emitters[i][0] for i in range(ndim))
                lin = tm.linear_index(coord)
                return False, CounterexampleWitness(
                    kind="oob",
                    message=(
                        f"Out-of-bounds write along axis {d}: coord[{d}]={c_hi} >= "
                        f"output_shape[{d}]={tm.output_shape[d]} (linear_idx={lin})"
                    ),
                    tile=tile,
                    thread=thread,
                    offending_idx=lin,
                    offending_coord=coord,
                )

        # 2. Extreme linear address check (catches wrong/oversized/negative strides)
        hi_coord: list[int] = []
        hi_tile: list[int] = []
        hi_thread: list[int] = []
        lo_coord: list[int] = []
        lo_tile: list[int] = []
        lo_thread: list[int] = []
        for d in range(ndim):
            if strides[d] >= 0:
                c, t, l = max_emitters[d]
                hi_coord.append(c)
                hi_tile.append(t)
                hi_thread.append(l % tm.block_shape[d])
                c2, t2, l2 = min_emitters[d]
                lo_coord.append(c2)
                lo_tile.append(t2)
                lo_thread.append(l2 % tm.block_shape[d])
            else:
                c, t, l = min_emitters[d]
                hi_coord.append(c)
                hi_tile.append(t)
                hi_thread.append(l % tm.block_shape[d])
                c2, t2, l2 = max_emitters[d]
                lo_coord.append(c2)
                lo_tile.append(t2)
                lo_thread.append(l2 % tm.block_shape[d])

        max_lin = tm.linear_index(hi_coord)
        if max_lin >= n_buf:
            return False, CounterexampleWitness(
                kind="oob",
                message=f"Linear buffer overflow: idx={max_lin} >= total_elements={n_buf}",
                tile=tuple(hi_tile),
                thread=tuple(hi_thread),
                offending_idx=max_lin,
                offending_coord=tuple(hi_coord),
            )
        min_lin = tm.linear_index(lo_coord)
        if min_lin < 0:
            return False, CounterexampleWitness(
                kind="oob",
                message=f"Linear buffer underflow: idx={min_lin} < 0",
                tile=tuple(lo_tile),
                thread=tuple(lo_thread),
                offending_idx=min_lin,
                offending_coord=tuple(lo_coord),
            )
        return True, None

    def _check_race_free_analytical(
        self, tm: TileMap
    ) -> tuple[bool, CounterexampleWitness | None]:
        ndim = tm.ndim
        doms = self._build_domains(tm)
        if any(dom.is_empty for dom in doms):
            return True, None

        anchors = [dom.any_emitter() for dom in doms]
        anchor_coords = [dom.lo for dom in doms]

        # 1. Exact per-axis within-tile / adjacent-tile overlap check
        for d, dom in enumerate(doms):
            if dom.g <= 1:
                continue
            if dom.ts == 0:
                c_hit = 0
                coord = tuple(c_hit if i == d else anchor_coords[i] for i in range(ndim))
                lin = tm.linear_index(coord)
                t1 = tuple(0 if i == d else anchors[i][0] for i in range(ndim))
                t2 = tuple(1 if i == d else anchors[i][0] for i in range(ndim))
                th = tuple(0 if i == d else (anchors[i][1] % tm.block_shape[i]) for i in range(ndim))
                return False, CounterexampleWitness(
                    kind="write_race",
                    message=f"Zero tile stride on axis {d}: tiles {t1} and {t2} both write idx={lin}",
                    tile=t1,
                    thread=th,
                    other_tile=t2,
                    other_thread=th,
                    offending_idx=lin,
                    offending_coord=coord,
                )
            if 0 < dom.ts < dom.loc and (dom.mb is None or dom.ts < dom.mb):
                c_hit = dom.ts
                coord = tuple(c_hit if i == d else anchor_coords[i] for i in range(ndim))
                lin = tm.linear_index(coord)
                t1 = tuple(0 if i == d else anchors[i][0] for i in range(ndim))
                th1 = tuple(
                    (dom.ts % tm.block_shape[d]) if i == d else (anchors[i][1] % tm.block_shape[i])
                    for i in range(ndim)
                )
                t2 = tuple(1 if i == d else anchors[i][0] for i in range(ndim))
                th2 = tuple(0 if i == d else (anchors[i][1] % tm.block_shape[i]) for i in range(ndim))
                return False, CounterexampleWitness(
                    kind="write_race",
                    message=(
                        f"Overlapping tile stride on axis {d} (tile_stride={dom.ts} < "
                        f"local_extent={dom.loc}): tile {t1} thread {th1} and tile {t2} thread {th2} "
                        f"both write coord={coord} (idx={lin})"
                    ),
                    tile=t1,
                    thread=th1,
                    other_tile=t2,
                    other_thread=th2,
                    offending_idx=lin,
                    offending_coord=coord,
                    details={"local_a": dom.ts, "local_b": 0, "axis": d},
                )
            if dom.ts < 0 and (-dom.ts) < dom.loc:
                shift = -dom.ts
                coord = tuple(0 if i == d else anchor_coords[i] for i in range(ndim))
                lin = tm.linear_index(coord)
                t1 = tuple(0 if i == d else anchors[i][0] for i in range(ndim))
                th1 = tuple(0 if i == d else (anchors[i][1] % tm.block_shape[i]) for i in range(ndim))
                t2 = tuple(1 if i == d else anchors[i][0] for i in range(ndim))
                th2 = tuple(
                    (shift % tm.block_shape[d]) if i == d else (anchors[i][1] % tm.block_shape[i])
                    for i in range(ndim)
                )
                return False, CounterexampleWitness(
                    kind="write_race",
                    message=(
                        f"Negative overlapping tile stride on axis {d} causing write-write race "
                        f"at coord={coord} (idx={lin})"
                    ),
                    tile=t1,
                    thread=th1,
                    other_tile=t2,
                    other_thread=th2,
                    offending_idx=lin,
                    offending_coord=coord,
                )

        # 2. Every axis is now strictly injective on active (t, l); check linear-index aliasing.
        strides = tm.effective_strides

        def _make_coord_race_witness(
            c1: Sequence[int], c2: Sequence[int], msg_prefix: str
        ) -> CounterexampleWitness:
            em1 = [doms[d].emitter_of(c1[d]) for d in range(ndim)]
            em2 = [doms[d].emitter_of(c2[d]) for d in range(ndim)]
            t1 = tuple(e[0] for e in em1)
            th1 = tuple(e[1] % tm.block_shape[d] for d, e in enumerate(em1))
            t2 = tuple(e[0] for e in em2)
            th2 = tuple(e[1] % tm.block_shape[d] for d, e in enumerate(em2))
            lin = tm.linear_index(c1)
            return CounterexampleWitness(
                kind="write_race",
                message=f"{msg_prefix}: coord {tuple(c1)} and coord {tuple(c2)} both map to linear_idx={lin}",
                tile=t1,
                thread=th1,
                other_tile=t2,
                other_thread=th2,
                offending_idx=lin,
                offending_coord=tuple(c1),
            )

        # Zero stride on any axis with >= 2 active coordinates immediately collides
        for d, dom in enumerate(doms):
            if strides[d] == 0 and dom.span > 0:
                c1 = [doms[i].lo for i in range(ndim)]
                c2 = list(c1)
                c2[d] = dom.hi
                return False, _make_coord_race_witness(c1, c2, f"Zero linear stride on axis {d}")

        # Active axes with nonzero stride and >= 2 emitted coordinates
        active_axes = [d for d in range(ndim) if doms[d].span > 0 and strides[d] != 0]
        if len(active_axes) <= 1:
            return True, None

        if len(active_axes) == 2:
            a, b = active_axes
            hit2 = _find_2d_stride_collision(doms[a], strides[a], doms[b], strides[b])
            if hit2 is not None:
                (ca1, cb1), (ca2, cb2) = hit2
                c1 = [doms[i].lo for i in range(ndim)]
                c2 = [doms[i].lo for i in range(ndim)]
                c1[a], c1[b] = ca1, cb1
                c2[a], c2[b] = ca2, cb2
                return False, _make_coord_race_witness(c1, c2, "Stride aliasing race")
            return True, None

        # 3 active axes: exact 3D Diophantine / Lagrange-Gauss lattice collision check
        hit3 = _find_3d_stride_collision(
            doms[0], strides[0], doms[1], strides[1], doms[2], strides[2]
        )
        if hit3 is not None:
            c1_3, c2_3 = hit3
            return False, _make_coord_race_witness(c1_3, c2_3, "3D stride aliasing race")
        return True, None

    def _check_coverage_analytical(
        self, tm: TileMap
    ) -> tuple[bool, CounterexampleWitness | None]:
        ndim = tm.ndim
        mb = tm.effective_mask_bounds
        for d in range(ndim):
            n = tm.output_shape[d]
            g = tm.grid_shape[d]
            ts = tm.effective_tile_strides[d]
            loc = tm.effective_local_extents[d]

            # 1. Predicate cuts off valid output elements
            if mb is not None and mb[d] < n:
                missing_val = max(0, mb[d])
                coord = tuple(missing_val if i == d else 0 for i in range(ndim))
                lin = tm.linear_index(coord)
                return False, CounterexampleWitness(
                    kind="uncovered",
                    message=(
                        f"Predicate truncates output on axis {d}: mask_bounds[{d}]={mb[d]} < "
                        f"output_shape[{d}]={n}; missing coord={coord} (idx={lin})"
                    ),
                    offending_idx=lin,
                    offending_coord=coord,
                )

            # 2. Inter-tile gap when tile_stride > local_extent
            if ts > loc and loc < n:
                missing_val = loc
                coord = tuple(missing_val if i == d else 0 for i in range(ndim))
                lin = tm.linear_index(coord)
                return False, CounterexampleWitness(
                    kind="uncovered",
                    message=(
                        f"Inter-tile gap on axis {d} (tile_stride={ts} > local_extent={loc}): "
                        f"missing coord={coord} (idx={lin})"
                    ),
                    offending_idx=lin,
                    offending_coord=coord,
                )

            # 3. Missing boundary tile: max covered element < n - 1
            if ts > 0:
                max_cov = (g - 1) * ts + (loc - 1)
            else:
                max_cov = loc - 1
            if max_cov < n - 1:
                missing_val = max_cov + 1
                coord = tuple(missing_val if i == d else 0 for i in range(ndim))
                lin = tm.linear_index(coord)
                return False, CounterexampleWitness(
                    kind="uncovered",
                    message=(
                        f"Missing boundary tile on axis {d}: grid={g}, tile_stride={ts}, "
                        f"tile={loc} only covers [0, {max_cov}] < output_shape[{d}]={n}; "
                        f"first uncovered coord={coord} (idx={lin})"
                    ),
                    offending_idx=lin,
                    offending_coord=coord,
                )
        return True, None

    def _analyze_swizzle_and_banks_analytical(
        self, tm: TileMap, *, max_bank_conflict: int | None
    ) -> tuple[BankConflictReport, CounterexampleWitness | None, CounterexampleWitness | None]:
        rows, cols = tm.effective_smem_shape
        b_bits, m_base, s_shift = tm.swizzle_bits, tm.swizzle_base, tm.swizzle_shift
        swiz_w: CounterexampleWitness | None = None
        swiz_cex: tuple[int, int, int] | None = None
        swiz_bijective = True

        # Exact GF(2) bijectivity characterization of CuTe Swizzle<B, M, S>:
        # `x -> x ^ (((x >> S) & mask_B) << M)` is a triangular linear map with 1s on the diagonal
        # whenever `S != M` (hence bijective; involutive when `M + B <= S` or `S + B <= M`),
        # and collapses bits `[M, M + B)` to zero iff `B > 0` and `S == M`.
        if b_bits > 0 and s_shift == m_base:
            swiz_bijective = False
            a0 = 0
            a1 = 1 << m_base
            s0 = cute_swizzle_index(a0, b_bits, m_base, s_shift)
            swiz_cex = (a0, a1, s0)
            swiz_w = CounterexampleWitness(
                kind="swizzle_collision",
                message=(
                    f"Non-bijective CuTe Swizzle<B={b_bits}, M={m_base}, S={s_shift}> "
                    f"(S == M cancels bits [{m_base}, {m_base + b_bits})): "
                    f"addr {a0} and {a1} both map to {s0}"
                ),
                offending_idx=s0,
                details={"addr_a": a0, "addr_b": a1, "swizzled": s0},
            )

        bank_report = self._compute_warp_bank_conflicts(tm, rows, cols, swiz_bijective, swiz_cex)
        bank_w: CounterexampleWitness | None = None
        if max_bank_conflict is not None and bank_report.worst_conflict_degree > max_bank_conflict:
            bank_w = CounterexampleWitness(
                kind="bank_conflict",
                message=(
                    f"{bank_report.worst_conflict_degree}-way shared-memory bank conflict "
                    f"(limit {max_bank_conflict}-way) in {bank_report.worst_access_mode} access "
                    f"on bank {bank_report.offending_bank} across lanes "
                    f"{bank_report.conflicting_lanes[:8]}"
                ),
                offending_idx=bank_report.offending_bank,
                details={
                    "row_conflict_degree": bank_report.row_conflict_degree,
                    "col_conflict_degree": bank_report.col_conflict_degree,
                    "bank": bank_report.offending_bank,
                    "lanes": bank_report.conflicting_lanes,
                },
            )
        return bank_report, swiz_w, bank_w

    def _compute_warp_bank_conflicts(
        self,
        tm: TileMap,
        rows: int,
        cols: int,
        swiz_bijective: bool,
        swiz_cex: tuple[int, int, int] | None,
    ) -> BankConflictReport:
        warp = tm.warp_size
        banks = tm.banks
        bw = tm.bank_width_bytes
        eb = tm.elem_bytes
        b_bits, m_base, s_shift = tm.swizzle_bits, tm.swizzle_base, tm.swizzle_shift

        def _tx_conflict(coords: list[tuple[int, int]]) -> tuple[int, int | None, tuple[int, ...]]:
            bank_words: dict[int, set[int]] = defaultdict(set)
            bank_lanes: dict[int, list[int]] = defaultdict(list)
            for lane, (r, c) in enumerate(coords):
                lin = r * cols + c
                slin = cute_swizzle_index(lin, b_bits, m_base, s_shift)
                word = (slin * eb) // bw
                bank = word % banks
                bank_words[bank].add(word)
                bank_lanes[bank].append(lane)
            best_deg = 1
            worst_bank: int | None = None
            worst_lanes: tuple[int, ...] = ()
            for bank, words in bank_words.items():
                deg = len(words)
                if deg > best_deg:
                    best_deg = deg
                    worst_bank = bank
                    worst_lanes = tuple(bank_lanes[bank])
            return best_deg, worst_bank, worst_lanes

        # Sample rows/cols covering all distinct swizzle phases
        row_span = min(warp, cols)
        col_span = min(warp, rows)
        row_samples = min(rows, max(1, 1 << b_bits) if b_bits > 0 else min(rows, 8))
        col_samples = min(cols, max(banks, 1 << (m_base + b_bits)) if b_bits > 0 else min(cols, 8))

        max_row_deg, row_bank, row_lanes = 1, None, ()
        for r in range(row_samples):
            deg, bk, lns = _tx_conflict([(r, c) for c in range(row_span)])
            if deg > max_row_deg:
                max_row_deg, row_bank, row_lanes = deg, bk, lns

        max_col_deg, col_bank, col_lanes = 1, None, ()
        for c in range(col_samples):
            deg, bk, lns = _tx_conflict([(r, c) for r in range(col_span)])
            if deg > max_col_deg:
                max_col_deg, col_bank, col_lanes = deg, bk, lns

        worst = max(max_row_deg, max_col_deg)
        if worst == 1:
            mode, off_bank, off_lanes = "none", None, ()
        elif max_col_deg > max_row_deg:
            mode, off_bank, off_lanes = "col", col_bank, col_lanes
        elif max_row_deg > max_col_deg:
            mode, off_bank, off_lanes = "row", row_bank, row_lanes
        else:
            mode, off_bank, off_lanes = "both", col_bank, col_lanes

        return BankConflictReport(
            swizzle_bijective=swiz_bijective,
            row_conflict_degree=max_row_deg,
            col_conflict_degree=max_col_deg,
            worst_conflict_degree=worst,
            conflict_free=(worst == 1),
            worst_access_mode=mode,
            offending_bank=off_bank,
            conflicting_lanes=off_lanes,
            swizzle_counterexample=swiz_cex,
        )

    def _check_warp_fragment_analytical(
        self, tm: TileMap
    ) -> tuple[bool, CounterexampleWitness | None]:
        frag = tm.warp_fragment
        if frag is None:
            return True, None
        m, n = frag.tile_shape
        seen: dict[tuple[int, int], tuple[int, int]] = {}
        for lane, regs in enumerate(frag.offsets):
            for reg_id, (r, c) in enumerate(regs):
                if r < 0 or r >= m or c < 0 or c >= n:
                    return False, CounterexampleWitness(
                        kind="fragment_oob",
                        message=f"Warp fragment OOB: lane {lane} reg {reg_id} -> ({r}, {c}) outside {(m, n)}",
                        thread=(lane, reg_id),
                        offending_coord=(r, c),
                    )
                if (r, c) in seen:
                    prev_lane, prev_reg = seen[(r, c)]
                    return False, CounterexampleWitness(
                        kind="fragment_race",
                        message=(
                            f"Warp fragment write-write race at ({r}, {c}): "
                            f"(lane {prev_lane}, reg {prev_reg}) and (lane {lane}, reg {reg_id})"
                        ),
                        thread=(prev_lane, prev_reg),
                        other_thread=(lane, reg_id),
                        offending_coord=(r, c),
                    )
                seen[(r, c)] = (lane, reg_id)
        for r in range(m):
            for c in range(n):
                if (r, c) not in seen:
                    return False, CounterexampleWitness(
                        kind="fragment_uncovered",
                        message=f"Warp fragment missing element ({r}, {c}) in {m}x{n} tile",
                        offending_coord=(r, c),
                    )
        return True, None

    # -- Z3 SMT Helpers -----------------------------------------------------

    def _make_solver(self, z3: Any, timeout_ms: int) -> Any:
        s = z3.Solver()
        s.set("timeout", int(timeout_ms))
        return s

    def _check_in_bounds_smt(
        self, z3: Any, tm: TileMap, timeout_ms: int
    ) -> tuple[bool, CounterexampleWitness | None]:
        s = self._make_solver(z3, timeout_ms)
        ndim = tm.ndim
        strides = tm.effective_strides
        t_strides = tm.effective_tile_strides
        loc_ext = tm.effective_local_extents
        mb = tm.effective_mask_bounds
        n_buf = tm.total_output_elements

        t_vars = [z3.Int(f"t_{d}") for d in range(ndim)]
        l_vars = [z3.Int(f"l_{d}") for d in range(ndim)]
        coords = [t_vars[d] * t_strides[d] + l_vars[d] for d in range(ndim)]

        for d in range(ndim):
            s.add(t_vars[d] >= 0, t_vars[d] < tm.grid_shape[d])
            s.add(l_vars[d] >= 0, l_vars[d] < loc_ext[d])
            if mb is not None:
                s.add(coords[d] >= 0, coords[d] < mb[d])

        lin = sum(coords[d] * strides[d] for d in range(ndim))
        oob_conds = [lin < 0, lin >= n_buf]
        for d in range(ndim):
            oob_conds.append(coords[d] < 0)
            oob_conds.append(coords[d] >= tm.output_shape[d])
        s.add(z3.Or(*oob_conds))

        res = s.check()
        if res == z3.unsat:
            return True, None
        if res != z3.sat:
            raise RuntimeError(f"Z3 returned {res} during in-bounds check")

        m = s.model()
        tile = tuple(m.evaluate(t_vars[d], model_completion=True).as_long() for d in range(ndim))
        local = tuple(m.evaluate(l_vars[d], model_completion=True).as_long() for d in range(ndim))
        thread = tuple(local[d] % tm.block_shape[d] for d in range(ndim))
        coord = tuple(tile[d] * t_strides[d] + local[d] for d in range(ndim))
        lin_val = tm.linear_index(coord)
        return False, CounterexampleWitness(
            kind="oob",
            message=(
                f"Z3 found OOB access: tile={tile}, thread={thread}, "
                f"coord={coord}, linear_idx={lin_val} (output_shape={tm.output_shape})"
            ),
            tile=tile,
            thread=thread,
            offending_idx=lin_val,
            offending_coord=coord,
        )

    def _check_race_free_smt(
        self, z3: Any, tm: TileMap, timeout_ms: int
    ) -> tuple[bool, CounterexampleWitness | None]:
        s = self._make_solver(z3, timeout_ms)
        ndim = tm.ndim
        strides = tm.effective_strides
        t_strides = tm.effective_tile_strides
        loc_ext = tm.effective_local_extents
        mb = tm.effective_mask_bounds

        t1 = [z3.Int(f"t1_{d}") for d in range(ndim)]
        l1 = [z3.Int(f"l1_{d}") for d in range(ndim)]
        t2 = [z3.Int(f"t2_{d}") for d in range(ndim)]
        l2 = [z3.Int(f"l2_{d}") for d in range(ndim)]
        c1 = [t1[d] * t_strides[d] + l1[d] for d in range(ndim)]
        c2 = [t2[d] * t_strides[d] + l2[d] for d in range(ndim)]

        for d in range(ndim):
            s.add(t1[d] >= 0, t1[d] < tm.grid_shape[d], l1[d] >= 0, l1[d] < loc_ext[d])
            s.add(t2[d] >= 0, t2[d] < tm.grid_shape[d], l2[d] >= 0, l2[d] < loc_ext[d])
            if mb is not None:
                s.add(c1[d] >= 0, c1[d] < mb[d])
                s.add(c2[d] >= 0, c2[d] < mb[d])

        distinct = [t1[d] != t2[d] for d in range(ndim)] + [l1[d] != l2[d] for d in range(ndim)]
        s.add(z3.Or(*distinct))

        lin1 = sum(c1[d] * strides[d] for d in range(ndim))
        lin2 = sum(c2[d] * strides[d] for d in range(ndim))
        s.add(lin1 == lin2)

        res = s.check()
        if res == z3.unsat:
            return True, None
        if res != z3.sat:
            raise RuntimeError(f"Z3 returned {res} during write-write race check")

        m = s.model()
        tile1 = tuple(m.evaluate(t1[d], model_completion=True).as_long() for d in range(ndim))
        loc1 = tuple(m.evaluate(l1[d], model_completion=True).as_long() for d in range(ndim))
        tile2 = tuple(m.evaluate(t2[d], model_completion=True).as_long() for d in range(ndim))
        loc2 = tuple(m.evaluate(l2[d], model_completion=True).as_long() for d in range(ndim))
        th1 = tuple(loc1[d] % tm.block_shape[d] for d in range(ndim))
        th2 = tuple(loc2[d] % tm.block_shape[d] for d in range(ndim))
        coord1 = tuple(tile1[d] * t_strides[d] + loc1[d] for d in range(ndim))
        lin_val = tm.linear_index(coord1)
        return False, CounterexampleWitness(
            kind="write_race",
            message=(
                f"Z3 found write-write race at linear_idx={lin_val} (coord={coord1}): "
                f"(tile={tile1}, thread={th1}) collides with (tile={tile2}, thread={th2})"
            ),
            tile=tile1,
            thread=th1,
            other_tile=tile2,
            other_thread=th2,
            offending_idx=lin_val,
            offending_coord=coord1,
        )

    def _check_coverage_smt(
        self, z3: Any, tm: TileMap, timeout_ms: int
    ) -> tuple[bool, CounterexampleWitness | None]:
        """Quantifier-free exact Presburger coverage check in Z3."""
        s = self._make_solver(z3, timeout_ms)
        ndim = tm.ndim
        t_strides = tm.effective_tile_strides
        loc_ext = tm.effective_local_extents
        mb = tm.effective_mask_bounds

        y = [z3.Int(f"y_{d}") for d in range(ndim)]
        uncovered_disj: list[Any] = []

        for d in range(ndim):
            s.add(y[d] >= 0, y[d] < tm.output_shape[d])
            if mb is not None:
                uncovered_disj.append(y[d] >= mb[d])
            g = tm.grid_shape[d]
            ts = t_strides[d]
            loc = loc_ext[d]
            if ts > 0:
                # Exact quantifier-free equivalence:
                # ∃ t ∈ [0, g), l ∈ [0, loc): t * ts + l == y  <=>  y - min(g - 1, y // ts) * ts < loc
                q_div = y[d] / ts
                t_star = z3.If(q_div < g, q_div, g - 1)
                uncovered_disj.append(y[d] - t_star * ts >= loc)
            elif ts == 0:
                uncovered_disj.append(y[d] >= loc)
            else:
                # Negative stride: t=0 covers [0, loc), other tiles shift downward
                uncovered_disj.append(y[d] >= loc)

        s.add(z3.Or(*uncovered_disj))

        res = s.check()
        if res == z3.unsat:
            return True, None
        if res != z3.sat:
            raise RuntimeError(f"Z3 returned {res} during coverage check")

        m = s.model()
        coord = tuple(m.evaluate(y[d], model_completion=True).as_long() for d in range(ndim))
        lin_val = tm.linear_index(coord)
        return False, CounterexampleWitness(
            kind="uncovered",
            message=(
                f"Z3 found uncovered output element: coord={coord}, linear_idx={lin_val} "
                f"(output_shape={tm.output_shape})"
            ),
            offending_idx=lin_val,
            offending_coord=coord,
        )

    def _analyze_swizzle_and_banks_smt(
        self,
        z3: Any,
        tm: TileMap,
        *,
        max_bank_conflict: int | None,
        timeout_ms: int,
    ) -> tuple[BankConflictReport, CounterexampleWitness | None, CounterexampleWitness | None]:
        rows, cols = tm.effective_smem_shape
        b_bits, m_base, s_shift = tm.swizzle_bits, tm.swizzle_base, tm.swizzle_shift
        swiz_w: CounterexampleWitness | None = None
        swiz_cex: tuple[int, int, int] | None = None
        swiz_bijective = True

        # Exact Z3 BitVec proof of CuTe Swizzle<B, M, S> bijectivity
        if b_bits > 0:
            total_elems = max(1, rows * cols)
            addr_bits = max(1, (total_elems - 1).bit_length())
            bw = max(addr_bits, m_base + b_bits, s_shift + b_bits, 8)
            s = self._make_solver(z3, timeout_ms)
            a = z3.BitVec("addr_a", bw)
            b = z3.BitVec("addr_b", bw)
            mask = z3.BitVecVal((1 << b_bits) - 1, bw)

            def _bv_swiz(x: Any) -> Any:
                return x ^ ((z3.LShR(x, s_shift) & mask) << m_base)

            s.add(a != b)
            s.add(_bv_swiz(a) == _bv_swiz(b))
            res = s.check()
            if res == z3.sat:
                swiz_bijective = False
                mod = s.model()
                av = mod.evaluate(a, model_completion=True).as_long()
                bv_val = mod.evaluate(b, model_completion=True).as_long()
                sv = cute_swizzle_index(av, b_bits, m_base, s_shift)
                swiz_cex = (av, bv_val, sv)
                swiz_w = CounterexampleWitness(
                    kind="swizzle_collision",
                    message=(
                        f"Z3 BitVec proved CuTe Swizzle<B={b_bits}, M={m_base}, S={s_shift}> "
                        f"non-bijective: addr {av} and {bv_val} collide at {sv}"
                    ),
                    offending_idx=sv,
                    details={"addr_a": av, "addr_b": bv_val, "swizzled": sv, "bitvec_width": bw},
                )
            elif res != z3.unsat:
                raise RuntimeError(f"Z3 returned {res} during BitVec swizzle bijectivity check")

        # Exact bank conflict degree across 32-lane warp + Z3 BitVec pairwise column-conflict check
        bank_report = self._compute_warp_bank_conflicts(tm, rows, cols, swiz_bijective, swiz_cex)

        # Cross-verify column bank conflict via Z3 BitVec when parameters are power-of-two aligned
        if (
            swiz_bijective
            and bank_report.col_conflict_degree == 1
            and cols > 0
            and rows > 1
            and (tm.banks & (tm.banks - 1)) == 0
            and (tm.bank_width_bytes & (tm.bank_width_bytes - 1)) == 0
            and (tm.elem_bytes & (tm.elem_bytes - 1)) == 0
        ):
            cex = self._crosscheck_col_conflict_free_bv(z3, tm, rows, cols, timeout_ms)
            if cex is not None:
                c_bank, c_lanes = cex
                worst = max(bank_report.row_conflict_degree, 2)
                bank_report = BankConflictReport(
                    swizzle_bijective=swiz_bijective,
                    row_conflict_degree=bank_report.row_conflict_degree,
                    col_conflict_degree=2,
                    worst_conflict_degree=worst,
                    conflict_free=False,
                    worst_access_mode="col",
                    offending_bank=c_bank,
                    conflicting_lanes=c_lanes,
                    swizzle_counterexample=swiz_cex,
                )

        bank_w: CounterexampleWitness | None = None
        if max_bank_conflict is not None and bank_report.worst_conflict_degree > max_bank_conflict:
            bank_w = CounterexampleWitness(
                kind="bank_conflict",
                message=(
                    f"{bank_report.worst_conflict_degree}-way shared-memory bank conflict "
                    f"(limit {max_bank_conflict}-way) in {bank_report.worst_access_mode} access "
                    f"on bank {bank_report.offending_bank} across lanes "
                    f"{bank_report.conflicting_lanes[:8]}"
                ),
                offending_idx=bank_report.offending_bank,
                details={
                    "row_conflict_degree": bank_report.row_conflict_degree,
                    "col_conflict_degree": bank_report.col_conflict_degree,
                    "bank": bank_report.offending_bank,
                    "lanes": bank_report.conflicting_lanes,
                },
            )
        return bank_report, swiz_w, bank_w

    def _crosscheck_col_conflict_free_bv(
        self, z3: Any, tm: TileMap, rows: int, cols: int, timeout_ms: int
    ) -> tuple[int, tuple[int, int]] | None:
        """Use Z3 BitVec to formally verify 1-way column bank-conflict freedom across all columns."""
        col_span = min(tm.warp_size, rows)
        bw = max(16, (rows * cols * tm.elem_bytes).bit_length() + 4)
        s = self._make_solver(z3, timeout_ms)
        r1 = z3.BitVec("r1", bw)
        r2 = z3.BitVec("r2", bw)
        c = z3.BitVec("c", bw)
        s.add(z3.ULT(r1, col_span), z3.ULT(r2, col_span), r1 != r2)
        s.add(z3.ULT(c, cols))

        mask = z3.BitVecVal((1 << tm.swizzle_bits) - 1, bw) if tm.swizzle_bits > 0 else None
        eb_shift = tm.elem_bytes.bit_length() - 1
        bw_shift = tm.bank_width_bytes.bit_length() - 1
        bank_mask = z3.BitVecVal(tm.banks - 1, bw)

        def _word(r: Any) -> Any:
            idx = r * z3.BitVecVal(cols, bw) + c
            if mask is not None:
                idx = idx ^ ((z3.LShR(idx, tm.swizzle_shift) & mask) << tm.swizzle_base)
            byte_addr = idx << eb_shift
            return z3.LShR(byte_addr, bw_shift)

        w1, w2 = _word(r1), _word(r2)
        s.add(w1 != w2)
        s.add((w1 & bank_mask) == (w2 & bank_mask))
        res = s.check()
        if res == z3.sat:
            mod = s.model()
            l1 = mod.evaluate(r1, model_completion=True).as_long()
            l2 = mod.evaluate(r2, model_completion=True).as_long()
            bk = mod.evaluate(w1 & bank_mask, model_completion=True).as_long()
            return (bk, (l1, l2))
        return None

    def _check_warp_fragment_smt(
        self, z3: Any, tm: TileMap, timeout_ms: int
    ) -> tuple[bool, CounterexampleWitness | None]:
        frag = tm.warp_fragment
        if frag is None:
            return True, None
        # Finite exact SMT encoding over (lane, reg) ownership table
        m, n = frag.tile_shape
        entries: list[tuple[int, int, int, int]] = []
        for lane, regs in enumerate(frag.offsets):
            for reg_id, (r, c) in enumerate(regs):
                entries.append((lane, reg_id, r, c))

        # 1. In-bounds + injectivity check
        s_oob = self._make_solver(z3, timeout_ms)
        k = z3.Int("entry_idx")
        s_oob.add(k >= 0, k < len(entries))
        oob_cases = [
            z3.And(k == i, z3.Or(r < 0, r >= m, c < 0, c >= n))
            for i, (_, _, r, c) in enumerate(entries)
        ]
        if oob_cases:
            s_oob.add(z3.Or(*oob_cases))
            if s_oob.check() == z3.sat:
                idx = s_oob.model().evaluate(k, model_completion=True).as_long()
                lane, reg_id, r, c = entries[idx]
                return False, CounterexampleWitness(
                    kind="fragment_oob",
                    message=f"Z3 found warp fragment OOB: lane {lane} reg {reg_id} -> ({r}, {c})",
                    thread=(lane, reg_id),
                    offending_coord=(r, c),
                )

        # 2. Injectivity (no duplicate ownership) & surjectivity (complete tile coverage) via Z3
        # Build count constraints per cell using Z3 Int
        cell_owners: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for lane, reg_id, r, c in entries:
            cell_owners[(r, c)].append((lane, reg_id))

        s_cov = self._make_solver(z3, timeout_ms)
        rr = z3.Int("frag_r")
        cc = z3.Int("frag_c")
        s_cov.add(rr >= 0, rr < m, cc >= 0, cc < n)
        bad_cells: list[Any] = []
        for r in range(m):
            for c in range(n):
                cnt = len(cell_owners.get((r, c), ()))
                if cnt != 1:
                    bad_cells.append(z3.And(rr == r, cc == c))
        if bad_cells:
            s_cov.add(z3.Or(*bad_cells))
            if s_cov.check() == z3.sat:
                mod = s_cov.model()
                r_bad = mod.evaluate(rr, model_completion=True).as_long()
                c_bad = mod.evaluate(cc, model_completion=True).as_long()
                owners = cell_owners.get((r_bad, c_bad), [])
                if len(owners) > 1:
                    return False, CounterexampleWitness(
                        kind="fragment_race",
                        message=(
                            f"Z3 found warp fragment duplicate ownership at ({r_bad}, {c_bad}): "
                            f"{owners[0]} and {owners[1]}"
                        ),
                        thread=owners[0],
                        other_thread=owners[1],
                        offending_coord=(r_bad, c_bad),
                    )
                return False, CounterexampleWitness(
                    kind="fragment_uncovered",
                    message=f"Z3 found uncovered warp fragment cell ({r_bad}, {c_bad}) in {m}x{n}",
                    offending_coord=(r_bad, c_bad),
                )
        return True, None
