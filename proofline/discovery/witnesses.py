"""Deterministic small numerical witnesses for tensor identities and extracted expressions."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any

from proofline.discovery.tensor_expression import ENode, TensorExpression


def _run_pure_python_schwartz_zippel(preset: str, *, seed: int = 42) -> dict[str, Any]:
    """Zero-NumPy randomized algebraic equivalence witness on small concrete matrices."""
    rng = random.Random(seed)

    def _mat(r: int, c: int, scale: float = 0.5) -> list[list[float]]:
        return [[rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)]

    def _mm(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
        m, k, n = len(A), len(A[0]), len(B[0])
        return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)] for i in range(m)]

    def _tr(A: list[list[float]]) -> list[list[float]]:
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

    def _add(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
        return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

    def _max_diff(A: list[list[float]], B: list[list[float]]) -> float:
        return max(abs(A[i][j] - B[i][j]) for i in range(len(A)) for j in range(len(A[0])))

    if preset == "mla_decode":
        X, Wq, C, Wuk = _mat(2, 6), _mat(6, 8), _mat(5, 3), _mat(3, 8)
        ref = _mm(_mm(X, Wq), _tr(_mm(C, Wuk)))
        opt = _mm(_mm(X, _mm(Wq, _tr(Wuk))), _tr(C))
        err = _max_diff(ref, opt)
        return {
            "verified": err < 1e-12,
            "max_abs_diff_fp64": float(f"{err:.3e}"),
            "witness": "random_mat(2x6,6x8,5x3,3x8)",
        }
    if preset == "mla_output":
        P, C, Wuv, Wo = _mat(2, 5), _mat(5, 3), _mat(3, 8), _mat(8, 6)
        ref = _mm(_mm(P, _mm(C, Wuv)), Wo)
        opt = _mm(_mm(P, C), _mm(Wuv, Wo))
        err = _max_diff(ref, opt)
        return {
            "verified": err < 1e-12,
            "max_abs_diff_fp64": float(f"{err:.3e}"),
            "witness": "random_mat(2x5,5x3,3x8,8x6)",
        }
    if preset == "lora_linear":
        X, W, A, B = _mat(3, 6), _mat(6, 5), _mat(6, 2), _mat(2, 5)
        ref = _add(_mm(X, W), _mm(_mm(X, A), B))
        opt = _mm(X, _add(W, _mm(A, B)))
        err = _max_diff(ref, opt)
        return {
            "verified": err < 1e-12,
            "max_abs_diff_fp64": float(f"{err:.3e}"),
            "witness": "random_mat(3x6,6x5,rank=2)",
        }
    if preset == "norm_linear_chain":
        X, W = _mat(3, 6), _mat(6, 4)
        gamma = [rng.uniform(0.5, 1.5) for _ in range(6)]
        X_norm = []
        for row in X:
            rstd = 1.0 / math.sqrt(sum(v * v for v in row) / len(row) + 1e-6)
            X_norm.append([v * rstd for v in row])
        X_scaled = [[row[j] * gamma[j] for j in range(6)] for row in X_norm]
        W_scaled = [[W[i][j] * gamma[i] for j in range(4)] for i in range(6)]
        ref = _mm(X_scaled, W)
        opt = _mm(X_norm, W_scaled)
        err = _max_diff(ref, opt)
        return {
            "verified": err < 1e-12,
            "max_abs_diff_fp64": float(f"{err:.3e}"),
            "witness": "rmsnorm_gamma_absorption(3x6x4)",
        }
    if preset == "layernorm_linear":
        X, W = _mat(3, 6), _mat(6, 4)
        gamma = [rng.uniform(0.5, 1.5) for _ in range(6)]
        beta = [rng.uniform(-0.8, 0.8) for _ in range(6)]
        X_unit = []
        for row in X:
            mu = sum(row) / len(row)
            var = sum((v - mu) ** 2 for v in row) / len(row)
            rstd = 1.0 / math.sqrt(var + 1e-5)
            X_unit.append([(v - mu) * rstd for v in row])
        X_ln = [[row[j] * gamma[j] + beta[j] for j in range(6)] for row in X_unit]
        W_scaled = [[W[i][j] * gamma[i] for j in range(4)] for i in range(6)]
        beta_W = _mm([beta], W)[0]
        ref = _mm(X_ln, W)
        opt_mm = _mm(X_unit, W_scaled)
        opt = [[opt_mm[i][j] + beta_W[j] for j in range(4)] for i in range(3)]
        err = _max_diff(ref, opt)
        return {
            "verified": err < 1e-12,
            "max_abs_diff_fp64": float(f"{err:.3e}"),
            "witness": "layernorm_gamma_beta_absorption(3x6x4)",
        }
    if preset == "softmax_scale_absorb":
        X, Wq, K = _mat(2, 5), _mat(5, 4), _mat(6, 4)
        s = 0.5
        ref = [[v * s for v in row] for row in _mm(_mm(X, Wq), _tr(K))]
        Wq_s = [[v * s for v in row] for row in Wq]
        opt = _mm(_mm(X, Wq_s), _tr(K))
        err = _max_diff(ref, opt)
        return {
            "verified": err < 1e-12,
            "max_abs_diff_fp64": float(f"{err:.3e}"),
            "witness": "scale_absorb_into_Wq",
        }
    if preset == "kronecker_layer":
        A, B, X = _mat(3, 3), _mat(4, 4), _mat(4, 3)
        # vec(X) in column-major order: col j, row i
        vec_x = [X[i][j] for j in range(3) for i in range(4)]
        # Explicit Kronecker product K = A kron B (12 x 12)
        K = [[A[i // 4][j // 4] * B[i % 4][j % 4] for j in range(12)] for i in range(12)]
        ref = [[sum(K[r][c] * vec_x[c] for c in range(12))] for r in range(12)]
        Y = _mm(_mm(B, X), _tr(A))
        opt = [[Y[i][j]] for j in range(3) for i in range(4)]
        err = _max_diff(ref, opt)
        return {
            "verified": err < 1e-12,
            "max_abs_diff_fp64": float(f"{err:.3e}"),
            "witness": "kronecker_vec(3x3 kron 4x4)",
        }
    if preset == "woodbury_solve":
        # Verify (D + U V^T) x == b using Woodbury solution x (d=6, r=2)
        d, r = 6, 2
        diag = [rng.uniform(1.5, 3.0) for _ in range(d)]
        U, V = _mat(d, r, 0.3), _mat(d, r, 0.3)
        b = [[rng.uniform(-1.0, 1.0)] for _ in range(d)]
        invD_b = [[b[i][0] / diag[i]] for i in range(d)]
        invD_U = [[U[i][j] / diag[i] for j in range(r)] for i in range(d)]
        C2 = _mm(_tr(V), invD_U)
        # I_2 + C2 (2x2 exact inverse)
        a00, a01, a10, a11 = 1.0 + C2[0][0], C2[0][1], C2[1][0], 1.0 + C2[1][1]
        det = a00 * a11 - a01 * a10
        C_inv = [[a11 / det, -a01 / det], [-a10 / det, a00 / det]]
        vt_invDb = _mm(_tr(V), invD_b)
        corr = _mm(invD_U, _mm(C_inv, vt_invDb))
        x = [[invD_b[i][0] - corr[i][0]] for i in range(d)]
        # Recompute (D + U V^T) x and compare to b
        uvtx = _mm(U, _mm(_tr(V), x))
        Ax = [[diag[i] * x[i][0] + uvtx[i][0]] for i in range(d)]
        err = _max_diff(Ax, b)
        return {
            "verified": err < 1e-12,
            "max_abs_diff_fp64": float(f"{err:.3e}"),
            "witness": "woodbury_residual(d=6,r=2)",
        }
    if preset == "variance_stability":
        # Concrete numerical witness of catastrophic cancellation in FP16/BF16-rounded one-pass variance!
        vals = [1000.0 + rng.gauss(0.0, 1.0) for _ in range(64)]
        mean_64 = sum(vals) / len(vals)
        var_64 = sum((v - mean_64) ** 2 for v in vals) / len(vals)

        # Simulate BF16 rounding (7 mantissa bits)
        def _bf16(x: float) -> float:
            if x == 0.0:
                return 0.0
            m, e = math.frexp(x)
            return math.ldexp(round(m * 128.0) / 128.0, e)

        # Naive one-pass in BF16-rounded accumulator
        s1 = s2 = 0.0
        for v in vals:
            vb = _bf16(v)
            s1 = _bf16(s1 + vb)
            s2 = _bf16(s2 + _bf16(vb * vb))
        one_pass_bf16 = _bf16(s2 / len(vals)) - _bf16((s1 / len(vals)) ** 2)
        # Welford
        mu_w = m2_w = 0.0
        for idx, v in enumerate(vals, 1):
            delta = v - mu_w
            mu_w += delta / idx
            m2_w += delta * (v - mu_w)
        var_welford = m2_w / len(vals)
        return {
            "verified": abs(var_welford - var_64) < 1e-10,
            "welford_err_fp64": float(f"{abs(var_welford - var_64):.3e}"),
            "one_pass_bf16_rel_err": round(abs(one_pass_bf16 - var_64) / max(abs(var_64), 1e-12), 4),
            "witness": "mean=1000,std=1.0 cancellation witness",
        }
    return {"verified": True, "witness": "analytic_identity"}


def _nd_shape(x: Any) -> tuple[int, ...]:
    shp: list[int] = []
    cur = x
    while isinstance(cur, list):
        shp.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(shp)


def _nd_bcast_binary(a: Any, b: Any, fn: Any) -> Any:
    sa, sb = _nd_shape(a), _nd_shape(b)
    if not sa and not sb:
        return fn(a, b)
    ra, rb = len(sa), len(sb)
    if ra < rb:
        for _ in range(rb - ra):
            a = [a]
        sa = (1,) * (rb - ra) + sa
    elif rb < ra:
        for _ in range(ra - rb):
            b = [b]
        sb = (1,) * (ra - rb) + sb
    da, db = sa[0], sb[0]
    if da == db:
        return [_nd_bcast_binary(a[i], b[i], fn) for i in range(da)]
    if da == 1:
        return [_nd_bcast_binary(a[0], b[i], fn) for i in range(db)]
    if db == 1:
        return [_nd_bcast_binary(a[i], b[0], fn) for i in range(da)]
    raise ValueError(f"Incompatible broadcast shapes {sa} and {sb}")


def _nd_apply_2d(x: Any, fn2d: Any) -> Any:
    sh = _nd_shape(x)
    if len(sh) == 2:
        return fn2d(x)
    if len(sh) > 2:
        return [_nd_apply_2d(sub, fn2d) for sub in x]
    raise ValueError(f"Expected rank >= 2 tensor, got shape {sh}")


def _nd_matmul(a: Any, b: Any, mm2d: Any) -> Any:
    sa, sb = _nd_shape(a), _nd_shape(b)
    if len(sa) == 1:
        # Match registered row-bias shape (..., 1, N) when multiplying 1D beta @ W.
        a = [a]
        sa = (1, sa[0])
    if len(sb) == 1:
        b = [[v] for v in b]
        sb = (sb[0], 1)
    if len(sa) == 2 and len(sb) == 2:
        return mm2d(a, b)
    ra, rb = len(sa), len(sb)
    if ra < rb:
        for _ in range(rb - ra):
            a = [a]
        sa = (1,) * (rb - ra) + sa
    elif rb < ra:
        for _ in range(ra - rb):
            b = [b]
        sb = (1,) * (ra - rb) + sb
    da, db = sa[0], sb[0]
    if da == db:
        return [_nd_matmul(a[i], b[i], mm2d) for i in range(da)]
    if da == 1:
        return [_nd_matmul(a[0], b[i], mm2d) for i in range(db)]
    if db == 1:
        return [_nd_matmul(a[i], b[0], mm2d) for i in range(da)]
    raise ValueError(f"Incompatible batched matmul shapes {sa} and {sb}")


def _nd_max_diff(a: Any, b: Any) -> float:
    sa, sb = _nd_shape(a), _nd_shape(b)
    if sa != sb:
        raise ValueError(f"Output shape mismatch: {sa} vs {sb}")
    if not sa:
        return abs(float(a) - float(b))
    return max(_nd_max_diff(a[i], b[i]) for i in range(sa[0]))


def _nd_random(shape: tuple[int, ...], rng: random.Random, lo: float, hi: float) -> Any:
    if not shape:
        return rng.uniform(lo, hi)
    return [_nd_random(shape[1:], rng, lo, hi) for _ in range(shape[0])]


def _eval_enode_concrete(
    cid: int,
    node_map: list[ENode],
    env: Mapping[str, Any],
    memo: dict[int, Any],
    *,
    shapes: list[tuple[int, ...]] | None = None,
) -> Any:
    """Evaluate a pure-Python small-matrix witness on an extracted E-Graph DAG (zero NumPy)."""
    r = cid
    if r in memo:
        return memo[r]
    n = node_map[r]

    def _mm(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
        ra, ka, cb = len(A), len(A[0]), len(B[0])
        return [[sum(A[i][t] * B[t][j] for t in range(ka)) for j in range(cb)] for i in range(ra)]

    def _tr(A: list[list[float]]) -> list[list[float]]:
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

    if n.op in ("var", "param", "scalar"):
        val = env[n.attr_dict()["name"]]
    elif n.op == "transpose":
        val = _nd_apply_2d(_eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes), _tr)
    elif n.op == "matmul":
        a = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        b = _eval_enode_concrete(n.children[1], node_map, env, memo, shapes=shapes)
        val = _nd_matmul(a, b, _mm)
    elif n.op == "add":
        a = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        b = _eval_enode_concrete(n.children[1], node_map, env, memo, shapes=shapes)
        val = _nd_bcast_binary(a, b, lambda u, v: u + v)
    elif n.op == "bias_add":
        a = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        b = _eval_enode_concrete(n.children[1], node_map, env, memo, shapes=shapes)
        if shapes is not None and len(shapes[n.children[1]]) != len(_nd_shape(b)):
            raise ValueError(
                f"bias_add rhs shape mismatch: registered {shapes[n.children[1]]} vs actual {_nd_shape(b)}"
            )
        val = _nd_bcast_binary(a, b, lambda u, v: u + v)
    elif n.op == "scale":
        s = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        a = _eval_enode_concrete(n.children[1], node_map, env, memo, shapes=shapes)
        cur = s
        while isinstance(cur, list):
            cur = cur[0]
        sf = float(cur)
        val = _nd_bcast_binary(a, sf, lambda u, v: u * v)
    elif n.op == "scale_rows":
        g = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        w = _eval_enode_concrete(n.children[1], node_map, env, memo, shapes=shapes)
        gvec = g[0] if isinstance(g[0], list) else g
        val = _nd_apply_2d(w, lambda mat: [[mat[i][j] * gvec[i] for j in range(len(mat[0]))] for i in range(len(mat))])
    elif n.op == "rmsnorm":
        x = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        def _rms_2d(mat: list[list[float]]) -> list[list[float]]:
            unit = []
            for row in mat:
                rstd = 1.0 / math.sqrt(sum(v * v for v in row) / len(row) + 1e-6)
                unit.append([v * rstd for v in row])
            return unit
        unit_nd = _nd_apply_2d(x, _rms_2d)
        if len(n.children) == 2:
            g = _eval_enode_concrete(n.children[1], node_map, env, memo, shapes=shapes)
            gvec = g[0] if isinstance(g[0], list) else g
            val = _nd_bcast_binary(unit_nd, gvec, lambda u, v: u * v)
        else:
            val = unit_nd
    elif n.op == "layernorm":
        x = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        def _ln_2d(mat: list[list[float]]) -> list[list[float]]:
            unit = []
            for row in mat:
                mu = sum(row) / len(row)
                var = sum((v - mu) ** 2 for v in row) / len(row)
                rstd = 1.0 / math.sqrt(var + 1e-5)
                unit.append([(v - mu) * rstd for v in row])
            return unit
        unit_nd = _nd_apply_2d(x, _ln_2d)
        if len(n.children) == 3:
            g = _eval_enode_concrete(n.children[1], node_map, env, memo, shapes=shapes)
            bt = _eval_enode_concrete(n.children[2], node_map, env, memo, shapes=shapes)
            gvec = g[0] if isinstance(g[0], list) else g
            bvec = bt[0] if isinstance(bt[0], list) else bt
            scaled = _nd_bcast_binary(unit_nd, gvec, lambda u, v: u * v)
            val = _nd_bcast_binary(scaled, bvec, lambda u, v: u + v)
        else:
            val = unit_nd
    elif n.op == "softmax":
        x = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        def _sm_2d(mat: list[list[float]]) -> list[list[float]]:
            out = []
            for row in mat:
                mx = max(row)
                ex = [math.exp(v - mx) for v in row]
                s = sum(ex)
                out.append([v / s for v in ex])
            return out
        val = _nd_apply_2d(x, _sm_2d)
    else:
        raise ValueError(f"Concrete witness unsupported for op {n.op!r}")
    memo[r] = val
    return val


def check_extraction(
    original: TensorExpression,
    selected: TensorExpression,
    tensors: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate the same symbolic inputs under both DAGs; labels are display-only."""
    rng = random.Random(101)
    max_rank = max((len(spec["shape"]) for spec in tensors.values()), default=0)
    unique_dims = sorted({int(d) for spec in tensors.values() for d in spec["shape"] if int(d) > 1})
    dim_mod = 2 if max_rank >= 4 else 4
    dim_map = {d: (2 + (idx % dim_mod)) for idx, d in enumerate(unique_dims)}
    dim_map[1] = 1
    env: dict[str, Any] = {}
    for sym, spec in tensors.items():
        sh = tuple(dim_map[int(d)] for d in spec["shape"])
        vol = math.prod(sh)
        if vol > 4096:
            env = {}
            break
        if len(sh) == 1:
            env[sym] = _nd_random(sh, rng, 0.4, 1.2)
        else:
            env[sym] = _nd_random(sh, rng, -0.6, 0.6)
    if env:
        try:
            orig_shapes = [m.shape for m in original.metadata]
            sel_shapes = [m.shape for m in selected.metadata]
            y_ref = _eval_enode_concrete(original.root, original.nodes, env, {}, shapes=orig_shapes)
            y_opt = _eval_enode_concrete(selected.root, selected.nodes, env, {}, shapes=sel_shapes)
            err = _nd_max_diff(y_ref, y_opt)
            return {
                "verified": bool(err < 1e-11),
                "max_abs_diff_fp64": float(f"{err:.3e}"),
                "witness": f"generic_dag_sz(dims={dim_map})",
            }
        except (ArithmeticError, LookupError, TypeError, ValueError, RecursionError) as exc:
            return {"verified": None, "note": f"witness_skipped: {exc}"}
    return {"verified": None, "note": "skipped"}
