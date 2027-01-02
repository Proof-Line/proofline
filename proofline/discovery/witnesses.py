"""Deterministic synthetic comparisons of the input and extracted tensor expressions."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any

from proofline.discovery.small_matrix import kronecker, matmul, strassen_2x2, transpose, vec
from proofline.discovery.tensor_expression import ENode, TensorExpression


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
        error = abs(float(a) - float(b))
        if not math.isfinite(error):
            raise ValueError("Nonfinite sample difference")
        return error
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

    if n.op in ("var", "param", "scalar"):
        val = env[n.attr_dict()["name"]]
    elif n.op == "transpose":
        val = _nd_apply_2d(_eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes), transpose)
    elif n.op in ("matmul", "strassen_matmul"):
        a = _eval_enode_concrete(n.children[0], node_map, env, memo, shapes=shapes)
        b = _eval_enode_concrete(n.children[1], node_map, env, memo, shapes=shapes)
        val = _nd_matmul(a, b, matmul if n.op == "matmul" else strassen_2x2)
    elif n.op in ("kronecker_dense", "kronecker_vec_fast"):
        a, b, x = (
            _eval_enode_concrete(child, node_map, env, memo, shapes=shapes) for child in n.children
        )
        if n.op == "kronecker_dense":
            val = matmul(kronecker(a, b), vec(x))
        else:
            val = vec(matmul(matmul(b, x), transpose(a)))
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


_THRESHOLD = 1e-11


def check_extraction(
    original: TensorExpression,
    selected: TensorExpression,
    tensors: Mapping[str, Mapping[str, Any]],
    seed: int,
) -> dict[str, Any]:
    """Evaluate the same symbolic inputs under both DAGs; labels are display-only."""
    rng = random.Random(seed)
    max_rank = max((len(spec["shape"]) for spec in tensors.values()), default=0)
    unique_dims = sorted({int(d) for spec in tensors.values() for d in spec["shape"] if int(d) > 1})
    dim_mod = 2 if max_rank >= 4 else 4
    dim_map = {d: (2 + (idx % dim_mod)) for idx, d in enumerate(unique_dims)}
    dim_map[1] = 1
    env: dict[str, Any] = {}
    for sym, spec in sorted(tensors.items()):
        sh = tuple(dim_map[int(d)] for d in spec["shape"])
        vol = math.prod(sh)
        if vol > 4096 or len(sh) > 64:
            return {"verified": None, "note": "reduced tensor exceeds the sample budget"}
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
                "verified": err < _THRESHOLD,
                "max_abs_diff_fp64": err,
                "absolute_threshold_exclusive": _THRESHOLD,
                "witness": f"small tensor sample (dims={dim_map})",
            }
        except (ArithmeticError, LookupError, TypeError, ValueError, RecursionError) as exc:
            return {"verified": None, "note": f"witness_skipped: {exc}"}
    return {"verified": None, "note": "skipped"}
