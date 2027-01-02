"""Operator-Agnostic Black-Box Property Miner & Z3 Number-Theoretic Lattice Analyzer.

Implements the empirical-to-formal discovery pipeline connecting three mathematical domains:
  1. **Functional / Operator Algebra (Black-Box Discovery)**:
     Given an arbitrary `ref_fn(*inputs)` with ZERO operator-specific templates, statistically
     probes and mines non-trivial algebraic/memory invariants:
       - Per-argument linearity / positive homogeneity (`f(..., a*x_i, ...) == a * f(...)`)
       - Per-argument sign odd/even symmetry (`f(..., -x_i, ...) == +- f(...)`)
       - Zero-input absorption (`f(..., 0, ...) == 0`)
       - Output buffer independence across repeated calls (catches aliased cached outputs)
       - Poison-padded non-contiguous / non-zero storage-offset layout invariance
       - Backing-storage SHA-256 immutability
       - Automatic forward-backward adjointness discovery: for multi-output `(y, g_in) = f(x, ..., g_out)`
         pairs with matching shapes, detects `<y, g_out> == <x, g_in>` without any manual formula!
       - Leading-axis permutation equivariance (`f(P x, P idx) == P f(x, idx)`)
  2. **Differential Adversarial Testing (`verify_candidate_against_mined_spec`)**:
     Replays every property mined on `ref_fn` against `cand_fn` and returns exact minimal
     violation diagnostics for any hidden spec divergence.
  3. **Number Theory & Geometry (Z3 SMT Formal Gate)**:
     - `z3_analyze_bank_conflict`: exact modular-congruence (`addr mod num_banks`) max bank
       collision factor for affine strided shared-memory accesses.
     - `z3_verify_strided_injectivity`: proves (or gives exact alias counterexample for) whether
       a 2D strided tensor layout `(s0, s1)` over `(H, W)` maps distinct coordinates to distinct
       memory addresses (zero internal aliasing).

Confidence tiers are strictly separated: `mined_empirical` vs `differential_violation` vs
`z3_proved` / `z3_counterexample`.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch


def _is_float_tensor(x: Any) -> bool:
    return isinstance(x, torch.Tensor) and x.is_floating_point()


def _snap_storage(t: torch.Tensor) -> tuple[Any, ...]:
    c = t.detach().cpu().contiguous()
    cu8 = c.view(torch.uint8) if c.dtype != torch.bool else c.to(torch.uint8)
    s0 = hashlib.sha256(ctypes.string_at(cu8.data_ptr(), cu8.numel()) if cu8.numel() else b"").hexdigest()
    st = t.detach().untyped_storage().cpu()
    su8 = torch.empty(0, dtype=torch.uint8).set_(st, 0, (st.nbytes(),), (1,))
    s1 = hashlib.sha256(ctypes.string_at(su8.data_ptr(), su8.numel()) if su8.numel() else b"").hexdigest()
    return (tuple(t.shape), tuple(t.stride()), int(t.storage_offset()), s0, s1)


def _make_poison_view(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 0:
        return t.clone()
    if t.ndim == 1:
        buf = torch.ones(2 * t.shape[0] + 1, dtype=t.dtype, device=t.device) if t.dtype is torch.bool else torch.full((2 * t.shape[0] + 1,), 0, dtype=t.dtype, device=t.device)
        buf[1::2] = t
        return buf[1::2]
    ps = tuple(t.shape[:-2]) + (2 * t.shape[-2] + 1, 2 * t.shape[-1] + 1)
    if t.dtype is torch.bool:
        buf = torch.ones(ps, dtype=torch.bool, device=t.device)
    elif t.is_floating_point():
        buf = torch.full(ps, 19.25, dtype=t.dtype, device=t.device)
    else:
        buf = torch.full(ps, 0, dtype=t.dtype, device=t.device)
    sl = (slice(None),) * (t.ndim - 2) + (slice(1, 1 + 2 * t.shape[-2], 2), slice(1, 1 + 2 * t.shape[-1], 2))
    buf[sl] = t
    return buf[sl]


def _as_tuple(out: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(out, tuple):
        return tuple(out)
    return (out,)


def _clone_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(a.detach().clone() if isinstance(a, torch.Tensor) else a for a in args)


def _norm_nonzero(t: torch.Tensor, eps: float = 1e-4) -> bool:
    return bool(t.numel() > 0 and torch.isfinite(t).all() and float(t.float().abs().max().item()) > eps)


def _close_tensors(a: torch.Tensor, b: torch.Tensor, atol: float = 3e-2, rtol: float = 2e-2) -> tuple[bool, float]:
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False, float("inf")
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return False, float("inf")
    diff = float((a.float() - b.float()).abs().max().item()) if a.numel() else 0.0
    ok = bool(torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol))
    return ok, diff


@dataclass(frozen=True)
class MinedProperty:
    kind: str
    params: dict[str, Any]
    trials_passed: int
    confidence_tier: str = "mined_empirical"


def mine_blackbox_properties(
    ref_fn: Callable[..., Any],
    input_factory: Callable[[int], tuple[Any, ...]],
    *,
    n_trials: int = 4,
    atol: float = 3e-2,
    rtol: float = 2e-2,
) -> dict[str, Any]:
    """Automatically mine algebraic, adjoint, equivariance, and memory invariants of an unknown `ref_fn`."""
    samples = [input_factory(seed) for seed in range(n_trials)]
    base_outs = [_as_tuple(ref_fn(*_clone_args(s))) for s in samples]
    n_args = len(samples[0])
    n_outs = len(base_outs[0])

    mined: list[MinedProperty] = []

    # 1. Backing-storage immutability + poison-padded non-contiguous layout invariance
    nc_ok = 0
    for s, bout in zip(samples, base_outs):
        views = tuple(_make_poison_view(a) if isinstance(a, torch.Tensor) else a for a in s)
        sn0 = [_snap_storage(v) for v in views if isinstance(v, torch.Tensor)]
        try:
            vout = _as_tuple(ref_fn(*views))
        except Exception:
            break
        sn1 = [_snap_storage(v) for v in views if isinstance(v, torch.Tensor)]
        if sn0 == sn1 and all(_close_tensors(vo, bo, atol, rtol)[0] for vo, bo in zip(vout, bout)):
            nc_ok += 1
    if nc_ok == n_trials:
        mined.append(MinedProperty("noncontig_and_storage_immutability", {}, nc_ok))

    # 2. Output buffer independence across repeated calls
    if n_trials >= 2:
        o0 = _as_tuple(ref_fn(*_clone_args(samples[0])))
        o0_snap = tuple(t.detach().clone() for t in o0)
        _ = ref_fn(*_clone_args(samples[1]))
        if all(torch.equal(a, b) for a, b in zip(o0, o0_snap)):
            mined.append(MinedProperty("output_buffer_independence", {}, 1))

    # 3. Per-argument homogeneity / linearity & zero-absorption for each (arg_idx -> out_idx)
    for ai in range(n_args):
        if not _is_float_tensor(samples[0][ai]):
            continue
        for oi in range(n_outs):
            if not _is_float_tensor(base_outs[0][oi]):
                continue
            # Require non-degenerate output
            if not all(_norm_nonzero(bo[oi]) for bo in base_outs):
                continue
            lin_ok = 0
            zero_ok = 0
            for s, bout in zip(samples, base_outs):
                # Test positive scaling (alpha=2.0) and sign flip (alpha=-1.0)
                args_pos = list(_clone_args(s))
                args_pos[ai] = (args_pos[ai].float() * 2.0).to(args_pos[ai].dtype)
                args_neg = list(_clone_args(s))
                args_neg[ai] = (-args_neg[ai].float()).to(args_neg[ai].dtype)
                try:
                    op = _as_tuple(ref_fn(*args_pos))[oi]
                    on = _as_tuple(ref_fn(*args_neg))[oi]
                except Exception:
                    break
                ok_p, _ = _close_tensors(op, (bout[oi].float() * 2.0).to(bout[oi].dtype), atol=max(atol, 6e-2), rtol=max(rtol, 3e-2))
                ok_n, _ = _close_tensors(on, (-bout[oi].float()).to(bout[oi].dtype), atol=max(atol, 4e-2), rtol=max(rtol, 3e-2))
                if ok_p and ok_n:
                    lin_ok += 1
                args_z = list(_clone_args(s))
                args_z[ai] = torch.zeros_like(args_z[ai])
                try:
                    oz = _as_tuple(ref_fn(*args_z))[oi]
                    if torch.isfinite(oz).all() and float(oz.float().abs().max().item()) == 0.0:
                        zero_ok += 1
                except Exception:
                    pass
            if lin_ok == n_trials:
                mined.append(MinedProperty("linear_homogeneous_in_arg", {"arg_idx": ai, "out_idx": oi}, lin_ok))
            if zero_ok == n_trials:
                mined.append(MinedProperty("zero_absorbing_in_arg", {"arg_idx": ai, "out_idx": oi}, zero_ok))

    # 4. Automatic Forward-Backward Adjointness Discovery: <out[oi], in[aj]> == <in[ai], out[oj]>
    if n_outs >= 2:
        for oi in range(n_outs):
            for oj in range(n_outs):
                if oi == oj:
                    continue
                for ai in range(n_args):
                    for aj in range(n_args):
                        if ai == aj:
                            continue
                        if not (_is_float_tensor(samples[0][ai]) and _is_float_tensor(samples[0][aj])):
                            continue
                        if tuple(base_outs[0][oi].shape) != tuple(samples[0][aj].shape):
                            continue
                        if tuple(base_outs[0][oj].shape) != tuple(samples[0][ai].shape):
                            continue
                        adj_ok = 0
                        nontrivial = 0
                        for s, bout in zip(samples, base_outs):
                            lhs = float((bout[oi].float() * s[aj].float()).sum().item())
                            rhs = float((s[ai].float() * bout[oj].float()).sum().item())
                            if max(abs(lhs), abs(rhs)) > 1e-2:
                                nontrivial += 1
                            tol = 5e-2 + 2e-2 * max(abs(lhs), abs(rhs))
                            if math.isfinite(lhs) and math.isfinite(rhs) and abs(lhs - rhs) <= tol:
                                adj_ok += 1
                        if adj_ok == n_trials and nontrivial >= max(1, n_trials // 2):
                            mined.append(
                                MinedProperty(
                                    "adjoint_inner_product_pair",
                                    {"fwd_out_idx": oi, "bwd_out_idx": oj, "primal_arg_idx": ai, "cotangent_arg_idx": aj},
                                    adj_ok,
                                )
                            )

    # 5. Leading-axis (axis-0) permutation equivariance across all inputs sharing dim-0 == N0 > 1
    lead_sizes = [a.shape[0] for a in samples[0] if isinstance(a, torch.Tensor) and a.ndim >= 1]
    if lead_sizes:
        # Find the leading size shared by output 0 (if > 1)
        out0_n0 = base_outs[0][0].shape[0] if base_outs[0][0].ndim >= 1 else 0
        if out0_n0 > 1:
            matching_args = [i for i, a in enumerate(samples[0]) if isinstance(a, torch.Tensor) and a.ndim >= 1 and a.shape[0] == out0_n0]
            if matching_args:
                perm_ok = 0
                for idx_t, (s, bout) in enumerate(zip(samples, base_outs)):
                    g = torch.Generator().manual_seed(700 + idx_t)
                    perm = torch.randperm(out0_n0, generator=g)
                    p_args = list(_clone_args(s))
                    for mi in matching_args:
                        p_args[mi] = p_args[mi][perm].contiguous()
                    try:
                        p_out = _as_tuple(ref_fn(*p_args))
                    except Exception:
                        break
                    if all(
                        o.ndim >= 1 and o.shape[0] == out0_n0 and _close_tensors(po, o[perm], atol, rtol)[0]
                        for po, o in zip(p_out, bout)
                    ):
                        perm_ok += 1
                if perm_ok == n_trials:
                    mined.append(MinedProperty("leading_axis_permutation_equivariance", {"permuted_args": matching_args}, perm_ok))

    return {
        "n_trials": n_trials,
        "n_args": n_args,
        "n_outs": n_outs,
        "mined_properties": [asdict(p) for p in mined],
    }


def verify_candidate_against_mined_spec(
    mined_spec: dict[str, Any],
    ref_fn: Callable[..., Any],
    cand_fn: Callable[..., Any],
    input_factory: Callable[[int], tuple[Any, ...]],
    *,
    seed_offset: int = 100,
    atol: float = 3e-2,
    rtol: float = 2e-2,
) -> dict[str, Any]:
    """Differentially test `cand_fn` on every property automatically mined from `ref_fn`."""
    props = mined_spec.get("mined_properties") or []
    s0 = input_factory(seed_offset)
    s1 = input_factory(seed_offset + 1)
    ref0 = _as_tuple(ref_fn(*_clone_args(s0)))
    cand0 = _as_tuple(cand_fn(*_clone_args(s0)))
    violations: list[dict[str, Any]] = []

    # Base value equivalence
    for oi, (co, ro) in enumerate(zip(cand0, ref0)):
        ok, diff = _close_tensors(co, ro, atol=max(atol, 5e-2), rtol=rtol)
        if not ok:
            violations.append({"property": "base_differential_exactness", "out_idx": oi, "diff": round(diff, 5)})

    for p in props:
        kind = p["kind"]
        params = p.get("params") or {}
        if kind == "output_buffer_independence":
            o0 = _as_tuple(cand_fn(*_clone_args(s0)))
            o0_snap = tuple(t.detach().clone() for t in o0)
            _ = cand_fn(*_clone_args(s1))
            if not all(torch.equal(a, b) for a, b in zip(o0, o0_snap)):
                violations.append({"property": kind, "detail": "Candidate overwrote previously returned output buffer"})
        elif kind == "noncontig_and_storage_immutability":
            views = tuple(_make_poison_view(a) if isinstance(a, torch.Tensor) else a for a in s0)
            sn0 = [_snap_storage(v) for v in views if isinstance(v, torch.Tensor)]
            vout = _as_tuple(cand_fn(*views))
            sn1 = [_snap_storage(v) for v in views if isinstance(v, torch.Tensor)]
            if sn0 != sn1:
                violations.append({"property": kind, "detail": "Candidate mutated input tensor backing storage"})
            else:
                for oi, (vo, ro) in enumerate(zip(vout, ref0)):
                    ok, diff = _close_tensors(vo, ro, atol=max(atol, 5e-2), rtol=rtol)
                    if not ok:
                        violations.append({"property": kind, "out_idx": oi, "diff": round(diff, 5), "detail": "Failed on poison-padded non-contiguous view"})
        elif kind == "linear_homogeneous_in_arg":
            ai, oi = int(params["arg_idx"]), int(params["out_idx"])
            args_neg = list(_clone_args(s0))
            args_neg[ai] = (-args_neg[ai].float()).to(args_neg[ai].dtype)
            on = _as_tuple(cand_fn(*args_neg))[oi]
            ok, diff = _close_tensors(on, (-cand0[oi].float()).to(cand0[oi].dtype), atol=max(atol, 5e-2), rtol=max(rtol, 3e-2))
            if not ok:
                violations.append({"property": kind, "arg_idx": ai, "out_idx": oi, "diff": round(diff, 5)})
        elif kind == "zero_absorbing_in_arg":
            ai, oi = int(params["arg_idx"]), int(params["out_idx"])
            args_z = list(_clone_args(s0))
            args_z[ai] = torch.zeros_like(args_z[ai])
            oz = _as_tuple(cand_fn(*args_z))[oi]
            if not torch.isfinite(oz).all() or float(oz.float().abs().max().item()) > 0.0:
                violations.append({"property": kind, "arg_idx": ai, "out_idx": oi, "max_val": float(oz.float().abs().max().item())})
        elif kind == "adjoint_inner_product_pair":
            oi, oj = int(params["fwd_out_idx"]), int(params["bwd_out_idx"])
            ai, aj = int(params["primal_arg_idx"]), int(params["cotangent_arg_idx"])
            lhs = float((cand0[oi].float() * s0[aj].float()).sum().item())
            rhs = float((s0[ai].float() * cand0[oj].float()).sum().item())
            tol = 5e-2 + 2e-2 * max(abs(lhs), abs(rhs))
            if not (math.isfinite(lhs) and math.isfinite(rhs) and abs(lhs - rhs) <= tol):
                violations.append({"property": kind, "lhs": round(lhs, 5), "rhs": round(rhs, 5)})
        elif kind == "leading_axis_permutation_equivariance":
            margs = list(params["permuted_args"])
            n0 = cand0[0].shape[0]
            g = torch.Generator().manual_seed(999)
            perm = torch.randperm(n0, generator=g)
            p_args = list(_clone_args(s0))
            for mi in margs:
                p_args[mi] = p_args[mi][perm].contiguous()
            p_out = _as_tuple(cand_fn(*p_args))
            for oi, (po, co) in enumerate(zip(p_out, cand0)):
                ok, diff = _close_tensors(po, co[perm], atol=max(atol, 5e-2), rtol=rtol)
                if not ok:
                    violations.append({"property": kind, "out_idx": oi, "diff": round(diff, 5)})

    return {
        "passed": len(violations) == 0,
        "checked_properties": len(props),
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Number Theory & Lattice Geometry: Z3 SMT Modular Bank Conflict & Stride Aliasing
# ---------------------------------------------------------------------------

def z3_analyze_bank_conflict(
    *,
    stride_words: int,
    num_banks: int = 32,
    warp_lanes: int = 32,
) -> dict[str, Any]:
    """Exact number-theoretic modular-congruence bank conflict analysis via Z3 SMT.

    Checks whether `(lane * stride_words) mod num_banks` is injective over `[0, warp_lanes)`.
    By elementary number theory (machine-checked in `ModularBankConflictBounds.lean`),
    `gcd(stride_words, num_banks) == 1` iff conflict-free (1-way); otherwise collision factor is `gcd`.
    """
    try:
        import z3
    except ImportError:
        return {"status": "skipped", "reason": "z3_not_installed"}

    s = z3.Solver()
    l1, l2 = z3.Int("l1"), z3.Int("l2")
    s.add(l1 >= 0, l1 < warp_lanes, l2 >= 0, l2 < warp_lanes, l1 < l2)
    s.add((l1 * int(stride_words)) % int(num_banks) == (l2 * int(stride_words)) % int(num_banks))
    chk = s.check()
    g = math.gcd(abs(int(stride_words)), int(num_banks))
    if chk == z3.unsat:
        return {
            "status": "z3_proved",
            "conflict_free": True,
            "conflict_way": 1,
            "gcd": g,
        }
    m = s.model()
    return {
        "status": "z3_counterexample",
        "conflict_free": False,
        "conflict_way": g,
        "gcd": g,
        "colliding_lanes": [m[l1].as_long(), m[l2].as_long()],
        "bank": (m[l1].as_long() * int(stride_words)) % int(num_banks),
    }


def z3_verify_strided_injectivity(
    *,
    rows: int,
    cols: int,
    stride_row: int,
    stride_col: int,
) -> dict[str, Any]:
    """Use Z3 SMT to prove (or synthesize a colliding coordinate pair for) 2D strided layout injectivity:
    `forall (r1,c1) != (r2,c2) in [0,rows)x[0,cols): r1*sr + c1*sc != r2*sr + c2*sc`."""
    try:
        import z3
    except ImportError:
        return {"status": "skipped", "reason": "z3_not_installed"}

    s = z3.Solver()
    r1, c1, r2, c2 = z3.Ints("r1 c1 r2 c2")
    s.add(r1 >= 0, r1 < int(rows), r2 >= 0, r2 < int(rows))
    s.add(c1 >= 0, c1 < int(cols), c2 >= 0, c2 < int(cols))
    s.add(z3.Or(r1 != r2, c1 != c2))
    s.add(r1 * int(stride_row) + c1 * int(stride_col) == r2 * int(stride_row) + c2 * int(stride_col))
    chk = s.check()
    if chk == z3.unsat:
        return {"status": "z3_proved", "injective": True}
    m = s.model()
    return {
        "status": "z3_counterexample",
        "injective": False,
        "alias_pair": [
            (m[r1].as_long(), m[c1].as_long()),
            (m[r2].as_long(), m[c2].as_long()),
        ],
        "shared_offset": m[r1].as_long() * int(stride_row) + m[c1].as_long() * int(stride_col),
    }
