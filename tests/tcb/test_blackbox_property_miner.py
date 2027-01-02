"""Unit tests for operator-agnostic black-box property mining and Z3 lattice/number-theory gates."""

from __future__ import annotations

import math
import torch

from proofline.tcb.blackbox_property_miner import (
    mine_blackbox_properties,
    verify_candidate_against_mined_spec,
    z3_analyze_bank_conflict,
    z3_verify_strided_injectivity,
)


def _ref_block_sparse_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask: torch.Tensor) -> torch.Tensor:
    B, H, S, D = q.shape
    scale = 1.0 / math.sqrt(D)
    nb = S // 64
    out = torch.zeros_like(q)
    qf, kf, vf = q.float(), k.float(), v.float()
    for b in range(B):
        for h in range(H):
            for qi in range(nb):
                ak = torch.nonzero(block_mask[b, h, qi], as_tuple=False).flatten()
                if ak.numel() == 0:
                    continue
                q_blk = qf[b, h, qi * 64 : (qi + 1) * 64]
                k_cat = torch.cat([kf[b, h, int(kj) * 64 : (int(kj) + 1) * 64] for kj in ak.tolist()], dim=0)
                v_cat = torch.cat([vf[b, h, int(kj) * 64 : (int(kj) + 1) * 64] for kj in ak.tolist()], dim=0)
                probs = torch.softmax((q_blk @ k_cat.T) * scale, dim=-1)
                out[b, h, qi * 64 : (qi + 1) * 64] = (probs @ v_cat).to(q.dtype)
    return out


def _ref_gather_bwd(x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, go: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Linear gather forward + exact adjoint scatter-add backward: <out, go> == <x, gx>
    xf = x.float()
    gof = go.float()
    wf = w.float().unsqueeze(-1)
    out = (xf.index_select(0, idx) * wf).to(x.dtype)
    gx = torch.zeros_like(xf)
    gx.index_add_(0, idx, gof * wf)
    return out, gx


def _ref_moe_grouped(x: torch.Tensor, weights: torch.Tensor, eids: torch.Tensor) -> torch.Tensor:
    T, _ = x.shape
    E, _, N = weights.shape
    out = torch.empty((T, N), dtype=x.dtype, device=x.device)
    for e in range(E):
        sel = torch.nonzero(eids == e, as_tuple=False).flatten()
        if sel.numel():
            out.index_copy_(0, sel, torch.matmul(x.index_select(0, sel).float(), weights[e].float()).to(x.dtype))
    return out


def test_blackbox_miner_discovers_properties_and_catches_bugs() -> None:
    def gen_p1(seed: int):
        g = torch.Generator().manual_seed(seed)
        return (
            torch.randn(1, 1, 128, 32, generator=g, dtype=torch.bfloat16) * 0.4,
            torch.randn(1, 1, 128, 32, generator=g, dtype=torch.bfloat16) * 0.4,
            torch.randn(1, 1, 128, 32, generator=g, dtype=torch.bfloat16) * 0.4,
            torch.tensor([[[[True, True], [True, False]]]], dtype=torch.bool),
        )

    def gen_p2(seed: int):
        g = torch.Generator().manual_seed(seed)
        return (
            torch.randn(11, 16, generator=g, dtype=torch.bfloat16) * 0.5,
            torch.randint(0, 11, (17,), generator=g, dtype=torch.int64),
            torch.randn(17, generator=g, dtype=torch.float32) * 0.5,
            torch.randn(17, 16, generator=g, dtype=torch.bfloat16) * 0.5,
        )

    def gen_p3(seed: int):
        g = torch.Generator().manual_seed(seed)
        return (
            torch.randn(19, 32, generator=g, dtype=torch.bfloat16) * 0.4,
            torch.randn(4, 32, 32, generator=g, dtype=torch.bfloat16) * 0.4,
            torch.randint(0, 4, (19,), generator=g, dtype=torch.int32),
        )

    m1 = mine_blackbox_properties(_ref_block_sparse_attn, gen_p1, n_trials=3)
    k1 = {(p["kind"], p["params"].get("arg_idx")) for p in m1["mined_properties"]}
    assert ("linear_homogeneous_in_arg", 2) in k1
    assert ("linear_homogeneous_in_arg", 0) not in k1
    assert ("output_buffer_independence", None) in k1

    m2 = mine_blackbox_properties(_ref_gather_bwd, gen_p2, n_trials=3)
    k2 = {p["kind"] for p in m2["mined_properties"]}
    assert "adjoint_inner_product_pair" in k2

    m3 = mine_blackbox_properties(_ref_moe_grouped, gen_p3, n_trials=3)
    k3 = {p["kind"] for p in m3["mined_properties"]}
    assert "leading_axis_permutation_equivariance" in k3

    cache: list[torch.Tensor | None] = [None]
    def bug_alias(q, k, v, m):
        o = _ref_block_sparse_attn(q, k, v, m)
        if cache[0] is None:
            cache[0] = o.clone()
        else:
            cache[0].copy_(o)
        return cache[0]

    v1 = verify_candidate_against_mined_spec(m1, _ref_block_sparse_attn, bug_alias, gen_p1)
    assert not v1["passed"]
    assert any(x["property"] == "output_buffer_independence" for x in v1["violations"])

    v2 = verify_candidate_against_mined_spec(
        m2, _ref_gather_bwd, lambda x, idx, w, go: (_ref_gather_bwd(x, idx, w, go)[0], _ref_gather_bwd(x, idx, w, go)[1] * 0.5), gen_p2
    )
    assert not v2["passed"]
    assert any(x["property"] == "adjoint_inner_product_pair" for x in v2["violations"])

    v3 = verify_candidate_against_mined_spec(
        m3, _ref_moe_grouped, lambda x, w, e: torch.zeros((x.shape[0], w.shape[2]), dtype=x.dtype) if not x.is_contiguous() else _ref_moe_grouped(x, w, e), gen_p3
    )
    assert not v3["passed"]
    assert any(x["property"] == "noncontig_and_storage_immutability" for x in v3["violations"])


def test_z3_number_theoretic_bank_conflict_and_stride_injectivity() -> None:
    b33 = z3_analyze_bank_conflict(stride_words=33, num_banks=32)
    assert b33["status"] == "z3_proved" and b33["conflict_free"] is True and b33["conflict_way"] == 1

    b32 = z3_analyze_bank_conflict(stride_words=32, num_banks=32)
    assert b32["status"] == "z3_counterexample" and b32["conflict_free"] is False and b32["conflict_way"] == 32

    s_ok = z3_verify_strided_injectivity(rows=64, cols=64, stride_row=65, stride_col=1)
    assert s_ok["status"] == "z3_proved" and s_ok["injective"] is True

    s_bad = z3_verify_strided_injectivity(rows=64, cols=64, stride_row=16, stride_col=1)
    assert s_bad["status"] == "z3_counterexample" and s_bad["injective"] is False
    (r1, c1), (r2, c2) = s_bad["alias_pair"]
    assert (r1, c1) != (r2, c2) and r1 * 16 + c1 == r2 * 16 + c2
