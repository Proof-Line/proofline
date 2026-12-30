"""Differential soundness tests and randomized FX fuzzer for Proofline rewrites.

Covers all four semantic soundness invariants enforced by `verify_rewrite_plan`
and `_propagate_shapes`:
  1. Storage identity preservation (`data_ptr`, `numpy`, `is`, `untyped_storage`)
  2. Layout & contiguity preservation (`s + 0`, `- 0`, `* 1`, `/ 1`, `* 0`, `.view`, `.stride`)
  3. Zero-mutation isolated shape probe (`nn.Embedding(max_norm=...)`, `F.embedding`)
  4. Post-substitution / post-CSE packed-projection materialization (`.stride`, `.view`)
"""

from __future__ import annotations

import copy
import random
from typing import Any

import pytest
import torch
from torch import Tensor, fx, nn
import torch.nn.functional as F

from proofline.compiler.fx_rewrites import optimize_fx_module


def _assert_equivalent(expected: Any, actual: Any) -> None:
    if isinstance(expected, Tensor):
        assert isinstance(actual, Tensor)
        assert expected.dtype == actual.dtype
        assert expected.shape == actual.shape
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    elif isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(expected) == len(actual)
        for e, a in zip(expected, actual, strict=True):
            _assert_equivalent(e, a)
    else:
        assert actual == expected


# ============================================================================
# 1. Storage Identity Preservation (exact AND algebraic)
# ============================================================================


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_identity_data_ptr_not_merged_by_cse(semantics: str) -> None:
    class IndependentDataPtr(nn.Module):
        def forward(self, x: Tensor) -> tuple[bool, bool, bool]:
            a = torch.relu(x)
            b = torch.relu(x)
            c = x + 1.0
            d = x + 1.0
            e = torch.zeros_like(x)
            f = torch.zeros_like(x)
            return (
                a.data_ptr() == b.data_ptr(),
                c.data_ptr() == d.data_ptr(),
                e.data_ptr() == f.data_ptr(),
            )

    x = torch.randn(4, 4)
    model = IndependentDataPtr().eval()
    expected = model(x)
    assert expected == (False, False, False)

    opt, stats = optimize_fx_module(model, x, semantics=semantics)
    assert stats["cse_eliminated"] == 0
    assert opt(x) == expected


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_identity_numpy_and_storage_not_merged(semantics: str) -> None:
    class IndependentNumpyAndStorage(nn.Module):
        def forward(self, x: Tensor) -> tuple[bool, bool]:
            a = torch.sin(x)
            b = torch.sin(x)
            c = torch.cos(x)
            d = torch.cos(x)
            return (
                a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr(),
                bool(c.numpy().ctypes.data == d.numpy().ctypes.data),
            )

    x = torch.randn(3, 4)
    model = IndependentNumpyAndStorage().eval()
    expected = model(x)
    assert expected == (False, False)

    opt, stats = optimize_fx_module(model, x, semantics=semantics)
    assert stats["cse_eliminated"] == 0
    assert opt(x) == expected


# ============================================================================
# 2. Non-Contiguous Slice Identity Elimination + View / Stride Safety
# ============================================================================


@pytest.mark.parametrize("op_kind", ["add0", "sub0", "mul1", "div1", "add_zeros", "mul_ones"])
def test_noncontiguous_slice_identity_before_view_preserved(op_kind: str) -> None:
    class SliceIdentityView(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            s = x[:, :6]
            if op_kind == "add0":
                y = s + 0.0
            elif op_kind == "sub0":
                y = s - 0.0
            elif op_kind == "mul1":
                y = s * 1.0
            elif op_kind == "div1":
                y = s / 1.0
            elif op_kind == "add_zeros":
                y = s + torch.zeros_like(s)
            else:
                y = s * torch.ones_like(s)
            return y.view(-1).sum()

    x = torch.ones(5, 10)
    model = SliceIdentityView().eval()
    expected = model(x)
    assert float(expected) == 30.0

    opt, _ = optimize_fx_module(model, x, semantics="algebraic")
    actual = opt(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_transposed_mul_zero_stride_and_two_hop_view_preserved() -> None:
    class TransposeZeroAndTwoHopView(nn.Module):
        def forward(self, x: Tensor) -> tuple[int, Tensor]:
            t = x.t()
            z = t * 0.0
            s = x[:, :6]
            y = s + 0.0
            v = y.transpose(0, 1)
            return z.stride(0), v.stride(1) + v.sum()

    x = torch.ones(5, 10)
    model = TransposeZeroAndTwoHopView().eval()
    expected = model(x)

    opt, _ = optimize_fx_module(model, x, semantics="algebraic")
    actual = opt(x)
    _assert_equivalent(expected, actual)


def test_noncontiguous_slice_identity_without_layout_observer_still_optimizes() -> None:
    class SliceIdentitySumOnly(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            s = x[:, :6]
            y = s + 0.0
            return y.sum()

    x = torch.ones(5, 10)
    model = SliceIdentitySumOnly().eval()
    opt, stats = optimize_fx_module(model, x, semantics="algebraic")
    assert stats["zero_identity_eliminated"] == 1
    torch.testing.assert_close(opt(x), model(x), rtol=0, atol=0)


# ============================================================================
# 3. Zero-Mutation Isolated Shape Probe (Embedding max_norm)
# ============================================================================


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_embedding_max_norm_snapshot_and_two_call_trajectory(semantics: str) -> None:
    class EmbeddingSnapshot(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(2, 1, max_norm=1.4)
            with torch.no_grad():
                self.emb.weight.fill_(7.0)

        def forward(self, idx: Tensor) -> Tensor:
            snap = self.emb.weight[0, 0].clone()
            _ = self.emb(idx)
            return snap

    idx = torch.tensor([0])
    model = EmbeddingSnapshot().eval()
    ref = copy.deepcopy(model)

    opt, _ = optimize_fx_module(model, idx, semantics=semantics)

    # Probe must not mutate either the original model or the optimized snapshot.
    assert float(model.emb.weight[0, 0]) == 7.0
    assert float(opt.emb.weight[0, 0]) == 7.0

    # Two-call trajectory must match identically: Call 1 sees 7.0, Call 2 sees 1.4.
    ref_calls = [ref(idx), ref(idx)]
    opt_calls = [opt(idx), opt(idx)]
    assert float(opt_calls[0]) == pytest.approx(7.0)
    assert float(opt_calls[1]) == pytest.approx(1.4)
    torch.testing.assert_close(opt_calls[0], ref_calls[0], rtol=0, atol=0)
    torch.testing.assert_close(opt_calls[1], ref_calls[1], rtol=1e-5, atol=1e-5)


def test_functional_embedding_max_norm_snapshot() -> None:
    class FunctionalEmbeddingSnapshot(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.full((2, 1), 7.0))

        def forward(self, idx: Tensor) -> Tensor:
            snap = self.weight[0, 0].clone()
            _ = F.embedding(idx, self.weight, max_norm=1.4)
            return snap

    idx = torch.tensor([0])
    model = FunctionalEmbeddingSnapshot().eval()
    ref = copy.deepcopy(model)
    opt, _ = optimize_fx_module(model, idx, semantics="algebraic")

    ref_calls = [ref(idx), ref(idx)]
    opt_calls = [opt(idx), opt(idx)]
    torch.testing.assert_close(opt_calls[0], ref_calls[0], rtol=0, atol=0)
    torch.testing.assert_close(opt_calls[1], ref_calls[1], rtol=1e-5, atol=1e-5)


# ============================================================================
# 4. Packed Linear Materialization Across Substitute & CSE Consumers
# ============================================================================


def test_packed_linear_stride_and_view_after_substitute_and_cse() -> None:
    class PackedLinearConsumers(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(8, 3)
            self.l2 = nn.Linear(8, 5)

        def forward(self, x: Tensor) -> tuple[int, int, Tensor, Tensor]:
            y1 = self.l1(x)
            y2 = self.l2(x)
            z = y1 + 0.0
            y3 = self.l1(x)
            return z.stride(0), y3.stride(0), z.view(-1).sum(), y2.sum()

    torch.manual_seed(11)
    x = torch.randn(4, 8)
    model = PackedLinearConsumers().eval()
    expected = model(x)
    assert expected[0] == 3 and expected[1] == 3

    opt, stats = optimize_fx_module(model, x, semantics="algebraic")
    assert stats["fused_shared_input_linear_groups"] == 1
    actual = opt(x)
    _assert_equivalent(expected, actual)


# ============================================================================
# 5. Randomized Differential FX Soundness Fuzzer
# ============================================================================


class _FuzzModule(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        rng = random.Random(seed)
        self.l1 = nn.Linear(8, 3)
        self.l2 = nn.Linear(8, 5)
        self.use_emb = rng.random() < 0.35
        if self.use_emb:
            self.emb = nn.Embedding(4, 2, max_norm=1.2)
            with torch.no_grad():
                self.emb.weight.fill_(5.0)
        self.pattern = rng.choice(
            [
                "slice_ident_view",
                "pack_subst_stride",
                "pack_cse_stride",
                "id_data_ptr",
                "trans_mul0_stride",
                "mixed_all",
            ]
        )
        self.ident_op = rng.choice(["add0", "sub0", "mul1", "div1"])

    def _ident(self, t: Tensor) -> Tensor:
        if self.ident_op == "add0":
            return t + 0.0
        if self.ident_op == "sub0":
            return t - 0.0
        if self.ident_op == "mul1":
            return t * 1.0
        return t / 1.0

    def forward(self, x: Tensor, idx: Tensor) -> tuple[Any, ...]:
        outs: list[Any] = []
        if self.use_emb:
            outs.append(self.emb.weight[0, 0].clone())
            _ = self.emb(idx)
        if self.pattern in ("slice_ident_view", "mixed_all"):
            s = x[:, :6]
            y = self._ident(s)
            outs.append(y.view(-1).sum())
            outs.append(y.is_contiguous())
        if self.pattern in ("pack_subst_stride", "mixed_all"):
            y1 = self.l1(x)
            y2 = self.l2(x)
            z = self._ident(y1)
            outs.append(z.stride(0))
            outs.append(y2.sum())
        if self.pattern in ("pack_cse_stride", "mixed_all"):
            a1 = self.l1(x)
            a2 = self.l2(x)
            a3 = self.l1(x)
            outs.append(a3.stride(0))
            outs.append(a1.sum() + a2.sum())
        if self.pattern in ("id_data_ptr", "mixed_all"):
            p = torch.relu(x)
            q = torch.relu(x)
            outs.append(p.data_ptr() == q.data_ptr())
        if self.pattern in ("trans_mul0_stride", "mixed_all"):
            tz = x.t() * 0.0
            outs.append(tz.stride(0))
        return tuple(outs)


@pytest.mark.parametrize("seed", list(range(30)))
@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_randomized_differential_fx_soundness_fuzzer(seed: int, semantics: str) -> None:
    torch.manual_seed(1000 + seed)
    model = _FuzzModule(seed).eval()
    ref = copy.deepcopy(model)
    x = torch.randn(4, 8)
    idx = torch.tensor([0, 1])

    opt, _ = optimize_fx_module(model, (x, idx), semantics=semantics)

    # Compare 2-call trajectories to catch state-ordering / probe-mutation bugs.
    for _ in range(2):
        expected = ref(x, idx)
        actual = opt(x, idx)
        _assert_equivalent(expected, actual)
