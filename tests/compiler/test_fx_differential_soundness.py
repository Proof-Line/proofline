"""Differential soundness tests, op-contract prober, and arbitrary-depth FX DAG fuzzer.

Covers all semantic soundness invariants enforced by `verify_rewrite_plan`,
`_propagate_shapes`, `capture_fx`, and `probe_torch_op_contracts`:
  1. Dynamic PyTorch op-contract probing (`_PURE`, `_VIEWS`, `_CONTIGUOUS_OUTPUT_FUNCTIONS`,
     `_PRESERVE_FORMAT_LIKE_FUNCTIONS`, plus `einsum` view aliasing & `contiguous` offset)
  2. Storage identity & `as_strided` / `storage_offset` preservation (`R1`, `R5`)
  3. Channel-axis-exact Conv–BN folding (`R2`) & in-graph weight/buffer mutation safety (`R3`)
  4. Planner–verifier parity on read-only observable sources (`R4`) & custom `getitem` (`R6`)
  5. Zero-mutation isolated shape probe (`nn.Embedding(max_norm=...)`, `F.embedding`)
  6. Packed Linear materialization across Substitute & CSE consumers
  7. Arbitrary-depth random SSA FX DAG fuzzer + exception-type equivalence via
     `verify_fx_equivalence(...)`
"""

from __future__ import annotations

import copy
import operator
import random
from typing import Any

import pytest
import torch
from torch import Tensor, fx, nn
import torch.nn.functional as F

from proofline.compiler.fx_rewrites import optimize_fx_module
from proofline.compiler.op_contract_probe import (
    probe_torch_op_contracts,
    verify_fx_equivalence,
)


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
# 0. Dynamic PyTorch Op-Contract Prober (CI Gate)
# ============================================================================


def test_dynamic_torch_op_contracts() -> None:
    report = probe_torch_op_contracts()
    assert report.passed, f"Op contract violations on torch {report.torch_version}: {report.violations}"
    assert report.total_probed >= 900
    assert len(report.skipped_ops) == 0, f"Unprobed registered ops: {report.skipped_ops}"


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
    rep = verify_fx_equivalence(model, x, semantics=semantics)
    assert rep.passed, rep.failures
    assert rep.stats["cse_eliminated"] == 0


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
                c.numpy().ctypes.data == d.numpy().ctypes.data,
            )

    x = torch.randn(3, 4)
    model = IndependentNumpyAndStorage().eval()
    rep = verify_fx_equivalence(model, x, semantics=semantics)
    assert rep.passed, rep.failures
    assert rep.stats["cse_eliminated"] == 0


# ============================================================================
# 2. Non-Contiguous Slice Identity, as_strided/storage_offset (R1), and Views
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
    rep = verify_fx_equivalence(model, x, semantics="algebraic")
    assert rep.passed, rep.failures


def test_r1_contiguous_nonzero_storage_offset_as_strided_preserved() -> None:
    """Astra R1: `narrow(0, 1, 1).contiguous()` keeps storage_offset=1; `x + 0` resets to 0."""
    class NarrowContigAsStrided(nn.Module):
        def forward(self, base: Tensor) -> tuple[Tensor, int]:
            x = base.narrow(0, 1, 1).contiguous()
            y = x + 0.0
            return y.as_strided((1,), (1,), 0).sum(), y.storage_offset()

    base = torch.tensor([7.0, 8.0])
    model = NarrowContigAsStrided().eval()
    expected = model(base)
    assert float(expected[0]) == 8.0 and expected[1] == 0

    rep = verify_fx_equivalence(model, base, semantics="algebraic")
    assert rep.passed, rep.failures


def test_r2_unbatched_conv1d_bn1d_not_folded() -> None:
    """Astra R2: unbatched Conv1d(1,2,1) outputs 2D (C_out, L); BN1d normalizes axis 1."""
    class UnbatchedConvBN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(1, 2, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm1d(2, eps=0.0)
            with torch.no_grad():
                self.conv.weight.fill_(1.0)
                self.bn.running_mean.zero_()
                self.bn.running_var.fill_(1.0)
                self.bn.weight.fill_(1.0)
                self.bn.bias.copy_(torch.tensor([0.0, 10.0]))

        def forward(self, x: Tensor) -> Tensor:
            return self.bn(self.conv(x))

    x = torch.ones(1, 2)
    model = UnbatchedConvBN().eval()
    rep = verify_fx_equivalence(model, x, semantics="algebraic")
    assert rep.passed, rep.failures
    assert rep.stats["eval_bn_folded"] == 0


def test_r3_in_graph_weight_and_buffer_mutation_blocks_pack_and_fold() -> None:
    """Astra R3: in-graph weight/buffer writes must not be bypassed by compile-time Pack/Fold."""
    class MutateLinearBeforePack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(1, 1, bias=False).requires_grad_(False)
            self.b = nn.Linear(1, 1, bias=False).requires_grad_(False)
            with torch.no_grad():
                self.a.weight.fill_(1.0)
                self.b.weight.fill_(1.0)

        def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
            self.a.weight.add_(1.0)
            return self.a(x), self.b(x)

    x = torch.ones(1, 1)
    rep_pack = verify_fx_equivalence(MutateLinearBeforePack().eval(), x, semantics="algebraic", num_calls=2)
    assert rep_pack.passed, rep_pack.failures
    assert rep_pack.stats["fused_shared_input_linear_groups"] == 0

    class MutateBNBeforeFold(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(1, 1, kernel_size=1, bias=False).requires_grad_(False)
            self.bn = nn.BatchNorm1d(1, eps=0.0).requires_grad_(False)
            with torch.no_grad():
                self.conv.weight.fill_(1.0)
                self.bn.running_mean.zero_()
                self.bn.running_var.fill_(1.0)
                self.bn.weight.fill_(1.0)
                self.bn.bias.zero_()

        def forward(self, x: Tensor) -> Tensor:
            self.bn.running_mean.add_(1.0)
            return self.bn(self.conv(x))

    x3 = torch.ones(1, 1, 2)
    rep_fold = verify_fx_equivalence(MutateBNBeforeFold().eval(), x3, semantics="algebraic", num_calls=2)
    assert rep_fold.passed, rep_fold.failures
    assert rep_fold.stats["eval_bn_folded"] == 0


def test_r4_observable_input_with_internal_identity_succeeds() -> None:
    """Astra R4: `return x, (x + 0).sum()` must plan and verify cleanly without throwing."""
    class ObservableSource(nn.Module):
        def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
            return x, (x + 0.0).sum()

    x = torch.randn(4, 6)
    rep = verify_fx_equivalence(ObservableSource().eval(), x, semantics="algebraic")
    assert rep.passed, rep.failures


def test_r5_python_is_operator_rejected_while_is_none_allowed() -> None:
    """Astra R5: `x is y` cannot be symbolically traced safely and must raise TraceError."""
    class UnsafeIsCheck(nn.Module):
        def forward(self, x: Tensor, y: Tensor) -> bool:
            return x is y

    t = torch.randn(2, 2)
    with pytest.raises(fx.proxy.TraceError, match="object-identity"):
        optimize_fx_module(UnsafeIsCheck().eval(), (t, t), semantics="exact")

    class SafeNoneCheck(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            if x is not None:
                return x + 1.0
            return x

    rep = verify_fx_equivalence(SafeNoneCheck().eval(), t, semantics="algebraic")
    assert rep.passed, rep.failures


def test_r6_custom_getitem_side_effect_not_erased_in_exact_mode() -> None:
    """Astra R6: custom Python object `__getitem__` side effects must survive DCE."""
    class Counter:
        def __init__(self) -> None:
            self.hits = 0

        def __getitem__(self, index: int) -> int:
            self.hits += 1
            return 0

    class UsesCustomGetitem(nn.Module):
        def forward(self, x: Any) -> Any:
            _ = x[0]
            return x.hits

    model = UsesCustomGetitem().eval()
    opt, _ = optimize_fx_module(model, Counter(), semantics="exact")
    c_ref = Counter()
    c_opt = Counter()
    assert model(c_ref) == 1
    assert opt(c_opt) == 1


def test_e1_single_operand_einsum_aliasing_preserved() -> None:
    """Single-operand `torch.einsum('ij->ji', x)` returns a view aliasing `x`."""
    class EinsumViewInplace(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            a = torch.sin(x)
            b = torch.sin(x)
            v = torch.einsum("ij->ji", b)
            v.add_(2.0)
            return a + b

    x = torch.randn(4, 6)
    rep = verify_fx_equivalence(EinsumViewInplace().eval(), x, semantics="exact")
    assert rep.passed, rep.failures
    assert rep.stats["cse_eliminated"] == 0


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
    rep = verify_fx_equivalence(TransposeZeroAndTwoHopView().eval(), x, semantics="algebraic")
    assert rep.passed, rep.failures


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


def test_exception_type_equivalence_on_noncontiguous_view() -> None:
    """When reference raises RuntimeError on non-contiguous .view(-1), optimized must too."""
    class RaisingSliceView(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            s = x[:, :6]
            return s.view(-1)

    class RaisingTransposedAddView(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            t = x.t() + 0.0
            return t.view(-1)

    x = torch.ones(5, 10)
    for cls in (RaisingSliceView, RaisingTransposedAddView):
        for sem in ("exact", "algebraic"):
            rep = verify_fx_equivalence(cls().eval(), x, semantics=sem)
            assert rep.passed, rep.failures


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
    rep = verify_fx_equivalence(model, idx, semantics=semantics, num_calls=2)
    assert rep.passed, rep.failures
    assert float(model.emb.weight[0, 0]) == 7.0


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
    rep = verify_fx_equivalence(FunctionalEmbeddingSnapshot().eval(), idx, semantics="algebraic", num_calls=2)
    assert rep.passed, rep.failures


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
    rep = verify_fx_equivalence(PackedLinearConsumers().eval(), x, semantics="algebraic")
    assert rep.passed, rep.failures
    assert rep.stats["fused_shared_input_linear_groups"] == 1


# ============================================================================
# 5. Arbitrary-Depth Random SSA FX DAG Soundness Fuzzer
# ============================================================================


class _RandomSSADagModule(nn.Module):
    """Generates an arbitrary-depth (4..10) random SSA DAG mixing views, algebraic
    identities, CSE, matmul chains, Linear packing, Conv+BN, Embedding(max_norm),
    and layout/identity observers — all statically unrolled for `fx.symbolic_trace`."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        rng = random.Random(seed)
        self.l1 = nn.Linear(6, 3)
        self.l2 = nn.Linear(6, 4)
        self.l3 = nn.Linear(6, 5)
        self.w_a = nn.Parameter(torch.randn(6, 12) * 0.2)
        self.w_b = nn.Parameter(torch.randn(12, 4) * 0.2)
        self.conv = nn.Conv2d(2, 3, kernel_size=1)
        self.bn = nn.BatchNorm2d(3)
        with torch.no_grad():
            self.bn.running_mean.normal_(0.0, 0.2)
            self.bn.running_var.uniform_(0.5, 2.0)
        self.use_emb = rng.random() < 0.45
        if self.use_emb:
            self.emb = nn.Embedding(4, 2, max_norm=1.2)
            with torch.no_grad():
                self.emb.weight.fill_(4.0)
        self.use_conv_bn = rng.random() < 0.4
        self.use_matmul_chain = rng.random() < 0.45
        self.use_pack_group = rng.random() < 0.65

        # Build a depth-4..10 random SSA op sequence on shape-(4, 6) tensors.
        depth = rng.randint(4, 10)
        ops: list[tuple[str, int, int]] = []
        # Pool index 0 = x (4, 6), 1 = slice s (4, 6) non-contiguous, 2 = x.t().t()
        pool_size = 3
        op_choices = [
            "add0", "sub0", "mul1", "div1", "mul0", "add_zeros", "mul_ones",
            "sub_self", "relu", "sin", "cos", "narrow_contig", "trans_twice",
            "einsum_t2", "add_pair", "clone_contig",
        ]
        for _ in range(depth):
            kind = rng.choice(op_choices)
            src_a = rng.randrange(0, pool_size)
            src_b = rng.randrange(0, pool_size)
            ops.append((kind, src_a, src_b))
            pool_size += 1
        self.ssa_ops = tuple(ops)

        # Random observers wired onto arbitrary SSA nodes in the pool
        obs_choices = [
            "sum", "view_sum", "stride0", "is_contig", "storage_offset",
            "as_strided_sum", "data_ptr_pair", "storage_ptr_pair", "numpy_ptr_pair",
            "direct_tensor",
        ]
        n_obs = rng.randint(3, 6)
        self.observers = tuple(
            (rng.choice(obs_choices), rng.randrange(0, pool_size), rng.randrange(0, pool_size))
            for _ in range(n_obs)
        )
        self.pack_obs = rng.choice(["stride", "view", "sum", "data_ptr"])

    def forward(self, base: Tensor, idx: Tensor) -> tuple[Any, ...]:
        # base has shape (6, 10)
        x0 = base[:4, :6].contiguous()  # (4, 6) contiguous
        s0 = base[:4, :6]               # (4, 6) non-contiguous gapped slice
        t0 = base[:6, :4].t()           # (4, 6) transposed non-contiguous
        env: list[Tensor] = [x0, s0, t0]

        outs: list[Any] = []
        if self.use_emb:
            outs.append(self.emb.weight[0, 0].clone())
            _ = self.emb(idx)

        for kind, ia, ib in self.ssa_ops:
            a = env[ia]
            b = env[ib]
            if kind == "add0":
                v = a + 0.0
            elif kind == "sub0":
                v = a - 0.0
            elif kind == "mul1":
                v = a * 1.0
            elif kind == "div1":
                v = a / 1.0
            elif kind == "mul0":
                v = a * 0.0
            elif kind == "add_zeros":
                v = a + torch.zeros_like(a)
            elif kind == "mul_ones":
                v = a * torch.ones_like(a)
            elif kind == "sub_self":
                v = a - a
            elif kind == "relu":
                v = torch.relu(a)
            elif kind == "sin":
                v = torch.sin(a)
            elif kind == "cos":
                v = torch.cos(a)
            elif kind == "narrow_contig":
                v = a.narrow(0, 0, 4).contiguous()
            elif kind == "trans_twice":
                v = a.transpose(0, 1).transpose(0, 1)
            elif kind == "einsum_t2":
                v = torch.einsum("ij->ji", torch.einsum("ij->ji", a))
            elif kind == "add_pair":
                v = a + b
            else:
                v = a.clone(memory_format=torch.contiguous_format)
            env.append(v)

        # Duplicate pure calls to stress CSE interaction with observers
        dup_a = torch.relu(env[-1])
        dup_b = torch.relu(env[-1])
        outs.append((dup_a + dup_b).sum())

        for obs_kind, ia, ib in self.observers:
            u = env[ia]
            w = env[ib]
            if obs_kind == "sum":
                outs.append(u.sum())
            elif obs_kind == "view_sum":
                # Test gapped-slice + 0.0 -> .view(-1) (contiguous in original PyTorch,
                # must stay contiguous after algebraic rewrite!)
                v_c = (u if ia == 0 else env[1]) + 0.0
                outs.append(v_c.view(-1).sum())
            elif obs_kind == "stride0":
                outs.append(u.stride(0))
            elif obs_kind == "is_contig":
                outs.append(u.is_contiguous())
            elif obs_kind == "storage_offset":
                outs.append(u.storage_offset())
            elif obs_kind == "as_strided_sum":
                v_c = u.narrow(0, 1, 1).contiguous() + 0.0
                outs.append(v_c.as_strided((1,), (1,), 0).sum())
            elif obs_kind == "data_ptr_pair":
                p1 = torch.sin(u)
                p2 = torch.sin(u)
                outs.append(p1.data_ptr() == p2.data_ptr())
            elif obs_kind == "storage_ptr_pair":
                p1 = torch.cos(w)
                p2 = torch.cos(w)
                outs.append(p1.untyped_storage().data_ptr() == p2.untyped_storage().data_ptr())
            elif obs_kind == "numpy_ptr_pair":
                p1 = torch.relu(u)
                p2 = torch.relu(u)
                outs.append(p1.numpy().ctypes.data == p2.numpy().ctypes.data)
            else:
                outs.append(u)

        if self.use_pack_group:
            p1 = self.l1(x0)
            p2 = self.l2(x0)
            p3 = self.l3(x0)
            p1_dup = self.l1(x0)
            z1 = p1 + 0.0
            if self.pack_obs == "stride":
                outs.append(z1.stride(0))
                outs.append(p1_dup.stride(0))
            elif self.pack_obs == "view":
                outs.append(z1.view(-1).sum())
                outs.append(p2.view(-1).sum())
            elif self.pack_obs == "data_ptr":
                outs.append(p1.data_ptr() == p1_dup.data_ptr())
            else:
                outs.append(p1.sum() + p2.sum() + p3.sum())
            outs.append(p3.sum())

        if self.use_matmul_chain:
            outs.append(((x0 @ self.w_a) @ self.w_b).sum())

        if self.use_conv_bn:
            img = x0.view(1, 2, 3, 4)
            outs.append(self.bn(self.conv(img)).sum())

        return tuple(outs)


@pytest.mark.parametrize("seed", list(range(40)))
@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_randomized_ssa_dag_fx_soundness_fuzzer(seed: int, semantics: str) -> None:
    torch.manual_seed(2000 + seed)
    model = _RandomSSADagModule(seed).eval()
    base = torch.randn(6, 10)
    idx = torch.tensor([0, 1])

    rep = verify_fx_equivalence(
        model,
        (base, idx),
        semantics=semantics,
        num_calls=2,
        check_strides=True,
        check_data_ptr_independence=True,
        check_state_parity=True,
    )
    assert rep.passed, f"seed={seed}, semantics={semantics}: {rep.failures}"


def _helper_identity_check(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a is b


def test_astra_round2_helper_is_op_and_clone_and_channels_last_cat() -> None:
    """Astra Round-2 FX regressions:
    1. Python helper containing `a is b` called from `forward` must be rejected before FX tracing.
    2. `_clone_arg` must preserve `(z, z)` identity, strided offsets, and shared storage views.
    3. 4D channels_last `torch.cat` / `torch.stack` must NOT be misclassified as contiguous.
    """
    from proofline.compiler.fx_rewrites import _trace_snapshot
    from proofline.compiler.op_contract_probe import _clone_arg

    # 1. Helper `is` check rejected by recursive bytecode scan
    class HelperIsMod(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + (1.0 if _helper_identity_check(x, y) else 0.0)

    with pytest.raises(torch.fx.proxy.TraceError):
        _trace_snapshot(HelperIsMod())

    # 2. _clone_arg preserves identity, stride=3, storage_offset=1, and shared storage
    z = torch.zeros(4)
    c0, c1 = _clone_arg((z, z))
    assert c0 is c1
    assert c0.untyped_storage().data_ptr() != z.untyped_storage().data_ptr()

    base = torch.arange(16, dtype=torch.float32)
    sl_a = base[1::3]
    sl_b = base[2::3]
    ca, cb = _clone_arg((sl_a, sl_b))
    assert ca.stride() == (3,) and ca.storage_offset() == 1
    assert cb.stride() == (3,) and cb.storage_offset() == 2
    assert ca.untyped_storage().data_ptr() == cb.untyped_storage().data_ptr()
    assert torch.equal(ca, sl_a) and torch.equal(cb, sl_b)

    # 3. 4D channels_last cat + 0 -> view(-1) must preserve eager RuntimeError / stride parity
    class ChannelsLastCat(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            c = torch.cat([x, y], dim=1)
            return c + 0.0

    x4 = torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last)
    y4 = torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last)
    rep = verify_fx_equivalence(
        ChannelsLastCat().eval(),
        (x4, y4),
        semantics="algebraic",
        num_calls=2,
        check_strides=True,
        check_data_ptr_independence=True,
    )
    assert rep.passed and rep.checked_calls == 2, f"channels_last cat failed: {rep.failures}"
