"""Differential checks start from the supplied bindings, not normalized tensors."""

from __future__ import annotations

import random

import pytest
import torch
from torch import nn

import proofline as pl


def test_numeric_summary_combines_distinct_outputs_and_consecutive_calls():
    class Pair(nn.Module):
        def __init__(self, delta):
            super().__init__()
            self.delta = delta

        def forward(self, x):
            x.add_(1)
            return {"coarse": 1000 + self.delta * x, "tiny": (x - 1 + self.delta,)}

    result = pl.verify_model_equivalence(Pair(0), Pair(1), torch.zeros(2), atol=2, rtol=0)
    assert result.complete_sample and result.checked_calls == 2
    assert result.max_fwd_abs_diff == 2
    assert result.max_fwd_rel_diff == pytest.approx(1e8)
    # Sum squared errors (1+1, then 4+1) over the entire reference window.
    assert result.rms_fwd_rel_err == pytest.approx((7 / 2_000_001) ** 0.5)
    assert not pl.verify_model_equivalence(
        nn.Identity(), nn.Identity(), torch.tensor([float("nan")])
    ).complete_sample


def test_floating_tolerances_never_excuse_different_integer_results():
    class Offset(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, x):
            return x + self.n

    x = torch.tensor([2**60])
    report = pl.verify_model_equivalence(Offset(0), Offset(1), x)
    assert not report.passed and report.verdict == "VALUE_DRIFT"
    assert report.max_fwd_abs_diff == 1
    assert report.max_fwd_rel_diff == pytest.approx(2**-60, abs=0)
    assert report.rms_fwd_rel_err == pytest.approx(2**-60, abs=0)


def test_rms_counts_equal_leaves_and_not_just_leaf_relative_errors():
    class Report(nn.Module):
        def __init__(self, delta):
            super().__init__()
            self.delta = delta

        def forward(self, x):
            return x, 3.0 + self.delta

    result = pl.verify_model_equivalence(Report(0), Report(1), torch.tensor([4]))
    assert not result.passed
    assert result.to_agent_dict()["rms_fwd_rel_err"] == pytest.approx(0.2)


class _Tied(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.register_buffer("data", data)

    def forward(self, x, y):
        return x + (x is y) + (x._base is self.data) + self.data._version


def test_call_snapshot_preserves_bindings_across_inputs_and_state():
    class Expected(nn.Module):
        def forward(self, x, y):
            return x + 5

    owner = torch.arange(12.0).add_(0).add_(0).add_(0)
    value = owner[2::2]
    ref = _Tied(owner)
    assert torch.equal(ref(value, value), Expected()(value, value))
    assert pl.verify_model_equivalence(ref, Expected(), (value, value)).passed
    assert not pl.verify_model_equivalence(ref, Expected(), (value, value[:])).passed


def test_sample_revision_binds_contents_aliases_versions_and_random_streams():
    from proofline.experiments.measurement.oracle import snapshot_call, tensor_sample_revision
    from proofline.experiments.measurement.runtime import preserve_rng

    owner = torch.arange(8.0)
    x = owner[1:]
    model = _Tied(owner)
    sample = tensor_sample_revision(model, (x, x))
    assert tensor_sample_revision(*snapshot_call(model, (x, x))) == sample
    assert tensor_sample_revision(model, (x, x[:])) != sample
    assert tensor_sample_revision(_Tied(owner.clone()), (x, x)) != sample
    assert tensor_sample_revision(model, (x.double(), x.double())) != sample
    assert owner._version == 0 and owner.untyped_storage().resizable()
    with preserve_rng():
        torch.rand(1)
        assert tensor_sample_revision(model, (x, x)) != sample
    assert tensor_sample_revision(model, (x, x)) == sample
    owner.add_(0)
    assert tensor_sample_revision(model, (x, x)) != sample

    # Same visible values, layout and version, different hidden bytes.
    other = torch.tensor([-1.0, *range(1, 8)])
    a, b = torch.arange(8.0)[1:], other[1:]
    assert torch.equal(a, b) and a._version == b._version
    assert tensor_sample_revision(None, (a,)) != tensor_sample_revision(None, (b,))


def test_sample_revision_validates_all_backings_before_reading_any_address():
    from proofline.experiments.measurement.oracle import tensor_sample_revision

    if not hasattr(torch, "_lazy_clone") or not hasattr(torch._C, "_is_cow_tensor"):
        pytest.skip("COW unavailable")
    owner = torch.arange(4.0)
    data = torch._lazy_clone(owner)
    with pytest.raises(ValueError, match="materialized storage"):
        tensor_sample_revision(_Tied(data), (owner,))
    assert torch._C._is_cow_tensor(owner) and torch._C._is_cow_tensor(data)


def test_cpu_projection_casts_an_entire_call_graph_together():
    from proofline.experiments.measurement.oracle import project_cpu_fp32

    owner = torch.arange(12, dtype=torch.float64).add_(0)
    x = owner[2::2]
    model = _Tied(owner)
    private, (a, b) = project_cpu_fp32(model, (x, x))
    assert a is b and a._base is private.data
    assert a.dtype == torch.float32 and a.storage_offset() == x.storage_offset()
    assert a.stride() == x.stride() and a._version == x._version
    private.data.add_(1)
    assert torch.equal(a, x.float() + 1)
    assert private.data._version == a._version == x._version + 1
    assert owner.dtype == torch.float64 and model.data is owner
    raw = torch.ones(4, dtype=torch.float64)
    with pytest.raises(ValueError, match="cast|mixed-dtype|shared|sharing"):
        project_cpu_fp32(nn.Identity(), (raw, raw.view(torch.int64)))


def test_a_call_sequence_reuses_each_sides_private_input():
    class Update(nn.Module):
        def forward(self, x):
            x.add_(1)
            return x + 1

    class OnlyCorrectOnce(nn.Module):
        def forward(self, x):
            x.add_(1)
            return 2 * x

    x = torch.zeros(2)
    assert pl.verify_model_equivalence(Update(), Update(), x, num_calls=3).passed
    mismatch = pl.verify_model_equivalence(Update(), OnlyCorrectOnce(), x, num_calls=3)
    assert not mismatch.passed and mismatch.failures[0].call_index == 1
    assert x.eq(0).all() and x._version == 0


@pytest.mark.parametrize("api", ["fx", "model"])
@pytest.mark.parametrize("source", ["argument", "buffer"])
def test_oracles_check_sources_before_stress_generation_or_tracing(api, source):
    if not hasattr(torch, "_lazy_clone") or not hasattr(torch._C, "_is_cow_tensor"):
        pytest.skip("This Torch cannot construct and inspect COW tensors")
    m = nn.Identity()
    owner = torch.ones(4)
    lazy = torch._lazy_clone(owner)
    x = lazy
    if source == "buffer":
        m.register_buffer("state", lazy)
        x = torch.zeros(4)
    with pytest.raises(ValueError, match="snapshot"):
        if api == "fx":
            pl.verify_fx_equivalence(m, x, stress_layouts=True)
        else:
            pl.verify_model_equivalence(m, nn.Identity(), x, stress_layouts=True)
    assert torch._C._is_cow_tensor(owner) and torch._C._is_cow_tensor(lazy)
    assert owner._version == lazy._version == 0


@pytest.mark.parametrize("stream", ["python", "numpy", "torch"])
@pytest.mark.parametrize("raises", [True, False])
def test_random_state_is_observable_even_without_a_returned_value(stream, raises):
    np = pytest.importorskip("numpy")
    draw = {
        "python": random.random,
        "numpy": np.random.random,
        "torch": lambda: torch.rand(1),
    }[stream]

    class Draw(nn.Module):
        def __init__(self, consume):
            super().__init__()
            self.consume = consume

        def forward(self, x):
            if self.consume:
                draw()
            if raises:
                raise ValueError("same error")
            return x + 0

    x = torch.ones(2)
    py, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    expected = draw()
    random.setstate(py)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    options = dict(num_calls=3, allow_all_exceptions=True)
    assert pl.verify_model_equivalence(Draw(True), Draw(True), x, **options).passed
    r = pl.verify_model_equivalence(Draw(True), Draw(False), x, **options)
    assert not r.passed and r.verdict == "STATE_DRIFT"
    assert r.failures[0].check == "rng_state"
    assert draw() == expected


def test_backward_random_effects_are_paired_separately():
    class RandomGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2

        @staticmethod
        def backward(ctx, grad):
            torch.rand(1)
            return 2 * grad

    class Double(nn.Module):
        def forward(self, x):
            return x * 2

    class RandomDouble(nn.Module):
        def forward(self, x):
            return RandomGradient.apply(x)

    x = torch.ones(2)
    before = torch.get_rng_state()
    good = pl.verify_model_equivalence(
        RandomDouble(), RandomDouble(), x, check_backward=True
    )
    assert good.passed
    bad = pl.verify_model_equivalence(RandomDouble(), Double(), x, check_backward=True)
    assert not bad.passed and bad.failures[0].check == "rng_state"
    assert torch.equal(before, torch.get_rng_state())
