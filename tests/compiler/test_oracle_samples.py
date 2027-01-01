"""Differential checks start from the supplied bindings, not normalized tensors."""

from __future__ import annotations

import random

import pytest
import torch
from torch import nn

import proofline as pl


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
