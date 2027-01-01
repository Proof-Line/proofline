"""Differential checks start from the supplied bindings, not normalized tensors."""

from __future__ import annotations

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
