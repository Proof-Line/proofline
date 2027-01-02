"""The recurrence heuristic needs a faithful program before inspecting its DAG."""

import pytest
import torch
from torch import nn

from proofline import detect_recurrence_semiring_in_module as detect


class _Series(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        y = x
        for _ in range(3):
            y = y * 2 + 1
            if self.mode == "visible" or (self.mode == "hidden" and torch.is_tensor(x)):
                y = torch.tanh(y)
        return y


def test_proxy_folding_must_not_turn_a_nonlinear_update_into_an_affine_scan():
    hidden = _Series("hidden")
    x = torch.zeros(1, 2)
    assert torch.equal(hidden(x), _Series("visible")(x))
    assert not torch.equal(hidden(x), torch.fx.symbolic_trace(hidden)(x))
    with pytest.raises(ValueError, match="Eager-to-FX capture refuted"):
        detect(hidden, x, "h100", emit_scaffold=True)


def test_zero_fixed_point_does_not_hide_a_missing_nonlinear_operator():
    class FixedPoint(nn.Module):
        def forward(self, x):
            for _ in range(4):
                x = x * 2
                if torch.is_tensor(x):
                    x = x.tanh()
            return x

    x = torch.zeros(1, 2)
    assert torch.equal(FixedPoint()(x), torch.fx.symbolic_trace(FixedPoint())(x))
    with pytest.raises(ValueError, match="Eager-to-FX capture unknown"):
        detect(FixedPoint(), x)


def test_the_capture_sample_is_distinct_from_the_scan_cost_model():
    x = torch.zeros(1, 2, dtype=torch.float64)
    for mode in ("affine", "visible"):
        report = detect(_Series(mode), x, "h100", dtype="bf16")
        assert report["associative"] is (mode == "affine")
        assert report["spine_length"] == (6 if mode == "affine" else 9)
        sample = report["capture"]
        assert sample["kind"] == "sampled" and sample["checked_calls"] == 2
        assert sample["input_dtypes"] == ["torch.float64"]
        assert report["dtype"] == "bf16" and not report["deployment_authorized"]


def test_recurrence_refuses_unsupported_inputs_before_materializing_storage():
    base = torch.ones(2, 4)
    lazy = torch._lazy_clone(base)
    with pytest.raises(ValueError, match="materialized storage"):
        detect(_Series("affine"), lazy)
    assert torch._C._is_cow_tensor(lazy) and torch._C._is_cow_tensor(base)
    assert base._version == lazy._version == 0
