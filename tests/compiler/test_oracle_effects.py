"""Forward effects remain observable off-slice, on exceptions and on empty views."""

import pytest
import torch
from torch import nn

from proofline import verify_model_equivalence


class _Write(nn.Module):
    def __init__(self, value, raises, buffer):
        super().__init__()
        self.value = value
        self.raises = raises
        if buffer:
            self.register_buffer("slice", torch.zeros(5)[1:])

    def forward(self, x):
        data = getattr(self, "slice", x)
        data._base[0] = self.value
        if self.raises:
            raise RuntimeError("after write")
        return x + 1


@pytest.mark.parametrize("buffer", [True, False])
@pytest.mark.parametrize("raises", [True, False])
def test_matching_version_increments_do_not_hide_different_writes(buffer, raises):
    owner = torch.zeros(5)
    x = owner[1:]
    ref = _Write(1, raises, buffer)
    assert verify_model_equivalence(ref, ref, x, allow_all_exceptions=True).passed
    report = verify_model_equivalence(
        ref, _Write(2, raises, buffer), x, allow_all_exceptions=True
    )
    assert not report.passed and report.verdict == "STATE_DRIFT"
    assert owner.eq(0).all() and owner._version == 0
    if buffer:
        assert ref.slice._base.eq(0).all() and ref.slice._version == 0


def test_dropped_buffer_is_not_permission_to_forget_a_write():
    class Update(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("calls", torch.zeros(1))

        def forward(self, x):
            self.calls.add_(1)
            return x

    ref = Update()
    result = verify_model_equivalence(ref, nn.Identity(), torch.zeros(1))
    assert not result.passed and result.verdict == "STATE_DRIFT"
    assert ref.calls.item() == 0


def test_replacing_a_mutable_operand_with_an_equal_copy_is_observable():
    class Return(nn.Module):
        def forward(self, xs):
            return xs[0] + 1

    class Replace(nn.Module):
        def forward(self, xs):
            xs[0] = xs[0].clone()
            return xs[0] + 1

    x = torch.ones(3)
    arg = [x]
    assert verify_model_equivalence(Replace(), Replace(), (arg,)).passed
    result = verify_model_equivalence(Return(), Replace(), (arg,))
    assert not result.passed and result.verdict == "STATE_DRIFT"
    assert arg[0] is x


@pytest.mark.parametrize("n", [0, 3])
@pytest.mark.parametrize("pair", [True, False])
def test_object_identity_and_empty_storage_are_separate_from_pointer_equality(n, pair):
    class Tied(nn.Module):
        def forward(self, x):
            return (x, x) if pair else x

    class Other(nn.Module):
        def forward(self, x):
            return (x, x.view_as(x)) if pair else x.view_as(x)

    x = torch.zeros(n)
    assert verify_model_equivalence(Other(), Other(), x).passed
    result = verify_model_equivalence(Tied(), Other(), x)
    assert not result.passed and result.verdict == "ALIASING_DRIFT"


def test_storage_offset_matters_even_with_equal_values_and_strides():
    class Slice(nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.offset = offset

        def forward(self, x):
            return x.clone().narrow(0, self.offset, 2)

    result = verify_model_equivalence(Slice(0), Slice(1), torch.ones(4))
    assert not result.passed and result.verdict == "STRIDE_OR_LAYOUT_DRIFT"
