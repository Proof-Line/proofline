"""The host protocols must not forget caller-visible tensor behavior."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad

import proofline as pl


def _check(api, ref, cand, x, *, target=None):
    options = {"backend": "cpu", "dtype": "fp32", "target": target}
    if api == "paired":
        report = pl.benchmark_pair(
            ref, cand, x, warmup=1, iters=3, flush_l2=False, **options
        )
        return report["parity_passed"]
    return pl.locate_operator_error(ref, cand, x, **options)["passed"]


class _Unreachable(nn.Module):
    def forward(self, x):
        raise AssertionError("an unsupported sample reached the model")


@pytest.mark.parametrize("api", ["paired", "locator"])
def test_refuse_unrepresentable_input_or_base_before_execution(api):
    m = _Unreachable()

    def reject(x):
        with pytest.raises(ValueError, match="snapshot"):
            _check(api, m, m, x)

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(torch.ones(4), torch.ones(4))
        reject(dual)
        with torch.inference_mode():
            reject(dual)
        assert forward_ad.unpack_dual(dual).tangent.eq(1).all()

    with torch.inference_mode():
        x = torch.ones(4)
    reject(x)
    reject(torch.ones(4).share_memory_())
    x = torch.ones(4)
    x.untyped_storage().marker = "not cloned"
    reject(x[1:])
    assert x.untyped_storage().marker == "not cloned"
    for method in ("register_hook", "register_post_accumulate_grad_hook"):
        x = torch.ones(4, requires_grad=True)
        getattr(x, method)(lambda _: None)
        reject(x)
        with torch.no_grad():
            reject(x[1:])
        assert x._version == 0 and x.grad is None


@pytest.mark.parametrize("api", ["paired", "locator"])
@pytest.mark.parametrize("target", [None, "h100"])
@pytest.mark.parametrize("as_buffer", [False, True])
def test_cow_is_not_materialized_even_to_predict_or_check_overlap(
    api, target, as_buffer
):
    if not hasattr(torch, "_lazy_clone") or not hasattr(torch._C, "_is_cow_tensor"):
        pytest.skip("This Torch cannot construct and inspect COW tensors")
    m = _Unreachable()
    owner = torch.ones(4)
    lazy = torch._lazy_clone(owner)
    if as_buffer:
        m.register_buffer("data", lazy)
    with pytest.raises(ValueError, match="snapshot"):
        _check(
            api, m, nn.Identity(), torch.ones(4) if as_buffer else lazy, target=target
        )
    assert torch._C._is_cow_tensor(lazy) and torch._C._is_cow_tensor(owner)
    assert owner._version == lazy._version == 0


@pytest.mark.parametrize("api", ["paired", "locator"])
def test_plain_parameter_and_lazy_complex_inputs_still_work(api):
    assert _check(api, nn.Identity(), nn.Identity(), nn.Parameter(torch.ones(4)))
    x = torch.tensor([2 + 3j, 4 + 5j])
    assert _check(api, nn.Identity(), nn.Identity(), x.conj()[1:])
