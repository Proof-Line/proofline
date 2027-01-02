"""The host protocols must not forget caller-visible tensor behavior."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad

import proofline as pl


def _check(api, ref, cand, x, *, target=None):
    if api == "oracle":
        return pl.verify_model_equivalence(ref, cand, x).passed
    options = {"backend": "cpu", "dtype": "fp32", "target": target}
    if api == "paired":
        report = pl.benchmark_pair(
            ref, cand, x, warmup=1, iters=3, flush_l2=False, **options
        )
        return report["parity_passed"]
    return pl.locate_operator_error(ref, cand, x, **options)["passed"]


class _InspectAllocation(nn.Module):
    def forward(self, x):
        return (
            x + (x.data_ptr() % 16 != 0) + x.untyped_storage().resizable() + x._version
        )


class _Add(nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.delta = delta

    def forward(self, x):
        return x + self.delta


@pytest.mark.parametrize("api", ["paired", "locator", "oracle"])
@pytest.mark.parametrize("offset", [0, 4])
@pytest.mark.parametrize("writes", [0, 3])
def test_a_real_external_allocation_does_not_turn_into_a_fresh_torch_owner(
    api, offset, writes
):
    x = torch.frombuffer(bytearray(32 + offset), dtype=torch.float32, offset=offset)
    for _ in range(writes):
        x.add_(1)
    assert x.data_ptr() % 16 == offset
    expected = writes + int(offset != 0)
    assert torch.equal(_InspectAllocation()(x), _Add(expected)(x))
    assert _check(api, _InspectAllocation(), _Add(expected), x)
    assert not _check(api, _InspectAllocation(), _Add(expected + 1), x)
    assert not x.untyped_storage().resizable()
    assert x._version == writes and x.eq(writes).all()


class _ReadBuffer(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer("value", value)

    def forward(self, x):
        v = self.value
        return (
            x
            + v
            + (v.data_ptr() % 16 != 0)
            + v.untyped_storage().resizable()
            + v._version
        )


@pytest.mark.parametrize("api", ["paired", "locator", "oracle"])
def test_isolation_keeps_buffer_allocation_and_version_before_the_first_call(api):
    values = torch.frombuffer(bytearray(36), dtype=torch.float32, offset=4)
    values.fill_(2).add_(1)
    model = _ReadBuffer(values)
    x = torch.zeros(8)
    assert model(x).eq(6).all()
    assert _check(api, model, _Add(6), x)
    assert not _check(api, model, _Add(5), x)
    assert model.value is values and values._version == 2
    assert values.eq(3).all() and not values.untyped_storage().resizable()


def test_storage_copy_preserves_full_non_dense_owner_and_hidden_views():
    from proofline.experiments.measurement.inputs import _clone_graph

    raw = torch.frombuffer(bytearray(68), dtype=torch.float32, offset=4)
    raw.copy_(torch.arange(16.0))
    owner = raw.as_strided((2, 4), (1, 3), 2).detach()
    view = owner[:, 1::2]
    left, right, root = _clone_graph((view, view, owner))
    assert left is right and left._base is root and root._base is None
    assert left.stride() == (1, 6) and left.storage_offset() == 5
    assert root.stride() == (1, 3) and root.storage_offset() == 2
    assert root.data_ptr() % 64 == owner.data_ptr() % 64
    assert torch.equal(root.as_strided((16,), (1,), 0), raw)
    assert not root.untyped_storage().resizable()
    left.add_(1)
    assert left._version == root._version == 2 and raw._version == 1
    assert torch.equal(raw, torch.arange(16.0))


@pytest.mark.parametrize("numpy_first", [True, False])
def test_numpy_and_tensor_outputs_share_the_original_displacement(numpy_first):
    import numpy as np

    from proofline.experiments.error_locator import _to_cpu_detached_tree

    data = np.arange(1, 9, dtype=np.float32)
    x = torch.from_numpy(data)
    pair = (data, x) if numpy_first else (x, data)
    outputs = _to_cpu_detached_tree(pair)
    array, tensor = outputs if numpy_first else outputs[::-1]
    assert tensor.data_ptr() % 64 == x.data_ptr() % 64
    assert not tensor.untyped_storage().resizable()
    tensor[0] = 32
    assert array[0] == 32 and data[0] == 1


class _Unreachable(nn.Module):
    def forward(self, x):
        raise AssertionError("an unsupported sample reached the model")


@pytest.mark.parametrize("api", ["paired", "locator", "oracle"])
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


@pytest.mark.parametrize(
    "api,target",
    [
        ("paired", None),
        ("locator", None),
        ("paired", "h100"),
        ("locator", "h100"),
        ("oracle", None),
    ],
)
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


@pytest.mark.parametrize("api", ["paired", "locator", "oracle"])
def test_plain_parameter_and_lazy_complex_inputs_still_work(api):
    assert _check(api, nn.Identity(), nn.Identity(), nn.Parameter(torch.ones(4)))
    x = torch.tensor([2 + 3j, 4 + 5j])
    assert _check(api, nn.Identity(), nn.Identity(), x.conj()[1:])
