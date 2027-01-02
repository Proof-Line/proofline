"""Run against emitted files only, in a fresh Torch/Triton interpreter process."""

import torch

import mm
import pw
import row
from pw_kernel import launch_k0_fused_pointwise_dag as pointwise
from row_kernel import launch_k0_fused_rowwise_reduction as softmax
from mm_kernel import launch_k0_fused_gemm_epilogue as product


def check(ref, module, launch, *args):
    expected = ref(*args)
    actual = module.run_fused_module({}, *args)
    torch.testing.assert_close(actual, expected, check_stride=True, rtol=0, atol=0)
    assert actual.requires_grad == expected.requires_grad
    try:
        launch(*args)
    except ValueError as error:
        assert "launch domain" in str(error)
    else:
        raise AssertionError("Standalone launch accepted incompatible tensors")


x = torch.ones(2, 4)
y = torch.ones(4)
grid = torch.arange(8.0).reshape(2, 4)


def add(x, y):
    return torch.relu(x + y)


for a, b in [
    (x.double() * 2**30, y.double()),
    (x.long() * 2**60, y.long()),
    (x, y.double()),
    (x, grid),
    (grid.reshape(4, 2).T, y),
    (x.clone().requires_grad_(), y),
    (x, torch._neg_view(y)),
]:
    check(add, pw, pointwise, a, b)
check(lambda a: a.softmax(1), row, softmax, grid.view(2, 2, 2))
a, w = torch.ones(2, 16), torch.ones(16, 4)


def epilogue(a, w, r):
    return a @ w + r


check(epilogue, mm, product, a, w, y)
check(epilogue, mm, product, a, w, x.double())
with torch.autocast("cpu", dtype=torch.bfloat16):
    check(epilogue, mm, product, a, w, x)
with torch.autograd.forward_ad.dual_level():
    dual = torch.autograd.forward_ad.make_dual(x, x)
    check(add, pw, pointwise, dual, y)
    tangent = torch.autograd.forward_ad.unpack_dual(
        pw.run_fused_module({}, dual, y)
    ).tangent
    torch.testing.assert_close(tangent, x)

# Exercise each standalone Triton launcher too. Dense shifted views and
# shared read-only operands need neither disjointness nor a zero offset.
shifted = torch.arange(9.0)[1:].view(2, 4)
torch.testing.assert_close(pointwise(shifted, shifted[0]), add(shifted, shifted[0]))
torch.testing.assert_close(softmax(grid), grid.softmax(1))
torch.testing.assert_close(product(a, w, x), epilogue(a, w, x))
