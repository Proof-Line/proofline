"""Runtime predicates embedded in Forge launchers; no compiler imports at runtime."""

import os

import torch

from proofline.compiler.lowering.launcher import _pl_dense_strides
from proofline.compiler.specialization._dispatch import _pl_execution_mode


def _pl_dense_operand(value, shape):
    # Do not read a data pointer (even indirectly by launching a kernel)
    # for an operand with an unresolved lazy operation or backing store.
    is_cow = getattr(torch._C, "_is_cow_tensor", None)
    if (
        value.layout != torch.strided
        or value.is_nested
        or value.is_conj()
        or value.is_neg()
        or is_cow is None
        or is_cow(value)
        or torch._is_functional_tensor(value)
        or (torch.is_grad_enabled() and value.requires_grad)
        or any(name is not None for name in getattr(value, "names", ()))
        or tuple(value.shape) != shape
    ):
        return False
    return _pl_dense_strides(shape, value.stride())


def _pl_launchable(shapes, dtypes, vendor, *values):
    """Test the actual read-only arguments before reshape, allocation or launch."""
    if (
        _pl_execution_mode()
        or torch._C._are_functorch_transforms_active()
        or not values
        or len(values) != len(shapes)
        or any(
            type(x) is not torch.Tensor and type(x) is not torch.nn.Parameter
            for x in values
        )
    ):
        return False
    first = values[0]
    if os.environ.get("TRITON_INTERPRET") == "1":
        if first.device.type != "cpu":
            return False
    elif (
        not first.is_cuda
        or first.device.index != torch.cuda.current_device()
        or vendor != ("amd" if torch.version.hip else "nvidia")
    ):
        return False
    return str(first.dtype) in dtypes and all(
        value.device == first.device
        and value.dtype == first.dtype
        and _pl_dense_operand(value, shape)
        for value, shape in zip(values, shapes, strict=True)
    )
