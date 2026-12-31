"""Tensor snapshot prerequisites and the narrower portable worker ABI.

Bundled as source in standalone trials; only Torch and stdlib are available.
"""

import torch


class _UnsupportedSample(ValueError):
    pass


def require_snapshot_tensor(tensor):
    """Check the dispatch and backing contract before reading any pointer.

    Conjugate and negative views are reconstructible in the host protocols.
    Other nonstandard dispatch (including inference and transform wrappers)
    is not. Reading a pointer can itself materialize copy-on-write data.
    """
    if type(tensor) is not torch.Tensor and type(tensor) is not torch.nn.Parameter:
        raise _UnsupportedSample("Cannot snapshot a custom tensor")
    if (
        tensor.device.type not in ("cpu", "cuda", "mps", "meta")
        or tensor.layout != torch.strided
        or tensor.is_quantized
    ):
        raise _UnsupportedSample("Cannot snapshot this tensor layout or device")
    keys = torch._C._dispatch_keys
    plain = torch.empty(0, device=tensor.device, dtype=tensor.dtype)
    if tensor.is_conj():
        plain = plain.conj()
    if tensor.is_neg():
        plain = torch._neg_view(plain)
    if keys(tensor).raw_repr() != keys(plain).raw_repr() or torch.is_inference(tensor):
        raise _UnsupportedSample("Cannot snapshot nonstandard tensor dispatch")
    is_cow = getattr(torch._C, "_is_cow_tensor", None)
    if is_cow is None or is_cow(tensor):
        raise _UnsupportedSample("Cannot establish materialized storage for snapshot")
    if (
        not tensor.is_leaf
        or any(name is not None for name in getattr(tensor, "names", ()))
        or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
        or tensor._backward_hooks is not None
        or getattr(tensor, "_post_accumulate_grad_hooks", None) is not None
    ):
        raise _UnsupportedSample(
            "Cannot snapshot tensor names, AD history, tangents or hooks"
        )
    storage = tensor.untyped_storage()
    if vars(storage) or (tensor.device.type == "cpu" and storage.is_shared()):
        raise _UnsupportedSample("Cannot snapshot shared or customized storage")


def require_snapshot_source(tensor):
    """A hidden owner is visible to the program via a view's _base."""
    require_snapshot_tensor(tensor)
    if tensor._base is not None:
        require_snapshot_tensor(tensor._base)


def _ordinary_tensor(tensor):
    if type(tensor) is not torch.Tensor:
        raise _UnsupportedSample("Expected plain tensor arguments")
    if tensor.device.type not in ("cpu", "cuda"):
        raise _UnsupportedSample("Expected CPU or CUDA data")
    require_snapshot_tensor(tensor)
    if (
        tensor.is_conj()
        or tensor.is_neg()
        or tensor.requires_grad
        or tensor.grad is not None
        or vars(tensor)
    ):
        raise _UnsupportedSample(
            "Expected data without lazy flags, gradients or Python state"
        )


def _owner(tensor):
    _ordinary_tensor(tensor)
    root = tensor if tensor._base is None else tensor._base
    if root is not tensor:
        _ordinary_tensor(root)
    storage = root.untyped_storage()
    if (
        root.dtype != tensor.dtype
        or not root.is_contiguous()
        or root.storage_offset() != 0
        or not root.numel()
        or root._version not in (0, 1)
        or storage.nbytes() != root.numel() * root.element_size()
        or storage is not tensor.untyped_storage()
    ):
        raise _UnsupportedSample("Expected a private dense owner and its strided views")
    return root


def _copy_owner(root):
    storage = root.untyped_storage()
    if storage.resizable():
        copy = root.clone()
    elif root.device.type == "cpu":
        # frombuffer owners have a non-resizable backing. Keep the exact
        # byte displacement within a cache line, including at offset zero.
        buffer = bytearray(storage.nbytes() + 64)
        raw = torch.frombuffer(buffer, dtype=torch.uint8)
        offset = (storage.data_ptr() - raw.data_ptr()) % 64
        raw.narrow(0, offset, storage.nbytes()).copy_(root.view(-1).view(torch.uint8))
        copy = torch.frombuffer(
            buffer, dtype=root.dtype, count=root.numel(), offset=offset
        )
        copy = copy.view(root.shape).detach()
    else:
        raise _UnsupportedSample("Unsupported device allocation")
    if copy._version == 0 and root._version == 1:
        torch.autograd.graph.increment_version(copy)
    if (
        copy._version != root._version
        or copy.stride() != root.stride()
        or copy.is_pinned() != root.is_pinned()
        or copy.data_ptr() % 64 != root.data_ptr() % 64
    ):
        raise _UnsupportedSample(
            "The sampled allocation does not match the operand ABI"
        )
    return copy


def _ordinary_dispatch():
    if (
        torch._C._len_torch_dispatch_stack()
        or torch._C._is_torch_function_mode_enabled()
        or torch._C._are_functorch_transforms_active()
    ):
        raise _UnsupportedSample("Expected ordinary Torch dispatch")


def _sample_inputs(inputs):
    """Materialize a private value sample preserving repeated owners and views."""
    _ordinary_dispatch()
    if type(inputs) not in (tuple, list) or not inputs:
        raise _UnsupportedSample("Expected a nonempty flat sequence of tensors")
    owners = [_owner(tensor) for tensor in inputs]
    if any(root.device != owners[0].device for root in owners):
        raise _UnsupportedSample("Expected a single device")
    roots = {id(root): root for root in owners}
    ranges = sorted(
        (root.data_ptr(), root.data_ptr() + root.untyped_storage().nbytes())
        for root in roots.values()
    )
    if any(right[0] < left[1] for left, right in zip(ranges, ranges[1:])):
        raise _UnsupportedSample("Distinct owners have overlapping memory")
    copies = {key: _copy_owner(root) for key, root in roots.items()}
    for tensor, root in zip(inputs, owners):
        if id(tensor) not in copies:
            copies[id(tensor)] = copies[id(root)].as_strided(
                tensor.shape, tensor.stride(), tensor.storage_offset()
            )
    return tuple(copies[id(tensor)] for tensor in inputs)
