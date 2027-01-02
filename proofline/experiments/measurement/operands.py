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


def external_buffer(size, address):
    """Reserve one external CPU span at its original cache-line offset."""
    if not size:
        raise _UnsupportedSample("Cannot snapshot an empty external allocation")
    buffer = bytearray(size + 64)
    start = torch.frombuffer(buffer, dtype=torch.uint8).data_ptr()
    return buffer, (address - start) % 64


def _external_copy(data, address):
    raw = data.view(torch.uint8)
    buffer, offset = external_buffer(raw.numel(), address)
    torch.frombuffer(buffer, dtype=torch.uint8, count=raw.numel(), offset=offset).copy_(
        raw
    )
    # Create the actual storage only after copying. It starts at version
    # zero and exposes neither the prefix nor the slack in the bytearray.
    return torch.frombuffer(buffer, dtype=data.dtype, count=data.numel(), offset=offset)


def copy_backing(source, device, dtype):
    """Copy a whole allocation once, including bytes outside visible views."""
    storage = source.untyped_storage()
    cast = source.dtype != dtype
    width = source.element_size() if cast else 1
    if storage.nbytes() % width:
        raise _UnsupportedSample("Cannot cast an allocation with a partial element")
    raw = torch.empty(
        0, dtype=source.dtype if cast else torch.uint8, device=source.device
    ).set_(storage, 0, (storage.nbytes() // width,), (1,))
    if source.device.type == device.type == "cpu" and not storage.resizable():
        data = raw.to(dtype=dtype) if cast else raw
        return _external_copy(data, storage.data_ptr())
    return raw.to(device=device, dtype=dtype if cast else raw.dtype, copy=True)


def bind_root(carrier, source, dtype):
    """Rebuild an owner with its own version counter, not a view of a visible base."""
    storage = carrier.untyped_storage()
    layout = source.shape, source.stride(), source.storage_offset()
    version = source._version
    if version == 0:
        # set_ would bump the version even for a pristine input.
        width = torch.empty(0, device=carrier.device, dtype=dtype).element_size()
        size = storage.nbytes() // width * width
        flat = carrier.view(torch.uint8)[:size].view(dtype)
        root = flat.as_strided(*layout).detach()
    else:
        root = torch.empty(0, device=carrier.device, dtype=dtype).set_(
            storage, source.storage_offset(), source.shape, source.stride()
        )
        # Public increment_version is linear. Bound snapshot work instead
        # of resetting an arbitrarily old operand to a fictitious version.
        if version > 65536:
            raise _UnsupportedSample("Tensor version exceeds the snapshot budget")
        if version > 1:
            torch.autograd.graph.increment_version([root] * (version - 1))
    if root._version != version:
        raise _UnsupportedSample("Cannot reconstruct snapshot version")
    if root.device == source.device:
        original = source.untyped_storage()
        if (
            storage.resizable() != original.resizable()
            or root.is_pinned() != source.is_pinned()
            or storage.data_ptr() % 64 != original.data_ptr() % 64
        ):
            raise _UnsupportedSample(
                "The sampled allocation does not match the operand ABI"
            )
    return root


def _copy_owner(root):
    carrier = copy_backing(root, root.device, root.dtype)
    return bind_root(carrier, root, root.dtype)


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


def overlap_offset(left, right):
    """Relative byte origin of overlapping, already validated tensor stores."""
    a = left.untyped_storage()
    b = right.untyped_storage()
    if a.device != b.device or not a.nbytes() or not b.nbytes():
        return None
    offset = a.data_ptr() - b.data_ptr()
    return offset if -a.nbytes() < offset < b.nbytes() else None


def output_aliases(out, args):
    """Compare input ties across independent runs, not absolute addresses."""
    _ordinary_tensor(out)
    if out.device != args[0].device:
        raise _UnsupportedSample("Output escaped the operand device")
    aliases = []
    for arg in args:
        offset = overlap_offset(out, arg)
        if offset is None:
            aliases.append(None)
        else:
            aliases.append(
                (
                    out is arg,
                    out.untyped_storage() is arg.untyped_storage(),
                    offset,
                    out.storage_offset(),
                    out.stride(),
                )
            )
    return tuple(aliases)


def _input_state(args):
    # The owner includes bytes outside each view. Versions additionally
    # catch write-and-restore and same-value writes invisible in the bytes.
    metadata = []
    contents = {}
    for tensor in args:
        owner = _owner(tensor)
        metadata.append(
            (
                id(owner),
                owner.untyped_storage(),
                owner.untyped_storage().resizable(),
                owner.is_pinned(),
                owner.data_ptr(),
                owner.shape,
                owner.stride(),
                tensor.storage_offset(),
                tensor.shape,
                tensor.stride(),
                tensor.dtype,
                tensor._version,
                owner._version,
            )
        )
        contents[id(owner)] = owner.view(-1).view(torch.uint8)
    return metadata, contents


def _rng(device):
    states = [torch.get_rng_state()]
    if device.type == "cuda":
        states.append(torch.cuda.get_rng_state(device))
    return states


class ReadOnlyInputs:
    """Check the entire operand graph and Torch streams around one pure call."""

    def __init__(self, args):
        self.args = args
        self.before, raw = _input_state(args)
        self.saved = [data.clone() for data in raw.values()]
        self.rng = _rng(args[0].device)

    def changes(self):
        after, raw = _input_state(self.args)
        changed = self.before != after or any(
            not torch.equal(a, b) for a, b in zip(self.saved, raw.values(), strict=True)
        )
        current = _rng(self.args[0].device)
        drew = any(not torch.equal(a, b) for a, b in zip(self.rng, current, strict=True))
        return changed, drew
