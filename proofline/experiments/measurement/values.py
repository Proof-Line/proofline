"""Pointwise acceptance for standalone Torch programs; no Proofline runtime."""

import torch


def pointwise_errors(ref, cand, rtol, atol):
    """Return a failure reason and, for finite floating outputs, diagnostic tensors.

    Scale by the reference, in double precision. Integer differences must
    never be hidden by a floating-point conversion or tolerance.
    """
    if ref.shape != cand.shape or ref.dtype != cand.dtype:
        return "Output shape or dtype mismatch", None
    if not ref.numel():
        return None, None
    if not (ref.is_floating_point() or ref.is_complex()):
        if torch.equal(ref, cand):
            return None, None
        return "Exact output mismatch", None
    dtype = torch.complex128 if ref.is_complex() else torch.float64
    expected = ref.to(dtype)
    error = (cand.to(dtype) - expected).abs()
    scale = expected.abs()
    allowed = atol + rtol * scale
    if not all(torch.isfinite(x).all().item() for x in (error, scale, allowed)):
        return "Nonfinite output, error or tolerance", None
    metrics = error, scale, allowed
    if not (error <= allowed).all().item():
        return "Output outside tolerance", metrics
    return None, metrics
