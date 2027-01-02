"""Portable, reproducible CPU operands and observations. Only Torch and stdlib."""

import hashlib
import platform
from collections.abc import Iterable, Sequence
from typing import Any

import torch


def cpu_operands(
    shapes: Iterable[Sequence[int]], dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, ...]:
    """Allocate fresh, mutually independent owners in the specified ABI order."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return tuple(
        torch.randn(shape, dtype=dtype, generator=rng, device="cpu") for shape in shapes
    )


def cpu_environment() -> dict[str, Any]:
    try:
        cpu_autocast = torch.is_autocast_enabled("cpu")
    except TypeError:  # Torch 2.2
        cpu_autocast = torch.is_autocast_cpu_enabled()
    return {
        "device": "cpu",
        "platform": platform.platform(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "autocast": cpu_autocast,
        "grad": torch.is_grad_enabled(),
        "inference_mode": torch.is_inference_mode_enabled(),
    }


def hash_u8_chunks(u8: torch.Tensor) -> str:
    h = hashlib.sha256()
    chunk = 4 * 1024 * 1024
    n_b = int(u8.numel())
    on_cpu = u8.device.type == "cpu"
    for off in range(0, n_b, chunk):
        # Copy each <=4 MiB chunk before `.numpy()` so CPU UntypedStorage.resizable() is NEVER cleared by NumPy buffer sharing.
        sl = u8[off : off + chunk].clone() if on_cpu else u8[off : off + chunk].cpu()
        try:
            chunk_b = sl.numpy().tobytes()
        except Exception:
            chunk_b = bytes(sl.tolist())
        h.update(chunk_b)
    return h.hexdigest()
