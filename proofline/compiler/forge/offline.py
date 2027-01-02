"""Offline inspection of a generated device body. No launch or GPU timing."""

from __future__ import annotations

import hashlib
import inspect
import re
from typing import TYPE_CHECKING, Any

from proofline._revision import revision
from proofline.compiler.forge.einsum import MATRIX_ENTRY

if TYPE_CHECKING:
    from types import ModuleType

    from proofline.hardware.constraints import ConstraintIR
    from proofline.optimization.candidate import OptimizationCandidate


def inspect_matrix(
    module: ModuleType, candidate: OptimizationCandidate, machine: ConstraintIR
) -> OptimizationCandidate:
    """Build the generic pointer/i32 specialization of the emitted matrix kernel."""
    if candidate.entry_point != MATRIX_ENTRY or candidate.backend != "triton":
        raise ValueError("Expected the strict Triton matrix entry")
    if machine.revision() != candidate.problem.constraint_revision:
        raise ValueError("Compiler target differs from the candidate machine")
    match = re.fullmatch(r"sm(\d+)", machine.arch)
    if machine.profile.vendor != "nvidia" or not match:
        raise ValueError("Offline matrix inspection needs an NVIDIA SM target")
    if module.triton is None:
        raise RuntimeError(
            "Offline matrix inspection requires the optional Triton package"
        )

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    kernel = module.proofline_hbl_einsum_kernel
    if (
        not hasattr(kernel, "arg_names")
        or "constexprs" not in inspect.signature(ASTSource).parameters
    ):
        raise RuntimeError(
            "Offline inspection needs Triton JIT and ASTSource constexprs support"
        )

    config = candidate.schedule.to_dict()
    tiles = {name: config[name] for name in ("BLOCK_M", "BLOCK_N", "BLOCK_K")}
    options = {name: config[name] for name in ("num_warps", "num_stages")}
    signature = dict.fromkeys(kernel.arg_names, "i32")
    for pointer in ("a_ptr", "b_ptr", "c_ptr"):
        signature[pointer] = "*" + candidate.precision
    signature.update(dict.fromkeys(tiles, "constexpr"))
    target = GPUTarget("cuda", int(match[1]), machine.limits.warp_size)
    artifact = triton.compile(
        ASTSource(kernel, signature, constexprs=tiles), target=target, options=options
    )
    binary = artifact.asm["cubin"]
    ptx = artifact.asm["ptx"]
    if not binary or not ptx:
        raise RuntimeError("Triton did not produce both PTX and a CUDA binary")
    build: dict[str, Any] = {
        "triton": triton.__version__,
        "arch": machine.arch,
        "signature": signature,
        "constexprs": tiles,
        "options": options,
        "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest(),
        "cubin_sha256": hashlib.sha256(binary).hexdigest(),
    }
    shared = int(artifact.metadata.shared)
    limit = machine.limits.smem_per_cta
    return candidate.record(
        "implementation",
        "device_body_resources",
        "compiled",
        "triton_offline",
        {
            "build": build,
            "shared_bytes": shared,
            "shared_limit_bytes": limit,
            "within_shared_limit": shared <= limit if limit else None,
        },
        context_revision=revision("build", build),
    )
