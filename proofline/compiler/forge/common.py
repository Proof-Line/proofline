"""Common for kernel_forge."""

from __future__ import annotations

from proofline._utils import resolve_gpu as _resolve_gpu_shared
from proofline.config import current_config, effective_settings
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, DeviceSelection

_FAMILIES = ("gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel")


_BACKENDS = ("triton", "cuda")


_LAUNCH_MODES = (
    "eager_triton_python",
    "eager_cpp_aot_launcher",
    "cuda_graph_capture",
    "pdl_cuda_graph_chain",
    "grouped_single_launch",
    "persistent_megakernel",
)


_REDUCTION_KINDS = ("rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope")


def _resolve_gpu(gpu: GPU | str | ConstraintIR | None) -> GPU:
    if isinstance(gpu, ConstraintIR):
        return DeviceSelection.resolve(gpu).gpu
    selector: GPU | str = effective_settings("forge")["gpu"] if gpu is None else gpu
    return _resolve_gpu_shared(selector, single_only=True, caller="kernel_forge")


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _requested_registers(section: str, supplied: int | None = None) -> int | None:
    """A shipped estimator prior is not an instruction to cap the assembler."""
    if supplied is not None:
        return supplied
    if current_config().has_override(section, "max_regs"):
        return int(effective_settings(section)["max_regs"])
    return None


def _maxnreg(target: ConstraintIR, warps: int, max_registers: int | None = None) -> int | None:
    """An explicit NVIDIA compiler limit, or the backend's ordinary allocation."""
    if target.profile.vendor.lower() != "nvidia":
        return None
    from proofline._native.codegen import emitted_register_limit

    cap: int = emitted_register_limit(target.limits, warps, max_registers)
    if cap < 0:
        effective: int | None = target.register_capacity(
            warps, max_quantized_registers=max_registers
        )
        raise ValueError(
            f"{target.arch}: {effective} registers/thread available for a {warps}-warp team, "
            "below the CUDA ABI minimum"
        )
    return cap or None


def _register_option(maxnreg: int | None) -> str:
    return f", maxnreg={maxnreg}" if maxnreg is not None else ""
