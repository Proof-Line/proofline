"""Runtime copied once into an exported CUDA artifact; the driver owns device code."""

import ctypes as _cuda_ct
import threading as _cuda_threading
from functools import cache as _cuda_cache
from importlib import import_module as _cuda_import
from types import ModuleType as _CudaModule
from typing import Any as _CudaAny

import torch

_cuda_lock = _cuda_threading.Lock()
_CudaKey = tuple[int, str, torch.dtype, int]
_cuda_functions: dict[_CudaKey, tuple[_CudaAny, _CudaAny]] = {}
_cuda_default_shared: int = 48 * 1024
_cuda_grants: dict[_CudaKey, int] = {}


@_cuda_cache
def _cuda_driver() -> _CudaModule:
    # Offline image compilation requires only NVRTC. Resolve the driver
    # independently, once, on the first device launch.
    return _cuda_import("cuda.bindings.driver")


def _cuda_value(result: tuple[_CudaAny, ...], step: str) -> _CudaAny:
    if result[0] != 0:
        raise RuntimeError(f"CUDA {step}: {result[0]}")
    return result[1] if len(result) > 1 else None


@_cuda_cache
def _cuda_optin_limit(device: int) -> int:
    driver: _CudaModule = _cuda_driver()
    field: _CudaAny = (
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
    )
    return int(
        _cuda_value(
            driver.cuDeviceGetAttribute(field, device),
            f"query shared memory opt-in limit on cuda:{device}",
        )
    )


def _cuda_row_scratch(width: int, block: int, warps: int) -> int:
    # Keep the host preflight and launch argument identical: only resident
    # rows use a shared payload, and one warp exchanges values by shuffle.
    resident: int = width if 32 < width <= block else 0
    return 4 * (resident + (warps if warps > 1 else 0))


def _cuda_row_fits(x: torch.Tensor, width: int, block: int, warps: int) -> bool:
    size: int = _cuda_row_scratch(width, block, warps)
    return size <= _cuda_default_shared or size <= _cuda_optin_limit(x.get_device())


def _cuda_optin(key: _CudaKey, device: int, shared_bytes: int) -> None:
    # A loaded function is shared by all shapes and streams in this context.
    # Never lower its grant: prepared launches retain the same CUfunction.
    if shared_bytes <= _cuda_grants.get(key, 0):
        return
    with _cuda_lock:
        if shared_bytes <= _cuda_grants.get(key, 0):
            return
        limit: int = _cuda_optin_limit(device)
        details: str = (
            f"CUDA row on cuda:{device} requests {shared_bytes} dynamic shared bytes "
            f"per CTA; device opt-in limit is {limit} bytes"
        )
        if shared_bytes > limit:
            raise RuntimeError(details)
        driver: _CudaModule = _cuda_driver()
        field: _CudaAny = (
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        )
        _cuda_value(
            driver.cuFuncSetAttribute(_cuda_functions[key][1], field, shared_bytes),
            f"opt in: {details}",
        )
        _cuda_grants[key] = shared_bytes


def _cuda_image(source: str, sm: int, dtype: torch.dtype, tile: int) -> bytearray:
    """Build the image with the actual SM and storage precision, independent of input sizes."""
    nvrtc: _CudaModule = _cuda_import("cuda.bindings.nvrtc")

    precision: int = {torch.float32: 32, torch.float16: 16, torch.bfloat16: 17}[dtype]
    options: list[bytes] = [
        f"--gpu-architecture=sm_{sm}".encode(),
        f"-DPRECISION={precision}".encode(),
        f"-DTILE={tile}".encode(),
        b"--fmad=false",
    ]
    program: _CudaAny = _cuda_value(
        nvrtc.nvrtcCreateProgram(source.encode(), b"region.cu", 0, [], []), "create"
    )
    try:
        status: _CudaAny = nvrtc.nvrtcCompileProgram(program, len(options), options)[0]
        if status != 0:
            log: bytearray = bytearray(
                _cuda_value(nvrtc.nvrtcGetProgramLogSize(program), "log size")
            )
            _cuda_value(nvrtc.nvrtcGetProgramLog(program, log), "compiler log")
            raise RuntimeError(
                f"CUDA compile: {status}: {log.decode(errors='replace')}"
            )
        image: bytearray = bytearray(
            _cuda_value(nvrtc.nvrtcGetCUBINSize(program), "image size")
        )
        _cuda_value(nvrtc.nvrtcGetCUBIN(program, image), "image")
        return image
    finally:
        nvrtc.nvrtcDestroyProgram(program)


def _cuda_run(
    source: str,
    args: tuple[torch.Tensor, ...],
    shape: tuple[int, ...],
    dims: tuple[int, ...],
    grid: int,
    threads: int,
    tile: int = 0,
    shared_bytes: int = 0,
    *,
    scalar: float | None = None,
) -> torch.Tensor:
    driver: _CudaModule = _cuda_driver()

    x: torch.Tensor = args[0]
    with torch.cuda.device(x.device):
        out: torch.Tensor = x.new_empty(shape)
        context: int = int(_cuda_value(driver.cuCtxGetCurrent(), "current context"))
        # A device module belongs to its loading context. The source and tile are
        # compile-time facts; tensor extents and addresses vary between invocations.
        key: _CudaKey = (context, source, x.dtype, tile)
        if key not in _cuda_functions:
            with _cuda_lock:
                if key not in _cuda_functions:
                    major, minor = torch.cuda.get_device_capability(x.device)
                    image: bytearray = _cuda_image(
                        source, 10 * major + minor, x.dtype, tile
                    )
                    module: _CudaAny = _cuda_value(
                        driver.cuModuleLoadData(image), "load module"
                    )
                    function: _CudaAny = _cuda_value(
                        driver.cuModuleGetFunction(module, b"region"), "resolve region"
                    )
                    _cuda_grants.pop(key, None)
                    _cuda_functions[key] = (module, function)
        if shared_bytes > _cuda_default_shared:
            _cuda_optin(key, x.get_device(), shared_bytes)
        stream: int = torch.cuda.current_stream(x.device).cuda_stream
        pointers: tuple[int, ...] = tuple(t.data_ptr() for t in (*args, out))
        types: tuple[type, ...] = (_cuda_ct.c_void_p,) * len(pointers) + (
            _cuda_ct.c_int,
        ) * len(dims)
        params: tuple[int | float, ...] = (*pointers, *dims)
        # A live scalar is a launch argument, not a specialization key.
        if scalar is not None:
            params += (scalar,)
            types += (_cuda_ct.c_float,)
        launch: tuple[_CudaAny, ...] = driver.cuLaunchKernel(
            _cuda_functions[key][1],
            grid,
            1,
            1,
            threads,
            1,
            1,
            shared_bytes,
            driver.CUstream(stream),
            (params, types),
            0,
        )
        _cuda_value(launch, "launch region")
        return out
