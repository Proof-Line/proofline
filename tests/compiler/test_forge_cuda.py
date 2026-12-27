"""Price and launch the same asymmetric CUDA tile, team and panel depth."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    compile_constraints,
    synthesize_kernel_scaffold,
    use_config,
)


def _narrow(threads: int) -> ConstraintIR:
    return compile_constraints(
        "h100",
        config={"catalogs": {"architectures": {"sm90": {"max_threads_per_cta": threads}}}},
    )


@pytest.mark.parametrize("threads", [32, 64])
@pytest.mark.parametrize("dtype", ["fp32", "bf16", "fp16"])
def test_narrow_cuda_team_and_staged_tail(threads: int, dtype: str) -> None:
    target: ConstraintIR = _narrow(threads)
    batch, m, n, k = 3, 77, 137, 231
    # Fixed pipeline depth, derived geometry. The last three-stage strip
    # has a partial K panel; neither output dimension divides its tile.
    with use_config({"catalogs": {"schedules": {"gemm": {"async_stages": [3]}}}}):
        result: dict[str, Any] = synthesize_kernel_scaffold(
            "gemm",
            target,
            dtype=dtype,
            backend="cuda",
            max_regs_per_thread=67,
            batch=batch,
            m=m,
            n=n,
            k=k,
        )
    assert result["status"] == "scheduled"
    best: dict[str, Any] = result["schedule_summary"]
    abi: dict[str, Any] = result["cuda"]
    assert abi["implementation"] == "portable_fma"
    assert abi["threads"] == best["num_warps"] * 32 == threads
    assert abi["grid_blocks"] == best["cta_count"]
    assert abi["num_stages"] == best["num_stages"] == 3
    assert best["schedule_kind"] == "data_parallel"
    width: int = 4 if dtype == "fp32" else 2
    shared: int = abi["dynamic_shared_bytes"]
    assert shared == 3 * width * (best["BLOCK_M"] + best["BLOCK_N"]) * (
        best["BLOCK_K"] + best["smem_bank_audit"]["pad_elems_per_row"]
    )
    assert shared <= target.capacity().shared_bytes
    code: str = result["code"]
    assert "__maxnreg__(64)" in code and "__launch_bounds__" not in code
    assert not any(token in code for token in ("wgmma", "setmaxnreg", "tcgen05", "CUtensorMap"))
    assert f"THREADS = {threads}" in code
    assert "cudaTriggerProgrammaticLaunchCompletion" in code

    torch = pytest.importorskip("torch")
    nvrtc = pytest.importorskip("cuda.bindings.nvrtc")
    try:
        version = nvrtc.nvrtcVersion()
    except (ImportError, OSError, RuntimeError) as error:
        pytest.skip(str(error))
    if tuple(version[1:]) < (12, 4):
        pytest.skip("NVRTC with __maxnreg__ support required")

    from proofline.compiler.specialization.cuda_runtime import (
        _cuda_driver,
        _cuda_image,
        _cuda_value,
    )

    storage = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    assert _cuda_image(code, 90, storage, 0).startswith(b"\x7fELF")
    if not torch.cuda.is_available() or torch.version.hip:
        return
    major, minor = torch.cuda.get_device_capability()
    image: bytearray = _cuda_image(code, 10 * major + minor, storage, 0)
    driver = _cuda_driver()
    left = (torch.arange(batch * m * k, device="cuda") % 7 - 3).reshape(batch, m, k).to(storage)
    right = (torch.arange(batch * k * n, device="cuda") % 5 - 2).reshape(batch, k, n).to(storage)
    output = left.new_empty((batch, m, n))
    module = _cuda_value(driver.cuModuleLoadData(image), "load module")
    try:
        fn = _cuda_value(
            driver.cuModuleGetFunction(module, abi["symbol"].encode()), "resolve kernel"
        )
        regs: int = _cuda_value(
            driver.cuFuncGetAttribute(driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fn),
            "read register use",
        )
        assert regs <= result["maxnreg"] == 64
        assert target.evaluate_launch(threads, regs, shared)["feasible"]
        params = (
            (left.data_ptr(), right.data_ptr(), output.data_ptr(), m, n, k),
            (ctypes.c_void_p,) * 3 + (ctypes.c_int,) * 3,
        )
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        _cuda_value(
            driver.cuLaunchKernel(
                fn, abi["grid_blocks"], 1, 1, threads, 1, 1, shared, stream, params, 0
            ),
            "launch CUDA starter",
        )
        torch.testing.assert_close(
            output, (left.float() @ right.float()).to(storage), rtol=0, atol=0
        )
    finally:
        _cuda_value(driver.cuModuleUnload(module), "unload CUDA starter")


def test_cuda_preserves_real_teams_and_marks_educational_templates() -> None:
    result: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", "h100", backend="cuda", dtype="bf16"
    )
    threads: int = result["schedule_summary"]["num_warps"] * 32
    assert f"__launch_bounds__({threads}, 1)" in result["code"]
    assert result["cuda"]["estimate_scope"] == "geometry_only"
    assert "#if defined(PROOFLINE_CUTE_EXAMPLE)" in result["code"]
    packed: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", "b200", backend="cuda", dtype="nvfp4"
    )
    assert packed["cuda"]["implementation"] == "cute_skeleton"
    disabled: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", "t4", backend="cuda", dtype="bf16"
    )
    assert disabled["status"] == "unplaced"
    assert disabled["code"] is disabled["launch_plan"] is None
    assert "unsupported CUDA product instruction" in disabled["reason"]
