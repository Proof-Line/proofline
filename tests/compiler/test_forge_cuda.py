"""Price and launch the same asymmetric CUDA tile, team and panel depth."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    auto_optimize_operator,
    compile_constraints,
    solve_gemm_schedule,
    synthesize_kernel_scaffold,
    use_config,
)


def test_autoopt_runs_the_strip_when_a_tensor_dot_cannot_fit() -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "architectures": {
                    "sm90": {"max_smem_per_cta_kb": 1, "max_regs_per_thread_hw": 64}
                }
            }
        },
    )
    shape: dict[str, int] = {"m": 64, "n": 64, "k": 128, "batch": 1}
    study: dict[str, Any] = auto_optimize_operator(
        {"family": "gemm", **shape}, target, dtype="fp32", max_candidates=1
    )
    (trial,) = study["surviving_candidates"]
    assert trial["backend"] == "cuda" and trial["cuda"]["dynamic_shared_bytes"] <= 1024
    _execute_strip(
        {
            **trial,
            "dtype": study["dtype"],
            "problem": {"batch": 1, "M": 64, "N": 64, "K": 128},
        },
        target,
    )


@pytest.mark.parametrize("price", [1, 4, 8])
def test_cuda_fma_inverts_physical_storage_independently_of_traffic(price: int) -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"fp32": {"storage_bytes": price}},
                "architectures": {"sm90": {"max_smem_per_cta_kb": 2}},
            }
        },
    )
    args: dict[str, Any] = {"device": target, "dtype": "fp32", "backend": "cuda"}
    report: dict[str, Any] = solve_gemm_schedule(
        128, 128, 1024, inspect=(16, 16, 16, 3), **args
    )
    domain: dict[str, Any] = report["domain"]
    assert domain["operand_bytes"] == 4 and domain["traffic_operand_bytes"] == price
    assert domain["query"]["modes"] == ["data_parallel"]
    assert domain["grain"] == [1, 1, 1]
    assert domain["slice"]["stage_bytes"] == 2048
    assert domain["slice"]["stages"] == [1]
    assert domain["slice"]["max_warps"] == 8
    assert not report["triton_autotune_configs"]
    result: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm", target, dtype="fp32", backend="cuda", m=128, n=128, k=1024
    )
    best: dict[str, Any] = result["schedule_summary"]
    assert result["status"] == "scheduled"
    assert result["n_feasible"] == report["n_feasible"] > 0
    assert best == report["best_schedule"]
    assert best["shared_bytes"] == result["cuda"]["dynamic_shared_bytes"] <= 2048


def test_portable_strip_allocates_scalar_accumulators_on_a_tmem_target() -> None:
    report: dict[str, Any] = solve_gemm_schedule(
        64, 32, 113, device="b200", dtype="bf16", backend="cuda", inspect=(8, 16, 4, 3)
    )
    point: dict[str, Any] = report["domain"]["slice"]
    assert point["stage_bytes"] == (8 + 16) * 4 * 2
    assert point["tmem_bytes"] == 0
    assert point["stages"] == list(range(1, 30))
    assert report["best_schedule"]["mma_instruction"] == "fma.rn.f32"
    assert report["best_schedule"]["tmem_kb"] == 0


def _narrow(threads: int) -> ConstraintIR:
    return compile_constraints(
        "h100",
        config={
            "catalogs": {"architectures": {"sm90": {"max_threads_per_cta": threads}}}
        },
    )


@pytest.mark.parametrize("threads", [32, 64])
@pytest.mark.parametrize("dtype", ["fp32", "bf16", "fp16"])
def test_narrow_cuda_team_and_staged_tail(threads: int, dtype: str) -> None:
    target: ConstraintIR = _narrow(threads)
    batch, m, n, k = 3, 77, 137, 231
    # Fixed pipeline depth, derived geometry. The last three-stage strip
    # has a partial K panel; neither output dimension divides its tile.
    with use_config({"catalogs": {"schedules": {"gemm": {"sync_stages": [3]}}}}):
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
    assert not any(
        token in code for token in ("wgmma", "setmaxnreg", "tcgen05", "CUtensorMap")
    )
    assert f"THREADS = {threads}" in code
    assert "cudaTriggerProgrammaticLaunchCompletion" in code

    _execute_strip(result, target)


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "fp16"])
@pytest.mark.parametrize(
    ("m", "n", "k", "offset"), [(32, 128, 32, 0), (32, 128, 32, 1), (31, 127, 35, 0)]
)
def test_packet_views_and_microtile_epilogue(
    dtype: str, m: int, n: int, k: int, offset: int
) -> None:
    target: ConstraintIR = _narrow(128)
    result: dict[str, Any] = synthesize_kernel_scaffold(
        "gemm",
        target,
        dtype=dtype,
        backend="cuda",
        max_regs_per_thread=67,
        batch=2,
        m=m,
        n=n,
        k=k,
        epilogue_ops=["bias", "relu"],
        config_overrides={
            "BLOCK_M": 16,
            "BLOCK_N": 64,
            "BLOCK_K": 16,
            "num_warps": 4,
            "num_stages": 2,
        },
    )
    assert result["override_in_domain"]
    assert "using Packet" in result["code"]
    _execute_strip(result, target, offset=offset, bias_relu=True)


def _execute_strip(
    result: dict[str, Any],
    target: ConstraintIR,
    *,
    offset: int = 0,
    bias_relu: bool = False,
) -> None:
    code: str = result["code"]
    abi: dict[str, Any] = result["cuda"]
    threads: int = abi["threads"]
    shared: int = abi["dynamic_shared_bytes"]
    dtype: str = result["dtype"]
    batch, m, n, k = (result["problem"][key] for key in ("batch", "M", "N", "K"))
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

    storage = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        dtype
    ]
    assert _cuda_image(code, 90, storage, 0).startswith(b"\x7fELF")
    if not torch.cuda.is_available() or torch.version.hip:
        return
    major, minor = torch.cuda.get_device_capability()
    image: bytearray = _cuda_image(code, 10 * major + minor, storage, 0)
    driver = _cuda_driver()
    left = (
        (torch.arange(batch * m * k + offset, device="cuda") % 7 - 3)
        .to(storage)[offset:]
        .reshape(batch, m, k)
    )
    right = (
        (torch.arange(batch * k * n + offset, device="cuda") % 5 - 2)
        .to(storage)[offset:]
        .reshape(batch, k, n)
    )
    output = left.new_empty((batch, m, n))
    expected = left.float() @ right.float()
    inputs: list[int] = [left.data_ptr(), right.data_ptr()]
    if bias_relu:
        bias = (torch.arange(n, device="cuda") % 11 - 5).to(storage)
        inputs.append(bias.data_ptr())
        expected = (expected + bias.float()).relu()
    module = _cuda_value(driver.cuModuleLoadData(image), "load module")
    try:
        fn = _cuda_value(
            driver.cuModuleGetFunction(module, abi["symbol"].encode()), "resolve kernel"
        )
        regs: int = _cuda_value(
            driver.cuFuncGetAttribute(
                driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fn
            ),
            "read register use",
        )
        assert regs <= result["maxnreg"] == 64
        assert target.evaluate_launch(threads, regs, shared)["feasible"]
        params = (
            (*inputs, output.data_ptr(), m, n, k),
            (ctypes.c_void_p,) * (len(inputs) + 1) + (ctypes.c_int,) * 3,
        )
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        _cuda_value(
            driver.cuLaunchKernel(
                fn, abi["grid_blocks"], 1, 1, threads, 1, 1, shared, stream, params, 0
            ),
            "launch CUDA starter",
        )
        torch.testing.assert_close(output, expected.to(storage), rtol=0, atol=0)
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
