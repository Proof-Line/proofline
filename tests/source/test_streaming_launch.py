"""One physical launch must cover a full row, even across many chunks."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.source import compile_files, from_ir

Record = dict[str, Any]


def _publish(
    folder: Path,
    expression: str,
    suffix: Sequence[int | str],
    backend: str,
    dispatch: str = "static",
    *,
    training: bool = False,
    target: ConstraintIR | None = None,
    rows: int = 2,
) -> tuple[Path, Record]:
    source: Path = folder / "input" / "net.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "import torch\n"
        "from torch.nn import functional as F\n"
        "class Gate(torch.nn.Module):\n"
        "    def forward(self, x, r, w, b):\n"
        f"        return {expression}\n",
        encoding="utf-8",
    )
    model: Record = compile_files(source)
    target = target or compile_constraints(
        "h100",
        config={
            "catalogs": {
                "architectures": {"sm90": {"max_threads_per_cta": 32}},
                "devices": {"h100": {"smem_per_sm_kb": 1}},
            }
        },
    )
    output: Path = folder / "export"
    result: Record = from_ir(
        model,
        project_root=source.parent,
        entry="Gate",
        stage="optimize",
        inputs={"x": [rows, *suffix], "r": [rows, *suffix], "w": suffix, "b": suffix},
        backend=backend,
        dispatch=dispatch,
        training=training,
        constraints=target,
        semantics="numerical",
        objective="memory",
        instrument_dispatch=True,
        cuda_graphs=False,
        emit_source=output,
    )
    assert result["program"] == model["program"]
    (region,) = result["deployment"]["device_regions"]
    assert region["providers"] == [backend]
    (choice,) = result["optimization"]["functions"][0]["gpu_choices"]
    assert choice["id"] in region["choice_ids"]
    assert len(choice["members"]) >= 2  # The residual add stays in the reduction.
    (launch,) = next(
        a["launches"] for a in choice["alternatives"] if a["name"] == "fuse"
    )
    return output / "net.py", launch["schedule"]


@pytest.mark.parametrize("limit", [24, 255])
def test_cuda_resident_rows_use_the_target_shared_and_register_grants(
    tmp_path: Path, limit: int
) -> None:
    target: ConstraintIR = compile_constraints(
        "a10g",
        config={
            "catalogs": {"architectures": {"sm86": {"max_regs_per_thread_hw": limit}}}
        },
    )
    _, schedule = _publish(
        tmp_path, "torch.softmax(x+r, dim=-1)", [14336], "cuda", target=target
    )
    row: Record = schedule["row"]
    assert row["register_grant"] == target.register_capacity(row["warps"])
    assert row["registers_for_residency"] == min(
        row["estimated_registers_per_thread"], row["register_grant"]
    )
    if limit == 24:
        assert row["register_grant"] == 24 < row["estimated_registers_per_thread"]
    assert row["input_passes"] == 1 and not row["streaming"]
    assert 48 * 1024 < row["shared_bytes"] <= schedule["domain"]["max_shared_bytes"]


def test_cuda_concurrency_can_favor_streaming_even_when_the_payload_fits(
    tmp_path: Path,
) -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={"catalogs": {"architectures": {"sm90": {"max_threads_per_cta": 256}}}},
    )
    schedules: list[Record] = []
    for rows in (4, 1024):
        _, schedule = _publish(
            tmp_path / str(rows),
            "F.rms_norm(x + r, x.shape[-1:], w, 1e-5)",
            [16384],
            "cuda",
            rows=rows,
            target=target,
        )
        schedules.append(schedule)
    resident, streamed = (schedule["row"] for schedule in schedules)
    assert (
        48 * 1024
        < resident["shared_bytes"]
        <= schedules[1]["domain"]["max_shared_bytes"]
    )
    assert resident["input_passes"] == 1 and streamed["input_passes"] == 2
    assert streamed["resident_ctas"] > resident["resident_ctas"]
    assert streamed["shared_bytes"] < resident["shared_bytes"]


def _cuda_softmax(
    tmp_path: Path, dispatch: str, target: ConstraintIR, width: int
) -> tuple[Any, Any]:
    torch: Any = pytest.importorskip("torch")
    if dispatch == "live":
        from proofline.compiler.specialization import Lowered, lower_regions

        shape: tuple[int, int] = (2, width)
        program: Lowered = lower_regions(
            "import torch\n"
            "class Gate(torch.nn.Module):\n"
            "    def forward(self, x, r):\n"
            "        return torch.softmax(x+r, dim=-1)\n",
            "Gate",
            torch.nn.Module(),
            (torch.empty(shape), torch.empty(shape)),
            target=target,
            backend="cuda",
            specialize="aot",
            dynamic=True,
            mode="inference",
            semantics="numerical",
            profile={"shapes": [{"shape": shape, "reference_us": 100, "kernel_us": 1}]},
        )
        (decision,) = program.decisions
        assert decision["status"] == "applied"
        file: Path = tmp_path / "live.py"
        file.write_text(program.source, encoding="utf-8")
        ((name, helper),) = program.helpers.items()
        (tmp_path / name).write_text(helper, encoding="utf-8")
        runtime_name: str = Path(name).stem
    else:
        file, _ = _publish(
            tmp_path,
            "torch.softmax(x+r, dim=-1)",
            ["N"],
            "cuda",
            dispatch,
            target=target,
        )
        runtime_name = "_proofline_gpu"
    scope: Record = runpy.run_path(str(file))
    model: Any = scope["Gate"]().eval()

    def invoke(x: Any, r: Any) -> Any:
        return model(x, r) if dispatch == "live" else model(x, r, None, None)

    return invoke, scope[runtime_name]


@pytest.mark.parametrize("dispatch", ["static", "multiversion", "live"])
def test_cuda_resident_row_grows_the_same_function_across_warm_shapes(
    tmp_path: Path, dispatch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch: Any = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA driver launch required")
    if (
        torch.cuda.get_device_properties("cuda").shared_memory_per_block_optin
        < 60 * 1024
    ):
        pytest.skip("requires a device offering 60 KiB of opt-in shared memory")
    driver: Any = pytest.importorskip("cuda.bindings.driver")
    model, _ = _cuda_softmax(tmp_path, dispatch, compile_constraints("a10g"), 14336)
    launch: Any = driver.cuLaunchKernel
    attribute: Any = (
        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    )
    calls: list[tuple[int, int, int]] = []

    def observe(function: Any, *args: Any) -> Any:
        status, grant = driver.cuFuncGetAttribute(attribute, function)
        assert status == 0
        calls.append((int(function), args[6], grant))
        return launch(function, *args)

    # Observe the real driver boundary, including the prepared hot path.
    # A fallback to PyTorch would be numerically correct but miss this check.
    monkeypatch.setattr(driver, "cuLaunchKernel", observe)
    with torch.inference_mode():
        widths: tuple[int, ...] = (8192, 12289, 14336, 12321, 14336, 8192)
        for index, width in enumerate(widths, start=1):
            x, r = (torch.randn(2, width, device="cuda") for _ in range(2))
            actual: Any = model(x, r)
            torch.testing.assert_close(actual, torch.softmax(x + r, dim=-1))
            assert len(calls) == index
            _, shared, granted = calls[-1]
            assert 4 * width <= shared <= 4 * (width + 32)
            assert granted >= shared
    assert len({fn for fn, _, _ in calls}) == 1
    grants: list[int] = [grant for _, _, grant in calls]
    assert grants == sorted(grants)


@pytest.mark.parametrize("dispatch", ["static", "multiversion", "live"])
def test_cuda_resident_row_on_a_smaller_device(tmp_path: Path, dispatch: str) -> None:
    torch: Any = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA driver launch required")
    pytest.importorskip("cuda.bindings.driver")
    width: int = 49152
    limit: int = torch.cuda.get_device_properties("cuda").shared_memory_per_block_optin
    if limit >= 4 * width:
        pytest.skip("device already accommodates a 192 KiB payload")
    model, runtime = _cuda_softmax(
        tmp_path, dispatch, compile_constraints("h100"), width
    )
    with torch.inference_mode():
        for size in (8192, width, 8192):
            x, r = (torch.randn(2, size, device="cuda") for _ in range(2))
            if dispatch == "static" and size == width:
                with pytest.raises(
                    RuntimeError, match=f"opt-in limit is {limit} bytes"
                ):
                    model(x, r)
                continue
            torch.testing.assert_close(model(x, r), torch.softmax(x + r, dim=-1))
            (stats,) = runtime.proofline_dispatch_stats().values()
            if size == width:
                assert stats["last"] == "reference:shared_memory"
            else:
                assert stats["last"].startswith("cuda:")


def test_open_target_and_bound_target_share_the_same_model(tmp_path: Path) -> None:
    model: Path = tmp_path / "norm.py"
    model.write_text(
        "from torch import nn\n"
        "from torch.nn import functional as F\n"
        "class Layer(nn.Module):\n"
        "    def forward(self, x, r, w):\n"
        "        return F.rms_norm(x + r, x.shape[-1:], w, 1e-5)\n",
        encoding="utf-8",
    )
    image: Record = compile_files(model)
    options: Record = {
        "project_root": tmp_path,
        "stage": "optimize",
        "entry": "Layer",
        "backend": "triton",
        "semantics": "numerical",
        "objective": "memory",
        "dispatch": "static",
    }
    for width in (8192, 8193):
        inputs: Record = {"x": [2, width], "r": [2, width], "w": [width]}
        portable: Record = from_ir(image, inputs=inputs, **options)
        physical: Record = from_ir(image, inputs=inputs, gpu="h100", **options)
        assert image["program"] == portable["program"] == physical["program"]
        assert bool(portable["deployment"]["device_regions"]) == (width == 8192)
        assert physical["deployment"]["device_regions"]


@pytest.mark.parametrize(
    ("expression", "suffix"),
    [
        ("torch.softmax(x+r, dim=-1)", [128256]),
        ("F.rms_norm(x+r, (16384,), w, 1e-5)", [16384]),
        ("F.rms_norm(x+r, x.shape[-1:], w, 1e-5)", [8193]),
        ("F.rms_norm(x+r, w.shape, w, 1e-5)", [16385]),
        ("F.layer_norm(x+r, w.shape, w, b, 1e-5)", [16385]),
        ("F.layer_norm(x+r, (3,4097), w, b, 1e-5)", [3, 4097]),
    ],
)
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_fused_wide_suffix_uses_one_bounded_workgroup_per_row(
    tmp_path: Path,
    expression: str,
    suffix: list[int],
    backend: str,
) -> None:
    width: int = 1
    for axis in suffix:
        width *= axis
    _, schedule = _publish(tmp_path, expression, suffix, backend)
    row: Record = schedule["row"]
    assert row["width"] == width and row["row_count"] == 2
    assert row["streaming"] and 0 < row["block"] < width
    assert row["chunks"] == (width + row["block"] - 1) // row["block"]
    assert row["warps"] == 1 and row["shared_bytes"] == 0
    passes: int = 3 if backend == "cuda" and "rms_norm" not in expression else 2
    assert row["input_passes"] == passes
    affine: int = 0 if "softmax" in expression else 1 if "rms_norm" in expression else 2
    # Requested bytes count row-level reads, including repeated reads
    # of the same affine vector. Outer-memory pricing can credit reuse.
    assert row["requested_bytes"] == 2 * width * 4 * (2 * passes + affine + 1)


@pytest.mark.parametrize(("op", "affine"), [("rms_norm", 1), ("layer_norm", 2)])
@pytest.mark.parametrize("width", [16, 16384])
def test_training_rows_save_one_set_of_statistics_per_logical_row(
    tmp_path: Path, op: str, affine: int, width: int
) -> None:
    params: str = "w" if affine == 1 else "w, b"
    _, schedule = _publish(
        tmp_path,
        f"F.{op}(x+r, x.shape[-1:], {params}, 1e-5)",
        [width],
        "triton",
        training=True,
    )
    row: Record = schedule["row"]
    passes: int = 1 if width == 16 else 2
    assert row["input_passes"] == passes
    # Two source tensors per pass, affine arguments and output once.
    # RMS saves the inverse scale; LayerNorm also saves the mean.
    element_requests: int = width * (2 * passes + affine + 1)
    assert row["requested_bytes"] == 2 * 4 * (element_requests + affine)


@pytest.mark.parametrize("axes", [1, 2])
def test_cuda_symbolic_row_selects_streaming_at_the_driver_boundary(
    tmp_path: Path, axes: int
) -> None:
    torch: Any = pytest.importorskip("torch")
    file, schedule = _publish(
        tmp_path,
        f"F.rms_norm(x+r, x.shape[-{axes}:], w, 1e-5)",
        ["R", "N"][-axes:],
        "cuda",
    )
    scope: Record = runpy.run_path(str(file))
    runtime: Any = scope["_proofline_gpu"]
    model: Any = scope["Gate"]().eval()

    def capture(
        source: str,
        args: tuple[Any, ...],
        shape: tuple[int, ...],
        dims: tuple[int, ...],
        grid: int,
        threads: int,
        tile: int = 0,
        shared_bytes: int = 0,
        **kwargs: Any,
    ) -> tuple[int, ...]:
        return grid, threads, tile, shared_bytes

    runtime._cuda_run = capture
    for outer, inner in ((1, 17), (3, 2731), (64, 2004), (1, 17)):
        width: int = outer * inner
        dims: tuple[int, ...] = (outer, inner) if axes == 2 else (width,)
        x: Any = torch.empty(2, *dims)
        w: Any = torch.empty(*dims)
        bucket: Record = next(b for b in schedule["buckets"] if b["limit"] >= width)
        grid, threads, tile, shared = model(x, x, w, w)
        assert grid == 2 and threads == 32 and shared == 0
        assert tile == (bucket["block"] if width > bucket["block"] else 0)


def test_published_triton_rows_include_masked_tails_and_affines(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    jobs: list[Record] = []
    for name, expression, shape, dispatch in (
        ("rms", "F.rms_norm(x+r, x.shape[-1:], w, 1e-5)", ["N"], "static"),
        ("sm", "torch.softmax(x+r, dim=-1)", ["N"], "multiversion"),
        ("ln", "F.layer_norm(x+r, (3,4097), w, b, 1e-5)", [3, 4097], "static"),
        (
            "ln_suffix",
            "F.layer_norm(x+r, x.shape[-2:], w, b, 1e-5)",
            ["R", "N"],
            "static",
        ),
        ("rms_weight", "F.rms_norm(x+r, w.shape, w, 1e-5)", ["R", "N"], "multiversion"),
    ):
        file, plan = _publish(tmp_path / name, expression, shape, "triton", dispatch)
        jobs.append({"path": str(file), "buckets": plan["buckets"], "op": name})
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import json, runpy, sys, torch
sys.modules["proofline"] = None
torch.manual_seed(485)
for job in json.loads(sys.argv[1]):
    module = runpy.run_path(job["path"])
    model = module["Gate"]().eval()
    op = job["op"]
    if op.startswith("rms") and not hasattr(torch.nn.functional, "rms_norm"):
        continue
    suffixes = [(17,), (8193,), (17,)]
    if op == "ln":
        suffixes = [(3, 4097)]
    if op in ("ln_suffix", "rms_weight"):
        suffixes = [(2, 7), (3, 4097), (5, 37), (2, 7)]
    for suffix in suffixes:
        x, r = torch.randn(2,*suffix), torch.randn(2,*suffix)
        x.flatten(1)[:, -1] = torch.tensor([20., -20.])
        if op == "sm":
            # Fully masked chunks may precede the only finite logit.
            x[1, :-1] = -torch.inf
        w, b = torch.randn(*suffix), torch.randn(*suffix)
        with torch.no_grad():
            actual = model(x,r,w,b)
            if op == "sm":
                expected = torch.softmax(x+r, dim=-1)
            elif op.startswith("ln"):
                expected = torch.nn.functional.layer_norm(x+r,suffix,w,b,1e-5)
            else:
                expected = torch.nn.functional.rms_norm(x+r,suffix,w,1e-5)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        stats, = module["_proofline_gpu"].proofline_dispatch_stats().values()
        tile = next(t for t in job["buckets"] if t["limit"] >= w.numel())
        assert stats["last"] == f"triton_interpreter:graph:{tile['block']}x1", stats
    if op == "rms_weight":
        # A rank-one weight is legal in the original function, but changes
        # the normalization domain. A cached two-axis launch must miss.
        vector = w[0].contiguous()
        with torch.no_grad():
            actual = model(x,r,vector,b)
            expected = torch.nn.functional.rms_norm(x+r,vector.shape,vector,1e-5)
        torch.testing.assert_close(actual, expected)
        stats, = module["_proofline_gpu"].proofline_dispatch_stats().values()
        assert stats["last"].startswith("reference:"), stats
""",
            json.dumps(jobs),
        ],
        env={
            **os.environ,
            "TRITON_INTERPRET": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
        },
        check=True,
    )
