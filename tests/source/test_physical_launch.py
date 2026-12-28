"""Follow real launch geometry from the physical planner into the published artifact."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline._native import emission, engine, specialization
from proofline.config import use_config
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.source import compile_files

Record = dict[str, Any]


def _publish(
    folder: Path,
    *,
    rows: int | str = 256,
    width: int | str = 1024,
    columns: int = 64,
    gpu: str = "h100",
    dtype: str = "fp32",
    expression: str = "torch.relu(x @ y)",
    **options: Any,
) -> Record:
    source: Path = folder / "source" / "net.py"
    source.parent.mkdir()
    source.write_text(
        "import torch\n"
        "class Gate(torch.nn.Module):\n"
        "    def forward(self, x, y):\n"
        f"        return {expression}\n",
        encoding="utf-8",
    )
    return compile_files(
        source,
        stage="optimize",
        entry="Gate",
        inputs={
            "x": {"shape": [rows, width], "dtype": dtype},
            "y": {"shape": [width, columns], "dtype": dtype},
        },
        gpu=gpu,
        semantics="numerical",
        objective="memory",
        instrument_dispatch=True,
        emit_source=folder / "export",
        **options,
    )


def _fusion(report: Record) -> Record:
    (choice,) = report["optimization"]["functions"][0]["gpu_choices"]
    return next(row for row in choice["alternatives"] if row["name"] == "fuse")


def _scratch(schedule: Record, rows: int, element: int) -> int:
    block: int = next(b["block"] for b in schedule["buckets"] if b["limit"] >= rows)
    # A layout conversion can exchange the output in the same storage
    # after the final dot. The panels must fit at the emitted ABI width.
    n: int = schedule["columns"]
    return element * max(
        block * n, (block + n) * schedule["depth"] * schedule["stages"]
    )


@pytest.mark.parametrize("kib", [25, 24, 17, 9, 3])
def test_shared_carveout_reaches_the_emitted_pipeline(tmp_path: Path, kib: int) -> None:
    report: Record = _publish(
        tmp_path, backend="triton", dispatch="static", profile={"smem_per_sm_kb": kib}
    )
    candidate: Record = _fusion(report)
    (launch,) = candidate["launches"]
    schedule: Record = launch["schedule"]
    (region,) = report["deployment"]["device_regions"]
    assert region["providers"] == ["triton"]
    domain: Record = schedule["domain"]
    assert domain["scope"] == "shape" and domain["candidates"] > 0
    assert domain["max_shared_bytes"] == (kib - 1) * 1024
    scratch: int = _scratch(schedule, 256, 4)
    assert candidate["cost"]["scratch"] == scratch <= domain["max_shared_bytes"]
    (companion,) = (tmp_path / "export").glob("_proofline_gpu*.py")
    helper: str = companion.read_text(encoding="utf-8")
    assert f"num_stages={schedule['stages']}," in helper
    assert f"tl.cdiv(k, {schedule['depth']})" in helper
    assert f"tl.cdiv(n, {schedule['columns']})" in helper


def _live_gemm(
    target: ConstraintIR, backend: str, dtype: str, m: int, k: int, n: int
) -> engine.Compilation:
    # Timings let the live dispatcher select this implementation over
    # its reference. They have no say in which geometries can run.
    sample: specialization.Scenario = specialization.Scenario(
        [m, k], reference_us=10, kernel_us=1, output_columns=n
    )
    workload: engine.Workload = engine.Workload([sample], 0.0, 0.0, 1, 1, 1)
    kernel: emission.KernelProgram = emission.KernelProgram(
        "gemm", 2, [("relu", [0], None)]
    )
    return engine.Engine(target).compile(
        [("gate", kernel, 0)], [workload], backend, dtype, "numerical", "aot", False
    )


@pytest.mark.parametrize("backend", ["cuda", "triton"])
@pytest.mark.parametrize("limit", [None, 64])
def test_register_ceiling_reaches_the_device_compiler(
    tmp_path: Path, backend: str, limit: int | None
) -> None:
    # Register estimates choose the tile. The backend still controls
    # allocation, so a caller-supplied ceiling must reach ptxas as well.
    config: Record = {}
    if limit is not None:
        config = {
            "catalogs": {"architectures": {"sm90": {"max_regs_per_thread_hw": limit}}}
        }
    with use_config(config):
        target: ConstraintIR = compile_constraints("h100")
        report: Record = _publish(
            tmp_path,
            rows=257,
            width=521,
            columns=65,
            dtype="bf16",
            backend=backend,
            dispatch="static",
            profile={"eager": True},
        )
    compiled: engine.Compilation = _live_gemm(target, backend, "bf16", 257, 521, 65)
    (decision,) = compiled.decisions
    schedule: Record = _fusion(report)["launches"][0]["schedule"]
    assert schedule == decision.schedule
    assert schedule["domain"].get("max_registers_per_thread") == limit
    (companion,) = (tmp_path / "export").glob("_proofline_gpu*.py")
    for launcher in (companion.read_text(encoding="utf-8"), compiled.source):
        assert launcher
        if limit is None:
            assert "maxnreg" not in launcher
        else:
            option: str = (
                f"maxnreg={limit}" if backend == "triton" else f"__maxnreg__({limit})"
            )
            assert option in launcher


@pytest.mark.parametrize(("backend", "columns"), [("cuda", 65), ("triton", 16)])
def test_symbolic_teams_receive_their_own_register_grant(
    tmp_path: Path, backend: str, columns: int
) -> None:
    torch: Any = pytest.importorskip("torch")
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
    # 8192 words allow 128 per thread for two warps, 64 for four.
    # A single per-thread directive either overcommits or spills early.
    with use_config(
        {"catalogs": {"architectures": {"sm90": {"max_regs_per_cta_hw": 8192}}}}
    ):
        target: ConstraintIR = compile_constraints("h100")
        report: Record = _publish(
            tmp_path,
            rows="M",
            width=257,
            columns=columns,
            backend=backend,
            dispatch="static",
        )
    schedule: Record = _fusion(report)["launches"][0]["schedule"]
    buckets: list[Record] = schedule["buckets"]
    assert {b["warps"] for b in buckets} == {2, 4}
    limits: Record = schedule["domain"]["register_limits_by_warps"]
    scope: Record = runpy.run_path(str(tmp_path / "export/net.py"))
    runtime: Any = scope["_proofline_gpu"]
    model: Any = scope["Gate"]().eval()
    calls: list[tuple[int, int]] = []

    def cuda_launch(
        source: str,
        args: tuple[Any, ...],
        shape: tuple[int, ...],
        params: tuple[int, ...],
        grid: int,
        threads: int,
        *,
        tile: int,
    ) -> None:
        grant: int = int(source.split("__maxnreg__(")[1].split(")")[0])
        calls.append((threads // 32, grant))

    class TritonLaunch:
        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            def invoke(*args: Any, num_warps: int, maxnreg: int, **kwargs: Any) -> None:
                calls.append((num_warps, maxnreg))

            return invoke

    if backend == "cuda":
        runtime._cuda_run = cuda_launch
    else:
        (key,) = report["deployment"]["device_regions"][0]["kernels"]
        setattr(runtime, "_kernel_" + key, TritonLaunch())
    for rows in (1, 8, 9, 16, 17, 257, 1):
        team: int = next(b["warps"] for b in buckets if b["limit"] >= rows)
        granted: int | None = target.register_capacity(team)
        assert limits[str(team)] == granted == 8192 // (32 * team)
        model(torch.empty(rows, 257), torch.empty(257, columns))
        assert calls.pop() == (team, granted)


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_below_ptxas_register_floor_keeps_the_reference(
    tmp_path: Path, backend: str
) -> None:
    config: Record = {
        "catalogs": {"architectures": {"sm90": {"max_regs_per_thread_hw": 16}}}
    }
    with use_config(config):
        report: Record = _publish(
            tmp_path,
            expression="torch.softmax(x + x, dim=-1)",
            backend=backend,
            dispatch="static",
        )
    issue: str = _fusion(report)["resource_issue"]
    assert "ABI minimum of 24 registers per thread" in issue
    assert not report["deployment"]["device_regions"]
    assert not report["deployment"]["companions"]


@pytest.mark.parametrize(
    ("backend", "kib", "threads", "expected"),
    [
        # Two 16x16 panels fill exactly 2 KiB; the third KiB is reserved.
        ("triton", 3, 32, 1),
        # CUDA uses eight thread rows. A 24x24 tile is a third candidate
        # beyond the 8x8 and 16x16 cases; 32x32 needs 8 KiB plus reserve.
        ("cuda", 6, 1024, 3),
        ("cuda", 6, 128, 2),
    ],
)
def test_static_and_live_enumerate_the_same_emitter_domain(
    tmp_path: Path, backend: str, kib: int, threads: int, expected: int
) -> None:

    with use_config(
        {
            "catalogs": {
                "devices": {"h100": {"smem_per_sm_kb": kib}},
                "architectures": {"sm90": {"max_threads_per_cta": threads}},
            }
        }
    ):
        target: ConstraintIR = compile_constraints("h100")
        report: Record = _publish(
            tmp_path, backend=backend, dispatch="static", profile={"eager": True}
        )
    (launch,) = _fusion(report)["launches"]
    schedule: Record = launch["schedule"]
    assert schedule["domain"]["candidates"] == expected
    assert schedule["domain"]["max_warps"] == threads // 32
    compiled: engine.Compilation = _live_gemm(target, backend, "fp32", 256, 1024, 64)
    (decision,) = compiled.decisions
    assert decision.schedule == schedule
    (variant,) = decision.variants
    tile: Record = next(b for b in schedule["buckets"] if b["limit"] >= 256)
    assert (variant.block, variant.warps) == (tile["block"], tile["warps"])
    if backend == "triton":
        assert (
            variant.block,
            schedule["columns"],
            schedule["depth"],
            schedule["stages"],
        ) == (16, 16, 16, 1)
    else:
        assert variant.block in range(8, min(threads // 8, 24) + 1, 8)


@pytest.mark.parametrize(("kib", "rows"), [(3, [16]), (4, [16, 32])])
def test_one_more_kib_changes_the_open_shape_optimum(
    tmp_path: Path, kib: int, rows: list[int]
) -> None:
    # N=K=16 fixes the column panel and reduction step. A 16x16 RHS
    # consumes 1 KiB, and the reservation takes another KiB. Each free
    # KiB buys 16 more LHS rows. No timing is available for symbolic M,
    # so the least panel traffic per dot wins for the open tail.
    with use_config(
        {"catalogs": {"architectures": {"sm90": {"max_threads_per_cta": 32}}}}
    ):
        report: Record = _publish(
            tmp_path,
            rows="M",
            width=16,
            columns=16,
            backend="triton",
            profile={"smem_per_sm_kb": kib},
        )
    (launch,) = _fusion(report)["launches"]
    schedule: Record = launch["schedule"]
    assert schedule["domain"]["scope"] == "open"
    assert schedule["domain"]["candidates"] == len(rows)
    assert (schedule["columns"], schedule["depth"], schedule["stages"]) == (16, 16, 1)
    assert [b["block"] for b in schedule["buckets"]] == rows
    assert report["deployment"]["device_regions"]


def test_precomputed_and_inlined_inputs_bound_different_stage_counts(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "module.py"
    model.write_text(
        "import torch\nclass Gate(torch.nn.Module):\n"
        "    def forward(self, x, a, b, y):\n"
        "        h = torch.relu(x + a + b)\n"
        "        return torch.relu(h @ y)\n",
        encoding="utf-8",
    )
    config: Record = {
        "catalogs": {"architectures": {"sm90": {"max_threads_per_cta": 32}}}
    }
    with use_config(config):
        report: Record = compile_files(
            model,
            stage="optimize",
            entry="Gate",
            backend="triton",
            inputs={"x": [16, 1024], "a": [16, 1024], "b": [16, 1024], "y": [1024, 16]},
            semantics="numerical",
            objective="memory",
            gpu="h100",
            profile={"smem_per_sm_kb": 5},
        )
    plans: dict[str, Record] = {
        row["name"]: row["launches"][-1]
        for choice in report["optimization"]["functions"][0]["gpu_choices"]
        for row in choice["alternatives"]
        if row["name"] in {"materialize", "tile_recompute"}
    }
    # The output is a single 16x16 tile. With 4 KiB usable and one
    # warp, either depth 16 or 32 fits one stage. A second stage at
    # depth 16 fits for materialized h, but staging three LHS inputs
    # before computing h requires more than the remaining storage.
    plain: Record = plans["materialize"]["schedule"]
    fused: Record = plans["tile_recompute"]["schedule"]
    assert plain["domain"]["candidates"] == 3
    assert fused["domain"]["candidates"] == 2
    assert plans["tile_recompute"]["tile_prelude"]
    assert fused["stages"] == 1


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_open_shape_does_not_bypass_physical_limits(
    tmp_path: Path, backend: str
) -> None:
    # With all shared memory reserved, no staged tile can run. Unknown
    # pricing for a symbolic batch leaves that physical fact unchanged.
    report: Record = _publish(
        tmp_path, rows="M", backend=backend, profile={"smem_per_sm_kb": 1}
    )
    assert _fusion(report)["resource_issue"]
    assert not report["deployment"]["device_regions"]
    assert not report["deployment"]["companions"]
    assert "return torch.relu(x @ y)" in (tmp_path / "export/net.py").read_text()


@pytest.mark.parametrize(("dtype", "element"), [("fp32", 4), ("fp16", 2), ("bf16", 2)])
@pytest.mark.parametrize("frontend", ["catalog", "profile", "sparse"])
def test_storage_quote_does_not_pack_generated_panels(
    tmp_path: Path, dtype: str, element: int, frontend: str
) -> None:
    # A one-byte price for off-chip traffic still launches a real dense
    # floating-point kernel. Exactly one stage fits beside the SM reservation.
    config: Record | Path = {}
    kib: int = 3 if dtype == "fp32" else 2
    profile: Record = {"smem_per_sm_kb": kib}
    if frontend == "catalog":
        config = {
            "catalogs": {
                "formats": {dtype: {"storage_bytes": 1, "activation_bytes": 1}}
            }
        }
    elif frontend == "sparse":
        # A packed half-byte transfer keeps its exact logical price,
        # independently of the dense emitter and legacy integer display.
        config = tmp_path / "sparse.toml"
        config.write_text(
            "version = 1\n[catalogs.devices.h100]\nsparse_24_multiplier = 2.0\n"
            f"[catalogs.formats.{dtype}]\nstorage_bytes = 0.5\n"
            "activation_bytes = 0.5\npacked = true\nsparse = true\n",
            encoding="utf-8",
        )
    else:
        profile["element_bytes"] = 1
    with use_config(config):
        report: Record = _publish(
            tmp_path, dtype=dtype, backend="triton", dispatch="static", profile=profile
        )
    candidate: Record = _fusion(report)
    target: Record = report["deployment"]["target"]
    assert target["element_bytes"] == 1
    logical: float = 0.5 if frontend == "sparse" else 1.0
    assert target["weight_storage_bytes"] == target["activation_bytes"] == logical
    assert candidate["cost"]["bytes"] == logical * (256 * 1024 + 1024 * 64 + 256 * 64)
    (launch,) = candidate["launches"]
    schedule: Record = launch["schedule"]
    assert schedule["stages"] == 1
    scratch: int = _scratch(schedule, 256, element)
    assert candidate["cost"]["scratch"] == scratch == (kib - 1) * 1024
    (companion,) = (tmp_path / "export").glob("_proofline_gpu*.py")
    helper: str = companion.read_text(encoding="utf-8")
    assert "num_stages=1," in helper
    assert f"tl.cdiv(k, {schedule['depth']})" in helper


def test_static_bf16_on_sm70_preserves_the_original_call(tmp_path: Path) -> None:
    report: Record = _publish(
        tmp_path, gpu="v100", dtype="bf16", backend="triton", dispatch="static"
    )
    assert _fusion(report)["resource_issue"]
    assert not report["deployment"]["device_regions"]
    assert "return torch.relu(x @ y)" in (tmp_path / "export/net.py").read_text()


def test_architecture_can_supply_an_omitted_device_vendor(tmp_path: Path) -> None:
    config: Record = {
        "catalogs": {"devices": {"lab": {"extends": "h100", "vendor": "unknown"}}}
    }
    with use_config(config):
        report: Record = _publish(tmp_path, gpu="lab", backend="triton")
    assert report["deployment"]["target"]["vendor"] == "nvidia"
    assert _fusion(report)["launches"][0]["schedule"]["domain"]["candidates"] > 0
    assert report["deployment"]["device_regions"]


def _cuda_grid(tmp_path: Path, *, expected_shared: int = 0) -> Any:
    # Drive the actual emitted grid right up to the driver boundary.
    scope: Record = runpy.run_path(str(tmp_path / "export/net.py"))
    runtime: Any = scope["_proofline_gpu"]

    def capture(
        source: str,
        args: tuple[Any, ...],
        shape: tuple[int, ...],
        params: tuple[int, ...],
        grid: int,
        threads: int,
        *,
        tile: int = 0,
        shared_bytes: int = 0,
    ) -> tuple[int, int, int]:
        assert shared_bytes == expected_shared
        return grid, threads, tile

    runtime._cuda_run = capture
    model: Any = scope["Gate"]().eval()
    return model


def test_cuda_static_shared_arrays_bound_the_nonbinary_edge(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    # Two TILE² FP32 static arrays have a 48 KiB ABI ceiling even when
    # the physical device offers more opt-in dynamic storage. Among
    # multiples of eight, 72 fits and 80 exceeds that ceiling.
    report: Record = _publish(
        tmp_path, rows="M", width=72, columns=72, backend="cuda", dispatch="static"
    )
    (launch,) = _fusion(report)["launches"]
    schedule: Record = launch["schedule"]
    assert schedule["domain"]["candidates"] == 9
    model: Any = _cuda_grid(tmp_path)
    edges: set[int] = {1, 24, 72, 144}
    for bucket in schedule["buckets"][:-1]:
        edges.update((bucket["limit"], bucket["limit"] + 1))
    for rows in sorted(edges):
        grid, threads, tile = model(torch.empty(rows, 72), torch.empty(72, 72))
        assert tile == next(
            b["block"] for b in schedule["buckets"] if b["limit"] >= rows
        )
        assert threads == 8 * tile
        assert grid == ((rows + tile - 1) // tile) * ((72 + tile - 1) // tile)
        assert tile in range(8, 73, 8)


@pytest.mark.parametrize(
    ("expression", "cap"),
    [
        ("torch.relu(x @ y)", 128),
        ("torch.relu(x + x)", 128),
        ("torch.softmax(x + x, dim=-1)", 64),
    ],
)
def test_cuda_launch_threads_follow_the_configured_architecture(
    tmp_path: Path, expression: str, cap: int
) -> None:
    torch: Any = pytest.importorskip("torch")
    config: Path = tmp_path / "machine.toml"
    config.write_text(
        f"version = 1\n[catalogs.architectures.sm90]\nmax_threads_per_cta = {cap}\n",
        encoding="utf-8",
    )
    with use_config(config):
        report: Record = _publish(
            tmp_path, expression=expression, backend="cuda", dispatch="static"
        )
    row_bytes: int = (
        _fusion(report)["cost"]["scratch"] if "softmax" in expression else 0
    )
    model: Any = _cuda_grid(tmp_path, expected_shared=row_bytes)
    grid, threads, tile = model(torch.empty(256, 1024), torch.empty(1024, 64))
    assert 0 < threads <= cap
    (launch,) = _fusion(report)["launches"]
    if "@" in expression:
        assert launch["schedule"]["domain"]["max_warps"] == cap // 32
        assert threads == 8 * tile
        assert grid == (256 // tile) * (64 // tile)
        assert _fusion(report)["cost"]["scratch"] == 2 * tile * tile * 4
    elif "softmax" in expression:
        assert grid == 256  # One CTA visits all 1024 elements of each row.
    else:
        assert grid * threads == 256 * 1024


@pytest.mark.parametrize("width", [128, 960, 961, 1025, "N"])
def test_cuda_softmax_streams_past_the_resident_row_limit(
    tmp_path: Path, width: int | str
) -> None:
    # The CTA reservation leaves 4 KiB usable. A 1025-element FP32
    # row cannot fit even without partials, but a chunk can. Verify both
    # sides of the old 960-float cutoff in the same constrained machine.
    report: Record = _publish(
        tmp_path,
        expression="torch.softmax(x + x, dim=-1)",
        width=width,
        backend="cuda",
        dispatch="multiversion" if width == "N" else "static",
        profile={"smem_per_sm_kb": 5},
    )
    assert report["deployment"]["device_regions"]
    candidate: Record = _fusion(report)
    schedule: Record = candidate["launches"][0]["schedule"]
    assert schedule["buckets"][-1]["limit"] >= 128256
    if isinstance(width, int):
        row: Record = schedule["row"]
        assert row["width"] == width
        assert row["streaming"] == (width > row["block"])
        assert row["chunks"] == (width + row["block"] - 1) // row["block"]
        assert row["shared_bytes"] == candidate["cost"]["scratch"] <= 4096
        if width == 1025:
            assert row["streaming"] and row["input_passes"] > 1
        if width == 128:
            assert not row["streaming"] and row["input_passes"] == 1
            # x + x reuses a single loaded value. One load and one
            # store per element; the resident row avoids a second read.
            assert row["requested_bytes"] == 256 * width * 4 * 2


@pytest.mark.parametrize("rows", [257, "M"])
def test_cuda_one_accumulator_tile_under_a_64_thread_limit(
    tmp_path: Path, rows: int | str
) -> None:
    config: Record = {
        "catalogs": {"architectures": {"sm90": {"max_threads_per_cta": 64}}}
    }
    with use_config(config):
        report: Record = _publish(
            tmp_path,
            rows=rows,
            backend="cuda",
            dispatch="static",
            profile={"smem_per_sm_kb": 3},
        )
    (launch,) = _fusion(report)["launches"]
    schedule: Record = launch["schedule"]
    assert {(b["block"], b["warps"]) for b in schedule["buckets"]} == {(8, 2)}
    (region,) = report["deployment"]["device_regions"]
    assert any(line.endswith(".tile=8x2") for line in region["folded"])


@pytest.mark.parametrize("kib", [1.5, 1.625])
def test_late_cuda_transpose_keeps_tile_inside_resource_budget(
    tmp_path: Path, kib: float
) -> None:
    source: Path = tmp_path / "transposed.py"
    source.write_text(
        "import torch\nclass View(torch.nn.Module):\n"
        "    def forward(self, x, y):\n        return torch.relu(x.T @ y)\n"
    )
    with use_config(
        {"catalogs": {"architectures": {"sm90": {"max_threads_per_cta": 64}}}}
    ):
        report: Record = compile_files(
            source,
            stage="optimize",
            entry="View",
            gpu="h100",
            backend="cuda",
            dispatch="static",
            objective="memory",
            semantics="numerical",
            inputs={"x": [1024, 256], "y": [1024, 64]},
            profile={"smem_per_sm_kb": kib},
            emit_source=tmp_path / "export",
        )
    (region,) = report["deployment"]["device_regions"]
    assert "x0.strides=(1, 256)" in region["folded"]
    (launch,) = _fusion(report)["launches"]
    block: int = next(
        b["block"] for b in launch["schedule"]["buckets"] if b["limit"] >= 256
    )
    assert any(
        line.endswith(f".tile={block}x{block // 4}") for line in region["folded"]
    )
    (companion,) = (tmp_path / "export").glob("_proofline_gpu*.py")
    helper: str = companion.read_text(encoding="utf-8")
    # The LHS view is discovered after selection. Reserve first, then
    # charge the padded pitch only when it fits the selected CTA.
    assert block == 8
    assert ("a[TILE][TILE + 32/TILE]" in helper) == (kib == 1.625)
    assert "a[tx][y]" in helper


def test_triton_uses_one_warp_when_shared_storage_is_reserved(
    tmp_path: Path,
) -> None:
    report: Record = _publish(
        tmp_path,
        expression="torch.softmax(x + x, dim=-1)",
        backend="triton",
        dispatch="static",
        profile={"smem_per_sm_kb": 1},
    )
    candidate: Record = _fusion(report)
    (launch,) = candidate["launches"]
    schedule: Record = launch["schedule"]
    assert schedule["adjustment"] == "smem"
    assert all(bucket["warps"] == 1 for bucket in schedule["buckets"])
    assert candidate["cost"]["scratch"] == 0
    (region,) = report["deployment"]["device_regions"]
    block: int = schedule["row"]["block"]
    assert any(fact.endswith(f".tile={block}x1") for fact in region["folded"])


def test_dynamic_buckets_run_within_the_same_physical_budget(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    report: Record = _publish(
        tmp_path, rows="M", backend="triton", profile={"smem_per_sm_kb": 17}
    )
    (launch,) = _fusion(report)["launches"]
    schedule: Record = launch["schedule"]
    assert schedule["domain"]["scope"] == "open"
    expected: list[str] = []
    for rows in (11, 43):
        bucket: Record = next(b for b in schedule["buckets"] if b["limit"] >= rows)
        block: int = bucket["block"]
        assert _scratch(schedule, rows, 4) <= 16 * 1024
        expected.append(f"{block}x{bucket['warps']}")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
torch.manual_seed(1001)
module = runpy.run_path(sys.argv[1])
model = module["Gate"]().eval()
with torch.no_grad():
    for m, tile in zip((11, 43), sys.argv[2:], strict=True):
        x, y = torch.randn(m, 53), torch.randn(53, 61)
        torch.testing.assert_close(model(x, y), torch.relu(x @ y), atol=1e-5, rtol=1e-5)
        site, = module["_proofline_gpu"].proofline_dispatch_stats().values()
        assert site["last"] == "triton_interpreter:graph:" + tile, site
""",
            str(tmp_path / "export/net.py"),
            *expected,
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_direct_symbolic_pointwise_uses_physical_buckets(
    tmp_path: Path, backend: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
    with use_config(
        {"catalogs": {"architectures": {"sm90": {"max_threads_per_cta": 96}}}}
    ):
        report: Record = _publish(
            tmp_path,
            rows="M",
            width=8,
            expression="torch.relu(x+x)",
            backend=backend,
            dispatch="static",
        )
    schedule: Record = _fusion(report)["launches"][0]["schedule"]
    assert schedule["domain"]["scope"] == "open"
    assert schedule["domain"]["max_warps"] == 3
    buckets: list[Record] = schedule["buckets"]
    assert len(buckets) > 1
    scope: Record = runpy.run_path(str(tmp_path / "export/net.py"))
    runtime: Any = scope["_proofline_gpu"]
    model: Any = scope["Gate"]().eval()
    calls: list[tuple[int, int, int]] = []

    def cuda_launch(
        source: str,
        args: tuple[Any, ...],
        shape: tuple[int, ...],
        params: tuple[int, ...],
        grid: int,
        threads: int,
    ) -> None:
        calls.append((grid, threads, threads // 32))

    class TritonLaunch:
        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            def invoke(*args: Any, BLOCK: int, num_warps: int, **kwargs: Any) -> None:
                calls.append((grid[0], BLOCK, num_warps))

            return invoke

    if backend == "cuda":
        runtime._cuda_run = cuda_launch
    else:
        (key,) = report["deployment"]["device_regions"][0]["kernels"]
        setattr(runtime, "_kernel_" + key, TritonLaunch())
    # Cross every transition with a nontrivial trailing axis. A grid
    # indexed by row count instead of flattened elements would disagree.
    cases: set[int] = {1, 257}
    for bucket in buckets[:-1]:
        cases.update((bucket["limit"] // 8, bucket["limit"] // 8 + 1))
    for rows in sorted(cases):
        elements: int = rows * 8
        selected: Record = next(b for b in buckets if b["limit"] >= elements)
        block, warps = selected["block"], selected["warps"]
        model(torch.empty(rows, 8), torch.empty(8, 64))
        assert calls.pop() == ((elements + block - 1) // block, block, warps)
        (stats,) = runtime.proofline_dispatch_stats().values()
        assert stats["last"].endswith(f":{block}x{warps}")


def test_direct_symbolic_pointwise_values_and_gradients(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    # Keep one symbolic launch domain, but vary whether the second input
    # spans a middle broadcast or takes part in the backward pass.
    inputs: dict[str, list[int | str]] = {"x": [1, "M", 3, 8], "t": [1, "M", 1, 8]}
    source: Path = tmp_path / "source" / "net.py"
    source.parent.mkdir()
    source.write_text(
        "import torch\n"
        "class Gate(torch.nn.Module):\n"
        "    def forward(self, x, t):\n"
        "        return torch.relu(x * t)\n",
        encoding="utf-8",
    )
    exports: list[str] = []
    for training in (False, True):
        output: Path = tmp_path / ("train" if training else "broadcast")
        if training:
            inputs["t"] = inputs["x"]
        report: Record = compile_files(
            source,
            stage="optimize",
            entry="Gate",
            inputs=inputs,
            gpu="h100",
            backend="triton",
            semantics="numerical",
            objective="memory",
            instrument_dispatch=True,
            dispatch="static",
            emit_source=output,
            training=training,
        )
        schedule: Record = _fusion(report)["launches"][0]["schedule"]
        expected: list[str] = []
        for m in (1, 5, 37):
            bucket: Record = next(
                b for b in schedule["buckets"] if b["limit"] >= 24 * m
            )
            expected.append(f"{bucket['block']}x{bucket['warps']}")
        exports.extend((str(output / "net.py"), *expected))
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
torch.manual_seed(3070)
for train, start in ((False, 1), (True, 5)):
    scope = runpy.run_path(sys.argv[start])
    gate = scope["Gate"]().train(train)
    for m, tile in zip((1, 5, 37), sys.argv[start+1:start+4], strict=True):
        x = torch.randn(1, m, 3, 8, requires_grad=train)
        t = torch.randn(1, m, 3 if train else 1, 8, requires_grad=train)
        result = gate(x, t)
        expected = torch.relu(x * t)
        torch.testing.assert_close(result, expected)
        if train:
            torch.testing.assert_close(torch.autograd.grad(result.sum(), (x, t)),
                                       torch.autograd.grad(expected.sum(), (x, t)))
        site, = scope["_proofline_gpu"].proofline_dispatch_stats().values()
        label = "autograd" if train else "graph"
        assert site["last"] == f"triton_interpreter:{label}:{tile}", site
""",
            *exports,
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
