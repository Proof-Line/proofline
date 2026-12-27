"""Follow real launch geometry from the physical planner into the published artifact."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.config import use_config
from proofline.source import compile_files

Record = dict[str, Any]


def _publish(
    folder: Path,
    *,
    rows: int | str = 256,
    width: int | str = 1024,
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
            "y": {"shape": [width, 64], "dtype": dtype},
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


@pytest.mark.parametrize("kib", [25, 24, 17, 9])
def test_shared_carveout_reaches_the_emitted_pipeline(tmp_path: Path, kib: int) -> None:
    # Each 32x32x32 FP32 stage holds two 4 KiB panels. Hopper reserves
    # another 1 KiB per CTA. Inspect the emitted helper as well as pricing.
    report: Record = _publish(
        tmp_path, backend="triton", dispatch="static", profile={"smem_per_sm_kb": kib}
    )
    candidate: Record = _fusion(report)
    (launch,) = candidate["launches"]
    schedule: Record = launch["schedule"]
    (region,) = report["deployment"]["device_regions"]
    assert region["providers"] == ["triton"]
    block: int = next(b["block"] for b in schedule["buckets"] if b["limit"] >= 256)
    stages: int = schedule["stages"]
    scratch: int = 4 * (block + schedule["columns"]) * schedule["depth"] * stages
    assert candidate["cost"]["scratch"] == scratch
    assert scratch + 1024 <= kib * 1024
    if kib == 25:
        assert "adjustment" not in schedule
        # Preserve the preferred tile when all three panels fit exactly.
        assert (block, schedule["columns"], schedule["depth"], stages) == (
            32,
            32,
            32,
            3,
        )
    else:
        assert schedule["adjustment"] == ("smem" if kib == 24 else "smem_cta_limit")
    (companion,) = (tmp_path / "export").glob("_proofline_gpu*.py")
    helper: str = companion.read_text(encoding="utf-8")
    assert f"num_stages={stages}," in helper
    assert f"tl.cdiv(k, {schedule['depth']})" in helper
    assert f"tl.cdiv(n, {schedule['columns']})" in helper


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
    kib: int = 9 if dtype == "fp32" else 3
    profile: Record = {"smem_per_sm_kb": kib}
    if frontend == "catalog":
        config = {
            "catalogs": {
                "formats": {dtype: {"storage_bytes": 1, "activation_bytes": 1}}
            }
        }
    elif frontend == "sparse":
        # A packed half-byte quote is rounded up to one byte by the
        # existing source price model, independently of the dense emitter.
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
    assert report["deployment"]["target"]["element_bytes"] == 1
    assert candidate["cost"]["bytes"] == 256 * 1024 + 1024 * 64 + 256 * 64
    (launch,) = candidate["launches"]
    schedule: Record = launch["schedule"]
    block: int = next(b["block"] for b in schedule["buckets"] if b["limit"] >= 256)
    assert schedule["stages"] == 1
    scratch: int = (block + schedule["columns"]) * schedule["depth"] * element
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
    assert _fusion(report)["launches"][0]["schedule"]["stages"] == 3
    assert report["deployment"]["device_regions"]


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
    ) -> tuple[int, int, int]:
        return grid, threads, tile

    runtime._cuda_run = capture
    model: Any = scope["Gate"]().eval()
    grid, threads, tile = model(torch.empty(256, 1024), torch.empty(1024, 64))
    assert 0 < threads <= cap
    (launch,) = _fusion(report)["launches"]
    assert launch["schedule"]["adjustment"] == "thread_hw_limit"
    if "@" in expression:
        assert threads == 8 * tile
        assert grid == (256 // tile) * (64 // tile)
        assert _fusion(report)["cost"]["scratch"] == 2 * tile * tile * 4
    elif "softmax" in expression:
        assert grid == 256  # One CTA visits all 1024 elements of each row.
    else:
        assert grid * threads == 256 * 1024


@pytest.mark.parametrize("width", [960, 961, "N"])
def test_cuda_softmax_accounts_for_both_reduction_buffers(
    tmp_path: Path, width: int | str
) -> None:
    # 5 KiB per SM, minus a 1 KiB reservation and two 32-float partials,
    # leaves room for exactly 960 floats. The final bucket is non-dyadic.
    report: Record = _publish(
        tmp_path,
        expression="torch.softmax(x + x, dim=-1)",
        width=width,
        backend="cuda",
        dispatch="multiversion" if width == "N" else "static",
        profile={"smem_per_sm_kb": 5},
    )
    assert bool(report["deployment"]["device_regions"]) == (width != 961)
    if width == "N":
        (companion,) = (tmp_path / "export").glob("_proofline_gpu*.py")
        helper: str = companion.read_text(encoding="utf-8")
        assert "shape[-1] > 960:" in helper
        assert "shared_bytes=width * 4" in helper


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


@pytest.mark.parametrize("kib", [9, 10])
def test_late_cuda_transpose_keeps_tile_inside_resource_budget(
    tmp_path: Path, kib: int
) -> None:
    source: Path = tmp_path / "transposed.py"
    source.write_text(
        "import torch\nclass View(torch.nn.Module):\n"
        "    def forward(self, x, y):\n        return torch.relu(x.T @ y)\n"
    )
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
    assert any(line.endswith(".tile=32x8") for line in region["folded"])
    (companion,) = (tmp_path / "export").glob("_proofline_gpu*.py")
    helper: str = companion.read_text(encoding="utf-8")
    # 8 KiB for the two panels + 1 KiB reserved. Folding the LHS
    # transpose can only introduce 128 B of padding at the larger cap.
    assert ("a[TILE][TILE + 32/TILE]" in helper) == (kib == 10)
    assert "a[tx][y]" in helper


def test_triton_keeps_a_whole_row_in_one_warp_when_shared_storage_is_reserved(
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
    assert any(fact.endswith(".tile=1024x1") for fact in region["folded"])


def test_dynamic_buckets_run_within_the_same_physical_budget(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    report: Record = _publish(
        tmp_path, rows="M", backend="triton", profile={"smem_per_sm_kb": 17}
    )
    (launch,) = _fusion(report)["launches"]
    schedule: Record = launch["schedule"]
    expected: list[str] = []
    for rows in (11, 43):
        bucket: Record = next(b for b in schedule["buckets"] if b["limit"] >= rows)
        block: int = bucket["block"]
        scratch: int = (
            4 * (block + schedule["columns"]) * schedule["depth"] * schedule["stages"]
        )
        assert scratch <= 16 * 1024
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
