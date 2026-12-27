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
    target: ConstraintIR = compile_constraints(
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
        inputs={"x": [2, *suffix], "r": [2, *suffix], "w": suffix, "b": suffix},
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
