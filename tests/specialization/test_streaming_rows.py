"""A captured logical row survives target selection, export and live dispatch."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from proofline._native import codegen
from proofline.compiler.specialization import Lowered, lower_regions
from proofline.compiler.specialization.capture import capture
from proofline.compiler.specialization.contract import Site
from proofline.config import use_config
from proofline.hardware.constraints import ConstraintIR, compile_constraints

_SOURCE: str = """from torch import nn
import torch.nn.functional as F

class Rows(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm((3, 8195))

    def forward(self, x, y, w, b, branch):
        if branch == 0:
            return F.softmax(x + y, dim=-1)
        if branch == 1:
            return F.rms_norm(x + y, x.shape[-1:], weight=w)
        if branch == 2:
            return F.layer_norm(x + y, (x.size(-1),), w, b)
        if branch == 3:
            return F.layer_norm(x + y, [3, 8195], w, b)
        if branch == 4:
            return self.norm(x + y)
        if branch == 5:
            return F.layer_norm(x + y, x.shape[-2:], w, b)
        if branch == 6:
            return F.layer_norm(x + y, w.shape, w, b)
        return F.layer_norm(input=x + y, normalized_shape=x.size()[-3:])
"""
_SHAPE: tuple[int, ...] = (1, 3, 8195)


def _lower(backend: str, mode: str) -> Lowered:
    owner: torch.nn.Module = torch.nn.Module()
    owner.norm = torch.nn.LayerNorm(list(_SHAPE[-2:]))
    with use_config(
        {
            "catalogs": {
                "architectures": {"sm90": {"max_threads_per_cta": 32}},
                "devices": {"h100": {"smem_per_sm_kb": 3}},
            }
        }
    ):
        target: ConstraintIR = compile_constraints("h100")
    return lower_regions(
        _SOURCE,
        "Rows",
        owner,
        (
            torch.empty(_SHAPE),
            torch.empty(_SHAPE),
            torch.empty(_SHAPE[-2:]),
            torch.empty(_SHAPE[-2:]),
        ),
        target=target,
        backend=backend,
        specialize="aot",
        dynamic=True,
        mode=mode,
        semantics="numerical",
        profile={"shapes": [{"shape": _SHAPE, "reference_us": 100, "kernel_us": 1}]},
    )


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_row_schedule_uses_logical_width_and_physical_chunk(backend: str) -> None:
    program: Lowered = _lower(backend, "inference")
    assert len(program.decisions) == 8
    for i, decision in enumerate(program.decisions):
        assert decision["status"] == "applied", decision
        assert decision["operations"] == ["add"]
        assert decision["kind"] == backend + "_" + (
            "softmax" if i == 0 else "rmsnorm" if i == 1 else "layernorm"
        )
        if i in (3, 4):
            assert decision["normalized_shape"] == [3, 8195]
        elif i != 0:
            assert decision["dynamic_axes"] == (1 if i < 3 else 2 if i < 7 else 3)
        schedule: dict[str, Any] = decision["schedule"]
        row: dict[str, Any] = schedule["row"]
        exact, dynamic = decision["variants"]
        width: int = _SHAPE[-1] if i < 3 else math.prod(_SHAPE[-2:])
        assert row["width"] == width
        assert row["warps"] == exact["warps"] == 1
        assert row["block"] == exact["block"] < width
        assert row["streaming"]
        assert row["chunks"] == math.ceil(width / row["block"])
        assert row["input_passes"] == (2 if backend == "triton" or i == 1 else 3)
        assert row["shared_bytes"] <= schedule["domain"]["max_shared_bytes"]
        assert dynamic["max_width"] == exact["max_width"] == codegen.MAX_ELEMENTS
        assert dynamic["buckets"][-1][0] == codegen.MAX_ELEMENTS
        bucket = next(b for b in dynamic["buckets"] if b[0] >= width)
        assert bucket[1:] == (row["block"], row["warps"])


def test_dynamic_cuda_launcher_passes_width_grid_and_chunk_to_driver() -> None:
    program: Lowered = _lower("cuda", "inference")
    ((helper, kernel),) = program.helpers.items()
    runtime: dict[str, Any] = {}
    exec(compile(kernel, helper, "exec"), runtime)  # noqa: S102
    driver: Mock = Mock()
    runtime["_cuda_run"] = driver
    for branch in (5, 6, 7):
        decision: dict[str, Any] = program.decisions[branch]
        site: Any = runtime["dispatch_" + decision["site"]]
        for suffix in ((3, 5), (5, 4917)):
            axes: tuple[int, ...] = (1, *suffix) if branch == 7 else suffix
            x: torch.Tensor = torch.empty(2, *axes)
            width: int = math.prod(axes)
            path, tile = site._choose(tuple(x.shape), x.numel())
            assert path == "bucket" and tile is not None
            peers: tuple[torch.Tensor, ...] = (
                () if branch == 7 else (torch.empty(axes),) * 2
            )
            site.launcher((x, x, *peers), *tile)
            driver.assert_called_once()
            assert driver.call_args.args[2:] == (tuple(x.shape), (width,), 2, 32)
            expected: int = tile[0] if width > tile[0] else 0
            assert driver.call_args.kwargs == {"tile": expected, "shared_bytes": 0}
            driver.reset_mock()


@pytest.mark.parametrize("mode", ["inference", "training"])
def test_exported_rows_replay_short_wide_and_guarded_suffix(
    tmp_path: Path, mode: str
) -> None:
    pytest.importorskip("triton", minversion="3.3")
    if not hasattr(torch.nn.functional, "rms_norm"):
        pytest.skip("RMSNorm requires PyTorch 2.4+")
    program: Lowered = _lower("triton", mode)
    assert all(d["status"] == "applied" for d in program.decisions), program.decisions
    ((helper, kernel),) = program.helpers.items()
    (tmp_path / "reference.py").write_text(_SOURCE, encoding="utf-8")
    (tmp_path / "candidate.py").write_text(program.source, encoding="utf-8")
    (tmp_path / helper).write_text(kernel, encoding="utf-8")
    replay: Path = tmp_path / "replay.py"
    replay.write_text(
        f"""import torch
import candidate, reference

torch.manual_seed(7)
original = reference.Rows()
model = candidate.Rows()
dispatch = candidate.{Path(helper).stem}
sites = {[d["site"] for d in program.decisions]!r}
training = {mode == "training"}
torch.set_grad_enabled(training)

def run(branch, shape, suffix, path):
    x, y = torch.randn(shape), torch.randn(shape)
    w, b = torch.randn(suffix), torch.randn(suffix)
    args = [t.requires_grad_(training) for t in (x, y, w, b)]
    actual = model(*args, branch)
    expected = original(*args, branch)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    site = getattr(dispatch, "dispatch_" + sites[branch])
    if path in ("weight", "width"):
        assert site.last == "reference:" + path, site.last
        return
    tag = ":autograd:" if training else ":"
    assert site.last.startswith("triton_interpreter" + tag + path + ":"), site.last
    if training:
        grad = torch.randn_like(actual)
        def grads(output, owner):
            return torch.autograd.grad(output, [*args, *owner.parameters()], grad, allow_unused=True)
        torch.testing.assert_close(grads(actual, model), grads(expected, original), atol=1e-4, rtol=1e-4)

for i in range(8):
    run(i, (1, 3, 8195), (8195,) if i < 3 else (3, 8195), "static")
    if i < 3:
        run(i, (2, 17), (17,), "bucket")
        run(i, (1, 16387), (16387,), "bucket")
    else:
        run(i, (2, 3, 8195), (3, 8195), "bucket")
# Dynamic suffixes keep their rank while both trailing dimensions vary.
for i in (5, 6):
    run(i, (1, 5, 4917), (5, 4917), "bucket")
    run(i, (2, 3, 5), (3, 5), "bucket")
# Slicing a rank-one tensor produces only one axis. A new weight rank
# requests different axes, even when the data has the original shape.
run(5, (17,), (17,), "width")
run(6, (1, 3, 8195), (8195,), "weight")
# A three-axis row may vary in extents, input rank and row population.
run(7, (2, 5, 37, 97), (1,), "bucket")
run(7, (2, 2, 3), (1,), "bucket")
# A module hook registered after export must observe the original call.
handle = model.norm.register_forward_hook(lambda m, args, result: result + 7)
x = torch.randn(1, 3, 8195)
torch.testing.assert_close(model(x, x, None, None, 4), original.norm(x + x) + 7)
handle.remove()
# A PyTorch version boundary changes the implicit epsilon. The guard must
# leave this call in Python, even if a hot shape would otherwise match.
site = getattr(dispatch, "dispatch_" + sites[1])
before = site.stats()
dispatch._RMS_OPMATH = not dispatch._RMS_OPMATH
w = torch.randn(8195)
torch.testing.assert_close(model(x, x, w, None, 1), original(x, x, w, None, 1))
assert site.stats() == before
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(replay)],
        env={
            **os.environ,
            "TRITON_INTERPRET": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
        },
        check=True,
    )


@pytest.mark.parametrize(
    "suffix", ["y.shape[-1:]", "x.shape[-2.0:]", "(2, 0)", "(2, 2147483648)"]
)
def test_unresolved_normalization_suffix_keeps_python_call(suffix: str) -> None:
    source: str = f"""import torch.nn.functional as F
class Rows:
    def forward(self, x, y):
        return F.layer_norm(x, {suffix})
"""
    sites: list[Site] = capture(source, "Rows", None)
    assert sites == []


def test_open_suffix_needs_no_example_and_retains_portable_width() -> None:
    source: str = """import torch.nn.functional as F
class Rows:
    def forward(self, x, y):
        return F.layer_norm(x, x.shape[-2:])
"""
    (site,) = capture(source, "Rows", None)
    assert site.kernel.normalized_shape == ()
    assert site.kernel.dynamic_axes == 2
    spec: codegen.KernelSpec = site.kernel.native().spec("cuda", "fp32", "algebraic")
    assert spec.dynamic_axes == 2
    assert codegen.plan_kernel(spec, [5, 2, 4096]).supported
    assert not codegen.plan_kernel(spec, [5, 2, 4097]).supported
    assert not codegen.plan_kernel(spec, [5]).supported
