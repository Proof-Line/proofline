"""A shared gated layer keeps one physical cut across pricing and execution."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir

Record = dict[str, Any]


@pytest.fixture(scope="module")
def gated(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Record, Record]:
    folder: Path = tmp_path_factory.mktemp("shared-gate")
    root: Path = folder / "source"
    root.mkdir()
    model: Path = root / "network.py"
    model.write_text(
        """from torch import nn
from torch.nn import functional as F

class Gated(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(16, 32, bias=False)
        self.gate = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16, bias=False)

    def forward(self, x):
        a = self.up(x)
        b = self.gate(x)
        return self.down(F.silu(a) * b)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Gated()
        self.b = Gated()

    def forward(self, x, y):
        return self.a(x), self.a(x), self.b(y)
""",
        encoding="utf-8",
    )
    opts: Record = {
        "stage": "optimize",
        "entry": "Model",
        "inputs": {"x": [8, 16], "y": [32, 16]},
        "semantics": "numerical",
        "frozen": True,
        "instrument_dispatch": True,
    }
    image: Record = compile_files(model, stage="compile", project_root=root)
    detached: Record = from_ir(image, **opts)
    automatic: Record = compile_files(model, project_root=root, **opts)
    assert detached["optimization"] == automatic["optimization"]
    # With local assignments the source optimizer can instead select
    # complementary split views and a strided pointwise gate. Pin the
    # compound route when comparing its exact peak and device boundary.
    selected: set[str] = {d["selected"] for d in automatic["deployment"]["decisions"]}
    assert (
        "triton.pack_library_gemm" in selected
        or {"split_views", "triton.fuse"} <= selected
    )
    project: Path = folder / "export"
    report: Record = from_ir(
        image,
        project_root=root,
        emit_source=project,
        **opts,
        profile={
            "choices": {
                "network.Gated.forward:gpu:6:tile_recompute": "pack_library_gemm"
            }
        },
    )
    return model, project / model.name, report, detached


def test_unpriced_work_storage_and_execution_identity(
    gated: tuple[Path, Path, Record, Record],
) -> None:
    _, _, report, detached = gated
    body: Record = next(
        fn
        for fn in detached["optimization"]["functions"]
        if fn["symbol"].endswith("Gated.forward")
    )
    choice: Record = next(
        cut
        for cut in body["gpu_choices"]
        if any("pack" in alt for alt in cut["alternatives"])
    )
    alternatives: dict[str, Record] = {
        alt["name"]: alt for alt in choice["alternatives"]
    }
    tiled: Record = alternatives["pack_tile_recompute"]
    packed: Record = alternatives["pack_library_gemm"]
    # Work is averaged over 3 calls, snapshots belong to 2 receivers and
    # the largest of the 3 activations determines temporary storage.
    average_rows: int = (8 + 8 + 32) // 3
    snapshots: int = 2 * (16 + 1) * 64 * 4
    activation: int = 32 * 64 * 4
    assert choice["original"]["work"] == average_rows * (3 * 2 * 16 * 32 + 6 * 32)
    assert choice["original"]["launches"] == 5
    # An explicit custom GEMM can consume the pack itself. The automatic
    # route materializes a compact gate and leaves the final Linear intact.
    assert tiled["cost"]["launches"] == 2
    assert tiled["cost"]["peak_bytes"] == snapshots + activation
    assert packed["cost"]["launches"] == 3
    assert packed["cost"]["retained_bytes"] == snapshots
    assert packed["cost"]["peak_bytes"] == snapshots + activation + activation // 2
    assert choice["decision"]["selected"] == packed["name"]
    deployment: Record = report["deployment"]
    projection: Record = next(
        d
        for d in deployment["decisions"]
        if d["selected"] == "triton.pack_library_gemm"
    )
    assert projection["calls"] == 3 and choice["id"] in projection["choice_ids"]
    assert deployment["memory"]["peak_bytes"] == packed["cost"]["peak_bytes"]
    region: Record = next(
        r for r in deployment["device_regions"] if choice["id"] in r["choice_ids"]
    )
    # Exactly one pointwise launch is surrounded by two library calls.
    producers: set[int] = set(packed["pack"]["projections"])
    performed: set[int] = set(region["performed"])
    assert packed["library"] == [choice["root"]] and packed["library_prefix"] == 0
    assert producers.isdisjoint(performed)
    assert choice["root"] not in performed
    assert producers | performed | {choice["root"]} == set(choice["members"])
    assert len(region["launches"]) == 1
    assert not any(
        d["rule"] == "pack_projections" and d["selected"] != "original"
        for d in deployment["decisions"]
    )


@pytest.mark.parametrize("dispatch", ["multiversion", "static"])
def test_packed_gate_keeps_the_framework_consumer_on_all_three_visits(
    gated: tuple[Path, Path, Record, Record],
    dispatch: str,
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    source, project, _, _ = gated
    if dispatch == "static":
        compile_files(
            source,
            project_root=source.parent,
            entry="Model",
            stage="optimize",
            inputs={"x": [8, 16], "y": [32, 16]},
            semantics="numerical",
            frozen=True,
            dispatch="static",
            gpu="a10g",
            profile={
                "choices": {
                    "network.Gated.forward:gpu:6:tile_recompute": "pack_library_gemm"
                }
            },
            instrument_dispatch=True,
            emit_source=tmp_path,
        )
        project = tmp_path / source.name
    # Two independent edits (split views and a dense tile) can produce
    # numerically correct outputs via fallback while every launch misses.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
torch.set_num_threads(1)
torch.manual_seed(21)
reference = runpy.run_path(sys.argv[1])["Model"]().eval()
module = runpy.run_path(sys.argv[2])
model = module["Model"]().eval()
model.load_state_dict(reference.state_dict(), strict=True)
x, y = torch.randn(8, 16), torch.randn(32, 16)
calls = []
hook = model.a.down.register_forward_hook(lambda *args: calls.append(1))
with torch.inference_mode():
    torch.testing.assert_close(model(x, y), reference(x, y))
    assert len(calls) == 2
    site, = module["_proofline_gpu"].proofline_dispatch_stats().values()
    assert sum(site["counts"].values()) == 3, site
    assert all(key.startswith("triton_interpreter:") for key in site["counts"]), site
    if sys.argv[3] != "static":
        # A changed parameter invalidates the receiver's packed snapshot.
        # A producer hook takes the reference path before the joined call.
        reference.a.up.weight.mul_(2)
        model.a.up.weight.mul_(2)
        for rows in (1, 17, 8):
            v = torch.randn(3, rows, 16)
            torch.testing.assert_close(model.a(v), reference.a(v))
        producer_calls = []
        with model.a.gate.register_forward_hook(lambda *args: producer_calls.append(1)):
            torch.testing.assert_close(model.a(x), reference.a(x))
        assert producer_calls == [1] and len(calls) == 6
hook.remove()
if sys.argv[3] != "static":
    model.train()
    model.a(x).sum().backward()
    reference.a(x).sum().backward()
    for p, q in zip(model.a.parameters(), reference.a.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
""",
            str(source),
            str(project),
            dispatch,
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
