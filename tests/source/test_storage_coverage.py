"""Memory budgets apply to computations, including across Python bindings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline.source import Backend, compile_files

Record = dict[str, Any]

_MODEL: str = """import torch
from torch import nn

class Feed(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(17, 47)
        self.down = nn.Linear(47, 17)
        self.layers = nn.Sequential(nn.Linear(17, 47), nn.ReLU())

    def forward(self, x):
        {body}
"""


def _plan(
    path: Path, body: str, budget: int = 0, *, backend: Backend = "auto"
) -> Record:
    source: Path = path / "model.py"
    source.write_text(_MODEL.format(body=body), encoding="utf-8")
    report: Record = compile_files(
        source,
        stage="optimize",
        entry="Feed",
        inputs={"x": [53, 17]},
        inference=True,
        backend=backend,
        semantics="numerical",
        memory_budget=budget,
    )
    return report["deployment"]


@pytest.mark.parametrize(
    "body",
    [
        "return torch.relu(self.up(x))",
        "hidden = self.up(x)\n        return torch.relu(hidden)",
        "return torch.relu(self.layers[0](x))",
        "return self.layers(x)",
    ],
)
def test_fusion_subsumes_the_entire_streaming_region(tmp_path: Path, body: str) -> None:
    plan: Record = _plan(tmp_path, body)
    stream: Record = next(d for d in plan["decisions"] if d["rule"] == "row_stream")
    (installed,) = [d for d in plan["decisions"] if d["selected"] != "original"]
    assert stream["alternatives"][0]["peak_bytes"] == 53 * 47 * 4
    assert len(set(stream["origins"])) == 2
    assert set(stream["origins"]) == set(installed["origins"])
    assert len(plan["device_regions"]) == 1
    memory: Record = plan["memory"]
    assert memory["feasible"] and memory["peak_bytes"] == 0
    assert memory["priced_regions"] == 1 and memory["unpriced_regions"] == 0


@pytest.mark.parametrize(
    "body",
    [
        "return self.down(torch.relu(self.up(x)))",
        "h = self.up(x)\n        r = torch.relu(h)\n        return self.down(r)",
    ],
)
def test_partial_fusion_keeps_the_projection_boundary(
    tmp_path: Path, body: str
) -> None:
    plan: Record = _plan(tmp_path, body)
    stream: Record = next(d for d in plan["decisions"] if d["rule"] == "row_stream")
    # Fusing ReLU on either side still leaves a live 53 x 47 matrix.
    # Only the panel implementation shortens its lifetime to one row.
    assert len(set(stream["origins"])) == 3
    assert stream["selected"] == "rows_1"
    selected: Record = next(a for a in stream["alternatives"] if a["name"] == "rows_1")
    memory: Record = plan["memory"]
    assert memory["feasible"] is False
    assert 0 < memory["peak_bytes"] == selected["peak_bytes"] < 53 * 47 * 4
    assert memory["priced_regions"] == 1 and memory["unpriced_regions"] == 0

    # One bridge tensor leaves room for a streamed library implementation.
    # Apply the budget to the whole region, including Python bindings.
    bridge: int = 53 * 47 * 4
    automatic: Record = _plan(tmp_path, body, budget=bridge)
    assert not automatic["device_regions"]
    assert automatic["memory"]["feasible"]
    assert 0 < automatic["memory"]["peak_bytes"] <= bridge
    (installed,) = [
        row for row in automatic["decisions"] if row["selected"] != "original"
    ]
    assert installed["rule"] == "row_stream"
    assert installed["selected"].startswith("rows_")

    # An explicit device provider can consume the activation in a GEMM
    # tile and retire the full stream quote.
    tiled: Record = _plan(tmp_path, body, budget=bridge, backend="triton")
    assert tiled["device_regions"]
    assert tiled["memory"]["feasible"]
    assert tiled["memory"]["peak_bytes"] == bridge
    assert tiled["memory"]["priced_regions"] == 1
