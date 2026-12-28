"""A generated token step and the final prefill query can shrink an inner GEMM."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_decode_generation import _NET

from proofline._native import emission
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.source import compile_files, from_ir

_GATE: str = """class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(16, 39)
        self.up = nn.Linear(16, 39)
        self.down = nn.Linear(39, 16)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

"""


def _gated_decoder(tmp_path: Path) -> Path:
    project: Path = tmp_path / "source"
    project.mkdir()
    model: Path = project / "model.py"
    model.write_text(
        _NET.replace("class Cell(", _GATE + "class Cell(").replace(
            "nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 16))", "Gate()"
        ),
        encoding="utf-8",
    )
    return model


@pytest.mark.parametrize(
    ("strategy", "panels"), [("materialize", 1), ("pack_tile_recompute", 2)]
)
def test_trial_installs_the_requested_frame_in_the_original_decoder(
    tmp_path: Path, strategy: str, panels: int
) -> None:
    model: Path = _gated_decoder(tmp_path)
    image: dict[str, Any] = compile_files(model)
    target: ConstraintIR = compile_constraints(
        "a10g",
        config={"catalogs": {"architectures": {"sm86": {"max_smem_per_cta_kb": 12}}}},
    )
    program: emission.KernelProgram = emission.KernelProgram(
        "gemm", 3, [], transpose_b=True, bias=True
    )
    rows: list[dict[str, Any]] = emission.triton_product_candidates(
        program, target, "fp32", 40, 16, 39, lhs_panels=panels
    )
    site: str = "model.Gate.forward:gpu:6:tile_recompute"
    pin: str = f"product:{site}:{strategy}:6"

    def publish(name: str, trial: str = "") -> dict[str, Any]:
        choices: dict[str, str] = {site: strategy}
        if trial:
            choices[pin] = trial
        plan: dict[str, Any] = from_ir(
            image,
            project_root=model.parent,
            stage="optimize",
            entry="Net",
            inputs={"tokens": {"shape": [8, 5], "dtype": "int64"}},
            semantics="numerical",
            backend="auto",
            frozen=True,
            inference=True,
            constraints=target,
            profile={"choices": choices},
            emit_source=tmp_path / name,
        )
        cut: dict[str, Any] = next(
            c
            for f in plan["optimization"]["functions"]
            for c in f["gpu_choices"]
            if c["id"] == site
        )
        assert cut["decision"]["selected"] == strategy
        route: dict[str, Any] = next(
            a for a in cut["alternatives"] if a["name"] == strategy
        )
        launch: dict[str, Any] = next(l for l in route["launches"] if l["root"] == 6)
        return launch["schedule"]

    def files(name: str) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in (tmp_path / name).glob("*.py")}

    baseline: dict[str, Any] = publish("default")
    assert (
        baseline["domain"]["candidates"]
        == len(rows)
        == len({row["trial"] for row in rows})
    )
    for i, row in enumerate(rows, 1):
        assert row["model_rank"] == i
    first: dict[str, Any] = publish("first", rows[0]["trial"])
    assert first["buckets"] == baseline["buckets"]
    assert files("first") == files("default")
    last: dict[str, Any] = publish("last", rows[-1]["trial"])
    actual: dict[str, Any] = next(b for b in last["buckets"] if b["limit"] >= 40)
    assert (
        actual["block"],
        actual["warps"],
        last["columns"],
        last["depth"],
        last["stages"],
    ) == tuple(rows[-1][k] for k in ("bm", "warps", "bn", "bk", "stages"))
    other: dict[str, Any] = emission.triton_product_candidates(
        program, target, "fp32", 40, 16, 39, lhs_panels=3 - panels
    )[0]
    with pytest.raises(ValueError, match="outside this shape"):
        publish("wrong_panels", other["trial"])


def test_static_packed_tiles_follow_only_selected_row_changes(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    model: Path = _gated_decoder(tmp_path)
    project: Path = model.parent
    targets: list[str] = []
    for cache, rows in (
        ("original", "original"),
        ("compact_kv", "original"),
        ("graph_kv", "original"),
        ("original", "attention_tail"),
    ):
        output: Path = tmp_path / f"{cache}-{rows}"
        plan: dict[str, Any] = compile_files(
            project,
            stage="optimize",
            entry="Net",
            inputs={"tokens": {"shape": [8, 5], "dtype": "int64"}},
            semantics="numerical",
            backend="triton",
            dispatch="static",
            frozen=True,
            instrument_dispatch=True,
            profile={"choices": {"decode_cache": cache, "row_demand": rows}},
            emit_source=output,
        )["deployment"]
        (gate,) = (
            r for r in plan["device_regions"] if r["symbol"] == "model.Gate.forward"
        )
        (launch,) = gate["launches"]
        fixed: bool = cache == rows == "original"
        # Prefill has 8*5 rows. The packed product retains its rectangular
        # N and K panels when M switches between 32 and 16 rows.
        folded: list[str] = [
            fact for fact in gate["folded"] if fact.startswith(launch + ".tile=")
        ]
        assert folded == ([launch + ".tile=32x4"] if fixed else [])
        targets.extend((str(output / model.name), launch))

    # Two blocks and three predictions. A compact cache narrows both
    # blocks after prefill; attention_tail narrows only the final block.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
torch.manual_seed(77)
model = runpy.run_path(sys.argv[1])["Net"]().eval()
tokens = torch.randint(0, 29, (8, 5))
expected = model.generate(tokens, 3)
for path, key, small in zip(sys.argv[2::2], sys.argv[3::2], (0, 4, 4, 3), strict=True):
    scope = runpy.run_path(path)
    deployed = scope["Net"]().eval()
    deployed.load_state_dict(model.state_dict())
    assert torch.equal(deployed.generate(tokens, 3), expected)
    counts = scope["_proofline_gpu"].proofline_dispatch_stats()[key]["counts"]
    assert counts.get("triton_interpreter:graph:16x2", 0) == small, counts
    assert counts["triton_interpreter:graph:32x4"] == 6 - small, counts
""",
            str(model),
            *targets,
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
