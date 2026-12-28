"""One analysis pipeline for a live path, its observation and a linked graph."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

import proofline as pl
from proofline.host.frontends import capture_input, trace_input
from proofline.source import from_spec


class Projection(torch.nn.Module):
    calls: int = 0

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(64, 64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        type(self).calls += 1
        return torch.relu(x @ self.weight)


def _definition() -> pl.SemanticInput:
    return pl.SemanticInput(
        from_spec(
            {
                "name": "Projection",
                "inputs": {"x": [32, 64]},
                "parameters": {"weight": [64, 64]},
                "nodes": [
                    {"name": "y", "op": "matmul", "inputs": ["x", "weight"]},
                    {"name": "z", "op": "relu", "inputs": ["y"]},
                ],
            }
        )
    )


def test_shared_stage_cut_and_one_capture_per_comparison() -> None:
    device: pl.ConstraintIR = pl.compile_constraints("h100")
    model: Projection = Projection()
    sample: pl.SemanticInput = capture_input(model, (32, 64), gpu=device, dtype="fp32")
    saved: pl.SemanticInput = pl.SemanticInput(json.loads(json.dumps(sample.document)))
    reports: list[dict[str, Any]] = pl.compare_models(
        [model, sample, saved, _definition()], (32, 64), device
    )
    for report in reports:
        assert report["n_stages"] == 1
        assert report["stages"] == [(264192, 32768)]
        assert report["Q_unfused_MB"] * 1e6 == 49152
        assert report["vs_best"] == 1
    Projection.calls = 0
    rows = pl.compare_hardware(model, (32, 64), [device, "h200", device], dtype="fp32")
    assert Projection.calls == 1
    assert rows[0] == rows[2] and rows[0]["device"] != rows[1]["device"]


def test_private_capture_owns_unreferenced_state_and_replay_views() -> None:
    class WithState(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(8, 8), torch.nn.Linear(8, 16)]
            )
            self.blocks[1].requires_grad_(False)
            self.register_buffer("unused", torch.ones(8, dtype=torch.int64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks[0](x)

    raw = pl.trace_torch_module(WithState(), (2, 8), dtype="bf16")
    original: pl.SemanticInput = trace_input(raw)
    saved: pl.SemanticInput = pl.SemanticInput(original.document)
    raw.graph.nodes[0].attrs["receiver"] = "modified"
    for subject in (original, saved):
        for dtype in ("bf16", "w4a16"):
            dag = subject.dag(dtype)
            assert dag.notes["param_elements"] == 8 * 9 + 16 * 9
            assert dag.notes["trainable_elements"] == 8 * 9
            assert dag.notes["n_blocks"] == 2
            assert dag.notes["linear_widths"] == 8 + 8 + 8 + 16
            assert dag.notes["buffer_bytes"] == 64
            assert dag.notes["batch_size"] == 2
            assert dag.nodes[0].attrs["receiver"] == "blocks.0"
            dag.nodes[0].attrs.clear()
            assert subject.dag(dtype).nodes[0].attrs["receiver"] == "blocks.0"


def test_static_graph_api_does_not_load_torch(tmp_path: Path) -> None:
    document: Path = tmp_path / "model.json"
    document.write_text(json.dumps(_definition().document))
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
from pathlib import Path
import proofline as pl
s=pl.SemanticInput(Path(sys.argv[1]))
c=pl.compile_constraints("h100")
assert pl.analyze(s,None,c)["n_stages"]==1
assert pl.phase_report(s,None,gpu=c)["融合阶段数"]==1
assert pl.microarch_report(s,gpu=c,dtype="fp32")["raw_ops"]==2
assert 'torch' not in sys.modules
""",
            str(document),
        ],
        check=True,
    )


def test_explicit_input_gradient_rebinds_boundary_and_reverse_products() -> None:
    for initial in (False, True):
        sample = capture_input(
            torch.nn.Linear(32, 64, bias=False),
            torch.ones(8, 32),
            gpu="h100",
            dtype="fp32",
            input_requires_grad=initial,
        )
        for subject in (sample, pl.SemanticInput(sample.document)):
            for dtype, width in (("fp32", 4), ("bf16", 2)):
                for requested in (None, True, False):
                    enabled = initial if requested is None else requested
                    dag = subject.dag(dtype, input_requires_grad=requested)
                    node = dag.nodes[0]
                    assert dag.diff_input_bytes == (8 * 32 * width if enabled else 0)
                    assert node.requires_grad_in is enabled
                    assert node.W_bwd_dx == (2 * 8 * 32 * 64 if enabled else 0)
                    assert node.W_bwd_dw == 2 * 8 * 32 * 64
                    assert node.attrs["operand_carries_grad"] == (enabled, True)


def test_gradient_signature_uses_call_order_and_honors_detach() -> None:
    class Pair(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return y.relu() * x.detach()

    sample = capture_input(
        Pair(),
        (torch.ones(8), torch.ones(8)),
        gpu="h100",
        dtype="fp32",
        input_requires_grad=False,
        enable_grad=True,
    )
    for subject in (sample, pl.SemanticInput(sample.document)):
        for dtype, width in (("fp32", 4), ("bf16", 2)):
            for first in (False, True):
                dag = subject.dag(dtype, input_requires_grad=(first, not first))
                assert dag.diff_input_bytes == 8 * width
                assert dag.diff_output_bytes == (0 if first else 8 * width)
                assert dag.nodes[0].requires_grad_in is not first
                assert dag.nodes[1].attrs["operand_carries_grad"] == (not first, False)


def test_direct_and_batched_symbolic_queries_bind_same_axes() -> None:
    subject = pl.SemanticInput(
        from_spec(
            {
                "name": "sequence",
                "inputs": {"x": ["B", "T", 32]},
                "parameters": {"w": [32, 64]},
                "nodes": [{"op": "matmul", "inputs": ["x", "w"], "name": "y"}],
            }
        )
    )
    axes = {"batch_size": 5, "prompt_len": 7}
    direct = pl.analyze(subject, None, "h100", dtype="w4a16", **axes)
    batched = pl.reports_from_dag(subject, ["h100", "h200"], dtype="w4a16", **axes)
    assert direct == batched[0]
    for row in batched:
        assert row["stages"] == [(2 * 35 * 32 * 64, 2 * 35 * (32 + 64) + 32 * 64 / 2)]


def test_packed_fused_stage_uses_its_own_parameter_union() -> None:
    model = torch.nn.Sequential(
        torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.LayerNorm(128)
    )
    raw = pl.trace_torch_module(model, (2, 32, 128), dtype="w4a16")
    sample = trace_input(raw)
    saved = pl.SemanticInput(sample.document)
    for subject in (raw, sample, saved, saved.dag("w4a16")):
        report = pl.report_from_dag(subject, "h100", dtype="w4a16")
        assert [n for _, n in report["stages"]] == [41024, 32896]
        assert report["Q_fused_MB"] * 1e6 == 73920
        assert report["Q_unfused_MB"] * 1e6 == 107200


def test_stage_union_reuses_residual_but_keeps_disjoint_views(tmp_path: Path) -> None:
    from proofline.source import compile_files

    class Residual(Projection):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x @ self.weight) + x

    class Disjoint(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :32] + x[:, 32:]

    class Shared(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(64, 64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ (self.weight @ self.weight)

    path = tmp_path / "cuts.py"
    path.write_text(
        """import torch
from torch import nn
class Residual(nn.Module):
    def __init__(self):
        self.weight = nn.Parameter(torch.ones(64, 64))
    def forward(self, x):
        return (x @ self.weight) + x
class Disjoint(nn.Module):
    def forward(self, x):
        return x[:, :32] + x[:, 32:]
class Shared(nn.Module):
    def __init__(self):
        self.weight = nn.Parameter(torch.ones(64, 64))
    def forward(self, x):
        return x @ (self.weight @ self.weight)
"""
    )
    image = compile_files(path)
    path.unlink()
    for model, fused, eager in (
        (Residual(), [10240], 22528),
        (Disjoint(), [6144], 6144),
        (Shared(), [10240, 16384], 28672),
    ):
        shape = (32, 64)
        sample = capture_input(model, shape, gpu="h100", dtype="w4a16")
        source = pl.SemanticInput(
            image, entry=type(model).__name__, inputs={"x": list(shape)}
        )
        for subject in (sample, pl.SemanticInput(sample.document), source):
            report = pl.report_from_dag(subject, "h100", dtype="w4a16")
            assert [n for _, n in report["stages"]] == fused
            assert report["Q_unfused_MB"] * 1e6 == eager
            assert sum(n.Q_fwd for n in subject.dag("w4a16").nodes) == eager
            # Rebinding to the original arithmetic layout borrows the raw
            # observation. It must keep the same ordered port semantics.
            same = subject.dag("fp16")
            same_report = pl.report_from_dag(subject, "h100", dtype="fp16")
            assert sum(n.Q_fwd for n in same.nodes) == same_report["Q_unfused_MB"] * 1e6
