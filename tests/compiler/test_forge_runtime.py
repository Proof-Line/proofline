"""Rebind emitted programs, not the graph that supplied the shape sample."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from proofline import lower_fx_module_to_triton as lower


def _emit(path, model, *args):
    report = lower(model, args, "h100", dtype="fp32")
    (kernel,) = report["kernels"]
    assert kernel["sample_dispatch"]["route"] == "triton"
    path.write_text(report["combined_code"], encoding="utf-8")
    path.with_name(path.stem + "_kernel.py").write_text(
        kernel["triton_code"], encoding="utf-8"
    )


def test_a_late_domain_miss_does_not_replay_effects_or_drop_saved_outputs(tmp_path):
    pytest.importorskip("triton")

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.same = nn.Identity()

        def forward(self, x, y):
            x.add_(1)
            residual = x + y
            return self.same(x), residual, torch.softmax(residual, dim=-1)

    model = Block().eval()
    report = lower(model, (torch.ones(2, 4), torch.ones(2, 4)), dtype="fp32")
    assert "fused_rowwise_reduction" in {k["pattern"] for k in report["kernels"]}
    path = tmp_path / "effects.py"
    path.write_text(report["combined_code"], encoding="utf-8")
    run = runpy.run_path(str(path))["run_fused_module"]
    x = torch.zeros(2, 4)
    y = torch.arange(4.0)
    for call in (1, 2):
        returned, residual, out = run(model, x, y)
        assert returned is x and x._version == call
        assert x.eq(call).all()
        torch.testing.assert_close(residual, x + y)
        torch.testing.assert_close(out, residual.softmax(-1))


def test_all_launchers_check_their_actual_tensor_ports(tmp_path):
    class Add(nn.Module):
        def forward(self, x, y):
            return torch.relu(x + y)

    class Row(nn.Module):
        def forward(self, x):
            return torch.softmax(x, dim=1)

    class Product(nn.Module):
        def forward(self, x, w, residual):
            return x @ w + residual

    x = torch.ones(2, 4)
    _emit(tmp_path / "pw.py", Add(), x, torch.ones(4))
    _emit(tmp_path / "row.py", Row(), x)
    _emit(tmp_path / "mm.py", Product(), torch.ones(2, 16), torch.ones(16, 4), x)
    pytest.importorskip("triton", minversion="3.3")
    # Match the parent Torch even when running against a second installation.
    search = os.pathsep.join([str(tmp_path), str(Path(torch.__file__).parents[1])])
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("forge_runtime_probe.py"))],
        env={**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": search},
        cwd=tmp_path,
        check=True,
    )
