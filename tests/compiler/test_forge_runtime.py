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


def test_live_guard_checks_modules_before_running_any_graph_effect(tmp_path):
    pytest.importorskip("triton")

    class Stateful(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("step", torch.zeros(1))
            self.scale = 2.0
            self.projection = nn.Linear(4, 4)
            self.other = self.projection

        def forward(self, x):
            self.step.add_(1)
            y = self.other(x) * self.scale
            return y - 1 if self.training else y + 1

    model = Stateful().eval()
    x = torch.randn(3, 4)
    report = lower(model, x, dtype="fp32")
    assert report["summary"]["n_triton_kernels"]
    path = tmp_path / "stateful.py"
    path.write_text(report["combined_code"], encoding="utf-8")
    run = runpy.run_path(str(path))["run_fused_module"]

    assert report["module_signature"]
    # Fresh weight values do not invalidate the bound program. Observe
    # admission to a launcher, independently of that launcher's device guard.
    name = "launch_k1_fused_gemm_epilogue"
    launch = run.__globals__[name]
    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return launch(*args, **kwargs)

    run.__globals__[name] = record
    with torch.no_grad():
        model.projection.weight.add_(0.5)
        torch.testing.assert_close(run(model, x), model.other(x) * 2 + 1)
    assert calls == [True]

    # This entry must take eager before the step or a fused leaf is touched.
    def unexpected(*args, **kwargs):
        pytest.fail("A changed module reached a generated launcher")

    for name in tuple(run.__globals__):
        if name.startswith("launch_"):
            run.__globals__[name] = unexpected

    with torch.no_grad():
        model.train()
        torch.testing.assert_close(run(model, x), model.other(x) * 2 - 1)
        model.eval()
        model.scale = 3.0
        torch.testing.assert_close(run(model, x), model.other(x) * 3 + 1)
        model.scale = 2.0
        handle = model.other.register_forward_hook(lambda _m, _args, out: out + 7)
        torch.testing.assert_close(run(model, x), model.other(x) * 2 + 1)
        handle.remove()
        model.other = nn.Linear(4, 4).eval()
        torch.testing.assert_close(run(model, x), model.other(x) * 2 + 1)
        assert model.step.item() == model.step._version == 5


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
