"""Numerical packages compare this invocation, not a compiler-time projection."""

import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest
import torch

from proofline import SemanticInput, compile_ir
from proofline.source import compile_files


def _export(root, *, dtype="fp32", name="checked", **limits):
    model = root / "net.py"
    model.write_text(
        """import torch
from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.empty(16, 16))

    def forward(self, x):
        return torch.relu(x @ self.w)
""",
        encoding="utf-8",
    )
    subject = SemanticInput(
        compile_files(model), entry="Net", inputs=[f"x=2,16:{dtype}"]
    )
    return compile_ir(
        subject,
        "h100",
        dtype=dtype,
        backend="triton",
        semantics="numerical",
        emit_source=root / name,
        **limits,
    )


def test_checked_entry_never_repeats_dynamic_state_lookup(tmp_path):
    class Stateful(dict):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key) * self.reads

    _export(tmp_path)
    run = runpy.run_path(str(tmp_path / "checked/__init__.py"))["run_fused_module"]
    x = torch.ones(2, 16)
    state = Stateful(w=torch.eye(16))
    torch.testing.assert_close(run(state, x), x, rtol=0, atol=0)
    assert state.reads == 1


def test_package_pins_numerical_limits_and_checks_each_result(tmp_path):
    pytest.importorskip("triton", minversion="3.3")
    plan = _export(tmp_path, atol=0, rtol=0.125)
    manifest = plan["package"]
    assert manifest["replacement"] == {
        "mode": "check_each_call",
        "atol": 0.0,
        "rtol": 0.125,
        "reference": "linked_torch",
        "decision_entry": "run_with_decision",
    }
    assert plan["compile_contract"]["parity"]["status"] == "unmeasured"
    _export(tmp_path, name="strict", atol=0, rtol=0)
    _export(tmp_path, name="absolute", atol=0.125, rtol=0)
    _export(tmp_path, name="brain", dtype="bf16", atol=0, rtol=0)
    # A standalone consumer has no Proofline dependencies. Select the real
    # interpreter before importing Triton and load the ordinary package entry.
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("checked_package_probe.py"))],
        cwd=tmp_path,
        env={
            **os.environ,
            "TRITON_INTERPRET": "1",
            "PYTHONPATH": os.pathsep.join(
                [str(tmp_path), str(Path(torch.__file__).parents[1])]
            ),
        },
        check=True,
    )
