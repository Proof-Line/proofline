"""Exercise generated launchers, independently of CPU group simulation."""

import os
import subprocess
import sys

import pytest
import torch
from torch import nn

from proofline import lower_fx_module_to_triton as lower


def test_stitched_product_and_saved_residual_own_their_outputs(tmp_path):
    pytest.importorskip("triton", minversion="3.3")

    class Block(nn.Module):
        def forward(self, x, w):
            product = x @ w
            residual = product + product
            return product, residual, torch.softmax(residual, dim=-1)

    args = (torch.randn(2, 3, 16), torch.randn(16, 19))
    report = lower(Block(), args, "h100", dtype="fp32")
    assert [k["pattern"] for k in report["kernels"]] == [
        "fused_gemm_epilogue",
        "fused_rowwise_reduction",
    ]
    assert all(k["sample_dispatch"]["route"] == "triton" for k in report["kernels"])
    (tmp_path / "block.py").write_text(report["combined_code"], encoding="utf-8")
    # Triton selects its interpreter on import. Exercise both emitted kernels
    # on a partial tile, not the reference op or the FP32 group simulator.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import torch
from block import run_fused_module
torch.manual_seed(7)
x = torch.randn(2, 3, 16)
w = torch.randn(16, 19) / 4
p = x @ w
r = p + p
expected = (p, r, torch.softmax(r, dim=-1))
out = run_fused_module({}, x, w)
torch.testing.assert_close(out, expected, check_stride=True)
assert [t._base is not None for t in out] == [False, False, False]
assert len({t.data_ptr() for t in out}) == 3
""",
        ],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        cwd=tmp_path,
        check=True,
    )
