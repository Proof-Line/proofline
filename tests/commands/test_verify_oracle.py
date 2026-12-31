"""Tests for Agent-ready dynamic verification oracle (`verify_model_equivalence`,
`proofline verify` CLI verb, `proofline_verify` MCP tool, and skill wiring)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main as cli_main
from proofline.commands.subcommands import KNOWN_SUBCOMMANDS
from proofline.graph.certificates import emit_gemm_hk_floor_cert
from proofline.mcp_server import handle_mcp_message


def _mcp_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    )
    assert resp is not None and "result" in resp
    return resp["result"]


def test_verify_registered_in_cli_and_mcp_tools_list() -> None:
    assert "verify" in KNOWN_SUBCOMMANDS
    resp = handle_mcp_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert resp is not None
    tools = resp["result"]["tools"]
    names = [t["name"] for t in tools]
    assert "proofline_verify" in names
    v_tool = next(t for t in tools if t["name"] == "proofline_verify")
    schema = v_tool["inputSchema"]
    choices = [b["if"]["properties"]["action"]["const"] for b in schema["allOf"]]
    assert sorted(choices) == ["cert", "fx", "model", "ops"]


def test_verify_cert_cli_and_mcp_accept_valid_and_reject_forged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = emit_gemm_hk_floor_cert(
        m_mem_bytes=256,
        work_macs=16,
        b_a=4,
        b_b=4,
        b_c=4,
        q_comp_bytes=4224,
        bandwidth_bps=1,
        m=1,
        n=1,
        k=16,
        batch=1024,
        a_shared_batch=True,
        b_shared_batch=True,
        output_materialized=True,
        aliased_ab=False,
        cold_start=True,
    )
    cert_path = tmp_path / "good.json"
    cert_path.write_text(good.to_json(), encoding="utf-8")

    # CLI pass
    cli_main(["verify", "cert", str(cert_path), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["verified"] is True and out["claim_kind"] == "gemm_hk_floor"

    # MCP pass (inline dict + file path)
    res_inline = _mcp_call("proofline_verify", {"action": "cert", "certificate": good.to_dict()})
    assert res_inline["isError"] is False
    assert json.loads(res_inline["content"][0]["text"])["verified"] is True

    res_file = _mcp_call("proofline_verify", {"action": "cert", "certificate": str(cert_path)})
    assert res_file["isError"] is False
    assert json.loads(res_file["content"][0]["text"])["verified"] is True

    # Forged C4 double-broadcast rejected by CLI (exit 1) and MCP (verified=False)
    bad = emit_gemm_hk_floor_cert(
        m_mem_bytes=256,
        work_macs=16384,
        b_a=4,
        b_b=4,
        b_c=4,
        q_comp_bytes=4224,
        bandwidth_bps=1,
        m=1,
        n=1,
        k=16,
        batch=1024,
        a_shared_batch=True,
        b_shared_batch=True,
        output_materialized=True,
        aliased_ab=False,
        cold_start=True,
    )
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(bad.to_json(), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli_main(["verify", "cert", str(bad_path), "--json"])
    assert exc.value.code == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["verified"] is False
    assert any("double-broadcast" in f for f in bad_out["failures"])

    res_bad = _mcp_call("proofline_verify", {"action": "cert", "certificate": bad.to_dict()})
    assert json.loads(res_bad["content"][0]["text"])["verified"] is False


def test_verify_model_equivalence_catches_grad_state_layout_and_aliasing_bugs() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from proofline.compiler.op_contract_probe import verify_model_equivalence

    # 1. Pass case with 4D channels_last stress layout + backward gradients
    class ConvBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 4, kernel_size=3, padding=1)

        def forward(self, x: Any) -> Any:
            return torch.relu(self.conv(x))

    torch.manual_seed(0)
    m_ref = ConvBlock()
    x4 = torch.randn(2, 4, 5, 5)
    rep_ok = verify_model_equivalence(
        m_ref,
        m_ref,
        x4,
        num_calls=2,
        check_backward=True,
        stress_layouts=True,
        eval_mode=False,
    )
    assert rep_ok.passed is True
    assert rep_ok.verdict == "PASS"
    assert set(rep_ok.layouts_tested) == {"original", "noncontig_offset", "channels_last"}
    assert rep_ok.max_fwd_abs_diff == pytest.approx(0.0)
    assert rep_ok.max_grad_abs_diff == pytest.approx(0.0)
    # Compact agent dict must serialize strictly with allow_nan=False
    agent_json = json.dumps(rep_ok.to_agent_dict(), allow_nan=False)
    assert '"verdict": "PASS"' in agent_json

    # 2. GRAD_DRIFT: forward is bit-exact, backward gradient has wrong scale (0.5x)
    class _BadGradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            return x * 2.0

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:
            return grad_out * 1.0  # Bug: should be 2.0!

    class GoodScale(nn.Module):
        def forward(self, x: Any) -> Any:
            return x * 2.0

    class BadGradScale(nn.Module):
        def forward(self, x: Any) -> Any:
            return _BadGradFn.apply(x)

    x2 = torch.randn(4, 6)
    rep_grad = verify_model_equivalence(
        GoodScale(), BadGradScale(), x2, num_calls=1, check_backward=True, eval_mode=False
    )
    assert rep_grad.passed is False
    assert rep_grad.verdict == "GRAD_DRIFT"
    assert rep_grad.max_fwd_abs_diff == pytest.approx(0.0)
    assert rep_grad.max_grad_abs_diff is not None and rep_grad.max_grad_abs_diff > 0.4

    # 3. STATE_DRIFT: call 0 matches, call 1 diverges due to hidden buffer mutation
    class CleanBuf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("scale", torch.ones(1))

        def forward(self, x: Any) -> Any:
            return x * self.scale

    class LeakyBuf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("scale", torch.ones(1))

        def forward(self, x: Any) -> Any:
            y = x * self.scale
            self.scale.add_(0.5)
            return y

    rep_state = verify_model_equivalence(CleanBuf(), LeakyBuf(), x2, num_calls=2)
    assert rep_state.passed is False
    assert rep_state.verdict in ("STATE_DRIFT", "VALUE_DRIFT")
    assert any(f.check == "state_version_delta" for f in rep_state.failures)

    # 4. ALIASING_DRIFT: candidate returns input view instead of fresh copy
    class FreshCopy(nn.Module):
        def forward(self, x: Any) -> Any:
            return x.clone()

    class AliasView(nn.Module):
        def forward(self, x: Any) -> Any:
            return x.view_as(x)

    rep_alias = verify_model_equivalence(FreshCopy(), AliasView(), x2, num_calls=1)
    assert rep_alias.passed is False
    assert rep_alias.verdict == "ALIASING_DRIFT"

    # 5. Stress layout catches candidate assuming contiguous input via `.view(-1)`
    class SafeFlatten(nn.Module):
        def forward(self, x: Any) -> Any:
            return x.reshape(-1) * 2.0

    class UnsafeView(nn.Module):
        def forward(self, x: Any) -> Any:
            return x.view(-1) * 2.0

    rep_stress = verify_model_equivalence(
        SafeFlatten(), UnsafeView(), x2, num_calls=1, stress_layouts=True
    )
    assert rep_stress.passed is False
    assert rep_stress.verdict == "EXCEPTION_MISMATCH"
    assert any(f.layout == "noncontig_offset" for f in rep_stress.failures)


def test_verify_model_cli_and_mcp_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("torch")
    mod_file = tmp_path / "pair_mod.py"
    mod_file.write_text(
        """import torch
import torch.nn as nn

class RefMod(nn.Module):
    def forward(self, x):
        return (x + 1.0) * 2.0

class GoodCand(nn.Module):
    def forward(self, x):
        return x * 2.0 + 2.0

class BadCand(nn.Module):
    def forward(self, x):
        return x * 2.0 + 3.0
""",
        encoding="utf-8",
    )
    ref_spec = f"{mod_file}:RefMod()"
    good_spec = f"{mod_file}:GoodCand()"
    bad_spec = f"{mod_file}:BadCand()"

    # CLI pass
    cli_main([
        "verify", "model", ref_spec, good_spec,
        "--input", "4,8", "--backward", "--stress-layouts", "--json",
    ])
    good_out = json.loads(capsys.readouterr().out)
    assert good_out["passed"] is True and good_out["verdict"] == "PASS"

    # CLI fail (exit 1 + VALUE_DRIFT)
    with pytest.raises(SystemExit) as exc:
        cli_main(["verify", "model", ref_spec, bad_spec, "--input", "4,8", "--json"])
    assert exc.value.code == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["passed"] is False and bad_out["verdict"] == "VALUE_DRIFT"

    # MCP pass
    mcp_res = _mcp_call(
        "proofline_verify",
        {
            "action": "model",
            "baseline": ref_spec,
            "candidate": good_spec,
            "input_spec": "4,8",
            "check_backward": True,
            "stress_layouts": True,
        },
    )
    assert mcp_res["isError"] is False
    mcp_payload = json.loads(mcp_res["content"][0]["text"])
    assert mcp_payload["passed"] is True and mcp_payload["verdict"] == "PASS"


def test_verify_model_rejects_all_calls_raised_by_default() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from proofline.compiler.op_contract_probe import verify_model_equivalence

    class Needs3D(nn.Module):
        def forward(self, x: Any) -> Any:
            return x.transpose(1, 2)

    bad_2d = torch.randn(4, 8)
    rep_fail = verify_model_equivalence(Needs3D(), Needs3D(), bad_2d, num_calls=2)
    assert rep_fail.passed is False
    assert rep_fail.verdict == "ALL_CALLS_RAISED"
    assert rep_fail.checked_calls == 0 and rep_fail.matched_exception_calls == 2

    rep_allow = verify_model_equivalence(
        Needs3D(), Needs3D(), bad_2d, num_calls=2, allow_all_exceptions=True
    )
    assert rep_allow.passed is True and rep_allow.verdict == "PASS"


def test_batched_layernorm_egraph_preserves_batch_bias_shape() -> None:
    from proofline.discovery.egraph import discover_egraph_from_expr

    res = discover_egraph_from_expr(
        "LayerNorm(X, g, b) @ W",
        {
            "X": {"shape": [2, 2, 2]},
            "g": {"shape": [2], "const": True},
            "b": {"shape": [2], "const": True},
            "W": {"shape": [2, 2, 1], "const": True},
        },
        "h100",
        eval_mode=True,
        verify_numeric=True,
    )
    assert res["numerical_equivalence_witness"]["verified"] is True
    terms = res["selected_dag"]["terms"]
    for t in terms:
        if t["op"] == "bias_add":
            bias_term = terms[t["inputs"][1]]
            assert bias_term["shape"] == [2, 1, 1]


def test_roundoff_flash_attention_pv_cast_overflow_and_same_name() -> None:
    from proofline.evidence._fp_bounds import infer_fp_error_bound

    # 1. FP16 FlashAttention must propagate p.to(fp16) PV narrowing error (> 9.173e-5 replay error).
    rep = infer_fp_error_bound(
        "flash_attention",
        dtype="fp16",
        accum_dtype="fp32",
        reduction_len=2,
        head_dim=16,
        input_bound=1.0,
        score_scale=1.0,
        spec_tol={"mode": "allclose", "atol": 2e-5, "rtol": 5e-4},
    )
    assert rep["domain_valid"] is True
    assert rep["max_total_error"] > 9.1731272e-5
    assert rep["tol_status"] == "unproved"

    # 2. Unscaled QK^T overflow before * scale must fail domain validity.
    ovf = infer_fp_error_bound(
        "flash_attention",
        dtype="fp32",
        accum_dtype="fp32",
        reduction_len=2,
        head_dim=32,
        input_bound=float(2**62),
        score_scale=float(2**-125),
    )
    assert ovf["domain_valid"] is False and ovf["may_overflow"] is True
