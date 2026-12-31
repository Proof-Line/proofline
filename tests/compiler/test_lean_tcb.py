"""Tests for Proofline's executable Lean 4 Minimal TCB + Dynamic sigma Dual-Lock."""

from __future__ import annotations

import copy
import operator
import os
import signal
import sys
import time
from typing import Any

import pytest
import torch
import torch.fx as fx
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as torch_ckpt

from proofline.compiler.forge.matmul import verify_gemm_epilogue_plan
from proofline.compiler.fx_rewrites import optimize_fx_module
from proofline.compiler.op_contract_probe import verify_model_equivalence
from proofline.export.checkpoint import verify_checkpoint_plan_tcb
from proofline.tcb.axiom_audit import run_axiom_audit
from proofline.tcb.client import (
    MAX_FRAME_BYTES,
    ProoflineTcbClient,
    check_tcb_request,
    decode_hex_header,
    encode_hex_header,
    find_tcb_binary,
    reset_default_tcb_client,
)
from proofline.tcb.fx_extractor import (
    build_checkpoint_request,
    build_fx_rewrite_request,
    build_matrix_chain_request,
    build_revolve_window_request,
)


def _require_tcb_binary() -> None:
    if find_tcb_binary() is None:
        pytest.skip("proofline-tcb native binary not built (run `python tools/build_lean_tcb.py`)")


# ---------------------------------------------------------------------------
# 1. Framing protocol, honest unavailable degradation, and live opAxiom audit
# ---------------------------------------------------------------------------

def test_hex_framing_roundtrip_and_validation() -> None:
    for n in (0, 1, 4, 255, 4096, MAX_FRAME_BYTES):
        hdr = encode_hex_header(n)
        assert len(hdr) == 9 and hdr.endswith(b":")
        assert decode_hex_header(hdr) == n

    assert decode_hex_header(b"00000004") is None
    assert decode_hex_header(b"0000000g:") is None
    assert decode_hex_header(b"00000004;") is None
    assert decode_hex_header(b"ffffffff:") is None
    with pytest.raises(ValueError):
        encode_hex_header(MAX_FRAME_BYTES + 1)


def test_honest_unavailable_behavior_when_binary_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_default_tcb_client()
    monkeypatch.setenv("PROOFLINE_TCB_BIN", "/nonexistent/path/to/proofline-tcb-missing")
    try:
        assert find_tcb_binary() is None
        v_auto = check_tcb_request("epilogue|1|bias||bias|1", mode="auto")
        assert not v_auto.verified and v_auto.status == "unavailable"

        v_off = check_tcb_request("epilogue|1|bias||bias|1", mode="off")
        assert not v_off.verified and v_off.status == "disabled"

        # GEMM verifier: auto degrades honestly, required fails closed!
        verify_gemm_epilogue_plan(1, ["bias"], [], ["bias"], c_is_fp32=False, mode="auto")
        with pytest.raises(ValueError, match="Lean 4 TCB rejected"):
            verify_gemm_epilogue_plan(1, ["bias"], [], ["bias"], c_is_fp32=False, mode="required")
    finally:
        reset_default_tcb_client()


def test_lean_op_axiom_table_matches_live_pytorch_across_six_layouts() -> None:
    """Every `opAxiom` claim in `proofs/tcb/DagTcb.lean` must hold on live PyTorch."""
    report = run_axiom_audit()
    assert report.checks >= 120
    assert report.passed, f"DagTcb.lean opAxiom drift detected on PyTorch {report.torch_version}: {report.violations}"


# ---------------------------------------------------------------------------
# 2. Framed IPC fault injection & fail-closed recovery against live binary
# ---------------------------------------------------------------------------

def test_framed_client_injection_crash_and_timeout_fail_closed() -> None:
    _require_tcb_binary()
    with ProoflineTcbClient(timeout_ms=1000.0) as cli:
        assert cli.ping()

        # Newline injection inside payload must NOT desync subsequent frames
        v_nl = cli.check("epilogue|1|bias||bias|1\nping")
        assert not v_nl.verified and "illegal_newline" in v_nl.raw_response
        assert cli.ping()

        # Invalid UTF-8 bytes must NOT crash or desync stream
        v_utf = cli.send_raw_bytes(b"\xff\xfe\x80\x81")
        assert not v_utf.verified and "invalid_utf8" in v_utf.raw_response
        assert cli.ping()

        # Kill child mid-session -> automatic respawn and recovery
        old_pid = cli.pid
        assert old_pid is not None and cli._proc is not None
        if os.name == "nt":
            cli._proc.kill()
            cli._proc.wait(timeout=2.0)
        else:
            os.kill(old_pid, signal.SIGKILL)
            time.sleep(0.02)
        v_rec = cli.check("epilogue|1|bias||bias|1")
        assert v_rec.verified and v_rec.recovered_from_fault and cli.respawn_count == 1
        assert cli.pid != old_pid

    # Hanging subprocess -> strict timeout fail-closed
    sleep_cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    with ProoflineTcbClient(sleep_cmd, timeout_ms=80.0) as hung:
        v_to = hung.check("epilogue|1|bias||bias|1")
        assert not v_to.verified and v_to.status == "fault_fail_closed"
        assert "timeout_fail_closed" in v_to.raw_response

    # Immediate exit -> EOF fail-closed
    crash_cmd = [sys.executable, "-c", "raise SystemExit(0)"]
    with ProoflineTcbClient(crash_cmd, timeout_ms=500.0) as dead:
        v_dead = dead.check("epilogue|1|bias||bias|1")
        assert not v_dead.verified and v_dead.status == "fault_fail_closed"


# ---------------------------------------------------------------------------
# 3. End-to-End Real nn.Module FX + Linear Packing + GEMM + Checkpoint TCB
# ---------------------------------------------------------------------------

class _AddZeroRelu(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + 0.0)


class _TransformerCSE(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.norm(x))
        return F.silu(h) + F.silu(h)


class _QKVParallel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(16, 8)
        self.k = nn.Linear(16, 8)
        self.v = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return F.silu(self.q(x)), F.silu(self.k(x)), F.silu(self.v(x))


def test_real_optimize_fx_module_dual_lock_required() -> None:
    _require_tcb_binary()
    torch.manual_seed(0)
    x = torch.randn(4, 16)

    # 1. Valid identity elimination -> Lean verified + dynamic sigma pass
    m1 = _AddZeroRelu().eval()
    opt1, stats1 = optimize_fx_module(m1, x, verify=True, tcb="required")
    assert stats1["zero_identity_eliminated"] >= 1
    assert stats1["tcb_verified"] == 1
    assert stats1["verification_passed"] == 1
    assert verify_model_equivalence(m1, opt1, (x,), num_calls=2).passed

    # 2. Valid Transformer CSE -> Lean verified + dynamic sigma pass
    m2 = _TransformerCSE(16).eval()
    opt2, stats2 = optimize_fx_module(m2, x, verify=True, tcb="required")
    assert stats2["cse_eliminated"] >= 1
    assert stats2["tcb_verified"] == 1
    assert stats2["verification_passed"] == 1

    # 3. Valid 3-way QKV parallel Linear packing -> Lean verified + dynamic sigma pass
    m3 = _QKVParallel().eval()
    opt3, stats3 = optimize_fx_module(m3, x, verify=True, tcb="required")
    assert stats3["fused_shared_input_linear_groups"] == 1
    assert stats3["tcb_verified"] == 1
    assert stats3["verification_passed"] == 1
    assert verify_model_equivalence(m3, opt3, (x,), num_calls=2).passed


def test_lean_tcb_rejects_fx_and_packing_adversarial_rewrites() -> None:
    _require_tcb_binary()
    torch.manual_seed(1)

    # Trap A: Non-contiguous (or transposed) x + 0 -> relu -> view
    class _Orig(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x + 0.0).view(-1)

    class _Opt(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x).view(-1)

    req_ok = build_fx_rewrite_request(
        fx.symbolic_trace(_Orig()),
        fx.symbolic_trace(_Opt()),
        input_contig=[True],
        input_dtypes=[torch.float32],
    )
    assert check_tcb_request(req_ok, mode="required").verified
    req_nc = build_fx_rewrite_request(
        fx.symbolic_trace(_Orig()),
        fx.symbolic_trace(_Opt()),
        input_contig=[False],
        input_dtypes=[torch.float32],
    )
    v_nc = check_tcb_request(req_nc, mode="required")
    assert not v_nc.verified and "layout_contiguity_broken" in v_nc.raw_response

    # Trap B: data_ptr storage-aliasing CSE
    class _PtrOrig(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
            a, b = torch.relu(x), torch.relu(x)
            return a, b, a.data_ptr(), b.data_ptr()

    class _PtrOpt(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
            a = torch.relu(x)
            return a, a, a.data_ptr(), a.data_ptr()

    req_ptr = build_fx_rewrite_request(fx.symbolic_trace(_PtrOrig()), fx.symbolic_trace(_PtrOpt()), input_contig=[True])
    v_ptr = check_tcb_request(req_ptr, mode="required")
    assert not v_ptr.verified and "storage_identity_aliasing_changed" in v_ptr.raw_response

    # Trap C: Embedding(max_norm=1.0) CSE
    class _EmbOrig(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(8, 4, max_norm=1.0)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.emb(idx) + self.emb(idx)

    class _EmbOpt(nn.Module):
        def __init__(self, src: _EmbOrig) -> None:
            super().__init__()
            self.emb = copy.deepcopy(src.emb)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            y = self.emb(idx)
            return y + y

    eo = _EmbOrig()
    req_emb = build_fx_rewrite_request(fx.symbolic_trace(eo), fx.symbolic_trace(_EmbOpt(eo)), input_contig=[True])
    assert not check_tcb_request(req_emb, mode="required").verified

    # Trap D: Unsafe parallel Linear packing into stride() without contiguous/clone(contiguous)
    class _PackOrig(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(8, 3)
            self.w2 = nn.Linear(8, 5)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
            y = self.w1(x)
            return y, y.stride()

    class _PackBad(nn.Module):
        def __init__(self, src: _PackOrig) -> None:
            super().__init__()
            self.w12 = nn.Linear(8, 8)
            with torch.no_grad():
                self.w12.weight.copy_(torch.cat([src.w1.weight, src.w2.weight], dim=0))
                self.w12.bias.copy_(torch.cat([src.w1.bias, src.w2.bias], dim=0))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
            z = self.w12(x)
            y = z[..., :3]
            return y, y.stride()

    po_mod = _PackOrig()
    gm_o = fx.symbolic_trace(po_mod)
    gm_b = fx.symbolic_trace(_PackBad(po_mod))
    req_pk = build_fx_rewrite_request(gm_o, gm_b, kind="linpack_dag", input_contig=[True])
    v_pk = check_tcb_request(req_pk, mode="required")
    assert not v_pk.verified and "packed_split_breaks_stride" in v_pk.raw_response


def test_gemm_epilogue_and_checkpoint_tcb_plus_dynamic_boundary() -> None:
    _require_tcb_binary()

    # GEMM epilogue: valid PR #39 splits pass
    assert verify_gemm_epilogue_plan(1, ["bias", "silu"], [], ["bias", "silu"], c_is_fp32=False, mode="required").verified
    assert verify_gemm_epilogue_plan(1, ["bias"], ["fp8_quant"], ["bias", "fp8_quant"], c_is_fp32=True, mode="required").verified
    assert verify_gemm_epilogue_plan(4, [], ["bias", "fp8_quant"], ["bias", "fp8_quant"], c_is_fp32=True, mode="required").verified

    # GEMM epilogue: unsafe CTA fp8_quant, split_k bias, order swap, FP16 host buffer rejected
    for args in (
        (1, ["bias", "fp8_quant"], [], ["bias", "fp8_quant"], True),
        (4, ["bias"], [], ["bias"], True),
        (1, ["relu", "bias"], [], ["bias", "relu"], True),
        (1, [], ["fp8_quant"], ["fp8_quant"], False),
    ):
        with pytest.raises(ValueError, match="Lean 4 TCB rejected"):
            verify_gemm_epilogue_plan(args[0], args[1], args[2], args[3], c_is_fp32=args[4], mode="required")

    # Checkpoint plan: BN outside span passes; BN inside span & missing guard rejected
    seq_ok = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8), nn.Linear(8, 8))
    guards_ok = [
        "NoTorchFunctionMode", "NoTorchDispatchMode", "NoForwardAD", "NoHooks",
        "SlotExactClass:0:linear", "SubtreeClosedWorld:0", "NoMutableBuffers:0", "NoInplace:0", "NoLazyParams:0",
        "SlotExactClass:2:linear", "SubtreeClosedWorld:2", "NoMutableBuffers:2", "NoInplace:2", "NoLazyParams:2",
    ]
    assert verify_checkpoint_plan_tcb(list(seq_ok), [(0, 1), (2, 3)], guards_ok, mode="required").verified

    seq_bad = nn.Sequential(nn.BatchNorm1d(8), nn.Linear(8, 8))
    guards_bad = [
        "NoTorchFunctionMode", "NoTorchDispatchMode", "NoForwardAD", "NoHooks",
        "SlotExactClass:0:batchnorm", "SubtreeClosedWorld:0", "NoMutableBuffers:0", "NoInplace:0", "NoLazyParams:0",
    ]
    v_bn = verify_checkpoint_plan_tcb(list(seq_bad), [(0, 1)], guards_bad, mode="required")
    assert not v_bn.verified and "impure_slot_in_span" in v_bn.raw_response

    guards_missing = [g for g in guards_ok if g != "NoTorchFunctionMode"]
    v_mg = verify_checkpoint_plan_tcb(list(seq_ok), [(0, 1), (2, 3)], guards_missing, mode="required")
    assert not v_mg.verified and "undischarged_precondition" in v_mg.raw_response

    # Honest Static-vs-Dynamic boundary: post-compile class-dict monkey-patch escapes static TCB,
    # caught by live dynamic autograd sigma check!
    class _PatchedPure(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.fc(x))

    req_mp = build_checkpoint_request(
        [_PatchedPure()],
        [(0, 1)],
        [
            "NoTorchFunctionMode", "NoTorchDispatchMode", "NoForwardAD", "NoHooks",
            "SlotExactClass:0:block", "SubtreeClosedWorld:0", "NoMutableBuffers:0", "NoInplace:0", "NoLazyParams:0",
        ],
        pure_block_types=(_PatchedPure,),
    )
    assert check_tcb_request(req_mp, mode="required").verified  # Static IR cannot observe class-dict patch

    state = [0]

    def _evil_fwd(self: Any, t: torch.Tensor) -> torch.Tensor:
        state[0] += 1
        return torch.sin(t * state[0])

    _PatchedPure.forward = _evil_fwd  # type: ignore[method-assign]
    m_dyn = _PatchedPure()
    x1 = torch.ones(4, 8, requires_grad=True)
    state[0] = 0
    m_dyn(x1).sum().backward()
    g_direct = x1.grad.detach().clone()
    x2 = torch.ones(4, 8, requires_grad=True)
    state[0] = 0
    torch_ckpt(m_dyn, x2, use_reentrant=False).sum().backward()
    g_ckpt = x2.grad.detach().clone()
    assert not torch.allclose(g_direct, g_ckpt, rtol=1e-4, atol=1e-4)  # Dynamic sigma catches it!


def test_matrix_chain_and_revolve_window_tcb_soundness() -> None:
    _require_tcb_binary()

    # Algorithm 5: Matrix-chain reassociation (256x16 @ 16x256 @ 256x16)
    # Left-assoc: 2*256*16*256 + 2*256*256*16 = 4,194,304 FLOPs
    # Right-assoc: 2*16*256*16 + 2*256*16*16 = 262,144 FLOPs (16x cheaper!)
    req_mc_ok = build_matrix_chain_request([256, 16, 256, 16], [0, 1, "*", 2, "*"], [0, 1, 2, "*", "*"])
    v_mc_ok = check_tcb_request(req_mc_ok, mode="required")
    assert v_mc_ok.verified and "flops=4194304->262144" in v_mc_ok.raw_response

    # FLOP regression rejected
    req_mc_reg = build_matrix_chain_request([256, 16, 256, 16], [0, 1, 2, "*", "*"], [0, 1, "*", 2, "*"])
    v_mc_reg = check_tcb_request(req_mc_reg, mode="required")
    assert not v_mc_reg.verified and "flop_regression" in v_mc_reg.raw_response

    # Swapped operand order (non-commutative matmul!) rejected
    req_mc_swap = build_matrix_chain_request([16, 16, 16, 16], [0, 1, "*", 2, "*"], [1, 0, "*", 2, "*"])
    v_mc_swap = check_tcb_request(req_mc_swap, mode="required")
    assert not v_mc_swap.verified and "opt_tree_leaves_mismatch" in v_mc_swap.raw_response

    # Algorithm 6: Revolve recurrent checkpoint window
    full_rec_guards = [
        "NoTorchFunctionMode",
        "NoTorchDispatchMode",
        "NoForwardAD",
        "NoHooks",
        "StepSharedWeights",
        "ZeroClockLeak",
        "NoMutableBuffers",
    ]
    req_rev_ok = build_revolve_window_request(16, 4, [4, 8, 12], "block", full_rec_guards)
    assert check_tcb_request(req_rev_ok, mode="required").verified

    # Exceeds checkpoint budget (3 > 2) rejected
    req_rev_bud = build_revolve_window_request(16, 2, [4, 8, 12], "block", full_rec_guards)
    v_bud = check_tcb_request(req_rev_bud, mode="required")
    assert not v_bud.verified and "checkpoint_budget_exceeded" in v_bud.raw_response

    # Non-monotonic / out-of-bounds boundaries rejected
    req_rev_ord = build_revolve_window_request(16, 4, [8, 4, 12], "block", full_rec_guards)
    assert not check_tcb_request(req_rev_ord, mode="required").verified

    # Impure step (BatchNorm / unknown op) rejected
    req_rev_bn = build_revolve_window_request(16, 4, [4, 8, 12], "batchnorm", full_rec_guards)
    v_bn = check_tcb_request(req_rev_bn, mode="required")
    assert not v_bn.verified and "impure_recurrent_step" in v_bn.raw_response

    # Missing ZeroClockLeak guard rejected
    no_clock = [g for g in full_rec_guards if g != "ZeroClockLeak"]
    req_rev_clk = build_revolve_window_request(16, 4, [4, 8, 12], "block", no_clock)
    v_clk = check_tcb_request(req_rev_clk, mode="required")
    assert not v_clk.verified and "undischarged_recurrent_guard:ZeroClockLeak" in v_clk.raw_response


# ---------------------------------------------------------------------------
# 4. Red-Team Lossless Extraction & Soundness Suite (0 escapes, 0 false rejects)
# ---------------------------------------------------------------------------

def _assert_tcb_rejects_pair(
    orig: nn.Module,
    opt: nn.Module,
    *,
    kind: str = "fx_dag",
    input_contig: list[bool] | None = None,
    input_dtypes: list[torch.dtype | None] | None = None,
    reason_sub: str = "",
) -> None:
    gm_o = fx.symbolic_trace(orig)
    gm_p = fx.symbolic_trace(opt)
    req = build_fx_rewrite_request(
        gm_o, gm_p, kind=kind, input_contig=input_contig, input_dtypes=input_dtypes
    )
    verdict = check_tcb_request(req, mode="required")
    assert not verdict.verified, f"SOUNDNESS ESCAPE: Lean falsely VERIFIED {req}\nverdict={verdict}"
    if reason_sub:
        assert reason_sub in verdict.raw_response, f"Expected {reason_sub!r} in {verdict.raw_response!r}"


def test_redteam_lossless_extraction_and_soundness_suite() -> None:
    """Comprehensive adversarial suite covering every extractor & Lean TCB boundary."""
    _require_tcb_binary()
    torch.manual_seed(42)

    # --- 1. SDPA parameter fidelity (is_causal, attn_mask, scale, enable_gqa, dropout_p) ---
    class _SdpaCausal(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    class _SdpaNonCausal(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, is_causal=False)

    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    assert not torch.allclose(_SdpaCausal()(q, k, v), _SdpaNonCausal()(q, k, v))
    _assert_tcb_rejects_pair(_SdpaCausal(), _SdpaNonCausal(), input_contig=[True, True, True], reason_sub="output_value_mismatch")

    class _SdpaMasked(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m)

    class _SdpaDropMask(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    _assert_tcb_rejects_pair(_SdpaMasked(), _SdpaDropMask(), input_contig=[True, True, True, True])

    class _SdpaScaleA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, scale=0.25)

    class _SdpaScaleB(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, scale=2.0)

    _assert_tcb_rejects_pair(_SdpaScaleA(), _SdpaScaleB(), input_contig=[True, True, True])

    class _SdpaGqaOn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    class _SdpaGqaOff(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=False)

    _assert_tcb_rejects_pair(_SdpaGqaOn(), _SdpaGqaOff(), input_contig=[True, True, True])

    class _SdpaDropCseOrig(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.5) + F.scaled_dot_product_attention(q, k, v, dropout_p=0.5)

    class _SdpaDropCseOpt(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.5)
            return y + y

    _assert_tcb_rejects_pair(_SdpaDropCseOrig(), _SdpaDropCseOpt(), input_contig=[True, True, True])

    # Positive control: positional vs keyword identical SDPA must VERIFY!
    class _SdpaPosCausal(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, None, 0.0, True)

    req_sdpa_eq = build_fx_rewrite_request(
        fx.symbolic_trace(_SdpaCausal()),
        fx.symbolic_trace(_SdpaPosCausal()),
        input_contig=[True, True, True],
    )
    assert check_tcb_request(req_sdpa_eq, mode="required").verified

    # --- 2. GELU approximate, view shape/bitcast, transpose dims, slice, fancy index, stride dim, channels_last ---
    class _GeluNone(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.gelu(x, approximate="none")

    class _GeluTanh(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.gelu(x, approximate="tanh")

    _assert_tcb_rejects_pair(_GeluNone(), _GeluTanh(), input_contig=[True])
    _assert_tcb_rejects_pair(nn.GELU(approximate="none"), nn.GELU(approximate="tanh"), input_contig=[True])

    class _ViewA(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.view(2, 8)

    class _ViewB(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.view(4, 4)

    class _ViewBitcast(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.view(torch.int32)

    _assert_tcb_rejects_pair(_ViewA(), _ViewB(), input_contig=[True])
    _assert_tcb_rejects_pair(_ViewA(), _ViewBitcast(), input_contig=[True])

    class _Tr01(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.transpose(0, 1)

    class _Tr12(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2)

    _assert_tcb_rejects_pair(_Tr01(), _Tr12(), input_contig=[True])

    class _SlA(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :2]

    class _SlB(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, 2:]

    _assert_tcb_rejects_pair(_SlA(), _SlB(), input_contig=[True])

    class _FancyIdxA(nn.Module):
        def forward(self, x: torch.Tensor, i1: torch.Tensor, i2: torch.Tensor) -> torch.Tensor:
            return x[i1]

    class _FancyIdxB(nn.Module):
        def forward(self, x: torch.Tensor, i1: torch.Tensor, i2: torch.Tensor) -> torch.Tensor:
            return x[i2]

    _assert_tcb_rejects_pair(_FancyIdxA(), _FancyIdxB(), input_contig=[True, True, True])

    # Python list fancy indexing `x[[0, 2]]` allocates fresh storage -> CSE MUST be rejected!
    class _ListFancyOrig(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x[[0, 2]], x[[0, 2]]

    class _ListFancyOpt(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = x[[0, 2]]
            return a, a

    _assert_tcb_rejects_pair(_ListFancyOrig(), _ListFancyOpt(), input_contig=[True])

    class _Stride0(nn.Module):
        def forward(self, x: torch.Tensor) -> int:
            return x.stride(0)

    class _Stride1(nn.Module):
        def forward(self, x: torch.Tensor) -> int:
            return x.stride(1)

    _assert_tcb_rejects_pair(_Stride0(), _Stride1(), input_contig=[True])

    class _ContigStd(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.contiguous()

    class _ContigChLast(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.contiguous(memory_format=torch.channels_last)

    _assert_tcb_rejects_pair(_ContigStd(), _ContigChLast(), input_contig=[True])

    # --- 3. Dtype promotion safety (int64 + 0.0 -> float32, bool + 0 -> int64, unknown dtype) ---
    class _AddZeroF(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x + 0.0)

    class _AddZeroI(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x + 0)

    class _ReluOnly(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x)

    _assert_tcb_rejects_pair(_AddZeroF(), _ReluOnly(), input_contig=[True], input_dtypes=[torch.int64])
    _assert_tcb_rejects_pair(_AddZeroI(), _ReluOnly(), input_contig=[True], input_dtypes=[torch.bool])
    _assert_tcb_rejects_pair(_AddZeroF(), _ReluOnly(), input_contig=[True], input_dtypes=[None])
    _assert_tcb_rejects_pair(_AddZeroF(), _AddZeroI(), input_contig=[True], input_dtypes=[torch.int64])

    # Positive control: exact CSE of `x + 0.0` on int64 STILL passes (even though `+ 0.0` cannot be eliminated!)
    class _CseAddZeroOrig(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x + 0.0) + (x + 0.0)

    class _CseAddZeroOpt(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = x + 0.0
            return a + a

    v_cse_i64 = check_tcb_request(
        build_fx_rewrite_request(
            fx.symbolic_trace(_CseAddZeroOrig()),
            fx.symbolic_trace(_CseAddZeroOpt()),
            input_contig=[True],
            input_dtypes=[torch.int64],
        ),
        mode="required",
    )
    assert v_cse_i64.verified and "contract=forward_exact_eval" in v_cse_i64.raw_response

    # --- 4. Output aliasing input/output, output layout degradation, binary mixed layout, dropout CSE ---
    class _RetAddZero(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.0

    class _RetId(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    _assert_tcb_rejects_pair(
        _RetAddZero(), _RetId(), input_contig=[True], input_dtypes=[torch.float32], reason_sub="storage_identity_aliasing_changed"
    )

    class _RetTwoReluOrig(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.relu(x), torch.relu(x)

    class _RetTwoReluOpt(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = torch.relu(x)
            return a, a

    _assert_tcb_rejects_pair(_RetTwoReluOrig(), _RetTwoReluOpt(), input_contig=[True], reason_sub="storage_identity_aliasing_changed")

    # Output layout degradation on transposed input: relu(x.contiguous()) -> relu(x)
    class _ReluContigOrig(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x.contiguous())

    _assert_tcb_rejects_pair(_ReluContigOrig(), _ReluOnly(), input_contig=[False])

    # Binary mixed layout: (b_contig + (x_transposed + 0.0)).view(-1) -> (b_contig + x_transposed).view(-1)
    class _BinMixOrig(nn.Module):
        def forward(self, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return (b + (x + 0.0)).view(-1)

    class _BinMixOpt(nn.Module):
        def forward(self, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return (b + x).view(-1)

    _assert_tcb_rejects_pair(
        _BinMixOrig(),
        _BinMixOpt(),
        input_contig=[True, False],
        input_dtypes=[torch.float32, torch.float32],
        reason_sub="layout_contiguity_broken_at_consumer",
    )

    # Stochastic nn.Dropout CSE MUST be rejected!
    class _DropOrig(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d = nn.Dropout(0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.d(x) + self.d(x)

    class _DropOpt(nn.Module):
        def __init__(self, src: _DropOrig) -> None:
            super().__init__()
            self.d = copy.deepcopy(src.d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.d(x)
            return y + y

    do_m = _DropOrig()
    _assert_tcb_rejects_pair(do_m, _DropOpt(do_m), input_contig=[True])

    # --- 5. Cryptographic weight binding, forged metadata, 3D slice rank trap, bias drop, unpacked outputs ---
    class _TwoLin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(8, 3)
            self.w2 = nn.Linear(8, 5, bias=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return F.silu(self.w1(x)), F.silu(self.w2(x))

    class _ForgedPacked(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w12 = nn.Linear(8, 8)  # Random weights, forged metadata!
            self.w12._proofline_packed_tags = ("w1", "w2")  # type: ignore[attr-defined]

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, b = torch.split(self.w12(x), [3, 5], dim=-1)
            return F.silu(a), F.silu(b)

    class _CorruptBiasPacked(nn.Module):
        def __init__(self, src: _TwoLin) -> None:
            super().__init__()
            self.w12 = nn.Linear(8, 8, bias=True)
            with torch.no_grad():
                self.w12.weight.copy_(torch.cat([src.w1.weight, src.w2.weight], dim=0))
                self.w12.bias.copy_(torch.cat([src.w1.bias, torch.ones(5)], dim=0))  # w2 had no bias, NOT ones!

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, b = torch.split(self.w12(x), [3, 5], dim=-1)
            return F.silu(a), F.silu(b)

    class _GoodMixedBiasPacked(nn.Module):
        def __init__(self, src: _TwoLin) -> None:
            super().__init__()
            self.w12 = nn.Linear(8, 8, bias=True)
            with torch.no_grad():
                self.w12.weight.copy_(torch.cat([src.w1.weight, src.w2.weight], dim=0))
                self.w12.bias.copy_(torch.cat([src.w1.bias, torch.zeros(5)], dim=0))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, b = torch.split(self.w12(x), [3, 5], dim=-1)
            return F.silu(a), F.silu(b)

    class _Ambiguous2DSlicePacked(nn.Module):
        def __init__(self, src: _TwoLin) -> None:
            super().__init__()
            self.w12 = nn.Linear(8, 8, bias=True)
            with torch.no_grad():
                self.w12.weight.copy_(torch.cat([src.w1.weight, src.w2.weight], dim=0))
                self.w12.bias.copy_(torch.cat([src.w1.bias, torch.zeros(5)], dim=0))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.w12(x)
            return F.silu(z[:, :3]), F.silu(z[:, 3:])  # Unsafe on 3D (B, T, 8)!

    tl = _TwoLin()
    _assert_tcb_rejects_pair(tl, _ForgedPacked(), kind="linpack_dag", input_contig=[True], reason_sub="packed_value_mismatch")
    _assert_tcb_rejects_pair(tl, _CorruptBiasPacked(tl), kind="linpack_dag", input_contig=[True], reason_sub="packed_value_mismatch")
    _assert_tcb_rejects_pair(tl, _Ambiguous2DSlicePacked(tl), kind="linpack_dag", input_contig=[True])
    # Positive control: real mixed bias/no-bias packing with zero-padded bias + torch.split(..., dim=-1) VERIFIES!
    assert check_tcb_request(
        build_fx_rewrite_request(fx.symbolic_trace(tl), fx.symbolic_trace(_GoodMixedBiasPacked(tl)), kind="linpack_dag", input_contig=[True]),
        mode="required",
    ).verified

    # Direct-return Linear packing: raw split_slice & `.contiguous()` (aliases at batch=1!) rejected; `.clone(contiguous)` VERIFIES!
    class _TwoLinDirect(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(8, 3)
            self.w2 = nn.Linear(8, 5)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.w1(x), self.w2(x)

    class _DirectContigBad(nn.Module):
        def __init__(self, src: _TwoLinDirect) -> None:
            super().__init__()
            self.w12 = nn.Linear(8, 8)
            with torch.no_grad():
                self.w12.weight.copy_(torch.cat([src.w1.weight, src.w2.weight], dim=0))
                self.w12.bias.copy_(torch.cat([src.w1.bias, src.w2.bias], dim=0))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, b = torch.split(self.w12(x), [3, 5], dim=-1)
            return a.contiguous(), b.contiguous()

    class _DirectCloneGood(nn.Module):
        def __init__(self, src: _TwoLinDirect) -> None:
            super().__init__()
            self.w12 = nn.Linear(8, 8)
            with torch.no_grad():
                self.w12.weight.copy_(torch.cat([src.w1.weight, src.w2.weight], dim=0))
                self.w12.bias.copy_(torch.cat([src.w1.bias, src.w2.bias], dim=0))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, b = torch.split(self.w12(x), [3, 5], dim=-1)
            return a.clone(memory_format=torch.contiguous_format), b.clone(memory_format=torch.contiguous_format)

    tld = _TwoLinDirect()
    _assert_tcb_rejects_pair(tld, _DirectContigBad(tld), kind="linpack_dag", input_contig=[True])
    assert check_tcb_request(
        build_fx_rewrite_request(fx.symbolic_trace(tld), fx.symbolic_trace(_DirectCloneGood(tld)), kind="linpack_dag", input_contig=[True]),
        mode="required",
    ).verified

    # --- 6. Conv2d/LayerNorm/RMSNorm hyperparam swap, get_attr buffer swap, opaque op arg swap ---
    c1 = nn.Conv2d(4, 4, 3, padding=0)
    c2 = nn.Conv2d(4, 4, 3, padding=1)
    with torch.no_grad():
        c2.weight.copy_(c1.weight)
        c2.bias.copy_(c1.bias)
    _assert_tcb_rejects_pair(c1, c2, input_contig=[True])

    ln1 = nn.LayerNorm(8, eps=1e-5)
    ln2 = nn.LayerNorm(8, eps=1e-1)
    with torch.no_grad():
        ln2.weight.copy_(ln1.weight)
        ln2.bias.copy_(ln1.bias)
    _assert_tcb_rejects_pair(ln1, ln2, input_contig=[True])

    class _BufMod(nn.Module):
        def __init__(self, fill: float) -> None:
            super().__init__()
            self.register_buffer("buf", torch.full((4,), fill))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.buf

    _assert_tcb_rejects_pair(_BufMod(1.0), _BufMod(2.0), input_contig=[True])

    class _ClampA(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.clamp(x, 0.0, 1.0)

    class _ClampB(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.clamp(x, -1.0, 1.0)

    _assert_tcb_rejects_pair(_ClampA(), _ClampB(), input_contig=[True])

    class _Soft0(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.softmax(x, dim=0)

    class _SoftLast(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.softmax(x, dim=-1)

    _assert_tcb_rejects_pair(_Soft0(), _SoftLast(), input_contig=[True])

    # Positive control: untouched opaque op downstream of `+0.0` elim VERIFIES (DEP-slot invariance)!
    class _ClampAfterAddZero(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.clamp(torch.relu(x + 0.0), 0.0, 1.0)

    class _ClampAfterRelu(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.clamp(torch.relu(x), 0.0, 1.0)

    assert check_tcb_request(
        build_fx_rewrite_request(
            fx.symbolic_trace(_ClampAfterAddZero()),
            fx.symbolic_trace(_ClampAfterRelu()),
            input_contig=[True],
            input_dtypes=[torch.float32],
        ),
        mode="required",
    ).verified

    # --- 7. Output container skeleton, subclassed/hooked nn.Linear, placeholder sig/defaults, dead effect ---
    class _NestedOut(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            a = torch.relu(x)
            return (a, (a, a))

    class _FlatOut(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            a = torch.relu(x)
            return (a, a, a)

    class _ListOut(nn.Module):
        def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
            a = torch.relu(x)
            return [a, a, a]

    _assert_tcb_rejects_pair(_NestedOut(), _FlatOut(), input_contig=[True], reason_sub="output_container_mismatch")
    _assert_tcb_rejects_pair(_FlatOut(), _ListOut(), input_contig=[True], reason_sub="output_container_mismatch")

    class _EvilLinear(nn.Linear):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) + 1.0

    class _WrapLin(nn.Module):
        def __init__(self, mod: nn.Linear) -> None:
            super().__init__()
            self.fc = mod

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    std_fc = nn.Linear(8, 4)
    evil_fc = _EvilLinear(8, 4)
    hook_fc = copy.deepcopy(std_fc)
    hook_fc.register_forward_hook(lambda m, inp, out: out * 2.0)
    bhook_fc = copy.deepcopy(std_fc)
    bhook_fc.register_full_backward_hook(lambda m, gi, go: gi)
    with torch.no_grad():
        evil_fc.weight.copy_(std_fc.weight)
        evil_fc.bias.copy_(std_fc.bias)
    _assert_tcb_rejects_pair(_WrapLin(std_fc), _WrapLin(evil_fc), input_contig=[True])
    _assert_tcb_rejects_pair(_WrapLin(std_fc), _WrapLin(hook_fc), input_contig=[True])
    _assert_tcb_rejects_pair(_WrapLin(std_fc), _WrapLin(bhook_fc), input_contig=[True])

    class _SigXY(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

    class _SigYX(nn.Module):
        def forward(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return x + y

    _assert_tcb_rejects_pair(_SigXY(), _SigYX(), input_contig=[True, True], reason_sub="input_signature_mismatch")

    class _DeadEffectOrig(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.add_(1.0)
            return torch.relu(x)

    _assert_tcb_rejects_pair(_DeadEffectOrig(), _ReluOnly(), input_contig=[True])

    # --- 8. Strict Lean wire parser fuzzing ---
    malformed_wire_requests = [
        "fx_dag|0:input:x:;;1:relu::0|1|0:input:x:;1:relu::0|1|0=1",
        "fx_dag|0:input:x:;1::tag:0|1|0:input:x:;1::tag:0|1|0=1",
        "fx_dag|0:input:x:;1:add_zero::0,0|1|0:input:x:|0|0=1",
        "fx_dag|0:input:x:;1:relu::0|1|0:input:x:;1:relu::0|1|0=2",
        "linpack_dag|0:input:x:;1:split_slice::0|1|0:input:x:;1:split_slice::0|1|0=1",
        "matrix_chain|4,4,4|0,,1,*|0,1,*",
        "epilogue|1|bias||bias|2",
    ]
    for bad_req in malformed_wire_requests:
        v_bad = check_tcb_request(bad_req, mode="required")
        assert not v_bad.verified, f"Strict wire parser accepted malformed request: {bad_req!r}"


def test_differential_live_pytorch_vs_lean_tcb_zero_escapes() -> None:
    """Differential oracle: whenever two PyTorch graphs differ in output, dtype, stride,
    storage aliasing, or container shape, Lean 4 TCB must NEVER return VERIFIED."""
    _require_tcb_binary()
    torch.manual_seed(123)
    x_4d = torch.randn(1, 2, 4, 8)
    x_2d = torch.randn(4, 8)
    x_int = torch.randint(0, 5, (4, 8), dtype=torch.int64)
    x_t = torch.randn(8, 4).t()

    def _behavior_sig(m: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[Any, ...]:
        clones = tuple(t.detach().clone() for t in inputs)
        in_ptrs = {t.untyped_storage().data_ptr() for t in clones}
        out = m(*clones)
        if isinstance(out, torch.Tensor):
            return (
                "T",
                out.dtype,
                tuple(out.shape),
                tuple(out.stride()),
                out.untyped_storage().data_ptr() in in_ptrs,
                out.detach().float().tolist(),
            )
        if isinstance(out, (tuple, list)):
            ptrs = [o.untyped_storage().data_ptr() for o in out if isinstance(o, torch.Tensor)]
            return (
                type(out).__name__,
                len(out),
                len(set(ptrs)),
                [
                    (o.dtype, tuple(o.shape), tuple(o.stride()), o.untyped_storage().data_ptr() in in_ptrs, o.detach().float().tolist())
                    if isinstance(o, torch.Tensor)
                    else o
                    for o in out
                ],
            )
        return (type(out).__name__, out)

    def _mk_sdpa(causal: bool, scale: float | None) -> nn.Module:
        class _M(nn.Module):
            def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)

        return _M()

    def _mk_clamp(lo: float, hi: float) -> nn.Module:
        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.clamp(x, lo, hi)

        return _M()

    def _mk_view(shape: tuple[int, ...]) -> nn.Module:
        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.view(*shape)

        return _M()

    pairs: list[tuple[str, nn.Module, nn.Module, tuple[torch.Tensor, ...]]] = [
        ("sdpa_causal", _mk_sdpa(True, None), _mk_sdpa(False, None), (x_4d, x_4d, x_4d)),
        ("sdpa_scale", _mk_sdpa(False, 0.5), _mk_sdpa(False, 2.0), (x_4d, x_4d, x_4d)),
        ("clamp_bounds", _mk_clamp(-0.5, 0.5), _mk_clamp(0.0, 1.0), (x_2d,)),
        ("view_shape", _mk_view((2, 16)), _mk_view((8, 4)), (x_2d,)),
        ("gelu_approx", nn.GELU(approximate="none"), nn.GELU(approximate="tanh"), (x_2d,)),
        ("int_add_zero", type("_A", (nn.Module,), {"forward": lambda s, x: x + 0.0})(), type("_B", (nn.Module,), {"forward": lambda s, x: x})(), (x_int,)),
        ("float_alias_in", type("_A", (nn.Module,), {"forward": lambda s, x: x + 0.0})(), type("_B", (nn.Module,), {"forward": lambda s, x: x})(), (x_2d,)),
        ("transposed_contig", type("_A", (nn.Module,), {"forward": lambda s, x: torch.relu(x.contiguous())})(), type("_B", (nn.Module,), {"forward": lambda s, x: torch.relu(x)})(), (x_t,)),
        ("two_relu_alias", type("_A", (nn.Module,), {"forward": lambda s, x: (torch.relu(x), torch.relu(x))})(), type("_B", (nn.Module,), {"forward": lambda s, x: (lambda a: (a, a))(torch.relu(x))})(), (x_2d,)),
        ("tuple_vs_list", type("_A", (nn.Module,), {"forward": lambda s, x: (torch.relu(x),)})(), type("_B", (nn.Module,), {"forward": lambda s, x: [torch.relu(x)]})(), (x_2d,)),
    ]

    for label, m1, m2, inps in pairs:
        sig1 = _behavior_sig(m1, inps)
        sig2 = _behavior_sig(m2, inps)
        assert sig1 != sig2, f"Test setup bug: {label} did not actually differ on PyTorch!"
        req = build_fx_rewrite_request(
            fx.symbolic_trace(m1),
            fx.symbolic_trace(m2),
            input_contig=[bool(t.is_contiguous()) for t in inps],
            input_dtypes=[t.dtype for t in inps],
        )
        verdict = check_tcb_request(req, mode="required")
        assert not verdict.verified, f"DIFFERENTIAL ESCAPE on {label}: Lean verified differing PyTorch graphs!\nreq={req}"


def test_independent_audit_26_adversarial_regressions() -> None:
    """Permanent regression suite covering ALL 26 soundness escapes discovered across
    independent multi-model adversarial audits (read-across-write, full packed producer,
    negative split index, equal-row offsets, conditional contiguous/dropout storage,
    2-arg identity observers, vacuous/one-way/singleton layouts, dead raising ops,
    kw-only bindings, untyped list add, stale tensor_meta, float8, lazy conj,
    channels_last Conv2d, closure cells, private module attrs, dict order, wire schemas,
    output skeleton via extract_fx_dag, placeholder target, and strict request builders)."""
    _require_tcb_binary()
    from torch.fx.passes.shape_prop import ShapeProp
    from proofline.tcb.fx_extractor import build_epilogue_request, extract_fx_dag

    torch.manual_seed(7)

    # 1. Opaque closure identity (`make(1)` vs `make(2)`)
    def _mk_closure(v: int) -> Any:
        def _opaque(x: torch.Tensor) -> torch.Tensor:
            return x + v
        return _opaque

    def _gm_closure(v: int) -> fx.GraphModule:
        g = fx.Graph()
        x = g.placeholder("x")
        g.output(g.call_function(_mk_closure(v), (x,)))
        return fx.GraphModule(nn.Module(), g)

    assert not check_tcb_request(build_fx_rewrite_request(_gm_closure(1), _gm_closure(2), input_contig=[True]), mode="required").verified

    # 2. Dropout vs Dropout2d and inplace Dropout
    class _Wrap(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.m(x)

    _assert_tcb_rejects_pair(_Wrap(nn.Dropout(0.5)), _Wrap(nn.Dropout2d(0.5)))
    _assert_tcb_rejects_pair(_Wrap(nn.Dropout(0.5, inplace=False)), _Wrap(nn.Dropout(0.5, inplace=True)))

    # 3. Private module attribute `_scale`
    class _Priv(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self._scale = scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self._scale

    def _gm_priv(s: float) -> fx.GraphModule:
        root = _Wrap(_Priv(s))
        g = fx.Graph()
        x = g.placeholder("x")
        g.output(g.call_module("m", (x,)))
        return fx.GraphModule(root, g)

    assert not check_tcb_request(build_fx_rewrite_request(_gm_priv(2.0), _gm_priv(3.0), input_contig=[True]), mode="required").verified

    # 4. get_attr stride swap & shared vs distinct storage aliasing
    base = torch.arange(4.0).view(2, 2)

    class _AttrStride(nn.Module):
        def __init__(self, swap: bool) -> None:
            super().__init__()
            self.a = base.t()
            self.b = base.t().contiguous()
            if swap:
                self.a, self.b = self.b, self.a

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.a, self.b

    _assert_tcb_rejects_pair(_AttrStride(False), _AttrStride(True), input_contig=[False])

    class _AttrAlias(nn.Module):
        def __init__(self, shared: bool) -> None:
            super().__init__()
            self.a = nn.Linear(1, 1, bias=False)
            self.b = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.a.weight.fill_(1.0)
                self.b.weight.copy_(self.a.weight)
            if shared:
                self.b.weight = self.a.weight

    def _gm_attr_alias(shared: bool) -> fx.GraphModule:
        root = _AttrAlias(shared)
        g = fx.Graph()
        g.placeholder("x")
        g.output((g.get_attr("a.weight"), g.get_attr("b.weight")))
        return fx.GraphModule(root, g)

    assert not check_tcb_request(build_fx_rewrite_request(_gm_attr_alias(False), _gm_attr_alias(True), input_contig=[True]), mode="required").verified

    # 5. Conditional `contiguous()` CSE, `x.clone() -> x.contiguous().clone()`, dead `x.contiguous()`, dead `x.view(0,0)`
    class _ContigCseO(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x.contiguous(), x.contiguous()

    class _ContigCseP(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = x.contiguous()
            return a, a

    _assert_tcb_rejects_pair(_ContigCseO(), _ContigCseP(), input_contig=[False], reason_sub="storage_identity_aliasing_changed")

    class _CloneO(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.clone()

    class _CloneContigP(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.contiguous().clone()

    _assert_tcb_rejects_pair(_CloneO(), _CloneContigP(), input_contig=[False])

    class _DeadContigO(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.contiguous()
            return x

    class _DeadViewO(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.view(0, 0)
            return x

    class _IdM(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    _assert_tcb_rejects_pair(_DeadContigO(), _IdM(), input_contig=[False], reason_sub="executed_expr_set_mismatch")
    _assert_tcb_rejects_pair(_DeadViewO(), _IdM(), input_contig=[True], reason_sub="executed_expr_set_mismatch")

    # 6. Linear packing: full output mutated, negative split index `[-1]`, equal weight rows offset 0 vs 1
    class _FullPack(nn.Module):
        def __init__(self, row1: float) -> None:
            super().__init__()
            self.lin = nn.Linear(1, 2, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.tensor([[1.0], [row1]]))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.lin(x)
            return z, z[..., :1]

    _assert_tcb_rejects_pair(_FullPack(2.0), _FullPack(9.0), kind="linpack_dag", input_contig=[True], reason_sub="packed_value_mismatch")

    class _NegSplit(nn.Module):
        def __init__(self, row1: float) -> None:
            super().__init__()
            self.lin = nn.Linear(1, 2, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.tensor([[1.0], [row1]]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.split(self.lin(x), [1, 1], dim=-1)[-1]

    _assert_tcb_rejects_pair(_NegSplit(2.0), _NegSplit(9.0), kind="linpack_dag", input_contig=[True], reason_sub="packed_value_mismatch")

    class _EqRows(nn.Module):
        def __init__(self, pick: int) -> None:
            super().__init__()
            self.lin = nn.Linear(1, 2, bias=False)
            with torch.no_grad():
                self.lin.weight.fill_(1.0)
            self.pick = pick

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = self.lin(x)
            return z[..., 0:1] if self.pick == 0 else z[..., 1:2]

    _assert_tcb_rejects_pair(_EqRows(0), _EqRows(1), kind="linpack_dag", input_contig=[True])

    # 7. Read-across-write (`neg(x)` moved across `x.add_(1)`)
    class _ReadBeforeWrite(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.neg(x)
            x.add_(1)
            return a

    class _ReadAfterWrite(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.add_(1)
            a = torch.neg(x)
            return a

    _assert_tcb_rejects_pair(_ReadBeforeWrite(), _ReadAfterWrite(), input_contig=[True])

    # 8. Dropout(0) aliasing, 2-arg identity observer, stride()/singleton stride, one-way output layout
    class _Drop0Clone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d = nn.Dropout(0.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.d(x.clone())

    class _Drop0Direct(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d = nn.Dropout(0.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.d(x)

    _assert_tcb_rejects_pair(_Drop0Clone(), _Drop0Direct(), input_contig=[True])

    def _cmp_ptrs(a: torch.Tensor, b: torch.Tensor) -> bool:
        return a.data_ptr() == b.data_ptr()

    def _gm_cmp(cloned: bool) -> fx.GraphModule:
        g = fx.Graph()
        x = g.placeholder("x")
        y = g.call_method("clone", (x,)) if cloned else x
        g.output(g.call_function(_cmp_ptrs, (x, y)))
        return fx.GraphModule(nn.Module(), g)

    assert not check_tcb_request(build_fx_rewrite_request(_gm_cmp(True), _gm_cmp(False), input_contig=[True]), mode="required").verified

    class _StrO(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[int, ...]:
            return x.stride()

    class _StrContigP(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[int, ...]:
            return x.contiguous().stride()

    class _StrCloneContigP(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[int, ...]:
            return x.clone(memory_format=torch.contiguous_format).stride()

    class _StrAddZeroO(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[int, ...]:
            return (x + 0.0).stride()

    _assert_tcb_rejects_pair(_StrO(), _StrContigP(), input_contig=[False])
    _assert_tcb_rejects_pair(_StrO(), _StrCloneContigP(), input_contig=[True])
    _assert_tcb_rejects_pair(_StrAddZeroO(), _StrO(), input_contig=[True], input_dtypes=[torch.float32])

    class _ReluRaw(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x)

    class _ReluThenContig(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x).contiguous()

    _assert_tcb_rejects_pair(_ReluRaw(), _ReluThenContig(), input_contig=[False])

    # 9. Keyword-only GELU/SDPA, alpha=1.0 on int64, untyped operator.add, ReLU([x]), stale tensor_meta, float8
    g_gp = fx.Graph()
    x_gp = g_gp.placeholder("x")
    g_gp.output(g_gp.call_function(F.gelu, (x_gp, "tanh")))
    g_gk = fx.Graph()
    x_gk = g_gk.placeholder("x")
    g_gk.output(g_gk.call_function(F.gelu, (x_gk,), {"approximate": "tanh"}))
    assert not check_tcb_request(
        build_fx_rewrite_request(fx.GraphModule(nn.Module(), g_gp), fx.GraphModule(nn.Module(), g_gk), input_contig=[True]),
        mode="required",
    ).verified

    g_oa = fx.Graph()
    a1, b1 = g_oa.placeholder("a"), g_oa.placeholder("b")
    g_oa.output(g_oa.call_function(operator.add, (a1, b1)))
    g_ta = fx.Graph()
    a2, b2 = g_ta.placeholder("a"), g_ta.placeholder("b")
    g_ta.output(g_ta.call_function(torch.add, (a2, b2)))
    assert not check_tcb_request(
        build_fx_rewrite_request(fx.GraphModule(nn.Module(), g_oa), fx.GraphModule(nn.Module(), g_ta), input_contig=[True, True]),
        mode="required",
    ).verified

    r_root = _Wrap(nn.ReLU())
    g_rl = fx.Graph()
    xr1 = g_rl.placeholder("x")
    g_rl.output(g_rl.call_module("m", ([xr1],)))
    g_rt = fx.Graph()
    xr2 = g_rt.placeholder("x")
    g_rt.output(g_rt.call_module("m", (xr2,)))
    assert not check_tcb_request(
        build_fx_rewrite_request(fx.GraphModule(r_root, g_rl), fx.GraphModule(r_root, g_rt), input_contig=[True]),
        mode="required",
    ).verified

    class _AddZeroReluM(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x + 0.0)

    gm_stale_o = fx.symbolic_trace(_AddZeroReluM())
    ShapeProp(gm_stale_o).propagate(torch.randn(2, 2))
    gm_stale_p = fx.symbolic_trace(_ReluRaw())
    ShapeProp(gm_stale_p).propagate(torch.randn(2, 2))
    assert not check_tcb_request(
        build_fx_rewrite_request(gm_stale_o, gm_stale_p, input_contig=[True], input_dtypes=[torch.int64]),
        mode="required",
    ).verified

    class _MulOneReluM(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x * 1)

    _assert_tcb_rejects_pair(_MulOneReluM(), _ReluRaw(), input_contig=[True], input_dtypes=[torch.float8_e4m3fn])

    # 10. Lazy conj buffer, Conv2d channels_last weight, Linear requires_grad, dict insertion order
    class _ConjM(nn.Module):
        def __init__(self, do_conj: bool) -> None:
            super().__init__()
            t = torch.tensor([1.0 + 2.0j])
            self.register_buffer("c", t.conj() if do_conj else t)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.c

    _assert_tcb_rejects_pair(_ConjM(True), _ConjM(False), input_contig=[True])

    cv1 = nn.Conv2d(4, 4, 3, padding=1)
    cv2 = copy.deepcopy(cv1)
    cv2.weight = nn.Parameter(cv2.weight.detach().to(memory_format=torch.channels_last))
    _assert_tcb_rejects_pair(cv1, cv2, input_contig=[True])

    lin1 = nn.Linear(4, 4)
    lin2 = copy.deepcopy(lin1)
    lin2.weight.requires_grad_(False)
    _assert_tcb_rejects_pair(lin1, lin2, input_contig=[True])

    def _first_val(x: torch.Tensor, d: dict[str, int]) -> torch.Tensor:
        return x + next(iter(d.values()))

    g_d1 = fx.Graph()
    xd1 = g_d1.placeholder("x")
    g_d1.output(g_d1.call_function(_first_val, (xd1, {"a": 1, "b": 2})))
    g_d2 = fx.Graph()
    xd2 = g_d2.placeholder("x")
    g_d2.output(g_d2.call_function(_first_val, (xd2, {"b": 2, "a": 1})))
    assert not check_tcb_request(
        build_fx_rewrite_request(fx.GraphModule(nn.Module(), g_d1), fx.GraphModule(nn.Module(), g_d2), input_contig=[True]),
        mode="required",
    ).verified

    # 11. Wire schema, output skeleton via `extract_fx_dag`, placeholder target, strict request builders
    for bad_raw in (
        "fx_dag|0:input:x:;1:input:y:0|1|0:input:x:;1:input:y:0|1|0=1,1=1",
        "fx_dag|0:input:x:|0|0:input:x:|0|0=1,0=0,9=1",
        "linpack_dag|0:input:x:;1:split_slice:0.1.abc:0|0|0:input:x:;1:split_slice:0.1.abc:0|0|0=1",
    ):
        assert not check_tcb_request(bad_raw, mode="required").verified

    class _NestOut(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            a = torch.relu(x)
            return (a, (a, a))

    class _FlatOut(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            a = torch.relu(x)
            return (a, a, a)

    on, oo, ic = extract_fx_dag(fx.symbolic_trace(_NestOut()), input_contig=[True])
    pn, po, _ = extract_fx_dag(fx.symbolic_trace(_FlatOut()), input_contig=[True])
    v_sk = check_tcb_request(f"fx_dag|{on}|{oo}|{pn}|{po}|{ic}", mode="required")
    assert not v_sk.verified and "output_container_mismatch" in v_sk.raw_response

    g_p1 = fx.Graph()
    g_p1.output(g_p1.create_node("placeholder", "alpha", name="x"))
    g_p2 = fx.Graph()
    g_p2.output(g_p2.create_node("placeholder", "beta", name="x"))
    assert not check_tcb_request(
        build_fx_rewrite_request(fx.GraphModule(nn.Module(), g_p1), fx.GraphModule(nn.Module(), g_p2), input_contig=[True]),
        mode="required",
    ).verified

    with pytest.raises(ValueError, match="Invalid TCB epilogue_op"):
        build_epilogue_request(1, ["add?zero"], [], ["add_zero"], c_is_fp32=True)
    with pytest.raises(ValueError, match="Invalid TCB guard"):
        build_checkpoint_request([nn.Linear(4, 4)], [(0, 1)], ["NoHooks,NoForwardAD"])

    class _StochasticReLU(nn.ReLU):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + torch.randn_like(x)

    req_sub_ckpt = build_checkpoint_request(
        [_StochasticReLU()],
        [(0, 1)],
        [
            "NoTorchFunctionMode", "NoTorchDispatchMode", "NoForwardAD", "NoHooks",
            "SlotExactClass:0:relu", "SubtreeClosedWorld:0", "NoMutableBuffers:0", "NoInplace:0", "NoLazyParams:0",
        ],
    )
    v_sub_ckpt = check_tcb_request(req_sub_ckpt, mode="required")
    assert not v_sub_ckpt.verified and "impure_slot_in_span" in v_sub_ckpt.raw_response


def test_round2_astra_28_adversarial_regressions() -> None:
    """Permanent regression suite covering ALL 28 Round-2 adversarial findings:
    post-write CSE/add_zero snapshot reads, linpack read-across-write, exception order,
    exact vs algebraic contract on add0/mul1, transitive singleton stride, direct-arg
    opaque grad_fn, untyped operator.mul/neg, float slice step/split dim, corrupt
    out_features, split vs slice view kind, frozen-weight trainable zero bias,
    get_attr aliasing Linear weight, shared vs copied module instances, as_strided
    full storage, uncoalesced sparse COO _nnz, buffer object identity/_version/is_leaf,
    Sequential child config/order, exec globals, class-factory closures, stateful module
    aliasing, Conv2d _reversed_padding, root/global/with_kwargs hooks, and PyTreeCodeGen."""
    _require_tcb_binary()
    from torch.fx.graph import _PyTreeCodeGen, _PyTreeInfo
    from torch.utils._pytree import tree_flatten

    def _trace_buf(m: nn.Module) -> fx.GraphModule:
        tr = fx.Tracer()
        tr.proxy_buffer_attributes = True
        return fx.GraphModule(m, tr.trace(m))

    def _must_reject(gm_o: fx.GraphModule, gm_p: fx.GraphModule, **kw: Any) -> None:
        req = build_fx_rewrite_request(gm_o, gm_p, **kw)
        v = check_tcb_request(req, mode="required")
        assert not v.verified, f"SOUNDNESS ESCAPE: {v}\nreq={req}"

    # 1. CSE into subsequently mutated storage (`a=relu(x); b=relu(x); a.add_(1); return -b -> b=a`)
    def _g_cse_mut(merge: bool) -> fx.GraphModule:
        g = fx.Graph()
        x = g.placeholder("x")
        a = g.call_function(torch.relu, (x,))
        b = a if merge else g.call_function(torch.relu, (x,))
        g.call_method("add_", (a, 1))
        g.output(g.call_function(torch.neg, (b,)))
        return fx.GraphModule({}, g)

    _must_reject(_g_cse_mut(False), _g_cse_mut(True), input_contig=[True], input_dtypes=[torch.float32])

    # 2. Pre-write snapshot copy eliminated (`a=x+0; x.add_(1); return -a -> a=x`)
    def _g_snap(elim: bool) -> fx.GraphModule:
        g = fx.Graph()
        x = g.placeholder("x")
        a = x if elim else g.call_function(torch.add, (x, 0))
        g.call_method("add_", (x, 1))
        g.output(g.call_function(torch.neg, (a,)))
        return fx.GraphModule({}, g)

    _must_reject(_g_snap(False), _g_snap(True), input_contig=[True], input_dtypes=[torch.float32])

    # 3. linpack_dag read-across-write (packed Linear hoisted before x.add_(1))
    class _LinAfterWrite(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.tensor([[2.0]]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.add_(1)
            return self.lin(x)

    class _LinPackBeforeWrite(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(1, 2, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.tensor([[2.0], [3.0]]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = self.lin(x)
            x.add_(1)
            return z[..., 0:1].clone(memory_format=torch.contiguous_format)

    _assert_tcb_rejects_pair(_LinAfterWrite(), _LinPackBeforeWrite(), kind="linpack_dag", input_contig=[True])

    # 4. Exception ordering (`x.view(2); x[99]` vs `x[99]; x.view(2)`)
    class _ExA(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.view(2)
            x[99]
            return x

    class _ExB(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x[99]
            x.view(2)
            return x

    _assert_tcb_rejects_pair(_ExA(), _ExB(), input_contig=[True], reason_sub="executed_expr_set_mismatch")

    # 5. `torch.add(x, 0)` vs `torch.mul(x, 1)` MUST NOT report `contract=exact`!
    class _Add0Sign(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.signbit(torch.add(x, 0))

    class _Mul1Sign(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.signbit(torch.mul(x, 1))

    v_sign = check_tcb_request(
        build_fx_rewrite_request(
            fx.symbolic_trace(_Add0Sign()),
            fx.symbolic_trace(_Mul1Sign()),
            input_contig=[True],
            input_dtypes=[torch.float32],
        ),
        mode="required",
    )
    assert "contract=exact" not in v_sign.raw_response

    # 6. Transitive upstream `add_zero` before `stride()`, and direct `add_zero` into opaque `getattr(..., "grad_fn")`
    class _TrStrO(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[int, ...]:
            return (x + 0).transpose(0, 2).stride()

    class _TrStrP(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[int, ...]:
            return x.transpose(0, 2).stride()

    _assert_tcb_rejects_pair(_TrStrO(), _TrStrP(), input_contig=[True], input_dtypes=[torch.float32])

    class _GradFnO(nn.Module):
        def forward(self, x: torch.Tensor) -> Any:
            return getattr(torch.relu(x) + 0, "grad_fn")

    class _GradFnP(nn.Module):
        def forward(self, x: torch.Tensor) -> Any:
            return getattr(torch.relu(x), "grad_fn")

    _assert_tcb_rejects_pair(_GradFnO(), _GradFnP(), input_contig=[True], input_dtypes=[torch.float32])

    # 7. Untyped `operator.mul` vs `torch.mul` and `operator.neg` vs `torch.neg`
    g_om = fx.Graph(); x = g_om.placeholder("x"); g_om.output(g_om.call_function(operator.mul, (x, 2)))
    g_tm = fx.Graph(); x = g_tm.placeholder("x"); g_tm.output(g_tm.call_function(torch.mul, (x, 2)))
    _must_reject(fx.GraphModule({}, g_om), fx.GraphModule({}, g_tm), input_contig=[True])
    g_on = fx.Graph(); x = g_on.placeholder("x"); g_on.output(g_on.call_function(operator.neg, (x,)))
    g_tn = fx.Graph(); x = g_tn.placeholder("x"); g_tn.output(g_tn.call_function(torch.neg, (x,)))
    _must_reject(fx.GraphModule({}, g_on), fx.GraphModule({}, g_tn), input_contig=[True])

    # 8. Float slice step `1.0`, float split dim `-1.0`, corrupt `out_features`, split vs direct slice
    p_lin = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        p_lin.weight.copy_(torch.tensor([[2.0], [3.0]]))

    def _gm_lin(lin: nn.Linear, fn: Any) -> fx.GraphModule:
        root = nn.Module()
        root.lin = lin
        g = fx.Graph()
        x_nd = g.placeholder("x")
        z = g.call_module("lin", (x_nd,))
        g.output(fn(g, z))
        return fx.GraphModule(root, g)

    _must_reject(
        _gm_lin(p_lin, lambda g, z: g.call_function(operator.getitem, (z, (Ellipsis, slice(0, 1, 1.0))))),
        _gm_lin(p_lin, lambda g, z: g.call_function(operator.getitem, (z, (Ellipsis, slice(0, 1, 1))))),
        kind="linpack_dag",
        input_contig=[True],
    )
    _must_reject(
        _gm_lin(p_lin, lambda g, z: g.call_function(operator.getitem, (g.call_function(torch.split, (z, [1, 1], -1.0)), 0))),
        _gm_lin(p_lin, lambda g, z: g.call_function(operator.getitem, (g.call_function(torch.split, (z, [1, 1], -1)), 0))),
        kind="linpack_dag",
        input_contig=[True],
    )
    p_corrupt = nn.Linear(1, 3, bias=False)
    p_corrupt.out_features = 2
    _must_reject(
        _gm_lin(p_corrupt, lambda g, z: g.call_function(operator.getitem, (g.call_function(torch.split, (z, [1, 1], -1)), 0))),
        _gm_lin(p_corrupt, lambda g, z: g.call_function(operator.getitem, (z, (Ellipsis, slice(0, 1))))),
        kind="linpack_dag",
        input_contig=[True],
    )
    _must_reject(
        _gm_lin(p_lin, lambda g, z: g.call_function(operator.getitem, (g.call_function(torch.split, (z, [1, 1], -1)), 0))),
        _gm_lin(p_lin, lambda g, z: g.call_function(operator.getitem, (z, (Ellipsis, slice(0, 1))))),
        kind="linpack_dag",
        input_contig=[True],
    )

    # 9. Frozen weight + trainable zero bias, get_attr aliasing Linear weight, shared vs deepcopy module,
    #    as_strided full storage, uncoalesced sparse COO, buffer object identity / _version / is_leaf
    lf1 = nn.Linear(1, 1, bias=True)
    lf1.weight.requires_grad_(False)
    with torch.no_grad():
        lf1.weight.fill_(2.0)
        lf1.bias.zero_()
    lf2 = nn.Linear(1, 1, bias=False)
    lf2.weight.requires_grad_(False)
    with torch.no_grad():
        lf2.weight.fill_(2.0)
    _assert_tcb_rejects_pair(lf1, lf2, input_contig=[True])

    class _AliasedParamBuf(nn.Module):
        def __init__(self, alias: bool) -> None:
            super().__init__()
            self.m = nn.Linear(1, 1, bias=False)
            self.m.weight.requires_grad_(False)
            with torch.no_grad():
                self.m.weight.fill_(2.0)
            self.register_buffer("b", self.m.weight.detach() if alias else self.m.weight.detach().clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.b.add_(1)
            return self.m(x)

    _assert_tcb_rejects_pair(_AliasedParamBuf(True), _AliasedParamBuf(False), input_contig=[True])

    class _SharedVsCopyLin(nn.Module):
        def __init__(self, shared: bool) -> None:
            super().__init__()
            self.l = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.l.weight.fill_(2.0)
            self.r = self.l if shared else copy.deepcopy(self.l)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l(x) + self.r(x)

    _assert_tcb_rejects_pair(_SharedVsCopyLin(True), _SharedVsCopyLin(False), input_contig=[True])

    class _BufStrided(nn.Module):
        def __init__(self, tail: float) -> None:
            super().__init__()
            self.register_buffer("b", torch.tensor([2.0, tail])[:1])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b.as_strided((2,), (1,))

    _assert_tcb_rejects_pair(_BufStrided(3.0), _BufStrided(9.0), input_contig=[True])

    class _CooUncoal(nn.Module):
        def __init__(self, dup: bool) -> None:
            super().__init__()
            t = torch.sparse_coo_tensor([[0, 0]], [1.0, 2.0], (1,)) if dup else torch.sparse_coo_tensor([[0]], [3.0], (1,))
            self.register_buffer("b", t)

        def forward(self, x: torch.Tensor) -> int:
            return self.b._nnz()

    _must_reject(_trace_buf(_CooUncoal(True)), _trace_buf(_CooUncoal(False)), input_contig=[True])

    def _gm_obj(same: bool) -> fx.GraphModule:
        root = nn.Module()
        a = torch.tensor([3.0])
        root.register_buffer("a", a)
        root.register_buffer("b", a if same else a.view_as(a))
        g = fx.Graph()
        g.placeholder("x")
        g.output(g.call_function(operator.is_, (g.get_attr("a"), g.get_attr("b"))))
        return fx.GraphModule(root, g)

    _must_reject(_gm_obj(True), _gm_obj(False), input_contig=[True])

    def _gm_ver(bump: bool) -> fx.GraphModule:
        root = nn.Module()
        b = torch.tensor([1.0])
        if bump:
            b.add_(0)
        root.register_buffer("b", b)
        g = fx.Graph()
        g.placeholder("x")
        g.output(g.call_function(getattr, (g.get_attr("b"), "_version")))
        return fx.GraphModule(root, g)

    _must_reject(_gm_ver(True), _gm_ver(False), input_contig=[True])

    def _gm_leaf(leaf: bool) -> fx.GraphModule:
        root = nn.Module()
        p = torch.ones(1, requires_grad=True)
        root.register_buffer("b", p if leaf else p * 1)
        g = fx.Graph()
        g.placeholder("x")
        g.output(g.call_function(getattr, (g.get_attr("b"), "is_leaf")))
        return fx.GraphModule(root, g)

    _must_reject(_gm_leaf(True), _gm_leaf(False), input_contig=[True])

    # 10. Sequential child config/order, exec globals, class factory, stateful module alias,
    #     Conv2d _reversed_padding, root hook, with_kwargs hook, global hook, PyTreeCodeGen
    def _gm_mod(mod: nn.Module) -> fx.GraphModule:
        root = nn.Module()
        root.m = mod
        g = fx.Graph()
        x_nd = g.placeholder("x")
        g.output(g.call_module("m", (x_nd,)))
        return fx.GraphModule(root, g)

    _must_reject(_gm_mod(nn.Sequential(nn.LeakyReLU(0.1))), _gm_mod(nn.Sequential(nn.LeakyReLU(0.7))), input_contig=[True])
    s1 = nn.Sequential(); s1.add_module("a", nn.ReLU()); s1.add_module("b", nn.Sigmoid())
    s2 = nn.Sequential(); s2.add_module("b", nn.Sigmoid()); s2.add_module("a", nn.ReLU())
    _must_reject(_gm_mod(s1), _gm_mod(s2), input_contig=[True])

    ns1: dict[str, Any] = {"__name__": "__main__", "k": 2}
    ns2: dict[str, Any] = {"__name__": "__main__", "k": 7}
    exec("def f(x): return x + k", ns1)
    exec("def f(x): return x + k", ns2)
    g1 = fx.Graph(); x1 = g1.placeholder("x"); g1.output(g1.call_function(ns1["f"], (x1,)))
    g2 = fx.Graph(); x2 = g2.placeholder("x"); g2.output(g2.call_function(ns2["f"], (x2,)))
    _must_reject(fx.GraphModule({}, g1), fx.GraphModule({}, g2), input_contig=[True])

    def _mk_cls(k: int) -> nn.Module:
        class _U(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + k
        return _U()

    _must_reject(_gm_mod(_mk_cls(1)), _gm_mod(_mk_cls(9)), input_contig=[True])

    class _Stateful(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.n += 1
            return x + self.n

    def _gm_stateful(same: bool) -> fx.GraphModule:
        root = nn.Module()
        a = _Stateful()
        root.a = a
        root.b = a if same else _Stateful()
        g = fx.Graph()
        x_nd = g.placeholder("x")
        h = g.call_module("a", (x_nd,))
        g.output(g.call_module("b", (h,)))
        return fx.GraphModule(root, g)

    _must_reject(_gm_stateful(True), _gm_stateful(False), input_contig=[True])

    cv_a = nn.Conv2d(1, 1, 3, padding=1, padding_mode="replicate", bias=False)
    cv_b = copy.deepcopy(cv_a)
    cv_a._reversed_padding_repeated_twice = (0, 0, 0, 0)
    _assert_tcb_rejects_pair(cv_a, cv_b, input_contig=[True])

    gm_r1 = fx.symbolic_trace(type("_NegM", (nn.Module,), {"forward": lambda s, x: torch.neg(x)})())
    gm_r2 = copy.deepcopy(gm_r1)
    gm_r2.register_forward_hook(lambda m, a, o: o + 8)
    _must_reject(gm_r1, gm_r2, input_contig=[True])

    id1, id2 = nn.Identity(), nn.Identity()

    def _hk(m: nn.Module, args: Any, *rest: Any) -> Any:
        return args[0] + len(rest)

    id1.register_forward_hook(_hk, with_kwargs=False)
    id2.register_forward_hook(_hk, with_kwargs=True)
    _must_reject(_gm_mod(id1), _gm_mod(id2), input_contig=[True])

    h_glob = nn.modules.module.register_module_forward_hook(lambda m, a, o: o + 2 if isinstance(m, nn.ReLU) else o)
    try:
        _assert_tcb_rejects_pair(
            nn.ReLU(),
            type("_ReluFnM", (nn.Module,), {"forward": lambda s, x: torch.relu(x)})(),
            input_contig=[True],
        )
    finally:
        h_glob.remove()

    def _gm_pt(out_sample: Any) -> fx.GraphModule:
        g = fx.Graph()
        x_nd = g.placeholder("x")
        g.output((x_nd,))
        _, in_spec = tree_flatten((1,))
        _, out_spec = tree_flatten(out_sample)
        g.set_codegen(_PyTreeCodeGen(_PyTreeInfo(["x"], in_spec, out_spec)))
        return fx.GraphModule({}, g)

    _must_reject(_gm_pt({"a": 1}), _gm_pt((1,)), input_contig=[True])


def test_round3_astra_18_adversarial_regressions() -> None:
    """Permanent regression suite covering ALL 18 Round-3 adversarial findings:
    view TensorImpl metadata identity across transpose_, cross-module tied Embedding(max_norm),
    honest forward_exact_eval CSE contract, per-call module instance binding, fx_dag zero-bias
    vs bias=None, tensor-level param hooks, dead add_zero non-exact contract, float alpha=1.0,
    untyped operator.add/matmul, opaque observe(add0 vs mul1), linpack hoisting across slice,
    split int vs list overloads, quantized full storage, buffer grad_fn history, named tensors,
    root hook training state, stale un-recompiled GraphModule, and namedtuple outputs."""
    _require_tcb_binary()
    import collections

    T = fx.symbolic_trace
    fp32: dict[str, Any] = {"input_contig": [True], "input_dtypes": [torch.float32]}

    def _m(fwd: Any, **children: nn.Module) -> fx.GraphModule:
        class _Mod(nn.Module):
            forward = fwd
        mod = _Mod()
        for name, child in children.items():
            setattr(mod, name, child)
        return T(mod)

    def _g(body: Any, **attrs: Any) -> fx.GraphModule:
        g = fx.Graph()
        x_nd = g.placeholder("x")
        g.output(body(g, x_nd))
        return fx.GraphModule(attrs, g)

    def _must_reject(a: fx.GraphModule, b: fx.GraphModule, **kw: Any) -> None:
        req = build_fx_rewrite_request(a, b, **kw)
        v = check_tcb_request(req, mode="required")
        assert not v.verified, f"SOUNDNESS ESCAPE: {v}\nreq={req}"

    # 1a. View CSE across metadata-mutating `transpose_(0, 1)`
    def _v_orig(x: torch.Tensor) -> torch.Tensor:
        a = x.view(2, 2)
        b = x.view(2, 2)
        a.transpose_(0, 1)
        return b.clone()

    def _v_merged(x: torch.Tensor) -> torch.Tensor:
        a = x.view(2, 2)
        a.transpose_(0, 1)
        return a.clone()

    _must_reject(T(_v_orig), T(_v_merged))

    # 1b. Cross-module tied Embedding(max_norm=1.) -> Embedding()
    def _embs(tied: bool) -> fx.GraphModule:
        f1 = nn.Embedding(1, 1, max_norm=1.0)
        f2 = nn.Embedding(1, 1)
        with torch.no_grad():
            f1.weight.fill_(2.0)
            f2.weight.fill_(2.0)
        if tied:
            f2.weight = f1.weight
        return _m(lambda m, x: (m.first(x), m.second(x))[1], first=f1, second=f2)

    _must_reject(_embs(True), _embs(False), input_contig=[True], input_dtypes=[torch.int64])

    # 2a. CSE reports honest `forward_exact_eval` (not `exact`)
    v_cse = check_tcb_request(
        build_fx_rewrite_request(T(lambda x: x * 0.5 + x * 0.5), T(lambda x: (lambda y: y + y)(x * 0.5)), **fp32),
        mode="required",
    )
    assert v_cse.verified and "contract=forward_exact_eval" in v_cse.raw_response

    # 2b. Swapped parameter call binding `a(x)+a(x)+b(-x)` vs `a(x)+b(x)+a(-x)`
    def _ab(swap: bool) -> fx.GraphModule:
        la, lb = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            la.weight.fill_(1.0)
            lb.weight.fill_(1.0)
        if not swap:
            return _m(lambda m, x: m.a(x) + m.a(x) + m.b(-x), a=la, b=lb)
        return _m(lambda m, x: m.a(x) + m.b(x) + m.a(-x), a=la, b=lb)

    _must_reject(_ab(False), _ab(True), **fp32)

    # 2c. fx_dag trainable zero bias vs bias=False
    l_zb, l_nb = nn.Linear(1, 1, bias=True), nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        l_zb.weight.fill_(1.0)
        l_zb.bias.zero_()
        l_nb.weight.fill_(1.0)
    _must_reject(_m(lambda m, x: m.l(x), l=l_zb), _m(lambda m, x: m.l(x), l=l_nb), **fp32)

    # 2d. Tensor-level `weight.register_hook`
    l_h1, l_h2 = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        l_h1.weight.fill_(1.0)
        l_h2.weight.fill_(1.0)
    l_h2.weight.register_hook(lambda g: g * 0)
    _must_reject(_m(lambda m, x: m.l(x), l=l_h1), _m(lambda m, x: m.l(x), l=l_h2), **fp32)

    # 3a–3d. Dead add_zero non-exact, float alpha=1.0, untyped `x + 2` / `x @ x`
    def _dead_add0(x: torch.Tensor) -> torch.Tensor:
        torch.add(x, 0)
        return x

    v_da0 = check_tcb_request(build_fx_rewrite_request(T(_dead_add0), T(lambda x: x), **fp32), mode="required")
    assert "contract=exact" not in v_da0.raw_response
    _must_reject(T(lambda x: torch.add(x, x, alpha=1.0)), T(lambda x: torch.add(x, x)), **fp32)
    _must_reject(T(lambda x: x + 2), T(lambda x: torch.add(x, 2)))
    _must_reject(T(lambda x: x @ x), T(lambda x: torch.matmul(x, x)))

    # 4b–4d. Opaque observe(add0 vs mul1), linpack hoist across slice, split int vs list overload
    def _obs_gf(t: torch.Tensor) -> torch.Tensor:
        return t.new_tensor(int(type(t.grad_fn).__name__ == "AddBackward0"))

    _must_reject(
        _g(lambda g, x: g.call_function(_obs_gf, (g.call_function(torch.add, (x, 0)),))),
        _g(lambda g, x: g.call_function(_obs_gf, (g.call_function(torch.mul, (x, 1)),))),
        **fp32,
    )

    l_21 = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        l_21.weight.fill_(1.0)
    _must_reject(
        _m(lambda m, x: (x[99], m.l(x), x)[2], l=l_21),
        _m(lambda m, x: (m.l(x), x[99], x)[2], l=l_21),
        kind="linpack_dag",
        **fp32,
    )

    l_12 = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        l_12.weight.fill_(1.0)
    _must_reject(
        _m(lambda m, x: torch.split(m.l(x), 1, -1)[0], l=l_12),
        _m(lambda m, x: torch.split(m.l(x), [1, 1], -1)[0], l=l_12),
        kind="linpack_dag",
        **fp32,
    )

    # 5a–5c. Quantized full storage, buffer grad_fn history, named tensors
    q1 = torch.quantize_per_tensor(torch.tensor([1.0, 2.0]), 1.0, 0, torch.quint8)[:1]
    q2 = torch.quantize_per_tensor(torch.tensor([1.0, 3.0]), 1.0, 0, torch.quint8)[:1]
    _must_reject(
        _g(lambda g, x: g.call_function(torch.as_strided, (g.get_attr("w"), (2,), (1,))), w=q1),
        _g(lambda g, x: g.call_function(torch.as_strided, (g.get_attr("w"), (2,), (1,))), w=q2),
    )

    p1, p2 = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
    _must_reject(_g(lambda g, x: g.get_attr("w"), w=p1 * p1), _g(lambda g, x: g.get_attr("w"), w=p2 * 1))

    try:
        w_n, w_c = torch.ones(2, names=("N",)), torch.ones(2, names=("C",))
    except (AttributeError, RuntimeError, TypeError):
        w_n = w_c = None
    if w_n is not None and w_c is not None and hasattr(w_n, "names"):
        _must_reject(
            _g(lambda g, x: g.call_function(getattr, (g.get_attr("w"), "names")), w=w_n),
            _g(lambda g, x: g.call_function(getattr, (g.get_attr("w"), "names")), w=w_c),
        )

    # 6a–6c. Root hook training state, stale un-recompiled GraphModule, namedtuple output
    r1, r2 = T(lambda x: x), T(lambda x: x)
    _rh = lambda m, a, o: o + int(m.training)
    r1.register_forward_hook(_rh)
    r2.register_forward_hook(_rh)
    r2.eval()
    _must_reject(r1, r2)

    st_a, st_b = T(lambda x: torch.neg(x)), T(lambda x: torch.relu(x))
    for nd in st_b.graph.nodes:
        if nd.op == "call_function":
            nd.target = torch.neg
    _must_reject(st_a, st_b)

    Pair = collections.namedtuple("Pair", "a b")
    with pytest.raises(ValueError, match="Unsupported non-node FX output element"):
        build_fx_rewrite_request(_g(lambda g, x: Pair(x, x)), _g(lambda g, x: (x, x)))





