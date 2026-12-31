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

    req_ok = build_fx_rewrite_request(fx.symbolic_trace(_Orig()), fx.symbolic_trace(_Opt()), input_contig=[True])
    assert check_tcb_request(req_ok, mode="required").verified
    req_nc = build_fx_rewrite_request(fx.symbolic_trace(_Orig()), fx.symbolic_trace(_Opt()), input_contig=[False])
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
        def __init__(self) -> None:
            super().__init__()
            self.w12 = nn.Linear(8, 8)
            self.w12._proofline_packed_tags = ("w1", "w2")  # type: ignore[attr-defined]

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
            z = self.w12(x)
            y = z[:, :3]
            return y, y.stride()

    gm_o = fx.symbolic_trace(_PackOrig())
    gm_b = fx.symbolic_trace(_PackBad())
    for n in gm_b.graph.nodes:
        if n.op == "call_function" and n.target is operator.getitem:
            n.meta["proofline_split_tag"] = "w1"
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

