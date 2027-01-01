"""Tests for zero-GPU static AST Triton preflight gates (`audit_triton_module_source`)."""

from __future__ import annotations

from proofline.evidence.triton_lint import audit_triton_module_source


def test_catches_non_constexpr_module_global_in_triton_jit() -> None:
    src = """
import triton
import triton.language as tl

BLOCK = 64
SAFE_CONST = tl.constexpr(32)

@triton.jit
def bad_kernel(X, Y, N: tl.constexpr):
    r = tl.arange(0, BLOCK)
    s = tl.arange(0, SAFE_CONST)
    tl.store(Y + r, tl.load(X + r))
"""
    findings = audit_triton_module_source(src)
    codes = [f["code"] for f in findings]
    assert "TRITON-NON-CONSTEXPR-GLOBAL" in codes
    msg = next(f["message"] for f in findings if f["code"] == "TRITON-NON-CONSTEXPR-GLOBAL")
    assert "BLOCK" in msg
    assert "SAFE_CONST" not in msg


def test_catches_launch_missing_required_args_and_unknown_kwargs() -> None:
    src = """
import triton
import triton.language as tl

@triton.jit
def attn_kernel(Q, K, V, M, O, q_sb, q_sh, m_sb, m_sh, D: tl.constexpr):
    pass

def run(q, k, v, m, o):
    # Missing m_sb and m_sh (reproduces real step-5 iter 2 bug)
    attn_kernel[(1,)](q, k, v, m, o, q.stride(0), q.stride(1), D=128, num_warps=4, num_stages=2)
    # Unknown kwarg
    attn_kernel[(1,)](q, k, v, m, o, 1, 1, 1, 1, D=128, BOGUS=9, num_warps=4)
"""
    findings = audit_triton_module_source(src)
    arity = [f for f in findings if f["code"] == "TRITON-LAUNCH-ARITY"]
    assert len(arity) == 2
    assert any("missing 2 required argument(s): m_sb, m_sh" in f["message"] for f in arity)
    assert any("unknown keyword argument(s): BOGUS" in f["message"] for f in arity)


def test_clean_kernel_and_starred_stride_launch_produce_zero_false_positives() -> None:
    src = """
import triton
import triton.language as tl

BLOCK = 64

@triton.jit
def clean_kernel(Q, O, sq0, sq1, D: tl.constexpr, BLOCK_M: tl.constexpr):
    r = tl.arange(0, BLOCK_M)
    d = tl.arange(0, D)
    tl.store(O + r[:, None] * sq0 + d[None, :] * sq1, tl.load(Q + r[:, None] * sq0 + d[None, :] * sq1))

def run(q, o):
    clean_kernel[(1,)](q, o, *q.stride(), D=64, BLOCK_M=BLOCK, num_warps=4, num_stages=2)
"""
    findings = audit_triton_module_source(src)
    assert findings == []
