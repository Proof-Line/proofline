"""Unit tests for AST-to-Z3 Triton audit (`triton_z3_audit.py`) and Zero-Config CPU Judge CLI (`triton_judge.py`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from proofline.hardware.triton_judge import judge_triton_file
from proofline.tcb.triton_z3_audit import audit_triton_source_with_z3

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_z3_audit_catches_unmasked_tile_oob_and_passes_masked() -> None:
    buggy = '''
import triton
import triton.language as tl

@triton.jit
def bad_vec_add(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK
    offs = block_start + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(out_ptr + offs, x + y)
'''
    res = audit_triton_source_with_z3(buggy)
    codes = [f["code"] for f in res["findings"]]
    assert "Z3-UNMASKED-TILE-MEMOP" in codes
    hit = next(f for f in res["findings"] if f["code"] == "Z3-UNMASKED-TILE-MEMOP")
    assert hit["z3_proof"]["status"] == "z3_counterexample"
    ce = hit["z3_proof"]["counterexample"]
    assert ce["oob_idx"] >= ce["N"]

    clean = '''
import triton
import triton.language as tl

@triton.jit
def good_vec_add(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x + y, mask=mask)
'''
    res_clean = audit_triton_source_with_z3(clean)
    assert res_clean["ok"] is True
    assert not any(f["code"] == "Z3-UNMASKED-TILE-MEMOP" for f in res_clean["findings"])


def test_z3_audit_passes_clamped_and_divisible_guarded() -> None:
    guarded = '''
import triton
import triton.language as tl

@triton.jit
def guarded_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if N % BLOCK == 0:
        x = tl.load(x_ptr + offs)
        tl.store(out_ptr + offs, x)
    else:
        clamped = tl.minimum(offs, N - 1)
        x = tl.load(x_ptr + clamped)
        tl.store(out_ptr + offs, x, mask=offs < N)
'''
    res = audit_triton_source_with_z3(guarded)
    assert res["ok"] is True
    assert not any(f["code"] == "Z3-UNMASKED-TILE-MEMOP" for f in res["findings"])


def test_z3_audit_catches_non_constexpr_arity_bank_conflict_and_host_tax() -> None:
    src = '''
import triton
import triton.language as tl

BAD_GLOBAL = 128

@triton.autotune(configs=[triton.Config({"BLOCK": 64})], key=["N"])
@triton.jit
def bank_bad(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    lane = tl.arange(0, 32)
    _ = tl.inline_asm_elementwise(
        "ld.shared.f32 $0, [$1];",
        "=f,r",
        args=[lane * 32],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out_ptr + lane, BAD_GLOBAL, mask=lane < N)

def launch(x, out):
    n = x.numel()
    _ = x[0].item()
    bank_bad[(1,)](x, out, n, bogus_kw=1)
'''
    res = audit_triton_source_with_z3(src)
    assert res["ok"] is False
    codes = {f["code"] for f in res["findings"]}
    assert "TRITON-NON-CONSTEXPR-GLOBAL" in codes
    assert "TRITON-LAUNCH-ARITY" in codes
    assert "Z3-SMEM-BANK-CONFLICT" in codes
    assert "TRITON-RUNTIME-AUTOTUNE" in codes
    assert "HOST-SYNC-BUBBLE" in codes


def test_z3_audit_catches_ssa_pointer_divergence() -> None:
    src = '''
import triton
import triton.language as tl

@triton.jit
def _ssa_trap(Out, Tmp, parts, row, D: tl.constexpr):
    if parts == 1:
        dst = Out + row * D
    else:
        dst = Tmp + row * D
    tl.store(dst, 0.0)
'''
    res = audit_triton_source_with_z3(src)
    codes = {f["code"] for f in res["findings"]}
    assert "TRITON-SSA-PTR-DIVERGENCE" in codes


def test_z3_audit_catches_raw_ptr_cudagraph_trap() -> None:
    bad_graph = '''
import torch
_G = {}
def run_op(x):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = x * 2
    _G[x.shape] = (g, y)
    return y
'''
    res = audit_triton_source_with_z3(bad_graph)
    assert res["ok"] is False
    assert any(f["code"] == "CUDA-GRAPH-RAW-PTR-TRAP" for f in res["findings"])

    safe_graph = '''
import torch
_G = {}
def run_op(x):
    key = x.shape
    if key not in _G:
        sx = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sy = sx * 2
        _G[key] = (g, sx, sy)
    g, sx, sy = _G[key]
    sx.copy_(x)
    g.replay()
    return sy.clone()
'''
    res_ok = audit_triton_source_with_z3(safe_graph)
    assert not any(f["code"] == "CUDA-GRAPH-RAW-PTR-TRAP" for f in res_ok["findings"])


import pytest

def test_zero_config_triton_judge_end_to_end_cpu(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    ref_file = tmp_path / "ref_scale.py"
    cand_good = tmp_path / "cand_good.py"
    cand_bad = tmp_path / "cand_bad.py"

    ref_file.write_text(
        '''
import torch

def row_affine(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x.float() * w.float()).to(x.dtype)
''',
        encoding="utf-8",
    )
    cand_good.write_text(
        '''
import os
import torch
import triton
import triton.language as tl

@triton.jit
def _row_affine_kernel(x_ptr, w_ptr, y_ptr, stride_xm, stride_xn, stride_wn, stride_ym, stride_yn, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(x_ptr + pid_m * stride_xm + offs_n * stride_xn, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs_n * stride_wn, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + pid_m * stride_ym + offs_n * stride_yn, x * w, mask=mask)

def row_affine(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    block_n = triton.next_power_of_2(N)
    _row_affine_kernel[(M,)](
        x, w, y, x.stride(0), x.stride(1), w.stride(0), y.stride(0), y.stride(1), N,
        BLOCK_N=block_n, num_warps=4, num_stages=2,
    )
    return y
''',
        encoding="utf-8",
    )
    cand_bad.write_text(
        '''
import torch
import triton
import triton.language as tl

@triton.jit
def _bad_kernel(x_ptr, w_ptr, y_ptr, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    # Bug: ignores x.stride(0) (breaks on non-contiguous slice!)
    x = tl.load(x_ptr + pid_m * N + offs_n, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs_n, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + pid_m * N + offs_n, x * w, mask=mask)

def row_affine(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty_like(x)
    block_n = triton.next_power_of_2(N)
    _bad_kernel[(M,)](x, w, y, N, BLOCK_N=block_n, num_warps=4, num_stages=2)
    return y
''',
        encoding="utf-8",
    )

    inputs_expr = "(torch.randn(7, 19, dtype=torch.bfloat16), torch.randn(19, dtype=torch.bfloat16))"
    res_good = judge_triton_file(
        cand_good, ref_path=ref_file, fn_name="row_affine", inputs_expr=inputs_expr, gpu_preset="rtx5090"
    )
    assert res_good["ready_for_gpu"] is True, json.dumps(res_good, indent=2)
    dyn = res_good["dynamic_and_ptx"]
    assert dyn["triton_kernel_simulated"] is True
    assert len(dyn["offline_ptx_audit"]) == 1
    assert dyn["offline_ptx_audit"][0]["ok"] is True
    assert dyn["offline_ptx_audit"][0]["n_spills"] == 0
    assert any("linear_homogeneous" in p for p in dyn["mined_properties"])
    assert any("noncontig" in p for p in dyn["mined_properties"])

    res_bad = judge_triton_file(
        cand_bad, ref_path=ref_file, fn_name="row_affine", inputs_expr=inputs_expr, gpu_preset="rtx5090"
    )
    assert res_bad["ready_for_gpu"] is False
    assert any("noncontig" in str(f) for f in res_bad["dynamic_and_ptx"]["failures"])

    # Verify CLI invocation exit code on clean file
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)
    pr = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.hardware.triton_judge",
            str(cand_good), "--ref", str(ref_file), "--inputs", inputs_expr, "--gpu", "rtx5090",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True, text=True, env=env, timeout=60, check=False,
    )
    assert pr.returncode == 0, pr.stderr + pr.stdout
    parsed = json.loads(pr.stdout)
    assert parsed["verdict"] == "READY_FOR_GPU"
