"""End-to-end pure-CPU tests for Agent-First CLI (`auto_inputs`, `triton_judge`, `synthesis.cli`)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from proofline.hardware.auto_inputs import build_auto_input_factory
from proofline.synthesis.cli import recognize_algebraic_family

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_src(tmp_path: Path, name: str, src: str):
    p = tmp_path / f"{name}.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"_t_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_t_{name}"] = mod
    spec.loader.exec_module(mod)
    return p, mod


def _run_cli(args: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
        check=False,
    )


REF_CE = '''
import torch
import torch.nn.functional as F

def my_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    M, V = logits.shape
    return F.cross_entropy(logits.float(), targets, ignore_index=ignore_index, reduction="none")
'''

REF_RMSNORM = '''
import torch

def my_rmsnorm_res(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    M, N = x.shape
    h = x.float() + residual.float()
    inv = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (h * inv * weight.float()).to(x.dtype)
'''

REF_ROPE = '''
import torch

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    B, H, S, D = x.shape
    x1, x2 = x[..., : D // 2].float(), x[..., D // 2 :].float()
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.cat([o1, o2], dim=-1).to(x.dtype)
'''

REF_PAGED_GQA = '''
import math
import torch

def paged_gqa_decode(q, k_cache, v_cache, block_tables, context_lens):
    B, Hq, D = q.shape
    _, Hkv, P, _ = k_cache.shape
    G = Hq // Hkv
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(q)
    for b in range(B):
        clen = int(context_lens[b].item())
        if clen <= 0:
            continue
        nb = (clen + P - 1) // P
        blks = block_tables[b, :nb].long()
        ks = k_cache[blks].transpose(0, 1).reshape(Hkv, nb * P, D)[:, :clen, :].float()
        vs = v_cache[blks].transpose(0, 1).reshape(Hkv, nb * P, D)[:, :clen, :].float()
        for hq in range(Hq):
            hk = hq // G
            sc = torch.matmul(q[b, hq].float(), ks[hk].T) * scale
            p = torch.softmax(sc, dim=-1)
            out[b, hq] = torch.matmul(p, vs[hk]).to(q.dtype)
    return out
'''

REF_SSD = '''
import math
import torch

def gated_linear_attention(q, k, v, g):
    B, H, S, D = q.shape
    scale = 1.0 / math.sqrt(D)
    state = torch.zeros((B, H, D, D), dtype=torch.float32)
    outs = []
    for t in range(S):
        dec = torch.exp(g[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        state = state * dec + k[:, :, t].float().unsqueeze(-1) * v[:, :, t].float().unsqueeze(-2)
        y = torch.einsum("bhd,bhde->bhe", q[:, :, t].float() * scale, state)
        outs.append(y)
    return torch.stack(outs, dim=2).to(q.dtype)
'''

REF_DELTANET = '''
import math
import torch

def gated_deltanet_fwd(q, k, v, beta, g):
    B, H, S, D = q.shape
    scale = 1.0 / math.sqrt(D)
    state = torch.zeros((B, H, D, D), dtype=torch.float32)
    outs = []
    for t in range(S):
        dec = torch.exp(g[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        state = state * dec
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        bt = beta[:, :, t].float().unsqueeze(-1)
        v_old = torch.einsum("bhde,bhd->bhe", state, kt)
        delta = bt * (vt - v_old)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        y = torch.einsum("bhd,bhde->bhe", q[:, :, t].float() * scale, state)
        outs.append(y)
    return torch.stack(outs, dim=2).to(q.dtype)
'''


@pytest.mark.parametrize(
    "name,src,fn_name,expected_family",
    [
        ("ce", REF_CE, "my_cross_entropy", "cross_entropy"),
        ("rmsnorm", REF_RMSNORM, "my_rmsnorm_res", "rmsnorm_residual"),
        ("rope", REF_ROPE, "apply_rope", None),
        ("paged_gqa", REF_PAGED_GQA, "paged_gqa_decode", "paged_gqa_decode"),
        ("ssd", REF_SSD, "gated_linear_attention", "gated_linear_attn"),
        ("deltanet", REF_DELTANET, "gated_deltanet_fwd", "gated_deltanet"),
    ],
)
def test_auto_inputs_and_recognizer_six_ops_pure_cpu(
    tmp_path: Path, name: str, src: str, fn_name: str, expected_family: str | None
) -> None:
    _, mod = _load_src(tmp_path, name, src)
    ref_fn = getattr(mod, fn_name)
    factory, tag = build_auto_input_factory(mod, ref_fn, src, fn_name)
    assert tag.startswith("auto_inferred")
    out = ref_fn(*factory(0))
    assert isinstance(out, torch.Tensor) and torch.isfinite(out).all()

    fam, detected_fn = recognize_algebraic_family(src, fn_name)
    assert fam == expected_family
    assert detected_fn == fn_name


def test_auto_inputs_tier1_hook(tmp_path: Path) -> None:
    src = '''
import torch

def sample_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(5, 13, generator=g, dtype=torch.bfloat16),)

def custom_fn(x):
    return x * 2.0
'''
    _, mod = _load_src(tmp_path, "tier1", src)
    factory, tag = build_auto_input_factory(mod, mod.custom_fn, src, "custom_fn")
    assert tag == "ref.sample_inputs"
    assert list(factory(0)[0].shape) == [5, 13]


def test_triton_judge_zero_inputs_agent_compact_and_human_card(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    ref_p = tmp_path / "ref_aff.py"
    good_p = tmp_path / "cand_good.py"
    bad_p = tmp_path / "cand_bad.py"

    ref_p.write_text(
        '''
import torch

def row_affine(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    return (x.float() * w.float()).to(x.dtype)
''',
        encoding="utf-8",
    )
    good_p.write_text(
        '''
import torch
import triton
import triton.language as tl

@triton.jit
def _aff_k(x_ptr, w_ptr, y_ptr, sxm, sxn, swn, sym, syn, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs * swn, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * sym + offs * syn, x * w, mask=m)

def row_affine(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    _aff_k[(M,)](x, w, y, x.stride(0), x.stride(1), w.stride(0), y.stride(0), y.stride(1), N, BLOCK_N=triton.next_power_of_2(N), num_warps=4, num_stages=2)
    return y
''',
        encoding="utf-8",
    )
    bad_p.write_text(
        '''
import torch
import triton
import triton.language as tl

@triton.jit
def _bad_k(x_ptr, w_ptr, y_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * N + offs, x * w, mask=m)

def row_affine(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty_like(x)
    _bad_k[(M,)](x, w, y, N, BLOCK_N=triton.next_power_of_2(N), num_warps=4, num_stages=2)
    return y
''',
        encoding="utf-8",
    )

    # 1. Default Agent JSON WITHOUT --inputs
    pr = _run_cli(["-m", "proofline.hardware.triton_judge", str(good_p), "--ref", str(ref_p), "--gpu", "rtx5090"])
    assert pr.returncode == 0, pr.stderr + pr.stdout
    data = json.loads(pr.stdout)
    assert data["ok"] is True
    assert data["verdict"] == "READY_FOR_GPU"
    assert str(data["inputs"]).startswith("auto_inferred")
    assert data["props_verified"] >= 3
    assert len(data["ptx"]) == 1 and data["ptx"][0]["spills"] == 0
    approx_tokens = len(pr.stdout.strip()) / 4.0
    assert approx_tokens <= 250, f"Agent JSON too verbose: {approx_tokens:.1f} tok -> {pr.stdout}"

    # 2. Human card add-on
    pr_h = _run_cli(["-m", "proofline.hardware.triton_judge", str(good_p), "--ref", str(ref_p), "--gpu", "rtx5090", "--human"])
    assert pr_h.returncode == 0, pr_h.stderr + pr_h.stdout
    assert "[Proofline Judge | PASS]" in pr_h.stdout
    assert len(pr_h.stdout.strip().splitlines()) <= 7

    # 3. Brief without --inputs
    pr_b = _run_cli(["-m", "proofline.hardware.triton_judge", "--brief", "--ref", str(ref_p), "--gpu", "rtx5090"])
    assert pr_b.returncode == 0, pr_b.stderr + pr_b.stdout
    bdata = json.loads(pr_b.stdout)
    assert bdata["ok"] is True and bdata["verdict"] == "PHYSICS_BRIEF"
    assert len(pr_b.stdout.strip()) / 4.0 <= 250

    # 4. Buggy candidate blocked WITHOUT --inputs
    pr_bad = _run_cli(["-m", "proofline.hardware.triton_judge", str(bad_p), "--ref", str(ref_p), "--gpu", "rtx5090"])
    assert pr_bad.returncode == 1
    bad_data = json.loads(pr_bad.stdout)
    assert bad_data["ok"] is False and bad_data["verdict"] == "BLOCK_FIX_FIRST"
    assert len(bad_data["blockers"]) >= 1


def test_synthesis_cli_dropin_and_out_of_scope_pure_cpu(tmp_path: Path) -> None:
    pytest.importorskip("triton")

    # 1. Cross-Entropy (default label_smoothing=0.0 inferred from ref!)
    ce_ref = tmp_path / "ce_ref.py"
    ce_out = tmp_path / "ce_opt.py"
    ce_ref.write_text(REF_CE, encoding="utf-8")
    pr_ce = _run_cli(["-m", "proofline.synthesis.cli", str(ce_ref), "--out", str(ce_out), "--gpu", "rtx5090"])
    assert pr_ce.returncode == 0, pr_ce.stderr + pr_ce.stdout
    res_ce = json.loads(pr_ce.stdout)
    assert res_ce["ok"] is True and res_ce["verdict"] == "SYNTHESIZED_READY"
    assert res_ce["family"] == "cross_entropy"
    assert res_ce["cpu_verified"] is True
    assert len(pr_ce.stdout.strip()) / 4.0 <= 300

    # Verify zero proofline import in emitted drop-in file
    dropin_txt = ce_out.read_text(encoding="utf-8")
    assert "import proofline" not in dropin_txt and "from proofline" not in dropin_txt

    # Verify drop-in CPU fallback (TRITON_INTERPRET unset) AND PROOFLINE_CHECK=1 (under TRITON_INTERPRET=1)
    smoke_code = f'''
import importlib.util, torch
spec = importlib.util.spec_from_file_location("_drop", r"{ce_out}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
logits = torch.randn(7, 53, dtype=torch.bfloat16)
targets = torch.tensor([0, -100, 12, 52, 7, -100, 3], dtype=torch.int64)
out = mod.my_cross_entropy(logits, targets)
assert out.shape == (7,) and torch.isfinite(out).all() and float(out[1]) == 0.0
'''
    pr_cpu_fb = _run_cli(["-c", smoke_code], extra_env={"TRITON_INTERPRET": "0", "PROOFLINE_CHECK": "0"})
    assert pr_cpu_fb.returncode == 0, pr_cpu_fb.stderr + pr_cpu_fb.stdout

    pr_shadow = _run_cli(["-c", smoke_code], extra_env={"TRITON_INTERPRET": "1", "PROOFLINE_CHECK": "1"})
    assert pr_shadow.returncode == 0, pr_shadow.stderr + pr_shadow.stdout

    # 2. RMSNorm + Residual (custom eps=1e-5 inferred from ref!) + --human add-on
    rms_ref = tmp_path / "rms_ref.py"
    rms_out = tmp_path / "rms_opt.py"
    rms_ref.write_text(REF_RMSNORM, encoding="utf-8")
    pr_rms = _run_cli(["-m", "proofline.synthesis.cli", str(rms_ref), "--out", str(rms_out), "--gpu", "rtx5090", "--human"])
    assert pr_rms.returncode == 0, pr_rms.stderr + pr_rms.stdout
    assert "[Proofline 0-LLM Synth | PASS]" in pr_rms.stdout
    assert rms_out.exists()

    # 3. Gated DeltaNet (P7) end-to-end 0-LLM synthesis + zero-inputs CPU verify
    dn_ref = tmp_path / "dn_ref.py"
    dn_out = tmp_path / "dn_opt.py"
    dn_ref.write_text(REF_DELTANET, encoding="utf-8")
    pr_dn = _run_cli(["-m", "proofline.synthesis.cli", str(dn_ref), "--out", str(dn_out), "--gpu", "rtx5090"])
    assert pr_dn.returncode == 0, pr_dn.stderr + pr_dn.stdout
    res_dn = json.loads(pr_dn.stdout)
    assert res_dn["ok"] is True and res_dn["family"] == "gated_deltanet"
    assert res_dn["ptx"]["spills"] == 0

    # 4. Honest OUT_OF_SCOPE_USE_AGENT on unsupported op (RoPE)
    rope_ref = tmp_path / "rope_ref.py"
    rope_ref.write_text(REF_ROPE, encoding="utf-8")
    pr_rope = _run_cli(["-m", "proofline.synthesis.cli", str(rope_ref), "--gpu", "rtx5090"])
    assert pr_rope.returncode == 1
    res_rope = json.loads(pr_rope.stdout)
    assert res_rope["ok"] is False and res_rope["verdict"] == "OUT_OF_SCOPE_USE_AGENT"
    assert "env" in res_rope["physics_card"] and len(res_rope["physics_card"]["contracts"]) >= 1
