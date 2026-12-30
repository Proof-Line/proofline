"""Tests for cross-vendor/cross-gen micro-kernel squeeze planner, native SFU offload, source auditor, CLI, MCP, and bundled skill."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import proofline as pl
from proofline.commands.mcp import forge as mcp_forge
from proofline.discovery.sfu_approx import (
    emit_cuda_approx_expr,
    emit_hip_approx_expr,
    emit_metal_approx_expr,
    emit_native_approx_expr,
    eval_approx_scalar,
    synthesize_scalar_approx,
)
from proofline.evidence.kernel_source_audit import (
    audit_microkernel_source,
    format_microkernel_audit_report,
)
from proofline.hardware.constraints import compile_constraints
from proofline.scheduling.microkernel import (
    MICROKERNEL_FAMILIES,
    compare_microkernel_targets,
    format_microkernel_report,
    plan_microkernel_squeeze,
)


@pytest.mark.parametrize("invalid", [False, True, float("nan"), float("inf"), 0, -1])
def test_sfu_tolerance_must_be_a_positive_finite_number(invalid):
    with pytest.raises(ValueError, match="sfu_max_abs_err"):
        plan_microkernel_squeeze("h100", sfu_max_abs_err=invalid)


def test_log2_1p_estrin_offload_and_native_emitters() -> None:
    synth = synthesize_scalar_approx("log2_1p", domain=(0.0, 1.0), max_abs_err=5e-5, max_degree=7)
    estrin = synth["best_by_family"]["estrin_poly"]
    assert estrin["sfu_ops"] == 0
    assert estrin["max_abs_err"] <= 5e-5

    for u in (0.0, 1e-6, 1e-4, 0.125, 0.5, 0.999, 1.0):
        err = abs(eval_approx_scalar(estrin, u) - math.log2(1.0 + u))
        assert err <= 5e-5, f"log2_1p error {err} at u={u}"

    cuda_fn = emit_cuda_approx_expr(estrin, var="u_sp", fn_name="fast_log2_1p")
    hip_fn = emit_hip_approx_expr(estrin, var="u_sp", fn_name="fast_log2_1p")
    metal_fn = emit_metal_approx_expr(estrin, var="u_sp", fn_name="fast_log2_1p")
    triton_fn = emit_native_approx_expr(estrin, backend="triton", var="u_sp", fn_name="fast_log2_1p")

    assert "__device__ __forceinline__ float fast_log2_1p(float u_sp)" in cuda_fn
    assert "fmaf(" in cuda_fn
    assert "__device__ __forceinline__ float fast_log2_1p(float u_sp)" in hip_fn
    assert "static inline float fast_log2_1p(float u_sp)" in metal_fn
    assert "metal::fma(" in metal_fn
    assert "@triton.jit" in triton_fn and "tl.fma(" in triton_fn


def test_multi_vendor_multi_gen_microkernel_contracts_and_constraint_ir() -> None:
    targets = [
        compile_constraints("a100"),
        compile_constraints("rtx5090_measured"),
        compile_constraints("h100"),
        compile_constraints("b200"),
        compile_constraints("mi300x"),
        compile_constraints("mi355x"),
        compile_constraints("apple_m4_pro_measured"),
    ]
    cmp_rep = compare_microkernel_targets(
        targets,
        "stick_breaking",
        dtype="bf16",
        q_len=2048,
        head_dim=64,
        training=True,
    )
    assert cmp_rep["kind"] == "microkernel_multi_target_comparison"
    by_arch = {p["arch"]: p for p in cmp_rep["plans"]}

    # Distinct vendor & generation architectural contracts
    assert by_arch["sm80"]["fragment_contract"]["fragment_row_lanes"] == 4
    assert by_arch["sm100"]["fragment_contract"]["accumulator_location"] == "tensor_memory_tmem"
    assert by_arch["sm120"]["fragment_contract"]["accumulator_location"] == "register_file"
    assert any("NO wgmma" in t for t in by_arch["sm120"]["generation_traps"])
    assert by_arch["cdna3"]["hardware_envelope"]["warp_size"] == 64
    assert by_arch["cdna3"]["fragment_contract"]["fragment_row_lanes"] == 16
    assert by_arch["cdna3"]["fragment_contract"]["native_backend"] == "hip"
    assert by_arch["cdna4"]["hardware_envelope"]["smem_limit_per_cta_kb"] > by_arch["cdna3"]["hardware_envelope"]["smem_limit_per_cta_kb"]
    assert by_arch["apple_m4"]["fragment_contract"]["native_backend"] == "metal"

    # Stick-breaking emits verified 0-SFU log2_1p Estrin offload matching vendor backend
    assert by_arch["sm120"]["sfu_offload"]["function"] == "log2_1p"
    assert by_arch["sm120"]["sfu_offload"]["sfu_count"] == 0
    assert by_arch["sm120"]["sfu_offload"]["backend"] == "cuda"
    assert by_arch["cdna3"]["sfu_offload"]["backend"] == "hip"
    assert by_arch["apple_m4"]["sfu_offload"]["backend"] == "metal"
    # Physical magnitude sanity check (SI FLOP/s & Bytes/s: B=4,H=12,S=2048,D=64 fwd+bwd is ms-scale, never ~20 us)
    best_5090 = by_arch["sm120"]["best_schedule"]
    assert 200.0 <= best_5090["est_base_us"] <= 15000.0
    assert best_5090["unit_us"]["sfu"] > best_5090["unit_us_after_offload"]["sfu"]
    assert best_5090["sfu_offload_est_speedup"] >= 1.0
    assert "proofline skill microkernel" in format_microkernel_report(by_arch["sm120"])
    assert "Microkernel Squeeze Matrix" in format_microkernel_report(cmp_rep)


def test_pre_ampere_bf16_warning_and_all_families() -> None:
    t4_plan = plan_microkernel_squeeze("t4", "stick_breaking", dtype="bf16")
    assert any("not natively supported" in w for w in t4_plan["dtype_warnings"])
    for fam in MICROKERNEL_FAMILIES:
        rep = plan_microkernel_squeeze("h100", fam, dtype="bf16", head_dim=64, q_len=1024)
        assert rep["n_feasible"] >= 1
        assert rep["best_schedule"] is not None


def test_audit_microkernel_source_catches_real_cuda_traps(tmp_path: Path) -> None:
    sample_cu = """
    // Stick-Breaking single-buffered sample kernel
    static constexpr int BM = 64;
    static constexpr int BN = 32;
    static constexpr int HD = 64;
    static constexpr int N_WARPS = 4;
    __global__ void flash_sb_fwd() {
        __shared__ uint4 smem_kv[2 * BN * 8];
        int lane = threadIdx.x & 31;
        cp_async_commit();
        __syncthreads();
        __syncthreads();
        __syncthreads();
        __syncthreads();
        __syncthreads();
        float z = __fadd_rn(__fmul_rn(1.0f, 2.0f), 3.0f);
        float u_sp = 0.0f;
        asm("ex2.approx.f32 %0, %1;" : "=f"(u_sp) : "f"(z));
        float sp = (u_sp < 1e-4f) ? u_sp : 0.0f;
        asm("lg2.approx.f32 %0, %1;" : "=f"(sp) : "f"(1.0f + u_sp));
        float a = 0.0f;
        asm("ex2.approx.f32 %0, %1;" : "=f"(a) : "f"(sp));
        float r = 0.0f;
        asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(1.0f + u_sp));
        unsigned m = 0xffffffffu;
        (void)a; (void)r; (void)m; (void)lane; (void)smem_kv;
    }
    """
    cu_path = tmp_path / "sample_sb.cu"
    cu_path.write_text(sample_cu, encoding="utf-8")

    # Audit against RTX 5090 (sm_120)
    rep_5090 = audit_microkernel_source(cu_path, compile_constraints("rtx5090_measured"), dtype="bf16")
    ids_5090 = {f["id"] for f in rep_5090["findings"]}
    assert rep_5090["family"] == "stick_breaking"
    assert "SINGLE_BUFFERED_ASYNC_PIPELINE" in ids_5090
    assert "UNUSED_TMA_ON_TMA_CAPABLE_ARCH" in ids_5090
    assert "HIGH_SYNC_BARRIER_DENSITY" in ids_5090
    assert "LOW_PREC_FMA_BLOCKED_BY_RN_INTRINSICS" in ids_5090
    assert "SFU_INNER_LOOP_CONGESTION" in ids_5090
    sfu_finding = next(f for f in rep_5090["findings"] if f["id"] == "SFU_INNER_LOOP_CONGESTION")
    assert "proofline_estrin_log2_1p" in sfu_finding["generated_code"]
    summary = sfu_finding["suggested_offload"]
    assert summary["validation_scope"] == "cpu_fp32_grid" and summary["certified"] is False
    assert summary["domain"] == [0.0, 1.0] and summary["cert_grid_n"] > 4096
    assert "CPU FP32 grid" in format_microkernel_audit_report(rep_5090)
    assert "Microkernel Audit" in format_microkernel_audit_report(rep_5090)

    # Audit same CUDA warp=32 source against AMD CDNA3 (wavefront=64) -> error
    rep_amd = audit_microkernel_source(cu_path, compile_constraints("mi300x"), dtype="bf16")
    assert "AMD_WAVE64_WARP32_ASSUMPTION" in {f["id"] for f in rep_amd["findings"]}

    # Audit illegal wgmma on sm120 -> error
    rep_bad_sm120 = audit_microkernel_source(
        '__global__ void k() { asm("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16"); }',
        "rtx5090_measured",
        dtype="bf16",
    )
    assert "SM120_ILLEGAL_WGMMA_OR_TCGEN05" in {f["id"] for f in rep_bad_sm120["findings"]}

    # Audit Triton 2-tuple associative_scan -> high spill warning
    rep_triton = audit_microkernel_source(
        "@triton.jit\ndef k():\n    x = tl.associative_scan((a, b), 1, comb)\n",
        "t4",
        dtype="fp16",
        filename="scan.py",
    )
    assert "TRITON_ASSOCIATIVE_SCAN_SPILL_WALL" in {f["id"] for f in rep_triton["findings"]}


def test_mcp_and_cli_and_bundled_skill_integration(tmp_path: Path) -> None:
    # Public root exports
    assert pl.plan_microkernel_squeeze is plan_microkernel_squeeze
    assert pl.compare_microkernel_targets is compare_microkernel_targets
    assert pl.audit_microkernel_source is audit_microkernel_source

    # MCP actions
    desc = mcp_forge.description()
    assert "microkernel" in desc["inputSchema"]["properties"]["action"]["enum"]
    assert "audit_kernel" in desc["inputSchema"]["properties"]["action"]["enum"]

    mk_res = mcp_forge.invoke(
        {
            "action": "microkernel",
            "microkernel_family": "stick_breaking",
            "gpu": "a100",
            "dtype": "bf16",
            "head_dim": 64,
        }
    )
    assert mk_res["kind"] == "microkernel_squeeze_plan"
    assert mk_res["arch"] == "sm80"

    ak_res = mcp_forge.invoke(
        {
            "action": "audit_kernel",
            "source_code": '__global__ void k() { asm("tcgen05.mma"); }',
            "gpu": "rtx5090_measured",
            "dtype": "bf16",
        }
    )
    assert ak_res["kind"] == "microkernel_source_audit"
    assert "SM120_ILLEGAL_WGMMA_OR_TCGEN05" in {f["id"] for f in ak_res["findings"]}

    # CLI: forge microkernel + forge audit-kernel + skill microkernel
    cu_file = tmp_path / "mini.cu"
    cu_file.write_text('__global__ void k() { float y = __fmul_rn(1.0f, 2.0f); (void)y; }\n', encoding="utf-8")

    r_mk = subprocess.run(
        [sys.executable, "-B", "-m", "proofline.cli", "forge", "microkernel", "stick_breaking", "--gpu", "h100", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_mk = json.loads(r_mk.stdout)
    assert payload_mk["arch"] == "sm90"

    r_ak = subprocess.run(
        [sys.executable, "-B", "-m", "proofline.cli", "forge", "audit-kernel", str(cu_file), "--gpu", "a100", "--dtype", "bf16", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_ak = json.loads(r_ak.stdout)
    assert "LOW_PREC_FMA_BLOCKED_BY_RN_INTRINSICS" in {f["id"] for f in payload_ak["findings"]}

    r_sk = subprocess.run(
        [sys.executable, "-B", "-m", "proofline.cli", "skill", "microkernel", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_sk = json.loads(r_sk.stdout)
    assert payload_sk["topic"] == "microkernel"
    assert "Strict division of labor: Proofline vs. Agent" in payload_sk["markdown"]


def test_dual_ir_convergence_for_microkernel_and_audit(tmp_path: Path) -> None:
    """Verify A = Q(S, Phi) identity parity across Engine.forge, CLI, and MCP."""
    from proofline.source import compile_files

    model_py = tmp_path / "sb_block.py"
    model_py.write_text(
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n"
        "class SBBlock(nn.Module):\n"
        "    def forward(self, q, k, v):\n"
        "        return F.scaled_dot_product_attention(q, k, v, is_causal=True)\n",
        encoding="utf-8",
    )
    sdpa_doc = compile_files(model_py)
    ir_path = tmp_path / "sb_block.json"
    ir_path.write_text(json.dumps(sdpa_doc), encoding="utf-8")
    c_5090 = compile_constraints("rtx5090_measured")
    c_amd = compile_constraints("mi300x")
    c_path = tmp_path / "rtx5090.json"
    c_path.write_text(json.dumps(c_5090.to_dict()), encoding="utf-8")

    inputs_spec = {
        "q": {"shape": ["B", 12, "T", 64], "dtype": "bf16"},
        "k": {"shape": ["B", 12, "S", 64], "dtype": "bf16"},
        "v": {"shape": ["B", 12, "S", 64], "dtype": "bf16"},
    }
    model = pl.SemanticInput(ir_path, entry="SBBlock", inputs=inputs_spec)
    eng_5090 = pl.Engine(c_5090, "bf16")
    eng_amd = pl.Engine(c_amd, "bf16")

    # Same S across two distinct physical Constraint IRs (NVIDIA sm120 vs AMD CDNA3)
    py_5090 = eng_5090.forge(
        model,
        action="microkernel",
        family="stick_breaking",
        region=0,
        batch_size=4,
        prompt_len=2048,
        training=True,
    )
    py_amd = eng_amd.forge(
        model,
        action="microkernel",
        family="stick_breaking",
        region=0,
        batch_size=4,
        prompt_len=2048,
        training=True,
    )
    assert py_5090["semantic_revision"] == py_amd["semantic_revision"] == model.revision
    assert py_5090["binding_revision"] == py_amd["binding_revision"] == model.binding_revision
    assert py_5090["constraint_revision"] == c_5090.revision()
    assert py_amd["constraint_revision"] == c_amd.revision()
    assert py_5090["constraint_revision"] != py_amd["constraint_revision"]
    assert py_5090["workload"] == {
        "batch": 4,
        "num_heads": 12,
        "q_len": 2048,
        "kv_len": 2048,
        "head_dim": 64,
        "causal": True,
        "causal_alignment": "top_left",
        "logical_active_pairs_per_head": 2048 * 2049 // 2,
    }
    assert py_5090["fragment_contract"]["native_backend"] == "cuda"
    assert py_amd["fragment_contract"]["native_backend"] == "hip"

    # Multi-target sweep from one SemanticInput preserves semantic_revision everywhere
    sweep = eng_5090.forge(
        model,
        action="microkernel",
        family="stick_breaking",
        compare_gpus=["a100", "rtx5090_measured", "mi300x"],
        region=0,
        batch_size=4,
        prompt_len=2048,
        training=True,
    )
    assert sweep["semantic_revision"] == model.revision
    assert all(p["semantic_revision"] == model.revision for p in sweep["plans"])
    assert len({p["constraint_revision"] for p in sweep["plans"]}) == 3

    # CLI and MCP match Python Engine.forge bit-for-bit on revisions and schedule
    cli_mk = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "proofline.cli",
            "forge",
            "microkernel",
            "stick_breaking",
            "--ir",
            str(ir_path),
            "--entry",
            "SBBlock",
            "--input",
            "q=B,12,T,64:bf16",
            "--input",
            "k=B,12,S,64:bf16",
            "--input",
            "v=B,12,S,64:bf16",
            "--region",
            "0",
            "--batch-size",
            "4",
            "--prompt-len",
            "2048",
            "--training",
            "--dtype",
            "bf16",
            "--constraints",
            str(c_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_payload = json.loads(cli_mk.stdout)
    assert cli_payload["semantic_revision"] == py_5090["semantic_revision"]
    assert cli_payload["binding_revision"] == py_5090["binding_revision"]
    assert cli_payload["workload_revision"] == py_5090["workload_revision"]
    assert cli_payload["constraint_revision"] == py_5090["constraint_revision"]
    assert cli_payload["best_schedule"] == py_5090["best_schedule"]

    mcp_payload = mcp_forge.invoke(
        {
            "action": "microkernel",
            "microkernel_family": "stick_breaking",
            "ir": sdpa_doc,
            "entry": "SBBlock",
            "inputs": inputs_spec,
            "region": 0,
            "batch_size": 4,
            "prompt_len": 2048,
            "training": True,
            "dtype": "bf16",
            "constraints": c_5090.to_dict(),
        }
    )
    assert mcp_payload["semantic_revision"] == py_5090["semantic_revision"]
    assert mcp_payload["workload_revision"] == py_5090["workload_revision"]
    assert mcp_payload["constraint_revision"] == py_5090["constraint_revision"]
    assert mcp_payload["best_schedule"] == py_5090["best_schedule"]

    # Audit kernel paired with the same (S, Phi) carries full Dual-IR identity
    cu_file = tmp_path / "sb_sample.cu"
    cu_file.write_text(
        "static constexpr int BM = 64;\nstatic constexpr int BN = 32;\nstatic constexpr int HD = 64;\n"
        "__global__ void flash_sb_fwd() { cp_async_commit(); float z = __fmul_rn(1.0f, 2.0f); (void)z; }\n",
        encoding="utf-8",
    )
    py_audit = eng_5090.forge(
        model,
        action="audit_kernel",
        source=cu_file,
        region=0,
        batch_size=4,
        prompt_len=2048,
        training=True,
    )
    assert py_audit["semantic_revision"] == model.revision
    assert py_audit["constraint_revision"] == c_5090.revision()
    assert py_audit["region"]["id"] == 0
    assert py_audit["target_squeeze_plan"]["workload"]["q_len"] == 2048
    assert "LOW_PREC_FMA_BLOCKED_BY_RN_INTRINSICS" in {f["id"] for f in py_audit["findings"]}

    mcp_audit = mcp_forge.invoke(
        {
            "action": "audit_kernel",
            "source_path": str(cu_file),
            "ir": sdpa_doc,
            "entry": "SBBlock",
            "inputs": inputs_spec,
            "region": 0,
            "batch_size": 4,
            "prompt_len": 2048,
            "training": True,
            "dtype": "bf16",
            "constraints": c_5090.to_dict(),
        }
    )
    assert mcp_audit["semantic_revision"] == py_audit["semantic_revision"]
    assert mcp_audit["constraint_revision"] == py_audit["constraint_revision"]
    assert mcp_audit["findings"] == py_audit["findings"]


def test_release_regression_guards(tmp_path: Path) -> None:
    """Guard against gemm K-staging OOM, disabled/uncertified SFU fake speedups, MCP geometry drops, and __main__."""
    # 1. --no-sfu-offload (emit_sfu_offload=False) must NOT subtract SFU cost or claim speedup
    no_off = plan_microkernel_squeeze(
        "rtx5090_measured",
        "stick_breaking",
        dtype="bf16",
        q_len=2048,
        head_dim=64,
        training=True,
        emit_sfu_offload=False,
    )
    assert no_off["sfu_offload"] is None
    assert no_off["sfu_offload_status"] == "disabled"
    best_no_off = no_off["best_schedule"]
    assert best_no_off is not None
    assert best_no_off["est_with_sfu_offload_us"] == best_no_off["est_base_us"]
    assert best_no_off["sfu_offload_est_speedup"] == 1.0
    assert best_no_off["unit_us_after_offload"] == best_no_off["unit_us"]

    # 2. Uncertified Estrin approximation (sigmoid FP32 tol=1e-6 has err ~9.13e-6 > 1e-6) must be rejected, not emitted
    fp32_gla = plan_microkernel_squeeze(
        "h100",
        "gla_decay",
        dtype="fp32",
        q_len=1024,
        head_dim=64,
        training=False,
        emit_sfu_offload=True,
    )
    assert fp32_gla["sfu_offload"] is None
    assert fp32_gla["sfu_offload_status"] == "rejected_tolerance"
    assert fp32_gla["sfu_offload_note"]
    assert fp32_gla["best_schedule"]["sfu_offload_est_speedup"] == 1.0
    assert fp32_gla["best_schedule"]["est_with_sfu_offload_us"] == fp32_gla["best_schedule"]["est_base_us"]

    # log2_1p on [0, 1] passes the CPU FP32 validation grid at tol=1e-6.
    fp32_sb = plan_microkernel_squeeze(
        "h100",
        "stick_breaking",
        dtype="fp32",
        q_len=1024,
        head_dim=64,
        training=False,
        emit_sfu_offload=True,
    )
    assert fp32_sb["sfu_offload"] is not None
    assert fp32_sb["sfu_offload"]["certified"] is False
    assert fp32_sb["sfu_offload_status"] == "grid_validated"
    assert "CPU FP32 grid" in format_microkernel_report(fp32_sb)
    for field in ("sfu_offload", "sfu_scalar_fit"):
        fit = fp32_sb[field]
        assert fit["validation_scope"] == "cpu_fp32_grid" and fit["meets_eps"]
        assert fit["cert_grid_n"] > 4096 and fit["provenance"] == "CERTIFIED_GRID_LINF_FP32"
        assert fit["certified_min_degree"]["min_degree_lb"] == 7
    fp32_sb["sfu_offload"]["certified_min_degree"]["lean_certificates"].clear()
    assert plan_microkernel_squeeze("h100", dtype="fp32")["sfu_offload"]["certified_min_degree"]["lean_certificates"]
    assert fp32_sb["sfu_offload"]["max_abs_err"] <= 1e-6

    # 3. GEMM with large K=1024 stages BK slice (not full K) -> feasible across NVIDIA/AMD/Apple
    for dev_key, dt, exp_bk in (
        ("rtx5090_measured", "bf16", 64),
        ("rtx5090_measured", "fp32", 32),
        ("apple_m4_pro_measured", "fp32", 32),
    ):
        g = plan_microkernel_squeeze(
            dev_key,
            "gemm",
            dtype=dt,
            batch=1,
            num_heads=1,
            q_len=256,
            kv_len=64,
            head_dim=1024,
            causal=True,  # GEMM must ignore causal
            training=False,
        )
        assert g["n_feasible"] >= 1
        assert g["best_schedule"] is not None
        assert g["best_schedule"]["BK"] == exp_bk
        assert g["workload"]["causal"] is False

    # 4. Wide fused_reduction (hidden_dim=8192) streams chunked SMEM and scales with rows*hidden, not rows^2
    red_small = plan_microkernel_squeeze(
        "rtx5090_measured", "fused_reduction", dtype="bf16", batch=1, num_heads=1, q_len=512, kv_len=512, head_dim=8192, training=False
    )
    red_big = plan_microkernel_squeeze(
        "rtx5090_measured", "fused_reduction", dtype="bf16", batch=1, num_heads=1, q_len=1024, kv_len=1024, head_dim=8192, training=False
    )
    assert red_small["n_feasible"] >= 1 and red_big["n_feasible"] >= 1
    ratio = red_big["best_schedule"]["unit_us"]["hbm"] / max(red_small["best_schedule"]["unit_us"]["hbm"], 1e-9)
    assert 1.9 <= ratio <= 2.1, f"Expected linear O(rows*hidden) HBM scaling ~2x, got {ratio}"

    # 5. MCP audit_kernel forwards all explicit geometry parameters
    ak_geo = mcp_forge.invoke(
        {
            "action": "audit_kernel",
            "source_code": "__global__ void flash_sb_fwd() { cp_async_commit(); }",
            "gpu": "rtx5090_measured",
            "dtype": "bf16",
            "batch": 8,
            "num_q_heads": 16,
            "q_len": 4096,
            "kv_len": 1024,
            "head_dim": 128,
            "causal": False,
            "phase": "inference",
        }
    )
    wl = ak_geo["target_squeeze_plan"]["workload"]
    assert wl == {
        "batch": 8,
        "num_heads": 16,
        "q_len": 4096,
        "kv_len": 1024,
        "head_dim": 128,
        "causal": False,
        "causal_alignment": "bottom_right",
        "logical_active_pairs_per_head": 4096 * 1024,
    }
    assert ak_geo["target_squeeze_plan"]["training"] is False

    # 6. Clean 2-stage TMA kernel on RTX 5090 produces zero false positives
    clean_tma = (
        "static constexpr int BM = 64;\nstatic constexpr int BN = 64;\nstatic constexpr int HD = 64;\n"
        "static constexpr int NUM_STAGES = 2;\n"
        "__global__ void clean_tma_kernel() {\n"
        "    __shared__ uint4 smem_k[NUM_STAGES][BN * 8];\n"
        "    tma_load(smem_k[0]);\n"
        "    __syncthreads();\n"
        "    (void)smem_k;\n"
        "}\n"
    )
    rep_clean = audit_microkernel_source(clean_tma, "rtx5090_measured", dtype="bf16")
    assert rep_clean["n_findings"] == 0, rep_clean["findings"]

    # 7. python -m proofline entry point works directly
    r_mod = subprocess.run(
        [sys.executable, "-B", "-m", "proofline", "skill", "microkernel", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_mod.stdout)["topic"] == "microkernel"


def test_astra_pre_v3_regression_guards(tmp_path: Path) -> None:
    """Verify all 7 Python/scheduling/audit findings from gpt-6.2-astra review."""
    from proofline.source import compile_files

    # 1. FlashAttention & Mamba-2 must NOT emit unbounded [-10, 0] exp2 polynomial offload (which blows up at z=-20)
    for fam in ("flash_attention", "mamba2_ssd"):
        rep = plan_microkernel_squeeze("h100", fam, dtype="bf16", q_len=1024, head_dim=64)
        assert rep["sfu_offload"] is None
        assert rep["sfu_offload_status"] == "not_applicable"
        assert rep["best_schedule"]["sfu_offload_est_speedup"] == 1.0

    # GLA sigmoid offload MUST clamp out-of-domain inputs (e.g. -20 -> 0.0, +20 -> 1.0)
    gla_synth = synthesize_scalar_approx("sigmoid", domain=(-10.0, 10.0), max_abs_err=5e-5, max_degree=7, families=("estrin_poly",))
    gla_estrin = gla_synth["best_by_family"]["estrin_poly"]
    assert eval_approx_scalar(gla_estrin, -20.0) == 0.0
    assert eval_approx_scalar(gla_estrin, 20.0) == 1.0
    assert abs(eval_approx_scalar(gla_estrin, -10.0) - (1.0 / (1.0 + math.exp(10.0)))) <= 5e-5

    # 2. compare_gpus MUST honor explicit sfu_max_abs_err identically to single-target calls
    single_strict = pl.Engine("h100", "bf16").forge(
        None, action="microkernel", family="stick_breaking", sfu_max_abs_err=1e-12
    )
    cmp_strict = pl.Engine("h100", "bf16").forge(
        None, action="microkernel", family="stick_breaking", compare_gpus=["h100"], sfu_max_abs_err=1e-12
    )
    assert single_strict["sfu_offload"] is None
    assert single_strict["sfu_offload_status"] == "rejected_tolerance"
    assert cmp_strict["plans"][0]["sfu_offload"] is None
    assert cmp_strict["plans"][0]["sfu_offload_status"] == "rejected_tolerance"
    assert cmp_strict["plans"][0]["sfu_scalar_fit"]["target_max_abs_err"] == 1e-12

    # 3. Rectangular causal attention exact logical pairs & visited KV tiles for top_left vs bottom_right
    tl_decode = plan_microkernel_squeeze(
        "h100", "flash_attention", dtype="bf16", batch=1, num_heads=1, q_len=1, kv_len=4096, head_dim=64, causal=True, causal_alignment="top_left", training=False
    )
    br_decode = plan_microkernel_squeeze(
        "h100", "flash_attention", dtype="bf16", batch=1, num_heads=1, q_len=1, kv_len=4096, head_dim=64, causal=True, causal_alignment="bottom_right", training=False
    )
    tl_tall = plan_microkernel_squeeze(
        "h100", "flash_attention", dtype="bf16", batch=1, num_heads=1, q_len=4096, kv_len=1, head_dim=64, causal=True, causal_alignment="top_left", training=False
    )
    br_tall = plan_microkernel_squeeze(
        "h100", "flash_attention", dtype="bf16", batch=1, num_heads=1, q_len=4096, kv_len=1, head_dim=64, causal=True, causal_alignment="bottom_right", training=False
    )
    assert tl_decode["workload"]["logical_active_pairs_per_head"] == 1
    assert tl_decode["best_schedule"]["visited_kv_tiles"] == 1
    assert br_decode["workload"]["logical_active_pairs_per_head"] == 4096
    assert br_decode["best_schedule"]["visited_kv_tiles"] == math.ceil(4096 / br_decode["best_schedule"]["BN"])
    assert tl_tall["workload"]["logical_active_pairs_per_head"] == 4096
    assert br_tall["workload"]["logical_active_pairs_per_head"] == 1
    assert br_tall["best_schedule"]["visited_kv_tiles"] == 1

    # 4. Non-CUDA backends (TPU/Ascend/CPU) must NOT get CUDA __device__ code or fake SFU speedup
    for non_cuda_dev in ("tpu_v6e", "ascend_910c", "cpu_epyc_9654"):
        nc = plan_microkernel_squeeze(non_cuda_dev, "stick_breaking", dtype="bf16", q_len=1024, head_dim=64)
        assert nc["sfu_offload"] is None
        assert nc["sfu_offload_status"] == "unsupported_backend"
        assert nc["sfu_scalar_fit"] is not None and nc["sfu_scalar_fit"]["meets_eps"] is True
        assert nc["best_schedule"]["sfu_offload_est_speedup"] == 1.0

    # 5. Softmax / LayerNorm Semantic IR sites must NOT get suggested SiLU offload
    sm_py = tmp_path / "sm_only.py"
    sm_py.write_text(
        "import torch.nn as nn\nimport torch.nn.functional as F\n"
        "class SM(nn.Module):\n    def forward(self, x):\n        return F.softmax(x, dim=-1)\n",
        encoding="utf-8",
    )
    sm_ir = compile_files(sm_py)
    sm_sub = pl.SemanticInput(sm_ir, entry="SM", inputs={"x": {"shape": [64, 1024], "dtype": "bf16"}})
    sm_rep = pl.Engine("h100", "bf16").forge(sm_sub, action="microkernel", region=0, sfu_max_abs_err=1e-3)
    assert sm_rep["family"] == "fused_reduction"
    assert sm_rep["sfu_offload"] is None
    assert sm_rep["sfu_offload_status"] == "not_applicable"

    # 6. FP4 fractional storage width (0.5 B/elem) must NOT round to 1 B/elem (HBM ~0.5x FP8)
    fp8_g = plan_microkernel_squeeze("b200", "gemm", dtype="fp8", batch=1, num_heads=1, q_len=2048, kv_len=2048, head_dim=2048, training=False)
    fp4_g = plan_microkernel_squeeze("b200", "gemm", dtype="fp4", batch=1, num_heads=1, q_len=2048, kv_len=2048, head_dim=2048, training=False)
    hbm_ratio = fp4_g["best_schedule"]["unit_us"]["hbm"] / max(fp8_g["best_schedule"]["unit_us"]["hbm"], 1e-9)
    assert 0.45 <= hbm_ratio <= 0.55, f"Expected FP4 HBM ~0.5x FP8, got {hbm_ratio}"

    # 7. Source auditor: NUM_STAGES=1 MUST flag single-buffered; 0xffffffffffffffffULL must NOT flag wave32, 0xFFFFFFFFu MUST flag wave32
    s1_cu = (
        "static constexpr int NUM_STAGES = 1;\n"
        "__global__ void k() { cp_async_commit(); }\n"
    )
    rep_s1 = audit_microkernel_source(s1_cu, "rtx5090_measured", dtype="bf16")
    assert "SINGLE_BUFFERED_ASYNC_PIPELINE" in {f["id"] for f in rep_s1["findings"]}

    amd_ok = "__global__ void k() { unsigned long long m = 0xffffffffffffffffULL; (void)m; }\n"
    rep_amd_ok = audit_microkernel_source(amd_ok, "mi300x", dtype="bf16")
    assert "AMD_WAVE64_WARP32_ASSUMPTION" not in {f["id"] for f in rep_amd_ok["findings"]}

    amd_bad = "__global__ void k() { unsigned m = 0xFFFFFFFFu; (void)m; }\n"
    rep_amd_bad = audit_microkernel_source(amd_bad, "mi300x", dtype="bf16")
    assert "AMD_WAVE64_WARP32_ASSUMPTION" in {f["id"] for f in rep_amd_bad["findings"]}
