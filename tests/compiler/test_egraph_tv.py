"""Tests for Pillar 1: Tensor Algebra E-Graph & GPU Tiling / CuTe Layout Translation Validation."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from proofline.compiler import egraph_tv as etv
from proofline.compiler.egraph_tv import (
    DEFAULT_RULES,
    Expr,
    TensorEGraph,
    TileMap,
    TilingLayoutValidator,
    WarpFragmentMap,
    cute_swizzle_index,
    flash_attn_bwd_expr,
    gqa_bwd_expr,
    layernorm_bwd_expr,
    lse_bwd_expr,
    matmul_expr,
    parallel_assoc_scan_expr,
    repeat_kv_expr,
    rmsnorm_bwd_expr,
    scale_expr,
    sdpa_expr,
    seq_scan_expr,
    softmax_expr,
    tensor_expr,
    transpose_expr,
)

# H100 SXM5 reference constants for analytical Phi cost model
H100_BW_BPS = 3.35e12
H100_FLOPS_BF16 = 989.0e12
H100_SM_SRAM_BYTES = 228.0 * 1024.0


def _has_z3() -> bool:
    try:
        import z3  # noqa: F401
    except ImportError:
        return False
    return True


HAS_Z3 = _has_z3()
requires_z3 = pytest.mark.skipif(not HAS_Z3, reason="z3-solver not installed in this environment")


# ============================================================================
# 0. Module Hygiene & Lazy Z3 Import Tests
# ============================================================================


def test_zero_top_level_external_dependencies() -> None:
    """egraph_tv.py must NEVER import z3, numpy, or torch at module top level."""
    src_path = Path(etv.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = {"z3", "numpy", "torch"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden, f"Forbidden top-level import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in forbidden, f"Forbidden top-level from-import: {node.module}"


def test_missing_z3_gives_clear_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling verify_tiling_smt without z3 must raise ImportError with exact pip install hint."""
    monkeypatch.setitem(sys.modules, "z3", None)
    validator = TilingLayoutValidator()
    tm = TileMap(
        grid_shape=(4,),
        block_shape=(16,),
        tile_shape=(16,),
        output_shape=(64,),
    )
    with pytest.raises(ImportError, match=r'python -m pip install "z3-solver>=4\.12"'):
        validator.verify_tiling_smt(tm)


# ============================================================================
# 1. TensorEGraph Saturation & Cost-Guided Extraction Tests
# ============================================================================


def test_egraph_flash_attention_fusion() -> None:
    """softmax(scale(Q @ K^T, s)) @ V must rewrite to online_flash_attn(Q, K, V) with big I/O drop."""
    eg = TensorEGraph()
    q = tensor_expr("Q", (1, 32, 4096, 128), dtype_bytes=2)
    k = tensor_expr("K", (1, 32, 4096, 128), dtype_bytes=2)
    v = tensor_expr("V", (1, 32, 4096, 128), dtype_bytes=2)

    scores = scale_expr(matmul_expr(q, transpose_expr(k)), 128.0 ** -0.5)
    naive_attn = matmul_expr(softmax_expr(scores), v)
    root = eg.add_expr(naive_attn)

    sat = eg.saturate()
    assert sat.saturated
    assert "online_softmax_flash_fusion" in sat.rules_fired

    best_expr, cost_before, cost_after, applied_rules, io_red = eg.extract_optimal(
        root, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES
    )
    assert best_expr.op == "online_flash_attn"
    assert [arg.attr("name") for arg in best_expr.args] == ["Q", "K", "V"]
    assert best_expr.tensor is not None and best_expr.tensor.shape == (1, 32, 4096, 128)
    assert cost_after < cost_before
    assert cost_after.io_bytes < cost_before.io_bytes
    assert io_red > 3.5
    assert "online_softmax_flash_fusion" in applied_rules


def test_egraph_accepts_proofline_gpu_object() -> None:
    """extract_optimal must accept either numeric params or a Proofline GPU-like object."""
    eg = TensorEGraph()
    q = tensor_expr("Q", (1, 16, 2048, 64), dtype_bytes=2)
    k = tensor_expr("K", (1, 16, 2048, 64), dtype_bytes=2)
    v = tensor_expr("V", (1, 16, 2048, 64), dtype_bytes=2)
    root = eg.add_expr(sdpa_expr(q, k, v))
    eg.saturate()

    num_res = eg.extract_optimal(root, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    mock_gpu = SimpleNamespace(
        BW=H100_BW_BPS,
        F=H100_FLOPS_BF16,
        sm_sram_bytes=H100_SM_SRAM_BYTES,
        sram_bytes=50e6,
    )
    gpu_res = eg.extract_optimal(root, mock_gpu)
    kw_res = eg.extract_optimal(root, gpu=mock_gpu)

    assert num_res.best_expr == gpu_res.best_expr == kw_res.best_expr
    assert num_res.cost_after == pytest.approx(gpu_res.cost_after)
    assert num_res.i_o_reduction_x == pytest.approx(kw_res.i_o_reduction_x)

    # Also test against Proofline's real hardware GPU dataclass when native bindings are built
    try:
        from proofline.hardware.devices import GPU
    except ModuleNotFoundError:
        return

    real_gpu = GPU(
        name="H100_test",
        F=H100_FLOPS_BF16,
        BW=H100_BW_BPS,
        t=5e-6,
        sram_bytes=50e6,
        sm_sram_bytes=H100_SM_SRAM_BYTES,
    )
    real_res = eg.extract_optimal(root, real_gpu)
    assert real_res.best_expr == num_res.best_expr
    assert real_res.cost_after == pytest.approx(num_res.cost_after)


def test_egraph_gqa_repeat_kv_elimination_direct_and_compositional() -> None:
    """Both sdpa(..., repeat_kv) and raw softmax(Q @ repeat_kv(K)^T) @ repeat_kv(V) fuse to sdpa_gqa."""
    # Case A: sdpa(Q, repeat_kv(K, 8), repeat_kv(V, 8))
    eg1 = TensorEGraph()
    q = tensor_expr("Q", (1, 32, 4096, 128), dtype_bytes=2)
    k = tensor_expr("K", (1, 4, 4096, 128), dtype_bytes=2)
    v = tensor_expr("V", (1, 4, 4096, 128), dtype_bytes=2)
    expr1 = sdpa_expr(q, repeat_kv_expr(k, 8), repeat_kv_expr(v, 8))
    root1 = eg1.add_expr(expr1)
    eg1.saturate()

    res1 = eg1.extract_optimal(root1, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res1.best_expr.op == "sdpa_gqa"
    assert res1.best_expr.attr("groups") == 8
    assert [arg.attr("name") for arg in res1.best_expr.args] == ["Q", "K", "V"]
    assert res1.cost_after < res1.cost_before
    assert res1.i_o_reduction_x > 10.0
    assert "gqa_repeat_kv_elimination" in res1.applied_rules

    # Case B: multi-step composition from raw matmul + transpose + softmax + repeat_kv
    eg2 = TensorEGraph()
    k_rep = repeat_kv_expr(k, 8)
    v_rep = repeat_kv_expr(v, 8)
    raw_gqa = matmul_expr(softmax_expr(matmul_expr(q, transpose_expr(k_rep))), v_rep)
    root2 = eg2.add_expr(raw_gqa)
    eg2.saturate()

    res2 = eg2.extract_optimal(root2, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res2.best_expr.op == "sdpa_gqa"
    assert res2.best_expr.attr("groups") == 8
    assert [arg.attr("name") for arg in res2.best_expr.args] == ["Q", "K", "V"]
    assert res2.i_o_reduction_x > 10.0


def test_egraph_matmul_reassociation_both_directions() -> None:
    """Matrix-chain associativity picks optimal parenthesization in both left and right directions."""
    # Right-association wins: (1024, 64) @ (64, 1024) @ (1024, 64)
    eg_r = TensorEGraph()
    a = tensor_expr("A", (1024, 64), dtype_bytes=2)
    b = tensor_expr("B", (64, 1024), dtype_bytes=2)
    c = tensor_expr("C", (1024, 64), dtype_bytes=2)
    root_r = eg_r.add_expr(matmul_expr(matmul_expr(a, b), c))
    eg_r.saturate()
    res_r = eg_r.extract_optimal(root_r, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res_r.best_expr.op == "matmul"
    assert res_r.best_expr.args[0].op == "tensor" and res_r.best_expr.args[0].attr("name") == "A"
    assert res_r.best_expr.args[1].op == "matmul"
    assert res_r.cost_after.work_flops < res_r.cost_before.work_flops / 10.0
    assert res_r.i_o_reduction_x > 8.0
    assert "matmul_assoc_right" in res_r.applied_rules

    # Left-association wins: (64, 1024) @ (1024, 64) @ (64, 1024)
    eg_l = TensorEGraph()
    x = tensor_expr("X", (64, 1024), dtype_bytes=2)
    y = tensor_expr("Y", (1024, 64), dtype_bytes=2)
    z = tensor_expr("Z", (64, 1024), dtype_bytes=2)
    root_l = eg_l.add_expr(matmul_expr(x, matmul_expr(y, z)))
    eg_l.saturate()
    res_l = eg_l.extract_optimal(root_l, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res_l.best_expr.op == "matmul"
    assert res_l.best_expr.args[0].op == "matmul"
    assert res_l.best_expr.args[1].op == "tensor" and res_l.best_expr.args[1].attr("name") == "Z"
    assert res_l.cost_after.work_flops < res_l.cost_before.work_flops / 10.0
    assert res_l.i_o_reduction_x > 8.0
    assert "matmul_assoc_left" in res_l.applied_rules


def test_egraph_transpose_fusion_involution_and_scale_folding() -> None:
    """Verify transpose(transpose(A)) -> A, A @ B^T -> matmul_nt, and scale folding."""
    # Double transpose cancellation
    eg1 = TensorEGraph()
    a = tensor_expr("A", (512, 256), dtype_bytes=2)
    root1 = eg1.add_expr(transpose_expr(transpose_expr(a)))
    eg1.saturate()
    res1 = eg1.extract_optimal(root1, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res1.best_expr.op == "tensor"
    assert res1.best_expr.attr("name") == "A"
    assert res1.cost_after.io_bytes == 0.0
    assert "transpose_matmul_fusion" in res1.applied_rules

    # Fused transpose + scale folding: scale(A @ B^T, 0.25) -> matmul_nt_scaled(A, B, 0.25)
    eg2 = TensorEGraph()
    m1 = tensor_expr("M1", (1024, 512), dtype_bytes=2)
    m2 = tensor_expr("M2", (1024, 512), dtype_bytes=2)
    root2 = eg2.add_expr(scale_expr(matmul_expr(m1, transpose_expr(m2)), 0.25))
    eg2.saturate()
    res2 = eg2.extract_optimal(root2, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res2.best_expr.op == "matmul_nt_scaled"
    assert res2.best_expr.attr("factor") == pytest.approx(0.25)
    assert res2.cost_after.io_bytes < res2.cost_before.io_bytes
    assert res2.i_o_reduction_x > 1.8


def test_egraph_associative_scan_parallelization() -> None:
    """seq_scan(A, B) rewrites to parallel_assoc_scan(A, B) cutting HBM traffic 5x -> 3x."""
    eg = TensorEGraph()
    a = tensor_expr("A", (8, 4096, 1024), dtype_bytes=2)
    b = tensor_expr("B", (8, 4096, 1024), dtype_bytes=2)
    root = eg.add_expr(seq_scan_expr(a, b))
    sat = eg.saturate()
    assert sat.saturated

    res = eg.extract_optimal(root, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res.best_expr.op == "parallel_assoc_scan"
    assert [arg.attr("name") for arg in res.best_expr.args] == ["A", "B"]
    assert res.i_o_reduction_x == pytest.approx(5.0 / 3.0)
    assert res.cost_after < res.cost_before
    assert "assoc_scan_parallelize" in res.applied_rules


def test_egraph_symbolic_backward_adjoints() -> None:
    """RMSNorm, LayerNorm, LogSumExp, FlashAttention, and GQA backward rewrites all reduce HBM I/O."""
    # 1. RMSNorm backward
    eg_rms = TensorEGraph()
    dy = tensor_expr("dY", (16, 2048, 4096), dtype_bytes=2)
    x = tensor_expr("X", (16, 2048, 4096), dtype_bytes=2)
    w = tensor_expr("W", (4096,), dtype_bytes=2)
    inv_rms = tensor_expr("inv_rms", (16, 2048, 1), dtype_bytes=4)
    r_rms = eg_rms.add_expr(rmsnorm_bwd_expr(dy, x, w, inv_rms, materialized=True))
    eg_rms.saturate()
    res_rms = eg_rms.extract_optimal(r_rms, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res_rms.best_expr.op == "rmsnorm_bwd_fused"
    assert res_rms.i_o_reduction_x > 2.5
    assert "rmsnorm_bwd_adjoint_fusion" in res_rms.applied_rules

    # 2. LayerNorm backward
    eg_ln = TensorEGraph()
    mean = tensor_expr("mean", (16, 2048, 1), dtype_bytes=4)
    rstd = tensor_expr("rstd", (16, 2048, 1), dtype_bytes=4)
    r_ln = eg_ln.add_expr(layernorm_bwd_expr(dy, x, w, mean, rstd, materialized=True))
    eg_ln.saturate()
    res_ln = eg_ln.extract_optimal(r_ln, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res_ln.best_expr.op == "layernorm_bwd_fused"
    assert res_ln.i_o_reduction_x > 2.8

    # 3. LogSumExp backward (direct + compositional mul(dLSE, softmax(logits)))
    eg_lse = TensorEGraph()
    d_lse = tensor_expr("dLSE", (8, 2048, 1), dtype_bytes=2)
    logits = tensor_expr("logits", (8, 2048, 32000), dtype_bytes=2)
    r_lse = eg_lse.add_expr(lse_bwd_expr(d_lse, logits, materialized=True))
    eg_lse.saturate()
    res_lse = eg_lse.extract_optimal(r_lse, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res_lse.best_expr.op == "lse_bwd_recompute"
    assert res_lse.i_o_reduction_x > 1.9

    eg_lse2 = TensorEGraph()
    comp_lse = Expr("mul", (d_lse, softmax_expr(logits)))
    r_lse2 = eg_lse2.add_expr(comp_lse)
    eg_lse2.saturate()
    res_lse2 = eg_lse2.extract_optimal(r_lse2, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res_lse2.best_expr.op == "lse_bwd_recompute"
    assert res_lse2.i_o_reduction_x > 1.95

    # 4. FlashAttention backward recompute (eliminates O(N^2) P/dP/dS HBM traffic)
    eg_fab = TensorEGraph()
    do = tensor_expr("dO", (1, 32, 4096, 128), dtype_bytes=2)
    q = tensor_expr("Q", (1, 32, 4096, 128), dtype_bytes=2)
    k = tensor_expr("K", (1, 32, 4096, 128), dtype_bytes=2)
    v = tensor_expr("V", (1, 32, 4096, 128), dtype_bytes=2)
    o = tensor_expr("O", (1, 32, 4096, 128), dtype_bytes=2)
    lse = tensor_expr("LSE", (1, 32, 4096, 1), dtype_bytes=4)
    r_fab = eg_fab.add_expr(flash_attn_bwd_expr(do, q, k, v, o, lse, materialized=True))
    eg_fab.saturate()
    res_fab = eg_fab.extract_optimal(r_fab, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res_fab.best_expr.op == "flash_attn_bwd_recompute"
    assert res_fab.i_o_reduction_x > 1.8
    assert "flash_attn_bwd_recompute_adjoint" in res_fab.applied_rules

    # 5. GQA backward group-sum reduction
    eg_gb = TensorEGraph()
    dk_q = tensor_expr("dK_q", (1, 32, 4096, 128), dtype_bytes=2)
    r_gb = eg_gb.add_expr(gqa_bwd_expr(dk_q, groups=8, materialized=True))
    eg_gb.saturate()
    res_gb = eg_gb.extract_optimal(r_gb, H100_BW_BPS, H100_FLOPS_BF16, H100_SM_SRAM_BYTES)
    assert res_gb.best_expr.op == "gqa_bwd_group_sum"
    assert res_gb.i_o_reduction_x > 1.7


def test_egraph_bounded_saturation_and_congruence_closure() -> None:
    """Saturation strictly obeys node/iteration budgets and maintains congruence closure."""
    # Budget enforcement on a 5-matrix chain
    eg = TensorEGraph()
    mats = [tensor_expr(f"M{i}", (64, 64), dtype_bytes=2) for i in range(5)]
    chain = mats[0]
    for m in mats[1:]:
        chain = matmul_expr(chain, m)
    eg.add_expr(chain)
    rep = eg.saturate(max_iters=2, max_nodes=12)
    assert rep.iterations <= 2
    assert rep.stopped_reason in {"max_nodes", "max_iters", "saturated"}

    # Congruence closure: unioning A == B merges matmul(A, C) and matmul(B, C)
    eg2 = TensorEGraph()
    a = tensor_expr("A", (32, 32))
    b = tensor_expr("B", (32, 32))
    c = tensor_expr("C", (32, 32))
    id_a = eg2.add_expr(a)
    id_b = eg2.add_expr(b)
    id_ac = eg2.add_expr(matmul_expr(a, c))
    id_bc = eg2.add_expr(matmul_expr(b, c))
    assert eg2.find(id_ac) != eg2.find(id_bc)
    eg2.union(id_a, id_b)
    eg2.rebuild()
    assert eg2.find(id_ac) == eg2.find(id_bc)

    # Every default rule cites a real Lean theorem name
    assert all(r.lean_theorem.startswith("Proofline.EGraphTV.") for r in DEFAULT_RULES)


# ============================================================================
# 2. TilingLayoutValidator Tests (Both Analytical & Z3 SMT Backends)
# ============================================================================


def _run_validator(
    tm: TileMap,
    backend: str,
    *,
    max_bank_conflict: int | None = None,
):
    validator = TilingLayoutValidator()
    if backend == "analytical":
        return validator.validate_analytical(tm, max_bank_conflict=max_bank_conflict)
    return validator.verify_tiling_smt(tm, max_bank_conflict=max_bank_conflict)


BACKENDS = ["analytical", pytest.param("z3_smt", marks=requires_z3)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiling_certifies_valid_gemm_flash_and_swizzled_smem(backend: str) -> None:
    """Certify valid 1D, 2D GEMM, 3D FlashAttention, XOR-swizzled SMEM, and MMA warp fragment."""
    # 1. Valid 2D GEMM with non-multiple shape (predicated)
    gemm_tm = TileMap(
        grid_shape=(9, 7),
        block_shape=(16, 16),
        tile_shape=(128, 128),
        output_shape=(1050, 800),
        predicated=True,
    )
    res_gemm = _run_validator(gemm_tm, backend)
    assert res_gemm.valid
    assert res_gemm.in_bounds
    assert res_gemm.race_free
    assert res_gemm.complete_coverage
    assert res_gemm.exact_multiplicity_one
    assert res_gemm.counterexamples == ()

    # 2. Valid 3D FlashAttention output (BH=32, N=1000, D=128)
    flash_tm = TileMap(
        grid_shape=(32, 16, 1),
        block_shape=(1, 16, 8),
        tile_shape=(1, 64, 128),
        output_shape=(32, 1000, 128),
        predicated=True,
    )
    res_flash = _run_validator(flash_tm, backend)
    assert res_flash.valid
    assert res_flash.exact_multiplicity_one

    # 3. Valid XOR-swizzled 32x32 FP32 shared-memory tile (Swizzle<B=5, M=0, S=5>): 1-way row & col!
    smem_fp32_swizzled = TileMap(
        grid_shape=(4, 4),
        block_shape=(32, 32),
        tile_shape=(32, 32),
        output_shape=(128, 128),
        swizzle_bits=5,
        swizzle_base=0,
        swizzle_shift=5,
        banks=32,
        elem_bytes=4,
        predicated=False,
    )
    res_swiz32 = _run_validator(smem_fp32_swizzled, backend, max_bank_conflict=1)
    assert res_swiz32.valid
    assert res_swiz32.swizzle_bijective
    assert res_swiz32.bank_report.row_conflict_degree == 1
    assert res_swiz32.bank_report.col_conflict_degree == 1
    assert res_swiz32.bank_report.conflict_free

    # 4. Valid XOR-swizzled 64x64 BF16 shared-memory tile (Swizzle<B=5, M=1, S=6>): 1-way row & col!
    smem_bf16_swizzled = TileMap(
        grid_shape=(2, 2),
        block_shape=(16, 16),
        tile_shape=(64, 64),
        output_shape=(128, 128),
        swizzle_bits=5,
        swizzle_base=1,
        swizzle_shift=6,
        banks=32,
        elem_bytes=2,
        predicated=False,
    )
    res_swiz16 = _run_validator(smem_bf16_swizzled, backend, max_bank_conflict=1)
    assert res_swiz16.valid
    assert res_swiz16.swizzle_bijective
    assert res_swiz16.bank_report.row_conflict_degree == 1
    assert res_swiz16.bank_report.col_conflict_degree == 1
    assert res_swiz16.bank_report.conflict_free

    # 5. Valid PTX mma.sync.aligned.m16n8k16 D-fragment ownership map
    mma_tm = TileMap(
        grid_shape=(4, 4),
        block_shape=(16, 8),
        tile_shape=(16, 8),
        output_shape=(64, 32),
        predicated=False,
        warp_fragment=WarpFragmentMap.mma_m16n8(),
    )
    res_mma = _run_validator(mma_tm, backend)
    assert res_mma.valid
    assert res_mma.fragment_valid


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiling_rejects_planted_oob_with_concrete_counterexample(backend: str) -> None:
    """Off-by-one unguarded tile write and off-by-one predicate must return concrete OOB witnesses."""
    # Case A: unguarded 5*16=80 writes on output length 79 -> tile=(4,), thread=(15,), idx=79
    tm_oob = TileMap(
        grid_shape=(5,),
        block_shape=(16,),
        tile_shape=(16,),
        output_shape=(79,),
        predicated=False,
    )
    res = _run_validator(tm_oob, backend)
    assert not res.valid
    assert not res.in_bounds
    oob_w = [w for w in res.counterexamples if w.kind == "oob"]
    assert len(oob_w) == 1
    w = oob_w[0]
    assert w.tile == (4,)
    assert w.thread == (15,)
    assert w.offending_idx == 79
    assert w.offending_coord == (79,)

    # Case B: off-by-one mask_bounds (<= N instead of < N)
    tm_mask_oob = TileMap(
        grid_shape=(5,),
        block_shape=(16,),
        tile_shape=(16,),
        output_shape=(79,),
        predicated=True,
        mask_bounds=(80,),
    )
    res2 = _run_validator(tm_mask_oob, backend)
    assert not res2.valid
    assert not res2.in_bounds
    assert any(w.kind == "oob" and w.offending_idx == 79 for w in res2.counterexamples)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiling_rejects_missing_boundary_tile_and_intertile_gap(backend: str) -> None:
    """Missing boundary tile and oversized tile_stride gaps must return exact uncovered coordinates."""
    # Missing boundary tile: 4*16=64 < 70 on axis 0
    tm_missing = TileMap(
        grid_shape=(4, 4),
        block_shape=(16, 16),
        tile_shape=(16, 16),
        output_shape=(70, 64),
        predicated=True,
    )
    res = _run_validator(tm_missing, backend)
    assert not res.valid
    assert res.in_bounds
    assert res.race_free
    assert not res.complete_coverage
    cov_w = [w for w in res.counterexamples if w.kind == "uncovered"]
    assert len(cov_w) == 1
    assert cov_w[0].offending_coord is not None
    assert cov_w[0].offending_coord[0] >= 64
    assert cov_w[0].offending_idx is not None and cov_w[0].offending_idx >= 64 * 64

    # Inter-tile gap: tile_stride=20 > tile_shape=16 leaves [16, 20) uncovered
    tm_gap = TileMap(
        grid_shape=(4,),
        block_shape=(16,),
        tile_shape=(16,),
        tile_strides=(20,),
        output_shape=(76,),
        predicated=True,
    )
    res_gap = _run_validator(tm_gap, backend)
    assert not res_gap.valid
    assert not res_gap.complete_coverage
    gap_w = [w for w in res_gap.counterexamples if w.kind == "uncovered"][0]
    assert gap_w.offending_idx is not None
    assert (gap_w.offending_idx % 20) >= 16


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiling_rejects_overlapping_stride_double_write_race(backend: str) -> None:
    """Overlapping tile_strides and aliasing buffer strides must fail race_free with colliding pair."""
    tm_race = TileMap(
        grid_shape=(4,),
        block_shape=(16,),
        tile_shape=(16,),
        tile_strides=(12,),
        output_shape=(52,),
        predicated=True,
    )
    res = _run_validator(tm_race, backend)
    assert not res.valid
    assert not res.race_free
    race_w = [w for w in res.counterexamples if w.kind == "write_race"]
    assert len(race_w) == 1
    w = race_w[0]
    assert w.tile is not None and w.other_tile is not None
    assert w.thread is not None and w.other_thread is not None
    assert w.tile != w.other_tile or w.thread != w.other_thread
    # Verify concrete witness actually collides at offending_idx!
    idx_a = w.tile[0] * 12 + w.thread[0]
    idx_b = w.other_tile[0] * 12 + w.other_thread[0]
    assert idx_a == idx_b == w.offending_idx

    # Stride aliasing race on 2D buffer (row stride 8 < width 16)
    tm_alias = TileMap(
        grid_shape=(1, 1),
        block_shape=(16, 16),
        tile_shape=(16, 16),
        output_shape=(16, 16),
        strides=(8, 1),
        predicated=True,
    )
    res_alias = _run_validator(tm_alias, backend)
    assert not res_alias.valid
    assert not res_alias.race_free
    assert any(w.kind == "write_race" for w in res_alias.counterexamples)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiling_rejects_32way_bank_conflict_and_bad_swizzle(backend: str) -> None:
    """Unswizzled 32x32 FP32 tile shows exact 32-way conflict; overlapping swizzle fails bijectivity."""
    # Unswizzled 32x32 FP32 tile: 32-way column bank conflict on bank 0
    tm_conflict = TileMap(
        grid_shape=(2, 2),
        block_shape=(32, 32),
        tile_shape=(32, 32),
        output_shape=(64, 64),
        swizzle_bits=0,
        banks=32,
        elem_bytes=4,
        predicated=False,
    )
    res_c = _run_validator(tm_conflict, backend, max_bank_conflict=1)
    assert not res_c.valid
    assert res_c.bank_report.row_conflict_degree == 1
    assert res_c.bank_report.col_conflict_degree == 32
    assert res_c.bank_report.worst_conflict_degree == 32
    assert not res_c.bank_report.conflict_free
    assert res_c.bank_report.offending_bank == 0
    assert len(res_c.bank_report.conflicting_lanes) == 32
    assert any(w.kind == "bank_conflict" for w in res_c.counterexamples)

    # Non-bijective CuTe Swizzle<B=4, M=2, S=2> (S == M cancels bits [2, 6) to zero)
    tm_bad_swiz = TileMap(
        grid_shape=(2, 2),
        block_shape=(16, 16),
        tile_shape=(32, 32),
        output_shape=(64, 64),
        swizzle_bits=4,
        swizzle_base=2,
        swizzle_shift=2,
        banks=32,
        elem_bytes=2,
        predicated=False,
    )
    res_bad = _run_validator(tm_bad_swiz, backend)
    assert not res_bad.valid
    assert not res_bad.swizzle_bijective
    swiz_w = [w for w in res_bad.counterexamples if w.kind == "swizzle_collision"]
    assert len(swiz_w) == 1
    a = swiz_w[0].details["addr_a"]
    b = swiz_w[0].details["addr_b"]
    assert a != b
    assert cute_swizzle_index(a, 4, 2, 2) == cute_swizzle_index(b, 4, 2, 2)

    # Overlapping-but-triangular Swizzle<B=4, M=2, S=4> (S > M) IS bijective over GF(2)
    tm_tri_swiz = TileMap(
        grid_shape=(2, 2),
        block_shape=(16, 16),
        tile_shape=(32, 32),
        output_shape=(64, 64),
        swizzle_bits=4,
        swizzle_base=2,
        swizzle_shift=4,
        banks=32,
        elem_bytes=2,
        predicated=False,
    )
    res_tri = _run_validator(tm_tri_swiz, backend)
    assert res_tri.swizzle_bijective
    assert res_tri.valid


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiling_rejects_planted_warp_fragment_race(backend: str) -> None:
    """Planted duplicate ownership in an MMA warp fragment is caught with concrete lane/reg witness."""
    good = WarpFragmentMap.mma_m16n8()
    # Corrupt lane 1 reg 0 to overwrite lane 0 reg 0's cell (0, 0)
    corrupted_rows = list(good.offsets)
    corrupted_rows[1] = ((0, 0), *corrupted_rows[1][1:])
    bad_frag = WarpFragmentMap(
        tile_shape=good.tile_shape,
        lane_count=good.lane_count,
        regs_per_lane=good.regs_per_lane,
        offsets=tuple(corrupted_rows),
    )
    tm = TileMap(
        grid_shape=(2, 2),
        block_shape=(16, 8),
        tile_shape=(16, 8),
        output_shape=(32, 16),
        predicated=False,
        warp_fragment=bad_frag,
    )
    res = _run_validator(tm, backend)
    assert not res.valid
    assert not res.fragment_valid
    assert any(w.kind == "fragment_race" and w.offending_coord == (0, 0) for w in res.counterexamples)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiling_bug1a_1b_coprime_negative_3d_and_gapped_tile_strides(backend: str) -> None:
    """Regression tests for Bug 1A (coprime/negative/3D custom strides) and Bug 1B (gapped/negative tile_strides)."""
    # Bug 1A(i): coprime 2D strides (4, 5) collide (e.g. (5, 0) and (0, 4) -> linear_idx=20)
    tm_coprime = TileMap(
        grid_shape=(2, 5),
        block_shape=(4, 2),
        tile_shape=(4, 2),
        output_shape=(7, 10),
        strides=(4, 5),
        predicated=True,
    )
    res_cop = _run_validator(tm_coprime, backend)
    assert not res_cop.valid
    assert res_cop.in_bounds
    assert not res_cop.race_free
    assert res_cop.complete_coverage
    assert any(w.kind == "write_race" for w in res_cop.counterexamples)

    # Bug 1A(ii): opposite-sign strides (4, -2) collide
    tm_oppsign = TileMap(
        grid_shape=(2, 5),
        block_shape=(4, 2),
        tile_shape=(4, 2),
        output_shape=(7, 10),
        strides=(4, -2),
        predicated=True,
    )
    res_opp = _run_validator(tm_oppsign, backend)
    assert not res_opp.valid
    assert not res_opp.race_free

    # Bug 1A(iii): strictly 3D linear combination (2, 3, 5) -> 2*1 + 3*1 + 5*(-1) = 0
    tm_3d = TileMap(
        grid_shape=(2, 2, 2),
        block_shape=(3, 3, 3),
        tile_shape=(3, 3, 3),
        output_shape=(6, 6, 6),
        strides=(2, 3, 5),
        predicated=True,
    )
    res_3d = _run_validator(tm_3d, backend)
    assert not res_3d.valid
    assert not res_3d.race_free
    assert any(w.kind == "write_race" for w in res_3d.counterexamples)

    # Bug 1A(iv): non-aliasing coprime 2D strides where spans are too small to collide
    tm_coprime_safe = TileMap(
        grid_shape=(1, 1),
        block_shape=(4, 3),
        tile_shape=(4, 3),
        output_shape=(4, 3),
        strides=(4, 5),
        predicated=True,
    )
    res_safe = _run_validator(tm_coprime_safe, backend)
    assert res_safe.race_free

    # Bug 1B(i): gapped even axis-0 (tile_strides=(2, 2, -1)) has NO race (coord 1 is unemitted)
    tm_gapped_even = TileMap(
        grid_shape=(13, 8, 1),
        block_shape=(1, 2, 64),
        tile_shape=(1, 2, 64),
        output_shape=(13, 13, 127),
        tile_strides=(2, 2, -1),
        predicated=False,
    )
    res_ge = _run_validator(tm_gapped_even, backend)
    assert res_ge.race_free
    assert not res_ge.in_bounds
    assert not res_ge.complete_coverage

    # Bug 1B(ii): negative tile stride cross-axis race ((0, 1, -2) vs (0, 0, 0) -> linear_idx=0)
    tm_neg_cross = TileMap(
        grid_shape=(1, 3, 3),
        block_shape=(32, 8, 1),
        tile_shape=(32, 8, 1),
        output_shape=(7, 32, 2),
        tile_strides=(-1, 9, -1),
        predicated=False,
    )
    res_nc = _run_validator(tm_neg_cross, backend)
    assert not res_nc.valid
    assert not res_nc.race_free
    assert any(w.kind == "write_race" for w in res_nc.counterexamples)


@requires_z3
def test_tiling_randomized_analytical_vs_z3_exact_parity() -> None:
    """250 randomized 1D/2D/3D custom-stride & negative-tile-stride cases: 0 analytical-vs-SMT mismatches."""
    import random

    rng = random.Random(1337)
    validator = TilingLayoutValidator()
    for _ in range(250):
        ndim = rng.choice([1, 2, 3])
        grid = tuple(rng.choice([1, 2, 3, 4, 7]) for _ in range(ndim))
        block = tuple(rng.choice([1, 2, 4, 8]) for _ in range(ndim))
        tile = tuple(rng.choice([b, b * 2, max(1, b // 2), rng.randint(1, 10)]) for b in block)
        out = tuple(rng.choice([1, 3, 5, 7, 10, 16, 25]) for _ in range(ndim))
        pred = rng.choice([True, False])
        strides = (
            tuple(rng.choice([-7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 11, 17]) for _ in range(ndim))
            if rng.random() < 0.7
            else None
        )
        tile_strides = (
            tuple(rng.choice([-5, -2, -1, 0, 1, 2, 3, t, t + 2, max(1, t - 1)]) for t in tile)
            if rng.random() < 0.7
            else None
        )
        mask_bounds = (
            tuple(rng.choice([0, 1, o - 1, o, o + 1]) for o in out)
            if rng.random() < 0.25
            else None
        )
        tm = TileMap(
            grid_shape=grid,
            block_shape=block,
            tile_shape=tile,
            output_shape=out,
            strides=strides,
            tile_strides=tile_strides,
            predicated=pred,
            mask_bounds=mask_bounds,
        )
        ra = validator.validate_analytical(tm)
        rs = validator.verify_tiling_smt(tm)
        assert (ra.valid, ra.in_bounds, ra.race_free, ra.complete_coverage) == (
            rs.valid,
            rs.in_bounds,
            rs.race_free,
            rs.complete_coverage,
        ), f"Analytical vs Z3 mismatch on {tm}: analytical={ra}, smt={rs}"

