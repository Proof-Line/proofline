"""Tests for Pillar 4: Joint Polyhedral/MILP Scheduling & Hardware-Aware Architecture Inverse Design."""

from __future__ import annotations

import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from proofline.compiler.inverse_design import (
    ArchitectureCandidate,
    ArchitectureSynthesisResult,
    JointScheduleResult,
    ScheduleEdge,
    ScheduleNode,
    resolve_hardware_spec,
    solve_joint_fusion_schedule,
    synthesize_architecture,
    verify_polyhedral_schedule,
)
from proofline.graph.comparability import WallVector8

REPO_ROOT = Path(__file__).resolve().parents[2]


def _has_z3() -> bool:
    try:
        import z3  # noqa: F401

        return True
    except Exception:
        return False


def _has_native_presets() -> bool:
    try:
        from proofline.hardware.devices import GPU_PRESETS  # noqa: F401

        return "h100" in GPU_PRESETS
    except Exception:
        return False


def _transformer_block_dag() -> tuple[list[ScheduleNode], list[ScheduleEdge]]:
    """Realistic single Transformer decoder block DAG (B=4, S=2048, d=4096, bf16).

    Mixes compute-heavy GEMMs (QKV, OutProj, GateUp, DownProj) with memory-bound
    elementwise/reduction ops (RMSNorm, Attention/Softmax, ResidualAdd, SiLU-Mul)
    plus skip connections.
    """
    mb = 1024.0 * 1024.0
    t_hidden = 16.0 * mb  # (4 * 2048 * 4096 * 2B) = 64 MB -> scale to 16 MB for crisp SRAM tests
    t_qkv = 24.0 * mb
    t_mlp = 32.0 * mb

    nodes = [
        ScheduleNode("norm1", "RMSNorm1", flops=0.15e9, read_bytes=t_hidden, write_bytes=t_hidden, act_bytes=16 * mb, can_remat=True, is_compute_heavy=False),
        ScheduleNode("qkv", "QKV_Proj", flops=420.0e9, read_bytes=t_hidden + 36 * mb, write_bytes=t_qkv, act_bytes=24 * mb, can_remat=True, is_compute_heavy=True),
        ScheduleNode("attn", "FlashAttn", flops=180.0e9, read_bytes=t_qkv, write_bytes=t_hidden, act_bytes=32 * mb, can_remat=True, is_compute_heavy=True),
        ScheduleNode("oproj", "Out_Proj", flops=280.0e9, read_bytes=t_hidden + 32 * mb, write_bytes=t_hidden, act_bytes=16 * mb, can_remat=True, is_compute_heavy=True),
        ScheduleNode("res1", "ResidualAdd1", flops=0.05e9, read_bytes=2 * t_hidden, write_bytes=t_hidden, act_bytes=16 * mb, can_remat=True, is_compute_heavy=False),
        ScheduleNode("norm2", "RMSNorm2", flops=0.15e9, read_bytes=t_hidden, write_bytes=t_hidden, act_bytes=16 * mb, can_remat=True, is_compute_heavy=False),
        ScheduleNode("mlp_up", "MLP_GateUp", flops=560.0e9, read_bytes=t_hidden + 64 * mb, write_bytes=t_mlp, act_bytes=32 * mb, can_remat=True, is_compute_heavy=True),
        ScheduleNode("silu", "SiLU_Mul", flops=0.20e9, read_bytes=t_mlp, write_bytes=t_mlp / 2, act_bytes=32 * mb, can_remat=True, is_compute_heavy=False),
        ScheduleNode("mlp_down", "MLP_Down", flops=280.0e9, read_bytes=t_mlp / 2 + 48 * mb, write_bytes=t_hidden, act_bytes=16 * mb, can_remat=True, is_compute_heavy=True),
        ScheduleNode("res2", "ResidualAdd2", flops=0.05e9, read_bytes=2 * t_hidden, write_bytes=t_hidden, act_bytes=16 * mb, can_remat=False, is_compute_heavy=False),
    ]
    edges = [
        ScheduleEdge("norm1", "qkv", tensor_bytes=t_hidden, fusible=True),
        ScheduleEdge("qkv", "attn", tensor_bytes=t_qkv, fusible=True),
        ScheduleEdge("attn", "oproj", tensor_bytes=t_hidden, fusible=True),
        ScheduleEdge("oproj", "res1", tensor_bytes=t_hidden, fusible=True),
        # Skip edge norm1 -> res1: non-fusible across full attention block
        ScheduleEdge("norm1", "res1", tensor_bytes=t_hidden, fusible=False),
        ScheduleEdge("res1", "norm2", tensor_bytes=t_hidden, fusible=True),
        ScheduleEdge("norm2", "mlp_up", tensor_bytes=t_hidden, fusible=True),
        ScheduleEdge("mlp_up", "silu", tensor_bytes=t_mlp, fusible=True),
        ScheduleEdge("silu", "mlp_down", tensor_bytes=t_mlp / 2, fusible=True),
        ScheduleEdge("mlp_down", "res2", tensor_bytes=t_hidden, fusible=True),
        # Skip edge res1 -> res2: non-fusible across MLP block
        ScheduleEdge("res1", "res2", tensor_bytes=t_hidden, fusible=False),
    ]
    return nodes, edges


# ============================================================================
# 1. Zero Top-Level External Dependencies
# ============================================================================


def test_zero_top_level_external_dependencies() -> None:
    """Importing inverse_design must NEVER eagerly import z3, numpy, or torch."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import proofline.compiler.inverse_design; "
        "bad = [m for m in ('z3', 'numpy', 'torch') if m in sys.modules]; "
        "assert bad == [], f'Forbidden top-level imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# ============================================================================
# 2. Polyhedral Legality Checker Tests
# ============================================================================


def test_polyhedral_legality_rejects_cyclic_graph() -> None:
    nodes = [
        ScheduleNode("a", "A", 1e6, 1e6, 1e6, 1e6),
        ScheduleNode("b", "B", 1e6, 1e6, 1e6, 1e6),
        ScheduleNode("c", "C", 1e6, 1e6, 1e6, 1e6),
    ]
    edges = [
        ScheduleEdge("a", "b", 1e6),
        ScheduleEdge("b", "c", 1e6),
        ScheduleEdge("c", "a", 1e6),
    ]
    report = verify_polyhedral_schedule(nodes, edges, {"a": 0, "b": 1, "c": 2})
    assert not report.is_legal
    assert report.has_cycle
    assert len(report.cycle_nodes) >= 2
    assert any("cycle" in v for v in report.violations)

    with pytest.raises(ValueError, match="Cyclic dependence"):
        solve_joint_fusion_schedule(nodes, edges, "h100", use_z3=False)


def test_polyhedral_legality_rejects_self_loop_and_dependency_violation() -> None:
    nodes = [
        ScheduleNode("a", "A", 1e6, 1e6, 1e6, 1e6),
        ScheduleNode("b", "B", 1e6, 1e6, 1e6, 1e6),
    ]
    # Dependency violation: unfused a -> b requires stage[b] >= stage[a] + 1
    bad_stage = verify_polyhedral_schedule(nodes, [ScheduleEdge("a", "b", 1e6)], {"a": 1, "b": 1})
    assert not bad_stage.is_legal
    assert any("dependence_violation" in v for v in bad_stage.violations)

    # Legal once edge a -> b is fused into stage 0
    ok_fused = verify_polyhedral_schedule(
        nodes, [ScheduleEdge("a", "b", 1e6)], {"a": 0, "b": 0}, fused_edges=[("a", "b")]
    )
    assert ok_fused.is_legal
    assert not ok_fused.has_cycle

    # Self-loop cycle
    self_loop = verify_polyhedral_schedule(
        [nodes[0]], [ScheduleEdge("a", "a", 1e6)], {"a": 0}
    )
    assert not self_loop.is_legal
    assert self_loop.has_cycle


def test_polyhedral_legality_rejects_non_convex_fusion_cycle() -> None:
    """Fusing A->C in A->B->C + A->C without fusing B creates a quotient cycle."""
    nodes = [
        ScheduleNode("a", "A", 1e6, 1e6, 1e6, 1e6),
        ScheduleNode("b", "B", 1e6, 1e6, 1e6, 1e6),
        ScheduleNode("c", "C", 1e6, 1e6, 1e6, 1e6),
    ]
    edges = [
        ScheduleEdge("a", "b", 1e6, fusible=True),
        ScheduleEdge("b", "c", 1e6, fusible=True),
        ScheduleEdge("a", "c", 1e6, fusible=True),
    ]
    report = verify_polyhedral_schedule(
        nodes, edges, {"a": 0, "b": 0, "c": 0}, fused_edges=[("a", "c")]
    )
    assert not report.is_legal
    assert report.has_cycle or any("dependence_violation" in v for v in report.violations)


# ============================================================================
# 3. Joint Fusion + Rematerialization Scheduler (Pure-Python BnB & Z3 MILP)
# ============================================================================


@pytest.mark.parametrize("use_z3", [False, True])
def test_joint_fusion_schedule_transformer_block(use_z3: bool) -> None:
    if use_z3 and not _has_z3():
        pytest.skip("z3-solver not installed in this environment")

    nodes, edges = _transformer_block_dag()
    res: JointScheduleResult = solve_joint_fusion_schedule(
        nodes, edges, "h100", sram_budget_bytes=50 * 1024 * 1024, use_z3=use_z3
    )

    assert res.is_legal is True
    assert res.solver_backend == ("z3_milp" if use_z3 else "python_exact_bnb")
    assert res.dual_lower_bound_s > 0
    assert res.dual_lower_bound_s <= res.scheduled_time_s + 1e-12
    assert res.scheduled_time_s < res.unfused_time_s
    assert res.optimality_gap_pct == pytest.approx(0.0, abs=1e-9)
    assert res.hbm_bytes_saved > 0
    assert len(res.fused_edges) >= 1
    assert res.remat_nodes == ()
    assert isinstance(res.wall_vector, WallVector8)

    # Exact rational witness contract for Pillar 5
    w = res.witness
    assert w["schema"] == "pcc-schedule-v1"
    ub = Fraction(w["ub_s"][0], w["ub_s"][1])
    lb = Fraction(w["lb_s"][0], w["lb_s"][1])
    gap = Fraction(w["max_gap_frac"][0], w["max_gap_frac"][1])
    assert ub >= lb > 0
    assert gap == (ub - lb) / lb
    assert gap == 0

    # Independent re-verification of legality & stage SRAM cap
    check = verify_polyhedral_schedule(
        nodes,
        edges,
        res.stage_assignment,
        res.fused_edges,
        sram_budget_bytes=res.sram_budget_bytes,
    )
    assert check.is_legal
    for used in res.stage_sram_bytes.values():
        assert used <= res.sram_budget_bytes + 1e-6


def test_z3_and_python_bnb_exact_parity() -> None:
    """When Z3 is installed, Z3 MILP and pure-Python exact BnB must match exact optimal makespan."""
    if not _has_z3():
        pytest.skip("z3-solver not installed in this environment")

    nodes, edges = _transformer_block_dag()
    sram_cap = 36 * 1024 * 1024  # forces selective fusion (cannot merge everything into 1 stage)
    vram_cap = 140 * 1024 * 1024  # forces selective rematerialization

    res_py = solve_joint_fusion_schedule(
        nodes, edges, "h100", sram_budget_bytes=sram_cap, vram_budget_bytes=vram_cap, use_z3=False
    )
    res_z3 = solve_joint_fusion_schedule(
        nodes, edges, "h100", sram_budget_bytes=sram_cap, vram_budget_bytes=vram_cap, use_z3=True
    )

    assert res_py.is_legal and res_z3.is_legal
    assert res_py.solver_backend == "python_exact_bnb"
    assert res_z3.solver_backend == "z3_milp"
    assert res_py.optimality_gap_pct == pytest.approx(0.0, abs=1e-9)
    assert res_z3.optimality_gap_pct == pytest.approx(0.0, abs=1e-9)
    assert math.isclose(res_z3.scheduled_time_s, res_py.scheduled_time_s, rel_tol=1e-9, abs_tol=1e-12)
    assert res_py.peak_vram_bytes <= vram_cap + 1e-6
    assert res_z3.peak_vram_bytes <= vram_cap + 1e-6


@pytest.mark.parametrize("use_z3", [False, True])
def test_sram_cap_prevents_illegal_over_fusion(use_z3: bool) -> None:
    if use_z3 and not _has_z3():
        pytest.skip("z3-solver not installed in this environment")

    mb = 1024.0 * 1024.0
    # 4-node memory-bound chain with 4 MB edges -> fusing all 3 needs 12 MB SRAM in one stage
    nodes = [
        ScheduleNode(f"n{i}", f"Op{i}", flops=1e8, read_bytes=4 * mb, write_bytes=4 * mb, act_bytes=4 * mb)
        for i in range(4)
    ]
    edges = [ScheduleEdge(f"n{i}", f"n{i+1}", tensor_bytes=4 * mb, fusible=True) for i in range(3)]

    # Budget 6 MB: each fused stage can hold at most ONE 4 MB edge (max 2 disjoint pairs: n0-n1 and n2-n3)
    res_mid = solve_joint_fusion_schedule(nodes, edges, "h100", sram_budget_bytes=6 * mb, use_z3=use_z3)
    assert res_mid.is_legal
    assert len(res_mid.fused_edges) <= 2
    assert res_mid.hbm_bytes_saved == pytest.approx(2 * len(res_mid.fused_edges) * 4 * mb)
    assert max(res_mid.stage_sram_bytes.values(), default=0.0) <= 6 * mb + 1e-6
    # Specifically optimal splits into 2 fused stages: (n0, n1) and (n2, n3) -> 2 fused edges, 16 MB saved
    assert len(res_mid.fused_edges) == 2

    # Budget 2 MB: no edge fits in SRAM -> zero fusion allowed
    res_tiny = solve_joint_fusion_schedule(nodes, edges, "h100", sram_budget_bytes=2 * mb, use_z3=use_z3)
    assert res_tiny.is_legal
    assert res_tiny.fused_edges == ()
    assert res_tiny.hbm_bytes_saved == 0.0
    assert math.isclose(res_tiny.scheduled_time_s, res_tiny.unfused_time_s, rel_tol=1e-9)


@pytest.mark.parametrize("use_z3", [False, True])
def test_tight_vram_triggers_minimal_cheap_rematerialization(use_z3: bool) -> None:
    if use_z3 and not _has_z3():
        pytest.skip("z3-solver not installed in this environment")

    nodes, edges = _transformer_block_dag()
    mb = 1024.0 * 1024.0
    total_act = sum(n.act_bytes for n in nodes)  # 216 MB total activations
    # Require shedding >= 64 MB of VRAM (cap at total_act - 64 MB = 152 MB)
    tight_vram = total_act - 64 * mb

    res = solve_joint_fusion_schedule(
        nodes, edges, "h100", sram_budget_bytes=50 * mb, vram_budget_bytes=tight_vram, use_z3=use_z3
    )
    assert res.is_legal
    assert res.peak_vram_bytes <= tight_vram + 1e-6
    assert len(res.remat_nodes) >= 2
    assert res.optimality_gap_pct == pytest.approx(0.0, abs=1e-9)
    # Must NEVER rematerialize res2 (can_remat=False)
    assert "res2" not in res.remat_nodes
    # Cheap non-compute-heavy ops (norm1, res1, norm2, silu = 16+16+16+32 = 80 MB) must be
    # prioritized over expensive GEMMs (qkv, oproj, mlp_up, mlp_down)
    heavy_remat = [nid for nid in res.remat_nodes if nid in {"qkv", "attn", "oproj", "mlp_up", "mlp_down"}]
    assert heavy_remat == [], f"Expected only cheap activations rematerialized, got {res.remat_nodes}"

    # Impossible VRAM budget (below non-rematerializable res2 = 16 MB) must fail cleanly
    with pytest.raises(ValueError):
        solve_joint_fusion_schedule(
            nodes, edges, "h100", sram_budget_bytes=50 * mb, vram_budget_bytes=8 * mb, use_z3=use_z3
        )


def test_joint_scheduler_fallback_when_z3_unavailable_or_disabled() -> None:
    """Pure-Python exact BnB works on duck-typed custom hardware with zero Z3."""
    custom_gpu = SimpleNamespace(
        name="ToyASIC",
        F=500e12,
        BW=2000e9,
        sram_bytes=32 * 1024 * 1024,
        vram_gb=24.0,
        tau_graph=1e-6,
    )
    nodes, edges = _transformer_block_dag()
    res = solve_joint_fusion_schedule(nodes, edges, custom_gpu, use_z3=False)
    assert res.is_legal
    assert res.solver_backend == "python_exact_bnb"
    assert res.optimality_gap_pct == pytest.approx(0.0, abs=1e-9)
    assert res.scheduled_time_s < res.unfused_time_s


@pytest.mark.parametrize("use_z3", [False, True])
def test_non_convex_skip_edge_sram_tradeoff_and_single_node(use_z3: bool) -> None:
    """Skip edge A->C prevents fusing A->B and B->C without also fusing A->C (polyhedral convexity)."""
    if use_z3 and not _has_z3():
        pytest.skip("z3-solver not installed in this environment")

    mb = 1024.0 * 1024.0
    nodes = [
        ScheduleNode("a", "A", 1e8, 10 * mb, 30 * mb, 10 * mb),
        ScheduleNode("b", "B", 1e8, 10 * mb, 10 * mb, 10 * mb),
        ScheduleNode("c", "C", 1e8, 30 * mb, 10 * mb, 10 * mb),
    ]
    edges = [
        ScheduleEdge("a", "b", 10 * mb, fusible=True),
        ScheduleEdge("b", "c", 10 * mb, fusible=True),
        ScheduleEdge("a", "c", 20 * mb, fusible=True),
    ]

    # Tight SRAM (25 MB): cannot fuse all 3 (40 MB > 25 MB), and cannot fuse {a->b, b->c}
    # without also fusing a->c (would violate stage[c] >= stage[a] + 1)! So at most 1 edge fused.
    res_tight = solve_joint_fusion_schedule(nodes, edges, "h100", sram_budget_bytes=25 * mb, use_z3=use_z3)
    assert res_tight.is_legal
    assert len(res_tight.fused_edges) <= 1
    assert res_tight.optimality_gap_pct == pytest.approx(0.0, abs=1e-9)

    # Generous SRAM (50 MB): fusing all 3 edges (40 MB <= 50 MB) is legal and optimal!
    res_wide = solve_joint_fusion_schedule(nodes, edges, "h100", sram_budget_bytes=50 * mb, use_z3=use_z3)
    assert res_wide.is_legal
    assert len(res_wide.fused_edges) == 3
    assert res_wide.hbm_bytes_saved == pytest.approx(80 * mb)
    assert res_wide.scheduled_time_s < res_tight.scheduled_time_s

    # Single-node DAG edge case
    single = solve_joint_fusion_schedule([nodes[0]], [], "h100", use_z3=use_z3)
    assert single.is_legal
    assert single.fused_edges == ()
    assert single.stage_assignment == {"a": 0}
    assert single.optimality_gap_pct == pytest.approx(0.0, abs=1e-9)


def test_use_z3_gracefully_falls_back_when_z3_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling use_z3=True when z3 is absent must transparently fall back to pure-Python exact BnB."""
    import proofline.compiler.inverse_design as mod

    monkeypatch.setattr(mod, "_try_import_z3", lambda: None)
    nodes, edges = _transformer_block_dag()
    res = solve_joint_fusion_schedule(nodes, edges, "h100", use_z3=True)
    assert res.is_legal
    assert res.solver_backend == "python_exact_bnb"
    assert res.optimality_gap_pct == pytest.approx(0.0, abs=1e-9)


# ============================================================================
# 4. Hardware-Aware Architecture Inverse Design Q^-1(Phi, constraints)
# ============================================================================


def _strictly_pareto_dominates(a: ArchitectureCandidate, b: ArchitectureCandidate) -> bool:
    return (
        a.step_latency_ms <= b.step_latency_ms
        and a.usd_per_1m_tok <= b.usd_per_1m_tok
        and a.peak_vram_gib <= b.peak_vram_gib
        and (
            a.step_latency_ms < b.step_latency_ms
            or a.usd_per_1m_tok < b.usd_per_1m_tok
            or a.peak_vram_gib < b.peak_vram_gib
        )
    )


@pytest.mark.parametrize(
    ("gpu_key", "param_budget_b", "context_len", "batch_size"),
    [
        ("h100", 8.0, 32768, 4),
        ("rtx5090_measured", 7.0, 16384, 4),
        ("a10_measured", 3.0, 16384, 4),
    ],
)
def test_synthesize_architecture_three_gpus_vram_budget_and_pareto(
    gpu_key: str, param_budget_b: float, context_len: int, batch_size: int
) -> None:
    """Verify VRAM feasibility, +/-10% param budget, head divisibility, wall diagnosis, and Pareto frontier."""
    hw = resolve_hardware_spec(gpu_key)
    res: ArchitectureSynthesisResult = synthesize_architecture(
        gpu_key,
        param_budget_b=param_budget_b,
        context_len=context_len,
        batch_size=batch_size,
        dtype="bf16",
        kv_dtype="fp8",
        mode="decode",
        include_recurrent=True,
        include_moe=True,
        include_mla=True,
        max_candidates=256,
    )

    assert res.evaluated_count >= 20
    assert res.feasible_count >= 5
    assert len(res.pareto_frontier) >= 1
    assert res.ridge_point_flops_per_byte == pytest.approx(hw.ridge_point("bf16"), rel=1e-9)

    # Every feasible candidate satisfies hard architectural & VRAM constraints
    for c in res.all_feasible:
        assert c.peak_vram_gib <= hw.usable_vram_gib + 1e-9
        assert 0.90 * param_budget_b <= c.total_params_b <= 1.10 * param_budget_b
        assert c.d_model % c.n_q_heads == 0
        assert c.n_q_heads % c.n_kv_heads == 0
        assert c.head_dim == c.d_model // c.n_q_heads
        assert c.effective_layers == c.n_layers * c.recurrent_steps
        assert c.step_latency_ms > 0
        assert c.arithmetic_intensity > 0
        assert 0.0 < c.ridge_utilization <= 1.0 + 1e-12
        assert c.usd_per_1m_tok >= 0.0
        assert c.sits_on_wall in {"HBM", "TC", "VRAM"}
        assert len(c.wall_explanation) > 10
        assert isinstance(c.wall_vector, WallVector8)

    # Frontier must be genuinely Pareto-undominated (NO frontier member dominates another)
    frontier = res.pareto_frontier
    for i in range(len(frontier)):
        for j in range(len(frontier)):
            if i == j:
                continue
            assert not _strictly_pareto_dominates(frontier[i], frontier[j]), (
                f"Frontier violation on {gpu_key}: {frontier[i].name} dominates {frontier[j].name}"
            )

    # Every non-frontier feasible candidate must be dominated by at least one frontier candidate
    frontier_names = {c.name for c in frontier}
    for c in res.all_feasible:
        if c.name not in frontier_names:
            assert any(_strictly_pareto_dominates(f, c) for f in frontier), (
                f"Feasible candidate {c.name} excluded from frontier without a dominating frontier point"
            )


def test_long_context_tight_vram_compressed_architectures_beat_mha() -> None:
    """Under long-context / tight-VRAM regimes, MLA / GQA / MoE / recurrent beat naive MHA."""
    # RTX 5090 (32 GiB): 7B BF16 weights ~13 GiB leaves ~19 GiB for KV cache at 64k context x batch 4
    res_5090 = synthesize_architecture(
        "rtx5090_measured",
        param_budget_b=7.0,
        context_len=65536,
        batch_size=4,
        dtype="bf16",
        kv_dtype="fp8",
        mode="decode",
        include_recurrent=True,
        include_moe=True,
        include_mla=True,
        max_candidates=256,
    )
    assert len(res_5090.pareto_frontier) >= 1
    frontier_families = {c.family for c in res_5090.pareto_frontier}
    # Naive MHA should NOT survive on the Pareto frontier under 64k long-context tight VRAM
    assert "mha" not in frontier_families, f"Naive MHA unexpectedly on frontier: {frontier_families}"
    assert frontier_families & {"mla", "gqa", "moe", "moe_mla", "recurrent_gqa", "recurrent_mla"}

    # Compare KV cache size of best compressed frontier candidate vs any feasible MHA (or confirm all MHA OOMed)
    feasible_mha = [c for c in res_5090.all_feasible if c.family == "mha"]
    best_compressed = min(res_5090.pareto_frontier, key=lambda c: c.kv_cache_gib)
    if feasible_mha:
        min_mha_kv = min(c.kv_cache_gib for c in feasible_mha)
        assert best_compressed.kv_cache_gib < min_mha_kv
    else:
        # Even stronger: MHA OOMed while compressed architectures fit!
        assert res_5090.infeasible_vram_count > 0

    # A10 (22.06 GiB usable): 3B model at 65536 context x batch 8 -> tight VRAM, MLA/GQA/recurrent win
    res_a10 = synthesize_architecture(
        "a10_measured",
        param_budget_b=3.0,
        context_len=65536,
        batch_size=8,
        dtype="bf16",
        kv_dtype="fp8",
        mode="decode",
        include_recurrent=True,
        include_moe=False,
        include_mla=True,
        max_candidates=256,
    )
    assert len(res_a10.pareto_frontier) >= 1
    a10_fams = {c.family for c in res_a10.pareto_frontier}
    assert "mha" not in a10_fams
    assert a10_fams & {"mla", "gqa", "recurrent_gqa", "recurrent_mla"}


def test_recurrent_depth_candidates_and_prefill_vs_decode_wall_shift() -> None:
    """Verify recurrent-depth architectures appear in search and prefill shifts AI toward TC wall."""
    res_decode = synthesize_architecture(
        "h100",
        param_budget_b=8.0,
        context_len=8192,
        batch_size=1,
        dtype="bf16",
        kv_dtype="fp8",
        mode="decode",
        include_recurrent=True,
        include_moe=True,
        include_mla=True,
        max_candidates=128,
    )
    res_prefill = synthesize_architecture(
        "h100",
        param_budget_b=8.0,
        context_len=8192,
        batch_size=1,
        dtype="bf16",
        kv_dtype="fp8",
        mode="prefill",
        include_recurrent=True,
        include_moe=True,
        include_mla=True,
        max_candidates=128,
    )

    rec_cands = [c for c in res_decode.all_feasible if c.recurrent_steps > 1]
    assert len(rec_cands) >= 1
    assert all(c.effective_layers == c.n_layers * c.recurrent_steps for c in rec_cands)

    # Decode batch=1 sits on HBM wall; 8k prefill has much higher arithmetic intensity and hits TC wall
    avg_ai_decode = sum(c.arithmetic_intensity for c in res_decode.pareto_frontier) / len(res_decode.pareto_frontier)
    avg_ai_prefill = sum(c.arithmetic_intensity for c in res_prefill.pareto_frontier) / len(res_prefill.pareto_frontier)
    assert avg_ai_prefill > 10.0 * avg_ai_decode
    assert any(c.sits_on_wall == "TC" for c in res_prefill.pareto_frontier)
    assert any(c.sits_on_wall == "HBM" for c in res_decode.pareto_frontier)


def test_synthesize_architecture_accepts_real_proofline_gpu_objects() -> None:
    """When C++23 `_native` + `GPU_PRESETS` is available (WSL), real GPU objects work seamlessly."""
    if not _has_native_presets():
        pytest.skip("Native GPU_PRESETS not available in this Python environment")

    from proofline.hardware.devices import GPU_PRESETS

    for key, budget in (("h100", 8.0), ("rtx5090_measured", 7.0), ("a10_measured", 3.0)):
        gpu_obj = GPU_PRESETS[key]
        res = synthesize_architecture(
            gpu_obj,
            param_budget_b=budget,
            context_len=16384,
            batch_size=2,
            dtype="bf16",
            kv_dtype="fp8",
            mode="decode",
            max_candidates=96,
        )
        assert res.gpu_name == gpu_obj.name
        assert len(res.pareto_frontier) >= 1
        assert all(c.peak_vram_gib <= gpu_obj.usable_vram_bytes() / (1024**3) + 1e-9 for c in res.pareto_frontier)
