"""Lower exact concurrent-resource bounds to Z3 (`z3.Q` + Farkas) and Lean, before display rounding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from proofline._native import saturation, training
from proofline.fleet.packing import (
    ConcurrentWorkloadSpec,
    packing_options,
    plan_workloads,
    tensor_demand,
)
from proofline.fleet.packing import format_bound as _format_concurrent
from proofline.fleet.packing import spill_bw_gbs as _spill_bw_gbs
from proofline.fleet.training_policy import bind_plan_target
from proofline.graph.comparability import (
    BoundLadder,
    BoundTier,
    LinearRow,
    MakespanLP,
    WallVector8,
    solve_makespan_lp_z3,
)
from proofline.graph.l1_contracts import ceil_int, floor_int
from proofline.graph.lean_utils import safe_lean_ident as _safe_id
from proofline.graph.lean_utils import write_and_verify_lean
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU

if TYPE_CHECKING:
    from proofline.fleet.system import SystemIR

_PS_PER_S: int = 10**12
_PS_PER_US: int = 10**6
_SFU_EMU_FP32_COST: int = 7  # Conservative Estrin FP32 FMA cost when SFU emulation enabled


@bind_plan_target("analysis")
def prove_concurrent_makespan_z3(
    workloads: Sequence[ConcurrentWorkloadSpec],
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    *,
    mode: str | None = None,
    vram_reserve_gib: float | None = None,
    eps_rel: float = 0.0,
    allow_sfu_emulation: bool = False,
    target_us: float | None = None,
) -> dict[str, Any]:
    """Formally certify via exact-rational `z3.Q` SMT + Farkas dual LP that under
    simultaneous multi-unit hardware conservation (independent HBM & L2 memory ports,
    TC, ALU, SFU, PCIe/VRAM pigeonhole spill, critical path, and launch queue), no
    concurrent schedule of `workloads` can finish faster than the certified floor.

    Fixes:
      - Eliminates unsound HBM+L2 serialization (models simultaneous `max(Q_hbm/B_hbm, Q_l2/B_l2)`
        matching `KTierHierarchyBounds.ktier_makespan`).
      - Eliminates float-string truncation and relative-epsilon slack in favor of
        exact directional integer `z3.Q` arithmetic and zero-slack primal-dual Farkas parity.
    """
    import z3

    assert isinstance(gpu, GPU)
    device: GPU = gpu
    mode, vram_reserve_gib = packing_options(mode, vram_reserve_gib)
    plan: saturation.CoSchedule = plan_workloads(workloads, device, mode, vram_reserve_gib)
    bound: training.Bound = plan.bound
    rep: dict[str, Any] = _format_concurrent(plan, workloads, device, mode, vram_reserve_gib)
    l2_thrash: bool = bound.evicted
    same_name_fwd: bool = plan.shared_weights

    # Exact directional integer rates [units / s] (ceiling) and demands [units] (floor)
    f_tc_s: int = ceil_int(float(device.peak_flops("bf16")))
    f_alu_s: int = ceil_int(float(device.peak_flops("fp32")))
    f_sfu_s: int = ceil_int(float(device.sfu_flops()))
    bw_hbm_s: int = ceil_int(float(device.BW))
    l2_bw_raw: float = float(getattr(device, "l2_bw_gbs", 0.0) or 0.0) * 1e9
    bw_l2_s: int = ceil_int(max(float(device.BW), l2_bw_raw))
    bw_pcie_s: int = ceil_int(max(1e9, _spill_bw_gbs(device) * 1e9))
    tau_launch_ps: int = floor_int(float(getattr(device, "tau_graph", 0.0) or 0.0) * _PS_PER_S)

    w_tc_tot: int = 0
    w_alu_tot: int = 0
    w_sfu_tot: int = 0
    q_hbm_tot: int = 0
    q_l2_tot: int = 0
    q_pcie_tot: int = floor_int(float(bound.spill))
    crit_max_ps: int = 0
    launch_count_tot: int = 0

    for p, w in enumerate(workloads):
        crit_s = float(bound.ceilings[0]) if same_name_fwd else float(w.T_crit_solo_s)
        crit_max_ps = max(crit_max_ps, floor_int(crit_s * _PS_PER_S))

        q_cold = float(w.Q_hbm_cold_bytes)
        if same_name_fwd and p > 0:
            q_cold = max(0.0, q_cold - float(w.Q_shared_weight_bytes))
        req_hbm = q_cold + (float(w.Q_l2_reused_bytes) if l2_thrash else 0.0)
        req_l2 = 0.0 if l2_thrash else float(w.Q_l2_reused_bytes)

        w_tc_tot += floor_int(tensor_demand(w, device))
        w_alu_tot += floor_int(float(w.W_alu_flops))
        w_sfu_tot += floor_int(float(w.W_sfu_flops))
        q_hbm_tot += floor_int(req_hbm)
        q_l2_tot += floor_int(req_l2)
        q_pcie_tot += floor_int(float(w.Q_pcie_bytes))
        launch_count_tot += max(0, int(getattr(w, "n_kernels", 0) or 0))

    # Build canonical zero-slack MakespanLP in exact picoseconds
    t_tc_ps = Fraction(w_tc_tot * _PS_PER_S, f_tc_s)
    t_alu_base_ps = Fraction(w_alu_tot * _PS_PER_S, f_alu_s)
    t_sfu_strict_ps = Fraction(w_sfu_tot * _PS_PER_S, f_sfu_s)
    t_hbm_ps = Fraction(q_hbm_tot * _PS_PER_S, bw_hbm_s)
    t_l2_ps = Fraction(q_l2_tot * _PS_PER_S, bw_l2_s)
    t_pcie_ps = Fraction(q_pcie_tot * _PS_PER_S, bw_pcie_s)
    t_crit_ps = Fraction(crit_max_ps, 1)
    t_launch_ps = Fraction(launch_count_tot * tau_launch_ps, 1) if launch_count_tot > 0 else Fraction(0)

    if allow_sfu_emulation and w_sfu_tot > 0:
        # Variable `y_sfu_hw in [0, w_sfu_tot]`: SFU ops executed on HW SFU;
        # remainder `(w_sfu_tot - y_sfu_hw)` emulated on FP32 ALU at cost `_SFU_EMU_FP32_COST`.
        # Exact analytical optimum of max(y/R_sfu, (W_alu + c*(N - y))/R_alu):
        c_emu = Fraction(_SFU_EMU_FP32_COST)
        y_cross = (
            Fraction(w_alu_tot) + c_emu * Fraction(w_sfu_tot)
        ) / (Fraction(f_alu_s, f_sfu_s) + c_emu)
        y_opt = min(Fraction(w_sfu_tot), max(Fraction(0), y_cross))
        t_sfu_eff_ps = y_opt * Fraction(_PS_PER_S, f_sfu_s)
        t_alu_eff_ps = (
            Fraction(w_alu_tot) + c_emu * (Fraction(w_sfu_tot) - y_opt)
        ) * Fraction(_PS_PER_S, f_alu_s)
        t_closed_ps = max(
            t_tc_ps, t_alu_eff_ps, t_sfu_eff_ps, t_hbm_ps, t_l2_ps, t_pcie_ps, t_crit_ps, t_launch_ps
        )
        lp = MakespanLP(
            var_names=("sfu_hw_ops",),
            rows=(
                LinearRow("shared_tensor_core_ceiling", Fraction(1), (Fraction(0),), t_tc_ps),
                LinearRow(
                    "shared_fp32_alu_sfu_farkas_ceiling",
                    Fraction(f_alu_s, _PS_PER_S),
                    (c_emu,),
                    Fraction(w_alu_tot) + c_emu * Fraction(w_sfu_tot),
                ),
                LinearRow(
                    "shared_sfu_hw_ceiling",
                    Fraction(f_sfu_s, _PS_PER_S),
                    (Fraction(-1),),
                    Fraction(0),
                ),
                LinearRow("sfu_hw_le_total", Fraction(0), (Fraction(-1),), Fraction(-w_sfu_tot)),
                LinearRow("shared_hbm_bandwidth_ceiling", Fraction(1), (Fraction(0),), t_hbm_ps),
                LinearRow("shared_l2_bandwidth_ceiling", Fraction(1), (Fraction(0),), t_l2_ps),
                LinearRow("shared_pcie_and_vram_spill_ceiling", Fraction(1), (Fraction(0),), t_pcie_ps),
                LinearRow("solo_critical_path_ceiling", Fraction(1), (Fraction(0),), t_crit_ps),
                LinearRow("host_launch_queue_ceiling", Fraction(1), (Fraction(0),), t_launch_ps),
            ),
        )
    else:
        t_sfu_eff_ps = t_sfu_strict_ps
        t_alu_eff_ps = t_alu_base_ps
        t_closed_ps = max(
            t_tc_ps, t_alu_eff_ps, t_sfu_eff_ps, t_hbm_ps, t_l2_ps, t_pcie_ps, t_crit_ps, t_launch_ps
        )
        lp = MakespanLP(
            var_names=(),
            rows=(
                LinearRow("shared_tensor_core_ceiling", Fraction(1), (), t_tc_ps),
                LinearRow("shared_fp32_alu_ceiling", Fraction(1), (), t_alu_eff_ps),
                LinearRow("shared_sfu_ceiling", Fraction(1), (), t_sfu_eff_ps),
                LinearRow("shared_hbm_bandwidth_ceiling", Fraction(1), (), t_hbm_ps),
                LinearRow("shared_l2_bandwidth_ceiling", Fraction(1), (), t_l2_ps),
                LinearRow("shared_pcie_and_vram_spill_ceiling", Fraction(1), (), t_pcie_ps),
                LinearRow("solo_critical_path_ceiling", Fraction(1), (), t_crit_ps),
                LinearRow("host_launch_queue_ceiling", Fraction(1), (), t_launch_ps),
            ),
        )

    farkas = solve_makespan_lp_z3(
        lp,
        T_closed_form=t_closed_ps,
        rate_walls={
            "shared_tensor_core_ceiling": (Fraction(w_tc_tot * _PS_PER_S), Fraction(f_tc_s)),
            "shared_hbm_bandwidth_ceiling": (Fraction(q_hbm_tot * _PS_PER_S), Fraction(bw_hbm_s)),
            "shared_l2_bandwidth_ceiling": (Fraction(q_l2_tot * _PS_PER_S), Fraction(bw_l2_s)),
            "shared_pcie_and_vram_spill_ceiling": (Fraction(q_pcie_tot * _PS_PER_S), Fraction(bw_pcie_s)),
        },
    )

    t_star_ps: Fraction = farkas.T_z3_exact
    # Optional explicit target or eps_rel refutation check (default eps_rel=0.0 -> zero slack!)
    if target_us is not None or eps_rel > 0.0:
        if target_us is not None:
            ref_ps = Fraction(float(target_us)).limit_denominator(10**12) * _PS_PER_US
        else:
            ref_ps = t_star_ps * Fraction(max(0.0, 1.0 - float(eps_rel))).limit_denominator(10**12)
        ref_solver = z3.Solver()
        ref_solver.set(unsat_core=True)
        T_r = z3.Real("T_conc_ps")
        xr = [z3.Real(f"x_{i}") for i in range(len(lp.var_names))]
        ref_solver.assert_and_track(T_r >= 0, "non_negative_makespan")
        for i, xv in enumerate(xr):
            ref_solver.assert_and_track(xv >= 0, f"non_neg_{lp.var_names[i]}")
        for row in lp.rows:
            lhs = z3.Q(row.a.numerator, row.a.denominator) * T_r
            terms = [z3.Q(bi.numerator, bi.denominator) * xv for bi, xv in zip(row.b, xr) if bi != 0]
            if terms:
                lhs = lhs + z3.Sum(terms)
            ref_solver.assert_and_track(lhs >= z3.Q(row.c.numerator, row.c.denominator), row.name)
        ref_solver.assert_and_track(
            T_r < z3.Q(ref_ps.numerator, ref_ps.denominator), "claim_beating_concurrent_floor"
        )
        ref_res = ref_solver.check()
        ref_unsat = ref_res == z3.unsat
        core = [str(x) for x in ref_solver.unsat_core()] if ref_unsat else []
        wit_solver = z3.Solver()
        T_w = z3.Real("T_conc_wit_ps")
        xw = [z3.Real(f"xw_{i}") for i in range(len(lp.var_names))]
        wit_solver.add(T_w == z3.Q(ref_ps.numerator, ref_ps.denominator))
        for xv in xw:
            wit_solver.add(xv >= 0)
        for row in lp.rows:
            lhs = z3.Q(row.a.numerator, row.a.denominator) * T_w
            terms = [z3.Q(bi.numerator, bi.denominator) * xv for bi, xv in zip(row.b, xw) if bi != 0]
            if terms:
                lhs = lhs + z3.Sum(terms)
            wit_solver.add(lhs >= z3.Q(row.c.numerator, row.c.denominator))
        wit_sat = wit_solver.check() == z3.sat
    else:
        ref_unsat = farkas.z3_refutation_unsat
        wit_sat = farkas.z3_tight_witness_sat
        core = list(farkas.unsat_core)

    wall8 = WallVector8(
        tc=t_tc_ps / _PS_PER_US,
        fma=t_alu_eff_ps / _PS_PER_US,
        sfu=t_sfu_eff_ps / _PS_PER_US,
        hbm=t_hbm_ps / _PS_PER_US,
        l2_smem=t_l2_ps / _PS_PER_US,
        comm=t_pcie_ps / _PS_PER_US,
        pipe=Fraction(0),
        launch=max(t_crit_ps, t_launch_ps) / _PS_PER_US,
        unit="us",
    )

    t_floor_exact_us = t_star_ps / _PS_PER_US
    t_serial_us = Fraction(float(rep.get("T_serial_queue_us", float(t_floor_exact_us)))).limit_denominator(10**9)
    t_uncond_us = max(Fraction(1, 10**6), min(t_floor_exact_us, wall8.wall_max()))
    t_alg_sched_us = max(t_uncond_us, t_floor_exact_us)
    t_meas_ref = max(t_alg_sched_us, t_serial_us)
    ladder = BoundLadder(
        t_uncond=t_uncond_us,
        t_alg=t_alg_sched_us,
        t_sched=t_alg_sched_us,
        t_meas=t_meas_ref,
        unit="us",
        label=f"concurrent_{device.name}_{len(workloads)}jobs",
    )

    return {
        **rep,
        "T_concurrent_floor_us": float(t_floor_exact_us),
        "T_floor_exact_rat": (t_star_ps.numerator, t_star_ps.denominator),
        "bound_tier": BoundTier.SCHEDULE_CLASS.name,
        "wall_vector_8": wall8.to_dict(),
        "farkas_sensitivity": farkas.to_dict(),
        "bound_ladder": ladder.to_dict(),
        "hbm_l2_concurrent_ports": True,
        "z3_refutation_unsat": bool(ref_unsat),
        "z3_tight_witness_sat": bool(wit_sat),
        "proven": bool(ref_unsat and wit_sat and farkas.zero_duality_gap and farkas.complementary_slackness_exact),
        "unsat_core": core,
    }


@bind_plan_target("analysis")
def emit_concurrent_lean4_certificate(
    workloads: Sequence[ConcurrentWorkloadSpec],
    gpu: GPU | ConstraintIR | SystemIR | None = None,
    out_path: str = "ConcurrentCert.lean",
    *,
    mode: str | None = None,
    vram_reserve_gib: float | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Emit a standalone Lean 4 (`import Std`) certificate for `P` concurrent workloads."""
    assert isinstance(gpu, GPU)
    device: GPU = gpu
    mode, vram_reserve_gib = packing_options(mode, vram_reserve_gib)
    plan: saturation.CoSchedule = plan_workloads(workloads, device, mode, vram_reserve_gib)
    bound: training.Bound = plan.bound
    rep: dict[str, Any] = _format_concurrent(plan, workloads, device, mode, vram_reserve_gib)
    l2_thrash: bool = bound.evicted
    same_name_fwd: bool = plan.shared_weights

    # Conservative directional rounding (ceil rates in units/us, floor compulsory work/bytes & critical ns)
    f_tc_us = max(1, math.ceil(float(device.peak_flops("bf16")) / 1e6))
    f_alu_us = max(1, math.ceil(float(device.peak_flops("fp32")) / 1e6))
    bw_hbm_us = max(1, math.ceil(float(device.BW) / 1e6))
    bw_pcie_us = max(1, math.ceil(max(1e9, _spill_bw_gbs(device) * 1e9) / 1e6))

    w_tc = max(0, math.floor(sum(tensor_demand(w, device) for w in workloads)))
    w_alu = max(0, math.floor(sum(float(w.W_alu_flops) for w in workloads)))
    q_hbm = 0
    for idx, w in enumerate(workloads):
        qc = float(w.Q_hbm_cold_bytes)
        if same_name_fwd and idx > 0:
            qc = max(0.0, qc - float(w.Q_shared_weight_bytes))
        q_hbm += math.floor(qc + (float(w.Q_l2_reused_bytes) if l2_thrash else 0.0))
    q_pcie = max(
        0,
        math.floor(sum(float(w.Q_pcie_bytes) for w in workloads) + bound.spill),
    )
    crit_ns = max(0, math.floor(bound.ceilings[0] * 1e9))

    t_tc_ns = (1000 * w_tc) // f_tc_us
    t_alu_ns = (1000 * w_alu) // f_alu_us
    t_hbm_ns = (1000 * q_hbm) // bw_hbm_us
    t_pcie_ns = (1000 * q_pcie) // bw_pcie_us
    t_cert_ns = max(crit_ns, t_tc_ns, t_alu_ns, t_hbm_ns, t_pcie_ns)

    ns = _safe_id(f"Concurrent_{device.name}_{len(workloads)}jobs_{mode}")
    lean_src = f"""import Std

/-!
Auto-generated Multi-Workload Concurrent Lower-Bound Certificate (`Proofline`, explicit idealized roofline model).
Device    : {device.name}
Workloads : {len(workloads)} ({mode})
-/

namespace {ns}

def peakTcPerUs   : Nat := {f_tc_us}
def peakAluPerUs  : Nat := {f_alu_us}
def bwHbmPerUs    : Nat := {bw_hbm_us}
def bwPciePerUs   : Nat := {bw_pcie_us}

def totalTcFlops  : Nat := {w_tc}
def totalAluFlops : Nat := {w_alu}
def totalHbmBytes : Nat := {q_hbm}
def totalPcieBytes: Nat := {q_pcie}
def maxCritNs     : Nat := {crit_ns}
def certifiedNs   : Nat := {t_cert_ns}

structure ValidConcurrentSchedule where
  makespanNs : Nat
  crit_ok    : maxCritNs ≤ makespanNs
  tc_ok      : 1000 * totalTcFlops ≤ peakTcPerUs * makespanNs
  alu_ok     : 1000 * totalAluFlops ≤ peakAluPerUs * makespanNs
  hbm_ok     : 1000 * totalHbmBytes ≤ bwHbmPerUs * makespanNs
  pcie_ok    : 1000 * totalPcieBytes ≤ bwPciePerUs * makespanNs

theorem concurrent_makespan_lower_bound (s : ValidConcurrentSchedule) :
    certifiedNs ≤ s.makespanNs := by
  have htc : {t_tc_ns} ≤ s.makespanNs := by
    have h1 : peakTcPerUs * {t_tc_ns} ≤ 1000 * totalTcFlops := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.tc_ok) (by decide : 0 < peakTcPerUs)
  have halu : {t_alu_ns} ≤ s.makespanNs := by
    have h1 : peakAluPerUs * {t_alu_ns} ≤ 1000 * totalAluFlops := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.alu_ok) (by decide : 0 < peakAluPerUs)
  have hhbm : {t_hbm_ns} ≤ s.makespanNs := by
    have h1 : bwHbmPerUs * {t_hbm_ns} ≤ 1000 * totalHbmBytes := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.hbm_ok) (by decide : 0 < bwHbmPerUs)
  have hpcie : {t_pcie_ns} ≤ s.makespanNs := by
    have h1 : bwPciePerUs * {t_pcie_ns} ≤ 1000 * totalPcieBytes := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.pcie_ok) (by decide : 0 < bwPciePerUs)
  have hmax :
      certifiedNs ≤ maxCritNs ∨ certifiedNs ≤ {t_tc_ns} ∨ certifiedNs ≤ {t_alu_ns} ∨
      certifiedNs ≤ {t_hbm_ns} ∨ certifiedNs ≤ {t_pcie_ns} := by decide
  rcases hmax with h | h | h | h | h
  · exact Nat.le_trans h s.crit_ok
  · exact Nat.le_trans h htc
  · exact Nat.le_trans h halu
  · exact Nat.le_trans h hhbm
  · exact Nat.le_trans h hpcie

#print axioms concurrent_makespan_lower_bound

end {ns}
"""
    lv = write_and_verify_lean(lean_src, out_path, verify=verify)
    return {
        "lean_file": out_path,
        "namespace": ns,
        "certified_ns": t_cert_ns,
        "T_concurrent_floor_us": rep["T_concurrent_floor_us"],
        "dominant_shared_bottleneck": rep["dominant_shared_bottleneck"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }
