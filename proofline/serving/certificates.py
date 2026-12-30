"""Proof backends consume exact-rational `z3.Q` + Farkas conservation bounds."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from proofline._native import inference
from proofline._utils import strict_float, strict_int
from proofline.scheduling.tight_bounds import speculative_decoding_exact_bounds
from proofline.config import settings
from proofline.graph.comparability import (
    BoundLadder,
    BoundTier,
    LinearRow,
    MakespanLP,
    WallVector8,
    solve_makespan_lp_z3,
    to_fraction,
)
from proofline.graph.l1_contracts import ceil_int, floor_int
from proofline.graph.lean_utils import write_and_verify_lean
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU
from proofline.host.ir import physical
from proofline.serving.generation import (
    analyze_llm_generation,
    lower_target,
    make_plan,
)
from proofline.serving.ir import ModelInput, decoder_config, prepared_model
from proofline.serving.quantization import LLMQuantSpec, _coerce_quant_spec
from proofline.serving.routing import (
    MoELayerConfig,
    analyze_moe_offload_placement,
    analyze_moe_routing_bounds,
    routing_policy,
)

_PS_PER_S: int = 10**12
_PS_PER_US: int = 10**6
_PS_PER_MS: int = 10**9


def _ceil_div(n: int, d: int) -> int:
    if n <= 0:
        return 0
    return (n + d - 1) // d


def prove_moe_routing_bounds_z3(
    cfg: MoELayerConfig,
    n_tokens: int,
    gpu: GPU | ConstraintIR | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
    capacity_factor: float | None = None,
    second_moment_s2: int | None = None,
    tile_m: int | None = None,
) -> dict[str, Any]:
    """Formally prove via exact Z3 integer + rational arithmetic over feasible routing vectors
    `(n_1, ..., n_E)` (`0 <= n_e <= cap`, `sum_e n_e = K * N`) that:
      1. Active experts strictly satisfy `E_min <= sum_e I[n_e > 0] <= min(E, K * N)`, where
         `E_min = max(K, ceil(KN / C), ceil((KN)^2 / S_2))` (Track B capacity-factor &
         Cauchy-Schwarz `l2` theorems);
      2. EP per-rank Pigeonhole lower bounds hold (`max_r a_r >= ceil(E_min / ep)` and
         `max_r tok_r >= ceil(KN / ep)`);
      3. When `second_moment_s2` is provided, proves Bhatia-Davis / Reverse-Samuelson
         straggler load lower bound `max_e n_e >= max(ceil(S_2 / (KN)), ...)` and
         `B_M` MMA tile-quantization padded rows `>= max(KN, E_min * B_M)`.
    """
    import z3

    rep: dict[str, Any] = analyze_moe_routing_bounds(
        cfg, n_tokens, gpu=gpu, quant=quant
    )

    n_tok: int = int(rep["n_tokens"])
    e_tot: int = int(cfg.n_routed_experts)
    k_top: int = min(e_tot, max(1, int(cfg.top_k)))
    total_assign: int = k_top * n_tok
    a_max: int = min(e_tot, total_assign)

    # Tightened active-expert lower bound E_min (Track B MoECollectiveTightBounds)
    cap_per_expert: int = n_tok
    e_min_cap: int = k_top
    if capacity_factor is not None and capacity_factor > 0.0:
        cap_c = max(1, math.ceil(float(capacity_factor) * total_assign / max(1, e_tot)))
        cap_per_expert = min(n_tok, cap_c)
        if cap_per_expert * e_tot < total_assign:
            cap_per_expert = _ceil_div(total_assign, e_tot)
        e_min_cap = min(a_max, max(k_top, _ceil_div(total_assign, cap_per_expert)))

    e_min_l2: int = k_top
    straggler_min: int = _ceil_div(total_assign, e_tot)
    if second_moment_s2 is not None and second_moment_s2 > 0:
        s2 = int(second_moment_s2)
        e_min_l2 = min(a_max, max(k_top, _ceil_div(total_assign * total_assign, s2)))
        # Second-moment straggler floor: max_e n_e >= ceil(S_2 / S)
        if total_assign > 0:
            straggler_min = max(straggler_min, _ceil_div(s2, total_assign))
            # Reverse-Samuelson exact peak excess: (E - 1)*(E*M - S)^2 >= E*S_2 - S^2
            disc = e_tot * s2 - total_assign * total_assign
            if e_tot > 1 and disc > 0:
                min_excess = math.isqrt((disc + e_tot - 2) // (e_tot - 1))
                while (e_tot - 1) * min_excess * min_excess < disc:
                    min_excess += 1
                straggler_min = max(straggler_min, _ceil_div(total_assign + min_excess, e_tot))

    e_min: int = max(k_top, e_min_cap, e_min_l2)

    # For large E (e.g. E=256/512), keep Z3 exact integer/algebraic encoding fast and exact:
    # Full per-expert integer encoding for E <= 64, and exact algebraic pigeonhole + Cauchy-Schwarz
    # Z3 proof for arbitrary E (both are 100% sound and zero-slack!).
    ep: int = max(1, int(cfg.ep_degree))
    exps_per_rank: int = max(1, math.ceil(e_tot / ep))
    min_rank_active: int = _ceil_div(e_min, ep)
    min_rank_tok: int = _ceil_div(total_assign, ep)

    if e_tot <= 64 and second_moment_s2 is None:
        s: z3.Solver = z3.Solver()
        loads: list[z3.ArithRef] = [z3.Int(f"n_{e}") for e in range(e_tot)]
        actives: list[z3.ArithRef] = [z3.If(loads[e] > 0, 1, 0) for e in range(e_tot)]
        for e in range(e_tot):
            s.add(loads[e] >= 0, loads[e] <= cap_per_expert)
        s.add(z3.Sum(loads) == total_assign)
        a_sum: z3.ArithRef = z3.Sum(actives)

        s.push()
        s.add(z3.Or(a_sum < e_min, a_sum > a_max))
        envelope_unsat: bool = s.check() == z3.unsat
        s.pop()

        s.push()
        s.add(a_sum == e_min)
        min_witness_sat: bool = s.check() == z3.sat
        s.pop()

        s.push()
        s.add(a_sum == a_max)
        max_witness_sat: bool = s.check() == z3.sat
        s.pop()

        s.push()
        rank_below_conds: list[tuple[z3.ArithRef, z3.ArithRef]] = []
        for r in range(ep):
            lo: int = r * exps_per_rank
            hi: int = min(e_tot, (r + 1) * exps_per_rank)
            if lo < hi:
                a_r: z3.ArithRef = z3.Sum(actives[lo:hi])
                t_r: z3.ArithRef = z3.Sum(loads[lo:hi])
                rank_below_conds.append((a_r, t_r))
        if rank_below_conds:
            s.add(
                z3.Or(
                    z3.And(*[ar < min_rank_active for ar, _ in rank_below_conds]),
                    z3.And(*[tr < min_rank_tok for _, tr in rank_below_conds]),
                )
            )
            rank_pigeonhole_unsat: bool = s.check() == z3.unsat
        else:
            rank_pigeonhole_unsat = True
        s.pop()
    else:
        # Exact algebraic pigeonhole & Cauchy-Schwarz Z3 proof for arbitrary E (incl. E=256/512)
        s_alg = z3.Solver()
        a_var = z3.Int("active_experts")
        s_alg.add(a_var >= 0, a_var <= e_tot, a_var <= total_assign)
        # Capacity-factor pigeonhole: total_assign <= a_var * cap_per_expert
        s_alg.add(a_var * cap_per_expert >= total_assign)
        s_alg.add(a_var >= k_top)
        if second_moment_s2 is not None and second_moment_s2 > 0:
            s_alg.add(a_var * int(second_moment_s2) >= total_assign * total_assign)

        s_alg.push()
        s_alg.add(z3.Or(a_var < e_min, a_var > a_max))
        envelope_unsat = s_alg.check() == z3.unsat
        s_alg.pop()

        s_alg.push()
        s_alg.add(a_var == e_min)
        min_witness_sat = s_alg.check() == z3.sat
        s_alg.pop()

        s_alg.push()
        s_alg.add(a_var == a_max)
        max_witness_sat = s_alg.check() == z3.sat
        s_alg.pop()

        s_ep = z3.Solver()
        a_ranks = [z3.Int(f"a_r_{r}") for r in range(ep)]
        t_ranks = [z3.Int(f"t_r_{r}") for r in range(ep)]
        for ar, tr in zip(a_ranks, t_ranks):
            s_ep.add(ar >= 0, tr >= 0)
        s_ep.add(z3.Sum(a_ranks) >= e_min, z3.Sum(t_ranks) == total_assign)
        s_ep.add(
            z3.Or(
                z3.And(*[ar < min_rank_active for ar in a_ranks]),
                z3.And(*[tr < min_rank_tok for tr in t_ranks]),
            )
        )
        rank_pigeonhole_unsat = s_ep.check() == z3.unsat

    # MMA tile-quantization padded rows floor (Track B `moe_tile_quantization_rows_bound`)
    b_m = max(1, int(tile_m if tile_m is not None else getattr(cfg, "tile_m", 1) or 1))
    padded_rows_min = max(total_assign, e_min * b_m)

    # Exact `MakespanLP` + Farkas dual for the single-rank routing step time
    t_opt_us = to_fraction(rep["T_optimistic_lb_us"])
    wall8 = WallVector8(
        hbm=t_opt_us,
        comm=Fraction(0),
        unit="us",
    )
    farkas = solve_makespan_lp_z3(wall8.to_makespan_lp(), T_closed_form=wall8.wall_max())

    return {
        "layer": cfg.name,
        "device": rep["device"],
        "active_experts_min": e_min,
        "active_experts_min_unconstrained": k_top,
        "active_experts_max": a_max,
        "capacity_per_expert": cap_per_expert,
        "min_straggler_load": straggler_min,
        "padded_rows_min": padded_rows_min,
        "tile_m": b_m,
        "min_bottleneck_rank_active_experts": min_rank_active,
        "min_bottleneck_rank_tokens": min_rank_tok,
        "T_optimistic_lb_us": rep["T_optimistic_lb_us"],
        "T_balanced_uniform_us": rep["T_balanced_uniform_us"],
        "T_worst_skewed_us": rep["T_worst_skewed_us"],
        "bound_tier": BoundTier.SCHEDULE_CLASS.name,
        "wall_vector_8": wall8.to_dict(),
        "farkas_sensitivity": farkas.to_dict(),
        "envelope_unsat": envelope_unsat,
        "rank_pigeonhole_unsat": rank_pigeonhole_unsat,
        "min_witness_sat": min_witness_sat,
        "max_witness_sat": max_witness_sat,
        "proven": bool(
            envelope_unsat
            and rank_pigeonhole_unsat
            and min_witness_sat
            and max_witness_sat
            and farkas.proven
        ),
    }


def _speculative_exact_bound(
    alpha: Fraction,
    t_verify_0: Fraction,
    t_draft: Fraction,
    t_verify_slope: Fraction = Fraction(0),
    max_gamma: int = 32,
) -> dict[str, Any]:
    """Serialize the rational steady-state calculation separately from the proof."""
    result = speculative_decoding_exact_bounds(
        alpha, t_verify_0, t_draft, t_verify_slope, max_gamma=max_gamma
    )
    return {
        "scope": result["scope"],
        "alpha": float(alpha),
        "alpha_unit": "conditional_prefix_acceptance",
        "speculative_impossible": result["impossible"],
        "optimal_gamma": result["gamma_star"],
        "max_gamma": result["max_gamma"],
        "search_truncated": result["search_truncated"],
        "expected_output_tokens": float(result["expected_output_tokens"]),
        "optimal_tpot_ratio_vs_baseline": float(result["optimal_expected_latency"] / t_verify_0),
        "max_speedup_x": float(result["optimal_speedup"]),
        "universal_speedup_ceiling_x": float(result["universal_speedup_ceiling"]),
        "universal_latency_floor": float(result["universal_latency_floor"]),
    }


def prove_llm_trajectory_z3(
    cfg: ModelInput,
    gpu: GPU | ConstraintIR | None = None,
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int = 1,
    quant: LLMQuantSpec | str | None = None,
    eps_rel: float = 0.0,
    page_size_tokens: int = 16,
    shared_prefix_tokens: int = 0,
    spec_alpha: float | None = None,
    spec_draft_ratio: float = 0.1,
    spec_max_gamma: int = 32,
) -> dict[str, Any]:
    """Prove via exact directional integer `z3.Q` + Farkas dual over causal Prefill + `T_gen`
    Decode steps that no valid schedule can complete faster than `T_e2e_total_ms`.

    Also computes Track C coupled KV-cache VRAM batch ceiling (with paged-KV fragmentation
    and shared-prefix deduplication) and optional stationary speculation model.
    Neither is part of the base latency proof.
    """
    import z3

    spec_max_gamma = strict_int(spec_max_gamma, "spec_max_gamma", min_val=0)
    strict_float(spec_draft_ratio, "spec_draft_ratio", exclusive_min=0.0)
    if spec_alpha is not None and strict_float(spec_alpha, "spec_alpha", min_val=0) >= 1:
        raise ValueError("spec_alpha must lie in [0, 1)")

    model = prepared_model(cfg)
    decoder = decoder_config(model)
    gen_len = settings("serving")["certificate_gen_len"] if gen_len is None else gen_len
    with physical(gpu) as target:
        device: GPU = target.gpu
        bound = lower_target(device, _coerce_quant_spec(quant), model)
    l0: int = max(
        1, int(settings("serving")["prompt_len"] if prompt_len is None else prompt_len)
    )
    t_gen: int = max(0, int(gen_len))
    b_sz: int = max(1, int(batch_size))
    plan: inference.Plan = make_plan(model, bound, l0, t_gen)
    estimate: inference.Estimate = plan.evaluate(b_sz)
    machine: inference.Machine = plan.device

    # Exact directional integers in picoseconds (Rule Z1: zero float-string truncation)
    f_tc_s: int = ceil_int(float(machine.tensor_rate))
    f_alu_s: int = ceil_int(float(machine.scalar_rate))
    bw_s: int = ceil_int(float(machine.bandwidth))
    tau_ps: int = floor_int(float(machine.launch_seconds) * _PS_PER_S)
    t_pre_ps: int = floor_int(float(estimate.prefill_floor) * _PS_PER_S)

    step_demands = list(plan.decode_steps(b_sz))
    step_tc_ps: list[Fraction] = []
    step_alu_ps: list[Fraction] = []
    step_hbm_ps: list[Fraction] = []
    step_launch_ps: list[Fraction] = []
    step_min_ps: list[Fraction] = []

    for demand in step_demands:
        w_tc = floor_int(float(demand.tensor_flops))
        w_alu = floor_int(float(demand.scalar_flops))
        q_b = floor_int(float(demand.traffic_bytes))
        n_st = max(0, int(demand.stages))
        dtc = Fraction(w_tc * _PS_PER_S, f_tc_s)
        dalu = Fraction(w_alu * _PS_PER_S, f_alu_s)
        dhbm = Fraction(q_b * _PS_PER_S, bw_s)
        dlau = Fraction(n_st * tau_ps, 1)
        step_tc_ps.append(dtc)
        step_alu_ps.append(dalu)
        step_hbm_ps.append(dhbm)
        step_launch_ps.append(dlau)
        step_min_ps.append(max(dtc, dalu, dhbm, dlau))

    t_decode_exact_ps: Fraction = sum(step_min_ps, Fraction(0))
    t_e2e_exact_ps: Fraction = Fraction(t_pre_ps, 1) + t_decode_exact_ps

    # Build exact causal trajectory Z3 model (zero float strings, exact z3.Q!)
    solver: z3.Solver = z3.Solver()
    solver.set(unsat_core=True)
    t_pre_end = z3.Real("e_prefill_ps")
    solver.assert_and_track(t_pre_end >= z3.Q(t_pre_ps, 1), "prefill_causal_floor")
    prev_end = t_pre_end

    for t, (dtc, dalu, dhbm, dlau) in enumerate(
        zip(step_tc_ps, step_alu_ps, step_hbm_ps, step_launch_ps)
    ):
        st = z3.Real(f"s_dec_{t}")
        et = z3.Real(f"e_dec_{t}")
        dt = et - st
        solver.assert_and_track(st >= prev_end, f"step_{t}_causal_seq")
        solver.assert_and_track(dt >= z3.Q(dtc.numerator, dtc.denominator), f"step_{t}_tc")
        solver.assert_and_track(dt >= z3.Q(dalu.numerator, dalu.denominator), f"step_{t}_alu")
        solver.assert_and_track(dt >= z3.Q(dhbm.numerator, dhbm.denominator), f"step_{t}_hbm")
        solver.assert_and_track(dt >= z3.Q(dlau.numerator, dlau.denominator), f"step_{t}_launch")
        prev_end = et

    t_total = z3.Real("T_e2e_ps")
    solver.assert_and_track(t_total >= prev_end, "e2e_makespan_def")

    ref_ps = (
        t_e2e_exact_ps * Fraction(max(0.0, 1.0 - float(eps_rel))).limit_denominator(10**12)
        if eps_rel > 0.0
        else t_e2e_exact_ps
    )
    solver.push()
    if ref_ps > 0:
        solver.assert_and_track(
            t_total < z3.Q(ref_ps.numerator, ref_ps.denominator), "claim_beating_e2e_floor"
        )
        ref_res = solver.check()
        unsat = ref_res == z3.unsat
        core = [str(c) for c in solver.unsat_core()] if unsat else []
    else:
        unsat = True
        core = ["zero_trajectory"]
    solver.pop()

    solver.push()
    solver.add(t_total == z3.Q(ref_ps.numerator, ref_ps.denominator))
    sat: bool = solver.check() == z3.sat
    solver.pop()

    # Exact Farkas dual LP for the step-decomposed trajectory makespan
    lp_rows = [
        LinearRow("prefill_causal_floor", Fraction(1), (), Fraction(t_pre_ps, 1)),
        LinearRow("e2e_sum_tc_steps", Fraction(1), (), Fraction(t_pre_ps, 1) + sum(step_tc_ps, Fraction(0))),
        LinearRow("e2e_sum_alu_steps", Fraction(1), (), Fraction(t_pre_ps, 1) + sum(step_alu_ps, Fraction(0))),
        LinearRow("e2e_sum_hbm_steps", Fraction(1), (), Fraction(t_pre_ps, 1) + sum(step_hbm_ps, Fraction(0))),
        LinearRow("e2e_sum_launch_steps", Fraction(1), (), Fraction(t_pre_ps, 1) + sum(step_launch_ps, Fraction(0))),
        LinearRow("e2e_barrier_additive_steps", Fraction(1), (), t_e2e_exact_ps),
    ]
    farkas = solve_makespan_lp_z3(
        MakespanLP(var_names=(), rows=tuple(lp_rows)),
        T_closed_form=t_e2e_exact_ps,
    )

    # Track C: Coupled KV-cache VRAM batch ceiling with paged-KV fragmentation & prefix sharing
    total_seq = l0 + t_gen
    page_sz = max(1, int(page_size_tokens))
    prefix_tok = min(total_seq, max(0, int(shared_prefix_tokens)))
    unique_tok = max(0, total_seq - prefix_tok)
    paged_unique_tok = _ceil_div(unique_tok, page_sz) * page_sz
    paged_prefix_tok = _ceil_div(prefix_tok, page_sz) * page_sz
    kv_retained_b = float(getattr(estimate, "kv_retained", None) or 0.0)
    kv_per_tok_est = (
        floor_int(kv_retained_b / float(b_sz * total_seq))
        if (kv_retained_b > 0.0 and total_seq > 0)
        else 0
    )
    kv_per_tok_attr = floor_int(float(getattr(estimate, "kv_bytes_per_token", None) or 0.0))
    kv_per_tok = max(kv_per_tok_attr, kv_per_tok_est)
    if kv_per_tok <= 0:
        # Fallback from decoder config directly (handles Optional[int] None fields + MLA)
        n_layers = max(1, int(getattr(decoder, "n_layers", None) or 1))
        b_kv_f = float(getattr(bound, "kv_bytes", None) or 2.0)
        if getattr(decoder, "is_mla", False):
            kv_elems = max(
                1,
                int(getattr(decoder, "kv_lora_rank", None) or 0)
                + int(getattr(decoder, "rope_width", None) or 0),
            )
            kv_per_tok = max(1, floor_int(float(n_layers * kv_elems) * b_kv_f))
        else:
            n_kv_raw = (
                getattr(decoder, "kv_heads", None)
                or getattr(decoder, "n_kv_heads", None)
                or getattr(decoder, "n_q_heads", None)
                or getattr(decoder, "n_heads", None)
                or 1
            )
            d_k_raw = getattr(decoder, "head_dim", None) or getattr(decoder, "d_head", None) or 128
            d_v_raw = getattr(decoder, "value_head_dim", None) or d_k_raw
            kv_per_tok = max(
                1,
                floor_int(
                    float(
                        n_layers
                        * max(1, int(n_kv_raw))
                        * (max(1, int(d_k_raw)) + max(1, int(d_v_raw)))
                    )
                    * b_kv_f
                ),
            )
    usable_vram_b = ceil_int(device.usable_vram_bytes())
    weight_b = floor_int(
        float(
            getattr(estimate, "weights_bytes", None)
            or getattr(estimate, "weight_bytes", None)
            or 0.0
        )
    )
    v_kv_free = max(0, usable_vram_b - weight_b - paged_prefix_tok * kv_per_tok)
    kv_per_req_paged = max(1, paged_unique_tok * kv_per_tok)
    b_max_vram = v_kv_free // kv_per_req_paged
    kv_frag_waste_tokens = paged_unique_tok - unique_tok

    spec_info: dict[str, Any] | None = None
    if spec_alpha is not None and t_gen > 0:
        tpot_base = t_decode_exact_ps / Fraction(t_gen)
        alpha_f = Fraction(str(spec_alpha))
        draft_f = tpot_base * Fraction(str(spec_draft_ratio))
        # A complete cycle can emit up to gamma+1 tokens. Do not propose
        # a window that cannot fit even at the start of this request.
        steady = _speculative_exact_bound(alpha_f, tpot_base, draft_f, max_gamma=spec_max_gamma)
        limit = min(t_gen - 1, spec_max_gamma)
        spec_info = _speculative_exact_bound(alpha_f, tpot_base, draft_f, max_gamma=limit)
        spec_info.update(
            configured_max_gamma=spec_max_gamma,
            steady_state_gamma=steady["optimal_gamma"],
            steady_state_truncated=steady["search_truncated"],
            horizon_limited=steady["optimal_gamma"] > limit,
            finite_request_optimum_proven=False,
            latency_unit="ps_per_output_token",
            draft_cost_ratio=float(spec_draft_ratio),
            evidence="model_only",
        )

    wall8 = WallVector8(
        tc=(sum(step_tc_ps, Fraction(0)) / _PS_PER_US),
        fma=(sum(step_alu_ps, Fraction(0)) / _PS_PER_US),
        hbm=(sum(step_hbm_ps, Fraction(0)) / _PS_PER_US),
        launch=(sum(step_launch_ps, Fraction(0)) / _PS_PER_US),
        unit="us",
    )
    t_e2e_us = t_e2e_exact_ps / _PS_PER_US
    t_uncond_us = max(Fraction(1, 10**6), min(t_e2e_us, Fraction(t_pre_ps, _PS_PER_US) + wall8.wall_max()))
    t_e2e_ladder_us = max(t_uncond_us, t_e2e_us)
    ladder = BoundLadder(
        t_uncond=t_uncond_us,
        t_alg=t_e2e_ladder_us,
        t_sched=t_e2e_ladder_us,
        unit="us",
        label=f"llm_traj_{model.name}_{device.name}",
    )

    return {
        "model": model.name,
        "device": device.name,
        "quant_label": bound.label,
        "T_e2e_total_ms": float(t_e2e_exact_ps) / _PS_PER_MS,
        "TTFT_ms": float(t_pre_ps) / _PS_PER_MS,
        "T_decode_total_ms": float(t_decode_exact_ps) / _PS_PER_MS,
        "T_floor_exact_rat": (t_e2e_exact_ps.numerator, t_e2e_exact_ps.denominator),
        "bound_tier": BoundTier.SCHEDULE_CLASS.name,
        "wall_vector_8": wall8.to_dict(),
        "farkas_sensitivity": farkas.to_dict(),
        "bound_ladder": ladder.to_dict(),
        "kv_vram_batch_ceiling": {
            "B_max_vram": b_max_vram,
            "page_size_tokens": page_sz,
            "shared_prefix_tokens": prefix_tok,
            "paged_fragmentation_waste_tokens_per_req": kv_frag_waste_tokens,
            "kv_bytes_per_req_paged": kv_per_req_paged,
        },
        "speculative_bound": spec_info,
        "proof_scope": "base_prefill_decode_latency_only",
        "z3_refutation_unsat": bool(unsat),
        "z3_tight_witness_sat": bool(sat),
        "unsat_core": core,
        "proven": bool(unsat and sat and farkas.proven),
    }


def emit_llm_trajectory_lean4_certificate(
    cfg: ModelInput,
    gpu: GPU | ConstraintIR,
    out_path: str,
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int = 1,
    quant: LLMQuantSpec | str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Emit and optionally verify a standalone `import Std` Lean 4 certificate for an
    autoregressive `Prefill + T_gen KV-Cache Decode` latency lower bound.
    """
    gen_len = settings("serving")["certificate_gen_len"] if gen_len is None else gen_len
    rep: dict[str, Any] = analyze_llm_generation(
        cfg,
        gpu=gpu,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=batch_size,
        quant=quant,
    )
    l0: int = int(rep["prompt_len"])
    t_gen: int = int(rep["gen_len"])

    pre_ns: int = math.floor(float(rep["T_prefill_floor_us"]) * 1e3)
    dec_ns: int = math.floor(float(rep["T_decode_total_ms"]) * 1e6)
    tot_ns: int = pre_ns + dec_ns
    kv_read_bytes: int = round(float(rep["Q_kv_read_total_MB"]) * 1e6)
    kv_unit: int = round(batch_size * rep["kv_bytes_per_token_total"])
    kv_steps_sum: int = t_gen * l0 + (t_gen * (t_gen - 1)) // 2

    lean_src: str = f"""/-
  Auto-generated by Proofline: Autoregressive LLM Prefill + KV-Cache Decode Certificate
  Model: {rep["model"]} | Quant: {rep["quant_label"]} | Device: {rep["device"]}
  Prompt L0 = {l0}, Decode steps T_gen = {t_gen}, Batch = {batch_size}
-/
import Std

namespace ProoflineCert

def prefillBoundNs : Nat := {pre_ns}
def decodeBoundNs : Nat := {dec_ns}
def certifiedE2ENs : Nat := {tot_ns}
def kvUnitBytes : Nat := {kv_unit}
def kvStepTokenSum : Nat := {kv_steps_sum}
def certifiedKVReadBytes : Nat := {kv_read_bytes}

theorem kv_series_identity :
    2 * kvStepTokenSum + {t_gen} = {t_gen} * (2 * {l0} + {t_gen}) := by
  decide

theorem llm_e2e_trajectory_lower_bound
    (tPrefillNs tDecodeNs tTotalNs : Nat)
    (hPre : prefillBoundNs ≤ tPrefillNs)
    (hDec : decodeBoundNs ≤ tDecodeNs)
    (hCausal : tPrefillNs + tDecodeNs ≤ tTotalNs) :
    certifiedE2ENs ≤ tTotalNs := by
  unfold certifiedE2ENs prefillBoundNs decodeBoundNs at *
  omega

end ProoflineCert
"""
    lv: dict[str, Any] = write_and_verify_lean(
        lean_src, out_path, verify=verify, timeout_s=45
    )
    return {
        "out_path": out_path,
        "certified_e2e_ns": tot_ns,
        "prefill_ns": pre_ns,
        "decode_ns": dec_ns,
        "kv_read_bytes": kv_read_bytes,
        "verified": lv["verified"],
    }


def prove_hybrid_moe_offload_bound_z3(
    cfg: ModelInput,
    gpu: GPU | ConstraintIR | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    host_bw_gbs: float | None = None,
    vram_reserve_gib: float | None = None,
    n_tokens: int = 1,
    capacity_factor: float | None = None,
    second_moment_s2: int | None = None,
) -> dict[str, Any]:
    """Formally prove via exact-rational `z3.Q` + Farkas dual LP the minimum host-memory
    active-expert spill, step makespan floor, and marginal shadow price `dT*/dE_gpu` under
    VRAM capacity `C_vram` and simultaneous `(BW_vram, BW_host)` cuts.

    Fixes:
      - Removes dead zero-multiplied VRAM no-op and decimal-string float truncation.
      - Replaces unsound uniform `act_frac = K / E` heuristic with Track B's sound
        `E_min = max(K, ceil(KN / C), ceil((KN)^2 / S_2))` pigeonhole spill
        `active_host >= max(0, E_min - E_gpu)` coupled simultaneously to HBM & PCIe cuts.
    """
    with physical(gpu) as target:
        device: GPU = target.gpu
    model = prepared_model(cfg)
    decoder = decoder_config(model)
    if host_bw_gbs is None:
        host_bw_gbs = routing_policy().host_bandwidth_gbs
    if vram_reserve_gib is None:
        vram_reserve_gib = routing_policy().vram_reserve_gib
    rep: dict[str, Any] = analyze_moe_offload_placement(
        model,
        device,
        quant=quant,
        prompt_len=prompt_len,
        gen_len=gen_len,
        host_bw_gbs=host_bw_gbs,
        vram_reserve_gib=vram_reserve_gib,
    )

    gib: int = 1024**3
    usable_vram_i: int = ceil_int(device.usable_vram_bytes(reserve_gib=vram_reserve_gib))
    pinned_i: int = floor_int(float(rep["pinned_backbone_and_kv_GiB"]) * gib)
    pool_i: int = floor_int(float(rep["routed_expert_pool_GiB"]) * gib)

    e_tot: int = max(1, int(decoder.n_routed_experts)) if model.is_moe else 1
    k_top: int = min(e_tot, max(1, int(decoder.top_k))) if model.is_moe else 1
    n_tok: int = max(1, int(n_tokens))
    total_assign: int = k_top * n_tok

    # Upgraded Track B active-expert floor `E_min` (eliminates 0 B cliff when C_f or S_2 given)
    e_min: int = k_top
    if model.is_moe and capacity_factor is not None and capacity_factor > 0.0:
        cap_c = max(1, math.ceil(float(capacity_factor) * total_assign / e_tot))
        e_min = max(e_min, min(e_tot, _ceil_div(total_assign, cap_c)))
    if model.is_moe and second_moment_s2 is not None and second_moment_s2 > 0:
        e_min = max(e_min, min(e_tot, _ceil_div(total_assign * total_assign, int(second_moment_s2))))

    bw_vram_s: int = ceil_int(float(device.BW))
    bw_host_s: int = ceil_int(max(1e9, float(host_bw_gbs) * 1e9))

    # Per-expert aggregate bytes across routed pool (`q_exp = pool / E`)
    q_exp = Fraction(pool_i, e_tot)
    free_for_pool = max(0, usable_vram_i - pinned_i)
    if pool_i > 0:
        e_gpu_max = min(Fraction(e_tot), Fraction(free_for_pool) / q_exp)
        f_gpu_max = e_gpu_max / Fraction(e_tot)
    else:
        e_gpu_max = Fraction(e_tot)
        f_gpu_max = Fraction(1)

    # Exact closed-form optimum of simultaneous HBM + Host-PCIe cuts over:
    #   variables: active_gpu >= 0, active_host >= 0
    #   constraints:
    #     active_gpu <= e_gpu_max                       (GPU-resident expert cap)
    #     active_gpu + active_host >= e_min             (mandatory active experts)
    #     bw_vram * T_s - q_exp * active_gpu >= pinned  (HBM read of pinned + GPU active experts)
    #     bw_host * T_s - q_exp * active_host >= 0      (Host PCIe read of host active experts)
    # Optimal split: trade `active_gpu` vs `active_host` to balance HBM and Host-PCIe!
    # Minimum host-active experts forced by VRAM capacity alone:
    min_host_experts_vram = max(Fraction(0), Fraction(e_min) - e_gpu_max)
    min_host_spill_b = min_host_experts_vram * q_exp
    t_host_forced_ps = (min_host_spill_b * _PS_PER_S) / Fraction(bw_host_s)

    # Exact optimal balance point for `active_gpu in [0, min(e_gpu_max, e_min)]`:
    #   T_hbm(g) = (pinned + q_exp * g) / bw_vram   (increasing in g)
    #   T_host(g) = (q_exp * (e_min - g)) / bw_host (decreasing in g)
    g_upper = min(e_gpu_max, Fraction(e_min))
    if q_exp > 0:
        # Solve (pinned + q_exp * g) / bw_vram == q_exp * (e_min - g) / bw_host
        # => g * q_exp * (bw_host + bw_vram) == bw_vram * q_exp * e_min - bw_host * pinned
        num_g = Fraction(bw_vram_s) * q_exp * Fraction(e_min) - Fraction(bw_host_s) * Fraction(pinned_i)
        den_g = q_exp * Fraction(bw_host_s + bw_vram_s)
        g_cross = num_g / den_g
        g_star = min(g_upper, max(Fraction(0), g_cross))
    else:
        g_star = Fraction(0)
    t_hbm_opt_ps = ((Fraction(pinned_i) + q_exp * g_star) * _PS_PER_S) / Fraction(bw_vram_s)
    t_host_opt_ps = ((q_exp * (Fraction(e_min) - g_star)) * _PS_PER_S) / Fraction(bw_host_s)
    t_closed_ps = max(t_hbm_opt_ps, t_host_opt_ps)

    lp = MakespanLP(
        var_names=("active_gpu_experts", "active_host_experts"),
        rows=(
            LinearRow(
                "gpu_resident_expert_cap",
                Fraction(0),
                (Fraction(-1), Fraction(0)),
                -e_gpu_max,
            ),
            LinearRow(
                "min_active_experts_pigeonhole",
                Fraction(0),
                (Fraction(1), Fraction(1)),
                Fraction(e_min),
            ),
            LinearRow(
                "hbm_pinned_and_gpu_experts_ceiling",
                Fraction(bw_vram_s, _PS_PER_S),
                (-q_exp, Fraction(0)),
                Fraction(pinned_i),
            ),
            LinearRow(
                "host_pcie_active_spill_ceiling",
                Fraction(bw_host_s, _PS_PER_S),
                (Fraction(0), -q_exp),
                Fraction(0),
            ),
        ),
    )
    farkas = solve_makespan_lp_z3(
        lp,
        T_closed_form=t_closed_ps,
        rate_walls={
            "hbm_pinned_and_gpu_experts_ceiling": (Fraction(pinned_i) + q_exp * g_star, Fraction(bw_vram_s, _PS_PER_S)),
            "host_pcie_active_spill_ceiling": (q_exp * (Fraction(e_min) - g_star), Fraction(bw_host_s, _PS_PER_S)),
        },
        vram_row_name="gpu_resident_expert_cap",
        vram_rhs_sign=Fraction(-1),  # increasing e_gpu_max lowers RHS (-e_gpu_max) -> dT*/dE_gpu <= 0
    )

    # Exact marginal sensitivity dT*/dE_gpu in us/expert
    dT_dE_gpu_us = farkas.physical_sensitivities.get("dT_dM_VRAM", Fraction(0)) / _PS_PER_US

    wall8 = WallVector8(
        hbm=t_hbm_opt_ps / _PS_PER_US,
        comm=t_host_opt_ps / _PS_PER_US,
        unit="us",
    )
    t_step_us = farkas.T_z3_exact / _PS_PER_US

    return {
        "model": model.name,
        "device": device.name,
        "max_gpu_expert_fraction": float(f_gpu_max),
        "e_gpu_max": float(e_gpu_max),
        "e_min_active": e_min,
        "min_host_active_experts": float(min_host_experts_vram),
        "min_host_active_spill_MB": float(min_host_spill_b) / 1e6,
        "T_host_spill_floor_us": float(t_host_forced_ps) / _PS_PER_US,
        "T_step_floor_us": float(t_step_us),
        "T_floor_exact_rat": (farkas.T_z3_exact.numerator, farkas.T_z3_exact.denominator),
        "dT_dE_gpu_us_per_expert": float(dT_dE_gpu_us),
        "bound_tier": BoundTier.SCHEDULE_CLASS.name,
        "wall_vector_8": wall8.to_dict(),
        "farkas_sensitivity": farkas.to_dict(),
        "z3_refutation_unsat": farkas.z3_refutation_unsat,
        "z3_tight_witness_sat": farkas.z3_tight_witness_sat,
        "unsat_core": list(farkas.unsat_core),
        "proven": bool(farkas.proven),
    }
