"""Portfolio for op_autoopt."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from proofline._native import portfolio
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.policy import TUNING
from proofline.compiler.kernel_forge import synthesize_kernel_scaffold
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _decompose_family_features,
    _decompose_generic_features,
    _extract_physical_features,
    _normalize_core_features,
)
from proofline.compiler.tuning.harness import emit_operator_bench_harness
from proofline.compiler.tuning.overrides import _synthesize_scaffold_with_overrides
from proofline.compiler.tuning.search import (
    _PARETO_SHAPE_KWARGS,
    _SCAFFOLD_KWARGS,
    AUTOOPT_MODES,
    _config_signature,
    _map_family_to_pareto,
    _register_budget,
    _resolve_gpu,
    _resolve_spec,
    _safe_stability_dtype,
    _step_down_reg_cliff,
    _workspace_fields,
    schedule_coordinates,
)
from proofline.compiler.tuning.semantic import Operator, bind_operator
from proofline.config import effective_settings, use_config
from proofline.discovery.accuracy_pareto import analyze_operator_pareto
from proofline.discovery.alg_discover import (
    analyze_semiring_and_recurrence,
    check_algebraic_stability,
    discover_egraph_from_expr,
    discover_egraph_rewrites,
    synthesize_einsum_kernel,
)
from proofline.hardware.arch_specs import (
    ArchCapability,
    _occupancy_limits,
    get_arch_capability,
)
from proofline.hardware.constraints import ConstraintIR, host_configuration
from proofline.hardware.devices import GPU, dtype_bytes

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput


class _Offer(NamedTuple):
    signature: str
    time_us: float
    shared_bytes: float
    registers: int
    warps: int | None
    syntax_valid: bool
    stable: bool
    accuracy_recipe: bool


def _describe_rejection(
    cause: portfolio.Rejection, row: dict[str, Any], cap: ArchCapability
) -> str:
    if cause == portfolio.Rejection.SHARED_MEMORY:
        return f"SMEM_OVERFLOW({row['smem_kb'] * 1024:g}B>{cap.max_smem_per_cta_kb * 1024:g}B)"
    if cause == portfolio.Rejection.REGISTERS:
        return f"REG_CAP_EXCEEDED({row['regs_per_thread']}>{cap.max_regs_per_thread_hw})"
    if cause == portfolio.Rejection.STABILITY:
        return f"NUMERICAL_UNSTABLE({row['stability'].get('mechanism', 'stability')})"
    return {
        portfolio.Rejection.SYNTAX: "AST_SYNTAX_INVALID",
        portfolio.Rejection.RESIDENCY: "ZERO_RESIDENT_CTAS",
        portfolio.Rejection.DUPLICATE: "DUPLICATE_CONFIG",
        portfolio.Rejection.OUTSIDE_BUDGET: "DOMINATED_OUTSIDE_TOP_K",
    }[cause]


def _select_portfolio(
    candidates: list[dict[str, Any]],
    dev: GPU,
    max_candidates: int,
    *,
    neighbors: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project code-bearing rows once and restore decisions by source index."""
    # Neighbor synthesis has already checked syntax and novelty. It explores
    # physical schedules, not alternative algebraic or precision recipes.
    score: str = "calibrated_pred_us" if neighbors else "predicted_wall_us"
    offers: list[_Offer] = [
        _Offer(
            row["config_signature"],
            float(row[score]),
            float(row["smem_kb"]) * 1024.0,
            int(row["regs_per_thread"]),
            int(row["config"].get("num_warps") or 4) if row["backend"] in ("triton", "cuda", "external") else None,
            neighbors or bool(row.get("ast_valid", True)),
            neighbors or (row.get("stability") or {}).get("stable") is not False,
            not neighbors and row.get("pareto_recipe_id") is not None,
        )
        for row in candidates
    ]
    kept, rejected, occupancy = portfolio.select(_occupancy_limits(dev), offers, max_candidates)
    for row, percent in zip(candidates, occupancy, strict=True):
        # compute_sm_occupancy publishes one decimal before either caller
        # formats percentages. Preserve that boundary in saved sessions.
        row["predicted_occupancy_pct"] = round(percent, 1) if percent is not None else None
    selected: list[dict[str, Any]] = [candidates[index] for index in kept]
    if neighbors:
        return selected, []
    cap: ArchCapability = get_arch_capability(dev)
    pruned: list[dict[str, Any]] = [
        {
            **candidates[index],
            "prune_reasons": [
                _describe_rejection(cause, candidates[index], cap) for cause in causes
            ],
        }
        for index, causes in rejected
    ]
    return selected, pruned


def _select_neighbors(
    candidates: list[dict[str, Any]], dev: GPU, max_candidates: int
) -> list[dict[str, Any]]:
    """Apply the same hardware limits to synthesized neighbors after calibration."""
    chosen, _ = _select_portfolio(candidates, dev, max_candidates, neighbors=True)
    return chosen


def _family_offer(
    scaffold: Mapping[str, Any],
    spec: Mapping[str, Any],
    dev: GPU,
    budget: int,
    *,
    capped: bool = False,
) -> dict[str, Any]:
    """Bind the code, price, coordinates and resource demand of one solver result."""
    family: str = scaffold["family"]
    backend: str = scaffold["backend"]
    dtype: str = scaffold["dtype"]
    plan: Mapping[str, Any] = scaffold["launch_plan"]
    schedule: Mapping[str, Any] = scaffold["schedule_summary"]
    launch: str = plan["recommended_regime"]
    wall: float = float(plan["recommended_wall_us"])
    if capped:
        strategy: str = "register_capped_high_occupancy"
        label: str = f"regcap{budget}"
    elif backend == "cuda":
        # Keep published strategy identifiers for checkpoint compatibility.
        # The CUDA record distinguishes the FMA implementation from tutorials.
        regimes: dict[str, float] = {
            r["regime"]: float(r["total_wall_us"]) for r in plan["regimes"] if r["feasible"]
        }
        graph: str = "cuda_graph_capture"
        pdl: str = "pdl_cuda_graph_chain"
        if graph in regimes:
            launch = pdl if pdl in regimes and regimes[pdl] <= regimes[graph] else graph
            wall = min(regimes[launch], wall * TUNING["default"].cuda_wall_ceiling)
        label = "cute_pdl" if launch == pdl else "cute_graph"
        strategy = f"cuda_{label}"
    else:
        strategy = "solver_optimal_triton"
        label = launch

    config: dict[str, Any] = {
        "strategy": strategy,
        "backend": backend,
        "launch_mode": launch,
        "max_regs_per_thread": budget,
        **schedule_coordinates(schedule),
        "fp32_accum": True,
    }
    if family != "reduction" and backend == "triton":
        config["swizzle_xor"] = True
    # Resource admission uses raw bytes. Rounding a legal 16 B exchange
    # to two decimal places in KiB would charge it as 20.48 B.
    offer: dict[str, Any] = {
        "candidate_id": f"{family}_{backend}_{label}",
        "strategy": strategy,
        "backend": backend,
        "launch_mode": launch,
        "predicted_wall_us": round(wall, 4),
        "smem_kb": schedule["shared_bytes"] / 1024,
        **_workspace_fields(scaffold, spec, config),
        "regs_per_thread": schedule["est_regs_per_thread"],
        "stability": check_algebraic_stability("direct", _safe_stability_dtype(dtype)),
        "ast_valid": bool(scaffold["static_audit"]["ast_syntax_valid"]),
        "requested_max_regs": scaffold["requested_max_regs"],
        "maxnreg": scaffold["maxnreg"],
        "static_audit": scaffold["static_audit"],
        "config": config,
        "code": scaffold["code"],
    }
    if backend == "cuda":
        offer["cuda"] = scaffold["cuda"]
    _attach_physical_features(
        offer,
        *_decompose_family_features(family, spec, dev, dtype, schedule, plan, launch, wall, config),
    )
    return offer


def _external_gemm(
    spec: Mapping[str, Any], dev: GPU, dtype: str, limit: int,
) -> list[dict[str, Any]]:
    """An opaque packed layout can be scheduled, but only its owner can supply the kernel."""
    from proofline.compiler.forge.launches import plan_launch_strategy
    from proofline.scheduling.schedule_solver import solve_gemm_schedule

    report: dict[str, Any] = solve_gemm_schedule(
        spec["m"], spec["n"], spec["k"], batch=spec["batch"],
        dtype=dtype, device=dev.constraint_ir(), backend="model", top_k=limit,
        epilogue_ops=spec.get("epilogue_ops", ()),
        operand_widths=spec.get("operand_widths"),
        max_workspace_bytes=spec.get("max_workspace_bytes"),
    )
    choices: list[dict[str, Any]] = []
    for index, row in enumerate(report["top_candidates"]):
        chain: int = 2 if row["schedule_kind"] == "split_k_two_stage" else 1
        launch: dict[str, Any] = plan_launch_strategy(
            row["est_effective_us"] / chain, dev, num_kernels_in_chain=chain,
            static_shapes=spec.get("static_shapes", True), smem_union_kb=row["shared_bytes"] / 1024,
            regs_union=row["est_regs_per_thread"], fn_name="ExternalGemm",
        )
        mode: str = launch["recommended_regime"]
        wall: float = launch["recommended_wall_us"]
        config: dict[str, Any] = {
            "backend": "external", "strategy": row["schedule_kind"], "launch_mode": mode,
            "dtype": dtype, "fp32_accum": True, **schedule_coordinates(row),
        }
        candidate: dict[str, Any] = {
            "candidate_id": f"gemm_external_{index}", "backend": "external",
            "strategy": row["schedule_kind"], "launch_mode": mode, "config": config,
            "requires_external_implementation": True, "code": None,
            "predicted_wall_us": wall, "smem_kb": row["shared_bytes"] / 1024,
            "workspace_bytes": row["workspace_bytes"], "regs_per_thread": row["est_regs_per_thread"],
            "schedule_summary": row, "launch_plan": launch,
        }
        _attach_physical_features(
            candidate, *_decompose_family_features("gemm", spec, dev, dtype, row, launch, mode, wall, config),
        )
        choices.append(candidate)
    return choices


def auto_optimize_operator(
    spec: Mapping[str, Any] | SemanticInput | Path,
    gpu: str | GPU | ConstraintIR | None = None,
    *,
    dtype: str | None = None,
    target_efficiency: float | None = None,
    max_candidates: int | None = None,
    verify_numeric: bool = True,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    input_bound: float | None = None,
    outlier_ratio: float | None = None,
    region: str | int | None = None,
    family: str | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> dict[str, Any]:
    """Build a complete zero-GPU operator optimization plan, pruned candidate portfolio, and harness.

    A saved Semantic IR or SemanticInput selects a standalone kernel region.
    Supply region by name or ID when multiple operators are eligible.
    A conventional `spec` selects `'mode'` (default: `defaults.autoopt.mode`) in `('family', 'einsum', 'egraph', 'semiring')`:
      - `family`: `{'mode': 'family', 'family': 'gemm'|'attention'|'reduction'|'moe'|'fused_mlp'|'recurrent_megakernel', ...shape kwargs}`
      - `einsum`: `{'mode': 'einsum', 'equation': 'ijk,jr,kr->ir', 'dim_sizes': {...}, 'atomic_dims': [...]}`
      - `egraph`: `{'mode': 'egraph', 'preset': 'mla_decode', ...}` OR `{'mode': 'egraph', 'expr': '...', 'tensors': {...}}`
      - `semiring`: `{'mode': 'semiring', 'kind': 'mamba2', 'seq_len': 4096, 'hidden_dim': 2048, 'state_dim': 64}`
    """
    dev: GPU = _resolve_gpu(gpu)
    with use_config(host_configuration(dev)):
        operator: Operator = bind_operator(
            spec, dev, dtype, region, family, batch_size, prompt_len, context_len
        )
        return _portfolio(
            operator, dev, target_efficiency, max_candidates, verify_numeric,
            max_rel_error, min_sqnr_db, input_bound, outlier_ratio,
        )


def _portfolio(
    operator: Operator, dev: GPU, target_efficiency: float | None,
    max_candidates: int | None, verify_numeric: bool, max_rel_error: float | None,
    min_sqnr_db: float | None, input_bound: float | None, outlier_ratio: float | None,
) -> dict[str, Any]:
    options: dict[str, Any] = effective_settings("autoopt")
    dtype: str = operator.dtype or options["dtype"]
    target_efficiency = options["target_eff"] if target_efficiency is None else target_efficiency
    max_candidates = options["max_candidates"] if max_candidates is None else max_candidates
    input_bound = options["input_bound"] if input_bound is None else input_bound
    outlier_ratio = options["outlier_ratio"] if outlier_ratio is None else outlier_ratio
    spec_clean: dict[str, Any] = _resolve_spec(operator.spec)
    mode = str(spec_clean["mode"]).strip().lower()
    if mode not in AUTOOPT_MODES:
        raise ValueError(f"spec['mode'] must be one of {AUTOOPT_MODES}, got {mode!r}")

    cap = get_arch_capability(dev)
    tgt_eff = _strict_float(target_efficiency, "target_efficiency", min_val=0.1, max_val=1.0)
    max_cands = _strict_int(max_candidates, "max_candidates", min_val=1, max_val=16)
    _strict_bool(verify_numeric, "verify_numeric")
    in_bnd = _strict_float(input_bound, "input_bound", min_val=1e-9, exclusive_min=True)
    out_r = _strict_float(outlier_ratio, "outlier_ratio", min_val=1.0)
    if max_rel_error is not None:
        max_rel_error = _strict_float(max_rel_error, "max_rel_error", min_val=0.0, exclusive_min=True)
    if min_sqnr_db is not None:
        min_sqnr_db = _strict_float(min_sqnr_db, "min_sqnr_db", min_val=-20.0, max_val=240.0)

    stab_dtype = _safe_stability_dtype(dtype)
    discovery: dict[str, Any] = {}
    hbl_hint: dict[str, Any] | None = None
    candidates_raw: list[dict[str, Any]] = []
    templates: list[dict[str, Any]] = []
    unplaced: dict[str, str] = {}
    model_floor_us = 1.0
    baseline_wall_us = 10.0
    accuracy_pareto_summary: dict[str, Any] | None = None
    harness_rtol: float = options["rtol"]
    harness_atol: float = options["atol"]

    if mode == "family":
        fam = str(spec_clean["family"]).strip().lower()
        shape_kw = {k: v for k, v in spec_clean.items() if k in _SCAFFOLD_KWARGS}
        # Solvers have independent launch domains. A tiny aperture may
        # admit a scalar strip but exclude even the first tensor dot.
        def solve(backend: str, ceiling: int | None = None) -> dict[str, Any]:
            return synthesize_kernel_scaffold(
                fam, dev, dtype=dtype, backend=backend, include_launch_wrapper=True,
                max_regs_per_thread=ceiling, operand_widths=spec_clean.get("operand_widths"), **shape_kw,
            )

        triton: dict[str, Any] = solve("triton")
        cuda: dict[str, Any] = solve("cuda")
        executable: list[dict[str, Any]] = []
        for candidate in (triton, cuda):
            if candidate["launch_plan"] is None:
                unplaced[candidate["backend"]] = candidate["reason"]
            elif not candidate.get("cuda", {}).get("requires_device_body"):
                executable.append(candidate)
        if not executable and operator.identity and fam == "gemm" and dev.constraint_ir().layouts[dtype]["packed"]:
            candidates_raw.extend(_external_gemm(spec_clean, dev, dtype, max_cands))
        if not executable and not candidates_raw:
            raise ValueError(unplaced["triton"])

        # Keep the original eager comparison when both implementations fit.
        primary: dict[str, Any] = (executable or candidates_raw)[0]
        lp: dict[str, Any] = primary["launch_plan"]
        bs: dict[str, Any] = primary["schedule_summary"]
        baseline_wall_us = next(
            float(r["total_wall_us"]) for r in lp["regimes"] if r["regime"] == "eager_triton_python"
        )
        best_launch: str = lp["recommended_regime"]
        model_floor_us = float(lp["recommended_wall_us"])
        regs_t: int = bs["est_regs_per_thread"]
        budget: int = _register_budget({})

        if executable:
            # Candidate 0: Eager baseline reference
            base_cfg: dict[str, Any] = {"strategy": "baseline_eager", "backend": "pytorch_eager", "launch_mode": "eager_triton_python", "fp32_accum": True}
            c_eager: dict[str, Any] = {
                "candidate_id": f"{fam}_eager_baseline",
                "strategy": "baseline_eager",
                "backend": "pytorch_eager",
                "launch_mode": "eager_triton_python",
                "predicted_wall_us": round(baseline_wall_us, 4),
                "smem_kb": 0.0,
                "regs_per_thread": 32,
                "stability": check_algebraic_stability("direct", stab_dtype),
                "ast_valid": True,
                "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                "config": base_cfg,
                "code": None,
            }
            _attach_physical_features(
                c_eager,
                *_decompose_family_features(fam, spec_clean, dev, dtype, bs, lp, "eager_triton_python", baseline_wall_us, base_cfg),
            )
            candidates_raw.append(c_eager)

            # A fresh search can change the team itself. Use the union of
            # device grants; only fixed-team refinement uses a single ladder.
            cap_regs: int = _step_down_reg_cliff(regs_t, dev.constraint_ir())
            capped: dict[str, Any] | None = (
                solve(primary["backend"], cap_regs) if 0 < cap_regs < regs_t else None
            )
            for attempt in (triton, capped, cuda):
                if attempt is None or attempt["launch_plan"] is None:
                    continue
                offer: dict[str, Any] = _family_offer(
                    attempt, spec_clean, dev,
                    cap_regs if attempt is capped else budget,
                    capped=attempt is capped,
                )
                if attempt.get("cuda", {}).get("requires_device_body"):
                    implementation: str = attempt["cuda"]["implementation"]
                    templates.append({
                        **offer,
                        "config_signature": _config_signature(offer["config"]),
                        "prune_reasons": [f"REQUIRES_DEVICE_BODY({implementation})"],
                    })
                else:
                    candidates_raw.append(offer)
                    model_floor_us = min(model_floor_us, offer["predicted_wall_us"])

        else:
            model_floor_us = min(item["predicted_wall_us"] for item in candidates_raw)

        # Phase A Error-Speedup Pareto integration when max_rel_error or min_sqnr_db is specified
        if max_rel_error is not None or min_sqnr_db is not None:
            pareto_fam = _map_family_to_pareto(fam, spec_clean)
            pareto_kw = {k: v for k, v in spec_clean.items() if k in _PARETO_SHAPE_KWARGS}
            pareto_rep = analyze_operator_pareto(
                pareto_fam,
                dev,
                input_bound=in_bnd,
                outlier_ratio=out_r,
                max_rel_error=max_rel_error,
                min_sqnr_db=min_sqnr_db,
                **pareto_kw,
            )
            req = pareto_rep.get("requested_budget")
            eff_budget = float(req["max_rel_error"]) if (isinstance(req, Mapping) and req.get("max_rel_error") is not None) else (
                float(max_rel_error) if max_rel_error is not None else (10.0 ** (-float(min_sqnr_db or 40.0) / 20.0))
            )
            # Determine matching harness rtol/atol from winning error-feasible recipe
            if isinstance(req, Mapping) and req.get("feasible") and isinstance(req.get("autoopt_override"), Mapping):
                ov_req = req["autoopt_override"]
                if ov_req.get("tol_rtol") is not None:
                    harness_rtol = float(f"{float(ov_req['tol_rtol']):.6g}")
                else:
                    harness_rtol = float(f"{max(1e-5, eff_budget):.6g}")
                if ov_req.get("tol_atol") is not None:
                    harness_atol = float(f"{float(ov_req['tol_atol']):.6g}")
                else:
                    harness_atol = float(f"{max(1e-5, eff_budget * in_bnd):.6g}")
            else:
                harness_rtol = float(f"{max(1e-7, eff_budget):.6g}")
                harness_atol = float(f"{max(1e-7, eff_budget * in_bnd):.6g}")

            # Collect winning error-feasible recipe(s): primary winner + up to 1 distinct Pareto runner-up
            by_id = {str(p["recipe_id"]): p for p in pareto_rep.get("all_recipes", [])}
            picked_recipes: list[dict[str, Any]] = []
            if isinstance(req, Mapping) and req.get("feasible") and req.get("recommended_recipe_id"):
                win_rec = by_id.get(str(req["recommended_recipe_id"]))
                if win_rec is not None:
                    picked_recipes.append(win_rec)
            frontier: list[dict[str, Any]] = pareto_rep.get("pareto_frontier", [])
            alternate: int | None = portfolio.alternate(
                [
                    (
                        str(row["recipe_id"]),
                        float(row["t_total_us"]),
                        row.get("active_error"),
                        bool(row.get("overflow_risk")),
                    )
                    for row in frontier
                ],
                str(picked_recipes[0]["recipe_id"]) if picked_recipes else None,
                eff_budget,
            )
            if alternate is not None:
                picked_recipes.append(frontier[alternate])

            injected_ids: list[str] = []
            for rec in picked_recipes:
                rec_id = str(rec["recipe_id"])
                ov_rec = dict(rec.get("autoopt_override") or {})
                rec_dtype = str(rec.get("compute_dtype") or ov_rec.get("dtype") or dtype)
                rec_fp32_acc = bool(ov_rec.get("fp32_accum", rec.get("accum_dtype", "fp32") == "fp32"))
                rec_allow_tf32 = bool(ov_rec.get("allow_tf32", rec_dtype == "tf32"))
                rec_fast_sfu = bool(ov_rec.get("fast_math_sfu", rec.get("fast_math_sfu", False)))
                rec_ov: dict[str, Any] = {
                    "strategy": f"pareto_{rec_id}",
                    "backend": "triton",
                    "launch_mode": best_launch,
                    "dtype": rec_dtype,
                    "quant_mode": rec_id,
                    "recipe_id": rec_id,
                    "fp32_accum": rec_fp32_acc,
                    "fast_math_sfu": rec_fast_sfu,
                }
                if fam != "reduction":
                    rec_ov.update(
                        swizzle_xor=True,
                        allow_tf32=rec_allow_tf32,
                        sparse_24=bool(rec.get("sparse_24", False)),
                        block_size=int(rec.get("block_size", 0)),
                        approx_alg=str(rec.get("approx_alg", "direct")),
                        hadamard_rotation=bool(rec.get("hadamard_rotation", False)),
                    )
                sc_p = _synthesize_scaffold_with_overrides(
                    fam,
                    dev,
                    dtype=rec_dtype,
                    backend="triton",
                    include_launch_wrapper=True,
                    config_overrides=rec_ov,
                    fallback_dtype=dtype,
                    **shape_kw,
                )
                if sc_p["launch_plan"] is None or sc_p.get("override_in_domain") is False:
                    continue
                bs_p = sc_p["schedule_summary"]
                lp_p = sc_p["launch_plan"]
                p_launch = str(lp_p["recommended_regime"])
                rec_ov["launch_mode"] = p_launch
                rec_ov["max_regs_per_thread"] = budget
                rec_ov.update(schedule_coordinates(bs_p))
                p_wall = float(rec["t_total_us"])
                model_floor_us = min(model_floor_us, p_wall)
                p_smem: float = bs_p["shared_bytes"] / 1024
                p_regs = int(bs_p.get("est_regs_per_thread", regs_t))
                p_tc = float(rec.get("t_compute_us", 0.0)) + float(rec.get("t_sfu_us", 0.0))
                p_tm = float(rec.get("t_memory_us", 0.0))
                p_tl = float(rec.get("t_serial_us", 0.0))
                p_tl2 = p_tm * TUNING["default"].pareto_cache_fraction
                p_tc, p_tm, p_tl2, p_tl = _normalize_core_features(p_tc, p_tm, p_tl2, p_tl, p_wall)
                cand_id = f"{fam}_pareto_{rec_id}"
                injected_ids.append(cand_id)
                c_p = {
                    "candidate_id": cand_id,
                    "strategy": f"pareto_{rec_id}",
                    "backend": "triton",
                    "launch_mode": p_launch,
                    "predicted_wall_us": round(p_wall, 4),
                    "smem_kb": p_smem,
                    **_workspace_fields(sc_p, spec_clean, rec_ov),
                    "regs_per_thread": p_regs,
                    "stability": {
                        **check_algebraic_stability("direct", _safe_stability_dtype(rec_dtype)),
                        "stable": not bool(rec.get("overflow_risk", False)),
                        "pareto_active_error": rec.get("active_error"),
                        "pareto_sqnr_db": rec.get("active_sqnr_db"),
                    },
                    "ast_valid": bool(sc_p["static_audit"]["ast_syntax_valid"]),
                    "requested_max_regs": sc_p["requested_max_regs"],
                    "maxnreg": sc_p["maxnreg"],
                    "static_audit": sc_p["static_audit"],
                    "config": rec_ov,
                    "code": sc_p["code"],
                    "pareto_recipe_id": rec_id,
                    "pareto_active_error": rec.get("active_error"),
                    "pareto_sqnr_db": rec.get("active_sqnr_db"),
                    "pareto_rtol": float(f"{float(ov_rec['tol_rtol']):.6g}") if ov_rec.get("tol_rtol") is not None else harness_rtol,
                    "pareto_atol": float(f"{float(ov_rec['tol_atol']):.6g}") if ov_rec.get("tol_atol") is not None else harness_atol,
                }
                _attach_physical_features(c_p, p_tc, p_tm, p_tl2, p_tl)
                candidates_raw.append(c_p)

            accuracy_pareto_summary = {
                "op_family": pareto_rep["op_family"],
                "max_rel_error": max_rel_error,
                "min_sqnr_db": min_sqnr_db,
                "effective_max_rel_error": eff_budget,
                "effective_min_sqnr_db": req["min_sqnr_db"] if isinstance(req, Mapping) else None,
                "input_bound": pareto_rep["input_bound"],
                "outlier_ratio": pareto_rep["outlier_ratio"],
                "provenance": pareto_rep["provenance"],
                "fp32_baseline_us": pareto_rep["fp32_baseline_us"],
                "bf16_baseline_us": pareto_rep["bf16_baseline_us"],
                "n_recipes_evaluated": pareto_rep["n_recipes_evaluated"],
                "n_pareto_points": pareto_rep["n_pareto_points"],
                "n_cliff_rejected": pareto_rep["n_cliff_rejected"],
                "requested_budget": req,
                "recommended_recipe_id": req.get("recommended_recipe_id") if isinstance(req, Mapping) else None,
                "recommended_label": req.get("label") if isinstance(req, Mapping) else None,
                "recommended_speedup_vs_fp32_x": req.get("speedup_vs_fp32_x") if isinstance(req, Mapping) else None,
                "recommended_speedup_vs_bf16_x": req.get("speedup_vs_bf16_x") if isinstance(req, Mapping) else None,
                "pareto_frontier": [
                    {
                        "recipe_id": p["recipe_id"],
                        "label": p["label"],
                        "t_total_us": p["t_total_us"],
                        "active_error": p["active_error"],
                        "active_sqnr_db": p["active_sqnr_db"],
                        "speedup_vs_fp32_x": p["speedup_vs_fp32_x"],
                        "speedup_vs_bf16_x": p["speedup_vs_bf16_x"],
                        "binding": p["binding"],
                    }
                    for p in pareto_rep.get("pareto_frontier", [])
                ],
                "cliff_rejected_ids": [p["recipe_id"] for p in pareto_rep.get("cliff_rejected", [])],
                "injected_candidate_ids": injected_ids,
                "harness_rtol": harness_rtol,
                "harness_atol": harness_atol,
            }

        discovery = {"stage": "family_schedule_and_launch", "launch_plan": lp, "best_schedule": bs}

    elif mode == "einsum":
        eq = str(spec_clean.get("equation", "")).strip()
        dim_sizes = spec_clean.get("dim_sizes")
        if not eq or not isinstance(dim_sizes, Mapping):
            raise ValueError("einsum mode requires 'equation' and 'dim_sizes'")
        atoms = spec_clean.get("atomic_dims", ())
        syn = synthesize_einsum_kernel(eq, dim_sizes, dev, dtype=dtype, atomic_dims=atoms, verify_z3=bool(spec_clean.get("verify_z3", False)))
        discovery = syn
        hbl = syn["hbl_multilevel_bound"]
        hbl_hint = syn["forge_tile_hint"]
        lr_us = float(syn["left_to_right_baseline"]["total_wall_us"])
        hw_us = float(syn["hardware_optimal_tree"]["total_wall_us"])
        fused_us = float(hbl["fused_roofline_floor_us"])
        baseline_wall_us = lr_us
        model_floor_us = min(hw_us, fused_us)
        tiles = syn["hbl_triton_tiles"]

        candidates_raw.append(
            {
                "candidate_id": "einsum_left_to_right_baseline",
                "strategy": "naive_left_to_right",
                "backend": "pytorch_eager",
                "launch_mode": "eager_triton_python",
                "predicted_wall_us": round(lr_us, 4),
                "smem_kb": 0.0,
                "regs_per_thread": 32,
                "stability": check_algebraic_stability("direct", stab_dtype),
                "ast_valid": True,
                "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                "config": {"strategy": "naive_left_to_right", "backend": "pytorch_eager", "launch_mode": "eager_triton_python"},
                "code": None,
            }
        )
        candidates_raw.append(
            {
                "candidate_id": "einsum_optimal_tree_torch",
                "strategy": "hw_optimal_contraction_tree",
                "backend": "pytorch_cuda_graph",
                "launch_mode": "cuda_graph_capture",
                "predicted_wall_us": round(hw_us, 4),
                "smem_kb": 16.0,
                "regs_per_thread": 64,
                "stability": check_algebraic_stability("matmul_reassoc", stab_dtype),
                "ast_valid": bool(syn["ast_syntax_valid"]),
                "static_audit": {"ast_syntax_valid": bool(syn["ast_syntax_valid"]), "smem_within_cta_cap": True},
                "config": {"strategy": "hw_optimal_contraction_tree", "backend": "pytorch_cuda_graph", "launch_mode": "cuda_graph_capture", **tiles},
                "code": syn["code"],
            }
        )
        candidates_raw.append(
            {
                "candidate_id": "einsum_fused_hbl_triton",
                "strategy": "fused_hbl_tiled_triton",
                "backend": "triton",
                "launch_mode": "cuda_graph_capture",
                "predicted_wall_us": round(fused_us, 4),
                "smem_kb": round(float(tiles["BLOCK_M"] * tiles["BLOCK_K"] + tiles["BLOCK_K"] * tiles["BLOCK_N"]) * dtype_bytes(dtype) / 1024.0, 2),
                "regs_per_thread": 96,
                "stability": check_algebraic_stability("matmul_reassoc", stab_dtype),
                "ast_valid": bool(syn["ast_syntax_valid"]),
                "static_audit": {"ast_syntax_valid": bool(syn["ast_syntax_valid"]), "smem_within_cta_cap": True},
                "config": {"strategy": "fused_hbl_tiled_triton", "backend": "triton", "launch_mode": "cuda_graph_capture", "num_warps": 4, "num_stages": 3, "swizzle_xor": True, "fp32_accum": True, **tiles},
                "code": syn["code"],
            }
        )

    elif mode == "egraph":
        if "expr" in spec_clean and "tensors" in spec_clean:
            eg_rep = discover_egraph_from_expr(
                str(spec_clean["expr"]),
                spec_clean["tensors"],
                dev,
                dtype=dtype,
                eval_mode=bool(spec_clean.get("eval_mode", True)),
                verify_numeric=verify_numeric,
            )
        else:
            preset = str(spec_clean.get("preset", options["preset"]))
            eg_kw = {k: v for k, v in spec_clean.items() if k in ("eval_mode", "batch_tokens", "seq_len", "hidden_dim", "latent_dim", "rank", "kernel_size", "mean_to_std_ratio")}
            eg_rep = discover_egraph_rewrites(preset, dev, dtype=dtype, verify_numeric=verify_numeric, **eg_kw)
        discovery = eg_rep
        baseline_wall_us = float(eg_rep["baseline"]["wall_us"])
        model_floor_us = float(eg_rep["discovered"]["wall_us"])
        candidates_raw.append(
            {
                "candidate_id": "egraph_baseline",
                "strategy": "baseline_expression",
                "backend": "pytorch_eager",
                "launch_mode": "eager_triton_python",
                "predicted_wall_us": round(baseline_wall_us, 4),
                "smem_kb": 0.0,
                "regs_per_thread": 32,
                "stability": check_algebraic_stability("direct", stab_dtype),
                "ast_valid": True,
                "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                "config": {"strategy": "baseline_expression", "launch_mode": "eager_triton_python"},
                "code": None,
            }
        )
        candidates_raw.append(
            {
                "candidate_id": "egraph_discovered_optimal",
                "strategy": "egraph_algebraic_optimal",
                "backend": "triton",
                "launch_mode": "cuda_graph_capture",
                "predicted_wall_us": round(model_floor_us, 4),
                "smem_kb": 32.0,
                "regs_per_thread": 64,
                "stability": eg_rep["discovered"]["stability"],
                "ast_valid": True,
                "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                "config": {"strategy": "egraph_algebraic_optimal", "expression": eg_rep["discovered"]["expression"], "launch_mode": "cuda_graph_capture", "fp32_accum": True},
                "code": None,
            }
        )
        # Also include rejected unstable candidates in raw list so the 4-gate pruner visibly logs them!
        for idx_r, rc in enumerate(eg_rep.get("rejected_candidates", [])[:3]):
            candidates_raw.append(
                {
                    "candidate_id": f"egraph_alt_{idx_r}_{rc['op']}",
                    "strategy": str(rc["algorithm"]),
                    "backend": "triton",
                    "launch_mode": "cuda_graph_capture",
                    "predicted_wall_us": float(rc["wall_us_if_used"]),
                    "smem_kb": 32.0,
                    "regs_per_thread": 64,
                    "stability": rc["stability"],
                    "ast_valid": True,
                    "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                    "config": {"strategy": str(rc["algorithm"]), "launch_mode": "cuda_graph_capture"},
                    "code": None,
                }
            )

    else:  # semiring
        s_kind = str(spec_clean["kind"])
        s_kw = {k: v for k, v in spec_clean.items() if k in ("batch", "seq_len", "hidden_dim", "state_dim", "op_kind")}
        sem_rep = analyze_semiring_and_recurrence(s_kind, dev, dtype=dtype, emit_scaffold=True, **s_kw)
        discovery = sem_rep
        if sem_rep["kind"] == "semiring_online_monoid":
            baseline_wall_us = float(sem_rep["naive_wall_us"])
            model_floor_us = float(sem_rep["online_wall_us"])
            candidates_raw.append(
                {
                    "candidate_id": f"monoid_{sem_rep['op_kind']}_naive",
                    "strategy": "multi_pass_naive",
                    "backend": "pytorch_eager",
                    "launch_mode": "eager_triton_python",
                    "predicted_wall_us": round(baseline_wall_us, 4),
                    "smem_kb": 0.0,
                    "regs_per_thread": 32,
                    "stability": check_algebraic_stability("direct", stab_dtype),
                    "ast_valid": True,
                    "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                    "config": {"strategy": "multi_pass_naive", "launch_mode": "eager_triton_python"},
                    "code": None,
                }
            )
            candidates_raw.append(
                {
                    "candidate_id": f"monoid_{sem_rep['op_kind']}_online_single_pass",
                    "strategy": "online_associative_monoid",
                    "backend": "triton",
                    "launch_mode": "cuda_graph_capture",
                    "predicted_wall_us": round(model_floor_us, 4),
                    "smem_kb": 16.0,
                    "regs_per_thread": 48,
                    "stability": sem_rep["stability"],
                    "ast_valid": True,
                    "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                    "config": {"strategy": "online_associative_monoid", "launch_mode": "cuda_graph_capture", "fp32_accum": True},
                    "code": None,
                }
            )
        elif not sem_rep["associative"]:
            lp_nl = sem_rep["launch_plan"]
            reg_nl = {r["regime"]: float(r["total_wall_us"]) for r in lp_nl["regimes"]}
            baseline_wall_us = reg_nl["eager_triton_python"]
            model_floor_us = float(lp_nl["recommended_wall_us"])
            sc_nl = synthesize_kernel_scaffold(
                "recurrent_megakernel",
                dev,
                dtype=dtype,
                recurrent_steps=min(256, max(2, int(spec_clean.get("seq_len", 8)))),
                hidden_dim=int(spec_clean.get("hidden_dim", 512)),
            )
            candidates_raw.append(
                {
                    "candidate_id": "nonlinear_seq_eager",
                    "strategy": "sequential_eager",
                    "backend": "pytorch_eager",
                    "launch_mode": "eager_triton_python",
                    "predicted_wall_us": round(baseline_wall_us, 4),
                    "smem_kb": 0.0,
                    "regs_per_thread": 32,
                    "stability": check_algebraic_stability("direct", stab_dtype),
                    "ast_valid": True,
                    "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                    "config": {"strategy": "sequential_eager", "launch_mode": "eager_triton_python"},
                    "code": None,
                }
            )
            if sc_nl["launch_plan"] is not None:
                candidates_raw.append(
                    {
                        "candidate_id": "nonlinear_persistent_megakernel",
                        "strategy": "persistent_megakernel",
                        "backend": "triton",
                        "launch_mode": str(lp_nl["recommended_regime"]),
                        "predicted_wall_us": round(model_floor_us, 4),
                        "smem_kb": 32.0,
                        "regs_per_thread": 64,
                        "stability": check_algebraic_stability("direct", stab_dtype),
                        "ast_valid": bool(sc_nl["static_audit"]["ast_syntax_valid"]),
                        "static_audit": sc_nl["static_audit"],
                        "config": {"strategy": "persistent_megakernel", "launch_mode": str(lp_nl["recommended_regime"]), "fp32_accum": True},
                        "code": sc_nl["code"],
                    }
                )
        else:
            alg_map = {a["algorithm"]: a for a in sem_rep["algorithms"]}
            baseline_wall_us = float(alg_map["sequential_eager"]["wall_us"])
            rec_alg = str(sem_rep["recommended_algorithm"])
            model_floor_us = float(alg_map[rec_alg]["wall_us"])
            for alg_info in sem_rep["algorithms"]:
                aid = str(alg_info["algorithm"])
                is_ssd = aid.startswith("chunkwise_ssd")
                is_bl = aid.startswith("blelloch")
                sem_backend = "triton" if (is_ssd or is_bl) else "pytorch_eager"
                sem_launch = "cuda_graph_capture" if is_ssd else ("persistent_megakernel" if "megakernel" in aid else "eager_triton_python")
                candidates_raw.append(
                    {
                        "candidate_id": f"semiring_{aid}",
                        "strategy": aid,
                        "backend": sem_backend,
                        "launch_mode": sem_launch,
                        "predicted_wall_us": float(alg_info["wall_us"]),
                        "smem_kb": 48.0 if is_ssd else 16.0,
                        "regs_per_thread": 64 if is_ssd else 48,
                        "stability": sem_rep["stability"],
                        "ast_valid": True,
                        "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                        "config": {"strategy": aid, "backend": sem_backend, "launch_mode": sem_launch, "optimal_chunk_size": sem_rep["optimal_chunk_size"] if is_ssd else None, "fp32_accum": True},
                        "code": sem_rep["code"] if (is_ssd or is_bl) else None,
                    }
                )

    for c in candidates_raw:
        # Ensure every candidate carries decomposed physical features (t_compute_us, t_memory_us, t_l2_us, t_launch_us)
        if _extract_physical_features(c) is None:
            _attach_physical_features(
                c,
                *_decompose_generic_features(
                    float(c["predicted_wall_us"]),
                    dev,
                    str(c.get("launch_mode", "cuda_graph_capture")),
                ),
            )
        c["config_signature"] = _config_signature(c.get("config") or {})

    surviving, pruned = _select_portfolio(candidates_raw, dev, max_cands)
    pruned.extend(templates)

    harness = emit_operator_bench_harness(
        spec_clean,
        surviving,
        dtype=dtype,
        rtol=harness_rtol,
        atol=harness_atol,
        identity=operator.identity,
    )
    best_pred_us = float(surviving[0]["predicted_wall_us"]) if surviving else model_floor_us

    return {
        "kind": "operator_autoopt_plan",
        **operator.identity,
        "constraint_revision": dev.constraint_ir().revision(),
        "mode": mode,
        "device": dev.name,
        "arch": cap.arch,
        "dtype": dtype,
        "target_efficiency": tgt_eff,
        "spec": spec_clean,
        "model_floor_us": round(model_floor_us, 4),
        "baseline_wall_us": round(baseline_wall_us, 4),
        "predicted_best_wall_us": round(best_pred_us, 4),
        "predicted_max_speedup_x": round(baseline_wall_us / max(best_pred_us, 1e-9), 4),
        "hbl_tile_hint": hbl_hint,
        "accuracy_pareto_summary": accuracy_pareto_summary,
        "discovery_summary": {
            "kind": discovery.get("kind", mode),
            "speedup_x": discovery.get("speedup_x", discovery.get("speedup_vs_lr_x", discovery.get("speedup_vs_sequential_eager_x"))),
            "flop_reduction_x": discovery.get("flop_reduction_x", discovery.get("flop_reduction_vs_lr_x")),
        },
        "surviving_candidates": surviving,
        "pruned_candidates": pruned,
        **({"unplaced_backends": unplaced} if unplaced else {}),
        "n_surviving": len(surviving),
        "n_pruned": len(pruned),
        "bench_harness_code": harness,
    }
