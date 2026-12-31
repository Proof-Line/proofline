"""Mutations for op_autoopt."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._native.refinement import Action, Plan
from proofline.compiler.forge.refinement import refine_kernel, review_fixed
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _decompose_family_features,
    _decompose_generic_features,
)
from proofline.compiler.tuning.overrides import _synthesize_scaffold_with_overrides
from proofline.compiler.tuning.search import (
    _allowed_row_team,
    _allows_split_k,
    _config_signature,
    _register_budget,
    _row_choices,
    _row_config,
    _workspace_ceiling,
    _workspace_fields,
)
from proofline.compiler.tuning.semantic import TuningQuery, tuning_query
from proofline.config import effective_settings
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput


def mutate_kernel_from_evidence(
    spec: Mapping[str, Any] | SemanticInput | Path,
    current_config: Mapping[str, Any],
    gpu: str | GPU | ConstraintIR | None = None,
    *,
    dtype: str | None = None,
    floor_us: float | None = None,
    measured_us: float | None = None,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    sass_dump: str | None = None,
    ncu_csv: str | None = None,
    error_report: Mapping[str, Any] | None = None,
    bench_report: Mapping[str, Any] | None = None,
    schedule_hint: Mapping[str, Any] | None = None,
    target_efficiency: float | None = None,
    region: str | int | None = None,
    family: str | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> dict[str, Any]:
    """Map hardware/correctness evidence via `forge_iterate` into concrete mutated configs & runnable code."""
    with tuning_query(spec, gpu, dtype, region, family, batch_size, prompt_len, context_len) as query:
        report: dict[str, Any] = prepare_mutation(
            query,
            current_config,
            floor_us=floor_us,
            measured_us=measured_us,
            ptx_source=ptx_source,
            ptxas_log=ptxas_log,
            sass_dump=sass_dump,
            ncu_csv=ncu_csv,
            error_report=error_report,
            bench_report=bench_report,
            schedule_hint=schedule_hint,
            target_efficiency=target_efficiency,
        ).report
        return {**report, **query.identity}


@dataclass(frozen=True, slots=True)
class Mutation:
    decision: Plan
    report: dict[str, Any]


def parity_failed(decision: Plan) -> bool:
    """The same correctness actions veto a new measurement and its replay."""
    return any(step.action in (Action.NUMERICS, Action.LOCATE) for step in decision.steps)


def _bound_row(
    cfg: Mapping[str, Any], spec: Mapping[str, Any], dev: GPU, dtype: str
) -> dict[str, Any] | None:
    from proofline.scheduling.reduction import resolve_reduction_trial

    coordinates: dict[str, Any] = dict(cfg)
    # Legacy streaming trials stored a tile but predate split ownership.
    if "iteration_elements" in coordinates:
        coordinates.setdefault("split_row", 1)
    current: dict[str, Any] | None = resolve_reduction_trial(
        op_kind=spec["op_kind"],
        num_rows=spec["num_rows"],
        hidden_dim=spec["hidden_dim"],
        dtype=cfg.get("dtype") or dtype,
        device=dev,
        max_regs_per_thread=_register_budget(cfg),
        max_workspace_bytes=_workspace_ceiling(spec, cfg),
        coordinates=coordinates,
    )
    if current is None or cfg.get("regime", current["regime"]) != current["regime"]:
        return None
    return current


def _row_feedback(
    decision: Plan,
    report: dict[str, Any],
    cfg: dict[str, Any],
    current: dict[str, Any],
    spec: Mapping[str, Any],
    dev: GPU,
    dtype: str,
) -> tuple[dict[str, Any], list[str]]:
    """Translate directional evidence into a complete, executable row proposal."""
    if not decision.steps:
        return cfg, []
    # Keep the diagnostic's trigger, provenance and ID. Translate the generic
    # matrix advice only here, where the available executable rows are known.
    advice: dict[str, str] = {
        "registers": "Re-solve the row under a tighter register grant and check local traffic.",
        "wave_quantization": "Compare admitted split_row owners with higher wave efficiency, including the statistics merge.",
        "latency_hiding": "Compare the available iteration_elements and warp teams for this row.",
        "sfu_smem": "Compare standard and fast SFU operations in the row kernel.",
    }
    for hint in report["mutations"]:
        if hint["category"] in advice:
            action: str = advice[hint["category"]]
            report["next_iteration_prompt"] = report["next_iteration_prompt"].replace(
                hint["action"], action
            )
            hint["action"] = action

    precision: str = cfg.get("dtype") or dtype
    original_budget: int = _register_budget(cfg)
    budget: int = original_budget
    proposed: dict[str, Any] = _row_config(cfg, current)
    proposed["backend"] = "triton"
    proposed["max_regs_per_thread"] = original_budget
    changes: list[str] = []
    actions: set[Action] = {step.action for step in decision.steps}
    parity: bool = parity_failed(decision)
    if parity:
        if proposed.get("fast_math_sfu") or not proposed.get("fp32_accum", True):
            proposed.update(fp32_accum=True, fast_math_sfu=False)
            changes.append("use FP32 row statistics and standard SFU operations")
    else:
        for step in decision.steps:
            if (
                step.action
                in (Action.COMPILED_SPILL, Action.LOCAL_SPILL, Action.OCCUPANCY)
                and step.after.registers is not None
            ):
                budget = min(budget, step.after.registers)
        if budget < original_budget:
            proposed["max_regs_per_thread"] = budget
            changes.append(f"re-solve row ownership with a {budget}-register ceiling")
        if Action.FAST_MATH in actions and not proposed.get("fast_math_sfu"):
            proposed["fast_math_sfu"] = True
            changes.append("use fast SFU operations in the row kernel")
        if Action.LAUNCH in actions:
            proposed["launch_mode"] = report["launch_plan"]["recommended_regime"]
            changes.append("select the recommended launch for the row chain")

    # A row split trades more CTAs against a real statistics workspace and
    # second dispatch. Compare admitted choices rather than doubling split_k.
    wave: bool = not parity and Action.SPLIT in actions
    if wave or decision.deterministic_reduction or budget < original_budget:
        choices: list[dict[str, Any]] = _row_choices(spec, dev, precision, budget, cfg)
        selected: dict[str, Any] | None = None
        if decision.deterministic_reduction:
            selected = next((row for row in choices if row["split_row"] == 1), None)
        elif wave:
            # Keep the solver's cost and tie ordering among improvements.
            selected = next(
                (
                    row
                    for row in choices
                    if row["wave_efficiency"] > current["wave_efficiency"]
                ),
                None,
            )
        if selected is None and choices and budget < original_budget:
            selected = choices[0]
        if selected is not None:
            proposed = _row_config(proposed, selected)
            if selected["split_row"] != current["split_row"]:
                changes.append(
                    f"change split_row {current['split_row']}->{selected['split_row']} with {selected['workspace_bytes']} B of statistics"
                )
    return (proposed, changes) if changes and _allowed_row_team(proposed) else (cfg, [])


def _mutation_report(
    query: TuningQuery,
    it: dict[str, Any],
    cur_cfg: dict[str, Any],
    mutated_cfg: dict[str, Any],
) -> dict[str, Any]:
    return {
        "kind": "operator_evidence_mutation",
        "constraint_revision": query.target.revision,
        "verdict": it["verdict"],
        "should_stop": bool(it["should_stop"]),
        "forge_iteration": it,
        "previous_config": cur_cfg,
        "mutated_config": mutated_cfg,
        "config_signature": _config_signature(mutated_cfg),
        "applied_changes": [],
        "predicted_wall_us": None,
        "code": None,
    }


def prepare_mutation(
    query: TuningQuery,
    current_config: Mapping[str, Any],
    *,
    floor_us: float | None = None,
    measured_us: float | None = None,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    sass_dump: str | None = None,
    ncu_csv: str | None = None,
    error_report: Mapping[str, Any] | None = None,
    bench_report: Mapping[str, Any] | None = None,
    schedule_hint: Mapping[str, Any] | None = None,
    target_efficiency: float | None = None,
) -> Mutation:
    """Map hardware/correctness evidence via `forge_iterate` into concrete mutated configs & runnable code."""
    options: dict[str, Any] = effective_settings("autoopt")
    dtype: str = query.dtype
    target_efficiency = (
        options["target_eff"] if target_efficiency is None else target_efficiency
    )
    dev: GPU = query.target.gpu
    cur_cfg: dict[str, Any] = dict(current_config)
    evidence: dict[str, Any] = {
        "measured_us": measured_us,
        "ptx_source": ptx_source,
        "ptxas_log": ptxas_log,
        "ncu_csv": ncu_csv,
        "sass_dump": sass_dump,
        "error_report": error_report,
        "bench_report": bench_report,
        "schedule_hint": schedule_hint,
    }
    # Only a family solver can lower edited coordinates back into a new body.
    # A fresh config on unchanged code is not a new implementation to measure.
    if query.mode != "family":
        decision, it = review_fixed(query.target.constraints, **evidence)
        report = _mutation_report(query, it, cur_cfg, copy.deepcopy(cur_cfg))
        report["status"] = "fixed"
        return Mutation(decision, report)

    forge: dict[str, Any] = effective_settings("forge")
    spec: Mapping[str, Any] = query.spec
    cur_launch: str = str(cur_cfg.get("launch_mode", forge["launch_mode"]))
    fam: str = query.operation.family

    row_trial: bool = fam == "reduction"
    eager: bool = cur_cfg.get("backend") == "pytorch_eager"
    external: bool = cur_cfg.get("backend") == "external"
    current: dict[str, Any] | None = None
    chain: int = int(
        spec.get("recurrent_steps", spec.get("num_kernels_in_chain", forge["kernels"]))
    )
    if row_trial:
        # Eager observations calibrate the baseline; CUDA row templates require
        # a device body. Neither is an editable Triton physical trial.
        if cur_cfg.get("backend", "triton") == "triton":
            current = _bound_row(cur_cfg, spec, dev, dtype)
        if current is not None and floor_us is None:
            floor_us = float(current["estimated_seconds"]) * 1e6
        chain = 2 if int((current or cur_cfg).get("split_row") or 1) > 1 else 1
    floor_us = options["floor_us"] if floor_us is None else floor_us
    decision, it = refine_kernel(
        {**cur_cfg, "max_regs_per_thread": _register_budget(cur_cfg)},
        max(float(floor_us), 1e-4),
        dev,
        current_launch_mode=cur_launch,
        num_kernels_in_chain=chain,
        static_shapes=bool(spec.get("static_shapes", True)),
        homogeneous_batch_launches=(fam == "moe"),
        can_fuse_megakernel=fam == "recurrent_megakernel" or (row_trial and chain == 1),
        target_efficiency=target_efficiency,
        **evidence,
    )

    mutated_cfg: dict[str, Any] = copy.deepcopy(cur_cfg)
    applied_changes: list[str] = []
    if current is not None:
        mutated_cfg, applied_changes = _row_feedback(
            decision, it, cur_cfg, current, spec, dev, dtype
        )

    # The eager observation is calibration data, not a Triton template.
    for step in () if row_trial or eager or external else decision.steps:
        action: Action = step.action
        if action in (Action.NUMERICS, Action.LOCATE):
            mutated_cfg.update(fp32_accum=True, allow_tf32=False)
            if decision.deterministic_reduction:
                mutated_cfg["split_k"] = step.after.split_k
                applied_changes.append(
                    "disabled split_k atomics for determinism + enforced FP32 accum"
                )
            else:
                applied_changes.append(
                    "enforced fp32_accum=True & allow_tf32=False (IEEE dot)"
                )
        elif action == Action.LAUNCH:
            rec_mode: str = it["launch_plan"]["recommended_regime"]
            mutated_cfg["launch_mode"] = rec_mode
            if decision.persistent and fam != "attention":
                mutated_cfg["persistent"] = True
            applied_changes.append(f"upgraded launch_mode {cur_launch} -> {rec_mode}")
        elif action in (Action.COMPILED_SPILL, Action.LOCAL_SPILL):
            mutated_cfg["max_regs_per_thread"] = step.after.registers
            mutated_cfg["num_stages"] = step.after.stages
            if step.after.rows != step.before.rows:
                mutated_cfg["BLOCK_M"] = step.after.rows
            applied_changes.append(
                f"capped max_regs {step.before.registers or 128}->{step.after.registers} and "
                f"num_stages {step.before.stages or 3}->{step.after.stages} to eliminate register spill"
            )
        elif action == Action.SWIZZLE:
            mutated_cfg["swizzle_xor"] = True
            if str(mutated_cfg.get("backend", "triton")).strip().lower() == "triton":
                applied_changes.append(
                    "enabled grouped L2 CTA tile swizzling (Triton manages SMEM bank swizzle internally)"
                )
            else:
                applied_changes.append(
                    "enabled CuTe XOR SMEM swizzle / +8 bank padding"
                )
        elif action == Action.PIPELINE:
            mutated_cfg["num_stages"] = step.after.stages
            applied_changes.append(
                f"increased async pipeline depth num_stages {step.before.stages or 2}->{step.after.stages}"
            )
        elif action == Action.SPLIT:
            if not _allows_split_k(fam, mutated_cfg, spec):
                continue
            mutated_cfg["split_k"] = step.after.split_k
            applied_changes.append(
                f"increased split_k {step.before.split_k or 1}->{step.after.split_k} to fill SM waves"
            )
        elif action == Action.VECTORIZE:
            mutated_cfg["vectorize_128b"] = True
            applied_changes.append(
                "enforced 16B-aligned contiguous inner-dim loads (LDG.E.128)"
            )
        elif action == Action.OCCUPANCY:
            mutated_cfg["max_regs_per_thread"] = step.after.registers
            applied_changes.append(
                f"crossed register occupancy cliff max_regs {step.before.registers or 128}->{step.after.registers}"
            )
        elif action == Action.COALESCE:
            mutated_cfg["coalesced_transpose"] = True
            applied_changes.append(
                "enabled 32B warp-coalesced inner-dim access / transposed staging"
            )
        elif action == Action.FAST_MATH:
            mutated_cfg["fast_math_sfu"] = True
            applied_changes.append(
                "replaced slow libm exp/rsqrt with fast-math SFU / exp2 approximations"
            )

    res = _mutation_report(query, it, cur_cfg, mutated_cfg)

    if external:
        res.update(status="external", requires_external_implementation=True)
        return Mutation(decision, res)
    if eager or (row_trial and current is None):
        if cur_cfg.get("backend", "triton") == "triton":
            res.update(status="unplaced", reason="The recorded row is outside the executable domain.")
        return Mutation(decision, res)

    # Re-synthesize the family scaffold before pricing an edited configuration.
    mutated_code: str | None = None
    mutated_pred_us: float = float(it["launch_plan"]["recommended_wall_us"])
    mutated_smem_kb: float | None = None
    mutated_regs: int | None = None
    mutated_feats: tuple[float, float, float, float] | None = None
    if applied_changes:
        eff_dt: str = str(mutated_cfg.get("dtype") or dtype)
        eff_backend: str = (
            str(mutated_cfg.get("backend", "triton"))
            if mutated_cfg.get("backend") in ("triton", "cuda")
            else "triton"
        )
        sc_m: dict[str, Any] = _synthesize_scaffold_with_overrides(
            query,
            dtype=eff_dt,
            backend=eff_backend,
            config_overrides=mutated_cfg,
        )
        if sc_m["launch_plan"] is None:
            res.update(
                status="unplaced",
                reason=sc_m["reason"],
                proposed_changes=applied_changes,
            )
            return Mutation(decision, res)
        mutated_code = sc_m["code"]
        res.update(requested_max_regs=sc_m["requested_max_regs"], maxnreg=sc_m["maxnreg"])
        if "cuda" in sc_m:
            res["cuda"] = sc_m["cuda"]
        if sc_m.get("override_in_domain") is False or sc_m.get("cuda", {}).get("requires_device_body"):
            # Preserve the explicit edit for a human author while keeping it
            # out of automatic dispatch and modeled performance comparisons.
            res.update(
                status="override",
                applied_changes=applied_changes,
                code=mutated_code,
                override_in_domain=sc_m.get("override_in_domain"),
                domain=sc_m.get("domain"),
            )
            return Mutation(decision, res)
        bs_m: dict[str, Any] = sc_m["schedule_summary"]
        res.update(_workspace_fields(sc_m, spec, mutated_cfg))
        lp_m: dict[str, Any] = sc_m["launch_plan"]
        if row_trial:
            mutated_cfg = _row_config(mutated_cfg, bs_m)
            mutated_cfg["launch_mode"] = lp_m["recommended_regime"]
            res.update(launch_plan=lp_m, schedule_summary=bs_m)
        mutated_cfg["entry_point"] = sc_m["entry_point"]
        res.update(mutated_config=mutated_cfg, config_signature=_config_signature(mutated_cfg))
        mutated_pred_us = float(lp_m["recommended_wall_us"])
        mutated_smem_kb = bs_m["shared_bytes"] / 1024
        mutated_regs = int(bs_m["est_regs_per_thread"])
        if sc_m.get("override_in_domain"):
            mutated_smem_kb = sc_m["override_resources"]["shared_bytes"] / 1024
            mutated_regs = sc_m["override_resources"]["registers"]
        m_launch: str = str(
            mutated_cfg.get("launch_mode") or lp_m["recommended_regime"]
        )
        mutated_feats = _decompose_family_features(
            fam, spec, dev, eff_dt, bs_m, lp_m, m_launch, mutated_pred_us, mutated_cfg
        )

    res.update(
        applied_changes=applied_changes,
        predicted_wall_us=round(mutated_pred_us, 4),
        code=mutated_code,
    )
    if mutated_smem_kb is not None:
        res["smem_kb"] = mutated_smem_kb
    if mutated_regs is not None:
        res["regs_per_thread"] = mutated_regs
    if mutated_feats is not None:
        _attach_physical_features(res, *mutated_feats)
    else:
        _attach_physical_features(
            res,
            *_decompose_generic_features(
                mutated_pred_us,
                dev,
                str(mutated_cfg.get("launch_mode", cur_launch)),
            ),
        )
    return Mutation(decision, res)
