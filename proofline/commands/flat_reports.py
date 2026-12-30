"""Optional report sections for the classic multi-model CLI."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, TextIO

from proofline.commands.summaries import (
    _print_pack_jobs_summary,
    _print_train_saturation_summary,
)

if TYPE_CHECKING:
    from torch import nn

    from proofline.graph.ir import ComputeDAG
    from proofline.graph.meta_inputs import TensorInputs
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput


Models = dict[str, Any]
Report = dict[str, Any]


@dataclass(frozen=True, slots=True)
class _LiveCall:
    """A fixed observation and the live capability for new shapes or timing."""

    model: nn.Module
    inputs: TensorInputs
    subject: SemanticInput


def _microarch(a: argparse.Namespace, models: dict[str, ComputeDAG], gpu: GPU) -> Report:
    from proofline.hardware.microarch import evaluate_microarch_dag

    target_phase = "fwd" if a.phase in ("forward", "both") else "train"
    u_out = {}
    for mname, mod in models.items():
        rep = evaluate_microarch_dag(
            mod, gpu, dtype=a.dtype, phase=target_phase, kv_cache_gb=a.kv_cache_gb
        )
        u_out[mname] = rep
        if not a.json:
            print(
                "\n[Microarch] %-16s T_uArch=%.2fus dominant=%s wave_eff=%.1f%% "
                "(TC=%.2fus ALU=%.2fus SFU=%.2fus Mem=%.2fus Sync=%.2fus grid_sync=%d l2=%s)"
                % (
                    mname,
                    rep["T_microarch_floor_us"],
                    rep["dominant_wall"],
                    rep["wave_efficiency"] * 100.0,
                    rep["T_tc_us"],
                    rep["T_alu_us"],
                    rep["T_sfu_us"],
                    rep["T_mem_us"],
                    rep["T_sync_and_serial_us"],
                    rep["grid_sync_stages"],
                    rep["l2_resident"],
                )
            )
            for adv in rep["advice"]:
                print("  -> %s" % adv)
    return u_out


def _format_comparability_lines(cert: dict[str, Any]) -> list[str]:
    """Render additive Track D BoundLadder / WallVector8 / Farkas / Dominance summary lines."""
    lines: list[str] = []
    details = cert.get("details") if isinstance(cert.get("details"), dict) else {}
    tier = cert.get("bound_tier") or details.get("bound_tier")
    ladder = cert.get("bound_ladder") or details.get("bound_ladder")
    wall8 = cert.get("wall_vector_8") or details.get("wall_vector_8")
    farkas = cert.get("farkas_sensitivity") or details.get("farkas_sensitivity")
    dom = cert.get("dominance_cert") or details.get("dominance_cert")

    if isinstance(ladder, dict):
        u = str(ladder.get("unit", "us"))
        measured = ladder.get("measured")
        efficiency = ladder.get("efficiency_sched")
        status = "MODEL_ONLY" if measured is None else "UNCHECKED"
        if ladder.get("is_sound") is False:
            status = "FALSIFIED"
        elif measured is not None and ladder.get("is_sound") is True:
            status = "SOUND"
        observation = "meas=unavailable" if measured is None else f"meas={measured:.3f}{u}"
        if measured is not None and efficiency is not None:
            observation += f" (eta={efficiency * 100.0:.1f}%)"
        lines.append(
            f"  [Ladder:{status}] uncond={ladder.get('uncond', 0.0):.3f}{u} "
            f"alg={ladder.get('alg_family', 0.0):.3f}{u} "
            f"sched={ladder.get('schedule_class', 0.0):.3f}{u} {observation}"
        )
    elif tier:
        lines.append(f"  [Tier] {tier}")

    if isinstance(wall8, dict) and isinstance(wall8.get("walls"), dict):
        w = wall8["walls"]
        u = str(wall8.get("unit", "us"))
        sp = wall8.get("max_single_wall_speedup")
        sp_s = f"{sp:.2f}x" if isinstance(sp, (int, float)) else "inf"
        lines.append(
            f"  [Wall8] 1st={wall8.get('dominant_wall')}({wall8.get('wall_max', 0.0):.2f}{u}) "
            f"2nd={wall8.get('second_wall')}({wall8.get('T_2nd', 0.0):.2f}{u}) "
            f"max_1wall_gain={sp_s} | "
            f"TC={w.get('TC', 0.0):.2f} FMA={w.get('FMA', 0.0):.2f} SFU={w.get('SFU', 0.0):.2f} "
            f"HBM={w.get('HBM', 0.0):.2f} L2={w.get('L2_SMEM', 0.0):.2f} "
            f"Comm={w.get('Comm', 0.0):.2f} Pipe={w.get('Pipe', 0.0):.2f} Launch={w.get('Launch', 0.0):.2f}"
        )

    if isinstance(farkas, dict):
        phys = farkas.get("physical_sensitivities") or {}
        active_phys = [f"{k}={v:.4g}" for k, v in phys.items() if v != 0]
        if active_phys:
            lines.append("  [Farkas] " + ", ".join(active_phys))

    if isinstance(dom, dict):
        lines.append(
            f"  [Dominance] {dom.get('system_a')} vs {dom.get('system_b')}: "
            f"{dom.get('verdict')} ({dom.get('reason', '')})"
        )
    return lines


def _formal(a: argparse.Namespace, models: dict[str, ComputeDAG], gpu: GPU) -> Report:
    from proofline.graph import formal_prover
    from proofline.host.analysis import certificate_payload

    target_phase = "forward" if a.phase == "forward" else "train_store"
    z_out: dict[str, Any] = {}
    for mname, dag in models.items():
        z_entry: dict[str, Any] = {}
        if a.formal_z3:
            cert = formal_prover.prove_lower_bound_z3(dag, gpu, phase=target_phase)
            z_entry["z3"] = certificate_payload(cert)
            if not a.json:
                print(
                    "[Z3] %-16s T_abs=%.2fus binding=%s proven=%s core=%s"
                    % (
                        mname,
                        cert["T_abs_floor_us"],
                        cert["binding"],
                        cert["proven"],
                        cert["unsat_core"],
                    )
                )
                for line in _format_comparability_lines(cert):
                    print(line)
        if a.emit_lean:
            out_p = a.emit_lean if len(models) == 1 else f"{a.emit_lean}.{mname}.lean"
            lres = formal_prover.emit_lean4_certificate(
                dag, gpu, out_p, phase=target_phase, verify=True
            )
            z_entry["lean"] = lres
            if not a.json:
                print(
                    "[Lean4] %-14s certified=%dns exit=%s"
                    % (mname, lres["certified_ns"], lres["exit_code"])
                )
        z_out[mname] = z_entry
    return z_out


def _precision_sweep(a: argparse.Namespace, models: dict[str, SemanticInput], gpu: GPU) -> Report:
    from proofline.discovery.precision import precision_sweep, print_precision_sweep

    p_out = {}
    for mname, mod in models.items():
        res_sw = precision_sweep(mod, gpu=gpu)
        p_out[mname] = res_sw
        if not a.json:
            print_precision_sweep(
                res_sw, title=f"\n[Precision Sweep] {mname} on {gpu.name} (input={a.input})"
            )
    return p_out


def _rewrite_opt(a: argparse.Namespace, models: dict[str, ComputeDAG], gpu: GPU) -> Report:
    from proofline.graph import formal_prover

    target_phase = "fwd" if a.phase == "forward" else "train"
    r_out = {}
    for mname, dag in models.items():
        rcert = formal_prover.prove_rewrite_family_z3(dag, gpu, phase=target_phase)
        r_out[mname] = {**rcert, "certificate": asdict(rcert["certificate"])}
        if not a.json:
            print(
                "\n[RewriteOpt] %-14s T_base=%.2fus -> T_rewrite=%.2fus (%.2fx) proven=%s groups=%d"
                % (
                    mname,
                    rcert["T_baseline_us"],
                    rcert["T_rewrite_floor_us"],
                    rcert["speedup_vs_baseline"],
                    rcert["proven"],
                    rcert["n_rewrite_groups"],
                )
            )
            for pr in rcert["prescriptions"]:
                print(
                    "  - [%s] %s -> %s (save %.2fus): %s"
                    % (pr["rule"], pr["op"], pr["variant"], pr["delta_us"], pr["reason"])
                )
    return r_out


def _canonical(a: argparse.Namespace, models: dict[str, ComputeDAG], gpu: GPU) -> Report:
    from proofline.compiler.canonical import canonical_report

    target_phase = "forward" if a.phase in ("forward", "both") else "train"
    c_out = {}
    for mname, mod in models.items():
        crep = canonical_report(mod, None, gpu=gpu, dtype=a.dtype, phase=target_phase)
        c_clean = {k: v for k, v in crep.items() if k != "canonical_dag"}
        if not a.json:
            print(
                "\n[Canonical G*] %-14s W_raw=%.3fGF -> W*=%.3fGF (elim=%.3fGF) | "
                "stages: %d -> %d | T_stage*: %.2fus | T_abs*(invariant): %.2fus (%s)"
                % (
                    mname,
                    crep["W_raw_GFLOP"],
                    crep["W_canonical_GFLOP"],
                    crep["W_eliminated_GFLOP"],
                    crep["raw_stages"],
                    crep["n_canonical_stages"],
                    crep["T_canonical_stage_us"],
                    crep["T_canonical_abs_us"],
                    crep["binding"],
                )
            )
        if a.formal_z3:
            from proofline.graph import formal_prover

            cz3 = formal_prover.prove_canonical_bound_z3(
                crep["canonical_dag"], gpu, phase=target_phase
            )
            c_clean["z3"] = {k: v for k, v in cz3.items() if k != "canonical_dag"}
            if not a.json:
                print(
                    "  [Canonical Z3] T_abs*=%.2fus proven=%s core=%s"
                    % (cz3["T_canonical_abs_us"], cz3["proven"], cz3["unsat_core"])
                )
        if a.emit_canonical_lean:
            from proofline.graph import formal_prover

            out_p = (
                a.emit_canonical_lean
                if len(models) == 1
                else f"{a.emit_canonical_lean}.{mname}.lean"
            )
            clres = formal_prover.emit_canonical_lean4_certificate(
                crep["canonical_dag"], gpu, out_p, phase=target_phase, verify=True
            )
            c_clean["lean"] = clres
            if not a.json:
                print(
                    "  [Canonical Lean4] certified=%dns work=%d io=%d exit=%s"
                    % (
                        clres["certified_ns"],
                        clres["work_flops"],
                        clres["compulsory_bytes"],
                        clres["exit_code"],
                    )
                )
        c_out[mname] = c_clean
    return c_out


def _advise(a: argparse.Namespace, models: dict[str, ComputeDAG], gpu: GPU) -> Report:
    from proofline.compiler.advisor import advise_torch_graph, print_graph_advice

    a_out = {}
    inc_bwd = bool(a.backward)
    for mname, mod in models.items():
        adv_rep = advise_torch_graph(
            mod, gpu=gpu, dtype=a.dtype, include_backward=inc_bwd, eval_mode=True
        )
        a_out[mname] = adv_rep
        if not a.json:
            print_graph_advice(adv_rep)
    return a_out


def _recurrent_rollout(a: argparse.Namespace, calls: dict[str, _LiveCall], gpu: GPU) -> Report:
    from proofline.evidence.recurrent_and_gap import analyze_recurrent_rollout

    rr_out = {}
    for mname, call in calls.items():
        rrep = analyze_recurrent_rollout(
            call.model,
            call.inputs,
            gpu=gpu,
            dtype=a.dtype,
            initial_observation=call.subject,
        )
        rr_out[mname] = rrep
        if not rrep["ok"]:
            if not a.json:
                print(
                    f"\n[Recurrent Rollout & Planning] {mname} | batch-1 trace failed: {rrep['error']}"
                )
            continue
        if not a.json:
            print(
                "\n[Recurrent Rollout & Planning] %-14s reuse_steps=%d L2_resident=%s CUDAGraph_ok=%s "
                "T_eager=%.1fus -> T_graph_L2=%.1fus (%.2fx) | B_free=%d"
                % (
                    mname,
                    rrep["max_param_reuse_steps"],
                    rrep["l2_recurrent_resident_b1"],
                    rrep["cudagraph_compatible"],
                    rrep["T_eager_b1_us"],
                    rrep["T_cudagraph_l2_b1_us"],
                    rrep["cudagraph_speedup_vs_eager_x"],
                    rrep["free_planning_batch_size"],
                )
            )
    return rr_out


def _from_trace(a: argparse.Namespace, models: dict[str, SemanticInput], gpu: GPU) -> Report:
    from proofline.evidence.recurrent_and_gap import attribute_from_profiler_trace

    tr_out = {}
    for mname, mod in models.items():
        trep = attribute_from_profiler_trace(a.from_trace, model=mod, gpu=gpu, dtype=a.dtype)
        tr_out[mname] = trep
        if not a.json:
            print(f"\n[Offline Trace Attribution] {mname}:")
            print(json.dumps(trep, indent=2, ensure_ascii=False, allow_nan=False))
    return tr_out


def _profile_gap(a: argparse.Namespace, calls: dict[str, _LiveCall], gpu: GPU) -> Report:
    from proofline.evidence.recurrent_and_gap import profile_live_gap

    gp_out = {}
    for mname, call in calls.items():
        grep = profile_live_gap(
            call.model, call.inputs, gpu=gpu, dtype=a.dtype, semantic=call.subject
        )
        gp_out[mname] = grep
        if not a.json:
            print(f"\n[Live Gap Attribution] {mname}:")
            print(json.dumps(grep, indent=2, ensure_ascii=False, allow_nan=False))
    return gp_out


def _train_saturate(a: argparse.Namespace, calls: dict[str, _LiveCall], gpu: GPU) -> Report:
    from proofline.fleet.training_and_concurrency import analyze_training_saturation

    ts_out = {}
    for mname, call in calls.items():
        srep = analyze_training_saturation(
            call.model,
            call.inputs,
            initial_observation=call.subject,
            gpu=gpu,
            dtype=a.dtype,
            grad_accum_steps=max(1, a.grad_accum),
            fused_optimizer=a.fused_opt,
            lock_batch_size=a.lock_batch,
        )
        ts_out[mname] = srep
        if not a.json:
            _print_train_saturation_summary(mname, srep)
    return ts_out


def _pack_jobs(a: argparse.Namespace, models: dict[str, SemanticInput], gpu: GPU) -> Report:
    from proofline.fleet.training_and_concurrency import (
        analyze_concurrent_workloads,
        workload_from_module,
    )

    t_phase = "forward" if a.phase == "forward" else "train"
    wls = []
    for mname, mod in models.items():
        w = workload_from_module(mod, gpu=gpu, name=mname, dtype=a.dtype, phase=t_phase)
        wls.extend([w] * (a.pack_jobs if len(models) == 1 else 1))
    mp_c = analyze_concurrent_workloads(wls, gpu=gpu, mode="multiprocess")
    pk_c = analyze_concurrent_workloads(wls, gpu=gpu, mode="shared_process_packed")
    if not a.json:
        _print_pack_jobs_summary(mp_c, pk_c)
    return {"multiprocess": mp_c, "shared_process_packed": pk_c}


def run_model_analyses(
    a: argparse.Namespace, models: Models, input_spec: TensorInputs, gpu: GPU, json_out: TextIO
) -> None:
    from proofline.graph.queries import compare_models, print_compare
    from proofline.graph.semantic import read_dag
    from proofline.host.frontends import capture_input

    # A model can branch or mutate on its next call. Every static section
    # consumes this observation; only measurements and batch sweeps need
    # a live module to execute or observe another specialization.
    subjects: dict[str, SemanticInput] = {
        name: capture_input(
            model,
            input_spec,
            dtype=a.dtype,
            gpu=gpu,
            input_requires_grad=a.backward,
            enable_grad=True if a.backward else None,
        )
        for name, model in models.items()
    }
    dags: dict[str, ComputeDAG] = {}
    if (
        a.microarch
        or a.formal_z3
        or a.emit_lean
        or a.rewrite_opt
        or a.canonical
        or a.emit_canonical_lean
        or a.advise
    ):
        dags = {name: read_dag(subject, a.dtype) for name, subject in subjects.items()}
    json_bundle: dict[str, Any] = {}
    all_failed = False

    if a.compare_gpus:
        from proofline.hardware.microarch import (
            compare_hardware,
            print_hardware_compare,
        )

        gpu_keys = [k.strip() for k in a.compare_gpus.split(",") if k.strip()]
        target_phase = "fwd" if a.phase in ("forward", "both") else "train"
        comp_out = {}
        for mname, mod in subjects.items():
            rows = compare_hardware(
                mod,
                None,
                gpus=gpu_keys,
                dtype=a.dtype,
                phase=target_phase,
                kv_cache_gb=a.kv_cache_gb,
            )
            comp_out[mname] = rows
            if not a.json:
                print_hardware_compare(
                    rows,
                    title=f"\n[Microarch Hardware Compare] {mname} (input={a.input}, dtype={a.dtype}, phase={target_phase})",
                    show_advice=a.microarch,
                )
        if a.json:
            json_bundle["compare_gpus"] = comp_out
    else:
        if a.json:
            rows = compare_models(subjects, input_spec, gpu, use=a.use, dtype=a.dtype)
            json_bundle["compare"] = [
                {k: v for k, v in r.items() if k not in ("rec", "stages")} for r in rows
            ]
        else:
            rows = print_compare(subjects, input_spec, gpu, use=a.use, dtype=a.dtype, phase=a.phase)
        all_failed = bool(rows) and all(not r["ok"] for r in rows)

    if a.microarch:
        json_bundle["microarch"] = _microarch(a, dags, gpu)
    if a.formal_z3 or a.emit_lean:
        json_bundle["formal"] = _formal(a, dags, gpu)
    if a.precision_sweep:
        json_bundle["precision_sweep"] = _precision_sweep(a, subjects, gpu)
    if a.rewrite_opt:
        json_bundle["rewrite_opt"] = _rewrite_opt(a, dags, gpu)
    if a.canonical or a.emit_canonical_lean:
        json_bundle["canonical"] = _canonical(a, dags, gpu)
    if a.advise:
        json_bundle["advise"] = _advise(a, dags, gpu)
    if a.recurrent_rollout or a.profile_gap or a.train_saturate:
        calls: dict[str, _LiveCall] = {
            name: _LiveCall(model, input_spec, subjects[name]) for name, model in models.items()
        }
    if a.recurrent_rollout:
        rollout: Report = _recurrent_rollout(a, calls, gpu)
        json_bundle["recurrent_rollout"] = rollout
        all_failed = all_failed or (
            bool(rollout) and all(not row["ok"] for row in rollout.values())
        )
    if a.from_trace:
        json_bundle["from_trace"] = _from_trace(a, subjects, gpu)
    if a.profile_gap:
        json_bundle["profile_gap"] = _profile_gap(a, calls, gpu)
    if a.train_saturate:
        json_bundle["train_saturate"] = _train_saturate(a, calls, gpu)
    if a.pack_jobs > 0:
        json_bundle["pack_jobs"] = _pack_jobs(a, subjects, gpu)

    if a.json:
        print(json.dumps(json_bundle, indent=2, ensure_ascii=False, allow_nan=False), file=json_out)

    if all_failed:
        raise SystemExit(1)
