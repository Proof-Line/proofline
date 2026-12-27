"""MCP schema and request adapter for proofline_autoloop."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from proofline.commands.mcp import semantic
from proofline.commands.mcp.arguments import (
    _opt_backend,
    _opt_nonempty_str,
    _opt_raw_str,
    _opt_str_or_map,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.physical import (
    CONSTRAINTS,
    EXCLUSIVE_TARGET,
    device,
    selector,
)
from proofline.commands.mcp.planning import Workload, workload, workload_fields
from proofline.commands.mcp.schema import (
    _BACKEND_RE,
    _INT64_MAX,
    _STR_OR_NONEMPTY_OBJ,
    _act_branch,
    _b,
    _i,
    _n,
    _ns,
    _s,
)
from proofline.config import effective_settings, use_config

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("autoloop")
    training: dict[str, Any] = {
        "if": {"required": ["eval_mode"], "properties": {"eval_mode": {"const": False}}},
        "then": {"properties": {"memory_budget_mb": _n(gt=0.0)}},
    }
    linkage: list[str] = ["entry", "inputs", "members", "bindings"]
    invocation: list[str] = [*linkage, *workload_fields()]
    live: list[str] = ["project_root", "candidate_root", "factory", "candidate_factory"]
    baseline: dict[str, Any] = {"oneOf": [
        {"properties": {"baseline": _ns()}, "required": ["input_spec"],
         "not": {"anyOf": [{"required": [key]} for key in invocation]}},
        {"properties": {"baseline": semantic.IMAGE}, "not": {"required": ["input_spec"]}},
    ]}
    properties: dict[str, Any] = {
        "action": _s(enum=list(_ACTIONS)),
        "state_path": _ns("Path to OptimizationSession JSON file"),
        **semantic.fields("baseline"),
        "candidate": {"anyOf": [_ns(), semantic.IMAGE]},
        **workload_fields(),
        "plan_only": _b(default=False),
        **{key: _ns() for key in live},
        "bench_report": {"type": "object"},
        "est_latency_us": _n(gt=0),
        "bound": _ns(),
        "candidate_id": _ns("Local trial ID shared by session_eval and session_record"),
        "candidates": {
            "type": "array",
            "minItems": 1,
            "description": "Model selectors, inline semantic candidates, or schedule specifications for offline ranking",
            "items": _STR_OR_NONEMPTY_OBJ,
        },
        "input_spec": _ns("Input shape/spec e.g. '4,128,512'"),
        "gpu": _ns(
            "Target GPU preset or profile JSON path (uses configured GPU for init/prune/diagnose; optional in session_eval and if supplied must match session GPU)"
        ),
        "constraints": CONSTRAINTS,
        "dtype": _ns(
            "Target numeric precision (uses configured precision for init/prune/diagnose; inherits session dtype in session_eval)"
        ),
        "eval_mode": _b(
            "Eval mode flag (defaults to True for init/prune/diagnose; inherits session eval_mode in session_eval)"
        ),
        "top_k": _i(1, 200, default=policy["top_k"]),
        "min_expected_speedup_x": _n(gt=0.0, default=policy["min_speedup"]),
        "memory_budget_mb": _n(0.0, desc="Evaluation workspace in MB; training budgets must be positive."),
        "max_regs_per_thread": _i(1, 255, default=policy["max_regs"]),
        "prune_pareto_dominated": _b(default=False),
        "measured_latency_us": _n(gt=0.0),
        "target_efficiency": _n(1e-3, 1.0, default=policy["target_efficiency"]),
        "patience_no_gain": _i(1, 100, default=policy["patience"]),
        "min_remaining_headroom_x": _n(1.0, default=policy["min_headroom"]),
        "ptx_source": _ns(),
        "ptxas_log": _ns(),
        "ncu_csv": _STR_OR_NONEMPTY_OBJ,
        "sass_dump": _STR_OR_NONEMPTY_OBJ,
        "inductor_cache": _STR_OR_NONEMPTY_OBJ,
        "inductor_code": _ns(),
        "backend": _s(pattern=_BACKEND_RE),
        "warmup": _i(0, default=policy["warmup"]),
        "iters": _i(1, default=policy["iters"]),
        "flush_l2": _b(default=True),
        "allow_shared_gpu": _b(default=False),
        "check_parity": _b(default=True),
        "skip_prune": _b(default=False),
        "seed": _i(0, _INT64_MAX, default=policy["seed"]),
        "notes": _s(),
    }

    return {
        "description": (
            "General-purpose closed-loop optimization accelerator: zero-GPU candidate pruning & Pareto ranking, "
            "residual latency gap attribution & stopping oracle, and stateful optimization session management. "
            "Supply an inline semantic baseline and constraints to session_init. Resume using state_path "
            "and candidate for session_eval; plan_only prices a rewrite without timing it. "
            "session_record imports a complete externally measured paired benchmark."
        ),
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": ["action"],
            **EXCLUSIVE_TARGET,
            "allOf": [
                _act_branch(
                    "session_prune", properties,
                    ["state_path", "candidates", "gpu", "constraints", "top_k", "min_expected_speedup_x", "prune_pareto_dominated"],
                    req=["state_path", "candidates"],
                ),
                _act_branch(
                    "session_diagnose", properties,
                    ["state_path", "measured_latency_us", "ptx_source", "ptxas_log", "sass_dump", "ncu_csv", "inductor_cache", "inductor_code"],
                    req=["state_path"],
                ),
                _act_branch(
                    "session_record", properties,
                    ["state_path", "candidate_id", "bench_report", "est_latency_us", "bound", "notes"],
                    req=["state_path", "candidate_id", "bench_report"],
                ),
                _act_branch("session_status", properties, ["state_path"], req=["state_path"]),
                _act_branch(
                    "session_init",
                    properties,
                    [
                        "state_path",
                        "baseline",
                        *invocation,
                        "input_spec",
                        "gpu",
                        "constraints",
                        "dtype",
                        "eval_mode",
                        "memory_budget_mb",
                        "max_regs_per_thread",
                        "target_efficiency",
                        "patience_no_gain",
                        "min_expected_speedup_x",
                        "min_remaining_headroom_x",
                    ],
                    req=["state_path", "baseline"],
                    extra={**training, **baseline},
                ),
                _act_branch(
                    "session_eval",
                    properties,
                    [
                        "state_path",
                        "candidate_id",
                        "baseline",
                        *linkage,
                        *live,
                        "plan_only",
                        "candidate",
                        "input_spec",
                        "gpu",
                        "constraints",
                        "dtype",
                        "eval_mode",
                        "backend",
                        "warmup",
                        "iters",
                        "flush_l2",
                        "allow_shared_gpu",
                        "check_parity",
                        "seed",
                        "skip_prune",
                        "ptx_source",
                        "ptxas_log",
                        "ncu_csv",
                        "sass_dump",
                        "inductor_cache",
                        "notes",
                    ],
                    req=["state_path", "candidate_id", "candidate"],
                    extra={"oneOf": [
                        {"properties": {"candidate": _ns(), "baseline": _ns()},
                         "required": ["baseline", "input_spec"],
                         "not": {"anyOf": [{"required": [key]} for key in linkage + live]}},
                        {"properties": {"candidate": semantic.IMAGE},
                         "not": {"anyOf": [{"required": ["baseline"]}, {"required": ["input_spec"]}]}},
                    ]},
                ),
                _act_branch(
                    "prune",
                    properties,
                    [
                        "baseline",
                        *invocation,
                        "candidates",
                        "input_spec",
                        "gpu",
                        "constraints",
                        "dtype",
                        "eval_mode",
                        "top_k",
                        "min_expected_speedup_x",
                        "memory_budget_mb",
                        "max_regs_per_thread",
                        "prune_pareto_dominated",
                    ],
                    req=["baseline", "candidates"],
                    extra={**training, **baseline},
                ),
                _act_branch(
                    "diagnose",
                    properties,
                    [
                        "baseline",
                        *invocation,
                        "input_spec",
                        "gpu",
                        "constraints",
                        "dtype",
                        "eval_mode",
                        "measured_latency_us",
                        "ptx_source",
                        "ptxas_log",
                        "ncu_csv",
                        "sass_dump",
                        "inductor_cache",
                        "inductor_code",
                        "target_efficiency",
                        "patience_no_gain",
                        "min_remaining_headroom_x",
                    ],
                    req=["baseline"], extra=baseline,
                ),
            ],
            "additionalProperties": False,
        },
    }


def _session_status(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.experiments.autoloop import OptimizationSession

    sp: str = _req_nonempty_str(args, "state_path")
    return OptimizationSession.load(sp).summary()


def _memory_budget(args: dict[str, Any], eval_mode: bool) -> float | None:
    if "memory_budget_mb" not in args:
        return None
    return _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=not eval_mode)


def _session_record(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.experiments.autoloop import OptimizationSession

    report: Any = args.get("bench_report")
    if not isinstance(report, dict):
        raise ValueError("bench_report must be a paired benchmark object")
    if "notes" in args and not isinstance(args["notes"], str):
        raise ValueError("notes must be a string")
    session: OptimizationSession = OptimizationSession.load(_req_nonempty_str(args, "state_path"))
    return session.record_external_bench(
        _req_nonempty_str(args, "candidate_id"), report,
        est_latency_us=_req_strict_float(args, "est_latency_us", 0.0, min_val=0.0, exclusive_min=True)
        if "est_latency_us" in args else None,
        bound=_req_nonempty_str(args, "bound", "unknown"), notes=args.get("notes"),
    )


def _baseline(args: dict[str, Any], dtype: str) -> tuple[str, Any, Any, Workload]:
    subject: SemanticInput | None = semantic.read(args, "baseline")
    axes: Workload = workload(args)
    if subject is not None:
        if "input_spec" in args:
            raise ValueError("Use inputs to bind a semantic baseline")
        return subject.name, subject, None, axes
    if args.keys() & axes.keys():
        raise ValueError("Workload axes require a semantic baseline")

    from proofline.cli import _instantiate_model, parse_input_spec

    base_spec: str = _req_nonempty_str(args, "baseline")
    inp: Any = parse_input_spec(_req_nonempty_str(args, "input_spec"), default_dtype=dtype)
    label, model = _instantiate_model(base_spec, meta_init=True)
    return label, model, inp, axes


def _session_init(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    from proofline.commands.verbs.autoloop import _baseline_spec_source_sha256
    from proofline.experiments.autoloop import OptimizationSession

    policy: dict[str, Any] = effective_settings("autoloop")
    dtype_s: str = _req_nonempty_str(args, "dtype", policy["dtype"])
    eval_m: bool = _req_strict_bool(args, "eval_mode", True)
    sp: str = _req_nonempty_str(args, "state_path")
    mem_b: float | None = _memory_budget(args, eval_m)
    max_regs: int = _req_strict_int(args, "max_regs_per_thread", policy["max_regs"], min_val=1, max_val=255)
    targ_eff = _req_strict_float(
        args, "target_efficiency", policy["target_efficiency"], min_val=1e-3, max_val=1.0
    )
    pat_ng = _req_strict_int(args, "patience_no_gain", policy["patience"], min_val=1, max_val=100)
    min_sp: float = _req_strict_float(
        args, "min_expected_speedup_x", policy["min_speedup"], min_val=0.0, exclusive_min=True
    )
    min_hr = _req_strict_float(args, "min_remaining_headroom_x", policy["min_headroom"], min_val=1.0)
    lb, bmod, inp, axes = _baseline(args, dtype_s)
    sess: OptimizationSession = OptimizationSession.create(
        sp,
        baseline_model=bmod,
        example_input=inp,
        **axes,
        gpu=target,
        dtype=dtype_s,
        eval_mode=eval_m,
        memory_budget_mb=mem_b,
        max_regs_per_thread=max_regs,
        target_efficiency=targ_eff,
        patience_no_gain=pat_ng,
        min_expected_speedup_x=min_sp,
        min_remaining_headroom_x=min_hr,
        baseline_label=lb,
        baseline_source_sha256=_baseline_spec_source_sha256(args["baseline"]) if isinstance(args["baseline"], str) else None,
    )
    return sess.summary()


def _candidates(args: dict[str, Any]) -> list[dict[str, Any]]:
    raw_cands: Any = args.get("candidates")
    if not isinstance(raw_cands, list) or len(raw_cands) == 0:
        raise ValueError("proofline_autoloop action='prune' requires a non-empty 'candidates' list")
    for idx, item in enumerate(raw_cands):
        if not ((isinstance(item, str) and item.strip()) or (isinstance(item, dict) and len(item) > 0)):
            raise ValueError(
                f"candidates[{idx}] must be a non-empty module spec string or non-empty schedule dict"
            )
    cand_objs: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_cands):
        if isinstance(item, str):
            from proofline.cli import _instantiate_model

            clbl, cmod = _instantiate_model(item.strip(), meta_init=True)
            cand_objs.append({"id": f"{idx}:{clbl}", "model": cmod})
        else:
            entry: dict[str, Any] = dict(item)
            if "id" in entry:
                if not isinstance(entry["id"], str) or not entry["id"].strip():
                    raise ValueError(f"candidates[{idx}].id must be a non-empty string, got {entry['id']!r}")
                entry["id"] = entry["id"].strip()
            else:
                entry["id"] = f"cand_{idx}"
            cand_objs.append(entry)
    return cand_objs


def _session_prune(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.experiments.autoloop import OptimizationSession

    policy: dict[str, Any] = effective_settings("autoloop")
    session: OptimizationSession = OptimizationSession.load(_req_nonempty_str(args, "state_path"))
    return session.prune(
        _candidates(args),
        gpu_override=selector(args, policy["gpu"]) if "gpu" in args or "constraints" in args else None,
        top_k=_req_strict_int(args, "top_k", policy["top_k"], min_val=1, max_val=200),
        min_expected_speedup_x=_req_strict_float(args, "min_expected_speedup_x", 1.0, min_val=0.0, exclusive_min=True)
        if "min_expected_speedup_x" in args else None,
        prune_pareto_dominated=_req_strict_bool(args, "prune_pareto_dominated", False),
    )


def _session_diagnose(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.experiments.autoloop import OptimizationSession

    session: OptimizationSession = OptimizationSession.load(_req_nonempty_str(args, "state_path"))
    return session.diagnose(**_diagnostics(args))


def _prune(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    from proofline.experiments.autoloop import prune_and_rank_candidates

    policy: dict[str, Any] = effective_settings("autoloop")
    dtype_s: str = _req_nonempty_str(args, "dtype", policy["dtype"])
    eval_m: bool = _req_strict_bool(args, "eval_mode", True)
    mem_b: float | None = _memory_budget(args, eval_m)
    top_k: int = _req_strict_int(args, "top_k", policy["top_k"], min_val=1, max_val=200)
    min_sp: float = _req_strict_float(
        args, "min_expected_speedup_x", policy["min_speedup"], min_val=0.0, exclusive_min=True
    )
    max_regs: int = _req_strict_int(args, "max_regs_per_thread", policy["max_regs"], min_val=1, max_val=255)
    prune_pareto: bool = _req_strict_bool(args, "prune_pareto_dominated", False)
    _lb, bmod, inp, axes = _baseline(args, dtype_s)
    return prune_and_rank_candidates(
        bmod,
        _candidates(args),
        example_input=inp,
        **axes,
        gpu=target,
        dtype=dtype_s,
        eval_mode=eval_m,
        top_k=top_k,
        min_expected_speedup_x=min_sp,
        memory_budget_mb=mem_b,
        max_regs_per_thread=max_regs,
        prune_pareto_dominated=prune_pareto,
    )


def _diagnostics(args: dict[str, Any]) -> dict[str, Any]:
    meas_us: float | None = (
        _req_strict_float(args, "measured_latency_us", 0.0, min_val=0.0, exclusive_min=True)
        if "measured_latency_us" in args
        else None
    )
    ptx_s = _opt_raw_str(args, "ptx_source")
    ptxas_s = _opt_raw_str(args, "ptxas_log")
    ncu_v = _opt_str_or_map(args, "ncu_csv", raw_text=True)
    sass_v = _opt_str_or_map(args, "sass_dump", raw_text=True)
    ind_c = _opt_str_or_map(args, "inductor_cache")
    ind_code = _opt_raw_str(args, "inductor_code")
    return dict(
        measured_latency_us=meas_us,
        ptx_source=ptx_s,
        ptxas_log=ptxas_s,
        ncu_csv=ncu_v,
        sass_dump=sass_v,
        inductor_cache=ind_c,
        inductor_code=ind_code,
    )


def _diagnose(args: dict[str, Any], target: GPU | ConstraintIR) -> dict[str, Any]:
    from proofline.experiments.autoloop import diagnose_optimization_gap

    policy: dict[str, Any] = effective_settings("autoloop")
    dtype_s: str = _req_nonempty_str(args, "dtype", policy["dtype"])
    eval_m: bool = _req_strict_bool(args, "eval_mode", True)
    targ_eff = _req_strict_float(
        args, "target_efficiency", policy["target_efficiency"], min_val=1e-3, max_val=1.0
    )
    pat_ng = _req_strict_int(args, "patience_no_gain", policy["patience"], min_val=1, max_val=100)
    min_hr = _req_strict_float(args, "min_remaining_headroom_x", policy["min_headroom"], min_val=1.0)
    _lb, bmod, inp, axes = _baseline(args, dtype_s)
    return diagnose_optimization_gap(
        model=bmod,
        example_input=inp,
        **axes,
        gpu=target,
        dtype=dtype_s,
        eval_mode=eval_m,
        **_diagnostics(args),
        target_efficiency=targ_eff,
        patience_no_gain=pat_ng,
        min_remaining_headroom_x=min_hr,
    )


def _session_eval(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.verbs.autoloop import _baseline_spec_source_sha256
    from proofline.commands.verbs.random_state import (
        _isolated_rng_context_for_autoloop,
        _seed_all_rngs_for_init,
    )
    from proofline.experiments.autoloop import OptimizationSession
    from proofline.hardware.constraints import host_configuration

    policy: dict[str, Any] = effective_settings("autoloop")
    # session_eval
    sp: str = _req_nonempty_str(args, "state_path")
    cid: str = _req_nonempty_str(args, "candidate_id")
    trial: SemanticInput | None = semantic.read(args, "candidate")
    if trial is None:
        if args.keys() & {"project_root", "candidate_root", "factory", "candidate_factory"}:
            raise ValueError("Use candidate IR for source materialization options")
        base_spec: str = _req_nonempty_str(args, "baseline")
        cand_spec: str = _req_nonempty_str(args, "candidate")
        inp_s: str = _req_nonempty_str(args, "input_spec")
    elif "baseline" in args or "input_spec" in args:
        raise ValueError("A semantic session already contains the baseline and its bindings")
    seed_raw = _req_strict_int(args, "seed", policy["seed"], min_val=0, max_val=(2**63 - 1))
    warmup_v = _req_strict_int(args, "warmup", policy["warmup"], min_val=0)
    iters_v = _req_strict_int(args, "iters", policy["iters"], min_val=1)
    flush_l2_v = _req_strict_bool(args, "flush_l2", True)
    allow_shared_v = _req_strict_bool(args, "allow_shared_gpu", False)
    check_parity_v = _req_strict_bool(args, "check_parity", True)
    skip_prune_v = _req_strict_bool(args, "skip_prune", False)
    backend_v = _opt_backend(args)
    ptx_s = _opt_raw_str(args, "ptx_source")
    ptxas_s = _opt_raw_str(args, "ptxas_log")
    ncu_v = _opt_str_or_map(args, "ncu_csv", raw_text=True)
    sass_v = _opt_str_or_map(args, "sass_dump", raw_text=True)
    ind_c = _opt_str_or_map(args, "inductor_cache")
    if "notes" in args:
        if not isinstance(args["notes"], str):
            raise ValueError(
                f"'notes' must be a string, got {type(args['notes']).__name__}: {args['notes']!r}"
            )
        notes_val = args["notes"]
    else:
        notes_val = policy["notes"]
    override: str | ConstraintIR | None = (
        selector(args, policy["gpu"]) if "gpu" in args or "constraints" in args else None
    )
    req_dtype = _req_nonempty_str(args, "dtype") if "dtype" in args else None
    req_em = _req_strict_bool(args, "eval_mode", True) if "eval_mode" in args else None
    sess: OptimizationSession = OptimizationSession.load(sp)
    target: GPU = sess._gpu(override)
    sess_dtype = str(sess.state["config"]["dtype"])
    sess_eval_mode = bool(sess.state["config"]["eval_mode"])
    if req_em is not None and req_em is not sess_eval_mode:
        raise ValueError(
            f"session_eval eval_mode={req_em!r} conflicts with session eval_mode={sess_eval_mode!r}"
        )
    with use_config(host_configuration(target)):
        if req_dtype is not None:
            env: ConstraintIR = target.constraint_ir()
            if env.canonical_format(req_dtype) != env.canonical_format(sess_dtype):
                raise ValueError(f"session_eval dtype {req_dtype!r} conflicts with session dtype {sess_dtype!r}")
        cmod: Any
        bmod: Any
        inp: Any
        if trial is not None:
            baseline: SemanticInput | None = sess.semantic_baseline
            if baseline is None:
                raise ValueError("Semantic candidate requires an IR session")
            fields: dict[str, Any] = baseline.options
            fields.update({key: args[key] for key in fields if key in args})
            cmod = trial.bind(**fields)
            bmod = inp = None
        else:
            from proofline.cli import _instantiate_model, parse_input_spec

            with _isolated_rng_context_for_autoloop(seed_raw):
                inp = parse_input_spec(inp_s, default_dtype=sess_dtype)
                _seed_all_rngs_for_init(seed_raw)
                _lb, bmod = _instantiate_model(base_spec, meta_init=False)
                sess_base_lbl: str = str(sess.state["baseline"].get("label") or "")
                if sess_base_lbl and _lb != sess_base_lbl:
                    raise ValueError(
                        f"session_eval baseline {_lb!r} conflicts with persisted session baseline {sess_base_lbl!r}"
                    )
                _seed_all_rngs_for_init(seed_raw)
                _lc, cmod = _instantiate_model(cand_spec, meta_init=False)
        return sess.evaluate_candidate(
            cid,
            cmod,
            baseline_model=bmod,
            example_input=inp,
            project_root=_opt_nonempty_str(args, "project_root"),
            candidate_root=_opt_nonempty_str(args, "candidate_root"),
            factory=_opt_nonempty_str(args, "factory"),
            candidate_factory=_opt_nonempty_str(args, "candidate_factory"),
            plan_only=_req_strict_bool(args, "plan_only", False),
            backend=backend_v,
            warmup=warmup_v,
            iters=iters_v,
            flush_l2=flush_l2_v,
            allow_shared_gpu=allow_shared_v,
            check_parity=check_parity_v,
            seed=seed_raw,
            ptx_source=ptx_s,
            ptxas_log=ptxas_s,
            ncu_csv=ncu_v,
            sass_dump=sass_v,
            inductor_cache=ind_c,
            notes=notes_val,
            force_skip_prune=skip_prune_v,
            gpu_override=target,
            baseline_source_sha256=None if trial is not None else _baseline_spec_source_sha256(base_spec),
        )


def _fresh(
    operation: Callable[[dict[str, Any], GPU | ConstraintIR], dict[str, Any]],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def invoke_on_target(args: dict[str, Any]) -> dict[str, Any]:
        default: str = effective_settings("autoloop")["gpu"]
        with device(args, default, "proofline_autoloop") as target:
            return operation(args, target)

    return invoke_on_target


_ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "prune": _fresh(_prune),
    "diagnose": _fresh(_diagnose),
    "session_init": _fresh(_session_init),
    "session_status": _session_status,
    "session_prune": _session_prune,
    "session_diagnose": _session_diagnose,
    "session_record": _session_record,
    "session_eval": _session_eval,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    return _ACTIONS[_req_nonempty_str(args, "action")](args)
