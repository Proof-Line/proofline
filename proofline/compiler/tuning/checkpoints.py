"""Separate saved search inputs from decisions that must be earned by new trials."""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

from proofline import __version__
from proofline._utils import strict_int
from proofline.compiler.tuning.execution import issue_programs, worker_revision
from proofline.compiler.tuning.ledger import catalog_stop
from proofline.compiler.tuning.observations import Pending
from proofline.compiler.tuning.portfolio import _portfolio
from proofline.compiler.tuning.recipes import DAG_SCHEDULE_VERSION, current_recipes
from proofline.compiler.tuning.semantic import TuningQuery
from proofline.compiler.tuning.worker_protocol import WORKER_PROTOCOL
from proofline.config import use_config

Record = dict[str, Any]
EVIDENCE_VERSION = 3


def empty_results() -> Record:
    return {
        "round": 0,
        "rounds_without_improvement": 0,
        "calibration": {
            "model_type": "uncalibrated",
            "ratios": [],
            "scale_factor": 1.0,
            "factors": {
                "a_compute": 1.0,
                "a_memory": 1.0,
                "a_l2": 1.0,
                "a_launch": 1.0,
            },
            "loo_mape_pct": None,
            "loo_mape_4factor_pct": None,
            "loo_mape_scalar_pct": None,
        },
        "trials": [],
        "best_candidate_id": None,
        "best_measured_us": None,
        "best_efficiency": 0.0,
        "stop_status": "CONTINUE",
        "pareto_frontier": {
            "per_instance": {},
            "pareto_ids": [],
            "noisy_ids": [],
            "merge_pairs": [],
        },
    }


def install_plan(state: Record, plan: Record) -> None:
    """Start a new ledger. Only fresh solver output is packaged as worker code."""
    candidates = plan["surviving_candidates"]
    state.update(
        empty_results(),
        version=__version__,
        session_id=uuid.uuid4().hex,
        worker_protocol=WORKER_PROTOCOL,
        evidence_version=EVIDENCE_VERSION,
        spec=plan["spec"],
        dtype=plan["dtype"],
        model_floor_us=plan["model_floor_us"],
        baseline_wall_us=plan["baseline_wall_us"],
        accuracy_pareto_summary=plan["accuracy_pareto_summary"],
        candidates={c["candidate_id"]: {**c, "status": "pending"} for c in candidates},
        seen_signatures=[c["config_signature"] for c in candidates],
        pruned_initial=plan["pruned_candidates"],
        parity_contract=plan["parity_contract"],
        bench_harness_code=plan["bench_harness_code"],
    )
    if plan["mode"] == "egraph":
        # Even an empty catalog may predate standalone bias pricing.
        state["egraph_schedule_version"] = DAG_SCHEDULE_VERSION
    state["stop_status"] = catalog_stop(state["candidates"])
    if plan.get("unplaced_backends"):
        state["unplaced_backends"] = plan["unplaced_backends"]
    programs = Pending(state).programs if plan["mode"] == "einsum" else {}
    source = issue_programs(state, programs)
    state["bench_harness_code"] = source
    state["worker_revision"] = worker_revision(source, programs)


def open_checkpoint(saved: Record) -> Record:
    """Keep historical evidence readable but out of all live decision paths."""
    worker = strict_int(
        saved.get("worker_protocol", 0),
        "worker_protocol",
        min_val=0,
        max_val=WORKER_PROTOCOL,
    )
    version = strict_int(
        saved.get("evidence_version", 0),
        "evidence_version",
        min_val=0,
        max_val=EVIDENCE_VERSION,
    )
    if (
        worker == WORKER_PROTOCOL
        and version == EVIDENCE_VERSION
        and saved.get("session_id")
        and saved.get("worker_revision")
        and saved.get("parity_contract")
        and "tuning_policy" in saved
        and current_recipes(saved)
        and all(
            isinstance(t, dict)
            and {"candidate_id", "trial_key", "evidence_id", "claim"} <= t.keys()
            for t in saved["trials"]
        )
    ):
        return saved

    state = dict(saved)
    for name in (
        "session_id",
        "trial_spec",
        "unplaced_backends",
        "measurement_domain",
        "worker_revision",
    ):
        state.pop(name, None)
    state.update(
        empty_results(),
        candidates={},
        seen_signatures=[],
        pruned_initial=[],
        bench_harness_code=None,
        stop_status="REISSUE_REQUIRED",
        quarantine=saved,
    )
    return state


def reissue(state: Record, query: TuningQuery) -> None:
    """Replan from the pinned problem, never from old prices, winners or source."""
    accuracy = state.get("accuracy_pareto_summary") or {}
    prior = state.get("parity_contract") or {
        name: accuracy[f"harness_{name}"]
        for name in ("atol", "rtol")
        if f"harness_{name}" in accuracy
    }
    with use_config({"defaults": {"autoopt": dict(prior)}}):
        plan = _portfolio(
            query,
            target_efficiency=state["target_efficiency"],
            max_rel_error=accuracy.get("max_rel_error"),
            min_sqnr_db=accuracy.get("min_sqnr_db"),
            input_bound=accuracy.get("input_bound"),
            outlier_ratio=accuracy.get("outlier_ratio"),
        )
    if any(plan["parity_contract"][name] > limit for name, limit in prior.items()):
        raise ValueError(
            "Replanning would loosen the comparison contract; create a new session"
        )
    state["gpu_dict"] = dataclasses.asdict(query.target.gpu)
    install_plan(state, plan)
