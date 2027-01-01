"""Process-isolated dynamic comparator & two-tier Lean/Dynamic adjudicator.

Follows strict Challenge / Solution / Comparator separation:
  - Top-level imports are strictly stdlib + `proofline.tcb.client` + `proofline.tcb.core_ir`
    (ZERO `torch`, `numpy`, or `z3` top-level imports).
  - `run_isolated_comparator` executes reference and candidate targets inside a fresh OS
    subprocess (`-E -s -X utf8 -B -m proofline.tcb._comparator_worker`) so segfaults,
    `os._exit`, CUDA `cudaErrorIllegalAddress` / device-side asserts, and hangs never
    corrupt the parent process or its CUDA context.
  - `adjudicate_equivalence` cleanly separates formal closed-world Lean 4 proofs
    (`PROOF_LEAN` / `REFUTED_LEAN`) from dynamic process-isolated validation
    (`DYNAMIC_ISOLATED_PASS` / failure tiers), NEVER conflating the two.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from proofline.tcb.client import TcbMode, TcbVerdict, check_tcb_request
from proofline.tcb.core_ir import OutOfScopeReason

EvidenceTier = Literal[
    "PROOF_LEAN",
    "REFUTED_LEAN",
    "DYNAMIC_ISOLATED_PASS",
    "VALUE_DRIFT",
    "GRAD_DRIFT",
    "INPUT_MUTATED",
    "RUNTIME_FAULT",
    "TIMEOUT",
    "OUT_OF_SCOPE",
    "UNAVAILABLE",
]

_VALID_TIERS: frozenset[str] = frozenset(
    {
        "PROOF_LEAN",
        "REFUTED_LEAN",
        "DYNAMIC_ISOLATED_PASS",
        "VALUE_DRIFT",
        "GRAD_DRIFT",
        "INPUT_MUTATED",
        "RUNTIME_FAULT",
        "TIMEOUT",
        "OUT_OF_SCOPE",
        "UNAVAILABLE",
    }
)

_RESULT_SENTINEL: str = "__PROOFLINE_COMPARATOR_JSON__:"


@dataclass(frozen=True, slots=True)
class InputTensorSpec:
    """Declarative specification for a synthetic input tensor built inside the worker."""

    shape: tuple[int, ...]
    dtype: str = "float32"
    seed: int = 0
    requires_grad: bool = False


@dataclass(frozen=True, slots=True)
class ComparatorChallenge:
    """Challenge / Solution / Comparator contract executed in an isolated worker process."""

    name: str
    ref_target: str
    cand_target: str
    inputs: tuple[InputTensorSpec, ...]
    device: str = "cpu"
    stress_layouts: tuple[str, ...] = ("contiguous", "noncontig_offset", "transposed")
    check_backward: bool = True
    check_input_immutability: bool = True
    num_calls: int = 2
    atol: float = 1e-4
    rtol: float = 1e-4
    timeout_s: float = 30.0
    scope_note: str = ""
    sys_path_entries: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ComparatorReport:
    """Explicit, non-conflated adjudication report for Lean 4 TCB and/or isolated comparator."""

    verdict: EvidenceTier
    passed: bool
    scope: str
    checked_layouts: tuple[str, ...]
    checked_calls: int
    max_fwd_diff: float | None
    max_grad_diff: float | None
    input_mutated: bool
    exit_code: int | None
    error_detail: str
    elapsed_ms: float
    worker_pid: int | None
    failures: tuple[str, ...]
    lean_verdict: TcbVerdict | None = None
    out_of_scope_reasons: tuple[OutOfScopeReason, ...] = ()


def _format_dynamic_scope(challenge: ComparatorChallenge, checked_layouts: Sequence[str]) -> str:
    layouts_s = ",".join(checked_layouts) if checked_layouts else ",".join(challenge.stress_layouts)
    base = (
        f"dynamic_process_isolated(name={challenge.name}, device={challenge.device}, "
        f"layouts=[{layouts_s}], calls={challenge.num_calls}, "
        f"atol={challenge.atol:g}, rtol={challenge.rtol:g}, "
        f"backward={challenge.check_backward}, immutability={challenge.check_input_immutability})"
    )
    if challenge.scope_note:
        return f"{base}; {challenge.scope_note}"
    return base


def _extract_worker_json(stdout_text: str) -> dict[str, Any] | None:
    for line in reversed(stdout_text.splitlines()):
        if line.startswith(_RESULT_SENTINEL):
            raw = line[len(_RESULT_SENTINEL) :].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    stripped = stdout_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _tail_text(text: str, limit: int = 1200) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-limit:]


def run_isolated_comparator(challenge: ComparatorChallenge) -> ComparatorReport:
    """Run `challenge` inside a fresh OS subprocess with hard timeout and crash isolation."""
    t0 = time.perf_counter()
    scope_fallback = _format_dynamic_scope(challenge, ())

    if challenge.num_calls < 1:
        return ComparatorReport(
            verdict="RUNTIME_FAULT",
            passed=False,
            scope=scope_fallback,
            checked_layouts=(),
            checked_calls=0,
            max_fwd_diff=None,
            max_grad_diff=None,
            input_mutated=False,
            exit_code=None,
            error_detail=f"Invalid num_calls={challenge.num_calls} (must be >= 1)",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            worker_pid=None,
            failures=(f"Invalid num_calls={challenge.num_calls}",),
        )

    pkg_root = str(Path(__file__).resolve().parents[2])
    resolved_sys_paths = [str(Path(p).resolve()) for p in challenge.sys_path_entries]

    payload = {
        "name": challenge.name,
        "ref_target": challenge.ref_target,
        "cand_target": challenge.cand_target,
        "inputs": [
            {
                "shape": list(spec.shape),
                "dtype": spec.dtype,
                "seed": int(spec.seed),
                "requires_grad": bool(spec.requires_grad),
            }
            for spec in challenge.inputs
        ],
        "device": challenge.device,
        "stress_layouts": list(challenge.stress_layouts),
        "check_backward": bool(challenge.check_backward),
        "check_input_immutability": bool(challenge.check_input_immutability),
        "num_calls": int(challenge.num_calls),
        "atol": float(challenge.atol),
        "rtol": float(challenge.rtol),
        "scope_note": challenge.scope_note,
        "sys_path_entries": resolved_sys_paths,
    }
    payload_bytes = json.dumps(payload).encode("utf-8")

    cmd = [
        sys.executable,
        "-E",
        "-s",
        "-X",
        "utf8",
        "-B",
        "-m",
        "proofline.tcb._comparator_worker",
    ]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=pkg_root,
        )
    except OSError as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        detail = f"Failed to spawn isolated comparator worker: {exc}"
        return ComparatorReport(
            verdict="RUNTIME_FAULT",
            passed=False,
            scope=scope_fallback,
            checked_layouts=(),
            checked_calls=0,
            max_fwd_diff=None,
            max_grad_diff=None,
            input_mutated=False,
            exit_code=None,
            error_detail=detail,
            elapsed_ms=dt_ms,
            worker_pid=None,
            failures=(detail,),
        )

    worker_pid = proc.pid
    timeout_s = max(0.05, float(challenge.timeout_s))
    try:
        stdout_b, stderr_b = proc.communicate(input=payload_bytes, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            _, stderr_after = proc.communicate(timeout=5.0)
        except Exception:
            stderr_after = b""
        dt_ms = (time.perf_counter() - t0) * 1000.0
        err_tail = _tail_text(stderr_after.decode("utf-8", errors="replace"))
        detail = f"Comparator worker pid={worker_pid} timed out after {timeout_s:.3f}s"
        if err_tail:
            detail = f"{detail}; stderr={err_tail}"
        return ComparatorReport(
            verdict="TIMEOUT",
            passed=False,
            scope=scope_fallback,
            checked_layouts=(),
            checked_calls=0,
            max_fwd_diff=None,
            max_grad_diff=None,
            input_mutated=False,
            exit_code=proc.returncode,
            error_detail=detail,
            elapsed_ms=dt_ms,
            worker_pid=worker_pid,
            failures=(detail,),
        )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    stdout_text = stdout_b.decode("utf-8", errors="replace")
    stderr_text = stderr_b.decode("utf-8", errors="replace")
    parsed = _extract_worker_json(stdout_text)

    if parsed is None:
        err_tail = _tail_text(stderr_text)
        detail = f"Comparator worker pid={worker_pid} terminated abnormally (exit_code={proc.returncode})"
        if err_tail:
            detail = f"{detail}; stderr={err_tail}"
        return ComparatorReport(
            verdict="RUNTIME_FAULT",
            passed=False,
            scope=scope_fallback,
            checked_layouts=(),
            checked_calls=0,
            max_fwd_diff=None,
            max_grad_diff=None,
            input_mutated=False,
            exit_code=proc.returncode,
            error_detail=detail,
            elapsed_ms=dt_ms,
            worker_pid=worker_pid,
            failures=(detail,),
        )

    raw_verdict = str(parsed.get("verdict", "RUNTIME_FAULT"))
    if raw_verdict not in _VALID_TIERS:
        raw_verdict = "RUNTIME_FAULT"
    verdict: EvidenceTier = raw_verdict  # type: ignore[assignment]

    checked_layouts = tuple(str(x) for x in parsed.get("checked_layouts", ()))
    checked_calls = int(parsed.get("checked_calls", 0))
    max_fwd_diff = (
        None if parsed.get("max_fwd_diff") is None else float(parsed["max_fwd_diff"])
    )
    max_grad_diff = (
        None if parsed.get("max_grad_diff") is None else float(parsed["max_grad_diff"])
    )
    input_mutated = bool(parsed.get("input_mutated", False))
    error_detail = str(parsed.get("error_detail", ""))
    failures = tuple(str(f) for f in parsed.get("failures", ()))
    reported_pid = parsed.get("worker_pid")
    final_pid = int(reported_pid) if isinstance(reported_pid, int) else worker_pid

    # Never report DYNAMIC_ISOLATED_PASS if worker exited non-zero (fail closed).
    if verdict == "DYNAMIC_ISOLATED_PASS" and proc.returncode != 0:
        verdict = "RUNTIME_FAULT"
        extra = f"Worker exited with non-zero code {proc.returncode} after reporting pass"
        error_detail = f"{error_detail}; {extra}" if error_detail else extra
        failures = (*failures, extra)

    passed = verdict == "DYNAMIC_ISOLATED_PASS" and proc.returncode == 0
    scope_str = _format_dynamic_scope(challenge, checked_layouts)

    return ComparatorReport(
        verdict=verdict,
        passed=passed,
        scope=scope_str,
        checked_layouts=checked_layouts,
        checked_calls=checked_calls,
        max_fwd_diff=max_fwd_diff,
        max_grad_diff=max_grad_diff,
        input_mutated=input_mutated,
        exit_code=proc.returncode,
        error_detail=error_detail,
        elapsed_ms=dt_ms,
        worker_pid=final_pid,
        failures=failures,
    )


def adjudicate_equivalence(
    orig_gm: Any,
    opt_gm: Any,
    *,
    challenge: ComparatorChallenge | None = None,
    kind: str = "fx_dag",
    input_contig: Sequence[bool] | None = None,
    input_dtypes: Sequence[Any] | None = None,
    tcb_mode: TcbMode = "auto",
) -> ComparatorReport:
    """Two-tier equivalence adjudicator: Lean 4 closed-world TCB first, isolated comparator for out-of-scope.

    1. Extracts both FX graphs with `build_closed_world_rewrite_request`.
    2. If BOTH graphs lie strictly inside the closed world:
       - Runs `check_tcb_request(req, mode=tcb_mode)`.
       - `VERIFIED` -> `PROOF_LEAN` (`passed=True`).
       - `REJECTED` -> `REFUTED_LEAN` (`passed=False`).
       - `fault_fail_closed` -> `RUNTIME_FAULT` (`passed=False`).
       - `unavailable` / `disabled`: returns `UNAVAILABLE` unless `tcb_mode != "required"`
         and `challenge` is provided (in which case it runs the isolated comparator and
         explicitly marks the verdict as dynamic, never `PROOF_LEAN`).
    3. If EITHER graph is out of closed-world scope:
       - If `challenge` is provided, routes cleanly to `run_isolated_comparator(challenge)`
         with `out_of_scope_reasons` attached (reporting `DYNAMIC_ISOLATED_PASS` or exact
         dynamic failure tier, NEVER `PROOF_LEAN`).
       - If `challenge` is None, returns `OUT_OF_SCOPE` (`passed=False`) with all reasons.
    """
    from proofline.tcb.fx_frontend import build_closed_world_rewrite_request

    t0 = time.perf_counter()
    req, oos_reasons = build_closed_world_rewrite_request(
        orig_gm,
        opt_gm,
        kind=kind,
        input_contig=input_contig,
        input_dtypes=input_dtypes,
    )

    if req is None:
        if challenge is not None:
            dyn = run_isolated_comparator(challenge)
            return replace(dyn, out_of_scope_reasons=oos_reasons)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        failure_msgs = tuple(
            f"node={r.node_id if r.node_id is not None else 'root'} op={r.op}: {r.reason}"
            for r in oos_reasons
        )
        return ComparatorReport(
            verdict="OUT_OF_SCOPE",
            passed=False,
            scope=f"closed_world_out_of_scope:{kind} ({len(oos_reasons)} reason(s)); no dynamic challenge provided",
            checked_layouts=(),
            checked_calls=0,
            max_fwd_diff=None,
            max_grad_diff=None,
            input_mutated=False,
            exit_code=None,
            error_detail="; ".join(failure_msgs),
            elapsed_ms=dt_ms,
            worker_pid=None,
            failures=failure_msgs,
            lean_verdict=None,
            out_of_scope_reasons=oos_reasons,
        )

    lean_v = check_tcb_request(req, mode=tcb_mode)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if lean_v.verified and lean_v.status == "verified":
        return ComparatorReport(
            verdict="PROOF_LEAN",
            passed=True,
            scope=f"lean4_closed_world:{kind}:{lean_v.raw_response}",
            checked_layouts=(),
            checked_calls=0,
            max_fwd_diff=None,
            max_grad_diff=None,
            input_mutated=False,
            exit_code=0,
            error_detail="",
            elapsed_ms=dt_ms,
            worker_pid=None,
            failures=(),
            lean_verdict=lean_v,
            out_of_scope_reasons=(),
        )

    if lean_v.status == "rejected":
        return ComparatorReport(
            verdict="REFUTED_LEAN",
            passed=False,
            scope=f"lean4_closed_world:{kind}:refuted",
            checked_layouts=(),
            checked_calls=0,
            max_fwd_diff=None,
            max_grad_diff=None,
            input_mutated=False,
            exit_code=0,
            error_detail=lean_v.raw_response,
            elapsed_ms=dt_ms,
            worker_pid=None,
            failures=(lean_v.raw_response,),
            lean_verdict=lean_v,
            out_of_scope_reasons=(),
        )

    if lean_v.status == "fault_fail_closed":
        return ComparatorReport(
            verdict="RUNTIME_FAULT",
            passed=False,
            scope=f"lean4_closed_world:{kind}:tcb_fault",
            checked_layouts=(),
            checked_calls=0,
            max_fwd_diff=None,
            max_grad_diff=None,
            input_mutated=False,
            exit_code=None,
            error_detail=lean_v.raw_response,
            elapsed_ms=dt_ms,
            worker_pid=None,
            failures=(lean_v.raw_response,),
            lean_verdict=lean_v,
            out_of_scope_reasons=(),
        )

    # `unavailable` or `disabled`
    if tcb_mode != "required" and challenge is not None:
        dyn = run_isolated_comparator(challenge)
        return replace(dyn, lean_verdict=lean_v, out_of_scope_reasons=())

    return ComparatorReport(
        verdict="UNAVAILABLE",
        passed=False,
        scope=f"lean4_closed_world:{kind}:{lean_v.status}",
        checked_layouts=(),
        checked_calls=0,
        max_fwd_diff=None,
        max_grad_diff=None,
        input_mutated=False,
        exit_code=None,
        error_detail=lean_v.reason or lean_v.raw_response,
        elapsed_ms=dt_ms,
        worker_pid=None,
        failures=(lean_v.reason or lean_v.raw_response,),
        lean_verdict=lean_v,
        out_of_scope_reasons=(),
    )


__all__ = [
    "ComparatorChallenge",
    "ComparatorReport",
    "EvidenceTier",
    "InputTensorSpec",
    "adjudicate_equivalence",
    "run_isolated_comparator",
]
