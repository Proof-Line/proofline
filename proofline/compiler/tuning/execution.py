"""Bind issued implementations and replay portable reports, without executing submissions."""

from __future__ import annotations

import ast
import hashlib
import math
import re
import struct
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from proofline._revision import json_digest, revision
from proofline._utils import strict_float, strict_int
from proofline.compiler.forge.einsum import BASELINE_ENTRY, TREE_ENTRY
from proofline.compiler.tuning.worker_protocol import (
    ERROR_METRICS,
    GENERATED,
    RELATIVE_FLOOR,
    WORKER_PROTOCOL,
    _check_window,
    timing_summary,
)
from proofline.discovery.contractions import _parse_einsum_equation
from proofline.experiments.measurement.contracts import benchmark_dtype_name

Record = dict[str, Any]


def program_binding(
    state: Record, candidate: Mapping[str, Any], key: dict[str, str]
) -> Record | None:
    """The admitted execution ABI is narrower than the analytical portfolio."""
    spec = state["spec"]
    if (
        state.get("worker_protocol") != WORKER_PROTOCOL
        or str(spec.get("mode")).strip().lower() != "einsum"
        or state.get("gpu_dict", {}).get("vendor") != "cpu"
        or candidate.get("backend") != "pytorch_eager"
        or not candidate.get("code")
        or not state.get("parity_contract")
    ):
        return None
    entry = candidate["config"].get("entry_point")
    if entry not in (BASELINE_ENTRY, TREE_ENTRY):
        return None
    try:
        dtype, _ = benchmark_dtype_name(state["dtype"])
    except ValueError:
        return None
    equation = spec["equation"].replace(" ", "")
    operands, output, _ = _parse_einsum_equation(equation)
    sizes = spec["dim_sizes"]
    return {
        "trial_key": key,
        "entry_point": entry,
        "source_sha256": hashlib.sha256(candidate["code"].encode()).hexdigest(),
        "equation": equation,
        "shapes": [[sizes[i] for i in word] for word in operands],
        "output_shape": [sizes[i] for i in output],
        "dtype": dtype,
        "tolerances": state["parity_contract"],
    }


def issue_programs(state: Record, bindings: Mapping[str, Record]) -> str:
    """Called only at creation with engine output, never for a loaded session or worker row."""
    harness = state["bench_harness_code"]
    if not bindings:
        return harness
    modules = {state["candidates"][cid]["code"] for cid in bindings}
    if len(modules) != 1:
        raise ValueError("Expected both contraction entries in one generated module")
    # Embed the actual module and resolve its named functions at import time.
    # No exec of candidate strings, caller functions or paths from a trial.
    lines = [harness, modules.pop()]
    for cid, binding in bindings.items():
        lines.append(f"_PROGRAMS[{cid!r}] = ({binding!r}, {binding['entry_point']})")
    code = "\n\n".join(lines) + "\n"
    ast.parse(code)
    return code


def worker_revision(source: str, bindings: Mapping[str, Record]) -> str:
    """Bind the exported file and all entries (including unmeasured ones).

    Recompute from the saved source and current catalog, never by executing
    the file or silently regenerating it with a different compiler.
    """
    return revision("autoopt-worker", (source, bindings))


def _record(value: Any, *keys: str) -> Record:
    if not isinstance(value, dict) or value.keys() != set(keys):
        raise ValueError(f"Expected worker fields: {', '.join(keys)}")
    return value


def _check_context(value: Any, expected: Record) -> Record:
    context = _record(value, "environment", "seed", "inputs_sha256", "warmup", "iters")
    strict_int(context["seed"], "seed", min_val=0, max_val=2**63 - 1)
    _check_window(context["warmup"], context["iters"], 0, **expected["tolerances"])
    hashes = context["inputs_sha256"]
    if (
        not isinstance(hashes, list)
        or len(hashes) != len(expected["shapes"])
        or any(
            not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h)
            for h in hashes
        )
    ):
        raise ValueError("Expected one digest per prepared operand")
    labels = ("platform", "cpu_capability", "matmul_precision", "torch", "python")
    modes = ("autocast", "grad", "inference_mode")
    env = _record(context["environment"], "device", "threads", *labels, *modes)
    strict_int(env["threads"], "threads", min_val=1)
    if (
        env["device"] != "cpu"
        or any(env[name] is not False for name in modes)
        or any(not isinstance(env[name], str) or not env[name] for name in labels)
    ):
        raise ValueError("Invalid CPU worker environment")
    return context


def _scalar(raw: Any, dtype: str) -> float:
    """Check that the worker could have read this value from its output dtype."""
    value = strict_float(raw, "witness value")
    if dtype == "torch.float64":
        return value
    fmt = ">e" if dtype == "torch.float16" else ">f"
    try:
        encoded = struct.pack(fmt, value)
    except OverflowError as exc:
        raise ValueError("Out-of-range worker witness") from exc
    # BF16 has the exponent of FP32 and its leading seven fraction bits.
    if dtype == "torch.bfloat16" and encoded[-2:] != b"\0\0":
        raise ValueError("Worker witness is not representable in BF16")
    if struct.unpack(fmt, encoded)[0] != value:
        raise ValueError("Worker witness is not representable in the issued dtype")
    return value


def _check_witnesses(window: Record, binding: Record) -> None:
    """Check attainment and cross-bounds, not just three unrelated summaries."""
    witnesses = _record(window["witnesses"], *ERROR_METRICS)
    limits = binding["tolerances"]
    last = math.prod(binding["output_shape"]) - 1
    reference: dict[int, float] = {}
    results: dict[tuple[int, int], float] = {}
    for name, raw in witnesses.items():
        pair = _record(raw, "check", "index", "reference", "candidate")
        check = strict_int(pair["check"], "check", min_val=1, max_val=window["checks"])
        index = strict_int(pair["index"], "index", min_val=0, max_val=last)
        ref = _scalar(pair["reference"], binding["dtype"])
        cand = _scalar(pair["candidate"], binding["dtype"])
        if (
            reference.setdefault(index, ref) != ref
            or results.setdefault((check, index), cand) != cand
        ):
            raise ValueError("Worker witnesses disagree on the same output")
        error = abs(cand - ref)
        allowed = limits["atol"] + limits["rtol"] * abs(ref)
        if not math.isfinite(allowed) or error > allowed:
            raise ValueError("Worker witness exceeds the pinned tolerance")
        metrics = {
            "max_abs_diff": error,
            "max_rel_diff": error / max(RELATIVE_FLOOR, abs(ref)),
            "max_norm_violation": error / allowed if allowed else 0.0,
        }
        for metric, value in metrics.items():
            if (metric == name or value > window[metric]) and not math.isclose(
                value, window[metric], rel_tol=1e-15
            ):
                raise ValueError(f"Worker witness conflicts with {metric}")


def _check_window_report(
    row: Mapping[str, Any], value: Any, context: Record, binding: Record
) -> None:
    window = _record(
        value,
        "checks",
        "reference_us",
        "candidate_us",
        "witnesses",
        *ERROR_METRICS,
    )
    strict_float(
        window["max_norm_violation"], "max_norm_violation", min_val=0, max_val=1
    )
    iters = context["iters"]
    if strict_int(window["checks"], "checks") != 1 + context["warmup"] + iters:
        raise ValueError("Incomplete parity window")
    for name in ("reference_us", "candidate_us"):
        times = window[name]
        if not isinstance(times, list) or len(times) != iters:
            raise ValueError("Incomplete timing window")
        for t in times:
            strict_float(t, name, min_val=0, exclusive_min=True)
    errors = {
        name: strict_float(window[name], name, min_val=0)
        for name in ("max_abs_diff", "max_rel_diff")
    }
    _check_witnesses(window, binding)
    summary = timing_summary(window["reference_us"], window["candidate_us"])
    summary.update(errors)
    if json_digest(summary) != json_digest({k: row.get(k) for k in summary}):
        raise ValueError("Worker summary conflicts with the checked window")


def read_execution(row: Mapping[str, Any], expected: Record | None) -> Record | None:
    """A remote record is still a claim. Replay its binding and arithmetic, not its code."""
    if "execution" not in row:
        if expected is not None or "speedup_vs_ref_x" in row or "max_rel_diff" in row:
            raise ValueError(
                "Missing execution record; regenerate the worker. "
                "Manual and issued measurement domains are separate"
            )
        return None
    report = row["execution"]
    if not isinstance(report, dict) or report.get("kind") != GENERATED:
        raise ValueError("External callable samples cannot measure issued candidates")
    if expected is None or row.get("parity_passed") is not True:
        raise ValueError("Expected a completed generated trial for this target")
    if any(name in row for name in ("instance_us", "heldout_us", "ci_half_width_us")):
        raise ValueError("A generated trial covers just its one measured operand set")
    _record(report, "kind", "protocol", "binding", "context", "window")
    if strict_int(report["protocol"], "protocol") != WORKER_PROTOCOL or json_digest(
        report["binding"]
    ) != json_digest(expected):
        raise ValueError("Worker report does not match the issued program")
    context = _check_context(report["context"], expected)
    _check_window_report(row, report["window"], context, expected)
    return deepcopy(report)


def bind_measurement_domain(state: Record, execution: Record | None) -> None:
    """Only pool reports for the same worker environment, inputs and window."""
    domain = (
        {"kind": "reported"}
        if execution is None
        else {"kind": execution["kind"], "context": execution["context"]}
    )
    if domain != state.setdefault("measurement_domain", domain):
        raise ValueError("Cannot mix measurement domains in one session")
