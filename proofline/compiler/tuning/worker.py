"""Portable AutoOpt worker. Only Torch and the standard library are available here."""

import time
from copy import deepcopy
from contextlib import nullcontext
from typing import NamedTuple

import torch

from proofline.experiments.measurement.samples import (
    cpu_environment,
    cpu_operands,
    hash_u8_chunks,
)

from proofline.experiments.measurement.operands import (
    _ordinary_dispatch,
    _ordinary_tensor,
    _owner,
    _sample_inputs,
    _UnsupportedSample,
)
from .worker_protocol import (
    ERROR_METRICS,
    GENERATED,
    RELATIVE_FLOOR,
    WORKER_PROTOCOL,
    _check_window,
    timing_summary,
)


def _input_state(args):
    # The owner includes bytes outside each view. Versions additionally
    # catch write-and-restore and same-value writes invisible in the bytes.
    metadata = []
    contents = {}
    for tensor in args:
        owner = _owner(tensor)
        metadata.append(
            (
                id(owner),
                owner.untyped_storage(),
                owner.data_ptr(),
                owner.shape,
                owner.stride(),
                tensor.storage_offset(),
                tensor.shape,
                tensor.stride(),
                tensor.dtype,
                tensor._version,
                owner._version,
            )
        )
        contents[id(owner)] = owner.view(-1).view(torch.uint8)
    return metadata, contents


def _rng(device):
    states = [torch.get_rng_state()]
    if device.type == "cuda":
        states.append(torch.cuda.get_rng_state(device))
    return states


class _Call(NamedTuple):
    value: torch.Tensor
    aliases: tuple
    inputs_changed: bool
    rng_changed: bool
    elapsed_us: float | None


def _invoke(fn, args, timed, flush):
    """Time only the call. Snapshot its output before calling the other side."""
    device = args[0].device
    before, raw = _input_state(args)
    saved = [bytes_.clone() for bytes_ in raw.values()]
    rng = _rng(device)
    elapsed = None
    if not timed:
        out = fn(*args)
    elif device.type == "cuda":
        if flush is not None:
            flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn(*args)
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end) * 1000.0
    else:
        start = time.perf_counter_ns()
        out = fn(*args)
        elapsed = (time.perf_counter_ns() - start) / 1000.0

    after, raw = _input_state(args)
    changed = before != after or any(
        not torch.equal(a, b) for a, b in zip(saved, raw.values(), strict=True)
    )
    drew = any(not torch.equal(a, b) for a, b in zip(rng, _rng(device), strict=True))
    _ordinary_tensor(out)
    if out.device != device:
        raise _UnsupportedSample("Output escaped the operand device")
    aliases = [
        (out is arg, out.untyped_storage() is arg.untyped_storage()) for arg in args
    ]
    layout = (
        (out.storage_offset(), out.stride())
        if any(shared for _, shared in aliases)
        else None
    )
    return _Call(out.clone(), (aliases, layout), changed, drew, elapsed)


def _compare(ref, cand, rtol, atol, window, check):
    """Check all values. Keep at most one attaining pair per window maximum."""
    if ref.shape != cand.shape or ref.dtype != cand.dtype:
        return "Output shape or dtype mismatch", None, None
    if not ref.numel():
        return None, 0.0, 0.0
    if not (ref.is_floating_point() or ref.is_complex()):
        if torch.equal(ref, cand):
            return None, 0.0, 0.0
        return "Exact output mismatch", None, None
    dtype = torch.complex128 if ref.is_complex() else torch.float64
    expected = ref.to(dtype)
    error = (cand.to(dtype) - expected).abs()
    scale = expected.abs()
    relative = error / scale.clamp_min(RELATIVE_FLOOR)
    allowed = atol + rtol * scale
    if not all(
        torch.isfinite(x).all().item() for x in (error, scale, relative, allowed)
    ):
        return "Nonfinite output, error or tolerance", None, None
    if not (error <= allowed).all().item():
        return "Output outside tolerance", error.max().item(), relative.max().item()

    # Zero allowance implies zero error here. The three maxima need not be
    # attained at the same output coordinate or on the same invocation.
    normalized = torch.where(allowed > 0, error / allowed, 0.0)
    metrics = (error, relative, normalized)
    for name, metric in zip(ERROR_METRICS, metrics, strict=True):
        value = metric.max().item()
        if check == 1 or value > window[name]:
            window[name] = value
            if "witnesses" in window:
                index = metric.argmax().item()
                window["witnesses"][name] = {
                    "check": check,
                    "index": index,
                    "reference": ref.reshape(-1)[index].item(),
                    "candidate": cand.reshape(-1)[index].item(),
                }
    return None, window["max_abs_diff"], window["max_rel_diff"]


def _failure(reason, checks=0, absolute=None, relative=None):
    return {
        "failure": reason,
        "parity_passed": False,
        "parity_checks": checks,
        "measured_us": None,
        "max_abs_diff": absolute,
        "max_rel_diff": relative,
    }


def _paired(sides, warmup, iters, l2_flush_mb, rtol, atol, keep_witnesses):
    device = sides[0][1][0].device
    flush = None
    if device.type == "cuda" and l2_flush_mb:
        flush = torch.empty(l2_flush_mb * 1024**2, dtype=torch.uint8, device=device)
    window = dict.fromkeys(ERROR_METRICS, 0.0)
    if keep_witnesses:
        # Only for the generated real-valued, synthetic contraction operands.
        window["witnesses"] = {}
    times = ([], [])
    expected = None
    for index in range(1 + warmup + iters):
        timed = index > warmup
        order = (1, 0) if timed and (index - warmup) % 2 == 0 else (0, 1)
        pair = {}
        for side in order:
            pair[side] = _invoke(*sides[side], timed, flush)
        ref, cand = pair[0], pair[1]
        error, absolute, relative = _compare(
            ref.value, cand.value, rtol, atol, window, index + 1
        )
        if ref.inputs_changed or cand.inputs_changed:
            error = "Read-only inputs changed"
        elif ref.rng_changed or cand.rng_changed:
            error = "Random state changed"
        elif ref.aliases != cand.aliases:
            error = "Output/input alias mismatch"
        elif expected is not None and (
            ref.aliases != expected.aliases
            or not torch.equal(expected.value, ref.value)
        ):
            error = "Reference changed between calls"
        if error:
            return _failure(error, index + 1, absolute, relative)
        if expected is None:
            expected = ref
        if timed:
            times[0].append(ref.elapsed_us)
            times[1].append(cand.elapsed_us)

    if min(map(min, times)) <= 0:
        return _failure("Non-positive sample time", index + 1)
    return {
        **timing_summary(*times),
        "parity_passed": True,
        "max_abs_diff": window["max_abs_diff"],
        "max_rel_diff": window["max_rel_diff"],
        "window": {
            **window,
            "checks": index + 1,
            "reference_us": times[0],
            "candidate_us": times[1],
        },
    }


@torch.inference_mode(False)
@torch.no_grad()
def _benchmark_candidate(
    ref_fn,
    cand_fn,
    inputs,
    *,
    warmup,
    iters,
    l2_flush_mb,
    rtol,
    atol,
    trial_key,
    keep_witnesses=False,
):
    """Compare pure trusted functions on two private operand samples."""
    _check_window(warmup, iters, l2_flush_mb, rtol, atol)
    try:
        sides = ((ref_fn, _sample_inputs(inputs)), (cand_fn, _sample_inputs(inputs)))
        device = sides[0][1][0].device
        cuda = device.type == "cuda"
        with (
            torch.cuda.device(device) if cuda else nullcontext(),
            torch.autocast(device.type, enabled=False),
            torch.random.fork_rng(devices=[device.index] if cuda else []),
        ):
            result = _paired(
                sides, warmup, iters, l2_flush_mb, rtol, atol, keep_witnesses
            )
    except _UnsupportedSample as exc:
        result = _failure(str(exc))
    if trial_key is not None:
        result["trial_key"] = trial_key
    return result


@torch.inference_mode(False)
@torch.no_grad()
def _benchmark_trial(programs, trial_key, *, seed, warmup, iters):
    """Execute the emitted function, not an argument supplied by the caller."""
    cid = trial_key.get("candidate_id") if isinstance(trial_key, dict) else None
    if cid not in programs:
        raise ValueError("No generated trial for this candidate on this worker")
    binding, entry = programs[cid]
    if binding["trial_key"] != trial_key:
        raise ValueError("Trial key does not match this harness")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected a nonnegative int64 seed")
    _check_window(warmup, iters, 0, **binding["tolerances"])
    _ordinary_dispatch()
    with torch.autocast("cpu", enabled=False):
        dtype = getattr(torch, binding["dtype"].removeprefix("torch."))
        args = cpu_operands(binding["shapes"], dtype, seed)
        context = {
            "environment": cpu_environment(),
            "seed": seed,
            "inputs_sha256": [
                hash_u8_chunks(x.view(-1).view(torch.uint8)) for x in args
            ],
            "warmup": warmup,
            "iters": iters,
        }

        def reference(*operands):
            return torch.einsum(binding["equation"], *operands)

        result = _benchmark_candidate(
            reference,
            entry,
            args,
            warmup=warmup,
            iters=iters,
            l2_flush_mb=0,
            trial_key=trial_key,
            keep_witnesses=True,
            **binding["tolerances"],
        )
    result["execution"] = {
        "kind": GENERATED,
        "protocol": WORKER_PROTOCOL,
        "binding": deepcopy(binding),
        "context": context,
        "window": result.pop("window", None),
    }
    return result
