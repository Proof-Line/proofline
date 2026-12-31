"""Portable AutoOpt worker. Only Torch and the standard library are available here."""

import math
import random
import statistics
import time
from contextlib import nullcontext
from typing import NamedTuple

import torch

from .worker_inputs import _ordinary_tensor, _owner, _sample_inputs, _UnsupportedSample


def _bootstrap_ci95(samples, seed=0, n_boot=400):
    if len(samples) < 2:
        m = float(samples[0]) if samples else 0.0
        return [m, m]
    rng = random.Random(seed)
    n = len(samples)
    meds = sorted(
        statistics.median(samples[rng.randrange(n)] for _ in range(n))
        for _ in range(n_boot)
    )
    return [meds[int(0.025 * n_boot)], meds[int(0.975 * n_boot)]]


def _check_window(warmup, iters, l2_flush_mb, rtol, atol):
    for value, low, high in ((warmup, 0, 500), (iters, 1, 5000), (l2_flush_mb, 0, 512)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError("Invalid warmup, iteration count or flush size")
    for value in (rtol, atol):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Expected finite nonnegative tolerances")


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


def _compare(ref, cand, rtol, atol):
    """A single finite tensor. Use the reference magnitude, not the candidate's."""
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
    relative = error / scale.clamp_min(1e-12)
    if not all(torch.isfinite(x).all().item() for x in (error, scale, relative)):
        return "Nonfinite output or error", None, None
    passed = bool((error <= atol + rtol * scale).all().item())
    return (
        None if passed else "Output outside tolerance",
        error.max().item(),
        relative.max().item(),
    )


def _failure(reason, checks=0, absolute=None, relative=None):
    return {
        "failure": reason,
        "parity_passed": False,
        "parity_checks": checks,
        "measured_us": None,
        "max_abs_diff": absolute,
        "max_rel_diff": relative,
    }


def _paired(sides, warmup, iters, l2_flush_mb, rtol, atol):
    device = sides[0][1][0].device
    flush = None
    if device.type == "cuda" and l2_flush_mb:
        flush = torch.empty(l2_flush_mb * 1024**2, dtype=torch.uint8, device=device)
    maxima = (0.0, 0.0)
    times = ([], [])
    expected = None
    for index in range(1 + warmup + iters):
        timed = index > warmup
        order = (1, 0) if timed and (index - warmup) % 2 == 0 else (0, 1)
        pair = {}
        for side in order:
            pair[side] = _invoke(*sides[side], timed, flush)
        ref, cand = pair[0], pair[1]
        error, absolute, relative = _compare(ref.value, cand.value, rtol, atol)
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
        maxima = max(maxima[0], absolute), max(maxima[1], relative)
        if timed:
            times[0].append(ref.elapsed_us)
            times[1].append(cand.elapsed_us)

    med_ref, med_cand = map(statistics.median, times)
    if min(med_ref, med_cand) <= 0:
        return _failure("Non-positive median time", index + 1)
    return {
        "ref_median_us": med_ref,
        "measured_us": med_cand,
        "measured_ci95_us": _bootstrap_ci95(times[1]),
        "speedup_vs_ref_x": med_ref / med_cand,
        "parity_passed": True,
        "max_abs_diff": maxima[0],
        "max_rel_diff": maxima[1],
    }


@torch.inference_mode(False)
@torch.no_grad()
def _benchmark_candidate(
    ref_fn, cand_fn, inputs, *, warmup, iters, l2_flush_mb, rtol, atol, trial_key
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
            result = _paired(sides, warmup, iters, l2_flush_mb, rtol, atol)
    except _UnsupportedSample as exc:
        result = _failure(str(exc))
    if trial_key is not None:
        result["trial_key"] = trial_key
    return result
