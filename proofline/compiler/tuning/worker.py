"""Pure-operator worker. The exporter inlines its tensor snapshot helpers."""

import copy
import math
import random
import statistics
import time
import types
from contextlib import nullcontext

import torch

from proofline._tensor_snapshot import (
    _copy_callable,
    _copy_operands,
    _ModuleState,
    _tensor_attributes,
    _tensor_or_base_has_grad,
)


def _bootstrap_ci95(samples):
    rng = random.Random(0)
    n = len(samples)
    medians = sorted(statistics.median(rng.choices(samples, k=n)) for _ in range(400))
    return [medians[10], medians[390]]


def _stamp(tensor):
    return (
        tensor._version,
        tensor.data_ptr(),
        tensor.shape,
        tensor.stride(),
        tensor.storage_offset(),
        tensor.dtype,
        tensor.device,
        tensor.requires_grad,
        _tensor_or_base_has_grad(tensor),
        _tensor_attributes(tensor),
        tensor.is_conj(),
        tensor.is_neg(),
    )


def _snapshot(tensors):
    return [(x, _stamp(x), x.detach().clone()) for x in tensors]


def _unchanged(before):
    return all(
        stamp == _stamp(x) and torch.equal(value, x)
        for x, stamp, value in before
    )


def _owner(fn):
    # A standalone Python function is trusted code. Other callables can
    # own mutable state, including partials and tensor-bound built-ins.
    if isinstance(fn, types.FunctionType):
        return None
    if isinstance(fn, types.MethodType) and isinstance(fn.__self__, torch.nn.Module):
        return fn.__self__
    return fn


def _copy_operator(fn):
    owner = _owner(fn)
    if owner is None:
        return copy.deepcopy(fn)
    snapshot = _copy_callable(owner)
    if owner is fn:
        return snapshot
    method = copy.deepcopy(fn, {id(owner): snapshot})
    if _owner(method) is not snapshot:
        raise ValueError("Cannot isolate bound method")
    return method


def _call(fn, inputs, device, timed, flush):
    # Copy all operands together: repeated arguments and views must still alias.
    args = _copy_operands(inputs)
    module = _owner(fn)
    operands = tuple(x for x in args if torch.is_tensor(x))
    if not operands or any(x.device != device for x in operands):
        raise ValueError("expected tensor inputs on one device")
    if any(
        not torch.is_tensor(x) and type(x) not in (int, float, bool, str, type(None))
        for x in args
    ):
        raise TypeError("only flat tensor and immutable scalar arguments are supported")
    state = _ModuleState(module) if module is not None else None
    if state is not None:
        state.check_inputs(inputs)
    tensors = tuple(t for _, t in state.tensors.values()) if state is not None else ()
    before = _snapshot(operands + tensors)
    # The outer fork restores the caller, but a draw inside this call would
    # still perturb the next operator and would not be a pure replacement.
    py_rng, cpu_rng = random.getstate(), torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    if flush is not None:
        flush.zero_()
    if timed and device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn(*args)
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end) * 1000.0
    else:
        t0 = time.perf_counter_ns()
        out = fn(*args)
        elapsed = (time.perf_counter_ns() - t0) / 1000.0
    if (
        random.getstate() != py_rng
        or not torch.equal(cpu_rng, torch.get_rng_state())
        or (gpu_rng is not None and not torch.equal(gpu_rng, torch.cuda.get_rng_state(device)))
    ):
        raise ValueError("operator mutated default RNG state")
    if (
        not torch.is_tensor(out)
        or out.device != device
        or not torch.isfinite(out).all().item()
    ):
        raise ValueError("expected a finite tensor result on the input device")
    # Freeze even a view of a reusable output buffer before the other call.
    clean = _unchanged(before) and (state is None or state.changed() is None)
    return out.detach().clone(), elapsed, clean


def _compare(expected, actual, rtol, atol, result):
    if (
        expected.shape != actual.shape
        or expected.dtype != actual.dtype
        or expected.device != actual.device
    ):
        raise ValueError("output metadata mismatch")
    if not expected.is_floating_point() and not expected.is_complex():
        if not torch.equal(expected, actual):
            raise ValueError("non-floating result mismatch")
        return
    precision = torch.complex128 if expected.is_complex() else torch.float64
    ref, got = expected.to(precision), actual.to(precision)
    diff = (ref - got).abs()
    if not diff.numel():
        return
    magnitude = ref.abs()
    tolerance = atol + rtol * magnitude
    result["max_abs_diff"] = max(result["max_abs_diff"], diff.max().item())
    result["max_rel_diff"] = max(
        result["max_rel_diff"], (diff / magnitude.clamp(min=1e-8)).max().item()
    )
    if (
        not torch.isfinite(diff).all().item()
        or not torch.isfinite(tolerance).all().item()
        or (diff > tolerance).any().item()
    ):
        raise ValueError("output mismatch")
    # Normalize before reducing: the largest absolute and relative errors
    # need not come from the same element or even the same invocation.
    normalized = diff / torch.where(diff == 0, 1.0, tolerance)
    result["max_norm_violation"] = max(
        result["max_norm_violation"], normalized.max().item()
    )


def _measure(
    ref_fn,
    cand_fn,
    inputs,
    warmup,
    iters,
    l2_flush_mb,
    rtol,
    atol,
    cases,
    input_factory,
):
    if (
        type(warmup) is not int
        or not 0 <= warmup <= 500
        or type(iters) is not int
        or not 3 <= iters <= 5000
        or type(l2_flush_mb) is not int
        or not 0 <= l2_flush_mb <= 512
        or not all(
            type(v) in (int, float) and math.isfinite(v) and v >= 0
            for v in (rtol, atol)
        )
    ):
        raise ValueError("invalid timing or tolerance parameters")
    result = dict(
        parity_passed=False,
        parity_status="FAILED",
        speedup_valid=False,
        measured_us=None,
        max_abs_diff=0.0,
        max_rel_diff=0.0,
        max_norm_violation=0.0,
        parity_checks=0,
        rtol=rtol,
        atol=atol,
    )
    rng = random.getstate()
    try:
        inputs = tuple(inputs)
        sample = next(x for x in inputs if torch.is_tensor(x))
        device = sample.device
        if device.type not in ("cpu", "cuda"):
            raise ValueError("timing requires a CPU or CUDA device")
        cuda = device.type == "cuda"
        result.update(
            measurement_device=str(device),
            measurement_dtype=str(sample.dtype),
            measurement_device_name=torch.cuda.get_device_name(device)
            if cuda
            else "cpu",
        )
        with (
            torch.no_grad(),
            torch.random.fork_rng(devices=[device.index] if cuda else []),
            torch.cuda.device(device) if cuda else nullcontext(),
        ):
            originals = tuple(
                _ModuleState(owner) for fn in (ref_fn, cand_fn)
                if (owner := _owner(fn)) is not None
            )
            functions = (_copy_operator(ref_fn), _copy_operator(cand_fn))
            flush = (
                torch.empty(l2_flush_mb * 262144, dtype=torch.int32, device=device)
                if cuda and l2_flush_mb
                else None
            )

            def pair(args, expected=None, timed=False, reverse=False):
                for original in originals:
                    original.check_inputs(args)
                values = [None, None]
                for idx in (1, 0) if reverse else (0, 1):
                    values[idx] = _call(
                        functions[idx], args, device, timed, flush if timed else None
                    )
                (ref, ref_us, ref_clean), (got, cand_us, cand_clean) = values
                if expected is not None and (
                    ref.dtype != expected.dtype or not torch.equal(ref, expected)
                ):
                    raise ValueError("reference changed on repeated invocation")
                _compare(ref, got, rtol, atol, result)
                if not ref_clean or not cand_clean:
                    raise ValueError("input or module state mutation")
                result["parity_checks"] += 1
                return ref, ref_us, cand_us

            expected = None
            for seed in (0, 1):
                random.seed(seed)
                torch.random.default_generator.manual_seed(seed)
                if cuda:
                    torch.cuda.manual_seed(seed)
                expected, _, _ = pair(inputs, expected)
                if input_factory is not None:
                    pair(tuple(input_factory(seed)))
            for args in cases:
                pair(tuple(args))
            for _ in range(warmup):
                pair(inputs, expected)
            refs, samples = [], []
            for i in range(iters):
                _, ref_us, cand_us = pair(
                    inputs, expected, timed=True, reverse=i % 2 == 1
                )
                if not all(math.isfinite(t) and t > 0 for t in (ref_us, cand_us)):
                    raise ValueError("invalid timer reading")
                refs.append(ref_us)
                samples.append(cand_us)
            ref_us, measured = statistics.median(refs), statistics.median(samples)
            result.update(
                parity_passed=True,
                parity_status="PASSED",
                speedup_valid=True,
                ref_median_us=ref_us,
                measured_us=measured,
                measured_ci95_us=_bootstrap_ci95(samples),
                speedup_vs_ref_x=ref_us / measured,
            )
    except Exception as exc:
        result["failure"] = f"{type(exc).__name__}: {exc}"
        result["max_norm_violation"] = None
        for key in ("max_abs_diff", "max_rel_diff"):
            if not math.isfinite(result[key]):
                result[key] = None
    finally:
        random.setstate(rng)
    return result
