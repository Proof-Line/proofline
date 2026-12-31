"""Portable AutoOpt worker. Only Torch and the standard library are available here."""

import math
import random
import statistics
import time

import torch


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
    return [round(meds[int(0.025 * n_boot)], 4), round(meds[int(0.975 * n_boot)], 4)]


def _clone_value(v, _storages=None):
    if _storages is None:
        _storages = {}
    if torch.is_tensor(v):
        base = v.detach()
        if (
            base.layout == torch.strided
            and not base.is_conj()
            and not base.is_neg()
            and all(s >= 0 for s in base.stride())
        ):
            src_st = base.untyped_storage()
            key = (src_st._cdata, base.device)
            if key not in _storages:
                nbytes = src_st.nbytes()
                raw = torch.empty(nbytes, dtype=torch.uint8, device=base.device)
                if nbytes > 0:
                    raw.copy_(
                        torch.empty(0, dtype=torch.uint8, device=base.device).set_(
                            src_st, 0, (nbytes,), (1,)
                        )
                    )
                _storages[key] = raw.untyped_storage()
            cloned = torch.empty(0, dtype=base.dtype, device=base.device)
            cloned.set_(
                _storages[key],
                base.storage_offset(),
                tuple(base.shape),
                tuple(base.stride()),
            )
            return cloned
        return base.clone()
    if isinstance(v, list):
        return [_clone_value(item, _storages) for item in v]
    if isinstance(v, tuple):
        return tuple(_clone_value(item, _storages) for item in v)
    if isinstance(v, dict):
        return {k: _clone_value(val, _storages) for k, val in v.items()}
    return v


def _values_match(a, b, rtol, atol):
    if torch.is_tensor(a) and torch.is_tensor(b):
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            return False
        if a.is_complex():
            return bool(
                torch.allclose(
                    a.to(torch.complex64),
                    b.to(torch.complex64),
                    rtol=rtol,
                    atol=atol,
                    equal_nan=True,
                )
            )
        if a.is_floating_point():
            return bool(
                torch.allclose(
                    a.float(), b.float(), rtol=rtol, atol=atol, equal_nan=True
                )
            )
        return bool(torch.equal(a, b))
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            _values_match(x, y, rtol, atol) for x, y in zip(a, b)
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            _values_match(a[k], b[k], rtol, atol) for k in a
        )
    return a == b


def _benchmark_candidate(
    ref_fn, cand_fn, inputs, *, warmup, iters, l2_flush_mb, rtol, atol, trial_key
):
    """Run FP32 parity check + L2-flushed interleaved timing for one candidate."""
    base_inputs = tuple(inputs)
    use_cuda = torch.cuda.is_available() and any(
        torch.is_tensor(x) and x.is_cuda for x in base_inputs
    )
    cuda_dev = next(
        (x.device for x in base_inputs if torch.is_tensor(x) and x.is_cuda), None
    )
    ref_inputs = _clone_value(base_inputs)
    cand_inputs = _clone_value(base_inputs)
    with torch.no_grad():
        y_ref = ref_fn(*ref_inputs)
        y_cand = cand_fn(*cand_inputs)
    inputs_ok = _values_match(ref_inputs, cand_inputs, rtol, atol)
    if (
        torch.is_tensor(y_ref)
        and torch.is_tensor(y_cand)
        and tuple(y_ref.shape) == tuple(y_cand.shape)
    ):
        diff = (y_ref.float() - y_cand.float()).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        max_rel = (
            float((diff / y_ref.float().abs().clamp(min=1e-8)).max().item())
            if diff.numel() > 0
            else 0.0
        )
        parity_ok = bool(
            inputs_ok
            and torch.isfinite(y_cand).all().item()
            and torch.allclose(y_ref.float(), y_cand.float(), rtol=rtol, atol=atol)
        )
    else:
        max_abs, max_rel, parity_ok = float("inf"), float("inf"), False
    flush_buf = (
        torch.empty(
            int(l2_flush_mb * 1024 * 1024 // 4), dtype=torch.int32, device=cuda_dev
        )
        if (use_cuda and cuda_dev is not None and l2_flush_mb > 0)
        else None
    )
    for _ in range(warmup):
        ref_fn(*_clone_value(base_inputs))
        cand_fn(*_clone_value(base_inputs))
    if use_cuda:
        torch.cuda.synchronize()
    ref_us, cand_us = [], []
    for i in range(iters):
        order = ("ref", "cand") if (i % 2 == 0) else ("cand", "ref")
        for tag in order:
            call_inputs = _clone_value(base_inputs)
            if flush_buf is not None:
                flush_buf.zero_()
            if use_cuda:
                ev0, ev1 = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                ev0.record()
                (ref_fn if tag == "ref" else cand_fn)(*call_inputs)
                ev1.record()
                torch.cuda.synchronize()
                dt_us = float(ev0.elapsed_time(ev1)) * 1000.0
            else:
                t0 = time.perf_counter()
                (ref_fn if tag == "ref" else cand_fn)(*call_inputs)
                dt_us = (time.perf_counter() - t0) * 1e6
            (ref_us if tag == "ref" else cand_us).append(dt_us)
    med_ref = float(statistics.median(ref_us))
    med_cand = float(statistics.median(cand_us))
    return {
        **({"trial_key": trial_key} if trial_key is not None else {}),
        "ref_median_us": round(med_ref, 4),
        "measured_us": round(med_cand, 4),
        "measured_ci95_us": _bootstrap_ci95(cand_us),
        "speedup_vs_ref_x": round(med_ref / max(med_cand, 1e-9), 4),
        "parity_passed": parity_ok,
        "max_abs_diff": None if not math.isfinite(max_abs) else float(f"{max_abs:.4e}"),
        "max_rel_diff": None if not math.isfinite(max_rel) else float(f"{max_rel:.4e}"),
    }
