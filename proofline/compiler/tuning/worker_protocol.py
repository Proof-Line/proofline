"""Facts shared by a standalone worker and the coordinator replaying its report."""

import math
import random
import statistics

WORKER_PROTOCOL = 2
GENERATED = "generated_cpu_einsum"
ERROR_METRICS = ("max_abs_diff", "max_rel_diff", "max_norm_violation")
RELATIVE_FLOOR = 1e-12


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


def timing_summary(reference_us, candidate_us):
    """The coordinator derives the same median, interval and ratio from raw pairs."""
    med_ref = statistics.median(reference_us)
    med_cand = statistics.median(candidate_us)
    return {
        "ref_median_us": med_ref,
        "measured_us": med_cand,
        "measured_ci95_us": _bootstrap_ci95(candidate_us),
        "speedup_vs_ref_x": med_ref / med_cand,
    }
