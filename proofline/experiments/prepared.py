"""A checked CPU timing window for pure Torch entries on fresh prepared operands."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from time import perf_counter_ns
from types import ModuleType
from typing import Any

import torch

from proofline._revision import revision
from proofline._utils import strict_int
from proofline.experiments.measurement.operands import (
    ReadOnlyInputs,
    _ordinary_dispatch,
    output_aliases,
)
from proofline.experiments.measurement.parity import _compare_output_trees
from proofline.experiments.measurement.samples import cpu_environment, cpu_operands
from proofline.experiments.measurement.snapshots import _tensor_content_sha256
from proofline.experiments.measurement.statistics import _summarize_samples
from proofline.experiments.measurement.workload import _parse_bench_dtype_strict
from proofline.optimization.candidate import FrozenFacts, OptimizationCandidate


@dataclass(frozen=True, slots=True)
class CpuTrial:
    """One fresh sample, one preflight call and an optional timing window."""

    seed: int
    warmup: int = 0
    iters: int = 0

    def __post_init__(self) -> None:
        strict_int(
            self.seed, "seed", min_val=0, max_val=2**63 - 1, allow_integral=False
        )
        strict_int(self.warmup, "warmup", min_val=0, allow_integral=False)
        strict_int(self.iters, "iters", min_val=0, allow_integral=False)


def _tensor(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "strides": list(tensor.stride()),
        "sha256": _tensor_content_sha256(tensor),
    }


@contextmanager
def _cpu_scope() -> Iterator[None]:
    """Machine probes and trials must see the same Torch execution modes."""
    with (
        torch.inference_mode(False),
        torch.no_grad(),
        torch.autocast("cpu", enabled=False),
        torch.random.fork_rng(devices=[]),
    ):
        yield


def probe_cpu(gemm_n: int) -> FrozenFacts:
    """Use the hardware calibrator, never the study target or a guessed CPU ISA."""
    from proofline.hardware.measure_machine import measure

    with _cpu_scope():
        environment = cpu_environment()
        rates = measure("cpu", n=gemm_n)
        if environment != cpu_environment() or rates["backend"] != "cpu":
            raise RuntimeError("CPU calibration environment changed")
    facts = {"environment": environment, "gemm_n": gemm_n, "rates": rates}
    return FrozenFacts({"profile_id": revision("cpu-profile", facts), **facts})


def require_cpu_environment(profile: FrozenFacts) -> None:
    """Do not queue historical measurements as experiments in a changed runtime."""
    with _cpu_scope():
        if cpu_environment() != profile.to_dict()["environment"]:
            raise ValueError("CPU environment differs from the profiled context")


@dataclass(frozen=True, slots=True)
class Reference:
    """An independent computation and its shared comparison context."""

    method: str
    scope: dict[str, Any]
    evaluate: Callable[..., torch.Tensor]


def run_prepared(
    module: ModuleType,
    candidate: OptimizationCandidate,
    trial: CpuTrial,
    reference: Reference,
    *,
    profile: FrozenFacts | None = None,
) -> OptimizationCandidate:
    """Evaluate the actual named entry. No caller tensor or callable is copied."""
    with _cpu_scope():
        environment = cpu_environment()
        snapshot = profile.to_dict() if profile is not None else {}
        profile_id = (
            snapshot.get("profile_id")
            if environment == snapshot.get("environment")
            else None
        )
        return _evaluate(module, candidate, trial, reference, environment, profile_id)


def _evaluate(
    module: ModuleType,
    candidate: OptimizationCandidate,
    trial: CpuTrial,
    reference: Reference,
    environment: dict[str, Any],
    profile_id: str | None,
) -> OptimizationCandidate:
    if not candidate.entry_point:
        raise ValueError("A trial needs an entry point")
    _ordinary_dispatch()
    boundary = candidate.boundary.to_dict()
    dtype, _ = _parse_bench_dtype_strict(candidate.precision)
    args = cpu_operands((op["shape"] for op in boundary["operands"]), dtype, trial.seed)
    inputs = ReadOnlyInputs(args)
    # Keep the returned view: cloning just the reference changes its alias contract.
    expected = reference.evaluate(*args)
    if any(inputs.changes()):
        raise RuntimeError("The trial reference changed inputs or RNG")
    expected_aliases = output_aliases(expected, args)
    contract = candidate.problem.semantics
    context = {
        "environment": environment,
        "profile_id": profile_id,
        "generator": "torch.randn",
        "trial": asdict(trial),
        "inputs": [_tensor(arg) for arg in args],
        "reference": _tensor(expected),
        **reference.scope,
        "tolerances": asdict(contract),
    }
    context_id = revision("cpu-trial", context)
    entry = getattr(module, candidate.entry_point)
    timings: list[float] = []
    for call in range(1 + trial.warmup + trial.iters):
        start = perf_counter_ns()
        output = entry(*args)
        elapsed = perf_counter_ns() - start
        parity = _compare_output_trees(
            expected,
            output,
            atol=contract.atol,
            rtol=contract.rtol,
            require_dtype_match=True,
            expected_device=torch.device("cpu"),
        )
        changed, drew = inputs.changes()
        aliases_match = output_aliases(output, args) == expected_aliases
        passed = parity["passed"] and aliases_match and not changed and not drew
        if not passed:
            break
        if call > trial.warmup:
            timings.append(elapsed / 1000)

    checked = candidate.record(
        "implementation",
        "prepared_operands",
        "sample" if passed else "counterexample",
        reference.method,
        {
            "context": context,
            "calls_checked": call + 1,
            "last_output": _tensor(output),
            "last_comparison": parity,
            "output_aliases_match": aliases_match,
            "inputs_changed": changed,
            "rng_changed": drew,
        },
        context_revision=context_id,
    )
    if not passed or not timings:
        return checked
    return checked.record(
        "implementation",
        "entry_latency",
        "measured_cpu",
        "perf_counter_ns",
        {"samples_us": timings, "summary": _summarize_samples(timings)},
        context_revision=context_id,
    )
