"""Check the chosen group sequence, separately from capture and kernel execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proofline.compiler.op_contract_probe import ModelEquivalenceReport


Groups = Sequence[Mapping[str, Any]]
_ATOL = 1e-5
ENTRY_CALLS = 2


def verify_bound_entry(
    model: Any,
    inputs: tuple[Any, ...],
    entry: Callable[..., Any],
    *,
    atol: float,
    rtol: float,
) -> ModelEquivalenceReport:
    """Supply the entry with its own private module, including registered state.

    The implementation is trusted code with no mutable call state of its
    own. Closing over a bound model instead would bypass the oracle's copies.
    """
    from torch import nn

    from proofline.compiler.op_contract_probe import verify_model_equivalence

    class Bound(nn.Module):
        def __init__(self, use_entry: bool):
            super().__init__()
            self.subject = model
            self.use_entry = use_entry

        def forward(self, *args: Any) -> Any:
            if self.use_entry:
                return entry(self.subject, *args)
            return self.subject(*args)

    return verify_model_equivalence(
        Bound(False), Bound(True), inputs, num_calls=ENTRY_CALLS, atol=atol, rtol=rtol
    )


def sample_fields(report: ModelEquivalenceReport) -> dict[str, Any]:
    """Use the same numerical and effect criteria, regardless of execution basis."""
    passed = report.complete_sample and report.max_fwd_abs_diff is not None
    return {
        "verified": passed,
        "verdict": "INCOMPLETE_SAMPLE"
        if report.passed and not passed
        else report.verdict,
        "first_failure": report.failures[0].to_dict() if report.failures else None,
        "checked_calls": report.checked_calls,
        "nonfinite_detected": report.nonfinite_detected,
        "max_abs_diff": report.max_fwd_abs_diff,
        "rms_rel_err": report.rms_fwd_rel_err,
    }


def _summary(
    report: ModelEquivalenceReport, groups: Groups, basis: str
) -> dict[str, Any]:
    check = sample_fields(report)
    return {
        **check,
        "scope": "cpu_fp32_group_simulation",
        "basis": basis,
        "executed_generated_code": False,
        "atol": _ATOL,
        "rtol": 0.0,
        "n_groups_verified": (
            sum(not g.get("is_view") for g in groups) if check["verified"] else 0
        ),
    }


def _verify_cpu_semantic_parity(
    model: Any, gm: Any, inputs: tuple[Any, ...], groups: Groups
) -> dict[str, Any]:
    import torch

    from proofline.compiler.lowering.simulation import simulate
    from proofline.experiments.measurement.oracle import project_cpu_fp32

    projected, args = project_cpu_fp32(model, inputs)
    entry = partial(simulate, list(gm.graph.nodes), groups)
    with torch.autocast("cpu", enabled=False):
        report = verify_bound_entry(projected, args, entry, atol=_ATOL, rtol=0.0)
    return _summary(report, groups, "live_cpu_fp32_projection")


def verify_synthetic_groups(
    tape: Any, groups: Groups, state: dict[str, Any], args: tuple[Any, ...]
) -> dict[str, Any]:
    """Detached programs take lifted state as an explicit argument on both sides."""
    from proofline.compiler.lowering.simulation import simulate
    from proofline.compiler.op_contract_probe import verify_model_equivalence

    def reference(bindings: dict[str, Any], *inputs: Any) -> Any:
        return tape.run(bindings, *inputs)

    def candidate(bindings: dict[str, Any], *inputs: Any) -> Any:
        return simulate(tape.nodes, groups, bindings, *inputs)

    report = verify_model_equivalence(
        reference, candidate, (state, *args), atol=_ATOL, rtol=0.0
    )
    return _summary(report, groups, "synthetic_fp32_inputs_and_state")
