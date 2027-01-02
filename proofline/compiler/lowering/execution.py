"""Local execution evidence for freshly emitted, trusted inference entries."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

from proofline._revision import revision
from proofline._utils import sanitize_json
from proofline.host.models import generated_module
from proofline.optimization.candidate import FrozenFacts, ScopedEvidence

from .launch_trace import LaunchTrace
from .parity import ENTRY_CALLS, sample_fields, verify_bound_entry
from .patterns import _extract_sample_args

if TYPE_CHECKING:
    from proofline.compiler.fx_triton_codegen import KernelInvocation
    from proofline.optimization.problem import ObservationContract


_ENTRY = "run_fused_module"


def _environment(inputs: tuple[Any, ...]) -> dict[str, Any]:
    import torch

    from proofline.experiments.measurement.samples import cpu_environment

    devices = sorted({str(x.device) for x in inputs})
    if devices == ["cpu"]:
        env = cpu_environment()
    else:
        # Do not attribute a local execution to the requested pricing preset.
        env = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "devices": devices,
            "cuda": torch.version.cuda,
            "hip": torch.version.hip,
            "gpus": {
                d: torch.cuda.get_device_name(d)
                for d in devices
                if d.startswith("cuda")
            },
            "autocast": torch.is_autocast_enabled(),
        }
    return {
        **env,
        "triton": getattr(sys.modules.get("triton"), "__version__", None),
        "interpreter_requested": os.environ.get("TRITON_INTERPRET") == "1",
        "mode": "eval_no_grad",
    }


def check_generated_entry(
    invocation: KernelInvocation,
    contract: ObservationContract,
    *,
    source: str,
    constraint_revision: str,
    kernel_ids: tuple[str, ...],
) -> dict[str, Any]:
    """Run only an in-process lowering, not a saved or caller-provided report."""
    import torch

    from proofline.experiments.measurement.oracle import tensor_sample_revision
    from proofline.experiments.measurement.oracle_effects import bindings

    inputs = _extract_sample_args(invocation.samples)
    model = invocation.precision_subject
    digest = hashlib.sha256(source.encode()).hexdigest()
    implementation = revision("stitched-entry", (_ENTRY, digest, constraint_revision))
    trace = LaunchTrace(kernel_ids)
    with torch.no_grad(), ExitStack() as loader:
        check: dict[str, Any]
        load_error: str | None = None
        try:
            module = loader.enter_context(generated_module(source, _ENTRY))
        except (ImportError, OSError, SyntaxError, ValueError) as exc:
            # A missing dependency or invalid artifact supplies no sample.
            # Do not catch snapshot or comparison errors as load failures.
            module = None
            load_error = type(exc).__name__
        context = {
            "workload_revision": invocation.identity["workload_revision"],
            "sample_revision": tensor_sample_revision(model, inputs),
            "environment": _environment((*inputs, *bindings(model).values())),
            "num_calls": ENTRY_CALLS,
            "atol": contract.atol,
            "rtol": contract.rtol,
        }
        if module is None:
            check = {
                "verdict": "ENTRY_LOAD_FAILED",
                "checked_calls": 0,
                "first_failure": {"check": "load", "type": load_error},
            }
            failure = matched = False
        else:
            report = verify_bound_entry(
                model,
                inputs,
                trace.observe(module),
                atol=contract.atol,
                rtol=contract.rtol,
            )
            check = sample_fields(report)
            matched = check.pop("verified")
            failure = not report.passed and report.verdict != "ALL_CALLS_RAISED"
            if report.failures:
                # The detailed oracle can contain exception text or scalar
                # values from a private sample. Keep the failing location only.
                check["first_failure"].pop("detail")

    dispatch = trace.summary(ENTRY_CALLS)
    covered = dispatch["all_kernels_exercised"]
    if matched and not covered:
        check["verdict"] = "INCOMPLETE_KERNEL_COVERAGE"
    verified = matched and covered
    facts = {
        **check,
        **context,
        "scope": "eager_to_generated_entry",
        **dispatch,
        "entry_point": _ENTRY,
        "source_sha256": digest,
        "constraint_revision": constraint_revision,
        "entry_matched": matched,
        "verified": verified,
        "deployment_authorized": False,
    }
    evidence = ScopedEvidence(
        stage="implementation",
        subject_revision=implementation,
        claim="eager_to_generated_entry",
        kind="sample" if verified else "counterexample" if failure else "unknown",
        method="paired_generated_execution",
        context_revision=revision("entry-check", context),
        details=FrozenFacts(sanitize_json(facts)),
    )
    return {
        "implementation_revision": implementation,
        "generated_execution": {**evidence.to_dict(), "evidence_id": evidence.revision},
    }
