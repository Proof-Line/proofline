"""Local execution evidence for freshly emitted, trusted inference entries."""

from __future__ import annotations

import hashlib
import os
import platform
from typing import TYPE_CHECKING, Any

from proofline._revision import revision
from proofline._utils import sanitize_json
from proofline.host.models import generated_module
from proofline.optimization.candidate import FrozenFacts, ScopedEvidence

from .parity import sample_fields, verify_bound_entry
from .patterns import _extract_sample_args

if TYPE_CHECKING:
    from proofline.compiler.fx_triton_codegen import KernelInvocation
    from proofline.optimization.problem import ObservationContract


_ENTRY = "run_fused_module"


def _environment(inputs: tuple[Any, ...]) -> dict[str, Any]:
    import torch
    import triton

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
        "triton": str(triton.__version__),
        "interpreter": os.environ.get("TRITON_INTERPRET") == "1",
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
    routes: list[dict[str, str]] = []
    with torch.no_grad(), generated_module(source, _ENTRY) as module:
        context = {
            "workload_revision": invocation.identity["workload_revision"],
            "sample_revision": tensor_sample_revision(model, inputs),
            "environment": _environment((*inputs, *bindings(model).values())),
            "atol": contract.atol,
            "rtol": contract.rtol,
        }

        def run(private: Any, *args: Any) -> Any:
            call: dict[str, str] = {}
            routes.append(call)
            return module.run_fused_module(private, *args, _routes=call)

        report = verify_bound_entry(
            model, inputs, run, atol=contract.atol, rtol=contract.rtol
        )

    # A successful framework path is useful evidence about the entry but
    # cannot discharge the obligation to run the generated kernels.
    launched = any("triton" in call.values() for call in routes)
    covered = (
        bool(kernel_ids)
        and len(routes) == report.num_calls
        and all(call.get(key) == "triton" for call in routes for key in kernel_ids)
    )
    if launched:
        # The launcher accepts CPU only in interpreter mode, otherwise CUDA/ROCm.
        basis = (
            "triton_cpu_interpreter"
            if context["environment"]["interpreter"]
            else "triton_gpu"
        )
    else:
        basis = "framework_only"

    check = sample_fields(report)
    matched = check.pop("verified")
    if matched and not covered:
        check["verdict"] = "INCOMPLETE_KERNEL_COVERAGE"
    verified = matched and covered
    facts = {
        **check,
        **context,
        "scope": "eager_to_generated_entry",
        "basis": basis,
        "executed_generated_code": bool(routes),
        "entry_point": _ENTRY,
        "source_sha256": digest,
        "constraint_revision": constraint_revision,
        "routes": routes,
        "entry_matched": matched,
        "all_kernels_exercised": covered,
        "verified": verified,
        "deployment_authorized": False,
    }
    failure = not report.passed and report.verdict != "ALL_CALLS_RAISED"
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
