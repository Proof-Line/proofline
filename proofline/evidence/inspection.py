"""Attach a caller-selected semantic site and pinned target to a code inspection.

The mapping is a hypothesis supplied by the caller. A static instruction
audit is neither execution evidence nor proof of whole-region equivalence.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.host.ir import BoundTarget, SemanticInput


@dataclass(frozen=True, slots=True)
class TritonInvocation:
    """One unwrapped kernel and launch, shared by lint and verification."""

    name: str
    function: ast.FunctionDef | None
    grid: int | tuple[int, ...]
    meta: dict[str, Any]
    wrapper: Any
    implementation: Any

    @classmethod
    def resolve(
        cls,
        kernel: Any,
        grid: int | tuple[int, ...] | None,
        blocks: dict[str, int] | None,
    ) -> TritonInvocation:
        from proofline.evidence.ptx.triton_lowering import _extract_triton_ast_unwrapped
        from proofline.evidence.triton_launch import launch_parameters

        launch, overrides = launch_parameters(grid, blocks)
        # Only the unwrapped JIT definition provides authoritative source.
        fn, defaults, node, symbol = _extract_triton_ast_unwrapped(kernel)
        name: str = (
            symbol
            or getattr(fn, "__name__", None)
            or getattr(kernel, "__name__", None)
            or "triton_kernel"
        )
        return cls(name, node, launch, {**defaults, **overrides}, kernel, fn)

    @property
    def attached_ptx(self) -> str | None:
        asm: Any = getattr(self.implementation, "asm", None) or getattr(
            self.wrapper, "asm", None
        )
        text: Any = asm.get("ptx") if isinstance(asm, dict) else None
        return text if isinstance(text, str) and text.strip() else None


@dataclass(frozen=True)
class Inspection:
    target: BoundTarget
    subject: SemanticInput | None
    site: dict[str, Any] | None
    dtype: str
    arithmetic_dtype: str
    workload_revision: str | None

    def report(self) -> dict[str, Any]:
        facts: dict[str, Any] = self.target.identity(self.subject)
        if self.site is None:
            return facts
        facts["workload_revision"] = self.workload_revision
        site: dict[str, Any] = self.site
        ir: ConstraintIR = self.target.constraints
        precision: str = self.dtype
        tensors: float = site["tensor_flops"]
        scalars: float = site["scalar_flops"]
        # The native projection accounts for integer indices and masks at
        # their actual widths, independently of the floating storage layout.
        traffic: float = site["traffic_bytes"]
        times: dict[str, float] = {
            "tensor": tensors / ir.profile.peak_flops(precision),
            "scalar": scalars / ir.profile.peak_flops("fp32"),
            "traffic": traffic / ir.profile.bandwidth(),
        }
        facts["region"] = {
            key: site[key]
            for key in (
                "id",
                "name",
                "function",
                "term",
                "op",
                "kind",
                "input_shapes",
                "output_shape",
                "visits",
            )
        }
        facts["region"].update(
            correspondence="caller_selected",
            scope="Logical demand across site visits; code equivalence is not established.",
            dtype=precision,
            semantic_dtype=site.get("dtype"),
            tensor_flops=tensors,
            scalar_flops=scalars,
            logical_bytes=traffic,
            resource_times_us={k: 1e6 * v for k, v in times.items()},
            roofline_us=1e6 * max(times.values()),
            evidence="MODELED",
        )
        return facts

    def arithmetic(
        self, input_bound: float, tolerance: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Price the full logical reduction separately from the code's local tile."""
        from proofline.evidence._fp_bounds import infer_fp_error_bound
        from proofline.host.operators import Operator

        if self.site is None:
            return {}
        product: Operator | None = Operator.from_site(self.site, "gemm")
        if product is None or not product.dimensions["k"]:
            return {}
        dims: dict[str, Any] = dict(product.dimensions)
        dtype: str = self.arithmetic_dtype
        try:
            bound = infer_fp_error_bound(
                "gemm",
                dtype=dtype,
                reduction_len=dims["k"],
                input_bound=input_bound,
                spec_tol=tolerance,
            )
        except ValueError as exc:
            return {"status": "unavailable", "reason": str(exc)}
        return {
            "scope": "logical dot product only, excluding epilogues and code-level reassociation",
            "dimensions": dims,
            "fp_error_bound": bound,
        }

    def tiles(
        self, bm: int, bn: int, programs: int, dots: int
    ) -> dict[str, Any] | None:
        """One output tile per program is a diagnostic model, not an execution claim."""
        if self.site is None:
            return None
        shape: list[int] = self.site["output_shape"]
        if self.site["kind"] == "gemm" and dots and len(shape) >= 2:
            from proofline.host.operators import Operator

            product: Operator | None = Operator.from_site(self.site, "gemm")
            if product is None:
                return None
            dims = product.dimensions
            required: int = (
                dims["batch"]
                * ((dims["m"] + bm - 1) // bm)
                * ((dims["n"] + bn - 1) // bn)
            )
            mapping: str = "matrix_tile"
        elif self.site["kind"] in {"copy", "pointwise"} and not dots:
            required = (math.prod(shape) + bm * bn - 1) // (bm * bn)
            mapping = "flat_tile"
        else:
            return None
        return {
            "assumption": "one output tile per program per invocation",
            "mapping": mapping,
            "required_programs": required,
            "launch_programs": programs,
            "covers_output": programs >= required,
        }


@contextmanager
def inspection(
    target: GPU | str | ConstraintIR | None,
    image: SemanticInput | Mapping[str, Any] | Path | None,
    region: str | int | None,
    dtype: str | None,
    fallback: str,
    batch_size: int,
    prompt_len: int,
    context_len: int | None,
) -> Iterator[Inspection]:
    from proofline.host.ir import SemanticInput, physical

    with physical(target) as device:
        if device.count != 1:
            raise ValueError("Kernel evidence describes one device")
        subject: SemanticInput | None = None
        site: dict[str, Any] | None = None
        ir: ConstraintIR = device.constraints
        requested: str = dtype or fallback
        if image is not None:
            from proofline.host.regions import all_sites, select_site

            subject = SemanticInput.coerce(image)
            if dtype is None:
                # The caller may have chosen the region by a semantic alias.
                sites: list[dict[str, Any]] = all_sites(
                    subject,
                    batch_size=batch_size,
                    prompt_len=prompt_len,
                    context_len=context_len,
                )
                selected: dict[str, Any] = select_site(sites, region)
                requested = selected.get("dtype") or fallback
                region = selected["id"]
        elif region is not None:
            raise ValueError("region requires a Semantic IR")
        from proofline.evidence.formats import ALIASES

        # A storage alias may collapse different operand encodings. Preserve
        # FP8 E4M3/E5M2 and TF32 for the error analysis; use trace precision
        # only for layouts that do not name an arithmetic format.
        arithmetic: str | None = ALIASES.get(requested.lower().strip())
        precision: str = ir.canonical_format(requested)
        if precision not in ir.layouts and arithmetic is not None:
            precision = ir.canonical_format(arithmetic)
        if precision not in ir.layouts:
            raise ValueError(f"Unknown format {requested!r} in constraint image")
        revision: str | None = None
        if subject is not None:
            from proofline.graph.semantic import dimensions
            from proofline.host.regions import decorate_sites

            projected: dict[str, Any] = subject.graph.project(
                dimensions(batch_size, prompt_len, context_len),
                ir.layouts[precision]["activation_bytes"],
                [],
                ir.profile.storage_bytes(precision),
            )
            site = select_site(decorate_sites(subject, projected["sites"]), region)
            revision = subject.workload_revision(
                batch_size=batch_size,
                prompt_len=prompt_len,
                context_len=context_len,
                dtype=precision,
                region=site["id"],
            )
        operand: str = (
            arithmetic or ALIASES.get(precision) or ir.layouts[precision]["trace_dtype"]
        )
        yield Inspection(device, subject, site, precision, operand, revision)


def ptx_resources(
    kernel: dict[str, Any], ir: ConstraintIR, findings: list[dict[str, Any]]
) -> dict[str, Any]:
    """Inspect fixed launch requirements; maxntid alone never fixes the launch."""
    requested: int | None = kernel.get("reqntid")
    local: list[dict[str, Any]] = kernel["local_shared"]
    largest: int = max(
        (d["size_bytes"] or 0 for d in local if not d["is_extern"]), default=0
    )
    limit: float = ir.limits.smem_per_cta
    issues: list[tuple[str, str]] = []
    if requested and ir.limits.max_threads and requested > ir.limits.max_threads:
        issues.append(
            (
                "THREADS",
                f".reqntid requires {requested} threads; target allows {ir.limits.max_threads} per CTA.",
            )
        )
    if limit and largest > limit:
        issues.append(
            (
                "SMEM",
                f"One shared declaration requires {largest} bytes; target allows {limit:g} per CTA.",
            )
        )

    # Instruction eligibility is a property of the pinned ISA, even when
    # another device uses exactly the same SM architecture label.
    capabilities: dict[str, Any] = ir.architecture_facts()
    needed: set[str] = set()
    for ins in kernel["instructions"]:
        op: str = ins["opcode"]
        if op.startswith("wgmma."):
            needed.add("has_wgmma")
        elif op.startswith("tcgen05."):
            needed.add("has_tcgen05")
        elif op.startswith("cp.async.bulk.tensor."):
            needed.add("has_tma")
        elif op.startswith("cp.async.") and not op.startswith("cp.async.bulk."):
            needed.add("has_cp_async")
        elif op.startswith("setmaxnreg."):
            needed.add("has_setmaxnreg")
    for capability in sorted(needed):
        if not capabilities[capability]:
            issues.append(
                ("ISA", f"PTX requires {capability} on target {ir.profile.name}.")
            )
    for code, message in issues:
        findings.append(
            {
                "code": "PTX-TARGET-" + code,
                "category": "target_requirements",
                "severity": "high",
                "kernel": kernel["name"],
                "line": kernel["line"],
                "instr_idx": -1,
                "message": message,
                "counterexample": None,
                "reference": "Constraint IR",
            }
        )
    return {
        "required_threads": requested,
        "max_threads": ir.limits.max_threads,
        "largest_local_shared_bytes": largest,
        "shared_limit_bytes": limit,
        "dynamic_shared": any(d["is_extern"] for d in local),
        "required_features": sorted(needed),
        "evidence": "STATIC",
    }
