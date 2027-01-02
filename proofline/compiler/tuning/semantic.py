"""Project a selected semantic kernel into the operator tuning domain."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.compiler.tuning.search import _workspace_ceiling, operator_target, project_spec
from proofline.config import effective_settings
from proofline.hardware.devices import GPU
from proofline.host.ir import BoundTarget
from proofline.host.operators import Operator, kernel_dtype, product_storage
from proofline.host.workload import WorkloadAxes

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import SemanticInput


@dataclass(frozen=True, slots=True)
class TuningQuery:
    """One operator and physical snapshot for initial search and all later edits.

    The source is attribution for session serialization only. Candidate
    admission, mutation and neighborhood search use the specialized operator.
    """

    operation: Operator
    target: BoundTarget
    controls: Mapping[str, Any]
    dtype: str
    identity: dict[str, Any]
    subject: SemanticInput | None = None

    @property
    def mode(self) -> str:
        return str(self.controls["mode"]).strip().lower()

    @property
    def spec(self) -> dict[str, Any]:
        """Flatten this projection for callers and signed worker checkpoints."""
        return {**self.controls, **self.operation.dimensions}

    @classmethod
    def project(
        cls,
        spec: Mapping[str, Any],
        target: BoundTarget,
        dtype: str,
        *,
        site: dict[str, Any] | None = None,
        subject: SemanticInput | None = None,
        attribution: dict[str, Any] | None = None,
    ) -> TuningQuery:
        operator, controls = project_spec(spec, site=site)
        canonical: str = target.constraints.canonical_format(
            dtype.removeprefix("torch.")
        )
        precision: str = canonical
        if operator.family in ("gemm", "fused_mlp"):
            widths: Any = controls.get("operand_widths")
            precision, storage = product_storage(
                target.constraints,
                canonical,
                tuple(widths) if widths is not None else None,
            )
            if storage is not None:
                controls["operand_widths"] = list(storage)
        elif str(controls["mode"]).strip().lower() == "family":
            precision = kernel_dtype(operator.family, target.constraints, canonical)
            if operator.family == "moe" and precision != canonical:
                controls.setdefault("weight_dtype", canonical)
        return cls(
            operator,
            target,
            controls,
            precision,
            attribution or target.identity(),
            subject,
        )


@contextmanager
def tuning_query(
    spec: Mapping[str, Any] | SemanticInput | Path,
    gpu: str | GPU | ConstraintIR | None,
    dtype: str | None,
    region: str | int | None,
    family: str | None,
    batch_size: int,
    prompt_len: int,
    context_len: int | None,
    *,
    max_workspace_bytes: int | None = None,
) -> Iterator[TuningQuery]:
    with operator_target(gpu) as target:
        query = bind_operator(
            spec, target, dtype, region, family, batch_size, prompt_len, context_len
        )
        if max_workspace_bytes is not None:
            if query.mode != "family":
                raise ValueError("A workspace limit requires a kernel family")
            limit = _workspace_ceiling(query.controls, {"max_workspace_bytes": max_workspace_bytes})
            query = replace(query, controls={**query.controls, "max_workspace_bytes": limit})
        yield query


def semantic_input(
    spec: Mapping[str, Any] | SemanticInput | Path,
) -> SemanticInput | None:
    if isinstance(spec, Mapping) and "program" not in spec and "functions" not in spec:
        return None
    from proofline.host.ir import SemanticInput

    if not isinstance(spec, (Mapping, SemanticInput, Path, str)):
        raise ValueError("spec must be a mapping with 'mode' or a Semantic IR")  # noqa: TRY004 - legacy error
    return SemanticInput.coerce(spec)


def bind_operator(
    spec: Mapping[str, Any] | SemanticInput | Path,
    target: BoundTarget,
    dtype: str | None,
    region: str | int | None,
    family: str | None,
    batch_size: int,
    prompt_len: int,
    context_len: int | None,
    *,
    legacy_geometry: bool = False,
) -> TuningQuery:
    subject: SemanticInput | None = semantic_input(spec)
    if subject is None:
        if (
            region is not None
            or family is not None
            or (batch_size, prompt_len, context_len) != (1, 1, None)
        ):
            raise ValueError(
                "Region selection and workload bindings require a Semantic IR"
            )
        if not isinstance(spec, Mapping):
            raise TypeError("Expected an operator specification or Semantic IR")
        precision: str = (
            effective_settings("autoopt")["dtype"] if dtype is None else dtype
        )
        return TuningQuery.project(spec, target, precision)

    from proofline.host.kernels import site_dtype, site_widths
    from proofline.host.regions import kernel_regions, scaffold_dimensions, select_site

    workload = WorkloadAxes(batch_size, prompt_len, context_len).options()
    sites: list[dict[str, Any]] = kernel_regions(subject, family, **workload)
    site: dict[str, Any] = select_site(sites, region, family=family)
    dimensions: dict[str, Any] = scaffold_dimensions(site)
    if legacy_geometry:
        # A pre-migration worker signed the unflattened launch even when all
        # token rows reuse a single matrix. Validate that original domain.
        if site["op"] == "matmul":
            lhs, rhs = site["input_shapes"][:2]
            if len(lhs) > 2 and len(rhs) <= 2:
                dimensions.update(m=lhs[-2], batch=math.prod(lhs[:-2]))
        dimensions.pop("causal_alignment", None)
    projected: dict[str, Any] = {
        "mode": "family",
        "family": site["family"],
        **dimensions,
    }
    canonical: str = site_dtype(site, target.constraints, dtype, "autoopt")
    widths: tuple[float, float, float] | None = None
    if not legacy_geometry and site["family"] in ("gemm", "fused_mlp"):
        widths = site_widths(site, target.constraints, canonical)
        if widths is not None:
            projected["operand_widths"] = list(widths)
    return TuningQuery.project(
        projected,
        target,
        canonical,
        site=site,
        subject=subject,
        attribution={
            **subject.identity(target.constraints),
            "workload_revision": subject.site_revision(site["id"], canonical, **workload),
            "workload_dtype": canonical,
            "region_id": site["id"],
            "region": site["name"],
            "region_op": site["op"],
            "region_workload": workload,
            "scope": "standalone_kernel",
        },
    )


def identity(state: Mapping[str, Any]) -> dict[str, Any]:
    """The same immutable experiment identity accompanies proposals and results."""
    if "semantic_revision" not in state:
        # Shape-only workers have a physical revision but no source location.
        # Derive it without changing their previously issued trial keys.
        revision: str | None = state.get("constraint_ir", {}).get("revision")
        return {"constraint_revision": revision} if revision else {}
    return {
        key: state[key]
        for key in (
            "semantic_revision",
            "binding_revision",
            "workload_revision",
            "workload_dtype",
            "region_id",
            "constraint_revision",
            "region",
            "region_op",
            "region_workload",
            "scope",
        )
        if key in state
    }


def validate_replay(state: Mapping[str, Any], target: BoundTarget) -> None:
    """Check the pinned images and bindings against the trial's physical workload."""
    if "semantic_ir" not in state and "semantic_revision" not in state:
        return
    from proofline.host.ir import SemanticInput

    try:
        subject = SemanticInput(state["semantic_ir"], **state["semantic_options"])
        if subject.revision != state["semantic_revision"]:
            raise ValueError("AutoOpt semantic revision differs from saved image")
        projected: TuningQuery = bind_operator(
            subject,
            target,
            state.get("workload_dtype", state["dtype"]),
            state["region"],
            state["spec"]["family"],
            legacy_geometry="binding_revision" not in state,
            **state["region_workload"],
        )
        # Pre-migration keys signed raw linkage. Keep in-flight keys stable.
        expected: dict[str, Any] = projected.identity.copy()
        if "binding_revision" not in state:
            for field in (
                "binding_revision",
                "workload_revision",
                "workload_dtype",
                "region_id",
            ):
                expected.pop(field)
        if projected.dtype != target.constraints.canonical_format(state["dtype"]):
            raise ValueError("AutoOpt precision differs from saved experiment")
        expected_spec: dict[str, Any] = projected.spec
        if "binding_revision" not in state:
            # Widths were implicit in the original direct GEMM domain.
            expected_spec.pop("operand_widths", None)
        if expected != identity(state) or not all(
            state["spec"].get(key) == value for key, value in expected_spec.items()
        ):
            raise ValueError("AutoOpt region or target differs from saved experiment")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid semantic AutoOpt session: {exc}") from exc
