"""Project a selected semantic kernel into the operator tuning domain."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._utils import strict_int
from proofline.hardware.devices import GPU

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import SemanticInput


@dataclass(frozen=True, slots=True)
class Operator:
    spec: Mapping[str, Any]
    dtype: str | None
    identity: dict[str, Any]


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
    device: GPU,
    dtype: str | None,
    region: str | int | None,
    family: str | None,
    batch_size: int,
    prompt_len: int,
    context_len: int | None,
    *,
    legacy_geometry: bool = False,
) -> Operator:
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
        return Operator(spec, dtype, {})

    from proofline.host.kernels import kernel_dtype, site_dtype, site_widths
    from proofline.host.regions import kernel_regions, scaffold_dimensions, select_site

    workload: dict[str, Any] = {
        "batch_size": strict_int(batch_size, "batch_size", min_val=1),
        "prompt_len": strict_int(prompt_len, "prompt_len", min_val=1),
        "context_len": strict_int(context_len, "context_len", min_val=1)
        if context_len is not None
        else None,
    }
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
    target: ConstraintIR = device.constraint_ir()
    canonical: str = site_dtype(site, target, dtype, "autoopt")
    widths: tuple[float, float, float] | None = None
    if not legacy_geometry and site["family"] in ("gemm", "fused_mlp"):
        widths = site_widths(site, target, canonical)
        if widths is not None:
            projected["operand_widths"] = list(widths)
    launch_dtype: str = kernel_dtype(
        site["family"], target, canonical, operand_widths=widths
    )
    return Operator(
        projected,
        launch_dtype,
        {
            **subject.identity(target),
            "workload_revision": subject.workload_revision(
                **workload,
                dtype=canonical,
                region=site["id"],
            ),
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
        return {}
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


def validate_replay(state: Mapping[str, Any]) -> None:
    """Check the pinned images and bindings against the trial's physical workload."""
    if "semantic_ir" not in state and "semantic_revision" not in state:
        return
    from proofline.compiler.tuning.search import _resolve_gpu_from_state
    from proofline.host.ir import SemanticInput

    try:
        subject = SemanticInput(state["semantic_ir"], **state["semantic_options"])
        if subject.revision != state["semantic_revision"]:
            raise ValueError("AutoOpt semantic revision differs from saved image")
        device: GPU = _resolve_gpu_from_state(state)
        projected: Operator = bind_operator(
            subject,
            device,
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
        if projected.dtype != device.constraint_ir().canonical_format(state["dtype"]):
            raise ValueError("AutoOpt precision differs from saved experiment")
        if expected != identity(state) or not all(
            state["spec"].get(key) == value for key, value in projected.spec.items()
        ):
            raise ValueError("AutoOpt region or target differs from saved experiment")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid semantic AutoOpt session: {exc}") from exc
