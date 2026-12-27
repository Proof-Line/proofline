"""Project a selected semantic kernel into the operator tuning domain."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._utils import strict_int
from proofline.hardware.devices import GPU

if TYPE_CHECKING:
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
    projected: dict[str, Any] = {
        "mode": "family",
        "family": site["family"],
        **dimensions,
    }
    return Operator(
        projected,
        dtype or site.get("dtype") or None,
        {
            **subject.identity(device.constraint_ir()),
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
            "constraint_revision",
            "region",
            "region_op",
            "region_workload",
            "scope",
        )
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
            state["dtype"],
            state["region"],
            state["spec"]["family"],
            **state["region_workload"],
        )
        if projected.identity != identity(state) or not all(
            state["spec"].get(key) == value for key, value in projected.spec.items()
        ):
            raise ValueError("AutoOpt region or target differs from saved experiment")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid semantic AutoOpt session: {exc}") from exc
