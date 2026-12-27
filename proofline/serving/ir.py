"""Compiler boundary between saved Semantic IR, physical targets and serving queries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeAlias

from proofline._native import serving_ir
from proofline._utils import strict_float, strict_int
from proofline.hardware.constraints import ConstraintIR
from proofline.host.documents import read_json
from proofline.host.targets import resolve_target
from proofline.serving.models import LLMConfig, native_shape, resolve_llm_config

LinkFacts: TypeAlias = Mapping[str, Any] | Sequence[str]
Image: TypeAlias = Mapping[str, Any] | Path
ServingInput: TypeAlias = Image | serving_ir.Model | LLMConfig | str


@dataclass(frozen=True, slots=True)
class FitTarget:
    """One homogeneous fleet. The optional rate is USD per device-hour."""

    constraints: ConstraintIR
    devices: int = 1
    hourly_usd: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.constraints, ConstraintIR):
            raise TypeError("FitTarget expects a compiled ConstraintIR")
        strict_int(self.devices, "devices", min_val=1)
        if self.hourly_usd is not None:
            strict_float(self.hourly_usd, "hourly_usd", min_val=0)


def _resolve(target: str | LLMConfig, online: bool) -> tuple[LLMConfig, str]:
    if isinstance(target, LLMConfig):
        return target, target.name
    reference: str = resolve_target(target, None).spec
    return resolve_llm_config(reference, allow_hub=online), reference


def _image(cfg: LLMConfig, reference: str, matrices: int) -> dict[str, Any]:
    image: dict[str, Any] = serving_ir.decoder(
        native_shape(cfg, matrices),
        cfg.name,
        reference,
        cfg.base_dtype or "",
        cfg.unquantized_lm_head,
        cfg.unquantized_embeddings,
    )
    # The original activation label is provenance; its physical matrix
    # count is already fixed by decoder.ffn in the portable dialect.
    if not cfg.mlp_type.startswith("matrices:"):
        image["program"]["functions"][0]["attributes"]["decoder.mlp_type"] = (
            cfg.mlp_type
        )
    return image


def decoder_config(model: serving_ir.Model) -> LLMConfig:
    """Project a prepared decoder into an immutable, catalog-independent record.

    A source decoder and a saved dialect program share this native shape.
    The original activation label alone would leave matrix count dependent
    on the consuming process. A literal count survives configuration scopes.
    """
    values: dict[str, Any] = model.decoder_fields
    values["mlp_type"] = f"matrices:{values.pop('mlp_matrices')}"
    values["base_dtype"] = values["base_dtype"] or None
    return LLMConfig(**values)


def compile_serving_ir(
    target: str | LLMConfig, *, online: bool = False
) -> dict[str, Any]:
    """Compile a model into a detached, editable proofline.source.v1 document.

    The reference is for launch commands. All geometry and table precision
    hints live in the semantic operations. Workload, hardware and prices
    remain free for subsequent queries.
    """
    cfg: LLMConfig
    reference: str
    cfg, reference = _resolve(target, online)
    return _image(cfg, reference, cfg.mlp_matrix_count)


@lru_cache(maxsize=256)
def _prepare_decoder(cfg: LLMConfig, reference: str, matrices: int) -> serving_ir.Model:
    # Cache only the immutable native projection, never caller-editable images.
    return serving_ir.Model(_image(cfg, reference, matrices), {"stage": "link"})


def prepare_serving_ir(
    image: Image | str,
    *,
    entry: str = "",
    inputs: LinkFacts | None = None,
    members: LinkFacts | None = None,
    bindings: LinkFacts | None = None,
) -> serving_ir.Model:
    """Link one saved entry once for repeated Engine.fit queries.

    Accept a full source image, its bare program, or a JSON path. For a
    tensor graph leave B (batch), T (new tokens), S (context) symbolic
    wherever those axes should vary with the serving query.
    """
    if isinstance(image, str):
        image = Path(image)
    data: object = read_json(image) if isinstance(image, Path) else image
    if not isinstance(data, Mapping):
        label: str = str(image) if isinstance(image, Path) else "Semantic IR"
        raise TypeError(f"{label}: expected a Semantic IR document or program")
    options: dict[str, Any] = {"stage": "link", "entry": entry}
    for key, facts in (
        ("inputs", inputs),
        ("members", members),
        ("bindings", bindings),
    ):
        if facts is not None:
            options[key] = dict(facts) if isinstance(facts, Mapping) else list(facts)
    try:
        return serving_ir.Model(dict(data), options)
    except (ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
        source: str = str(image) if isinstance(image, Path) else "Semantic IR"
        raise ValueError(f"{source}: {exc}") from exc


def resolve_serving_model(
    target: ServingInput,
    *,
    online: bool,
    entry: str,
    inputs: LinkFacts | None,
    members: LinkFacts | None,
    bindings: LinkFacts | None,
) -> serving_ir.Model:
    if isinstance(target, (Path, Mapping)):
        return prepare_serving_ir(
            target, entry=entry, inputs=inputs, members=members, bindings=bindings
        )
    if entry or inputs or members or bindings:
        raise ValueError(
            "Supply entry, inputs, members and bindings with a saved Semantic IR"
        )
    if isinstance(target, serving_ir.Model):
        return target
    cfg: LLMConfig
    reference: str
    cfg, reference = _resolve(target, online)
    return _prepare_decoder(cfg, reference, cfg.mlp_matrix_count)
