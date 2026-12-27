"""Shared model and machine boundaries for portable analysis and execution."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline.host.documents import read_json

if TYPE_CHECKING:
    from proofline._native.semantic_graph import Program
    from proofline._native.serving_ir import Model
    from proofline.graph.ir import ComputeDAG
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.serving.models import LLMConfig

LinkFacts: TypeAlias = Mapping[str, Any] | Sequence[str]
Document: TypeAlias = dict[str, Any]


def _snapshot(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _revision(kind: str, data: Mapping[str, Any]) -> str:
    encoded: bytes = json.dumps(data, sort_keys=True, ensure_ascii=False,
                                separators=(",", ":"), allow_nan=False).encode()
    return f"{kind}-v1:" + hashlib.sha256(encoded).hexdigest()


def _bare_image(program: Document) -> Document:
    # A bare program can retain locations pointing into an omitted source map.
    # Only the full image can answer location/publication queries.
    for model in program["models"]:
        model.pop("location", None)
        for member in model.get("members", ()):
            member.pop("location", None)
    for fn in program["functions"]:
        fn.pop("location", None)
        for row in (*fn.get("blocks", ()), *fn.get("terms", ())):
            row.pop("location", None)
    return {"schema": "proofline.source.v1", "stage": "compile", "files": [],
            "classes": [], "diagnostics": [], "program": program}


def _facts(value: LinkFacts | None) -> Document | list[str]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        return [value]
    return list(value)


@dataclass(frozen=True, init=False, eq=False)
class SemanticInput:
    """An owned semantic image and one entry binding, independent of the target.

    The revision identifies the saved definitions. Binding a new request or
    swapping hardware keeps that identity. Accessors return caller-owned data;
    prepared native projections live as long as this object.
    """

    _image: bytes
    _options: bytes
    revision: str
    entry: str
    is_decoder: bool

    def __init__(
        self, image: Mapping[str, Any] | str | Path, entry: str = "",
        inputs: LinkFacts | None = None, members: LinkFacts | None = None,
        bindings: LinkFacts | None = None,
    ) -> None:
        path: Path | None = Path(image) if isinstance(image, (str, Path)) else None
        raw: object = read_json(path) if path is not None else image
        label: str = str(path) if path else "Semantic IR"
        if not isinstance(raw, Mapping):
            raise TypeError(f"{label}: expected a source image or semantic program")
        if "schema" in raw and raw["schema"] != "proofline.source.v1":
            raise ValueError(f"{label}: expected proofline.source.v1, got {raw['schema']!r}")
        bare: bool = "schema" not in raw
        program: Any = raw if bare else raw.get("program")
        if not isinstance(program, Mapping) or not all(
            isinstance(program.get(key), (tuple, list)) for key in ("models","functions")
        ):
            raise ValueError(f"{label}: expected a semantic program with models and functions")
        # Previous reports may contain optimization winners, timings, or policy
        # fields. Only definitions and their source maps cross this boundary.
        try:
            # A program can travel with or without its source maps. Canonical
            # identity follows definitions across both representations.
            detached: Document = _bare_image(json.loads(_snapshot(program)))
            if bare:
                snapshot: Document = detached
            else:
                snapshot = {key: raw[key] for key in ("schema", "files", "classes", "diagnostics", "program")}
                snapshot["stage"] = "compile"
            decoder: bool = any(
                "decoder.dialect" in fn.get("attributes", {}) for fn in program["functions"]
                if not entry or fn.get("symbol") == entry or str(fn.get("symbol","")).endswith("." + entry)
            )
            options: Document = {"entry": entry, "inputs": _facts(inputs),
                                 "members": _facts(members), "bindings": _facts(bindings)}
            object.__setattr__(self, "_image", _snapshot(snapshot))
            object.__setattr__(self, "_options", _snapshot(options))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{label}: invalid semantic image: {exc}") from exc
        object.__setattr__(self, "entry", entry)
        object.__setattr__(self, "is_decoder", decoder)
        object.__setattr__(self, "revision", _revision("semantic", detached["program"]))

    @classmethod
    def coerce(cls, value: SemanticInput | Mapping[str, Any] | Path | str) -> SemanticInput:
        return value if isinstance(value, cls) else cls(value)

    def __repr__(self) -> str:
        return f"SemanticInput(entry={self.entry!r}, revision={self.revision!r})"

    @property
    def document(self) -> Document:
        return json.loads(self._image)

    @property
    def options(self) -> Document:
        return json.loads(self._options)

    @property
    def inputs(self) -> LinkFacts:
        return self.options["inputs"]

    @property
    def members(self) -> LinkFacts:
        return self.options["members"]

    @property
    def bindings(self) -> LinkFacts:
        return self.options["bindings"]

    @cached_property
    def binding_revision(self) -> str:
        """Hash the same native linkage facts for CLI strings and typed mappings."""
        from proofline._native.source import normalize_link

        normalized: Document = normalize_link(self.options)
        return _revision("binding", normalized)

    def workload_revision(self, *, batch_size: int = 1, prompt_len: int = 1,
                          context_len: int | None = None, **flags: Any) -> str:
        """An invocation identity for matching observations to predictions."""
        return _revision("workload", {
            "program": self.revision, "bindings": self.binding_revision,
            "B": batch_size, "T": prompt_len, "S": prompt_len if context_len is None else context_len,
            "options": flags,
        })

    def bind(self, *, entry: str | None = None, inputs: LinkFacts | None = None,
             members: LinkFacts | None = None, bindings: LinkFacts | None = None) -> SemanticInput:
        """Replace only the supplied groups of linkage facts."""
        options: Document = self.options
        for key, value in (("entry", entry), ("inputs", inputs), ("members", members), ("bindings", bindings)):
            if value is not None:
                options[key] = value
        return SemanticInput(self.document, **options)

    def link(self) -> Document:
        from proofline.source import from_ir

        return from_ir(self.document, stage="link", **self.options)

    @cached_property
    def name(self) -> str:
        if self.is_decoder:
            return self.model.name
        document: Document = self.document
        if not self.entry and len(document["program"]["models"]) == 1:
            return str(document["program"]["models"][0]["symbol"])
        roots: list[str] = self.link()["linkage"]["roots"]
        if len(roots) == 1:
            return roots[0]
        if self.entry:
            return self.entry
        raise ValueError("Select one model or function with --entry")

    @cached_property
    def model(self) -> Model:
        from proofline.serving.ir import prepare_serving_ir

        return prepare_serving_ir(self.document, **self.options)

    def decoder(self) -> LLMConfig:
        from proofline.serving.ir import decoder_config

        if self.model.shape is None:
            raise ValueError("This query requires a decoder semantic entry; select a causal decoder or compile --from llm")
        return decoder_config(self.model)

    @cached_property
    def graph(self) -> Program:
        from proofline._native.semantic_graph import Program

        return Program(self.document, self.options)

    def sites(self, *, batch_size: int = 1, prompt_len: int = 1,
              context_len: int | None = None, training: bool = False) -> list[Document]:
        from proofline.graph.semantic import semantic_sites

        return semantic_sites(self, batch_size=batch_size, prompt_len=prompt_len,
                              context_len=context_len, training=training)

    def dag(self, dtype: str, *, batch_size: int = 1, prompt_len: int = 1,
            context_len: int | None = None, training: bool = False,
            input_requires_grad: bool | Sequence[bool] | None = None) -> ComputeDAG:
        from proofline.graph.semantic import semantic_dag

        return semantic_dag(self, dtype, batch_size=batch_size, prompt_len=prompt_len,
                            context_len=context_len, training=training,
                            input_requires_grad=input_requires_grad)

    def identity(self, constraints: ConstraintIR) -> dict[str, str]:
        return {"semantic_revision": self.revision, "binding_revision": self.binding_revision, "constraint_revision": constraints.revision()}


@dataclass(frozen=True, slots=True)
class BoundTarget:
    """The device adapter, physical revision, count and tariff of one offer."""

    gpu: GPU
    constraints: ConstraintIR
    count: int
    hourly_usd: float

    @property
    def revision(self) -> str:
        return self.constraints.revision()

    def identity(self, subject: SemanticInput | None = None) -> dict[str, str]:
        if subject is not None:
            return subject.identity(self.constraints)
        return {"constraint_revision": self.revision}


@contextmanager
def physical(
    target: str | GPU | DeviceSelection | ConstraintIR | None,
    *,
    num_gpus: int | None = None,
    hourly_usd: float | None = None,
) -> Iterator[BoundTarget]:
    """Bind the physical snapshot and its formats for one query, restoring the caller on exit."""
    from proofline._utils import strict_float, strict_int
    from proofline.config import settings, use_config
    from proofline.hardware.constraints import ConstraintIR, _host_device, host_configuration
    from proofline.hardware.devices import DeviceSelection

    if target is None:
        target = settings("analysis")["gpu"]
    try:
        selected: DeviceSelection = DeviceSelection.resolve(target)
    except KeyError as exc:
        raise ValueError(exc.args[0]) from exc
    count: int = selected.count
    if num_gpus is not None:
        count = strict_int(num_gpus, "num_gpus", min_val=1)
        if selected.count > 1 and count != selected.count:
            raise ValueError(f"num_gpus={count} conflicts with fleet of {selected.count} devices")
    price: float = 0. if isinstance(target, ConstraintIR) else selected.gpu.hourly_usd
    if hourly_usd is not None:
        price = strict_float(hourly_usd, "hourly_usd", min_val=0)
    ir: ConstraintIR = selected.gpu.constraint_ir()
    with use_config(host_configuration(selected)):
        gpu: GPU = selected.gpu if price == selected.gpu.hourly_usd else _host_device(ir, hourly_usd=price)
        yield BoundTarget(gpu, ir, count, price)
