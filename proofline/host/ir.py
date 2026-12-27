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
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def _revision(kind: str, data: Mapping[str, Any]) -> str:
    encoded: bytes = json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    return f"{kind}-v1:" + hashlib.sha256(encoded).hexdigest()


def workload_revision(
    semantic_revision: str,
    binding_revision: str,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    **flags: Any,
) -> str:
    """Match a saved observation to an invocation, even after the program was detached."""
    return _revision(
        "workload",
        {
            "program": semantic_revision,
            "bindings": binding_revision,
            "B": batch_size,
            "T": prompt_len,
            "S": prompt_len if context_len is None else context_len,
            "options": flags,
        },
    )


def _located_rows(program: Document) -> Iterator[Document]:
    for model in program["models"]:
        yield model
        yield from model.get("members", ())
    for fn in program["functions"]:
        yield fn
        yield from fn.get("blocks", ())
        yield from fn.get("terms", ())


def _bare_image(program: Document) -> Document:
    # Without a file table these references are dangling. Use the same
    # explicit nulls as the native source.v1 writer so replay is idempotent.
    for row in _located_rows(program):
        row["location"] = None
    return {
        "schema": "proofline.source.v1",
        "stage": "compile",
        "files": [],
        "classes": [],
        "diagnostics": [],
        "program": program,
    }


def _canonical_trace_storage(program: Document) -> None:
    """Replace process-local tensor IDs by first-occurrence storage numbers.

    Trace attributes are strings in source.v1. Normalize the ID positions
    only: a signature also contains byte intervals, shapes and strides. The
    original image keeps its exact strings for source exchange.
    """
    import re

    roots: dict[str, int] = {}
    number: re.Pattern[str] = re.compile(r"-?\d+")
    size_key: re.Pattern[str] = re.compile(r"-?\d+(?=\s*:)")
    named: re.Pattern[str] = re.compile(r"""(["']root_id["']\s*:\s*)(-?\d+)""")

    def storage(match: re.Match[str]) -> str:
        key: str = match[0]
        return str(roots.setdefault(key, len(roots)))

    def record(match: re.Match[str]) -> str:
        return match[1] + str(roots.setdefault(match[2], len(roots)))

    for function in program["functions"]:
        for term in function["terms"]:
            attrs: Document = term.get("attributes", {})
            # Traversal order of the encoded dictionary is not contractual.
            # Visit the ordered operand list before any keyed storage tables.
            for field in (
                "storage_root",
                "trace.operand_root_ids",
                "trace.output_root_ids",
            ):
                if field in attrs:
                    attrs[field] = number.sub(storage, attrs[field])
            for field in sorted(attrs):
                value: str = attrs[field]
                if field.endswith("_root_id") or field == "trace.input_root_sig":
                    attrs[field] = number.sub(storage, value, count=1)
                elif field.endswith("_root_ids"):
                    if field not in ("trace.operand_root_ids", "trace.output_root_ids"):
                        attrs[field] = number.sub(storage, value)
                elif field.endswith("_root_bytes"):
                    attrs[field] = size_key.sub(storage, value)
                elif field == "trace.external_inputs":
                    attrs[field] = named.sub(record, value)
    metadata: Document = program["attributes"]
    if "trace.model_outputs" in metadata:
        metadata["trace.model_outputs"] = named.sub(
            record, metadata["trace.model_outputs"]
        )


def _facts(value: LinkFacts | None) -> Document | list[str]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        return [value]
    return list(value)


@dataclass(frozen=True, slots=True)
class _Definitions:
    """Immutable source bytes shared by every specialization of one image."""

    image: bytes
    revision: str
    decoders: tuple[str, ...]
    frontend: str
    has_attention: bool

    @classmethod
    def read(cls, image: Mapping[str, Any] | str | Path) -> _Definitions:
        path: Path | None = Path(image) if isinstance(image, (str, Path)) else None
        raw: object = read_json(path) if path is not None else image
        label: str = str(path) if path else "Semantic IR"
        if not isinstance(raw, Mapping):
            raise TypeError(f"{label}: expected a source image or semantic program")
        if "schema" in raw and raw["schema"] != "proofline.source.v1":
            raise ValueError(
                f"{label}: expected proofline.source.v1, got {raw['schema']!r}"
            )
        bare: bool = "schema" not in raw
        program: Any = raw if bare else raw.get("program")
        if not isinstance(program, Mapping) or not all(
            isinstance(program.get(key), (tuple, list))
            for key in ("models", "functions")
        ):
            raise ValueError(
                f"{label}: expected a semantic program with models and functions"
            )
        # Previous reports may contain optimization winners, timings, or policy
        # fields. Only definitions and their source maps cross this boundary.
        try:
            # A program can travel with or without its source maps. Canonical
            # identity follows definitions across both representations.
            definitions: Document = json.loads(_snapshot(program))
            if bare:
                snapshot: Document = _bare_image(definitions)
            else:
                snapshot = {
                    key: raw[key]
                    for key in ("schema", "files", "classes", "diagnostics", "program")
                }
                snapshot["stage"] = "compile"
            # Keep launch references and file labels for presentation in both
            # wire forms. They describe where to find weights, not the work.
            encoded: bytes = _snapshot(snapshot)
            has_attention: bool = False
            for row in _located_rows(definitions):
                row.pop("location", None)
                if row.get("op") == "scaled_dot_product_attention":
                    has_attention = True
            decoders: list[str] = []
            for fn in definitions["functions"]:
                attributes: Document = fn.get("attributes", {})
                if "decoder.dialect" in attributes:
                    decoders.append(fn["symbol"])
                    attributes.pop("reference", None)
                if attributes.get("interchange") == "proofline.gguf.v1":
                    for term in fn["terms"]:
                        if term.get("op") == "gguf.generate":
                            term["attributes"].pop("gguf.path", None)
            frontend: str = str(program.get("attributes", {}).get("frontend", ""))
            if frontend == "trace":
                _canonical_trace_storage(definitions)
            return cls(
                encoded,
                _revision("semantic", definitions),
                tuple(decoders),
                frontend,
                has_attention,
            )
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{label}: invalid semantic image: {exc}") from exc


@dataclass(frozen=True, init=False, eq=False)
class SemanticInput:
    """An owned semantic image and one entry binding, independent of the target.

    The revision identifies the saved definitions. Binding a new request or
    swapping hardware keeps that identity. Accessors return caller-owned data;
    prepared native projections live as long as this object.
    """

    _definitions: _Definitions
    _options: bytes
    entry: str

    def __init__(
        self,
        image: SemanticInput | Mapping[str, Any] | str | Path,
        entry: str | None = None,
        inputs: LinkFacts | None = None,
        members: LinkFacts | None = None,
        bindings: LinkFacts | None = None,
    ) -> None:
        # Keep the immutable definitions, but never copy the previous binding's
        # cached native graph, decoder geometry or normalized linkage.
        definitions: _Definitions
        options: Document
        if isinstance(image, SemanticInput):
            definitions = image._definitions
            options = image.options
        else:
            definitions = _Definitions.read(image)
            options = {"entry": "", "inputs": {}, "members": {}, "bindings": {}}
        if entry is not None:
            options["entry"] = entry
        for key, value in (
            ("inputs", inputs),
            ("members", members),
            ("bindings", bindings),
        ):
            if value is not None:
                options[key] = _facts(value)
        object.__setattr__(self, "_definitions", definitions)
        object.__setattr__(self, "entry", options["entry"])
        object.__setattr__(self, "_options", _snapshot(options))

    @classmethod
    def coerce(
        cls,
        value: SemanticInput | Mapping[str, Any] | Path | str,
        *,
        entry: str | None = None,
        inputs: LinkFacts | None = None,
        members: LinkFacts | None = None,
        bindings: LinkFacts | None = None,
    ) -> SemanticInput:
        if (
            isinstance(value, cls)
            and entry is None
            and inputs is None
            and members is None
            and bindings is None
        ):
            return value
        return cls(
            value, entry=entry, inputs=inputs, members=members, bindings=bindings
        )

    @property
    def revision(self) -> str:
        return self._definitions.revision

    @property
    def frontend(self) -> str:
        """Source dialect, without rematerializing the program."""
        return self._definitions.frontend

    @property
    def is_decoder(self) -> bool:
        return any(
            not self.entry or symbol == self.entry or symbol.endswith("." + self.entry)
            for symbol in self._definitions.decoders
        )

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # Prepared projections are process-local. Send just the two immutable
        # snapshots to a worker, regardless of which queries already ran.
        options: Document = self.options
        return type(self), (
            self.document,
            self.entry,
            options["inputs"],
            options["members"],
            options["bindings"],
        )

    def __repr__(self) -> str:
        return f"SemanticInput(entry={self.entry!r}, revision={self.revision!r})"

    @property
    def document(self) -> Document:
        return json.loads(self._definitions.image)

    @property
    def options(self) -> Document:
        return json.loads(self._options)

    @property
    def link_options(self) -> Document:
        """Effective linkage, including token inputs inferred by the native decoder.

        Keep options as declared for rebinding: switching entry must not carry
        another model's implicit token signature into the new graph.
        """
        options: Document = self.options
        if not options["inputs"] and self._definitions.has_attention:
            inferred: Document = self.graph.inferred_inputs
            if inferred:
                options["inputs"] = inferred
        return options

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

        normalized: Document = normalize_link(self.link_options)
        return _revision("binding", normalized)

    def workload_revision(
        self,
        *,
        batch_size: int = 1,
        prompt_len: int = 1,
        context_len: int | None = None,
        **flags: Any,
    ) -> str:
        """An invocation identity for matching observations to predictions."""
        return workload_revision(
            self.revision,
            self.binding_revision,
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
            **flags,
        )

    def bind(
        self,
        *,
        entry: str | None = None,
        inputs: LinkFacts | None = None,
        members: LinkFacts | None = None,
        bindings: LinkFacts | None = None,
    ) -> SemanticInput:
        """Replace only the supplied groups of linkage facts."""
        return SemanticInput.coerce(
            self, entry=entry, inputs=inputs, members=members, bindings=bindings
        )

    def link(self) -> Document:
        from proofline.source import from_ir

        return from_ir(self.document, stage="link", **self.link_options)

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
            raise ValueError(
                "This query requires a decoder semantic entry; select a causal decoder or compile --from llm"
            )
        return decoder_config(self.model)

    @cached_property
    def graph(self) -> Program:
        from proofline._native.semantic_graph import Program

        return Program(self.document, self.options)

    def sites(
        self,
        *,
        batch_size: int = 1,
        prompt_len: int = 1,
        context_len: int | None = None,
        training: bool = False,
    ) -> list[Document]:
        from proofline.graph.semantic import semantic_sites

        return semantic_sites(
            self,
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
            training=training,
        )

    def dag(
        self,
        dtype: str,
        *,
        batch_size: int = 1,
        prompt_len: int = 1,
        context_len: int | None = None,
        training: bool = False,
        input_requires_grad: bool | Sequence[bool] | None = None,
    ) -> ComputeDAG:
        from proofline.graph.semantic import semantic_dag

        return semantic_dag(
            self,
            dtype,
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
            training=training,
            input_requires_grad=input_requires_grad,
        )

    def identity(self, constraints: ConstraintIR) -> dict[str, str]:
        return {
            "semantic_revision": self.revision,
            "binding_revision": self.binding_revision,
            "constraint_revision": constraints.revision(),
        }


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
    from proofline.hardware.constraints import (
        ConstraintIR,
        _host_device,
        host_configuration,
    )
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
            raise ValueError(
                f"num_gpus={count} conflicts with fleet of {selected.count} devices"
            )
    price: float = 0.0 if isinstance(target, ConstraintIR) else selected.gpu.hourly_usd
    if hourly_usd is not None:
        price = strict_float(hourly_usd, "hourly_usd", min_val=0)
    ir: ConstraintIR = selected.gpu.constraint_ir()
    with use_config(host_configuration(selected)):
        gpu: GPU = (
            selected.gpu
            if price == selected.gpu.hourly_usd
            else _host_device(ir, hourly_usd=price)
        )
        yield BoundTarget(gpu, ir, count, price)
