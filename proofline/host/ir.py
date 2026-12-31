"""Shared model and machine boundaries for portable analysis and execution."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._revision import revision as _revision
from proofline.host.documents import read_json
from proofline.host.workload import WorkloadAxes

if TYPE_CHECKING:
    from proofline._native.semantic_graph import Program
    from proofline._native.serving_ir import Model
    from proofline.graph.ir import ComputeDAG
    from proofline.graph.onnx import OnnxGraph
    from proofline.graph.trace import TraceResult
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.serving.gguf import GGUFSnapshot
    from proofline.serving.models import LLMConfig

LinkFacts: TypeAlias = Mapping[str, Any] | Sequence[str]
Document: TypeAlias = dict[str, Any]


def _snapshot(data: Any) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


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
            **WorkloadAxes(batch_size, prompt_len, context_len).symbols(),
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
            # Most attributes describe shapes and operator policy, often
            # dozens per site. Only order fields which can introduce roots.
            for field in sorted(
                k for k in attrs if "root" in k or k == "trace.external_inputs"
            ):
                value: str = attrs[field]
                if value in ("()", "[]", "{}"):
                    continue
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
    def read(
        cls, image: Mapping[str, Any] | str | Path, *, owned: bool = False
    ) -> _Definitions:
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
            # A reader gives up its private parse tree once the wire bytes
            # have been frozen. Only caller-owned dictionaries need a copy.
            private: bool = isinstance(program, dict) and (owned or path is not None)
            definitions: Document
            if bare:
                definitions = (
                    dict(program) if private else json.loads(_snapshot(program))
                )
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
            if not bare:
                # The full image is already a snapshot. Reuse those bytes
                # instead of encoding a potentially large program twice.
                definitions = (
                    dict(program) if private else json.loads(encoded)["program"]
                )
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


_UNBOUND: bytes = _snapshot({"entry": "", "inputs": {}, "members": {}, "bindings": {}})


@dataclass(frozen=True)
class _Observation:
    """A taken path already in memory. Materialize source.v1 only for exchange."""

    trace: ComputeDAG | TraceResult

    @cached_property
    def definitions(self) -> _Definitions:
        from proofline.source import from_trace

        return _Definitions.read(from_trace(self.trace), owned=True)


@dataclass(frozen=True, init=False, eq=False)
class SemanticInput:
    """An owned semantic image and one entry binding, independent of the target.

    The revision identifies the saved definitions. Binding a new request or
    swapping hardware keeps that identity. Accessors return caller-owned data;
    prepared native projections live as long as this object.
    """

    _source: _Definitions | _Observation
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
        definitions: _Definitions | _Observation
        options: Document
        if isinstance(image, SemanticInput):
            definitions = image._source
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
        object.__setattr__(self, "_source", definitions)
        object.__setattr__(self, "entry", options["entry"])
        object.__setattr__(self, "_options", _snapshot(options))

    @classmethod
    def _unbound(cls, source: _Definitions | _Observation) -> SemanticInput:
        subject: SemanticInput = cls.__new__(cls)
        object.__setattr__(subject, "_source", source)
        object.__setattr__(subject, "_options", _UNBOUND)
        object.__setattr__(subject, "entry", "")
        return subject

    @classmethod
    def _from_trace(cls, trace: ComputeDAG | TraceResult) -> SemanticInput:
        """Take ownership of an observation, including its partial-path diagnostics."""
        return cls._unbound(_Observation(trace))

    @classmethod
    def _from_interchange(
        cls, image: Document, projection: OnnxGraph | GGUFSnapshot
    ) -> SemanticInput:
        """Adopt both products of a file reader without parsing its own output."""
        subject: SemanticInput = cls._unbound(_Definitions.read(image, owned=True))
        object.__setattr__(subject, "_interchange", projection)
        return subject

    @cached_property
    def _interchange(self) -> OnnxGraph | GGUFSnapshot:
        from proofline.host.interchange import project_interchange

        return project_interchange(self)

    @property
    def _definitions(self) -> _Definitions:
        source: _Definitions | _Observation = self._source
        return source if isinstance(source, _Definitions) else source.definitions

    @property
    def _trace(self) -> ComputeDAG | TraceResult | None:
        # A rebind changes linkage: only the original signature can reuse the
        # observed graph. Other signatures link the same saved definitions.
        if isinstance(self._source, _Observation) and self._options == _UNBOUND:
            return self._source.trace
        return None

    @cached_property
    def _observation(self) -> ComputeDAG | None:
        """Original ordered observation, shared read-only by its projections."""
        if self.frontend != "trace" or self._options != _UNBOUND:
            return None
        from proofline.graph.trace import CompleteTrace, PartialTrace

        trace: ComputeDAG | TraceResult | None = self._trace
        if trace is None:
            from proofline.graph.semantic import restore_observation

            return restore_observation(self)
        if isinstance(trace, CompleteTrace):
            return trace.graph
        if isinstance(trace, PartialTrace):
            return trace.prefix
        return trace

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
        return (
            "trace" if isinstance(self._source, _Observation) else self._source.frontend
        )

    @property
    def is_decoder(self) -> bool:
        if isinstance(self._source, _Observation):
            return False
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

    def site_revision(
        self,
        region: int,
        dtype: str,
        *,
        batch_size: int = 1,
        prompt_len: int = 1,
        context_len: int | None = None,
        training: bool = False,
    ) -> str:
        """One resolved site and storage format, not a whole graph or a launch plan."""
        from proofline._utils import strict_int

        if not isinstance(dtype, str) or not dtype.strip():
            raise ValueError("A site revision requires a resolved dtype")
        axes = WorkloadAxes(batch_size, prompt_len, context_len)
        return self.workload_revision(
            region=strict_int(region, "region", min_val=0),
            dtype=dtype,
            **axes.options(training=training),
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

        trace: ComputeDAG | TraceResult | None = self._trace
        if trace is not None:
            return Program.from_trace(trace)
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
    target: str | GPU | DeviceSelection | ConstraintIR | BoundTarget | None,
    *,
    num_gpus: int | None = None,
    hourly_usd: float | None = None,
) -> Iterator[BoundTarget]:
    """Bind the physical snapshot and its formats, including a retained offer."""
    from proofline._utils import strict_float, strict_int
    from proofline.config import settings, use_config
    from proofline.hardware.constraints import _host_device, host_configuration
    from proofline.hardware.devices import DeviceSelection

    if isinstance(target, BoundTarget):
        # A caller may retain the quote after leaving its acquisition scope.
        # Re-enter the vocabulary even when all other facts are unchanged.
        offer: BoundTarget = target
    else:
        selector: str | GPU | DeviceSelection | ConstraintIR = (
            settings("analysis")["gpu"] if target is None else target
        )
        try:
            selected: DeviceSelection = DeviceSelection.resolve(selector).pinned()
        except KeyError as exc:
            raise ValueError(exc.args[0]) from exc
        device: GPU = selected.gpu
        ir: ConstraintIR = device.constraint_ir()
        offer = BoundTarget(device, ir, selected.count, device.hourly_usd)

    count: int = offer.count
    if num_gpus is not None:
        count = strict_int(num_gpus, "num_gpus", min_val=1)
        if offer.count > 1 and count != offer.count:
            raise ValueError(
                f"num_gpus={count} conflicts with fleet of {offer.count} devices"
            )
    price: float = offer.hourly_usd
    if hourly_usd is not None:
        price = strict_float(hourly_usd, "hourly_usd", min_val=0)
    if count != offer.count or price != offer.hourly_usd:
        quoted: GPU = (
            offer.gpu
            if price == offer.hourly_usd
            else _host_device(offer.constraints, hourly_usd=price)
        )
        offer = BoundTarget(quoted, offer.constraints, count, price)
    with use_config(host_configuration(offer.constraints)):
        yield offer
