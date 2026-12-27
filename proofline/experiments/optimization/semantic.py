"""Portable AutoLoop workload binding and the two projections consumed by the loop."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from proofline.experiments.optimization.memory import _estimate_dag_peak_mem_mb
from proofline.experiments.optimization.runtime import _strict_int
from proofline.graph.ir import ComputeDAG
from proofline.graph.stage_checks import check_dag
from proofline.graph.trace import require_complete_report
from proofline.hardware.devices import GPU, _dtype_key
from proofline.host.ir import SemanticInput


@dataclass(frozen=True, slots=True)
class Invocation:
    """One request shared by the baseline, all rewrites and the actual benchmark."""

    batch_size: int = 1
    prompt_len: int = 1
    context_len: int | None = None

    def __post_init__(self) -> None:
        _strict_int(self.batch_size, "batch_size", min_val=1)
        _strict_int(self.prompt_len, "prompt_len", min_val=1)
        if self.context_len is not None:
            _strict_int(self.context_len, "context_len", min_val=1)

    def options(self) -> dict[str, Any]:
        return asdict(self)

    def interface(self, subject: SemanticInput, dtype: str, eval_mode: bool) -> dict[str, Any]:
        """Only compare call boundaries. Rewrites may rename or replace all internal state."""
        dims: dict[str, int] = {
            "B": self.batch_size, "T": self.prompt_len, "S": self.context_len or self.prompt_len,
        }

        def signature(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            return [{"shape": list(value["shape"]), "dtype": _dtype_key(value.get("dtype") or dtype)}
                    for value in values]

        if subject.is_decoder:
            inputs = [{"shape": [self.batch_size, self.prompt_len], "dtype": "int64"}]
            outputs = [{"shape": [self.batch_size, self.prompt_len, subject.decoder().vocab_size],
                        "dtype": _dtype_key(dtype)}]
        else:
            inputs = signature(subject.graph.arguments(dims))
            outputs = signature(subject.graph.outputs(dims))
        return {
            "schema": "proofline.autoloop.interface.v1",
            "inputs": inputs, "outputs": outputs, "invocation": self.options(),
            "dtype_canonical": _dtype_key(dtype), "eval_mode": eval_mode,
        }

    def analysis(
        self, subject: SemanticInput, gpu: GPU, dtype: str, eval_mode: bool,
    ) -> dict[str, Any]:
        dag: ComputeDAG = subject.dag(dtype, training=not eval_mode, **self.options())
        _, report = check_dag(dag, gpu, dtype=dtype, include_dequant=True)
        require_complete_report(report)
        report.update(subject.identity(gpu.constraint_ir()))
        report["workload_identity"] = self.interface(subject, dtype, eval_mode)
        report["peak_mem_MB"] = _estimate_dag_peak_mem_mb(dag, include_saved_activations=not eval_mode)
        return report

    def plan(
        self, subject: SemanticInput, gpu: GPU, dtype: str, eval_mode: bool,
        *, memory_budget_mb: float | None = None, max_regs_per_thread: int | None = None,
    ) -> dict[str, Any]:
        from proofline.compiler.semantic import optimize_ir

        options: dict[str, Any] = self.options()
        if max_regs_per_thread is not None:
            options["max_regs_per_thread"] = max_regs_per_thread
        if not eval_mode and memory_budget_mb is not None:
            options["memory_budget_mb"] = memory_budget_mb
        return optimize_ir(
            subject, target=gpu.constraint_ir(), dtype=dtype, depth="kernel",
            eval_mode=eval_mode, include_backward=not eval_mode, **options,
        )


def as_subject(value: object) -> SemanticInput | None:
    if isinstance(value, (SemanticInput, Path)) or (
        isinstance(value, Mapping) and (
            value.get("schema") == "proofline.source.v1" or ("models" in value and "functions" in value)
        )
    ):
        return SemanticInput.coerce(value)
    return None


def candidate_spec(
    candidate: Mapping[str, Any] | SemanticInput | Path, *, baseline: SemanticInput | None = None,
) -> Mapping[str, Any]:
    """Accept an image directly or a named candidate carrying its own linkage facts."""
    subject: SemanticInput | None = as_subject(candidate)
    if subject is not None:
        if baseline is not None and not isinstance(candidate, SemanticInput):
            subject = SemanticInput(subject.document, **baseline.options)
        return {"model": subject}
    if not isinstance(candidate, Mapping):
        raise ValueError(f"candidate must be a mapping or SemanticInput, got {type(candidate).__name__}")
    raw: object = candidate.get("ir", candidate.get("model"))
    if "ir" in candidate and "model" in candidate:
        raise ValueError("A candidate specifies either ir or model")
    if "ir" in candidate and isinstance(raw, str):
        raw = Path(raw)
    subject = as_subject(raw)
    if subject is None:
        if "ir" in candidate:
            raise ValueError("Expected a candidate Semantic IR document or path")
        return candidate
    options: dict[str, Any] = (
        baseline.options if baseline is not None and not isinstance(raw, SemanticInput) else {}
    )
    for key in ("entry", "inputs", "members", "bindings"):
        if key in candidate:
            options[key] = candidate[key]
    return {**candidate, "model": subject.bind(**options) if options else subject}


def binding_revision(subject: SemanticInput) -> str:
    """The program revision deliberately excludes the selected entry and caller bindings."""
    payload: bytes = json.dumps([subject.revision, subject.options], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def snapshot(subject: SemanticInput) -> dict[str, Any]:
    return {
        "semantic_revision": subject.revision, "binding_revision": binding_revision(subject),
        "semantic_ir": subject.document, "semantic_options": subject.options,
    }


def restore(baseline: Mapping[str, Any]) -> SemanticInput:
    subject: SemanticInput = SemanticInput(baseline["semantic_ir"], **baseline["semantic_options"])
    if subject.revision != baseline.get("semantic_revision") or binding_revision(subject) != baseline.get("binding_revision"):
        raise ValueError("Persisted AutoLoop semantic_revision or binding_revision mismatch")
    return subject
