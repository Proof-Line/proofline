"""Portable AutoLoop workload binding and the two projections consumed by the loop."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from proofline.compiler.optimization_input import OptimizationInput
from proofline.experiments.optimization.memory import _estimate_dag_peak_mem_mb
from proofline.experiments.optimization.runtime import _strict_int
from proofline.graph.ir import ComputeDAG
from proofline.graph.semantic import read_dag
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

    def identity(
        self, subject: SemanticInput, dtype: str, eval_mode: bool
    ) -> dict[str, str]:
        return {
            "semantic_revision": subject.revision,
            "binding_revision": subject.binding_revision,
            "workload_revision": subject.workload_revision(
                **self.options(),
                dtype=_dtype_key(dtype),
                eval_mode=eval_mode,
            ),
        }

    def interface(
        self,
        subject: SemanticInput,
        dtype: str,
        eval_mode: bool,
        *,
        ports: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Compare call boundaries, including cached inputs and the actual logits extent."""
        from proofline.graph.semantic import dimensions
        from proofline.hardware.formats import NumericFormat, format_spec, trace_format

        if ports is None:
            # A reload needs only the public ports. Ranking reuses the already
            # projected DAG instead of rebuilding a decoder per boundary.
            axes: dict[str, float] = dimensions(
                **self.options(), training=not eval_mode
            )
            ports = {
                "inputs": subject.graph.arguments(axes),
                "outputs": subject.graph.outputs(axes),
            }
        fmt: NumericFormat | None = format_spec(dtype)
        default: str = fmt.trace_dtype if fmt and fmt.packed else dtype

        def signature(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "shape": list(value["shape"]),
                    "dtype": trace_format(value["dtype"]) if value.get("dtype") else _dtype_key(default),
                }
                for value in values
            ]

        return {
            "schema": "proofline.autoloop.interface.v1",
            "inputs": signature(ports["inputs"]),
            "outputs": signature(ports["outputs"]),
            "invocation": self.options(),
            "dtype_canonical": _dtype_key(dtype),
            "eval_mode": eval_mode,
        }

    def analysis(
        self,
        subject: SemanticInput,
        gpu: GPU,
        dtype: str,
        eval_mode: bool,
    ) -> dict[str, Any]:
        dag: ComputeDAG = read_dag(subject, dtype, training=not eval_mode, **self.options())
        _, report = check_dag(dag, gpu, dtype=dtype, include_dequant=True)
        require_complete_report(report)
        report.update(
            self.identity(subject, dtype, eval_mode),
            constraint_revision=gpu.constraint_ir().revision(),
        )
        report["workload_identity"] = self.interface(
            subject,
            dtype,
            eval_mode,
            ports=dag.notes["semantic_interface"],
        )
        report["peak_mem_MB"] = _estimate_dag_peak_mem_mb(
            dag, include_saved_activations=not eval_mode
        )
        return report

    def plan(
        self,
        source: OptimizationInput,
        gpu: GPU,
        dtype: str,
        eval_mode: bool,
        *,
        include_source_plan: bool = False,
        memory_budget_mb: float | None = None,
        max_regs_per_thread: int | None = None,
    ) -> dict[str, Any]:
        from proofline.experiments.autoloop import optimize_module

        options: dict[str, Any] = self.options()
        if max_regs_per_thread is not None:
            options["max_regs_per_thread"] = max_regs_per_thread
        if not eval_mode and memory_budget_mb is not None:
            options["memory_budget_mb"] = memory_budget_mb
        return optimize_module(
            source,
            gpu=gpu.constraint_ir(),
            include_source_plan=include_source_plan,
            dtype=dtype,
            depth="kernel",
            eval_mode=eval_mode,
            include_backward=not eval_mode,
            **options,
        )


def as_subject(value: object) -> SemanticInput | None:
    if isinstance(value, (SemanticInput, Path)) or (
        isinstance(value, Mapping)
        and (
            value.get("schema") == "proofline.source.v1"
            or ("models" in value and "functions" in value)
        )
    ):
        return SemanticInput.coerce(value)
    return None


def candidate_spec(
    candidate: Mapping[str, Any] | SemanticInput | Path,
    *,
    baseline: SemanticInput | None = None,
) -> Mapping[str, Any]:
    """Accept an image directly or a named candidate carrying its own linkage facts."""
    subject: SemanticInput | None = as_subject(candidate)
    if subject is not None:
        if baseline is not None and not isinstance(candidate, SemanticInput):
            subject = subject.bind(**baseline.options)
        return {
            "model": subject,
            **(
                {"id": candidate["id"]}
                if isinstance(candidate, Mapping) and "id" in candidate
                else {}
            ),
        }
    if not isinstance(candidate, Mapping):
        raise ValueError(
            f"candidate must be a mapping or SemanticInput, got {type(candidate).__name__}"
        )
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
        baseline.options
        if baseline is not None and not isinstance(raw, SemanticInput)
        else {}
    )
    for key in ("entry", "inputs", "members", "bindings"):
        if key in candidate:
            options[key] = candidate[key]
    return {**candidate, "model": subject.bind(**options) if options else subject}


def snapshot(
    subject: SemanticInput, invocation: Invocation, dtype: str, eval_mode: bool
) -> dict[str, Any]:
    return {
        **invocation.identity(subject, dtype, eval_mode),
        "semantic_ir": subject.document,
        "semantic_options": subject.options,
    }


def restore(baseline: Mapping[str, Any]) -> SemanticInput:
    subject: SemanticInput = SemanticInput(
        baseline["semantic_ir"], **baseline["semantic_options"]
    )
    revision: str = subject.binding_revision
    if "workload_revision" not in baseline:
        # The first saved sessions hashed raw arguments together with the program.
        payload: bytes = json.dumps(
            [subject.revision, subject.options], sort_keys=True
        ).encode()
        revision = hashlib.sha256(payload).hexdigest()
    if subject.revision != baseline.get(
        "semantic_revision"
    ) or revision != baseline.get("binding_revision"):
        raise ValueError(
            "Persisted AutoLoop semantic_revision or binding_revision mismatch"
        )
    return subject


def runtime_baseline(workload: Mapping[str, Any]) -> dict[str, Any]:
    """The first measured pair pins baseline structure independently of rewrite labels."""
    return {
        key: workload[key]
        for key in (
            "baseline_class",
            "baseline_identity_kind",
            "baseline_param_count",
            "baseline_param_digest",
            "input_shape_digest",
            "input_layout_digest",
            "dtype_canonical",
            "eval_mode",
            "phase_scope",
        )
        if key in workload
    }


def external_pair(
    report: Mapping[str, Any],
    baseline: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind the two calls *after* validation of the raw paired protocol."""
    from proofline.experiments.measurement.replay_identity import semantic_differences
    from proofline.host.ir import workload_revision

    request: Invocation = Invocation(**cfg["invocation"])
    dtype: str = _dtype_key(cfg["dtype"])
    expected: dict[str, Any] = {
        **request.options(),
        "context_len": request.context_len or request.prompt_len,
        "constraint_revision": cfg["constraint_revision"],
        "eval_mode": cfg["eval_mode"],
        "dtype": dtype,
    }
    inputs: list[Any] = [
        item["shape"] for item in baseline.get("semantic_interface", baseline["workload_identity"])["inputs"]
    ]
    for side in ("baseline", "candidate"):
        run: Any = report.get(side)
        if not isinstance(run, Mapping):
            raise ValueError(f"missing semantic {side} identity")
        source: Mapping[str, Any] = baseline if side == "baseline" else run
        for key in ("semantic_revision", "binding_revision"):
            if not isinstance(source.get(key), str) or not source[key]:
                raise ValueError(f"missing {side}.{key}")
            expected[key] = source[key]
        expected["workload_revision"] = workload_revision(
            expected["semantic_revision"],
            expected["binding_revision"],
            **request.options(),
            dtype=dtype,
            eval_mode=cfg["eval_mode"],
        )
        differences: list[str] = semantic_differences(dict(report), expected, side)
        if differences:
            raise ValueError(f"different {side}." + ", ".join(differences))
        signature: Any = run.get("inputs")
        if not isinstance(signature, list) or not all(
            isinstance(item, Mapping) for item in signature
        ):
            raise ValueError(f"missing {side}.inputs")
        if [item.get("shape") for item in signature] != inputs or signature != report[
            "baseline"
        ]["inputs"]:
            raise ValueError(f"different {side}.inputs")
    trial: Mapping[str, Any] = report["candidate"]
    return {
        **{
            key: trial[key]
            for key in (
                "semantic_revision",
                "binding_revision",
                "workload_revision",
                "constraint_revision",
            )
        },
        "baseline_semantic_revision": baseline["semantic_revision"],
        "runtime_evidence": {
            "baseline": dict(report["baseline"]),
            "candidate": dict(trial),
            "phase_scope": "fwd",
            "seed": report.get("seed"),
        },
    }
