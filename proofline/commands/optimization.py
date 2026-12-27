"""Shared selector and capability binding for interactive optimization studies."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn

    from proofline.experiments.autoloop import OptimizationSession
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU
    from proofline.host.ir import SemanticInput


def _baseline_spec_source_sha256(spec: str) -> str | None:
    """Hash backing source file when a model spec points to `<path.py>:<symbol>` (including constructor kwargs with `:`)."""
    import hashlib

    from proofline.host.models import _split_spec_and_call
    from proofline.host.targets import resolve_target

    s: str = resolve_target(str(spec or "").strip(), None).spec
    if not s:
        return None
    file_part: str
    try:
        file_part, _, _, _, _ = _split_spec_and_call(s)
    except Exception:
        if ":" not in s:
            return None
        file_part = s.split("(", 1)[0].rsplit(":", 1)[0].strip()
    if file_part and os.path.isfile(file_part):
        try:
            with open(file_part, "rb") as _fh:
                return hashlib.sha256(_fh.read()).hexdigest()[:24]
        except OSError:
            return None
    return None


def prepare_baseline(
    selector: str, inputs: str, dtype: str
) -> tuple[str, nn.Module, Any]:
    """The analytical selector needs only tensor metadata, not initialized weights."""
    from proofline.host.models import _instantiate_model, parse_input_spec

    example: Any = parse_input_spec(inputs, default_dtype=dtype)
    label, model = _instantiate_model(selector, meta_init=True)
    return label, model, example


def evaluate_trial(
    session: OptimizationSession,
    candidate_id: str,
    candidate: str | SemanticInput,
    *,
    baseline: str | None,
    input_spec: str | None,
    linkage: set[str],
    gpu_override: GPU | ConstraintIR | str | None,
    seed: int,
    dtype: str | None = None,
    eval_mode: bool | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Resolve the saved target before any model constructors run."""
    from proofline.host.ir import physical

    target: GPU = session._gpu(gpu_override)
    cfg: dict[str, Any] = session.state["config"]
    if eval_mode is not None and eval_mode != cfg["eval_mode"]:
        raise ValueError(
            f"session_eval eval_mode={eval_mode!r} conflicts with session eval_mode={cfg['eval_mode']!r}"
        )
    with physical(target) as device:
        if dtype is not None and device.constraints.canonical_format(
            dtype
        ) != device.constraints.canonical_format(cfg["dtype"]):
            raise ValueError(
                f"session_eval dtype {dtype!r} conflicts with session dtype {cfg['dtype']!r}"
            )
        if isinstance(candidate, str):
            from torch import nn

            from proofline.commands.runtime import live_calls

            if baseline is None or input_spec is None:
                raise ValueError("A module session requires baseline and input_spec")
            left, right = live_calls(
                baseline,
                candidate,
                input_spec,
                dtype=cfg["dtype"],
                seed=seed,
                expected_baseline=session.state["baseline"]["label"],
            )
            if not isinstance(left.model, nn.Module) or not isinstance(
                right.model, nn.Module
            ):
                raise TypeError("Optimization sessions require module factories")
            return session.evaluate_candidate(
                candidate_id,
                right.model,
                baseline_model=left.model,
                example_input=left.inputs,
                baseline_source_sha256=_baseline_spec_source_sha256(baseline),
                gpu_override=target,
                seed=seed,
                **options,
            )
        saved: SemanticInput | None = session.semantic_baseline
        if saved is None:
            raise ValueError("Semantic candidate requires an IR session")
        trial: SemanticInput = candidate.bind(
            **{k: v for k, v in saved.options.items() if k not in linkage}
        )
        return session.evaluate_candidate(
            candidate_id, trial, gpu_override=target, seed=seed, **options
        )
