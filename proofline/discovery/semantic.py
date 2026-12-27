"""Discover algebraic alternatives directly from linked semantic definitions."""

from __future__ import annotations

import ast
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._utils import strict_bool, strict_int
from proofline.config import effective_settings
from proofline.host.ir import BoundTarget, SemanticInput, physical
from proofline.host.regions import Site, all_sites, select_site

if TYPE_CHECKING:
    from proofline._native.semantic_search import Projection, Space
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU

Report = dict[str, Any]


def _discover_monoid(
    expression: str,
    dims: dict[str, int],
    gpu: GPU,
    *,
    dtype: str,
    max_rel_error: float | None,
    input_scale: float,
    verify_z3: bool,
    verify_cpu: bool,
    emit_triton: bool,
    block_r: int | None,
    block_out: int | None,
    split_axis: bool,
    emit_backward_remat: bool,
    out_path: str | None,
) -> dict[str, Any]:
    from proofline.discovery.monoid_synth import discover_online_algorithm

    rep: dict[str, Any] = discover_online_algorithm(
        expression,
        dims,
        gpu,
        dtype=dtype,
        max_rel_error=max_rel_error,
        input_scale=input_scale,
        verify_z3=verify_z3,
        verify_cpu=verify_cpu,
    )
    if (emit_triton or out_path is not None) and rep["exact_monoid_found"]:
        from proofline.discovery.monoid_triton_emit import emit_monoid_triton_kernel

        rep["triton_emit"] = emit_monoid_triton_kernel(
            rep,
            gpu,
            dtype=dtype,
            block_r=block_r,
            block_out=block_out,
            split_axis=split_axis,
            emit_backward_remat=emit_backward_remat,
            verify_cpu=verify_cpu,
        )
        if out_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(rep["triton_emit"]["code"])
    return rep
