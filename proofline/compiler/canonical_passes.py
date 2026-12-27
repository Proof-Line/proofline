"""Bind the active costing policy and restore public records after native planning."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from proofline._native import canonical as native
from proofline._native import recipes, silicon
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy
from proofline.config import current_config, settings
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.operator_policy import attention_accounting
from proofline.graph.output_mapping import remap_outputs
from proofline.graph.stages import default_gpu
from proofline.graph.trace import require_complete_dag
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.hardware.microarch import _compile_policy
from proofline.semantics import Region, capture_dag


@dataclass(frozen=True, slots=True)
class CanonicalModel:
    hardware: silicon.Policy
    attention: recipes.AttentionAccounting
    element_bytes: float
    fast_bytes: float
    gradient_ratio: float
    already_fused: bool
    eval_mode: bool


class Label(NamedTuple):
    name: str
    kind: str
    attrs: dict[str, Any]


class Projection(NamedTuple):
    stages: list[OpNode]
    stats: dict[str, int | float]
    source_to_stage: dict[int, int]
    stage_of: dict[int, int]
    input_bytes: float
    parameter_bytes: float

    def notes(self, original: dict[str, Any]) -> dict[str, Any]:
        return {
            **remap_outputs(original, self.source_to_stage),
            "is_canonical": True,
            "is_stage_fused": True,
            "stage_by_raw_id": self.stage_of,
            "raw_nodes": len(self.stage_of),
            "fused_stages": len(self.stages),
        }


def canonical_nodes(
    nodes: list[OpNode],
    device: GPU,
    b_elem: float,
    policy: RewritePolicy,
    *,
    region: Region,
    eval_mode: bool = False,
    already_fused: bool = False,
    inputs: Mapping[int, int] | None = None,
    parameters: Mapping[int, int] | None = None,
) -> Projection:
    """One native request owns graph rewrites, cost projection and stage formation."""
    model: CanonicalModel = CanonicalModel(
        current_config().memoize(_compile_policy),
        attention_accounting(),
        b_elem,
        max(device.sram_bytes, device.sm_sram_bytes),
        settings("graph")["sdpa_backward_ratio"],
        already_fused,
        eval_mode,
    )
    return Projection(*native.project(region, nodes, policy, model, inputs, parameters, Label, OpNode))


def canonicalize_dag(
    dag: ComputeDAG,
    device: GPU | None = None,
    *,
    rewrite_policy: str | None = None,
) -> ComputeDAG:
    """Canonicalize an already-built ComputeDAG (associative chains + sibling projections + stage fusion)."""
    require_complete_dag(dag)
    if dag.notes.get("is_canonical"):
        return dag
    g: GPU = device or default_gpu()
    # Rewrites introduce intermediates, so use the activation width of an
    # already projected DAG, or the execution width for a live trace.
    b_elem: float = (
        dag.notes["physical_storage"][1]
        if "physical_storage" in dag.notes
        else dag.notes.get("trace_width") or max(1, math.ceil(dtype_bytes(dag.dtype)))
    )
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    projection: Projection = canonical_nodes(
        dag.nodes, g, b_elem, policy, region=capture_dag(dag),
        already_fused=bool(dag.notes.get("is_stage_fused")),
    )
    return ComputeDAG(
        name=dag.name,
        nodes=projection.stages,
        dtype=dag.dtype,
        param_bytes=dag.param_bytes,
        input_bytes=dag.input_bytes,
        output_bytes=dag.output_bytes,
        notes={
            **projection.notes(dag.notes),
            "rewrite_policy": policy.name,
            "canonical_stats": {**projection.stats, "canonical_stages": len(projection.stages)},
        },
    )


def evaluate_canonical_bounds(
    g_star: ComputeDAG,
    device: GPU,
    phase: str = "forward",
) -> dict[str, Any]:
    """Evaluate implementation-invariant persistent-kernel floor and optimal stage floor on `G*`.

    Key invariance guarantee:
      - `W_opt_flops`: total canonical FLOPs after zero/identity elimination, CSE/LICM, DCE, and associative DP.
      - `Q_opt_min_bytes`: boundary compulsory I/O (`input + output + live_params`) bounded below by
        any single fused stage's Hong-Kung SRAM spill (`max_i Q_hk(i)`), completely independent of
        how many intermediate stages an unfused implementation wrote to HBM.
      - `S_persistent`: 1 persistent kernel launch for forward (2 for train), completely independent of
        how many unfused eager kernels an implementation launched.
    """
    from proofline.graph.bounds import compile_dag

    canon: ComputeDAG = canonicalize_dag(g_star, device=device)
    return {
        **compile_dag(canon).evaluate_canonical(device, phase),
        "canonical_dag": canon,
        "canonical_stats": canon.notes.get("canonical_stats", {}),
    }
