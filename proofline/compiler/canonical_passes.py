"""Bind the active costing policy and restore public records after native planning."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, NamedTuple

from proofline._native import canonical as native
from proofline._native import recipes, silicon
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy
from proofline.compiler.value_numbering import Numbered, number_values
from proofline.config import current_config, settings
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.operator_policy import attention_accounting
from proofline.graph.output_mapping import remap_outputs
from proofline.graph.references import expand_references
from proofline.graph.trace import require_complete_dag
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.hardware.formats import NumericFormat, format_spec
from proofline.hardware.microarch import _compile_policy
from proofline.host.ir import physical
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
    inputs: Mapping[int, float] | None = None,
    parameters: Mapping[int, float] | None = None,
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
    return Projection(
        *native.project(region, nodes, policy, model, inputs, parameters, Label, OpNode)
    )


def _live_gradients(numbered: Numbered, projection: Projection) -> tuple[float, float]:
    """Only differentiable, live storage participates in reverse boundary traffic."""
    graph: ComputeDAG = numbered.graph
    if numbered.inputs is None or numbered.parameters is None:
        return graph.diff_input_bytes, graph.trainable_param_bytes
    if not graph.diff_output_bytes:
        return 0.0, 0.0
    inputs: set[int] = set()
    trainable: set[int] = set()
    for node in graph.nodes:
        if node.id not in projection.source_to_stage:
            continue
        attrs: dict[str, Any] = node.attrs
        for base, active in zip(
            attrs["in_base_vns"], attrs.get("operand_carries_grad", ())
        ):
            if active and base in numbered.inputs:
                inputs.add(base)
            if active and base in numbered.parameters:
                trainable.add(base)
    return (
        sum(numbered.inputs[key] for key in inputs),
        min(
            projection.parameter_bytes,
            sum(numbered.parameters[key] for key in trainable),
        ),
    )


def canonicalize_dag(
    dag: ComputeDAG,
    device: GPU | ConstraintIR | str | None = None,
    *,
    rewrite_policy: str | None = None,
    eval_mode: bool | None = None,
    decompose_refs: bool = True,
) -> ComputeDAG:
    """Canonicalize an already-built ComputeDAG (associative chains + sibling projections + stage fusion)."""
    require_complete_dag(dag)
    if dag.notes.get("is_canonical"):
        return dag
    with physical(device, num_gpus=1) as bound:
        policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
        numbered: Numbered = number_values(
            expand_references(dag) if decompose_refs else dag, policy
        )
        graph: ComputeDAG = numbered.graph
        projection: Projection = canonical_nodes(
            graph.nodes,
            bound.gpu,
            activation_width(graph),
            policy,
            region=capture_dag(graph),
            already_fused=bool(graph.notes.get("is_stage_fused")),
            eval_mode=graph.notes.get("eval_mode", False)
            if eval_mode is None
            else eval_mode,
            inputs=numbered.inputs,
            parameters=numbered.parameters,
        )
    diff_inputs, trainable = _live_gradients(numbered, projection)
    return ComputeDAG(
        name=graph.name,
        diff_input_bytes=diff_inputs,
        trainable_param_bytes=trainable,
        diff_output_bytes=graph.diff_output_bytes,
        # Stages and trace notes carry nested editable frontend metadata.
        # Keep the borrowed semantic image immutable after results escape.
        nodes=deepcopy(projection.stages),
        dtype=graph.dtype,
        param_bytes=graph.param_bytes
        if numbered.parameters is None
        else projection.parameter_bytes,
        input_bytes=graph.input_bytes
        if numbered.inputs is None
        else projection.input_bytes,
        output_bytes=graph.output_bytes,
        notes={
            **deepcopy(projection.notes(graph.notes)),
            "rewrite_policy": policy.name,
            "canonical_stats": {
                **numbered.stats,
                **projection.stats,
                "canonical_stages": len(projection.stages),
            },
        },
    )


def activation_width(dag: ComputeDAG) -> float:
    # Rewrites introduce intermediates, so use the activation width of an
    # already projected DAG, or the execution width for a live trace.
    if "physical_storage" in dag.notes:
        return dag.notes["physical_storage"][1]
    if dag.notes.get("trace_width"):
        return dag.notes["trace_width"]
    spec: NumericFormat | None = format_spec(dag.dtype)
    return spec.activation_bytes if spec is not None else dtype_bytes(dag.dtype)


def evaluate_canonical_bounds(
    g_star: ComputeDAG,
    device: GPU | ConstraintIR | str,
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

    with physical(device, num_gpus=1) as bound:
        canon: ComputeDAG = canonicalize_dag(g_star, device=bound.gpu)
        return {
            **compile_dag(canon).evaluate_canonical(bound.gpu, phase),
            "canonical_dag": canon,
            "canonical_stats": canon.notes.get("canonical_stats", {}),
        }
