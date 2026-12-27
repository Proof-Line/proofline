"""One configuration drives aggregate, per-stage and traced attention charges."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.config import use_config
from proofline.graph.analytical import dag_from_op, operator_variables
from proofline.graph.ir import ComputeDAG
from proofline.graph.operator_policy import AttentionWork, attention_work


def test_repeated_operator_keeps_template_scope_and_explicit_boundary() -> None:
    config: dict[str, Any] = {
        "parameters": {"repeats": 1, "tokens": 7},
        "let": {"output_bytes": 0, "work": "tokens * 2"},
        "stages": [
            {
                "kind": "rescale",
                "label": "pass_${i}_n${tokens}",
                "repeat": "repeats",
                "W_fwd": "work + i",
                "Q_fwd": "tokens * element_bytes",
                "Q_hk_fwd": "Q_fwd + W_fwd",
                "Q_hk_bwd": "2*Q_hk_fwd",
                "W_bwd_dx": "i * W_fwd",
            }
        ],
    }
    with use_config({"catalogs": {"graph_ops": {"custom": config}}}):
        single: ComputeDAG = dag_from_op("custom")
        pair: ComputeDAG = dag_from_op("custom", repeats=2, tokens=11, dtype="bf16")
        facts: dict[str, float] = operator_variables(
            "custom", tokens=11, element_bytes=2
        )
        with pytest.raises(ValueError, match="rescale.repeat"):
            dag_from_op("custom", repeats=1.5)
        with pytest.raises(ValueError, match="unknown parameter"):
            dag_from_op("custom", unknown=1)
    assert single.input_bytes == 0
    assert single.nodes[0].name == "pass_0_n7"
    assert pair.nodes[1].name == "pass_1_n11"
    assert pair.nodes[0].W_fwd == facts["work"] == 22
    assert pair.nodes[0].tau_bwd == 0
    assert pair.nodes[1].W_bwd_dx == 23
    assert pair.nodes[1].Q_hk_bwd == 2 * (22 + 23)
    assert pair.nodes[1].tau_bwd == 1


def test_attention_rebinds_by_name_and_charges_enabled_terms_only() -> None:
    config: dict[str, Any] = {
        "attention_dot": {
            "inputs": ["value", "qk", "pairs"],
            "work": "pairs * qk + value",
        },
        "attention_softcap": {"work": "-1"},
    }
    original: AttentionWork = attention_work(4, 8, 16)
    with use_config({"catalogs": {"work_models": config}}):
        candidate: AttentionWork = attention_work(4, 8, 16)
        with pytest.raises(ValueError, match="attention_softcap.*invalid FLOPs"):
            attention_work(4, 8, 16, softcap=True)
    assert candidate.tensor == 4 * 8 + 16
    assert candidate.scalar == original.scalar
    assert attention_work(4, 8, 16) == original


def test_local_costs_shadow_same_named_parameters_only_inside_a_stage() -> None:
    config: dict[str, Any] = {
        "parameters": {"W_fwd": 3},
        "notes": ["W_fwd"],
        "stages": [
            {
                "kind": "scaled",
                "W_fwd": "W_fwd * 2",
                "Q_fwd": "W_fwd * 4",
                "W_bwd_dx": "W_fwd",
            }
        ],
    }
    with use_config({"catalogs": {"graph_ops": {"custom": config}}}):
        dag: ComputeDAG = dag_from_op("custom")
    assert dag.notes["W_fwd"] == 3
    assert dag.nodes[0].W_fwd == dag.nodes[0].W_bwd_dx == 6
    assert dag.nodes[0].Q_fwd == dag.input_bytes == 24


def test_packed_operands_converge_from_recipe_site_and_descriptor() -> None:
    from proofline import Engine, SemanticInput, compile_constraints
    from proofline.graph.bounds import compile_dag
    from proofline.host.operators import Operator
    from proofline.source import from_spec

    target = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"storage_bytes": 0.75, "aliases": ["ice4"]}}
            }
        },
    )
    model: SemanticInput = SemanticInput(
        from_spec(
            {
                "name": "projection",
                "inputs": {"x": [32, 64]},
                "parameters": {"w": [64, 128]},
                "nodes": [{"op": "matmul", "inputs": ["x", "w"], "name": "product"}],
            }
        )
    )
    machine: Engine = Engine(target, "ice4")
    call: Operator | None = Operator.from_site(model.sites()[0])
    assert call is not None
    linked: ComputeDAG = dag_from_op(call, target, dtype="ice4")
    named: ComputeDAG = dag_from_op("gemm", target, dtype="ice4", M=32, K=64, N=128)
    descriptor: ComputeDAG = dag_from_op(
        Operator.from_descriptor("gemm", {"m": 32, "k": 64, "n": 128}),
        target,
        dtype="ice4",
    )
    assert linked == named == descriptor
    demand: dict[str, float] = machine.solve(model)["rows"][0]["metrics"]
    assert named.input_bytes == 4096
    assert named.param_bytes == demand["ir_resident_bytes"] == 6144
    assert named.output_bytes == 8192
    node = named.nodes[0]
    assert node.W_fwd == demand["ir_flops"] == 524288
    assert node.Q_fwd == node.Q_hk_fwd == demand["ir_traffic_bytes"] == 18432
    assert (node.attrs["b_a"], node.attrs["b_b"], node.attrs["b_c"]) == (2, 0.75, 2)
    assert (
        compile_dag(named).evaluate(target, phase="forward")["W_fwd_GFLOP"]
        == 524288 / 1e9
    )


def test_linked_left_parameter_and_parameterless_batched_products() -> None:
    from proofline import SemanticInput, compile_constraints
    from proofline.host.operators import Operator
    from proofline.source import from_spec

    target = compile_constraints("h100")
    model: SemanticInput = SemanticInput(
        from_spec(
            {
                "name": "left",
                "inputs": {"x": [16, 8]},
                "parameters": {"w": [32, 16]},
                "nodes": [{"op": "matmul", "inputs": ["w", "x"], "name": "projection"}],
            }
        )
    )
    call: Operator | None = Operator.from_site(model.sites()[0])
    assert call is not None
    dag: ComputeDAG = dag_from_op(call, target, dtype="w4a16")
    assert dag.param_bytes == 32 * 16 * 0.5
    assert dag.input_bytes == 16 * 8 * 2
    assert dag.nodes[0].attrs["b_a"] == 0.5
    assert dag.nodes[0].attrs["a_param_fraction"] == 1
    assert dag.nodes[0].attrs["b_param_fraction"] == 0
    pair: ComputeDAG = dag_from_op(
        "gemm",
        target,
        B=3,
        M=4,
        K=16,
        N=8,
        b_parameter=False,
        dtype="w4a16",
    )
    assert pair.param_bytes == 0
    assert pair.input_bytes == 3 * (4 * 16 + 16 * 8) * 2
    assert pair.nodes[0].Q_fwd == pair.input_bytes + 3 * 4 * 8 * 2


@pytest.mark.parametrize("queries, keys", [(3, 5), (5, 3)])
@pytest.mark.parametrize("alignment", ["top_left", "bottom_right"])
def test_rectangular_attention_uses_activation_storage(
    queries: int,
    keys: int,
    alignment: str,
) -> None:
    from proofline.host.operators import Operator

    call: Operator = Operator.from_descriptor(
        "attention",
        {
            "batch": 2,
            "num_q_heads": 4,
            "num_kv_heads": 2,
            "q_len": queries,
            "kv_len": keys,
            "head_dim": 16,
            "v_head_dim": 8,
            "causal": True,
            "causal_alignment": alignment,
        },
    )
    paired: ComputeDAG = dag_from_op(call, "h100", dtype="w4a16")
    original: ComputeDAG = dag_from_op(
        "sdpa",
        "h100",
        B=2,
        H=4,
        H_kv=2,
        N=queries,
        N_kv=keys,
        D=16,
        D_v=8,
        causal=True,
        bottom_right=alignment == "bottom_right",
        dtype="w4a16",
    )
    assert original == paired
    offset: int = keys - queries if alignment == "bottom_right" else 0
    visible: int = sum(k <= q + offset for q in range(queries) for k in range(keys))
    assert paired.nodes[0].W_fwd == 2 * 2 * 4 * visible * (16 + 8)
    assert paired.nodes[0].Q_fwd == 2 * 2 * (4 * queries + 2 * keys) * (16 + 8)
    assert paired.nodes[0].attrs["n_kv"] == keys


def test_recipe_reads_both_aliases_but_retains_a_single_weight() -> None:
    from proofline import SemanticInput
    from proofline.host.operators import Operator
    from proofline.source import from_spec

    subject: SemanticInput = SemanticInput(
        from_spec(
            {
                "name": "factorized",
                "inputs": {"x": [8, 8]},
                "parameters": {"w": [8, 8]},
                "nodes": [
                    {"op": "matmul", "inputs": ["w", "w"], "name": "factor"},
                    {"op": "matmul", "inputs": ["x", "factor"], "name": "out"},
                ],
            }
        )
    )
    occurrence: Operator | None = Operator.from_site(subject.sites()[0])
    assert occurrence is not None
    stage: ComputeDAG = dag_from_op(occurrence, "h100", dtype="w4a16")
    assert stage.param_bytes == 32
    assert stage.nodes[0].attrs["aliased_ab"]
    assert stage.nodes[0].Q_fwd == 2 * 32 + 8 * 8 * 2


def test_private_weight_column_respects_user_totals_and_literal_labels() -> None:
    from proofline import compile_constraints

    target = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"storage_bytes": 0.75, "aliases": ["local4"]}}
            }
        },
    )
    symbols: dict[str, Any] = {
        "paired": {
            "label": "100% {literal} $op $$ ${tokens}",
            "parameters": {"tokens": 4},
            "let": {"work": 1, "traffic": "tokens * (weight_bytes + element_bytes)"},
        },
        "legacy": {
            "parameters": {"weight_bytes": 1024},
            "let": {"work": 1, "traffic": "weight_bytes+element_bytes"},
        },
    }
    with use_config({"catalogs": {"graph_ops": symbols}}):
        legacy: ComputeDAG = dag_from_op("legacy", target, dtype="local4")
        paired: ComputeDAG = dag_from_op("paired", target, dtype="local4")
        assert legacy.nodes[0].Q_fwd == 1024 + 2
        assert paired.nodes[0].Q_fwd == 4 * (0.75 + 2)
        assert paired.name == "100% {literal} paired $ 4"


def test_detaching_machine_preserves_aliases_and_contraction() -> None:
    from proofline import compile_constraints

    direct: ComputeDAG = dag_from_op("gemm", "h100", dtype="w4a16")
    saved: ComputeDAG = dag_from_op("gemm", compile_constraints("h100"), dtype="w4a16")
    assert saved == direct


def test_selected_linear_bias_survives_recipe_projection() -> None:
    from proofline import Engine, SemanticInput
    from proofline.host.operators import Operator
    from proofline.host.regions import kernel_regions
    from proofline.source import from_spec

    subject: SemanticInput = SemanticInput(
        from_spec(
            {
                "name": "project",
                "inputs": {"x": [8, 4]},
                "parameters": {"w": [5, 4], "b": [5]},
                "nodes": [{"op": "linear", "inputs": ["x", "w", "b"], "name": "out"}],
            }
        )
    )
    occurrence: Operator | None = Operator.from_site(kernel_regions(subject, "gemm")[0])
    assert occurrence is not None
    selected: ComputeDAG = dag_from_op(occurrence, "h100", dtype="w4a16")
    direct: ComputeDAG = dag_from_op(
        "gemm",
        "h100",
        dtype="w4a16",
        M=8,
        K=4,
        N=5,
        bias_elements=5,
    )
    assert selected == direct
    demand: dict[str, float] = Engine("h100", "w4a16").solve(subject)["rows"][0][
        "metrics"
    ]
    assert selected.param_bytes == demand["ir_resident_bytes"] == 12.5
    assert selected.nodes[0].Q_fwd == demand["ir_traffic_bytes"] == 156.5
    assert selected.nodes[0].W_fwd == demand["ir_flops"] == 360
