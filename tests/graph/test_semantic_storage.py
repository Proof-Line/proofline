"""One physical byte projection across saved semantic workload consumers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline._native import graph
from proofline._native.engine import Engine
from proofline.graph.bounds import CompiledDAG, compile_dag
from proofline.graph.ir import ComputeDAG
from proofline.graph.meter import report_from_dag
from proofline.graph.phase import Phase
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.host.ir import SemanticInput, physical
from proofline.source import from_spec, from_trace


def _factorized() -> SemanticInput:
    # Each use of w is a distinct read, even the two uses in the same site.
    return SemanticInput(
        from_spec(
            {
                "name": "factorized",
                "inputs": {"x": ["B", 5]},
                "parameters": {"w": [5, 5]},
                "nodes": [
                    {"op": "matmul", "inputs": ["w", "w"], "name": "factor"},
                    {"op": "matmul", "inputs": ["x", "factor"], "name": "hidden"},
                    {"op": "matmul", "inputs": ["hidden", "w"], "name": "out"},
                ],
            }
        )
    )


@pytest.mark.parametrize(("weight", "activation"), [(0.75, 2), (0.5, 1), (2, 2)])
def test_fractional_width_and_repeated_operands(
    weight: float, activation: float
) -> None:
    subject: SemanticInput = _factorized()
    ir: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {
                    "w4a16": {
                        "aliases": ["ice4"],
                        "storage_bytes": weight,
                        "activation_bytes": activation,
                    }
                }
            }
        },
    )
    machine: ConstraintIR = ConstraintIR.from_dict(json.loads(json.dumps(ir.to_dict())))
    rows: int = 7
    state: float = 25 * weight
    intermediate: float = 25 * activation
    x: float = rows * 5 * activation
    traffic: float = 3 * state + 2 * intermediate + 4 * x
    with physical(machine) as target:
        native: Engine = Engine(machine)
        dag: ComputeDAG = subject.dag("ice4", batch_size=rows)
        a, b, c = dag.nodes
        assert dag.param_bytes == state
        assert dag.input_bytes == dag.output_bytes == x
        assert a.attrs["eval_param_only"] and not a.attrs["has_external_input"]
        assert b.attrs["has_external_input"] and not b.attrs["eval_param_only"]
        assert not c.attrs["eval_param_only"] and not c.attrs["has_external_input"]
        assert a.attrs["param_bytes"] == 2 * state
        assert list(a.attrs["param_root_bytes"].values()) == [state]
        assert a.attrs["operand_bytes"] == (state, state)
        assert b.attrs["operand_bytes"] == (x, intermediate)
        assert a.Q_fwd == 2 * state + intermediate
        assert b.Q_fwd == 2 * x + intermediate
        assert c.Q_fwd == 2 * x + state
        report: dict[str, Any] = report_from_dag(dag, target.gpu, dtype="ice4")
        assert report["repeated_param_MB"] * 1e6 == pytest.approx(state)
        # The two ports of w @ w read one storage range across the
        # fused boundary. Ordered eager and graph reads remain distinct.
        assert report["Q_fused_MB"] * 1e6 == pytest.approx(traffic - state)
        assert report["Q_unfused_MB"] * 1e6 == pytest.approx(traffic)
        assert report["Q_min_io_MB"] * 1e6 == pytest.approx(state + 2 * x)
        plan: CompiledDAG = compile_dag(dag)
        for host_phase, native_phase in (
            (Phase.FORWARD, graph.Phase.FORWARD),
            (Phase.TRAIN_STORE, graph.Phase.TRAIN_STORE),
            (Phase.TRAIN_REMAT, graph.Phase.TRAIN_REMAT),
        ):
            host = plan.estimate_for(native, host_phase).estimate
            direct = native.analyze_program(
                subject.graph, "ice4", {"B": rows}, native_phase
            ).estimate
            assert host.stage_traffic == direct.stage_traffic
            assert host.minimum_io == direct.minimum_io
            assert host.stages == direct.stages
            if host_phase is Phase.FORWARD:
                assert host.stage_traffic == traffic
    # Outliving the original format namespace must not reinterpret a DAG.
    assert (
        compile_dag(dag).estimate_for(native, Phase.FORWARD).estimate.stage_traffic
        == traffic
    )
    assert (
        report_from_dag(dag, target.gpu, dtype="ice4")["Q_fused_MB"]
        == report["Q_fused_MB"]
    )


def test_replay_an_already_projected_trace() -> None:
    subject: SemanticInput = _factorized()
    source: ComputeDAG = subject.dag("w4a16", batch_size=7)
    serialized: SemanticInput = SemanticInput(
        json.loads(json.dumps(from_trace(source)))
    )
    for dtype in ("w4a16", "fp32"):
        expected: ComputeDAG = subject.dag(dtype, batch_size=7)
        replay: ComputeDAG = serialized.dag(dtype)
        assert replay.param_bytes == expected.param_bytes
        assert replay.input_bytes == expected.input_bytes
        assert replay.output_bytes == expected.output_bytes
        assert [node.Q_fwd for node in replay.nodes] == [
            node.Q_fwd for node in expected.nodes
        ]


def test_saved_sample_preserves_path_assumptions_and_trace_ids() -> None:
    trace: dict[str, Any] = {
        "name": "sample",
        "nodes": [
            {
                "id": 42,
                "name": "relu",
                "attrs": {
                    "input_parents": [None],
                    "in_shapes": [[3, 5]],
                    "out_shape": [3, 5],
                },
            }
        ],
        "notes": {
            "output_node_ids": [42],
            "trace_assumptions": {"scalar_default": 1.5},
            "auto_inferred_ops": {"example.op": "elementwise"},
            "host_sync_ops": {"item_scalar": 1},
            "warnings": ["sampled branch"],
            "mutated_external_node_ids": [42],
        },
    }
    subject: SemanticInput = SemanticInput(from_trace(trace))
    dag: ComputeDAG = subject.dag("bf16")
    assert dag.notes["mutated_external_node_ids"] == [0]
    with physical("h100") as target:
        report: dict[str, Any] = report_from_dag(dag, target.gpu)
    for key in ("trace_assumptions", "host_sync_ops", "auto_inferred_ops"):
        assert report[key] == trace["notes"][key]
    assert report["runtime_caveats"] == ["sampled branch"]


def test_lookup_uses_integer_token_ids_and_selected_rows() -> None:
    from proofline.sdk import Engine as Study

    image: SemanticInput = SemanticInput(
        from_spec(
            {
                "name": "lookup",
                "inputs": {"ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "parameters": {"table": [256, 3]},
                "nodes": [
                    {"op": "embedding", "inputs": ["ids", "table"], "name": "lookup"},
                    {"op": "relu", "inputs": ["lookup"], "name": "out"},
                ],
            }
        )
    )
    machine: ConstraintIR = compile_constraints("h100")
    engine: Study = Study(machine)
    for dtype, weight, activation in (("w4a16", 0.5, 2), ("fp32", 4, 4)):
        rows: int = 16
        dag: ComputeDAG = image.dag(dtype, prompt_len=rows)
        assert dag.param_bytes == 256 * 3 * weight
        assert dag.nodes[0].attrs["param_bytes"] == rows * 3 * weight
        assert dag.input_bytes == rows * 8
        report: dict[str, Any] = engine.check(
            image, dtype=dtype, prompt_len=rows
        ).payload()
        # The ReLU epilogue keeps the embedding result on chip. Both
        # operations still contribute their full unfused read/write traffic.
        assert report["Q_fused_MB"] * 1e6 == pytest.approx(
            rows * (8 + 3 * weight + 3 * activation)
        )
        assert report["Q_unfused_MB"] * 1e6 == pytest.approx(
            rows * (8 + 3 * weight + 9 * activation)
        )
        serving: dict[str, Any] = engine.fit(
            image, quant=dtype, prompt_len=rows, gen_len=0
        ).slo
        assert serving["activation_peak_per_request_MiB"] * 2**20 == rows * max(
            8 + 3 * activation, 6 * activation
        )


def test_sampled_stages_and_graph_costs_replay_independently() -> None:
    import torch

    from proofline import trace_torch_module

    # A sampled layer norm returns just its primary result. The unfused op
    # can also materialize mean and reciprocal standard deviation.
    capture = trace_torch_module(torch.nn.LayerNorm(128), (256, 128), dtype="fp16")
    sample: SemanticInput = SemanticInput(from_trace(capture))
    with physical("h100") as target:
        for dtype in ("fp16", "w4a16"):
            expected = report_from_dag(capture, target.gpu, dtype=dtype)
            actual = report_from_dag(sample.dag(dtype), target.gpu, dtype=dtype)
            assert actual["Q_fused_MB"] < actual["Q_unfused_MB"]
            for key in (
                "Q_fused_MB",
                "Q_unfused_MB",
                "Q_min_io_MB",
                "T_stage_train_us",
            ):
                assert actual[key] == expected[key]


@pytest.mark.parametrize("bottom_right", [True, False])
def test_non_square_causal_work_uses_the_declared_alignment(bottom_right: bool) -> None:
    subject: SemanticInput = SemanticInput(
        from_spec(
            {
                "name": "attention",
                "inputs": {
                    "q": [2, 8, "T", 128],
                    "k": [2, 8, "S", 128],
                    "v": [2, 8, "S", 24],
                },
                "nodes": [
                    {
                        "op": "scaled_dot_product_attention",
                        "attributes": {"is_causal": True, "bottom_right": bottom_right},
                        "inputs": ["q", "k", "v"],
                        "name": "attend",
                    }
                ],
            }
        )
    )
    for q, k in ((3, 97), (97, 3), (16, 16)):
        offset: int = k - q if bottom_right else 0
        pairs: int = sum(j <= i + offset for i in range(q) for j in range(k))
        (site,) = subject.sites(prompt_len=q, context_len=k)
        assert site["tensor_flops"] == 2 * 8 * pairs * 2 * (128 + 24)
        assert site["scalar_flops"] == 2 * 8 * pairs * 5


def test_view_only_entry_preserves_shapes_without_boundary_io() -> None:
    sample: SemanticInput = SemanticInput(from_trace({"name": "noop", "nodes": []}))
    identity: SemanticInput = SemanticInput(
        from_spec(
            {"name": "identity", "inputs": {"x": [2, 3]}, "nodes": [], "outputs": ["x"]}
        )
    )
    for model in (sample, identity):
        dag: ComputeDAG = model.dag("bf16")
        assert not dag.nodes
        assert dag.input_bytes == dag.output_bytes == 0
        assert dag.notes["stage_summary"]["Q_min_io_bytes"] == 0
    assert identity.dag("bf16").notes["model_outputs"][0]["shape"] == (2, 3)


def test_frozen_parameter_and_external_gradient_survive_trace_exchange() -> None:
    import torch

    from proofline import trace_torch_module

    frozen: torch.nn.Module = torch.nn.Linear(8, 16, bias=False).requires_grad_(False)
    for grad in (False, True):
        sample = trace_torch_module(
            frozen, (2, 8), dtype="bf16", input_requires_grad=grad, enable_grad=True
        )
        replay: ComputeDAG = SemanticInput(from_trace(sample)).dag("bf16")
        assert replay.param_bytes == 8 * 16 * 2
        assert replay.trainable_param_bytes == 0
        assert replay.diff_input_bytes == (2 * 8 * 2 if grad else 0)
        assert replay.nodes[0].attrs["operand_trainable_param"] == (False, False)


def test_shared_rhs_flattens_only_contiguous_token_rows(tmp_path: Path) -> None:
    from proofline.source import compile_files

    source: Path = tmp_path / "layout.py"
    source.write_text(
        """from torch import nn

class Projection(nn.Module):
    def forward(self, x, weight):
        transposed = x.transpose(0, 1)
        return transposed @ weight, transposed.contiguous() @ weight
"""
    )
    subject: SemanticInput = SemanticInput(
        compile_files(source),
        entry="Projection",
        inputs={"x": [2, 3, 5], "weight": [5, 7]},
    )
    source.unlink()
    first, second = [node for node in subject.dag("bf16").nodes if node.kind == "gemm"]
    assert (first.attrs["batch"], first.attrs["m"]) == (3, 2)
    assert (second.attrs["batch"], second.attrs["m"]) == (1, 6)

    from proofline.host.regions import kernel_regions

    sites = kernel_regions(subject, "gemm")
    for node, site in zip((first, second), sites, strict=True):
        assert site["dimensions"] == {
            key: node.attrs[key] for key in ("m", "n", "k", "batch")
        }


@pytest.mark.parametrize(
    ("op", "ports", "output", "expected"),
    [
        ("mm", [("mat2", [7, 11]), ("self", [3, 7])], [3, 11], (3, 11, 7, 1)),
        (
            "linear",
            [("weight", [11, 7]), ("input", [2, 3, 7])],
            [2, 3, 11],
            (6, 11, 7, 1),
        ),
        ("matmul", [("other", [5, 7, 11]), ("input", [7])], [5, 11], (1, 11, 7, 5)),
        ("mv", [("vec", [7]), ("input", [3, 7])], [3], (3, 1, 7, 1)),
        ("dot", [("tensor", [7]), ("input", [7])], [], (1, 1, 7, 1)),
        (
            "addmm",
            [("mat2", [7, 11]), ("input", [11]), ("mat1", [3, 7])],
            [3, 11],
            (3, 11, 7, 1),
        ),
    ],
)
def test_named_product_ports_bind_the_same_operands_as_their_geometry(
    op, ports, output, expected
) -> None:
    from proofline.host.regions import product_operands, region_dimensions

    inputs = [{"role": role, "shape": shape} for role, shape in ports]
    site = {"op": op, "inputs": inputs, "output_shape": output}
    left, right = product_operands(site)
    assert left is inputs[-1] and right is inputs[0]
    assert region_dimensions(site, "gemm") == dict(
        zip(("m", "n", "k", "batch"), expected, strict=True)
    )


def test_sampled_typed_traffic_across_check_fit_and_solve() -> None:
    import torch

    from proofline.sdk import Engine as Study

    engine: Study = Study("h100", "fp32")
    ids: torch.Tensor = torch.arange(32)
    # The last column is typed temporary storage which can stay on chip
    # after stage fusion: FP32 statistics or INT64 pooling indices.
    for model, shape, weights, floating, fixed, temporary in (
        (torch.nn.Embedding(256, 16), ids, 32 * 16, 32 * 16, 32 * 8, 0),
        (torch.nn.BatchNorm1d(128), (32, 128), 256, 2 * 32 * 128 + 256, 0, 2 * 128 * 4),
        (torch.nn.LayerNorm(128), (32, 128), 256, 2 * 32 * 128, 0, 2 * 32 * 4),
        (
            torch.nn.MaxPool2d(2),
            (2, 64, 16, 16),
            0,
            2 * 64 * (16**2 + 8**2),
            0,
            2 * 64 * 8**2 * 8,
        ),
        (torch.nn.GELU(), (32, 128), 0, 2 * 32 * 128, 0, 0),
    ):
        sample: SemanticInput = engine.capture(model.eval(), shape).semantic
        for dtype, w, a in (
            ("fp32", 4, 4),
            ("bf16", 2, 2),
            ("w4a16", 0.5, 2),
            ("w4a8", 0.5, 1),
        ):
            fused: float = weights * w + floating * a + fixed
            total: float = fused + temporary
            checked: dict[str, Any] = engine.check(sample, dtype=dtype).payload()
            solved: dict[str, Any] = engine.solve(sample, dtype=dtype)["rows"][0][
                "metrics"
            ]
            fit: dict[str, Any] = engine.fit(
                sample, quant=dtype, prompt_len=1, gen_len=0
            ).slo
            assert checked["Q_fused_MB"] * 1e6 == pytest.approx(fused)
            assert checked["Q_unfused_MB"] * 1e6 == pytest.approx(total)
            assert solved["ir_traffic_bytes"] == total
            assert solved["ir_flops"] == pytest.approx(checked["W_GFLOP"] * 1e9)
            demand: dict[str, float] = fit["tensor_work"]
            assert demand["tensor_flops"] + demand["scalar_flops"] == solved["ir_flops"]
            assert fit["activation_peak_per_request_MiB"] * 2**20 == (
                solved["ir_peak_bytes"] - solved["ir_resident_bytes"]
            )
            if fixed:
                assert sample.dag(dtype).input_bytes == fixed


@pytest.mark.parametrize("wrapped", [False, True])
def test_sliced_weight_owns_one_allocation_and_two_reads(wrapped: bool) -> None:
    import torch

    from proofline.sdk import Engine as Study

    class Split(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(128, 128))
            if wrapped:
                self.left = torch.nn.Parameter(self.weight[:, :64])
                self.right = torch.nn.Parameter(self.weight[:, 64:])

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if wrapped:
                return x @ self.left, x @ self.right
            return x @ self.weight[:, :64], x @ self.weight[:, 64:]

    engine: Study = Study("h100", "fp32")
    sample: SemanticInput = engine.capture(Split(), (8, 128)).semantic
    dag: ComputeDAG = sample.dag("w4a16")
    assert dag.param_bytes == dag.trainable_param_bytes == 128 * 128 * 0.5
    assert dag.notes["param_elements"] == dag.notes["trainable_elements"] == 128 * 128
    assert [node.attrs["weight_reads"] for node in dag.nodes] == [128 * 64, 128 * 64]
    solved: dict[str, Any] = engine.solve(sample, dtype="w4a16")["rows"][0]["metrics"]
    assert solved["ir_resident_bytes"] == dag.param_bytes
    assert solved["ir_traffic_bytes"] == 2 * (128 * 64 * 0.5 + 8 * (128 + 64) * 2)
    fit: dict[str, Any] = engine.fit(sample, quant="w4a16", prompt_len=1, gen_len=0).slo
    assert fit["tensor_work"]["parameters"] == 128 * 128


def test_returned_pool_indices_share_a_kernel_but_keep_their_own_storage() -> None:
    import torch

    from proofline.sdk import Engine as Study

    engine: Study = Study("h100", "fp32")
    sample: SemanticInput = engine.capture(
        torch.nn.MaxPool2d(2, return_indices=True), (2, 64, 16, 16)
    ).semantic
    dag: ComputeDAG = sample.dag("bf16")
    assert len(dag.nodes) == 1
    values, indices = dag.notes["model_outputs"]
    assert values["node_id"] == indices["node_id"] == 0
    assert values["root_id"] != indices["root_id"]
    assert values["bytes"] == 2 * 64 * 8**2 * 2
    assert indices["bytes"] == 2 * 64 * 8**2 * 8
    assert dag.output_bytes == values["bytes"] + indices["bytes"]
    traffic: int = 2 * 64 * 16**2 * 2 + values["bytes"] + indices["bytes"]
    report: dict[str, Any] = engine.check(sample, dtype="bf16").payload()
    assert report["Q_fused_MB"] * 1e6 == pytest.approx(traffic)
    assert (
        engine.solve(sample, dtype="bf16")["rows"][0]["metrics"]["ir_peak_bytes"]
        == traffic
    )
