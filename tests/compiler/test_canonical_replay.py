"""One observed path supplies both raw and canonical reports, including opaque call bodies."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import proofline as pl
from proofline.graph.custom_ops import CustomOpCost, CustomOpSpec
from proofline.host.frontends import capture_input


class _Branches(nn.Module):
    calls: int = 0

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        _Branches.calls += 1
        a: Tensor = x.sin()
        b: Tensor = x.sin()
        c: Tensor = x.T.sin()
        return a + 0, b, c, x * 2, x * 3, x * 0, x - x


def test_canonical_reuses_one_dispatch_and_distinguishes_views_and_scalars() -> None:
    _Branches.calls = 0
    report: dict[str, Any] = pl.canonical_report(
        _Branches(), (4, 4), gpu="h100", dtype="fp32"
    )
    assert _Branches.calls == 1
    stats: dict[str, Any] = report["canonical_stats"]
    assert stats["zero_identity_eliminated_ops"] == 3
    assert stats["cse_eliminated_ops"] == 1
    assert report["canonical_dag"].output_bytes == 6 * 4 * 4 * 4
    observed: pl.SemanticInput = capture_input(
        _Branches(), (4, 4), gpu="h100", dtype="fp32"
    )
    saved: pl.SemanticInput = pl.SemanticInput(
        json.loads(json.dumps(observed.document))
    )
    replay: dict[str, Any] = pl.canonical_report(
        saved, gpu=pl.Engine("h100").constraints, dtype="fp32"
    )
    assert _Branches.calls == 2
    for field in (
        "canonical_stats",
        "W_raw_GFLOP",
        "W_canonical_GFLOP",
        "Q_canonical_min_MB",
    ):
        assert replay[field] == report[field]
    assert replay["canonical_dag"].notes["model_outputs"][1]["node_id"] == 0


def _opaque(x: Tensor) -> Tensor:
    raise RuntimeError("opaque runtime is only provided by the target")


class _UsesOpaque(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return _opaque(x) + x.cos()


def test_reference_body_is_portable_and_separate_from_fused_price(
    tmp_path: Path,
) -> None:
    spec: CustomOpSpec = CustomOpSpec(
        name="opaque",
        meta_fn=torch.empty_like,
        cost_fn=lambda x, out: CustomOpCost(name="opaque", flops_fwd=10_000.0),
        ref_fn=lambda x: x.cos() + 0,
    )
    ops: dict[Any, CustomOpSpec] = {_opaque: spec}
    live: dict[str, Any] = pl.canonical_report(
        _UsesOpaque(), (3, 5), custom_ops=ops, gpu="h100", dtype="fp32"
    )
    assert live["W_raw_GFLOP"] >= 10_000 / 1e9
    assert live["W_canonical_GFLOP"] < 10_000 / 1e9
    assert live["canonical_stats"]["cse_eliminated_ops"] == 1
    assert live["canonical_stats"]["zero_identity_eliminated_ops"] == 1
    observed: pl.SemanticInput = capture_input(
        _UsesOpaque(), (3, 5), gpu="h100", dtype="fp32", custom_ops=ops
    )
    raw, stats = pl.trace_canonical_dag(
        observed, gpu="h100", dtype="fp32", decompose_refs=False
    )
    assert sum(node.W_fwd for node in raw.nodes) >= 10_000
    assert stats["zero_identity_eliminated_ops"] == 0
    path: Path = tmp_path / "captured.json"
    path.write_text(json.dumps(observed.document), encoding="utf-8")
    fields: tuple[str, ...] = (
        "W_raw_GFLOP",
        "W_canonical_GFLOP",
        "Q_canonical_min_MB",
        "canonical_stats",
    )
    output: str = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """
import json, sys
sys.modules["torch"] = None
import proofline as pl
payload = pl.canonical_report(pl.SemanticInput(sys.argv[1]), gpu="h100", dtype="fp32")
print(json.dumps([payload[key] for key in sys.argv[2:]]))
""",
            str(path),
            *fields,
        ],
        text=True,
    )
    assert json.loads(output) == [live[field] for field in fields]


@pytest.mark.parametrize("dtype", ["fp32", "w4a16"])
def test_observed_rewrite_identity_survives_replay(dtype: str) -> None:
    observed: pl.SemanticInput = capture_input(
        _Branches(), (4, 4), gpu="h100", dtype=dtype
    )
    dag = observed.dag(dtype)
    saved: pl.SemanticInput = pl.SemanticInput(observed.document)
    target = pl.Engine("h100").constraints
    left = pl.canonicalize_dag(dag, target)
    right, stats = pl.trace_canonical_dag(saved, gpu=target, dtype=dtype)
    assert stats == left.notes["canonical_stats"]
    assert stats["cse_eliminated_ops"] == 1
    assert stats["zero_identity_eliminated_ops"] == 3
    assert right.output_bytes == left.output_bytes


class _UsesProduct(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.rand(16, 8))

    def forward(self, x: Tensor) -> Tensor:
        return _packed(x, self.weight)


def _packed(x: Tensor, weight: Tensor) -> Tensor:
    raise RuntimeError


def test_packed_reference_reuses_semantic_operand_prices() -> None:
    spec: CustomOpSpec = CustomOpSpec(
        name="packed",
        meta_fn=lambda x, w: x.new_empty((x.shape[0], w.shape[1])),
        cost_fn=lambda x, w, out: CustomOpCost(name="packed", flops_fwd=10_000.0),
        ref_fn=lambda x, w: x @ w,
    )
    observed: pl.SemanticInput = capture_input(
        _UsesProduct(), (4, 16), gpu="h100", dtype="w4a16", custom_ops={_packed: spec}
    )
    for source in (observed, pl.SemanticInput(observed.document)):
        dag, _ = pl.trace_canonical_dag(source, dtype="w4a16", gpu="h100")
        assert dag.param_bytes == 16 * 8 / 2
        assert dag.input_bytes == 4 * 16 * 2
        assert dag.output_bytes == 4 * 8 * 2
        assert dag.nodes[0].W_fwd == 2 * 4 * 16 * 8
        assert (
            dag.nodes[0].Q_fwd == dag.param_bytes + dag.input_bytes + dag.output_bytes
        )


def test_live_gradient_boundary_survives_canonicalization() -> None:
    class _Live(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.live = nn.Linear(16, 8, bias=False)
            self.unused = nn.Linear(16, 4)

        def forward(self, x: Tensor) -> Tensor:
            self.unused(x)
            return self.live(x) + 0

    dag, stats = pl.trace_canonical_dag(
        _Live(), (4, 16), dtype="fp32", input_requires_grad=True
    )
    assert stats["dce_pruned_ops"] == 1
    assert dag.diff_input_bytes == dag.input_bytes == 4 * 16 * 4
    assert dag.trainable_param_bytes == dag.param_bytes == 16 * 8 * 4
    assert dag.diff_output_bytes == dag.output_bytes == 4 * 8 * 4


def test_reference_failure_keeps_declared_opaque_cost() -> None:
    def unavailable(x: Tensor) -> Tensor:
        raise RuntimeError("reference backend unavailable")

    spec: CustomOpSpec = CustomOpSpec(
        name="opaque",
        meta_fn=torch.empty_like,
        cost_fn=lambda x, out: CustomOpCost(name="opaque", flops_fwd=10_000.0),
        ref_fn=unavailable,
    )
    dag, _ = pl.trace_canonical_dag(_UsesOpaque(), (3, 5), custom_ops={_opaque: spec})
    assert dag.notes["trace_error"] is None
    assert any(
        "reference backend unavailable" in line for line in dag.notes["warnings"]
    )
    assert sum(node.W_fwd for node in dag.nodes) >= 10_000


@pytest.mark.parametrize(("dtype", "width"), [("fp32", 4), ("w4a16", 0.5)])
def test_embedding_gather_prices_disjoint_rows(dtype: str, width: float) -> None:
    class _Lookup(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = nn.Embedding(128, 16)

        def forward(self, a: Tensor, b: Tensor) -> Tensor:
            return self.table(a) + self.table(b)

    first: Tensor = torch.arange(5)
    second: Tensor = torch.arange(5, 10)
    dag, _ = pl.trace_canonical_dag(_Lookup(), (first, second), dtype=dtype)
    assert dag.param_bytes == 10 * 16 * width
    assert dag.input_bytes == 10 * 8


def test_eliminated_storage_is_not_a_stage_read() -> None:
    class _Constant(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return torch.exp(torch.zeros_like(x))

    dag, _ = pl.trace_canonical_dag(_Constant(), (3, 5), dtype="fp32")
    assert dag.nodes[0].Q_fwd == dag.output_bytes == 3 * 5 * 4
    assert dag.input_bytes == 0


def test_canonical_results_do_not_alias_the_semantic_image() -> None:
    observed: pl.SemanticInput = capture_input(
        _Branches(), (4, 4), gpu="h100", dtype="fp32"
    )
    dag, _ = pl.trace_canonical_dag(observed, gpu="h100", dtype="fp32")
    dag.notes["state_manifest"].clear()
    repeated, _ = pl.trace_canonical_dag(observed, gpu="h100", dtype="fp32")
    assert repeated.notes["state_manifest"]


def test_multi_result_reference_preserves_only_observed_ports() -> None:
    class _Second(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return _opaque(x)[1]

    spec: CustomOpSpec = CustomOpSpec(
        name="opaque",
        meta_fn=lambda x: (torch.empty_like(x), torch.empty_like(x)),
        cost_fn=lambda x, out: CustomOpCost(name="opaque", flops_fwd=10_000.0),
        ref_fn=lambda x: (x.sin(), x.cos()),
    )
    subject: pl.SemanticInput = capture_input(
        _Second(), (3, 5), gpu="h100", dtype="bf16", custom_ops={_opaque: spec}
    )
    dag, stats = pl.trace_canonical_dag(pl.SemanticInput(subject.document), gpu="h100")
    assert dag.output_bytes == 3 * 5 * 2
    assert stats["dce_pruned_ops"] == 1
    assert [node.name for node in dag.nodes] == ["cos"]
