"""Preserve what was actually observed when the Python provider goes away."""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch
from torch import nn

import proofline as pl

Report = dict[str, Any]


class _PackedProjection(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("The live extension requires a GPU")


class _Pipeline(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = _PackedProjection()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x).relu()


def _meta(module: nn.Module, args: tuple[Any, ...], kwargs: Report) -> torch.Tensor:
    return torch.empty_like(args[0])


def _cost(
    module: nn.Module, args: tuple[Any, ...], kwargs: Report, output: torch.Tensor
) -> pl.CustomOpCost:
    # Packed I/O and workspace transfers are not the ABI's dense tensor sizes.
    return pl.CustomOpCost(
        "packed_projection",
        flops_fwd=43123,
        bytes_read=125,
        bytes_write=658,
        kernels=3,
        serial_steps=2.5,
        extra_attrs={"partition": {"segments": (1, 2), "tile": 17}},
    )


def test_registered_cost_survives_provider_removal() -> None:
    engine: pl.Engine = pl.Engine("h100", dtype="fp32")
    net: _Pipeline = _Pipeline()
    pl.register_custom_module(_PackedProjection, _meta, _cost)
    try:
        direct: Report = pl.analyze(net, (3, 16), engine.device)
        captured: pl.CapturedProgram = engine.capture(net, (3, 16))
    finally:
        pl.unregister_custom_module(_PackedProjection.__name__)

    subject: pl.SemanticInput = captured.semantic
    saved: pl.SemanticInput = pl.SemanticInput(json.loads(json.dumps(subject.document)))
    for report in (
        direct,
        captured.analyze(),
        engine.check(subject).payload(),
        engine.check(saved).payload(),
    ):
        assert report["ok"]
        assert report["custom_ops_used"] == {"packed_projection": 1}
        assert report["n_kernels"] == 4
        assert report["W_GFLOP"] == pytest.approx((43123 + 3 * 16) / 1e9)
        assert report["Q_unfused_MB"] == pytest.approx(
            (125 + 658 + 2 * 3 * 16 * 4) / 1e6
        )
        assert report["T_stage_fwd_us"] == pytest.approx(2.5)
    op: pl.OpNode = saved.dag("fp32").nodes[0]
    assert op.Q_fwd == 125 + 658
    assert tuple(op.attrs["partition"]["segments"]) == (1, 2)
    assert op.attrs["partition"]["tile"] == 17


class _Interrupted(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y: torch.Tensor = x.square()
        raise RuntimeError(f"unavailable backend at width {y.shape[-1]}")


def test_partial_prefix_diagnostics_survive_replay() -> None:
    engine: pl.Engine = pl.Engine("h100", dtype="fp32")
    net: _Interrupted = _Interrupted()
    before: Report = engine.analyze(net, (3, 16))
    captured: pl.CapturedProgram = engine.capture(net, (3, 16))
    saved: pl.SemanticInput = pl.SemanticInput(
        json.loads(json.dumps(captured.semantic.document["program"]))
    )
    for report in (
        before,
        captured.analyze(),
        engine.check(saved, advise=True).payload(),
    ):
        assert report["trace_status"] == "partial"
        assert not report["ok"]
        assert "unavailable backend at width 16" in report["error"]
        assert report["n_ops"] == 1
        assert report["W_GFLOP"] == before["W_GFLOP"] > 0
        assert report["Q_unfused_MB"] == before["Q_unfused_MB"] > 0
        assert all(not report.get(key) for key in ("advice", "certificate"))
    with pytest.raises(pl.IncompleteTraceError, match="unavailable backend"):
        captured.estimate()


def test_selector_observation_and_image_agree_after_retuning_storage() -> None:
    indices: torch.Tensor = torch.arange(18, dtype=torch.int64).view(2, 9)
    net: nn.Embedding = nn.Embedding(128, 32)
    weights: torch.Tensor = net.weight.detach().clone()
    initial: pl.Engine = pl.Engine("h100", dtype="w4a16")
    capture: pl.CapturedProgram = initial.capture(net, indices)
    saved: pl.SemanticInput = pl.SemanticInput(
        json.loads(json.dumps(capture.semantic.document))
    )
    calibrated: pl.ConstraintIR = pl.compile_constraints(
        "h100", config={"catalogs": {"formats": {"w4a16": {"storage_bytes": 0.75}}}}
    )
    assert initial.constraints.revision() != calibrated.revision()
    for machine, width in ((initial.constraints, 0.5), (calibrated, 0.75)):
        engine: pl.Engine = pl.Engine(machine, dtype="w4a16")
        live: Report = engine.check(
            "torch.nn:Embedding(128,32)", input_spec="2,9:long"
        ).payload()
        replay: Report = engine.check(saved).payload()
        for key in ("semantic_revision", "binding_revision", "workload_revision"):
            assert live[key] == replay[key]
        assert live["semantic_revision"] == saved.revision
        # The table stays resident. A single lookup reads just the selected
        # rows, plus full-width integer indices, and writes dense activations.
        traffic: float = 18 * (8 + 32 * (width + 2))
        for report in (live, replay, engine.analyze(net, indices)):
            assert report["constraint_revision"] == machine.revision()
            assert report["Q_unfused_MB"] == pytest.approx(traffic / 1e6)
        (answer,) = engine.solve(saved)["rows"]
        assert answer["metrics"]["ir_resident_bytes"] == 128 * 32 * width
        assert answer["metrics"]["ir_traffic_bytes"] == traffic
    torch.testing.assert_close(net.weight, weights)


def test_batched_replay_binds_each_devices_private_layout() -> None:
    def worker(width: float) -> pl.Engine:
        return pl.Engine(
            pl.compile_constraints(
                "h100",
                config={
                    "catalogs": {
                        "formats": {
                            "w4a16": {
                                "aliases": ["compact"],
                                "storage_bytes": width,
                            }
                        }
                    }
                },
            ),
            dtype="compact",
        )

    left: pl.Engine = worker(0.75)
    right: pl.Engine = worker(0.5)
    net: nn.Linear = nn.Linear(32, 64, bias=False)
    captured: pl.CapturedProgram = left.capture(net, (7, 32))
    saved: pl.SemanticInput = pl.SemanticInput(captured.semantic.document)
    devices: list[pl.GPU] = [left.device, right.device, left.device]
    # The display name, execution dtype and query spelling are identical.
    # The worker running the request has an unrelated default for this name.
    with pl.use_config({"catalogs": {"formats": {"fp32": {"aliases": ["compact"]}}}}):
        for program in (captured.trace, saved):
            results: list[Report] = pl.reports_from_dag(
                program, devices, dtype="compact"
            )
            assert results == [
                pl.report_from_dag(program, device, dtype="compact")
                for device in devices
            ]
            assert results[0] == results[2]
            for report, width in zip(results, (0.75, 0.5, 0.75), strict=True):
                assert report["weight_bytes_per_elem"] == width
                assert report["Q_unfused_MB"] == pytest.approx(
                    (7 * (32 + 64) * 2 + 32 * 64 * width) / 1e6
                )
        assert pl.format_spec("compact").name == "fp32"
