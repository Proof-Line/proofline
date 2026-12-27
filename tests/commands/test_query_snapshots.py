"""A query owns one program observation and one snapshot of each requested device."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline import compile_constraints
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch


def _sample_once(tmp_path: Path, capsys: pytest.CaptureFixture[str], *flags: str) -> dict[str, Any]:
    model: Path = tmp_path / "projection.py"
    model.write_text(
        """from pathlib import Path
import torch
from torch import nn

class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(128, 128))

    def forward(self, x):
        log = Path(__file__).with_suffix(".calls")
        first = not log.exists()
        with log.open("a", encoding="utf-8") as out:
            out.write("forward\\n")
        y = x @ self.weight
        return y if first else y @ self.weight
""",
        encoding="utf-8",
    )
    main(
        [
            "--model",
            f"{model}:Projection",
            "--input",
            "64,128",
            "--gpu",
            "h100",
            "--dtype",
            "fp32",
            "--phase",
            "forward",
            *flags,
            "--json",
        ]
    )
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert model.with_suffix(".calls").read_text(encoding="utf-8").splitlines() == ["forward"]
    return report


def test_flat_reports_capture_one_execution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report: dict[str, Any] = _sample_once(
        tmp_path,
        capsys,
        "--microarch",
        "--formal-z3",
        "--rewrite-opt",
        "--canonical",
        "--advise",
        "--pack-jobs",
        "2",
    )
    (observed,) = report["compare"]
    assert observed["n_ops"] == report["microarch"]["Projection"]["raw_ops"] == 1
    assert (
        observed["W_GFLOP"]
        == report["canonical"]["Projection"]["W_raw_GFLOP"]
        == 2 * 64 * 128**2 / 1e9
    )
    assert report["formal"]["Projection"]["z3"]["T_abs_floor_us"] == observed["T_abs_floor_fwd_us"]
    assert report["rewrite_opt"]["Projection"]["T_baseline_us"] == observed["T_stage_fwd_us"]
    assert report["advise"]["Projection"]["T_stage_fused_us"] == observed["T_stage_fwd_us"]

    for mode in ("multiprocess", "shared_process_packed"):
        assert report["pack_jobs"][mode]["T_serial_queue_us"] == 2 * observed["T_stage_fwd_us"]


def test_flat_compare_preserves_sample_across_targets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report: dict[str, Any] = _sample_once(
        tmp_path,
        capsys,
        "--compare-gpus",
        "h100,h200,h100",
        "--microarch",
    )
    first, other, repeated = report["compare_gpus"]["Projection"]
    assert first == repeated and first["device"] != other["device"]
    assert first["raw_ops"] == other["raw_ops"] == report["microarch"]["Projection"]["raw_ops"] == 1


def test_flat_distributed_certificate_proves_the_displayed_estimate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report: dict[str, Any] = _sample_once(
        tmp_path,
        capsys,
        "--dist",
        "tp=2,dp=1",
        "--formal-z3",
    )
    assert report["z3"]["proven"]
    assert report["z3"]["T_step_floor_us"] == pytest.approx(report["T_step_floor_us"])


def test_live_pair_pins_machine_before_factory_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A worker may replace a profile at any point in a long measurement.
    # Trigger that refresh deterministically while a live factory is resolving.
    profiles: Path = Path(__file__).resolve().parents[2] / "profiles"
    machine: Path = tmp_path / "device.json"
    previous: bytes = (profiles / "apple-m3.json").read_bytes()
    machine.write_bytes(previous)
    original: str = compile_constraints(machine).revision()
    (tmp_path / "next.json").write_bytes((profiles / "apple-m4-pro.json").read_bytes())
    model: Path = tmp_path / "refresh.py"
    model.write_text(
        """from pathlib import Path
from torch import nn

class Refresh(nn.ReLU):
    def __init__(self):
        super().__init__()
        root = Path(__file__).parent
        (root / "device.json").write_bytes((root / "next.json").read_bytes())
""",
        encoding="utf-8",
    )
    target: str = f"{model}:Refresh"
    benchmark: dict[str, Any] = dispatch(
        "proofline_bench",
        {
            "baseline": target,
            "candidate": target,
            "gpu": str(machine),
            "input_spec": "3,16",
            "backend": "cpu",
            "dtype": "fp32",
            "iters": 12,
            "warmup": 1,
        },
    )
    assert compile_constraints(machine).revision() != original
    machine.write_bytes(previous)
    main(
        [
            "locate-error",
            target,
            target,
            "--gpu",
            str(machine),
            "--input",
            "3,16",
            "--backend",
            "cpu",
            "--dtype",
            "fp32",
            "--json",
        ]
    )
    diagnosis: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert compile_constraints(machine).revision() != original
    assert benchmark["parity_passed"] and diagnosis["passed"]
    assert benchmark["constraint_revision"] == diagnosis["constraint_revision"] == original
    for side in ("baseline", "candidate"):
        assert (
            benchmark[side]["constraint_revision"]
            == diagnosis[side]["constraint_revision"]
            == original
        )
        assert benchmark[side]["workload_revision"] == diagnosis[side]["workload_revision"]
        assert benchmark[side]["prediction"]["W_GFLOP"] == 3 * 16 / 1e9
