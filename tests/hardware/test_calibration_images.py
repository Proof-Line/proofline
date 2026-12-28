"""Calibration snapshot, profile replay and physical device identity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from proofline import ConstraintIR, compile_constraints, load_constraints, use_config
from proofline.cli import main


def test_measure_and_inspect_preserve_one_probe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw: Path = tmp_path / "host.json"
    target: Path = tmp_path / "targets/cpu.json"
    replay: Path = tmp_path / "targets/replay.json"
    # Use the actual host's measurement path with a short local probe plan.
    plan: dict[str, int] = {
        "gemm_size": 64,
        "vector_elements": 32768,
        "sfu_elements": 256,
        "launch_iterations": 7,
        "gemm_iterations": 2,
        "bandwidth_iterations": 4,
        "warmup_iterations": 1,
        "repetitions": 2,
        "bandwidth_repetitions": 3,
    }
    with use_config({"catalogs": {"calibration": {"cpu": plan}}}):
        main(
            [
                "calibrate",
                "--measure",
                "--device",
                "cpu",
                "--out",
                str(raw),
                "--constraints-out",
                str(target),
                "--json",
            ]
        )
    evidence: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert evidence["source"] == "live"
    assert evidence["profile_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    observed: dict[str, Any] = evidence["profile"]
    assert observed == json.loads(raw.read_text())
    assert observed["tau_graph_measured"] is False
    main(
        ["calibrate", "--inspect", str(raw), "--constraints-out", str(replay), "--json"]
    )
    offline: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert offline == {**evidence, "source": "profile"}
    raw.unlink()
    image: ConstraintIR = load_constraints(target)
    assert (
        compile_constraints(observed)
        == image
        == compile_constraints(evidence["constraints"])
    )
    assert image == load_constraints(replay)
    assert image.revision() == evidence["constraint_revision"]
    assert image.profile.revision() == evidence["resource_revision"]
    assert image.profile.bandwidth() == observed["BW"]
    assert image.profile.graph_seconds() == observed["tau_graph"]
    assert image.profile.peak_flops("fp32") == observed["F_fp32"]


def test_replay_is_independent_of_tariffs_and_ambient_aliases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw: Path = tmp_path / "profile.json"
    measurement: dict[str, Any] = {
        "extends": "h100",
        "vram_gb": 64,
        "vram_unit": "decimal_gb",
        "hourly_usd": 3.5,
        "F_fp16": 10e12,
        "format_rates": {"fp16": 11e12},
    }
    raw.write_bytes(json.dumps(measurement).encode("utf-8-sig"))
    config: dict[str, Any] = {
        "catalogs": {"formats": {"fp16": {"aliases": ["machine_half"]}}}
    }
    with use_config(config):
        main(["calibrate", "--inspect", str(raw), "--json"])
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["source"] == "profile"
    assert report["profile_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    ir: ConstraintIR = compile_constraints(report["constraints"])
    assert ir.profile.vram_bytes() == round(64e9 / 1024**3, 2) * 1024**3
    assert ir.profile.peak_flops(ir.canonical_format("machine_half")) == 11e12
    assert "hourly_usd" not in report["constraints"]["device"]
    assert compile_constraints({**measurement, "hourly_usd": 99.0}, config=config) == ir
    report["constraints"]["device"]["bandwidth"] *= 2.0
    with pytest.raises(ValueError, match="revision"):
        compile_constraints(report["constraints"])


def test_separate_calibration_destinations(tmp_path: Path) -> None:
    profile: Path = tmp_path / "profile.json"
    profile.write_text('{"extends": "h100"}')
    before: bytes = profile.read_bytes()
    with pytest.raises(SystemExit):
        main(
            ["calibrate", "--inspect", str(profile), "--constraints-out", str(profile)]
        )
    assert profile.read_bytes() == before
