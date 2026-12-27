"""A request for a file must distinguish a new implementation from an old one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main


def test_forge_reports_an_empty_domain_before_publishing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config: Path = tmp_path / "device.toml"
    config.write_text(
        "version = 1\n[catalogs.devices.h100]\nsmem_per_sm_kb = 1\n",
        encoding="utf-8",
    )
    saved: Path = tmp_path / "cap.json"
    main(["constraints", "--gpu", "h100", "--config", str(config), "-o", str(saved)])
    target: pl.ConstraintIR = pl.load_constraints(saved)
    config.unlink()
    query: list[str] = [
        "forge",
        "scaffold",
        "gemm",
        "--m",
        "256",
        "--n",
        "64",
        "--k",
        "1024",
        "--dtype",
        "fp32",
        "--backend",
        "triton",
        "--json",
    ]
    output: Path = tmp_path / "projection.py"
    main([*query, "--gpu", "h100", "--out", str(output)])
    previous: dict[str, Any] = json.loads(capsys.readouterr().out)
    code: bytes = output.read_bytes()
    assert previous["status"] == "scheduled" and previous["code"] == code.decode()

    limited: list[str] = [*query, "--constraints", str(saved)]
    main(limited)
    empty: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert empty["constraint_revision"] == target.revision()
    assert empty["status"] == "unplaced" and empty["n_feasible"] == 0
    assert empty["code"] is None and empty["launch_plan"] is None
    assert empty["domain"]["physical"]["shared_bytes_per_cta"] == 0
    assert empty["domain"]["slice"]["status"] == "shared_memory"
    assert empty["domain"]["slice"]["one_stage_shared_bytes"] > 0
    assert empty["n_candidates_evaluated"] == 0
    with pytest.raises(SystemExit) as failure:
        main([*limited, "--out", str(output)])
    assert failure.value.code == 1
    assert json.loads(capsys.readouterr().out) == empty
    assert output.read_bytes() == code
