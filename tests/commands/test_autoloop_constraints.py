"""Replay an AutoLoop experiment from a worker with different device defaults."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main
from proofline.hardware.calibrate import save_profile
from proofline.hardware.devices import GPU_PRESETS
from proofline.mcp_server import handle_mcp_message

Report = dict[str, Any]
EXAMPLES: Path = Path(__file__).resolve().parents[2] / "examples/physical_rows"
MODEL: str = f"{EXAMPLES / 'model.py'}:ResidualNorm"
SHAPES: str = "4,16384;4,16384;16384"
BASE: tuple[str, ...] = ("--baseline", MODEL, "--input", SHAPES)
ROW: Report = {
    "id": "row",
    "kind": "reduction",
    "problem": {"num_rows": 4, "hidden_dim": 16384, "op_kind": "rmsnorm"},
    "config": {"lowering": "triton"},
    "standalone_kernel": True,
}


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> Report:
    main(["autoloop", *args, "--json"])
    return json.loads(capsys.readouterr().out)


def _rpc(action: str, *, error: str | None = None, **args: Any) -> Report:
    response: Report | None = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "id": 1,
            "params": {
                "name": "proofline_autoloop",
                "arguments": {"action": action, **args},
            },
        }
    )
    assert response and response["id"] == 1
    result: Report = response["result"]
    text: str = result["content"][0]["text"]
    if error is not None:
        assert result["isError"] and error in text, text
        return {}
    assert not result["isError"], text
    return json.loads(text)


def test_worker_applies_eval_budget_to_the_pinned_domain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    snapshot: Report = pl.compile_constraints(
        "h100", config=EXAMPLES / "low-bandwidth.toml"
    ).to_dict()
    (tmp_path / "source.json").write_text(json.dumps(snapshot), encoding="utf-8")
    worker: Path = tmp_path / "worker"
    worker.mkdir()
    monkeypatch.chdir(worker)
    (worker / "row.json").write_text(json.dumps(ROW), encoding="utf-8")
    flags: tuple[str, ...] = ("--constraints", "../source.json", "--dtype", "bf16")
    args: Report = {
        "constraints": snapshot,
        "dtype": "bf16",
        "baseline": MODEL,
        "input_spec": SHAPES,
    }
    conflict: Report = {
        "catalogs": {"devices": {"h100": {"BW": 8.0e12, "name": "Worker H100"}}}
    }
    with pl.use_config(conflict):
        for limit, owners in ((64, 4), (0, 1)):
            mb: float = limit / 1e6
            report: Report = _cli(
                capsys,
                "prune",
                *BASE,
                *flags,
                "--candidates",
                "row.json",
                "--min-speedup",
                "0.01",
                "--mem-budget-mb",
                str(mb),
            )
            assert report == _rpc(
                "prune",
                **args,
                candidates=[ROW],
                min_expected_speedup_x=0.01,
                memory_budget_mb=mb,
            )
            assert report["constraint_revision"] == snapshot["revision"]
            metrics: Report = report["kept"][0]["metrics"]
            assert (
                metrics["split_row"] == owners and metrics["workspace_bytes"] == limit
            )

        diagnosis: Report = _cli(
            capsys, "diagnose", "--model", MODEL, "--input", SHAPES, *flags
        )
        assert diagnosis == _rpc("diagnose", **args)
        assert diagnosis["constraint_revision"] == snapshot["revision"]

        result: Report = _cli(
            capsys,
            "init",
            "--state",
            "study.json",
            *BASE,
            *flags,
            "--mem-budget-mb",
            "0",
        )
        (tmp_path / "source.json").unlink()
        assert result == _rpc("session_status", state_path="study.json")
        assert result["constraint_revision"] == snapshot["revision"]
        saved: Report = json.loads((worker / "study.json").read_text(encoding="utf-8"))
        assert saved["config"]["memory_budget_mb"] == 0
        assert saved["config"]["constraint_ir"] == snapshot
        _rpc(
            "session_eval",
            state_path="study.json",
            baseline=MODEL,
            input_spec=SHAPES,
            candidate=MODEL,
            candidate_id="trial",
            gpu="h100",
            error="conflicts with session gpu",
        )


def test_profile_and_session_override_use_the_same_physical_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile: Path = tmp_path / "cpu.json"
    save_profile(GPU_PRESETS["cpu_epyc_9654"], 1.0, profile)
    snapshot: Report = pl.compile_constraints(profile).to_dict()
    path: Path = tmp_path / "ir.json"
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    state: str = str(tmp_path / "session.json")
    args: Report = {"state_path": state, "baseline": MODEL, "input_spec": SHAPES}
    summary: Report = _rpc(
        "session_init",
        **args,
        constraints=snapshot,
        dtype="fp32",
        memory_budget_mb=0,
        min_expected_speedup_x=100,
    )
    assert summary["constraint_revision"] == snapshot["revision"]
    # The intentionally identical candidate is pruned before any timing.
    for i, flag in enumerate(
        (["--gpu", str(profile)], ["--constraints", str(path)], [])
    ):
        record: Report = _cli(
            capsys,
            "eval",
            "--state",
            state,
            *BASE,
            "--candidate",
            MODEL,
            "--id",
            str(i),
            *flag,
        )["record"]
        assert record["status"] == "PRUNED_BEFORE_GPU"
    report: Report = _rpc(
        "session_eval",
        **args,
        candidate=MODEL,
        candidate_id="rpc",
        constraints=snapshot,
    )
    assert report["record"]["status"] == "PRUNED_BEFORE_GPU"


def test_worker_resolves_explicit_precision_in_the_saved_session(
    tmp_path: Path,
) -> None:
    target: pl.ConstraintIR = pl.compile_constraints(
        "cpu_epyc_9654",
        config={"catalogs": {"formats": {"fp32": {"aliases": ["lab32"]}}}},
    )
    args: Report = {
        "state_path": str(tmp_path / "study.json"),
        "baseline": MODEL,
        "input_spec": SHAPES,
    }
    _rpc(
        "session_init",
        **args,
        constraints=target.to_dict(),
        dtype="lab32",
        min_expected_speedup_x=100,
    )
    with pl.use_config({"catalogs": {"formats": {"fp16": {"aliases": ["lab32"]}}}}):
        trial: Report = _rpc(
            "session_eval", **args, candidate=MODEL, candidate_id="trial", dtype="fp32"
        )
        assert trial["record"]["status"] == "PRUNED_BEFORE_GPU"
        _rpc(
            "session_eval",
            **args,
            candidate=MODEL,
            candidate_id="conflict",
            dtype="fp16",
            error="conflicts with session dtype",
        )


def test_ambiguous_targets_and_zero_training_budget_are_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snapshot: Report = pl.compile_constraints("h100").to_dict()
    image: Path = tmp_path / "image.json"
    image.write_text(json.dumps(snapshot), encoding="utf-8")
    for flag, message in [
        (["--gpu", "h100", "--constraints", str(image)], "--constraints"),
        (["--train", "--mem-budget-mb", "0"], "--mem-budget-mb"),
    ]:
        with pytest.raises(SystemExit, match="2"):
            main(["autoloop", "prune", *BASE, "--candidates", MODEL, *flag])
        assert message in capsys.readouterr().err
    args: Report = {
        "baseline": MODEL,
        "input_spec": SHAPES,
        "constraints": snapshot,
        "candidates": [ROW],
    }
    _rpc("prune", **args, gpu="h100", error="either gpu or constraints")
    _rpc("prune", **args, eval_mode=False, memory_budget_mb=0, error="memory_budget_mb")
