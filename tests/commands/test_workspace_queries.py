"""A workspace bound changes the search, not the captured device or the display cut."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main
from proofline.hardware.constraints import ConstraintIR
from proofline.mcp_server import handle_mcp_message

Report = dict[str, Any]
LOW: Path = (
    Path(__file__).resolve().parents[2] / "examples/physical_rows/low-bandwidth.toml"
)
ROWS: Report = {
    "op_kind": "rmsnorm",
    "num_rows": 4,
    "hidden_dim": 16384,
    "dtype": "bf16",
}
ROW_FLAGS: str = "--rows 4 --hidden 16384 --dtype bf16"


@pytest.fixture(scope="module")
def target() -> ConstraintIR:
    return pl.compile_constraints("h100", config=LOW)


def _rpc(command: str, args: Report) -> Report:
    response: Report | None = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": f"proofline_{command}", "arguments": args},
        }
    )
    assert response and response["id"] == 1
    return response["result"]


def _compare(
    target: ConstraintIR,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    flags: str,
    args: Report,
    expected: Report,
) -> None:
    path: Path = tmp_path / "device.json"
    snapshot: Report = target.to_dict()
    path.write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
    with pl.use_config({"catalogs": {"devices": {"h100": {"BW": 8e12}}}}):
        main([command, *flags.split(), "--constraints", str(path), "--json"])
        cli: Report = json.loads(capsys.readouterr().out)
        rpc: Report = _rpc(command, {**args, "constraints": snapshot})
    assert not rpc["isError"], rpc
    assert cli["constraint_revision"] == target.revision()
    assert (
        cli
        == json.loads(rpc["content"][0]["text"])
        == json.loads(json.dumps(expected, allow_nan=False))
    )


@pytest.mark.parametrize(("budget", "parts"), [(None, 10), (64, 4), (0, 1)])
def test_row_workspace_before_top_one(
    budget: int | None,
    parts: int,
    target: ConstraintIR,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args: Report = {**ROWS, "lowering": "triton", "top_k": 1}
    flags: str = f"reduction {ROW_FLAGS} --op rmsnorm --lowering triton --top-k 1"
    if budget is not None:
        args["max_workspace_bytes"] = budget
        flags += f" --max-workspace-bytes {budget}"
    expected: Report = pl.solve_fused_reduction_schedule(device=target, **args)
    assert expected["domain"]["max_workspace_bytes"] == budget
    assert expected["best_schedule"]["split_row"] == parts
    assert expected["best_schedule"]["workspace_bytes"] == (
        16 * parts if parts > 1 else 0
    )
    _compare(
        target,
        tmp_path,
        capsys,
        "schedule",
        flags,
        {"family": "reduction", **args},
        expected,
    )


def test_scaffold_emits_the_budgeted_row_partition(
    target: ConstraintIR, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args: Report = {**ROWS, "backend": "triton", "max_workspace_bytes": 64}
    expected: Report = pl.synthesize_kernel_scaffold("reduction", target, **args)
    assert expected["schedule_summary"]["workspace_bytes"] == 64
    assert "SPLITS=4," in expected["code"]
    _compare(
        target,
        tmp_path,
        capsys,
        "forge",
        f"scaffold reduction {ROW_FLAGS} --op-kind rmsnorm --backend triton --max-workspace-bytes 64",
        {"action": "scaffold", "family": "reduction", **args},
        expected,
    )


def test_attention_zero_budget_keeps_one_owner(
    target: ConstraintIR, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args: Report = {
        "num_q_heads": 8,
        "num_kv_heads": 1,
        "q_len": 1,
        "kv_len": 1024,
        "max_workspace_bytes": 0,
    }
    expected: Report = pl.solve_attention_schedule(device=target, **args)
    assert expected["domain"]["workspace_limit_bytes"] == 0
    assert expected["best_schedule"]["split_kv"] == 1
    _compare(
        target,
        tmp_path,
        capsys,
        "schedule",
        "attention --heads 8 --kv-heads 1 --q-len 1 --kv-len 1024 --max-workspace-bytes 0",
        {"family": "attention", **args},
        expected,
    )


def test_gemm_certificate_uses_the_same_budget_as_search(
    target: ConstraintIR, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("z3")
    shape: Report = {"m": 64, "n": 128, "k": 512, "dtype": "bf16"}
    args: Report = {**shape, "max_workspace_bytes": 64}
    expected: Report = pl.solve_gemm_schedule(device=target, **args, top_k=1)
    proof: Report = pl.prove_schedule_z3(device=target, **args)
    assert proof["n_domain_candidates"] == expected["n_feasible"]
    assert (
        expected["n_feasible"]
        < pl.solve_gemm_schedule(device=target, **shape)["n_feasible"]
    )
    _compare(
        target,
        tmp_path,
        capsys,
        "schedule",
        "gemm --m 64 --n 128 --k 512 --dtype bf16 --max-workspace-bytes 64 --top-k 1 --z3",
        {"family": "gemm", **args, "top_k": 1, "use_z3": True},
        {**expected, "z3_certificate": proof},
    )


@pytest.mark.parametrize(
    ("command", "args", "flags"),
    [
        ("schedule", {"family": "reduction"}, ["reduction"]),
        ("forge", {"action": "scaffold", "family": "gemm"}, ["scaffold", "gemm"]),
    ],
)
def test_workspace_requires_nonnegative_bytes(
    command: str, args: Report, flags: list[str]
) -> None:
    with pytest.raises(SystemExit, match="2"):
        main([command, *flags, "--max-workspace-bytes", "-1"])
    for bad in (None, False, -1, 0.5, "0"):
        result: Report = _rpc(command, {**args, "max_workspace_bytes": bad})
        assert (
            result["isError"] and "max_workspace_bytes" in result["content"][0]["text"]
        )


def test_budget_is_specific_to_split_searches() -> None:
    for cmd, args in (
        ("schedule", {"family": "moe"}),
        ("forge", {"action": "launch", "kernel_est_us": 1}),
    ):
        result: Report = _rpc(cmd, {**args, "max_workspace_bytes": 0})
        assert (
            result["isError"] and "unsupported argument" in result["content"][0]["text"]
        )


def test_terminal_identifies_the_shortfall_on_the_requested_slice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(
        [
            "schedule",
            "gemm",
            "--gpu",
            "h100",
            "--backend",
            "triton",
            "--dtype",
            "bf16",
            "--m",
            "64",
            "--n",
            "128",
            "--k",
            "65536",
            "--inspect",
            "16",
            "16",
            "16",
            "2",
            "--inspect-split-k",
            "3",
            "--max-workspace-bytes",
            "98303",
            "--top-k",
            "1",
        ]
    )
    text: str = capsys.readouterr().out
    assert "Partial storage: 98304 B, split upper bound=2" in text
    assert "effective limit=98303 B" in text
    assert "split_k=2" in text


@pytest.mark.parametrize("verb", ["schedule reduction", "forge scaffold reduction"])
def test_terminal_distinguishes_hardware_from_request(
    verb: str, target: ConstraintIR, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path: Path = tmp_path / "device.json"
    path.write_text(json.dumps(target.to_dict()), encoding="utf-8")
    physical: int = int(target.profile.usable_vram_bytes())
    query: int = physical + 1
    main(
        [
            *verb.split(),
            *ROW_FLAGS.split(),
            "--constraints",
            str(path),
            "--max-workspace-bytes",
            str(query),
        ]
    )
    assert (
        f"physical={physical} B | query={query} B | effective limit={physical} B"
        in capsys.readouterr().out
    )
