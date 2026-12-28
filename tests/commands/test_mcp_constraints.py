"""Use the same physical image in CLI and JSON-RPC under a conflicting catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main
from proofline.mcp_server import handle_mcp_message

Report = dict[str, Any]
MODEL: str = (
    f"{Path(__file__).resolve().parents[2] / 'examples/physical/model.py'}:Projection"
)
SHAPES: str = "256,128;128,64"
SERVER: Report = {
    "defaults": {"analysis": {"gpu": "h100"}},
    "catalogs": {
        "devices": {"h100": {"name": "Server H100", "smem_per_sm_kb": 32}},
        "formats": {"bf16": {"aliases": ["lab_float"]}},
    },
}


@pytest.fixture(scope="module")
def snapshot() -> Report:
    config: Report = {
        "catalogs": {
            "devices": {"h100": {"name": "Client H100", "smem_per_sm_kb": 64}},
            "formats": {"fp32": {"aliases": ["lab_float", "float32"]}},
        }
    }
    return pl.compile_constraints("h100", config=config).to_dict()


def _rpc(method: str, **params: Any) -> Report:
    response: Report | None = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 29, "method": method, "params": params}
    )
    assert response and response["id"] == 29
    return response["result"]


def _call(command: str, args: Report, *, error: str | None = None) -> Report:
    result: Report = _rpc("tools/call", name=f"proofline_{command}", arguments=args)
    text: str = result["content"][0]["text"]
    if error is not None:
        assert result["isError"] and error in text, text
        return {}
    assert not result["isError"], text
    return json.loads(text)


def _compare(
    command: str,
    args: Report,
    cli: list[str],
    snapshot: Report,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> Report:
    path: Path = tmp_path / "device.json"
    path.write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
    with pl.use_config(SERVER):
        main([command, *cli, "--constraints", str(path), "--json"])
        expected: Report = json.loads(capsys.readouterr().out)
        path.unlink()
        observed: Report = _call(command, {**args, "constraints": snapshot})
        assert observed["constraint_revision"] == snapshot["revision"]
        assert pl.format_spec("lab_float") == pl.FORMATS["bf16"]
        if command == "compile":
            # The two destinations belong to different publication requests.
            cli_patch: bytes = Path(expected.pop("patch")).read_bytes()
            assert cli_patch and cli_patch == Path(observed.pop("patch")).read_bytes()
        assert observed == expected
        return observed


@pytest.mark.parametrize("family", ["gemm", "attention", "moe", "reduction"])
def test_schedule(
    family: str, snapshot: Report, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args: Report = {"family": family, "dtype": "lab_float", "top_k": 1}
    cli: list[str] = [family, "--dtype", "lab_float", "--top-k", "1"]
    if family == "gemm":
        args.update(m=128, n=64, k=256, inspect=[32, 32, 32, 4])
        cli.extend(
            [
                "--m",
                "128",
                "--n",
                "64",
                "--k",
                "256",
                "--inspect",
                "32",
                "32",
                "32",
                "4",
            ]
        )
    result: Report = _compare("schedule", args, cli, snapshot, tmp_path, capsys)
    assert result["device"] == "Client H100"
    if family == "gemm":
        assert result["domain"]["physical"]["shared_bytes_per_cta"] == 63 * 1024


@pytest.mark.parametrize(
    ("args", "cli"),
    [
        ({"action": "launch", "kernel_est_us": 1.5}, ["launch", "--exec-us", "1.5"]),
        ({"action": "iterate", "kernel_floor_us": 2.0}, ["iterate", "--floor-us", "2"]),
        (
            {
                "action": "scaffold",
                "family": "gemm",
                "dtype": "lab_float",
                "m": 128,
                "n": 64,
                "k": 256,
            },
            [
                "scaffold",
                "gemm",
                "--dtype",
                "lab_float",
                "--m",
                "128",
                "--n",
                "64",
                "--k",
                "256",
            ],
        ),
        (
            {
                "action": "fx_codegen",
                "target": MODEL,
                "input_shape": SHAPES,
                "dtype": "lab_float",
                "verify_cpu": False,
            },
            [
                "fx-codegen",
                MODEL,
                "--input",
                SHAPES,
                "--dtype",
                "lab_float",
                "--no-verify-cpu",
            ],
        ),
    ],
)
def test_forge(
    args: Report,
    cli: list[str],
    snapshot: Report,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result: Report = _compare("forge", args, cli, snapshot, tmp_path, capsys)
    assert result["device"] == "Client H100"


def test_optimizer_and_compiler_preserve_the_same_format(
    snapshot: Report, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args: Report = {"target": MODEL, "input_spec": SHAPES, "dtype": "lab_float"}
    cli: list[str] = [MODEL, "--input", SHAPES, "--dtype", "lab_float"]
    optimized: Report = _compare(
        "optimize",
        {**args, "depth": "kernel", "emit_triton": True},
        [*cli, "--depth", "kernel", "--emit-triton"],
        snapshot,
        tmp_path,
        capsys,
    )
    assert optimized["workload_identity"]["dtype_canonical"] == "fp32"
    profile: Report = {
        "shapes": [{"shape": [256, 128], "reference_us": 12, "kernel_us": 1}]
    }
    path: Path = tmp_path / "workload.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    compiled: Report = _compare(
        "compile",
        {
            **args,
            "backend": "triton",
            "semantics": "numerical",
            "profile": profile,
            "emit_patch": str(tmp_path / "rpc" / "model.patch"),
        },
        [
            *cli,
            "--backend",
            "triton",
            "--semantics",
            "numerical",
            "--profile",
            str(path),
            "--emit-patch",
            str(tmp_path / "cli" / "model.patch"),
        ],
        snapshot,
        tmp_path,
        capsys,
    )
    assert compiled["trace_dtype"] == "float32"
    assert compiled["decisions"][0]["status"] == "applied"


def test_target_exclusivity_in_schemas_and_calls(
    snapshot: Report, tmp_path: Path
) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schemas: dict[str, Report] = {
        row["name"]: row["inputSchema"] for row in _rpc("tools/list")["tools"]
    }
    patch: Path = tmp_path / "ambiguous.patch"
    requests: dict[str, Report] = {
        "compile": {"target": MODEL, "emit_patch": str(patch)},
        "fit": {"target": "llama3-8b"},
        "optimize": {"target": MODEL, "input_spec": SHAPES},
        "forge": {"action": "launch", "kernel_est_us": 1},
        "schedule": {"family": "gemm"},
    }
    for command, args in requests.items():
        schema: Report = schemas[f"proofline_{command}"]
        jsonschema.validate({**args, "constraints": snapshot}, schema)
        both: Report = {**args, "constraints": snapshot, "gpu": "h100"}
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(both, schema)
        _call(command, both, error="either gpu or constraints")
    assert not patch.exists()


def test_invalid_environment_and_default_recovery(snapshot: Report) -> None:
    query: Report = {"family": "gemm", "m": 32, "n": 32, "k": 64}
    with pl.use_config(SERVER):
        for value in (None, "/not/a/server/file.json"):
            _call(
                "schedule",
                {**query, "constraints": value},
                error="inline Constraint IR",
            )
        altered: Report = {**snapshot, "revision": "stale"}
        _call(
            "schedule", {**query, "constraints": altered}, error="constraints.revision"
        )
        assert (
            _call("schedule", {**query, "constraints": snapshot})["device"]
            == "Client H100"
        )
        assert _call("schedule", query)["device"] == "Server H100"
