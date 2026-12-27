"""One saved model and site cross the cluster CLI and MCP after catalog removal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline import compile_constraints, compile_serving_ir
from proofline.cli import main
from proofline.commands.mcp.cluster import description
from proofline.commands.mcp.registry import dispatch

Record = dict[str, Any]


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> Record:
    main([*args, "--json"])
    return json.loads(capsys.readouterr().out)


def test_one_site_all_cluster_studies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config: Path = tmp_path / "site.toml"
    config.write_text("""version = 1

[catalogs.devices.lab]
extends = "h100"
name = "Detached lab"
BW = 2.45e12
hourly_usd = 99.0

[catalogs.topologies.lab]
extends = "h100_8gpu_ib_ndr_rail"
ranks_per_node = 4
scale_up_domain_size = 4
leaf_bw_uni_gbs_per_gpu = 27.0

[catalogs.storage.archive]
extends = "tier1_lustre_nvme"
parallel_fs_cluster_cap_gbs = 3.0

[catalogs.reliability.default]
gpu_afr = 0.7
rank_jitter_cv = 0.08

[catalogs.models.custom]
extends = "llama3-8b"
name = "Detached decoder"
n_layers = 24
""")
    site: Path = tmp_path / "site.json"
    semantic: Path = tmp_path / "model.json"
    main(
        [
            "--config",
            str(config),
            "constraints",
            "--system",
            "--gpu",
            "lab",
            "--topology",
            "lab",
            "--storage",
            "archive",
            "-o",
            str(site),
        ]
    )
    main(
        [
            "--config",
            str(config),
            "source",
            "compile",
            "--from",
            "llm",
            "custom",
            "-o",
            str(semantic),
        ]
    )
    config.unlink()
    capsys.readouterr()
    environment: Record = json.loads(site.read_text())
    model: Record = json.loads(semantic.read_text())
    results: dict[str, Record] = {}
    for action in ("numbers", "train", "recommend-train", "serve"):
        cmd: list[str] = [
            "cluster",
            action,
            "--world-size",
            "64",
            "--constraints",
            str(site),
        ]
        args: Record = {
            "action": action.replace("-", "_"),
            "model": model,
            "constraints": environment,
            "world_size": 64,
        }
        if action == "numbers":
            cmd.extend(["--ir", str(semantic)])
        else:
            cmd.extend(["--from", "ir", str(semantic), "--hourly-usd", "1.25"])
            args["hourly_usd"] = 1.25
        if action == "train":
            cmd.extend(["--ckpt-mode", "sync_parallel_fs"])
            args["checkpoint_mode"] = "sync_parallel_fs"
        result: Record = _cli(capsys, *cmd)
        assert result["constraint_revision"] == environment["device"]["revision"]
        assert result["system_revision"] == environment["revision"]
        assert result["device"] == "Detached lab"
        assert result.get("model", result.get("reference_model")) == "Detached decoder"
        assert result == dispatch("proofline_cluster", args)
        results[action] = result

    assert len({row["semantic_revision"] for row in results.values()}) == 1
    assert results["numbers"]["topology"]["ranks_per_node"] == 4
    assert results["train"]["storage"]["parallel_fs_cluster_cap_gbs"] == 3.0
    assert results["train"]["fleet_hourly_usd"] == 80
    assert results["train"]["reliability"]["checkpoint_mode"] == "sync_parallel_fs"
    assert results["recommend-train"]["best"]["fleet_hourly_usd"] == 80
    assert results["serve"]["topology"]["leaf_bw_uni_gbs_per_gpu"] == 27.0

    # Reconciliation takes just the prediction and observed evidence.
    prediction: Path = tmp_path / "prediction.json"
    prediction.write_text(json.dumps(results["serve"]))
    site.unlink()
    semantic.unlink()
    observed: list[Record] = [{"ttft_ms": 200.0, "tpot_ms": 30.0}]
    log: Path = tmp_path / "log.json"
    log.write_text(json.dumps(observed))
    replay: Record = _cli(
        capsys,
        "cluster",
        "reconcile",
        "--prediction",
        str(prediction),
        "--serving-log",
        str(log),
    )
    assert replay == dispatch(
        "proofline_cluster",
        {
            "action": "reconcile",
            "prediction": results["serve"],
            "serving_log": observed,
        },
    )
    for key in ("semantic_revision", "constraint_revision", "system_revision"):
        assert replay[key] == results["serve"][key]


def test_cluster_device_image_with_selector_and_repricing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    device: Path = tmp_path / "machine.json"
    machine: Record = compile_constraints("h100").to_dict()
    device.write_text(json.dumps(machine))
    original: Record = _cli(
        capsys,
        "cluster",
        "train",
        "llama3-8b",
        "--constraints",
        str(device),
        "--hourly-usd",
        "2",
    )
    wire: Record = dispatch(
        "proofline_cluster",
        {
            "action": "train",
            "model": compile_serving_ir("llama3-8b")["program"],
            "constraints": machine,
            "hourly_usd": 1.0,
        },
    )
    assert (
        original["constraint_revision"]
        == wire["constraint_revision"]
        == machine["revision"]
    )
    assert original["T_step_ideal_ms"] == wire["T_step_ideal_ms"]
    assert original["fleet_hourly_usd"] == 2 * wire["fleet_hourly_usd"]
    with pytest.raises(SystemExit):
        main(
            [
                "cluster",
                "train",
                "llama3-8b",
                "--gpu",
                "h100",
                "--constraints",
                str(device),
            ]
        )
    with pytest.raises(SystemExit):
        main(["cluster", "numbers", "--model", "llama3-8b", "--ir", str(device)])
    with pytest.raises(ValueError, match="gpu or constraints"):
        dispatch(
            "proofline_cluster",
            {"action": "numbers", "constraints": machine, "gpu": "h100"},
        )


def test_cluster_schema_excludes_duplicate_target_and_cross_action_fields() -> None:
    schema: Record = description()["inputSchema"]
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.validators.validator_for(schema)(schema)
    base: Record = {
        "model": compile_serving_ir("llama3-8b"),
        "constraints": compile_constraints("h100").to_dict(),
    }
    for action in ("numbers", "train", "recommend_train", "serve"):
        assert validator.is_valid({**base, "action": action})
        assert not validator.is_valid({**base, "action": action, "gpu": "h100"})
    assert not validator.is_valid({**base, "action": "numbers", "hourly_usd": 1.25})
    assert not validator.is_valid({**base, "action": "reconcile", "nccl_trace": []})
