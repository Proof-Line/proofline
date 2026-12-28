"""Reopen the physical site after its defining catalogs disappear."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.config import use_config
from proofline.fleet import profiles
from proofline.fleet.system import (
    SystemIR,
    compile_system,
    load_environment,
    load_system,
)
from proofline.hardware.constraints import ConstraintIR, host_configuration
from proofline.hardware.formats import format_spec


def test_compile_and_reopen_custom_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config: Path = tmp_path / "fleet.toml"
    config.write_bytes(
        (Path(__file__).resolve().parents[2] / "examples/fleet.toml").read_bytes()
    )
    device: Path = tmp_path / "device.json"
    image: Path = tmp_path / "environment.json"
    main(["constraints", "--gpu", "h100", "-o", str(device)])
    main(
        [
            "--config",
            str(config),
            "constraints",
            "--constraints",
            str(device),
            "--system",
            "-o",
            str(image),
        ]
    )
    expected: SystemIR = compile_system(config=config)
    assert isinstance(load_environment(device), ConstraintIR)
    config.unlink()
    device.unlink()
    system: SystemIR = load_system(image)
    assert system == expected
    assert system.topology.ranks_per_node == 6
    assert system.storage.parallel_fs_cluster_cap_gbs == 4.0
    assert system.resolve_reliability().restart_recovery_min == 6.0
    assert "test_site" not in profiles.CLUSTER_TOPOLOGY_PRESETS
    main(["constraints", "--constraints", str(image)])
    output: str = capsys.readouterr().out
    assert system.revision() in output and "test_site" in output and "test_fs" in output
    main(["constraints", "--constraints", str(image), "--json"])
    assert json.loads(capsys.readouterr().out) == system.to_dict()


def test_nested_replay_binds_physics_and_retains_query_policy() -> None:
    site: SystemIR = compile_system(
        "h100",
        config={
            "catalogs": {
                "devices": {"h100": {"hourly_usd": 123.45}},
                "fleet": {
                    "wire": {"spine_barrier_us": 11.0},
                    "latency": {"gpu": [1.0, 2.0, 3.0, 4.0]},
                },
                "formats": {"bf16": {"aliases": ["site_dtype"]}},
                "reliability": {
                    "default": {"gpu_afr": 0.3, "checkpoint_mode": "sync_parallel_fs"}
                },
            }
        },
    )
    document: dict[str, Any] = site.to_dict()
    assert "hourly_usd" not in json.dumps(document) and "world_size" not in document
    assert "checkpoint_mode" not in document["reliability"]
    assert "checkpoint_interval_min" not in document["reliability"]
    with use_config(
        {
            "catalogs": {
                "reliability": {
                    "default": {
                        "gpu_afr": 0.8,
                        "checkpoint_interval_min": 7.0,
                        "checkpoint_mode": "sync_object_store",
                    }
                },
                "fleet": {"search": {"tp": [4]}, "latency": {"gpu": [2, 3, 7, 9]}},
            }
        }
    ):
        loaded: SystemIR = SystemIR.from_dict(json.loads(json.dumps(document)))
        with use_config(host_configuration(loaded.device)), loaded.bind():
            assert profiles.search().tp == (4,)
            assert profiles.latency().gpu == (1.0, 2.0, 3.0, 4.0)
            assert profiles._POLICY["wire"] == site.wire
            assert format_spec("site_dtype") == format_spec("bf16")
            rel = loaded.resolve_reliability()
            assert (rel.gpu_afr, rel.checkpoint_interval_min, rel.checkpoint_mode) == (
                0.3,
                7.0,
                "sync_object_store",
            )
            assert loaded.resolve_reliability(gpu_afr=0.1).gpu_afr == 0.1
        assert profiles.latency().gpu == (2, 3, 7, 9)
        assert format_spec("site_dtype") is None


def test_revision_distinguishes_hardware_from_labels_and_numeric_spelling() -> None:
    system: SystemIR = compile_system("h100")
    renamed: SystemIR = replace(
        system,
        topology=replace(system.topology, name="rack"),
        storage=replace(system.storage, name="shared"),
    )
    assert system.revision() == renamed.revision()
    document: dict[str, Any] = system.to_dict()
    document["wire"]["leaf_barrier_us"] = 1.0
    assert SystemIR.from_dict(document).revision() == system.revision()
    for key in ("leaf_bw_uni_gbs_per_gpu", "spine_oversubscription"):
        changed: dict[str, Any] = system.to_dict()
        changed["topology"][key] *= 2
        with pytest.raises(ValueError, match="system.revision"):
            SystemIR.from_dict(changed)
    del document["storage"]["object_store_ttfb_ms"]
    with pytest.raises(ValueError, match="system.storage.*object_store_ttfb_ms"):
        SystemIR.from_dict(document)
