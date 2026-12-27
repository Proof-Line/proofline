"""Reprice one semantic program with independent physical snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.config import use_config
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.source import SourceSession, compile_files, from_ir, from_spec

Record = dict[str, Any]


def test_session_uses_physical_value_not_preset_or_object_identity(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x, a, b):\n"
        "        return (x @ a) @ b\n",
        encoding="utf-8",
    )
    session: SourceSession = SourceSession()
    options: Record = {
        "stage": "optimize",
        "entry": "Model",
        "inputs": {"x": [4096, 128], "a": [128, 64], "b": [64, 128]},
        "semantics": "algebraic",
        "backend": "torch",
    }

    def query(**kwargs: Any) -> Record:
        return compile_files(model, session=session, **options, **kwargs)

    original: Record = query(gpu="h100")
    pinned: ConstraintIR = ConstraintIR.from_dict(compile_constraints("h100").to_dict())
    rebound: Record = query(constraints=pinned)
    assert session.reused_query
    assert rebound == original
    assert rebound["optimization"]["functions"] == original["optimization"]["functions"]
    assert rebound["deployment"]["target"]["constraint_revision"] == pinned.revision()
    with use_config({"catalogs": {"devices": {"h100": {"BW": 1e12}}}}):
        slow: Record = query(gpu="h100", emit_patch=tmp_path / "model.patch")
        assert session.stats["reused_image"] and session.stats["reused_linkage"]
        assert not session.reused_query
        assert slow["program"] == original["program"]
        assert slow["linkage"] == original["linkage"]
        assert slow["deployment"]["target"]["constraint_revision"] != pinned.revision()
        assert (
            slow["optimization"]["functions"][0]["decisions"][0]["selected"] == "tiled"
        )
        assert (
            original["optimization"]["functions"][0]["decisions"][0]["selected"]
            == "original"
        )
        assert "x @ (a @ b)" in (tmp_path / "model.patch").read_text(encoding="utf-8")
        assert query(constraints=pinned) == rebound
        assert session.reused_query
    # An architecture-only overlay changes the physical decision domain even
    # if this particular matrix chain gets the same price and winning order.
    with use_config({"catalogs": {"architectures": {"sm90": {"smem_banks": 64}}}}):
        changed: Record = query(gpu="h100")
        assert not session.reused_query and session.stats["reused_linkage"]
        assert (
            changed["deployment"]["target"]["constraint_revision"] != pinned.revision()
        )


def test_profile_overlays_are_local_and_separate_from_query_options() -> None:
    image: Record = from_spec(
        {
            "name": "pair",
            "inputs": {
                name: {"shape": [16, 64], "dtype": "fp16"} for name in ("x", "y")
            },
            "nodes": [{"name": "sum", "op": "add", "inputs": ["x", "y"]}],
            "outputs": ["sum"],
        }
    )
    with use_config(
        {
            "defaults": {"analysis": {"gpu": "custom"}},
            "catalogs": {
                "devices": {
                    "custom": {
                        "extends": "h100",
                        "BW": 1.5e12,
                        "q_half_bytes": 4_000_000,
                    }
                },
                "architectures": {"sm90": {"max_smem_per_cta_kb": 72}},
                "formats": {"fp16": {"rates": [{"source": "F", "scale": 0.25}]}},
            },
        }
    ):
        base: ConstraintIR = compile_constraints()
        preset: ConstraintIR = compile_constraints("h100")

        def target(**kwargs: Any) -> Record:
            return from_ir(image, stage="optimize", **kwargs)["optimization"]["target"]

        configured: Record = target()
        assert configured["constraint_revision"] == base.revision()
        assert configured["limits"]["shared_bytes_per_cta"] == 72 * 1024
        assert configured["peak_flops"] == base.profile.peak_flops("fp16")
        assert configured["bandwidth"] == 1.5e12
        assert configured["cost_model"] == "ktier"
        assert configured["q_half_bytes"] == 4_000_000
        assert "cost_model" not in target(cost_model="legacy")
        profile: Record = {
            "gpu": "h100",
            "smem_per_sm_kb": 32,
            "BW": 7e11,
            "format_rates": {"half": 17e12},
            "minimum_gain": 0.5,
            "reuse": 10,
            "memory_budget": "2KiB",
        }
        adjusted: Record = target(profile=profile)
        assert adjusted["constraint_revision"] == preset.revision()
        assert adjusted["physical_overrides"] == [
            "BW",
            "format_rates.fp16",
            "smem_per_sm_kb",
        ]
        assert adjusted["limits"]["shared_bytes_per_cta"] == 32 * 1024
        assert adjusted["peak_flops"] == 17e12
        assert adjusted["memory_budget"] == 2048
        assert (
            target(gpu="custom", profile=profile)["constraint_revision"]
            == base.revision()
        )
        assert (
            target(constraints=base, profile=profile)["constraint_revision"]
            == base.revision()
        )
        assert target() == configured

    assert "constraint_revision" not in target()
    assert target(constraints=base)["peak_flops"] == configured["peak_flops"]
    with pytest.raises(ValueError, match="either gpu or constraints"):
        target(gpu="h100", constraints=base)


def _limited_device(capacity: int, *, unified: bool = False) -> ConstraintIR:
    device: Record = {"usable_vram_gb": capacity / 1024**3, "unified_memory": unified}
    return compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": device}}}
    )


def test_complete_calibration_supplies_limits_and_preserves_query_terms(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        "import torch\nclass Model(torch.nn.Module):\n"
        "    def forward(self, x, w): return torch.relu(x @ w)\n",
        encoding="utf-8",
    )
    readings: Record = {
        "name": "calibrated",
        "arch": "sm86",
        "vendor": "nvidia",
        "F": 32e12,
        "F_fp32": 8e12,
        "BW": 4e11,
        "t": 8e-6,
        "tau_graph": 1.5e-6,
        "tau_eager": 8e-6,
        "sm_count": 46,
        "smem_per_sm_kb": 9,
    }
    path: Path = tmp_path / "device.json"
    path.write_text(json.dumps(readings), encoding="utf-8")
    request: Record = {
        "stage": "optimize",
        "entry": "Model",
        "inputs": {"x": [256, 1024], "w": [1024, 64]},
        "semantics": "numerical",
        "backend": "triton",
        "dispatch": "static",
    }
    with use_config({"defaults": {"analysis": {"gpu": "h100"}}}):
        explicit: Record = compile_files(
            model, **request, objective="memory", gpu=str(path)
        )
        mixed: Record = compile_files(
            model, **request, profile={**readings, "objective": "memory"}
        )
    target: Record = mixed["deployment"]["target"]
    assert target["constraint_revision"] == compile_constraints(path).revision()
    assert target["limits"] == explicit["deployment"]["target"]["limits"]
    assert target["host_launch_us"] == 8
    assert target["peak_flops"] == 8e12 and target["objective"] == "memory"
    assert mixed["optimization"]["functions"] == explicit["optimization"]["functions"]
    fused: Record = mixed["optimization"]["functions"][0]["gpu_choices"][0][
        "alternatives"
    ][0]
    schedule: Record = fused["launches"][0]["schedule"]
    # The 9 KiB calibration includes a 1 KiB CTA reservation. Smaller
    # panels can afford more stages than the original 32³ schedule.
    limit: int = schedule["domain"]["max_shared_bytes"]
    assert limit == 8 * 1024
    rows: int = next(b["block"] for b in schedule["buckets"] if b["limit"] >= 256)
    columns: int = schedule["columns"]
    panels: int = (rows + columns) * schedule["depth"] * schedule["stages"]
    assert fused["cost"]["scratch"] == 4 * max(panels, rows * columns) <= limit
    inherited: Record = compile_files(
        model, **request, profile={"extends": "t4", "memory_budget": "2KiB"}
    )
    assert inherited["deployment"]["target"]["constraint_revision"] == (
        compile_constraints("t4").revision()
    )
    assert inherited["deployment"]["target"]["memory_budget"] == 2048


def test_snapshot_must_fit_even_with_a_pin_or_earlier_fast_measurement(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "project.py"
    model.write_text(
        """from torch import nn
from torch.nn import functional as F
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(1024, 1024)
    def forward(self, x):
        return F.silu(self.a(x))
"""
    )
    prepack: str = "triton.prepack_epilogue"
    pin: Record = {"choices": {"gpu_linear": prepack}}
    times: Record = {"original": 50, prepack: 1, "triton.linear_epilogue": 10}
    readings: Record = {"measurements": {"gpu_linear": times}}

    def publish(
        label: str, physical: ConstraintIR, profile: Record, rows: int | str = 16
    ) -> str:
        destination: Path = tmp_path / label
        report: Record = compile_files(
            model,
            stage="optimize",
            entry="Layer",
            inputs={"x": {"shape": [rows, 1024], "device": "cuda:0", "dtype": "fp32"}},
            frozen=True,
            backend="triton",
            semantics="numerical",
            constraints=physical,
            profile=profile,
            emit_source=destination,
        )
        deployment: Record = report["deployment"]
        selected: Record = next(
            d for d in deployment["decisions"] if d["rule"] == "gpu_linear"
        )
        assert deployment["target"]["memory_budget"] is None
        snapshot: bool = any(
            "_transpose_rhs" in helper.read_text(encoding="utf-8")
            for helper in destination.glob("_proofline_gpu*.py")
        )
        assert snapshot == (selected["selected"] == prepack)
        if not snapshot:
            assert deployment["memory"]["retained_bytes"] == 0
            issue: str = next(
                a["resource_issue"]
                for fn in report["optimization"]["functions"]
                for cut in fn["gpu_choices"]
                for a in cut["alternatives"]
                if a["name"] == "prepack_epilogue"
            )
            assert "4194304 bytes" in issue and "1048576 bytes" in issue
            if selected["requested"]:
                assert issue in selected["reason"]
        return str(selected["selected"])

    small: ConstraintIR = _limited_device(1 << 20)
    assert publish("pinned", small, pin, rows="N") == "original"
    assert publish("measured", small, readings) == "triton.linear_epilogue"
    assert publish("fits", _limited_device(4 << 20), pin) == prepack
    assert publish("unified", _limited_device(1 << 20, unified=True), pin) == prepack
    # Changing a traffic price cannot change the FP32 allocation at this ABI.
    assert publish("narrow", small, {**pin, "element_bytes": 1}) == "original"
    assert (
        publish("wide", _limited_device(4 << 20), {**pin, "element_bytes": 8})
        == prepack
    )


def test_materialized_output_needs_space_even_when_its_consumer_is_a_library(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x, y, z):
        h = torch.relu(x + y)
        return h @ z
"""
    )
    times: Record = {
        "original": 50,
        "triton.library_gemm": 1,
        "triton.materialize": 2,
        "triton.tile_recompute": 4,
    }
    # The catalog models a compressed transfer but the materialized edge is
    # an FP32 tensor. Its 1 MiB allocation exceeds the 512 KiB available.
    physical: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "devices": {"h100": {"usable_vram_gb": 512 / 1024**2}},
                "formats": {"fp32": {"storage_bytes": 1}},
            }
        },
    )
    report: Record = compile_files(
        model,
        stage="optimize",
        entry="Layer",
        inputs={"x": [256, 1024], "y": [256, 1024], "z": [1024, 64]},
        backend="triton",
        semantics="numerical",
        constraints=physical,
        memory_budget="8MiB",
        profile={"measurements": {"gpu_tile": times}},
    )
    target: Record = report["deployment"]["target"]
    assert target["element_bytes"] == 1
    assert target["memory_budget"] == 8 << 20
    assert target["usable_vram_bytes"] == 512 << 10
    rejected: set[str] = {
        a["name"]
        for fn in report["optimization"]["functions"]
        for cut in fn["gpu_choices"]
        for a in cut["alternatives"]
        if "resource_issue" in a
    }
    assert {"materialize", "library_gemm"} <= rejected
    tile: Record = next(
        d for d in report["deployment"]["decisions"] if d["rule"] == "gpu_tile"
    )
    assert tile["selected"] == "triton.tile_recompute"


def test_target_alias_binds_implementation_without_rewriting_saved_input_types() -> (
    None
):
    physical: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"formats": {"fp16": {"aliases": ["special"]}}}}
    )
    options: Record = {
        "stage": "optimize",
        "backend": "triton",
        "semantics": "numerical",
        "constraints": ConstraintIR.from_dict(physical.to_dict()),
    }
    spec: Record = {
        "name": "project",
        "inputs": {"x": [256, 512], "w": [512, 128]},
        "nodes": [
            {"op": "matmul", "name": "y", "inputs": ["x", "w"]},
            {"op": "relu", "name": "z", "inputs": ["y"]},
        ],
        "outputs": ["z"],
    }
    image: Record = from_spec(spec)
    reference: Record = from_ir(image, dtype="fp16", **options)
    assert reference["optimization"]["functions"][0]["gpu_choices"]
    assert from_ir(image, dtype="special", **options) == reference
    inputs: Record = {
        name: {"shape": shape, "dtype": "special"}
        for name, shape in spec["inputs"].items()
    }
    snapshot: Record = from_spec({**spec, "inputs": inputs})
    for result in (
        from_ir(snapshot, **options),
        from_ir(image, inputs=inputs, **options),
    ):
        plan: Record = result["optimization"]
        assert plan["target"]["dtype"] == "fp16"
        assert not plan["target"]["explicit_dtype"]
        cut: Record = plan["functions"][0]["gpu_choices"][0]
        assert cut["dtype"] == "fp16"
        assert "port_issue" not in cut["alternatives"][0]
    assert snapshot["program"]["functions"][0]["terms"][0]["type"]["dtype"] == "special"
    assert from_ir(snapshot, **options)["program"] == snapshot["program"]


def test_standard_op_pin_from_another_machine_retains_its_reason(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "net.py"
    source.write_text(
        """import torch
class Test(torch.nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)
"""
    )

    def select(gpu: str) -> Record:
        report: Record = compile_files(
            source,
            stage="optimize",
            entry="Test",
            inputs={"x": {"shape": [64, 64], "dtype": "bf16"}},
            semantics="numerical",
            backend="triton",
            dispatch="static",
            gpu=gpu,
            profile={"choices": {"silu": "triton.silu"}},
        )
        return next(d for d in report["deployment"]["decisions"] if d["rule"] == "silu")

    assert select("h100")["selected"] == "triton.silu"
    older: Record = select("v100")
    assert older["requested"] and older["selected"] == "original"
    assert "triton.silu unavailable" in older["reason"]
