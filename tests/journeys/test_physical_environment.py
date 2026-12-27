"""Use the two portable inputs on a worker with a different local configuration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main
from proofline.hardware.arch_specs import get_arch_capability

EXAMPLE: Path = Path(__file__).resolve().parents[2] / "examples/physical"
Record = dict[str, Any]


def test_same_program_and_different_physical_limits_reach_the_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PROOFLINE_CONFIG", raising=False)
    worker: str = """import sys
from proofline.cli import main
main(sys.argv[1:])
assert "torch" not in sys.modules and "triton" not in sys.modules
"""

    def run(*arguments: str) -> Record:
        result: str = subprocess.check_output(
            [sys.executable, "-c", worker, *arguments, "--json"],
            cwd=tmp_path,
            text=True,
        )
        return json.loads(result)

    config: Path = tmp_path / "target.toml"
    config.write_bytes((EXAMPLE / "target.toml").read_bytes())
    model: Record = run(
        "source", "compile", str(EXAMPLE / "model.py"), "-o", "model.json"
    )
    target: Record = run("--config", "target.toml", "constraints", "-o", "gpu.json")
    assert target == pl.load_constraints(tmp_path / "gpu.json").to_dict()
    assert target == pl.compile_constraints(config=config).to_dict()
    assert target["revision"] != pl.compile_constraints("h100").revision()

    def publish(name: str, *environment: str) -> tuple[Record, bytes]:
        report: Record = run(
            "source",
            "optimize",
            "--from",
            "ir",
            "model.json",
            "--entry",
            "Projection",
            "--project-root",
            str(EXAMPLE),
            "--input",
            "x=256,1024:fp32",
            "--input",
            "weight=1024,64:fp32",
            "--backend",
            "triton",
            "--semantics",
            "numerical",
            "--objective",
            "memory",
            "--dispatch",
            "static",
            "--emit-source",
            name,
            *environment,
        )
        assert report["program"] == model["program"]
        (helper,) = (tmp_path / name).glob("_proofline_gpu*.py")
        (region,) = report["deployment"]["device_regions"]
        assert region["providers"] == ["triton"]
        return report["optimization"], helper.read_bytes()

    baseline, full = publish("stock", "--gpu", "h100")
    configured, reduced = publish("configured", "--config", "target.toml")
    config.unlink()
    replay, detached = publish("replay", "--constraints", "gpu.json")
    assert configured == replay and reduced == detached
    assert replay["target"]["constraint_revision"] == target["revision"]
    assert replay["target"]["limits"]["shared_bytes_per_cta"] == 16 * 1024
    assert baseline["target"]["peak_flops"] == replay["target"]["peak_flops"]

    def product(plan: Record, helper: bytes) -> Record:
        (cut,) = plan["functions"][0]["gpu_choices"]
        fused: Record = next(
            row for row in cut["alternatives"] if row["name"] == "fuse"
        )
        (launch,) = fused["launches"]
        schedule: Record = launch["schedule"]
        rows: int = next(b["block"] for b in schedule["buckets"] if b["limit"] >= 256)
        depth: int = schedule["depth"]
        columns: int = schedule["columns"]
        stages: int = schedule["stages"]
        shared: int = 4 * max((rows + columns) * depth * stages, rows * columns)
        assert schedule["domain"]["scope"] == "shape"
        assert (
            fused["cost"]["scratch"] == shared <= schedule["domain"]["max_shared_bytes"]
        )
        assert f"tl.cdiv(k, {depth})".encode() in helper
        assert f"tl.cdiv(n, {columns})".encode() in helper
        assert f"num_stages={stages},".encode() in helper
        return schedule

    wide: Record = product(baseline, full)
    tight: Record = product(replay, reduced)
    assert wide["domain"]["candidates"] > tight["domain"]["candidates"] > 0
    assert tight["domain"]["max_shared_bytes"] == 16 * 1024
    assert wide != tight and full != reduced

    # Inspect the same pipeline in a second query. The physical change
    # happens before ranking, and the saved environment needs no TOML.
    gemm: tuple[str, ...] = (
        "schedule",
        "gemm",
        "--m",
        "256",
        "--n",
        "64",
        "--k",
        "1024",
        "--dtype",
        "fp32",
        "--inspect",
        "32",
        "32",
        "32",
        "4",
        "--top-k",
        "1",
    )
    a: Record = run(*gemm, "--gpu", "h100")
    b: Record = run(*gemm, "--constraints", "gpu.json")
    assert a["n_candidates_evaluated"] > b["n_candidates_evaluated"] > 0
    assert a["domain"]["panels"] > b["domain"]["panels"]
    assert (
        a["domain"]["slice"]["stage_bytes"]
        == b["domain"]["slice"]["stage_bytes"]
        == 8256
    )
    assert a["domain"]["slice"]["stages"] == list(range(1, 29))
    assert b["domain"]["slice"]["stages"] == [1]
    assert b["constraint_revision"] == replay["target"]["constraint_revision"]
    assert b["domain"]["priced"] < b["n_feasible"]


def test_profile_probes_and_named_configuration_describe_the_same_device(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "gpu.json"
    row: Record = {
        "extends": "h100",
        "F_bf16": 7e13,
        "F_fp16": 9e13,
        "F_fp16_accum": 1.1e14,
        "F_fp64": 0.0,
        "hourly_usd": 5,
    }
    path.write_text(json.dumps(row), encoding="utf-8")
    first: pl.ConstraintIR = pl.compile_constraints(path)
    named: pl.ConstraintIR = pl.compile_constraints(
        "lab",
        config={
            "catalogs": {
                "devices": {
                    "lab": {
                        "extends": "h100",
                        "format_rates": {
                            "bf16": 7e13,
                            "fp16": 9e13,
                            "fp16_accum": 1.1e14,
                        },
                    }
                }
            }
        },
    )
    assert first == named
    assert first.profile.peak_flops("half") == 9e13
    assert first.profile.peak_flops("fp16_accum") == 1.1e14
    assert first.profile.peak_flops("fp64") == pl.GPU_PRESETS["h100"].peak_flops("fp64")
    row["format_rates"] = {"half": 6e13}
    path.write_text(json.dumps(row), encoding="utf-8")
    second: pl.ConstraintIR = pl.compile_constraints(str(path))
    assert second.profile.peak_flops("fp16") == 6e13
    assert second != first and first.profile.peak_flops("fp16") == 9e13
    row["format_rates"] = {"torch.float16": 6e13}
    path.write_text(json.dumps(row), encoding="utf-8")
    assert pl.compile_constraints(path) == second


def test_live_trace_and_emit_retain_the_saved_format_namespace() -> None:
    from examples.physical.model import Projection

    formats: Record = {
        "fp16": {"aliases": ["custom_half", "float16"]},
        "lab6": {
            "extends": "fp8",
            "trace_dtype": "fp16",
            "packed": True,
            "storage_bytes": 0.75,
            "activation_bytes": 2,
            "aliases": ["low"],
        },
    }
    inputs: str = "x=256,512;weight=512,128"
    model: Projection = Projection().eval()

    def plan(environment: str | pl.ConstraintIR) -> Record:
        return pl.plan_source(
            model,
            inputs,
            gpu=environment,
            dtype="custom_half",
            backend="triton",
            semantics="numerical",
            profile={
                "shapes": [{"shape": [256, 512], "reference_us": 12, "kernel_us": 1}]
            },
        ).explain()

    with pl.use_config({"catalogs": {"formats": formats}}):
        snapshot: pl.ConstraintIR = pl.compile_constraints("h100")
        original: Record = plan("h100")
    ir: pl.ConstraintIR = pl.ConstraintIR.from_dict(snapshot.to_dict())
    # This worker has assigned a former alias to a new format and given
    # the original format a different physical interpretation.
    conflicts: Record = {
        "low": {"extends": "fp32", "aliases": []},
        "lab6": {"extends": "fp32", "storage_bytes": 4, "aliases": []},
        "fp32": {"aliases": ["custom_half"]},
    }
    with pl.use_config({"catalogs": {"formats": conflicts}}):
        study: pl.Engine = pl.Engine(ir, dtype="low")
        assert study.native.constraints == ir
        assert get_arch_capability(study.device).mma_atom_info(
            "custom_half"
        ) == ir.instruction("fp16")
        facts: Record = study.capture(model, inputs).analyze()
        assert facts["dtype_key"] == "lab6" and facts["trace_dtype"] == "float16"
        assert facts["weight_bytes_per_elem"] == 0.75
        assert facts["act_bytes_per_elem"] == 2
        export: Record = plan(ir)
        assert export["plan_id"] == original["plan_id"]
        assert export["trace_dtype"] == "float16"
        assert export["constraint_revision"] == ir.revision()
        assert export["decisions"][0]["status"] == "applied"
        assert export["decisions"][0]["dtype"] == "fp16"
        assert pl.FORMATS["low"].trace_dtype == "fp32"


def test_one_live_trace_replays_storage_layouts_per_target_in_order() -> None:
    from examples.physical.model import Projection

    program: pl.CapturedProgram = pl.Engine("h100", dtype="fp32").capture(
        Projection().eval(), "x=256,512;weight=512,128"
    )
    compressed: pl.ConstraintIR = pl.compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"fp32": {"storage_bytes": 1.0, "activation_bytes": 1.0}}
            }
        },
    )
    same_layout: pl.ConstraintIR = pl.compile_constraints(
        "h100",
        config={"catalogs": {"formats": {"fp16": {"activation_bytes": 1.0}}}},
    )
    other, small, original, repeated = program.sweep(
        [same_layout, compressed, "h100", compressed]
    )
    assert original == program.analyze()
    assert other["constraint_revision"] == same_layout.revision()
    assert other["constraint_revision"] != original["constraint_revision"]
    assert other["Q_fused_MB"] == original["Q_fused_MB"]
    assert small == repeated and small["constraint_revision"] == compressed.revision()
    assert small["Q_fused_MB"] * 4 == original["Q_fused_MB"]


@pytest.mark.parametrize("reuse_spelling", [False, True])
def test_tensor_names_and_device_rate_aliases_have_separate_owners(
    reuse_spelling: bool,
) -> None:
    import torch

    from examples.physical.model import Projection

    # The target can remove or reassign a public alias. Neither operation
    # changes the meaning of the tensor type saved by the PyTorch tracer.
    formats: Record = {"fp32": {"aliases": ["lab32"]}}
    if reuse_spelling:
        formats["bf16"] = {"aliases": ["float32", "bfloat16"]}
    ir: pl.ConstraintIR = pl.compile_constraints(
        "h100", config={"catalogs": {"formats": formats}}
    )
    engine: pl.Engine = pl.Engine(ir, dtype="lab32")
    with pl.use_config(engine.config):
        assert pl.format_spec(torch.float32) == pl.FORMATS["fp32"]
        assert pl.format_spec("float32") == (
            pl.FORMATS["bf16"] if reuse_spelling else None
        )
    study: pl.CapturedProgram = engine.capture(
        Projection(), "x=2048,2048;weight=2048,2048"
    )
    expected: float = (2 * 2048**3 + 2048**2) / ir.profile.peak_flops("fp32")
    assert study.bounds.dtype == "float32"
    assert study.estimate().estimate.floor == pytest.approx(expected)
    assert study.bounds.estimate(engine.device, phase="forward").floor == pytest.approx(
        expected
    )
    tensor = torch.empty(2048, 2048, device="meta")
    plan: Record = pl.optimize_module(
        Projection(), (tensor, tensor.clone()), gpu=ir, dtype="lab32", depth="kernel"
    )
    assert plan["inter_kernel_boundary_analysis"]["dtype"] == "fp32"
    assert plan["bounds_summary_us"]["T_abs_floor_fwd_us_raw"] == pytest.approx(
        expected * 1e6
    )


def test_module_optimizer_uses_the_same_detached_domain_as_the_direct_query() -> None:
    import torch

    from examples.physical.model import Projection

    overlay: Record = {
        "catalogs": {
            "architectures": {"sm90": {"max_smem_per_cta_kb": 16}},
            "formats": {"fp32": {"aliases": ["local_float"]}},
        }
    }
    ir: pl.ConstraintIR = pl.compile_constraints("h100", config=overlay)
    with pl.use_config(
        {"catalogs": {"formats": {"bf16": {"aliases": ["local_float"]}}}}
    ):
        report: Record = pl.optimize_module(
            Projection().eval(),
            (torch.randn(256, 1024), torch.randn(1024, 64)),
            gpu=ir,
            dtype="local_float",
            max_regs_per_thread=128,
            depth="kernel",
            emit_triton=True,
        )
        assert pl.format_spec("local_float") == pl.FORMATS["bf16"]
    direct: Record = pl.solve_gemm_schedule(
        256,
        64,
        1024,
        device=ir,
        dtype="fp32",
        backend="triton",
        max_regs_per_thread=128,
    )
    (schedule,) = report["kernel_schedules"]
    assert report["workload_identity"]["dtype_canonical"] == "fp32"
    assert (
        report["constraint_revision"]
        == schedule["constraint_revision"]
        == ir.revision()
    )
    assert schedule["domain"]["backend"] == "triton"
    assert schedule["best_schedule"] == direct["best_schedule"]
    assert schedule["n_feasible"] == direct["n_feasible"] > 0
    assert schedule["rejection_histogram"] == direct["rejection_histogram"]
    assert "expected_output_dtype = torch.float32" in report["triton_scaffold"]
    assert "maxnreg=128" in report["triton_scaffold"]
    defaults: Record = pl.optimize_module(
        Projection().eval(), (torch.randn(256, 1024), torch.randn(1024, 64)),
        gpu=ir, dtype="local_float", depth="kernel", emit_triton=True,
    )
    assert defaults["kernel_schedules"][0]["domain"]["query"]["requested_max_regs"] is None
    assert "maxnreg=" not in defaults["triton_scaffold"]


def test_corrupt_physical_input_fails_at_the_cli_boundary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    artifact: Path = tmp_path / "machine.json"
    payload: Record = pl.compile_constraints("h100").to_dict()
    del payload["architecture"]["isa"]
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit) as failure:
        main(["constraints", "--constraints", str(artifact)])
    assert failure.value.code == 2
    diagnostic: str = capsys.readouterr().err
    assert str(artifact) in diagnostic and "constraints.architecture.isa" in diagnostic
