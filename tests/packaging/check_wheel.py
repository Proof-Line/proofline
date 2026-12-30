"""Verify a freshly installed binary distribution, independently of the checkout."""

from __future__ import annotations

import json
import subprocess
import sys
import sysconfig
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import Distribution, distribution
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import proofline
from proofline import GPU, GPU_PRESETS, Cost, _native, score
from proofline._native import emission, engine, profile
from proofline.config import use_config
from proofline.hardware import devices


def run_cli(directory: Path, *args: str) -> dict[str, Any]:
    entry: Path = Path(sysconfig.get_path("scripts")) / (
        "proofline.exe" if sys.platform == "win32" else "proofline"
    )
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [entry, *args, "--json"],
        cwd=directory,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(
            f"proofline {args!r} failed ({proc.returncode}): {proc.stderr}"
        )
    payload: dict[str, Any] = json.loads(proc.stdout)
    return payload


def main() -> None:
    package: Distribution = distribution("proofline")
    installed: Path = Path(str(package.locate_file("proofline"))).resolve()
    extension: Path = Path(_native.__file__).resolve()
    legacy_devices: ModuleType = import_module("proofline.devices")
    assert package.version == proofline.__version__
    assert legacy_devices is devices and legacy_devices.GPU is GPU
    assert Path(proofline.__file__).resolve().parent == extension.parent == installed
    assert extension.name.endswith(tuple(EXTENSION_SUFFIXES)), extension
    bridges: set[str] = {
        key for key, value in vars(_native).items() if isinstance(value, ModuleType)
    }
    stubs: set[str] = {
        path.stem
        for path in (installed / "_native").glob("*.pyi")
        if path.stem != "__init__"
    }
    assert stubs and bridges == stubs, bridges ^ stubs
    sources: Path = Path(__file__).resolve().parents[2] / "proofline"
    assert (installed / "py.typed").is_file()
    entry: Path
    for entry in [
        *sources.rglob("*.pyi"),
        *(sources / "config").rglob("*.json"),
        *(sources / "skills").rglob("*.md"),
    ]:
        relative: Path = entry.relative_to(sources)
        assert (installed / relative).read_bytes() == entry.read_bytes(), relative
    assets: Path = Path("presentation/assets")
    for asset in (sources / assets).iterdir():
        if asset.suffix in {".js", ".css"}:
            assert (installed / assets / asset.name).read_bytes() == asset.read_bytes()

    # Compilation from native IR must work in the dependency-free environment
    # used by wheel builders. The emitters package their runtime as source.
    study: proofline.Engine = proofline.Engine("h100", "fp32")
    revision: str = study.native.target.revision()
    assert study.native.constraints == study.constraints
    assert set(profile.builtin_targets()) == set(GPU_PRESETS)
    # A compiler can preserve the catalog's keys and lengths while corrupting
    # its field values. Compare each compiled record with the installed JSON.
    for key, gpu in GPU_PRESETS.items():
        compiled: str = profile.builtin_target(key).revision()
        assert compiled == gpu.resource_profile().revision(), key
    assert revision == profile.builtin_target("h100").revision()
    kernel: emission.KernelProgram = emission.KernelProgram(
        "pointwise", 1, [("relu", [0], None), ("mul", [0, 1], None)]
    )
    workload: engine.Workload = engine.Workload([], 0.0, 0.0, 1, 8, 4)
    for backend in ("triton", "cuda"):
        artifact: engine.Compilation = study.native.compile(
            [("unit", kernel, 0)], [workload], backend, "fp32", "exact", "hybrid", True
        )
        assert artifact.target_revision == revision and artifact.decisions[0].variants
        assert artifact.constraint_revision == study.constraints.revision()
        assert "dispatch_unit" in artifact.source
        compile(artifact.source, f"wheel-{backend}.py", "exec")

    # Cross the Python/native boundary twice with the same data, by API and CLI.
    h100: GPU = GPU_PRESETS["h100"]
    with TemporaryDirectory() as td:
        work: Path = Path(td)
        # A shell agent discovers tasks without a checkout, model or extra installation.
        index: dict[str, Any] = run_cli(work, "skill", "--list")
        compile_topic: str = next(
            row["path"] for row in index["topics"] if row["topic"] == "compile"
        )
        page: dict[str, Any] = run_cli(work, "skill", compile_topic)
        assert page["version"] == package.version
        assert page["markdown"] == (
            installed / "skills/proofline" / compile_topic
        ).read_text(encoding="utf-8")
        # The two discovery paths must also work without Torch or a solver:
        # the packaged native policy and the exact Python transaction checker.
        tensor_specs = {
            s: {"shape": [512 if s == "A" else 384, 384], "const": False}
            for s in "ABCD"
        }
        branches = proofline.discover_egraph_from_expr(
            "A @ (B @ C) + Softmax(A @ (B @ D))",
            tensor_specs,
            "h100",
            dtype="bf16",
            verify_numeric=False,
        )
        assert branches["egraph_stats"]["selection_source"] == "joint"
        assert branches["discovered"]["kernels"] == 5
        direct = {
            "write": {"op": "emit", "value": "ok", "next": "end"},
            "end": {"op": "halt"},
        }
        retry = {
            "stage": {"op": "propose", "value": "wrong", "next": "undo"},
            "undo": {"op": "rollback", "next": "write"},
        }
        request = {
            "candidate": {"entry": "stage", "blocks": retry | direct},
            "reference": {"entry": "write", "blocks": direct},
            "horizon": 1,
        }
        checked = run_cli(work, "discover", "protocol", json.dumps(request))
        assert checked == proofline.verify_protocol(**request)
        assert checked["equivalent"] and checked["candidate"]["peak_pending"] == 1
        # A wheel-only host can compile author syntax with no framework
        # installation. Check the same path a user runs out of tree.
        layer: Path = work / "layer.py"
        layer.write_text(
            "from torch.nn import Module\n"
            "class Layer(Module):\n"
            "    def forward(self, x): return (x + 1) * x\n",
            encoding="utf-8",
        )
        ir: dict[str, Any] = run_cli(
            work,
            "source",
            "optimize",
            layer.name,
            "--entry",
            "Layer",
            "--input",
            "8,16",
        )
        assert ir["classes"][0]["symbol"] == "layer.Layer"
        body: dict[str, Any] = ir["optimization"]["functions"][0]["blocks"][0]
        assert len(body["launches"][0]["members"]) == 2
        # A lower peak can justify a more expensive product tree. Emit both
        # forms directly from the installed wheel, with torch absent.
        layer.write_text(
            "from torch.nn import Module\n"
            "class Layer(Module):\n"
            "    def forward(self, x, u, d): return (x @ u) @ d\n",
            encoding="utf-8",
        )
        published: dict[str, Any] = run_cli(
            work,
            "source",
            "optimize",
            layer.name,
            "--entry",
            "Layer",
            "--input",
            "x=8,16",
            "--input",
            "u=16,256",
            "--input",
            "d=256,16",
            "--semantics",
            "algebraic",
            "--objective",
            "memory",
            "--emit-source",
            "out",
            "--emit-patch",
            "layer.patch",
        )
        assert published["deployment"]["files"] == ["layer.py"]
        optimized: str = (work / "out" / "layer.py").read_text(encoding="utf-8")
        assert "x @ (u @ d)" in optimized
        assert "x @ (u @ d)" in (work / "layer.patch").read_text(encoding="utf-8")
        assert "(x @ u) @ d" in layer.read_text(encoding="utf-8")
        compile(optimized, "layer.py", "exec")
        config: Path = work / "machine.toml"
        config.write_text(
            f"[catalogs.devices.h100]\nBW = {h100.BW / 2}\n"
            '[program]\ndevice = "h100"\ninputs = { traffic = [1000000, 2000000] }\n'
            '[[program.stages]]\nname = "copy"\ndemand = { memory = "traffic" }\n',
            encoding="utf-8",
        )
        with use_config(config):
            device: GPU = GPU_PRESETS["h100"]
            copy: Cost = Cost("copy", W=0, Q=1_000_000, S=0)
            seconds: float = score(copy, device)
            assert isclose(seconds, 2 * copy.Q / h100.BW)
        validation: dict[str, Any] = run_cli(work, "config", "validate", config.name)
        assert (
            validation["valid"] and Path(validation["sources"][-1]) == config.resolve()
        )
        solution: dict[str, Any] = run_cli(work, "solve", config.name)
        assert solution["feasible"] == 2 and solution["frontier"] == [0]
        assert isclose(solution["rows"][0]["metrics"]["latency_s"], seconds)

        # A compiler worker can reopen both images after the configuration
        # and the original source have left its filesystem.
        environment: dict[str, Any] = run_cli(
            work,
            "--config",
            config.name,
            "constraints",
            "--gpu",
            "h100",
            "-o",
            "env.json",
        )
        semantic: dict[str, Any] = run_cli(
            work, "source", "compile", layer.name, "-o", "program.json"
        )
        config.unlink()
        layer.unlink()
        replay: dict[str, Any] = run_cli(
            work,
            "source",
            "optimize",
            "--from",
            "ir",
            "program.json",
            "--constraints",
            "env.json",
            "--entry",
            "Layer",
            "--input",
            "x=8,16;u=16,256;d=256,16",
            "--semantics",
            "algebraic",
        )
        target: dict[str, Any] = replay["optimization"]["target"]
        assert replay["program"] == semantic["program"]
        assert target["constraint_revision"] == environment["revision"]
        assert target["bandwidth"] == h100.BW / 2

        # The same two images also support serving queries, even without
        # the source tree, configuration overlay, PyTorch or a GPU.
        graph_fit: dict[str, Any] = run_cli(
            work,
            "fit",
            "--from",
            "ir",
            "program.json",
            "--constraints",
            "env.json",
            "--entry",
            "Layer",
            "--input",
            "x=B,T,16;u=16,256;d=256,16",
            "--prompt-len",
            "8",
            "--gen-len",
            "0",
        )
        assert graph_fit["constraint_revision"] == environment["revision"]
        assert graph_fit["tensor_work"]["tensor_flops"] == 2 * 2 * 8 * 16 * 256
        # Reuse a single linked invocation through the public SDK. This host
        # only has the wheel: no checkout, model code or tensor framework.
        study_ir: proofline.Engine = proofline.Engine(work / "env.json", "bf16")
        subject: proofline.SemanticInput = proofline.SemanticInput(
            semantic["program"],
            entry="Layer",
            inputs={"x": [8, 16], "u": [16, 256], "d": [256, 16]},
        )
        checked: dict[str, Any] = study_ir.check(subject).payload()
        # The historical graph API also accepts a materialized input. Its
        # implementation must stay independent of framework imports.
        staged: dict[str, Any] = proofline.analyze(
            subject, None, study_ir.constraints, dtype="bf16"
        )
        replayed: dict[str, Any] = study_ir.analyze(subject)
        assert staged["stages"] == replayed["stages"]
        assert staged["Q_unfused_MB"] == checked["Q_unfused_MB"]
        solved: dict[str, Any] = study_ir.solve(subject)
        scheduled: dict[str, Any] = study_ir.schedule(subject, family="gemm", region=0)
        compiled: dict[str, Any] = study_ir.compile(subject)
        blueprint: dict[str, Any] = study_ir.blueprint(subject)
        for result in (checked, solved, scheduled, compiled, blueprint):
            assert result["constraint_revision"] == environment["revision"]
            assert result["semantic_revision"] == graph_fit["semantic_revision"]
            assert result["binding_revision"] == subject.binding_revision
        assert solved["rows"][0]["metrics"]["demand_compute"] == 2 * 2 * 8 * 16 * 256
        assert scheduled["region"]["dimensions"] == {
            "m": 8,
            "k": 16,
            "n": 256,
            "batch": 1,
        }
        assert checked["W_GFLOP"] == 2 * 2 * 8 * 16 * 256 / 1e9
        assert compiled["optimization"]["target"]["bandwidth"] == h100.BW / 2
        assert blueprint["n_ops_unfused"] == 2
        # Verify v3 microkernel planner, static source auditor, lazy root exports, and python -m proofline
        assert callable(proofline.plan_microkernel_squeeze)
        assert callable(proofline.compare_microkernel_targets)
        assert callable(proofline.audit_microkernel_source)
        mk_ir: dict[str, Any] = study_ir.forge(subject, action="microkernel", region=0)
        assert mk_ir["constraint_revision"] == environment["revision"]
        assert mk_ir["semantic_revision"] == graph_fit["semantic_revision"]
        assert mk_ir["binding_revision"] == subject.binding_revision
        assert mk_ir["n_feasible"] >= 1 and mk_ir["best_schedule"] is not None
        mk_cli: dict[str, Any] = run_cli(
            work, "forge", "microkernel", "stick_breaking", "--constraints", "env.json"
        )
        assert mk_cli["constraint_revision"] == environment["revision"]
        assert mk_cli["sfu_offload"]["certified"] is False
        assert mk_cli["sfu_offload_status"] == "grid_validated"
        assert mk_cli["sfu_offload"]["validation_scope"] == "cpu_fp32_grid"
        sample_cu: Path = work / "sample.cu"
        sample_cu.write_text(
            "__global__ void k() { float z = __fmul_rn(1.0f, 2.0f); (void)z; }\n",
            encoding="utf-8",
        )
        ak_cli: dict[str, Any] = run_cli(
            work, "forge", "audit-kernel", sample_cu.name, "--constraints", "env.json", "--dtype", "bf16"
        )
        assert ak_cli["constraint_revision"] == environment["revision"]
        assert "LOW_PREC_FMA_BLOCKED_BY_RN_INTRINSICS" in {f["id"] for f in ak_cli["findings"]}
        mod_proc: subprocess.CompletedProcess[str] = subprocess.run(
            [sys.executable, "-I", "-m", "proofline", "skill", "microkernel", "--json"],
            cwd=work,
            text=True,
            capture_output=True,
            check=False,
        )
        assert mod_proc.returncode == 0, mod_proc.stderr
        assert json.loads(mod_proc.stdout)["topic"] == "microkernel"
        image: dict[str, Any] = run_cli(
            work,
            "source",
            "compile",
            "--from",
            "llm",
            "llama3-8b",
            "-o",
            "decoder.json",
        )
        loaded = proofline.Engine(proofline.load_constraints(work / "env.json"))
        by_image = loaded.fit(image, num_gpus=2, hourly_usd=1.40)
        by_file = run_cli(
            work,
            "fit",
            "--from",
            "ir",
            "decoder.json",
            "--constraints",
            "env.json",
            "--num-gpus",
            "2",
            "--hourly-usd",
            "1.40",
        )
        assert by_image.cli_payload() == by_file

        # A real serving report also exercises packaged HTML, CSS and JavaScript.
        html: Path = work / "report.html"
        report: dict[str, Any] = run_cli(
            work, "fit", "llama3-8b", "--gpu", "h100", "--html", html.name
        )
        assert report["fits_vram"] and report["vram_weights_GiB"] > 0
        assert (
            study.fit("llama3-8b").slo["vram_weights_GiB"] == report["vram_weights_GiB"]
        )
        document: str = html.read_text(encoding="utf-8")
        assert "<style>" in document and "<script>" in document

    # Verify zero-dependency stdlib math bounds & Unified Comparability Contract
    # (must work in torch-free, numpy-free, z3-free native wheel environments).
    from fractions import Fraction
    from proofline.graph import comparability
    from proofline.scheduling import tight_bounds

    assert tight_bounds.revolve_min_recomp(80, 4) == 274
    assert tight_bounds.row_reduction_multipass_io(
        1, 131072, 2, 65536
    )["tight_io_per_row"] == 720896
    ladder_a = comparability.BoundLadder(
        t_uncond=Fraction(100),
        t_alg=Fraction(120),
        t_sched=Fraction(150),
        t_meas=Fraction(180),
        label="candidate_a",
    )
    ladder_b = comparability.BoundLadder(
        t_uncond=Fraction(200),
        t_alg=Fraction(220),
        t_sched=Fraction(250),
        t_meas=Fraction(300),
        label="candidate_b",
    )
    assert ladder_a.is_sound and ladder_b.is_sound
    cert = comparability.compare_certified(
        ladder_a.as_interval(comparability.BoundTier.SCHEDULE_CLASS),
        ladder_b.as_interval(comparability.BoundTier.SCHEDULE_CLASS),
    )
    assert cert.verdict is comparability.DominanceVerdict.STRICT_DOMINANCE_AB

    # Verify the five formal pillars work in torch-free, numpy-free, z3-free wheels.
    from proofline.compiler import egraph_tv, inverse_design
    from proofline.graph import certificates, error_pareto
    from proofline.serving import queuing

    tv_res = egraph_tv.TilingLayoutValidator().validate_analytical(
        egraph_tv.TileMap(
            grid_shape=(4, 4),
            block_shape=(4, 4),
            tile_shape=(4, 4),
            output_shape=(16, 16),
        )
    )
    assert tv_res.valid
    assert error_pareto.higham_gamma(16, Fraction(1, 2048)) > 0
    assert queuing.kingman_wait_s(0.5, 1.0, 1.0, 0.01) > 0
    sched = inverse_design.solve_joint_fusion_schedule(
        [
            inverse_design.ScheduleNode("a", "a", 1e6, 1e4, 1e4, 1e4),
            inverse_design.ScheduleNode("b", "b", 1e6, 1e4, 1e4, 1e4),
        ],
        [inverse_design.ScheduleEdge("a", "b", 1e4, True)],
        h100,
        use_z3=False,
    )
    assert sched.is_legal
    pcc = certificates.emit_bound_ladder_cert(ladder_a)
    assert certificates.verify_certificate(pcc).verified

    # Verify Lean 4 TCB framed client works in torch-free, numpy-free, z3-free wheels.
    from proofline.tcb import client as tcb_client

    hdr = tcb_client.encode_hex_header(4)
    assert hdr == b"00000004:" and tcb_client.decode_hex_header(hdr) == 4
    if tcb_client.find_tcb_binary() is not None:
        v_ok = tcb_client.check_tcb_request("epilogue|1|bias|fp8_quant|bias,fp8_quant|1")
        v_bad = tcb_client.check_tcb_request("epilogue|1|bias,fp8_quant||bias,fp8_quant|1")
        assert v_ok.verified and not v_bad.verified
        tcb_client.reset_default_tcb_client()
    else:
        v_unavail = tcb_client.check_tcb_request("epilogue|1|bias||bias|1")
        assert not v_unavail.verified and v_unavail.status == "unavailable"

    assert GPU_PRESETS["h100"] == h100
    assert not {"torch", "numpy", "z3"}.intersection(sys.modules)
    print(f"Verified proofline {package.version} using {extension}")


if __name__ == "__main__":
    main()
