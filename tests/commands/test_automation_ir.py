"""One worker binds a program, another ranks, evaluates and attaches measured evidence."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

import proofline as pl
from proofline.cli import main
from proofline.commands.mcp import autoloop, autoopt
from proofline.commands.mcp.registry import dispatch
from proofline.source import compile_files, from_spec

Record = dict[str, Any]


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> Record:
    main([*args, "--json"])
    return json.loads(capsys.readouterr().out)


def _call(tool: str, action: str, **fields: Any) -> Record:
    request: Record = {"action": action, **fields}
    schema: Record = (autoloop if tool == "autoloop" else autoopt).description()[
        "inputSchema"
    ]
    jsonschema.validate(request, schema)
    return json.loads(
        json.dumps(dispatch(f"proofline_{tool}", request), allow_nan=False)
    )


@pytest.fixture
def model(tmp_path: Path) -> Path:
    source: Path = tmp_path / "twice.py"
    source.write_text(
        """import torch
from torch import nn
class Twice(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(128, 128))
    def forward(self, x):
        y = x @ self.weight
        return y @ self.weight
""",
        encoding="utf-8",
    )
    path: Path = tmp_path / "model.json"
    path.write_text(json.dumps(compile_files(source)), encoding="utf-8")
    source.unlink()
    return path


def test_operator_occurrence_survives_reload_and_worker_retry(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = pl.compile_constraints(
        "h100", config={"catalogs": {"formats": {"bf16": {"aliases": ["lab16"]}}}}
    )
    device: Path = tmp_path / "machine.json"
    device.write_text(json.dumps(machine.to_dict()))
    state: Path = tmp_path / "operator.json"
    flags: tuple[str, ...] = (
        "--ir",
        str(model),
        "--entry",
        "Twice",
        "--input",
        "x=B,128:bf16",
        "--family",
        "gemm",
        "--region",
        "1",
        "--batch-size",
        "512",
        "--constraints",
        str(device),
        "--dtype",
        "lab16",
    )
    args: Record = {
        "ir": json.loads(model.read_text())["program"],
        "entry": "Twice",
        "inputs": {"x": {"shape": ["B", 128], "dtype": "bf16"}},
        "family": "gemm",
        "region": 1,
        "batch_size": 512,
        "constraints": machine.to_dict(),
        "dtype": "lab16",
    }
    plan = _cli(capsys, "autoopt", "plan", *flags)
    assert plan == _call("autoopt", "plan", **args)
    assert plan == json.loads(
        json.dumps(
            pl.Engine(machine, "lab16").autoopt(
                model,
                entry="Twice",
                inputs=args["inputs"],
                batch_size=512,
                family="gemm",
                region=1,
            )
        )
    )
    assert plan["spec"]["m"] == 512 and plan["region_id"] == 1
    other = _call("autoopt", "plan", **{**args, "region": 0})
    assert (
        other["spec"] == plan["spec"]
        and other["workload_revision"] != plan["workload_revision"]
    )
    summary = _cli(capsys, "autoopt", "init", "--state", str(state), *flags)
    model.unlink()
    device.unlink()
    with pl.use_config({"catalogs": {"formats": {"fp32": {"aliases": ["lab16"]}}}}):
        assert summary == _call("autoopt", "status", state_path=str(state))
        harness: Record = _call("autoopt", "harness", state_path=str(state))
        assert harness["bench_harness_code"] == plan["bench_harness_code"]
        job = _call("autoopt", "next", state_path=str(state), batch_size=1)[
            "proposed_candidates"
        ][0]
        record: Record = {
            "trial_key": job["trial_key"],
            "measured_us": 3.0,
            "parity_passed": True,
        }
        for key in (
            "semantic_revision",
            "binding_revision",
            "workload_revision",
            "constraint_revision",
            "region_id",
        ):
            assert job[key] == summary[key] == plan[key]
            record[key] = job[key]
        with pytest.raises(ValueError, match="workload_revision"):
            _call(
                "autoopt",
                "observe",
                state_path=str(state),
                observations=[
                    {**record, "workload_revision": other["workload_revision"]}
                ],
            )
        data: Path = tmp_path / "trials.json"
        data.write_text(json.dumps([record]))
        assert (
            _cli(
                capsys,
                "autoopt",
                "observe",
                "--state",
                str(state),
                "--observations",
                str(data),
            )["accepted"]
            == 1
        )
        assert _call(
            "autoopt", "observe", state_path=str(state), observations=[record]
        )["receipts"][0]["replayed"]
    saved: Record = json.loads(state.read_text())
    saved["semantic_options"]["inputs"] = ["x=512,128:bf16"]
    state.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="saved experiment"):
        pl.OperatorOptSession.load(state)


def test_loop_static_replay_and_ranking(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = pl.compile_constraints("h100")
    device: Path = tmp_path / "machine.json"
    device.write_text(json.dumps(machine.to_dict()))
    state: Path = tmp_path / "loop.json"
    flags = (
        "--ir",
        str(model),
        "--entry",
        "Twice",
        "--input",
        "x=B,128:bf16",
        "--batch-size",
        "64",
        "--constraints",
        str(device),
        "--dtype",
        "bf16",
    )
    raw: Record = json.loads(model.read_text())
    args: Record = {
        "baseline": raw["program"],
        "entry": "Twice",
        "inputs": {"x": {"shape": ["B", 128], "dtype": "bf16"}},
        "batch_size": 64,
        "constraints": machine.to_dict(),
        "dtype": "bf16",
    }
    candidates: list[Record] = [
        {"id": "matched", "ir": raw},
        {
            "id": "different",
            "ir": raw,
            "inputs": {"x": {"shape": [128, 128], "dtype": "bf16"}},
        },
    ]
    batch: Path = tmp_path / "candidates.json"
    batch.write_text(json.dumps(candidates))
    ranked = _cli(
        capsys,
        "autoloop",
        "prune",
        *flags,
        "--candidates",
        str(batch),
        "--min-speedup",
        "0.1",
    )
    assert ranked == _call(
        "autoloop", "prune", **args, candidates=candidates, min_expected_speedup_x=0.1
    )
    assert ranked == json.loads(
        json.dumps(
            pl.Engine(machine, "bf16").rank(
                model,
                candidates,
                entry="Twice",
                inputs=args["inputs"],
                batch_size=64,
                min_expected_speedup_x=0.1,
            )
        )
    )
    assert ranked["kept"][0]["id"] == "matched"
    assert ranked["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"
    diagnosis = _cli(capsys, "autoloop", "diagnose", *flags)
    assert diagnosis == _call("autoloop", "diagnose", **args)
    summary = _cli(
        capsys,
        "autoloop",
        "init",
        *flags,
        "--state",
        str(state),
        "--min-speedup",
        "0.1",
    )
    assert summary == _call("autoloop", "session_status", state_path=str(state))
    assert _cli(
        capsys,
        "autoloop",
        "session-prune",
        "--state",
        str(state),
        "--candidates",
        str(batch),
    ) == _call(
        "autoloop", "session_prune", state_path=str(state), candidates=candidates
    )
    assert _cli(capsys, "autoloop", "session-diagnose", "--state", str(state)) == _call(
        "autoloop", "session_diagnose", state_path=str(state)
    )
    for key in (
        "semantic_revision",
        "binding_revision",
        "workload_revision",
        "constraint_revision",
    ):
        assert ranked[key] == diagnosis[key] == summary[key]
    device.unlink()
    plan = _cli(
        capsys,
        "autoloop",
        "eval",
        "--state",
        str(state),
        "--id",
        "same",
        "--ir",
        str(model),
        "--plan-only",
    )
    model.unlink()
    assert plan == _call(
        "autoloop",
        "session_eval",
        state_path=str(state),
        candidate=raw,
        candidate_id="same",
        plan_only=True,
    )
    assert plan["record"]["status"] == "PLANNED"
    assert plan["record"]["measured_median_us"] is None
    session = pl.OptimizationSession.load(state)
    assert not session.state["history"]
    saved: Record = session.summary()["planned_candidates"]["same"]
    assert saved["workload_revision"] == plan["record"]["workload_revision"]
    assert session.prune(candidates)["kept"] == ranked["kept"]
    alternative = session.prune(candidates, gpu_override=pl.compile_constraints("a100"))
    assert alternative["constraint_revision"] != summary["constraint_revision"]
    assert alternative["workload_revision"] == summary["workload_revision"]
    assert session.summary()["constraint_revision"] == summary["constraint_revision"]


def test_loop_live_and_external_cpu_benchmark(tmp_path: Path) -> None:
    model = from_spec(
        {
            "name": "project",
            "inputs": {"x": ["B", 32]},
            "parameters": {"w": [32, 32]},
            "nodes": [{"op": "matmul", "name": "y", "inputs": ["x", "w"]}],
        }
    )
    target = pl.compile_constraints("cpu_epyc_9654")
    state: Path = tmp_path / "bench.json"
    session = _call(
        "autoloop",
        "session_init",
        baseline=model,
        state_path=str(state),
        constraints=target.to_dict(),
        dtype="fp32",
        batch_size=8,
    )
    planned: Record = _call(
        "autoloop",
        "session_eval",
        state_path=str(state),
        candidate_id="external",
        candidate=model,
        plan_only=True,
        skip_prune=True,
    )
    report = pl.benchmark_ir(
        model,
        model,
        target=target,
        dtype="fp32",
        backend="cpu",
        batch_size=8,
        warmup=1,
        iters=24,
    )
    assert report["ok"], report
    path: Path = tmp_path / "bench-report.json"
    path.write_text(json.dumps(report, allow_nan=False))
    # The worker attaching the evidence has neither the original checkout nor PyTorch.
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                """
import sys
sys.modules["torch"] = sys.modules["numpy"] = None
from proofline.cli import main
main(["autoloop","record","--state",sys.argv[1],"--id","external",
      "--bench-report",sys.argv[2],"--json"])
""",
                str(state),
                str(path),
            ],
            text=True,
        )
    )
    rec = result["record"]
    assert rec["status"] in ("PROMOTED_NEW_BEST", "ACCEPTED_NO_SIGNIFICANT_GAIN"), rec
    assert rec["workload_revision"] == session["workload_revision"]
    assert rec["est_latency_us"] == round(planned["record"]["est_latency_us"], 4)
    assert rec["measured_median_us"] == round(
        report["candidate_us"]["median_us_raw"], 4
    )
    changed: Record = {**report, "baseline": {**report["baseline"], "batch_size": 9}}
    invalid = _call(
        "autoloop",
        "session_record",
        state_path=str(state),
        candidate_id="wrong-shape",
        bench_report=changed,
    )
    assert invalid["record"]["status"] == "INVALID_MEASUREMENT"
    assert "batch_size" in invalid["record"]["detail"]
    assert invalid["calibrator"] == result["calibrator"]
    planned_other = from_spec(
        {
            "name": "other",
            "inputs": {"x": ["B", 32]},
            "parameters": {"w": [32, 32]},
            "nodes": [{"op": "matmul", "name": "y", "inputs": ["x", "w"]}],
        }
    )
    _call(
        "autoloop",
        "session_eval",
        state_path=str(state),
        candidate_id="other",
        candidate=planned_other,
        plan_only=True,
        skip_prune=True,
    )
    different: Record = _call(
        "autoloop",
        "session_record",
        state_path=str(state),
        candidate_id="other",
        bench_report=report,
    )
    assert different["record"]["status"] == "INVALID_MEASUREMENT"
    assert "planned candidate" in different["record"]["detail"]
    assert different["calibrator"] == result["calibrator"]
    live = _call(
        "autoloop",
        "session_eval",
        state_path=str(state),
        candidate_id="runtime",
        candidate=model,
        skip_prune=True,
        warmup=1,
        iters=24,
        backend="cpu",
    )
    assert live["record"]["status"] in (
        "PROMOTED_NEW_BEST",
        "ACCEPTED_NO_SIGNIFICANT_GAIN",
    ), live["record"]
    assert live["record"]["workload_revision"] == rec["workload_revision"]
    assert pl.OptimizationSession.load(state).summary()["iterations"] == 4

    training = pl.Engine(target, "fp32").autoloop(
        model,
        tmp_path / "training.json",
        batch_size=8,
        eval_mode=False,
    )
    before: Record = training.summary()
    measured: Record = training.evaluate_candidate(
        "training-mode",
        model,
        backend="cpu",
        warmup=1,
        iters=24,
        force_skip_prune=True,
    )
    assert measured["record"]["status"] == "MEASURED_FORWARD_ONLY"
    assert measured["record"]["measured_phase"] == "fwd"
    assert measured["record"]["modeled_phase"] == "train_fwd_bwd"
    assert measured["record"]["measured_median_us"] > 0
    assert training.summary()["baseline_measured_us"] is None
    assert measured["calibrator"] == before["calibrator"]
    assert measured["best_candidate"] == before["best_candidate"]


def test_packed_decoder_tunes_activation_and_external_weight_sites(
    tmp_path: Path,
) -> None:
    from proofline.serving.models import LLMConfig

    model = pl.SemanticInput(
        pl.compile_serving_ir(
            LLMConfig(
                name="tiny",
                n_layers=2,
                n_q_heads=8,
                n_kv_heads=2,
                d_head=64,
                d_model=512,
                d_ff=1024,
                vocab_size=1024,
            )
        )
    )
    target = pl.compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}}
            }
        },
    )
    axes: Record = {"batch_size": 2, "prompt_len": 4, "context_len": 32}
    engine = pl.Engine(target, "ice4")
    session = engine.operator_session(
        model, tmp_path / "weights.json", region="decoder.query", **axes
    )
    schedule = engine.schedule(model, region="decoder.query", backend="model", **axes)
    assert session.status()["workload_revision"] == schedule["workload_revision"]
    offer = session.request_batch(1)["proposed_candidates"][0]
    assert session.state["spec"]["operand_widths"] == [2.0, 0.75, 2.0]
    assert offer["requires_external_implementation"] and offer["code"] is None
    assert offer["backend"] == "external" and offer["workload_dtype"] == "w4a16"
    assert (
        offer["schedule_summary"]["est_dram_traffic_bytes"]
        == schedule["best_schedule"]["est_dram_traffic_bytes"]
    )
    session.observe(
        [{"trial_key": offer["trial_key"], "measured_us": 3.5, "parity_passed": True}]
    )
    resumed = pl.OperatorOptSession.load(session.state_path)
    assert resumed.status()["best_candidate_id"] == offer["candidate_id"]
    assert not resumed.status()["winning_code_available"]
    assert resumed.request_batch(1)["proposed_candidates"][0]["backend"] == "external"

    attention = engine.autoopt(model, region="decoder.attention", **axes)
    assert attention["dtype"] == "fp16" and attention["workload_dtype"] == "w4a16"
    assert attention["spec"]["causal_alignment"] == "bottom_right"
    assert (attention["spec"]["q_len"], attention["spec"]["kv_len"]) == (4, 32)

    study = engine.autoloop(model, tmp_path / "decoder.json", eval_mode=False, **axes)
    replay = pl.OptimizationSession.load(study.state_path)
    interface = replay.state["baseline"]["workload_identity"]
    assert interface["inputs"][0] == {"shape": [2, 4], "dtype": "int64"}
    assert len(interface["inputs"]) == 5  # tokens + two cached K/V pairs
    assert interface["outputs"] == [{"shape": [2, 4, 1024], "dtype": "fp16"}]
    plan = replay.evaluate_candidate(
        "baseline", model, plan_only=True, force_skip_prune=True
    )
    assert plan["record"]["est_latency_us"] == replay.summary()["baseline_est_us"] > 0
