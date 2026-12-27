"""One model and one machine must mean the same thing across query engines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.source import compile_files

Record = dict[str, Any]


def _portable_machine() -> pl.ConstraintIR:
    with pl.use_config(
        {
            "catalogs": {
                "devices": {
                    "saturn": {
                        "extends": "h100",
                        "name": "Replay GPU",
                        "BW": 8e11,
                        "hourly_usd": 3.25,
                    }
                },
                "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}},
            }
        }
    ):
        image: Record = pl.compile_constraints("saturn").to_dict()
    return pl.ConstraintIR.from_dict(json.loads(json.dumps(image)))


def _assert_identity(rows: list[Record], machine: pl.ConstraintIR) -> str:
    revisions: set[str] = {row["semantic_revision"] for row in rows}
    assert len(revisions) == 1
    assert {row["constraint_revision"] for row in rows} == {machine.revision()}
    revision: str = revisions.pop()
    assert revision
    return revision


def test_private_decoder_from_checkpoint_budget_to_service_cost() -> None:
    with pl.use_config(
        {
            "catalogs": {
                "models": {
                    "voyager": {
                        "extends": "llama3-8b",
                        "n_layers": 20,
                        "n_kv_heads": 4,
                        "mlp_type": "local",
                    }
                },
                "model_formats": {"native": {"mlp_matrices": {"local": 2}}},
            }
        }
    ):
        image: Record = json.loads(json.dumps(pl.compile_serving_ir("voyager")))
    machine: pl.ConstraintIR = _portable_machine()
    # A worker has a different device, architecture and storage alias under
    # the original names. Resolving any of them here changes the answers.
    with pl.use_config(
        {
            "catalogs": {
                "models": {"voyager": {"extends": "llama3-8b"}},
                "model_formats": {"native": {"mlp_matrices": {"local": 3}}},
                "devices": {"saturn": {"extends": "v100"}},
                "formats": {"fp16": {"aliases": ["ice4"]}},
            }
        }
    ):
        engine: pl.Engine = pl.Engine(machine)
        query: Record = {"quant": "ice4", "prompt_len": 256, "gen_len": 128}
        checked: Record = engine.check(image, **query).payload()
        serving: Record = engine.fit(image, hourly_usd=3.25, **query).slo
        solved: Record = engine.solve(image, dtype="ice4", prompt_len=256, gen_len=128)
        adapter: Record = engine.plan(
            image, mode="lora", base_quant="ice4", batch_size=3, seq_len=256
        )
        fleet: Record = dispatch(
            "proofline_cluster",
            {
                **query,
                "action": "serve",
                "model": image,
                "constraints": machine.to_dict(),
                "world_size": 8,
                "hourly_usd": 3.25,
            },
        )
        # Weight storage consists of Q/K/V/O, two MLP projections and
        # two independent vocabulary tables. K and V are both BF16.
        parameters: int = (
            20 * (2 * (32 + 4) * 128 * 4096 + 2 * 4096 * 14336) + 2 * 4096 * 128256
        )
        cache: int = 20 * 4 * 128 * 2 * (256 + 128) * 2
        gib: float = parameters * 0.75 / 2**30
        assert checked["vram_weights_GB"] == pytest.approx(parameters * 0.75 / 1e9)
        assert checked["kv_bytes_per_sequence"] == cache
        assert serving["vram_weights_GiB"] == pytest.approx(gib, abs=0.0005)
        assert adapter["vram_frozen_base_GiB"] == pytest.approx(gib, abs=0.0005)
        assert (
            serving["kv_per_seq_MiB"]
            == fleet["workload"]["kv_per_req_mean_MiB"]
            == cache / 2**20
        )
        assert serving["batch_sweep"][0]["TPOT_ms"] == pytest.approx(
            checked["TPOT_mean_ms"], abs=0.0005
        )
        selected: Record = fleet["selected"]
        price: float = 8 * 3.25 * 1e6 / 3600 / selected["output_tok_per_s"]
        assert selected["usd_per_1m_output_tokens"] == pytest.approx(price, abs=0.00005)
        (answer,) = solved["rows"]
        metrics: Record = answer["metrics"]
        assert metrics["ir_peak_bytes"] == parameters * 0.75 + cache
        assert metrics["latency_s"] * 1000 == pytest.approx(checked["T_e2e_total_ms"])
        assert metrics["ir_traffic_bytes"] / 1e6 == pytest.approx(
            checked["Q_prefill_MB"] + checked["Q_decode_total_MB"]
        )
        _assert_identity([checked, serving, adapter, fleet, solved], machine)


@pytest.fixture
def projection(tmp_path: Path) -> Path:
    source: Path = tmp_path / "net.py"
    source.write_text(
        """import torch
from torch import nn

class Twice(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(256, 256))

    def forward(self, x):
        y = x @ self.weight
        return y @ self.weight
"""
    )
    path: Path = tmp_path / "net.json"
    path.write_text(json.dumps(compile_files(source)))
    source.unlink()
    return path


def test_tensor_replay_specializes_without_losing_shared_state(
    projection: Path,
) -> None:
    machine: pl.ConstraintIR = _portable_machine()
    engine: pl.Engine = pl.Engine(machine)
    image: Record = json.loads(projection.read_text())
    original = pl.SemanticInput(image)
    bare = pl.SemanticInput(image["program"])
    assert original.revision == bare.revision
    for model, rows in ((original, 512), (bare, 96)):
        subject = model.bind(
            entry="Twice", inputs={"x": {"shape": [rows, 256], "dtype": "bf16"}}
        )
        assert subject.revision == original.revision
        checked: Record = engine.check(subject, dtype="bf16").payload()
        serving: Record = engine.fit(
            subject, quant="bf16", gen_len=0, prompt_len=rows
        ).slo
        solved: Record = engine.solve(subject, dtype="bf16")
        plan: Record = engine.compile(subject, dtype="bf16")
        blueprint: Record = engine.blueprint(subject, dtype="bf16")
        schedule: Record = engine.schedule(
            subject, family="gemm", region=0, dtype="bf16"
        )
        assert (
            _assert_identity(
                [checked, serving, solved, plan, blueprint, schedule], machine
            )
            == original.revision
        )
        work: int = 2 * 2 * rows * 256**2
        assert checked["W_GFLOP"] == pytest.approx(work / 1e9)
        assert serving["tensor_work"]["tensor_flops"] == work
        assert serving["tensor_work"]["parameters"] == 256**2
        assert serving["tensor_work"]["weight_reads"] == 2 * 256**2
        (answer,) = solved["rows"]
        assert answer["metrics"]["demand_compute"] == work
        assert answer["metrics"]["ir_resident_bytes"] == 256**2 * 2
        assert plan["optimization"]["target"]["bandwidth"] == 8e11
        assert plan["program"] == subject.document["program"]
        assert blueprint["n_ops_unfused"] == 2
        assert schedule["region"]["dimensions"] == {
            "m": rows,
            "n": 256,
            "k": 256,
            "batch": 1,
        }


def test_measured_wall_time_stays_fixed_when_retargeted(
    projection: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace: Path = projection.with_name("trace.json")
    trace.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "user_annotation",
                        "name": "ProfilerStep#0",
                        "ts": 1000,
                        "dur": 450,
                        "tid": "cpu",
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "gemm_1",
                        "ts": 1030,
                        "dur": 100,
                        "tid": "stream 7",
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "gemm_2",
                        "ts": 1150,
                        "dur": 110,
                        "tid": "stream 7",
                    },
                ]
            }
        )
    )
    slow: pl.ConstraintIR = pl.compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"BW": 1e10}}}}
    )
    fast: pl.ConstraintIR = pl.compile_constraints("h100")
    predictions: list[float] = []
    revisions: set[str] = set()
    for machine in (slow, fast):
        # Even the physical *path* is reused on the second invocation.
        env: Path = projection.with_name("device.json")
        env.write_text(json.dumps(machine.to_dict()))
        main(
            [
                "gap",
                "--from",
                "ir",
                str(projection),
                "--entry",
                "Twice",
                "--input",
                "x=512,256:bf16",
                "--dtype",
                "bf16",
                "--constraints",
                str(env),
                "--from-trace",
                str(trace),
                "--json",
            ]
        )
        measured: Record = json.loads(capsys.readouterr().out)
        checked: Record = dispatch(
            "proofline_check",
            {
                "target": json.loads(projection.read_text()),
                "constraints": machine.to_dict(),
                "entry": "Twice",
                "inputs": {"x": {"shape": [512, 256], "dtype": "bf16"}},
                "dtype": "bf16",
            },
        )
        revisions.add(_assert_identity([measured, checked], machine))
        result: Record = measured["evidence_comparison"]
        assert result["observed_us"] == 450
        assert result["predicted_us"] == pytest.approx(checked["T_stage_fwd_us"])
        assert result["gap_us"] == pytest.approx(450 - result["predicted_us"])
        predictions.append(result["predicted_us"])
    assert predictions[0] > predictions[1] > 0
    assert len(revisions) == 1
