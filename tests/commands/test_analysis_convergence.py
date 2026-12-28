"""Selectors and documents converge before modeling or ranking begins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.commands.mcp.registry import dispatch
from proofline.config import use_config
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.host import analysis
from proofline.host.ir import BoundTarget, SemanticInput

Record = dict[str, Any]


def test_one_frozen_path_for_price_advice_proof_and_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("z3")
    marker: Path = tmp_path / "visits"
    path: Path = tmp_path / "mutable.py"
    path.write_text(
        "from pathlib import Path\n"
        "from torch import nn\n"
        "class Block(nn.Linear):\n"
        "    def forward(self, x):\n"
        f"        log = Path({str(marker)!r})\n"
        "        index = len(log.read_text()) if log.exists() else 0\n"
        "        with log.open('a') as f: f.write('x')\n"
        "        h = super().forward(x)\n"
        "        return h.relu() if index == 0 else super().forward(h)\n"
    )
    visits: list[tuple[SemanticInput, BoundTarget]] = []
    evaluate = analysis._check_bound

    def observe(
        request: analysis.CheckRequest, subject: SemanticInput, target: BoundTarget
    ) -> analysis.CheckResult:
        visits.append((subject, target))
        return evaluate(request, subject, target)

    monkeypatch.setattr(analysis, "_check_bound", observe)
    machine: ConstraintIR = compile_constraints("h100")
    options: Record = {
        "advise": True,
        "backward": True,
        "formal_z3": True,
        "dtype": "bf16",
        "prompt_len": 16,
    }
    with use_config(
        {
            "catalogs": {
                "targets": {
                    "demo": {
                        "target": f"{path}:Block",
                        "args": [128, 128],
                        "params": {"bias": False},
                        "input": "16,128",
                    }
                }
            }
        }
    ):
        checked = analysis.check_model("@demo", machine, **options)
    assert marker.read_text() == "x"
    assert checked.kind == "torch" and checked.report["input_spec"] == "16,128"
    assert checked.advice and checked.advice["backward_summary"]["n_bwd_kernels"] > 0
    assert checked.certificate and checked.certificate["proven"]
    path.unlink()
    image: Record = json.loads(json.dumps(visits[0][0].document))
    replay: Record = dispatch(
        "proofline_check",
        {
            "target": image,
            "constraints": machine.to_dict(),
            **options,
        },
    )
    assert len(visits) == 2
    for subject, target in visits:
        assert subject.frontend == "trace"
        assert subject.revision == checked.report["semantic_revision"]
        assert target.revision == machine.revision()
    baseline: Record = checked.payload()
    for key in (
        "W_GFLOP",
        "Q_unfused_MB",
        "Q_fused_MB",
        "T_stage_fwd_us",
        "prescriptions",
        "backward_summary",
        "workload_revision",
    ):
        assert replay[key] == baseline[key]
    assert replay["z3_certificate"]["T_floor_exact_rat"] == checked.certificate["T_floor_exact_rat"]


def test_preset_and_saved_decoder_share_query_and_physical_scope() -> None:
    from proofline import Engine, compile_serving_ir

    image: Record = compile_serving_ir("llama3-8b")
    target: ConstraintIR = compile_constraints("v100")
    engine = Engine(target)
    options: Record = {"prompt_len": 5, "gen_len": 16, "context_len": 37, "quant": "w4a16"}
    direct = engine.check("llama3-8b", **options)
    replay = engine.check(image, **options)
    assert direct.payload() == replay.payload()
    diff = engine.diff("llama3-8b", image, **options).report
    assert (
        diff["semantic_revision_a"]
        == diff["semantic_revision_b"]
        == replay.report["semantic_revision"]
    )
    assert diff["workload_revision_a"] == diff["workload_revision_b"]
    assert diff["primary_regression_pct"] == 0


def test_ordinary_diff_of_recipe_and_equivalent_selector_runs_once(tmp_path: Path) -> None:
    source: Path = tmp_path / "factory.py"
    source.write_text(
        "from pathlib import Path\n"
        "from torch import nn\n"
        "class Block(nn.Module):\n"
        "    def forward(self, x):\n"
        "        log = Path(__file__).with_suffix('.calls')\n"
        "        seen = log.exists()\n"
        "        with log.open('a') as f: f.write('x')\n"
        "        return x.relu() if not seen else x @ x.T\n"
    )
    selector: str = f"{source}:Block"
    recipe: Record = {"target": selector, "input": "512,128"}
    with use_config({"catalogs": {"targets": {"first": recipe}}}):
        report: Record = dispatch(
            "proofline_diff",
            {
                "target_a": "@first",
                "target_b": selector,
                "input_spec_b": "512,128",
                "gpu_a": "v100",
                "gpu_b": "h100",
            },
        )
    assert source.with_suffix(".calls").read_text() == "x"
    assert report["semantic_revision_a"] == report["semantic_revision_b"]
    assert report["constraint_revision_a"] != report["constraint_revision_b"]
    assert next(row for row in report["metrics"] if row["key"] == "W_GFLOP")["delta_pct"] == 0


@pytest.mark.parametrize("flags", [("--train-saturate", "--lock-batch"), ("--recurrent-rollout",)])
def test_flat_batch_studies_reuse_current_sample(
    flags: tuple[str, ...], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from proofline.cli import main

    source: Path = tmp_path / "shapes.py"
    source.write_text(
        "from pathlib import Path\n"
        "from torch import nn\n"
        "class Shape(nn.Linear):\n"
        "    def forward(self, x):\n"
        "        with Path(__file__).with_suffix('.calls').open('a') as log:\n"
        "            print(x.shape[0], file=log)\n"
        "        return super().forward(x)\n"
    )
    main(
        [
            "--model",
            f"{source}:Shape(128,128,bias=False)",
            "--input",
            "4,128",
            "--dtype",
            "bf16",
            "--phase",
            "forward",
            "--gpu",
            "h100",
            "--json",
            *flags,
        ]
    )
    report: Record = json.loads(capsys.readouterr().out)
    calls: list[int] = [
        int(value) for value in source.with_suffix(".calls").read_text().splitlines()
    ]
    assert report["compare"][0]["W_GFLOP"] == 2 * 4 * 128**2 / 1e9
    assert calls[0] == 4 and 1 in calls and 2 in calls
    assert len(calls) == len(set(calls))
