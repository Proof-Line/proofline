"""A paired replay must use the same capture mode, workload and target."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from proofline import Engine
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch


@pytest.fixture
def models(tmp_path: Path) -> Path:
    source = tmp_path / "mode_model.py"
    source.write_text(
        """from torch import nn
class Branch(nn.Module):
    def forward(self, x):
        return x @ x if self.training else x.relu()

class Stable(nn.Module):
    def forward(self, x):
        return x @ x
"""
    )
    return source


@pytest.mark.parametrize("name", ["Branch", "Stable"])
@pytest.mark.parametrize("training", [True, False])
def test_forward_mode_is_bound_before_capture(models, name, training, capsys) -> None:
    selector = f"{models}:{name}"
    flags = ["--gpu", "h100", "--dtype", "fp32", "--json"]
    if training:
        flags.append("--train")
    main(
        [
            "bench",
            selector,
            selector,
            "--input",
            "16,16",
            "--backend",
            "cpu",
            "--warmup",
            "0",
            "--iters",
            "12",
            *flags,
        ]
    )
    report = json.loads(capsys.readouterr().out)
    path = models.with_suffix(".json")
    path.write_text(json.dumps(report))
    main(["gap", selector, "--input", "16,16", "--benchmark", str(path), *flags])
    cli = json.loads(capsys.readouterr().out)
    engine = Engine("h100", "fp32")
    subject = engine.capture(selector, "16,16", training=training).semantic
    assert cli["semantic_revision"] == subject.revision
    assert cli["evidence_comparison"]["status"] == "cross_device"
    for side in ("baseline", "candidate"):
        args = dict(benchmark=report, eval_mode=not training, side=side)
        live = dict(target=selector, input_spec="16,16")
        saved = dict(ir=subject.document)
        wire = dict(gpu="h100", dtype="fp32", **args)
        for result in (
            engine.gap(subject, **args),
            dispatch("proofline_reconcile", {**live, **wire}),
            dispatch("proofline_reconcile", {**saved, **wire}),
        ):
            assert result["semantic_revision"] == report[side]["semantic_revision"]
            comparison = result["evidence_comparison"]
            assert comparison["status"] == "cross_device"
            assert comparison["observed_us"] == report[f"{side}_us"]["median_us_raw"]
        mismatch = dispatch(
            "proofline_reconcile", {**live, **wire, "eval_mode": training}
        )
        assert mismatch["evidence_comparison"]["status"] == "mismatched"
        assert mismatch["evidence_comparison"]["observed_us"] is None


@pytest.mark.parametrize("override", [False, True])
def test_gap_policy_controls_live_and_saved_replay(
    models: Path, override: bool
) -> None:
    from proofline import compile_constraints
    from proofline.commands.mcp.reconcile import description
    from proofline.config import use_config
    from proofline.evidence.semantic import analyze_gap

    selector = f"{models}:Stable"
    live = dict(target=selector, input_spec="16,16")
    engine = Engine("a100", "fp32")
    saved = engine.capture(selector, "16,16").semantic
    report = dispatch(
        "proofline_bench",
        dict(
            baseline=selector,
            candidate=selector,
            input_spec="16,16",
            backend="cpu",
            iters=12,
            warmup=0,
            gpu="a100",
            dtype="fp32",
        ),
    )
    gap = {"gpu": "a100", "dtype": "fp32"}
    policy = (
        {"analysis": {"gpu": "h100", "dtype": "bf16"}, "gap": gap}
        if override
        else {"analysis": gap}
    )
    target = compile_constraints("a100")
    with use_config({"defaults": policy}):
        schema = description()["inputSchema"]
        assert {k: schema["properties"][k]["default"] for k in gap} == gap
        for select in (live, {"ir": saved.document}, {"target": saved.document}):
            for options in (
                {},
                {"gpu": "h100"},
                {"dtype": "bf16"},
                {"gpu": "h100", "dtype": "bf16"},
                {"constraints": target.to_dict()},
            ):
                result = dispatch(
                    "proofline_reconcile", {**select, **options, "benchmark": report}
                )
                machine = compile_constraints(options.get("gpu", "a100"))
                assert result["constraint_revision"] == machine.revision()
                assert result["workload"]["dtype"] == options.get("dtype", "fp32")
                comparison = result["evidence_comparison"]
                if "dtype" in options:
                    assert comparison["status"] == "mismatched"
                    assert comparison["observed_us"] is None
                else:
                    assert comparison["status"] == "cross_device"
                    assert (
                        comparison["observed_us"]
                        == report["baseline_us"]["median_us_raw"]
                    )
        assert (
            analyze_gap(saved, benchmark=report)["constraint_revision"]
            == target.revision()
        )
        with pytest.raises(ValueError, match="not both"):
            dispatch(
                "proofline_reconcile",
                dict(
                    **live, benchmark=report, gpu="h100", constraints=target.to_dict()
                ),
            )


def test_standalone_trace_has_the_same_mcp_and_python_contract() -> None:
    from proofline.commands.mcp.reconcile import description
    from proofline.evidence.semantic import analyze_gap

    trace = {
        "traceEvents": [{"ph": "X", "cat": "kernel", "name": "mm", "ts": 1, "dur": 3}]
    }
    args = {"trace": trace, "n_steps_in_trace": 1}
    assert dispatch("proofline_reconcile", args) == analyze_gap(None, **args)
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(args, description()["inputSchema"])


def test_invalid_live_request_does_not_import_a_model(tmp_path: Path) -> None:
    source = tmp_path / "never.py"
    source.write_text("raise AssertionError('selector ran')\n")
    trace = {
        "traceEvents": [{"ph": "X", "cat": "kernel", "name": "mm", "ts": 1, "dur": 3}]
    }
    request = dict(target=f"{source}:Net", input_spec="2,2", trace=trace)
    for invalid in (
        {"eval_mode": "false"},
        {"eval_mode": False},
        {"batch_size": 0},
        {"prompt_len": -1},
        {"context_len": True},
        {"gen_len": -1},
        {"side": "other"},
        {"typo": True},
        {"dtype": "unknown"},
        {"benchmark": {}},
        {"input_spec": "nope"},
    ):
        with pytest.raises((TypeError, ValueError)):
            dispatch("proofline_reconcile", {**request, **invalid})
