"""An FX capture and an FP32 simulation are not evidence of a Triton launch."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from torch import nn

import proofline as pl


class RoundTrip(nn.Module):
    def forward(self, x):
        return (x + 1) - x


def _execution(report):
    evidence = report["generated_execution"]
    assert not report["deployment_authorized"]
    assert evidence["stage"] == "implementation"
    assert evidence["subject_revision"] == report["implementation_revision"]
    details = evidence["details"]
    assert details["entry_point"] == "run_fused_module"
    assert (
        details["source_sha256"]
        == hashlib.sha256(report["combined_code"].encode()).hexdigest()
    )
    assert details["executed_generated_code"]
    assert details["checked_calls"] == 2
    json.dumps(report, allow_nan=False)
    return evidence


def test_entry_check_requires_an_explicit_observation_contract():
    x = torch.ones(4)
    result = pl.lower_fx_module_to_triton(RoundTrip(), x)
    assert "generated_execution" not in result
    with pytest.raises(TypeError, match="ObservationContract"):
        pl.lower_fx_module_to_triton(RoundTrip(), x, check_entry=True)


def test_replayed_graph_without_kernels_is_not_a_triton_sample():
    pytest.importorskip("triton")
    report = pl.lower_fx_module_to_triton(
        RoundTrip(),
        torch.tensor([2**60]),
        verify_cpu=False,
        check_entry=pl.ObservationContract(),
    )
    assert report["cpu_semantic_parity"]["skipped"]
    record = _execution(report)
    details = record["details"]
    assert record["kind"] == "unknown"
    assert details["entry_matched"] and not details["all_kernels_exercised"]
    assert details["basis"] == "framework_only"
    assert not details["verified"]
    assert all(set(routes.values()) == {"reference"} for routes in details["routes"])


def test_entry_delegation_is_not_group_replay():
    pytest.importorskip("triton")

    class Configured(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = [2]  # No portable binding for a mutable Python option.

        def forward(self, x):
            return x + self.config[0]

    result = pl.lower_fx_module_to_triton(
        Configured(), torch.ones(4), check_entry=pl.ObservationContract()
    )
    assert result["module_signature"] is None
    evidence = _execution(result)
    assert evidence["kind"] == "unknown"
    details = evidence["details"]
    assert details["basis"] == "eager_only"
    assert details["routes"] == [{"module": "eager"}] * 2
    assert details["entry_matched"] and not details["kernel_calls"]


def test_no_coverage_for_a_launcher_that_returns_without_dispatch(monkeypatch):
    pytest.importorskip("triton")
    from proofline.host import models

    load = models.load_source_file

    def bypass(path):
        module = load(path)
        module.launch_k0_fused_pointwise_dag = lambda x, **_: (x + 1) - x
        return module

    monkeypatch.setattr(models, "load_source_file", bypass)
    result = pl.lower_fx_module_to_triton(
        RoundTrip(), torch.ones(4), check_entry=pl.ObservationContract()
    )
    evidence = _execution(result)
    details = evidence["details"]
    assert evidence["kind"] == "unknown"
    assert details["entry_matched"] and not details["all_kernels_exercised"]
    assert details["basis"] == "unobserved"
    assert details["routes"] == [{"k0_fused_pointwise_dag": "unobserved"}] * 2
    assert not details["kernel_calls"]


def test_an_unloadable_implementation_has_no_sample(monkeypatch):
    from proofline.host import models

    monkeypatch.setattr(models, "load_source_file", lambda _: None)
    result = pl.lower_fx_module_to_triton(
        RoundTrip(), torch.ones(4), check_entry=pl.ObservationContract()
    )
    evidence = result["generated_execution"]
    assert evidence["kind"] == "unknown"
    details = evidence["details"]
    assert details["basis"] == "not_executed"
    assert details["verdict"] == "ENTRY_LOAD_FAILED"
    assert not details["executed_generated_code"] and not details["verified"]
    assert details["checked_calls"] == 0 and not details["kernel_calls"]


def _interpreted_checks():
    class Stateful(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("step", torch.zeros(1))

        def forward(self, x):
            torch.rand_like(x)
            self.step.add_(1)
            x.add_(1)
            return {"value": x + self.step, "alias": x}

    model = Stateful()
    x = torch.ones(2, 4)
    rng = torch.get_rng_state()
    report = pl.lower_fx_module_to_triton(
        model,
        x,
        "h100",
        dtype="fp32",
        verify_cpu=False,
        check_entry=pl.ObservationContract(),
    )
    record = _execution(report)
    assert record["kind"] == "sample"
    details = record["details"]
    assert details["basis"] == "triton_cpu_interpreter"
    assert details["all_kernels_exercised"] and details["verified"]
    assert [k["call_index"] for k in details["kernel_calls"]] == [0, 1]
    for event in details["kernel_calls"]:
        assert event["backend"] == "triton_cpu_interpreter"
        assert event["kernel_id"] == "k3_fused_pointwise_dag"
        assert event["status"] == "completed"
    for routes in details["routes"]:
        assert list(routes.values()).count("triton") == 1
        assert list(routes.values()).count("reference") == 3
    assert model.training and model.step._version == x._version == 0
    assert model.step.eq(0).all() and x.eq(1).all()
    assert torch.equal(rng, torch.get_rng_state())

    class Partial(nn.Module):
        def forward(self, a, b):
            return torch.relu(a), torch.softmax(b, dim=-1)

    mixed = _execution(
        pl.lower_fx_module_to_triton(
            Partial(),
            (x, x.T),
            "h100",
            dtype="fp32",
            check_entry=pl.ObservationContract(),
        )
    )
    assert mixed["kind"] == "unknown"
    assert mixed["details"]["entry_matched"]
    assert mixed["details"]["verdict"] == "INCOMPLETE_KERNEL_COVERAGE"
    for routes in mixed["details"]["routes"]:
        assert set(routes.values()) == {"triton", "reference"}

    def rounding(value, atol=0.0, dtype=torch.float16):
        sample = torch.full((8,), value, dtype=dtype)
        return pl.lower_fx_module_to_triton(
            RoundTrip(),
            sample,
            "h100",
            dtype="fp16",
            check_entry=pl.ObservationContract(atol=atol),
        )

    original = _execution(rounding(2048))
    assert original["kind"] == "sample" and original["details"]["max_abs_diff"] == 0
    for dtype, value in [
        (torch.float16, 2050),
        (torch.bfloat16, 256),
        (torch.float32, 2048),
    ]:
        issued = rounding(value, dtype=dtype)
        check = _execution(issued)
        assert check["kind"] == "sample", check
        assert check["details"]["max_abs_diff"] == 0
        assert issued["kernels"][0]["fx_nodes"] == ["add", "sub"]

    _check_fused_boundaries()
    _check_late_failure()

    # Reproduce the old emitter, which let FP32 registers carry the low bit
    # across addition and subtraction. Run the resulting kernel, not a mock.
    with patch(
        "proofline.compiler.lowering.pointwise.round_intermediate",
        side_effect=lambda expr, *args: expr,
    ):
        _check_missing_rounding(rounding, original)


def _check_missing_rounding(rounding, original):
    rejected = rounding(2048)
    assert rejected["cpu_semantic_parity"]["verified"]
    from proofline.compiler.fx_triton_codegen import format_fx_codegen_report

    assert "Generated entry: counterexample" in format_fx_codegen_report(rejected)
    failure = _execution(rejected)
    assert failure["kind"] == "counterexample"
    assert failure["subject_revision"] != original["subject_revision"]
    detail = failure["details"]
    assert detail["sample_revision"] == original["details"]["sample_revision"]
    assert detail["verdict"] == "VALUE_DRIFT" and detail["max_abs_diff"] == 1
    assert detail["first_failure"]["call_index"] == 0
    assert detail["all_kernels_exercised"] and not detail["verified"]
    assert not detail["entry_matched"]
    matched, relaxed = _execution(rounding(1)), _execution(rounding(2048, atol=1))
    assert matched["kind"] == relaxed["kind"] == "sample"
    assert (
        matched["subject_revision"]
        == relaxed["subject_revision"]
        == failure["subject_revision"]
    )
    assert matched["details"]["sample_revision"] != detail["sample_revision"]
    assert relaxed["details"]["sample_revision"] == detail["sample_revision"]
    assert len({item["context_revision"] for item in (matched, relaxed, failure)}) == 3
    assert _execution(rounding(2048)) == failure


def _check_late_failure():
    from proofline.host.models import load_source_file

    def delayed(path):
        module = load_source_file(path)
        launch = module.launch_k0_fused_pointwise_dag
        done = False

        def fail_second(*args, **kwargs):
            nonlocal done
            if done:
                raise RuntimeError("private message")
            done = True
            return launch(*args, **kwargs)

        module.launch_k0_fused_pointwise_dag = fail_second
        return module

    with patch("proofline.host.models.load_source_file", side_effect=delayed):
        result = pl.lower_fx_module_to_triton(
            RoundTrip(), torch.ones(4), check_entry=pl.ObservationContract()
        )
    evidence = result["generated_execution"]
    assert evidence["kind"] == "counterexample"
    details = evidence["details"]
    assert details["checked_calls"] == 1
    assert details["entry_exceptions"] == [{"call_index": 1, "type": "RuntimeError"}]
    assert details["first_failure"]["check"] == "unexpected_exception"
    assert len(details["kernel_calls"]) == 1
    assert not details["verified"] and not details["all_kernels_exercised"]
    assert "private message" not in json.dumps(evidence)


def _check_fused_boundaries():
    class Fork(nn.Module):
        def forward(self, x):
            a = x + 1
            return a, a - x

    class Product(nn.Module):
        def forward(self, x, w, y):
            return (x @ w) - y

    class Chain(nn.Module):
        def forward(self, x, w, y):
            return ((x @ w) + 1) - y

    class SavedResidual(nn.Module):
        def forward(self, x, delta):
            r = x + delta
            return r, torch.softmax(r, dim=-1)

    class PostRow(nn.Module):
        def forward(self, x, y):
            return (torch.softmax(x, dim=-1) + y) - y

    class Row(nn.Module):
        def forward(self, x):
            return torch.softmax(x, dim=-1) - 0.333251953125  # half(1/3)

    x = torch.full((2, 16), 2048, dtype=torch.float16)
    delta = torch.zeros_like(x)
    delta[:, 0] = 1
    w = torch.zeros((16, 16), dtype=x.dtype)
    w[0] = 1
    # The exact dot is halfway between adjacent FP16 values 2048 and 2050.
    a, b = x.clone(), w.clone()
    a[:, 1] = b[1] = 1
    for model, args, pattern in (
        (Fork(), x + 2, "fused_pointwise_dag"),
        (Product(), (a, b, x), "fused_gemm_epilogue"),
        (Chain(), (x, w, x), "fused_gemm_epilogue"),
        (SavedResidual(), (x, delta), "fused_rowwise_reduction"),
        (PostRow(), (x, x), "fused_rowwise_reduction"),
        (Row(), x[:, :3].clone(), "fused_rowwise_reduction"),
    ):
        result = pl.lower_fx_module_to_triton(
            model, args, "h100", dtype="fp16", check_entry=pl.ObservationContract()
        )
        (group,) = result["kernels"]
        assert group["pattern"] == pattern
        evidence = _execution(result)
        assert evidence["kind"] == "sample", evidence
        assert evidence["details"]["max_abs_diff"] == 0


def test_interpreter_checks_fused_execution_and_does_not_reuse_a_projection(tmp_path):
    pytest.importorskip("triton", minversion="3.3")
    # Triton selects the interpreter at import. Use this checkout and
    # PyTorch installation, not a globally installed copy of either.
    roots = [Path(m.__file__).resolve().parents[1] for m in (pl, torch)]
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env={
            **os.environ,
            "TRITON_INTERPRET": "1",
            "PYTHONPATH": os.pathsep.join(map(str, roots)),
        },
        cwd=tmp_path,
        check=True,
    )


if __name__ == "__main__":
    _interpreted_checks()
