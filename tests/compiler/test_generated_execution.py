"""An FX capture and an FP32 simulation are not evidence of a Triton launch."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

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

    def rounding(value, atol=0.0):
        sample = torch.full((8,), value, dtype=torch.float16)
        return pl.lower_fx_module_to_triton(
            RoundTrip(),
            sample,
            "h100",
            dtype="fp16",
            check_entry=pl.ObservationContract(atol=atol),
        )

    # The eager FP16 addition rounds before subtraction; the FP32
    # simulation and fused Triton code retain the intermediate low bit.
    rejected = rounding(2048)
    assert rejected["cpu_semantic_parity"]["verified"]
    from proofline.compiler.fx_triton_codegen import format_fx_codegen_report

    assert "Generated entry: counterexample" in format_fx_codegen_report(rejected)
    failure = _execution(rejected)
    assert failure["kind"] == "counterexample"
    detail = failure["details"]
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
