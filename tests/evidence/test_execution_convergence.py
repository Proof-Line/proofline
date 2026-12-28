"""Public call forms converge before sampling or assigning physical costs."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    SemanticInput,
    analyze_recurrent_rollout,
    attribute_from_profiler_trace,
    benchmark_ir,
    benchmark_pair,
    compile_constraints,
    profile_live_gap,
    reconcile_hardware_evidence,
    verify_ptx_kernel,
    verify_triton_kernel,
)
from proofline.commands.mcp.registry import dispatch
from proofline.experiments.semantic import RuntimePair
from proofline.host.frontends import capture_input
from proofline.source import from_spec

Record = dict[str, Any]


def _cell() -> SemanticInput:
    return SemanticInput(
        from_spec(
            {
                "name": "cell",
                "inputs": {"x": ["B", 256]},
                "parameters": {"weight": [256, 256]},
                "nodes": [{"op": "matmul", "name": "state", "inputs": ["x", "weight"]}],
            }
        )
    )


def test_live_and_saved_pairs_enter_the_same_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch import nn

    from proofline.experiments import bench

    target = compile_constraints("h100")
    seen: list[RuntimePair] = []
    original = bench._measure

    def record(pair: RuntimePair, **options: Any) -> Record:
        seen.append(pair)
        return original(pair, **options)

    monkeypatch.setattr(bench, "_measure", record)
    options: Record = {"backend": "cpu", "dtype": "fp32", "iters": 12, "warmup": 0}
    model = nn.ReLU()
    live = benchmark_pair(model, model, (3, 16), target=target, **options)
    saved = benchmark_ir(_cell(), _cell(), target=target, batch_size=3, **options)
    selector = dispatch(
        "proofline_bench",
        {
            **options,
            "constraints": target.to_dict(),
            "baseline": "torch.nn:ReLU",
            "candidate": "torch.nn:ReLU",
            "input_spec": "3,16",
        },
    )
    assert [pair.backend for pair in seen] == ["cpu"] * 3
    assert all(
        pair.device is not None and pair.device.revision == target.revision()
        for pair in seen
    )
    assert all(isinstance(pair.baseline.subject, SemanticInput) for pair in seen)
    assert all(
        report["ok"] and report["baseline_us"]["median_us_raw"] > 0
        for report in (live, saved, selector)
    )
    assert (
        live["baseline"]["workload_revision"]
        == selector["baseline"]["workload_revision"]
    )
    replay = dispatch(
        "proofline_reconcile",
        {
            "target": "torch.nn:ReLU",
            "input_spec": "3,16",
            "constraints": target.to_dict(),
            "dtype": "fp32",
            "benchmark": live,
        },
    )
    assert (
        replay["evidence_comparison"]["observed_us"]
        == live["baseline_us"]["median_us_raw"]
    )
    assert replay["evidence_comparison"]["status"] == "cross_device"


def test_replay_one_captured_observation_and_profile_saved_cell(tmp_path: Path) -> None:
    from torch import nn

    target = compile_constraints("h100")
    model = nn.Linear(16, 16)
    subject = capture_input(model, (3, 16), dtype="fp32", gpu=target)
    trace: Record = {
        "traceEvents": [{"ph": "X", "cat": "kernel", "name": "mm", "ts": 1, "dur": 301}]
    }
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace))
    direct = attribute_from_profiler_trace(path, model, (3, 16), target, dtype="fp32")
    saved = attribute_from_profiler_trace(
        path, SemanticInput(subject.document), gpu=target, dtype="fp32"
    )
    assert direct["semantic_revision"] == saved["semantic_revision"] == subject.revision
    assert direct["evidence_comparison"] == saved["evidence_comparison"]
    cell = _cell()
    result = profile_live_gap(
        cell, gpu=target, dtype="fp32", batch_size=3, backend="cpu", iters=2
    )
    assert result["materialization"] == "tensor_program" and result["backend"] == "cpu"
    assert result["semantic_revision"] == cell.revision
    assert result["constraint_revision"] == target.revision()
    assert result["T_eager_measured_us"] > 0


def test_recurrent_fold_counts_warm_weights_per_step() -> None:
    target = compile_constraints("h100")
    curve = analyze_recurrent_rollout(
        _cell(), gpu=target, dtype="bf16", steps=4, batch_candidates=[1, 4, 8]
    )["batch_curve"]
    assert [row["observed_param_reuse_stages"] for row in curve] == [4] * 3
    for row in curve:
        assert row["W_GFLOP"] == round(row["batch_size"] * 4 * 2 * 256**2 / 1e9, 4)
        assert row["repeated_param_MB"] == round(3 * 2 * 256**2 / 1e6, 3)


def test_pinned_artifact_ignores_conflicting_display_name() -> None:
    target = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"name": "v100", "BW": 8e11}}}}
    )
    plan: Record = {
        "device": "v100",
        "arch": target.arch,
        "constraint_revision": target.revision(),
        "kernel_schedules": [
            {
                "target": "mm",
                "best_schedule": {"binding": "compute", "occupancy_pct": 75},
            }
        ],
    }
    rows = "ID,Kernel Name,Duration,Compute (SM) Throughput,DRAM Throughput\n,,us,%,%\n1,mm,2.4,72,30\n"
    report = reconcile_hardware_evidence(plan, ncu_csv=rows, device=target)
    assert not report["identity_binding"]["plan_arch_conflict"]
    assert report["identity_binding"]["plan_to_ncu_bound"]
    mismatch = reconcile_hardware_evidence(
        plan, ncu_csv=rows, device=compile_constraints("h100")
    )
    assert mismatch["identity_binding"]["plan_constraint_conflict"]
    assert not mismatch["identity_binding"]["plan_to_ncu_bound"]


def test_inspection_parses_each_program_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofline.evidence import ptx_perf, ptx_verify
    from proofline.evidence.ptx import triton_lowering

    target = compile_constraints("h100")
    calls: list[str] = []
    parse = ptx_verify.parse_program
    extract = triton_lowering._extract_triton_ast_unwrapped

    def read(source: Any) -> Record:
        calls.append("ptx")
        return parse(source)

    def unwrap(kernel: Any) -> Any:
        calls.append("triton")
        return extract(kernel)

    monkeypatch.setattr(ptx_verify, "parse_program", read)
    monkeypatch.setattr(ptx_perf, "parse_program", read)
    monkeypatch.setattr(triton_lowering, "_extract_triton_ast_unwrapped", unwrap)
    module = ".version 8.0\n.target sm_90a\n.visible .entry mm(){ret;}"
    raw = verify_ptx_kernel(module, constraints=target, perf=True)
    func = ast.parse("def mm(x):\n    a=tl.load(x)").body[0]
    triton = verify_triton_kernel(func, gpu="h100", use_z3=False)
    assert (
        raw["constraint_revision"] == triton["constraint_revision"] == target.revision()
    )
    assert raw["perf_audit"]["target_arch_known"]
    assert calls == ["ptx", "triton"]


def test_recurrent_sweep_resamples_only_new_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch import nn

    from proofline.host import frontends

    seen: list[int] = []
    machine = compile_constraints("h100")
    model = nn.Linear(16, 16)
    captured = capture_input(model, (3, 16), gpu=machine, dtype="bf16")

    def record(
        module: nn.Module, inputs: tuple[int, ...], **kwargs: Any
    ) -> SemanticInput:
        seen.append(inputs[0])
        return capture_input(module, inputs, **kwargs)

    monkeypatch.setattr(frontends, "capture_input", record)
    result = analyze_recurrent_rollout(
        model,
        (3, 16),
        gpu=machine,
        dtype="bf16",
        batch_candidates=(1, 3, 7),
        initial_observation=captured,
    )
    assert all(row["ok"] for row in result["batch_curve"])
    assert seen == [1, 7]


@pytest.mark.parametrize(
    ("spelling", "kind"),
    [
        ("f16", "fp16"),
        ("fp8_e4m3", "fp8_e4m3"),
        ("fp8_e5m2", "fp8_e5m2"),
        ("tf32", "tf32"),
    ],
)
def test_triton_error_model_retains_operand_format(spelling: str, kind: str) -> None:
    func = ast.parse("def k(x):\n    a=tl.load(x)").body[0]
    direct = verify_triton_kernel(func, gpu="h100", dtype=spelling, use_z3=False)
    detached = verify_triton_kernel(
        func, constraints=compile_constraints("h100"), dtype=spelling, use_z3=False
    )
    assert direct["dtype"] == detached["dtype"] == kind
    assert direct["constraint_revision"] == detached["constraint_revision"]


def test_runtime_pair_reopens_retained_format_scope() -> None:
    from torch import nn

    from proofline import physical

    image = compile_constraints(
        "h100", config={"catalogs": {"formats": {"fp32": {"aliases": ["internal32"]}}}}
    )
    with physical(image) as retained:
        revision: str = retained.revision
    model = nn.ReLU()
    report = benchmark_pair(
        model,
        model,
        (8, 32),
        target=retained,
        dtype="internal32",
        backend="cpu",
        warmup=0,
        iters=8,
    )
    assert report["ok"] and report["constraint_revision"] == revision
    assert report["environment"]["dtype_canonical"] == "fp32"
    assert report["baseline"]["prediction"]["W_GFLOP"] == 256 / 1e9
