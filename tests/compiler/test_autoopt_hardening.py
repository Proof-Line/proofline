"""Regression tests for PR #39 auto-optimization, autoloop, and replay hardening."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import runpy
from pathlib import Path
from typing import Any

import pytest


def _strip_docstrings(source: str) -> str:
    """Return canonical AST dump ignoring comments and docstrings."""
    tree: ast.Module = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body.pop(0)
    return ast.dump(tree, include_attributes=False)


def _sample_gemm_code(
    *,
    epilogue: tuple[str, ...] = (),
    split_k: int = 1,
    swizzle_xor: bool = True,
    vectorize_128b: bool = False,
    block_n: int = 32,
) -> str:
    pytest.importorskip("proofline._native.constraints")
    from proofline.compiler.forge.matmul import _render_gemm_triton
    from proofline.hardware.arch_specs import get_arch_capability

    cap = get_arch_capability("h100")
    cfg = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": 16,
        "GROUP_SIZE_M": 4,
        "SPLIT_K": split_k,
        "num_warps": 4,
        "num_stages": 2,
    }
    return _render_gemm_triton(
        32,
        64,
        32,
        "fp32",
        {"smem_swizzle": "CuTe XOR swizzle"},
        [cfg],
        epilogue,
        False,
        cap=cap,
        sm_count=132,
        config_overrides={
            "swizzle_xor": swizzle_xor,
            "vectorize_128b": vectorize_128b,
        },
    )


# ---------------------------------------------------------------------------
# Bug 1: Harness input cloning & post-call input mutation detection
# ---------------------------------------------------------------------------


def test_harness_clones_inputs_and_rejects_inplace_mutation(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("proofline._native.constraints")
    from proofline.compiler.tuning.harness import emit_operator_bench_harness

    code: str = emit_operator_bench_harness(
        {"mode": "family", "family": "gemm", "m": 4, "n": 4, "k": 4},
        [{"candidate_id": "cand_0"}],
        dtype="fp32",
        warmup=1,
        iters=2,
        l2_flush_mb=0,
    )
    script: Path = tmp_path / "harness.py"
    script.write_text(code, encoding="utf-8")
    ns: dict[str, Any] = runpy.run_path(str(script))
    bench = ns["benchmark_candidate"]

    x = torch.ones(4, 4, dtype=torch.float32)
    orig = x.clone()

    # Pure candidate passes and leaves caller input untouched.
    ok = bench(lambda t: t * 2.0, lambda t: t + t, (x,), warmup=1, iters=2, l2_flush_mb=0)
    assert ok["parity_passed"] is True
    assert torch.equal(x, orig)

    # Candidate mutating input in-place and returning it must fail parity even
    # when ref_fn returns an alias of its input.
    mut_alias = bench(
        lambda t: t,
        lambda t: t.add_(1.0),
        (x,),
        warmup=1,
        iters=2,
        l2_flush_mb=0,
    )
    assert mut_alias["parity_passed"] is False
    assert mut_alias["max_abs_diff"] == pytest.approx(1.0)
    assert torch.equal(x, orig)

    # Candidate returning exact output while secretly mutating input must also fail.
    def sneaky(t: Any) -> Any:
        out = t * 2.0
        t.add_(1.0)
        return out

    mut_hidden = bench(
        lambda t: t * 2.0, sneaky, (x,), warmup=1, iters=2, l2_flush_mb=0
    )
    assert mut_hidden["parity_passed"] is False
    assert torch.equal(x, orig)

    # Finding #1a: Aliased arguments (x, x) must preserve storage sharing within
    # each side while staying isolated between ref and cand.
    def ref_alias(a: Any, b: Any) -> Any:
        a.zero_()
        return b

    def cand_ignore_alias(a: Any, b: Any) -> Any:
        out = b.clone()
        a.zero_()
        return out

    alias_res = bench(
        ref_alias, cand_ignore_alias, (x, x), warmup=1, iters=2, l2_flush_mb=0
    )
    assert alias_res["parity_passed"] is False
    assert torch.equal(x, orig)

    # Finding #1b: Non-contiguous view strides must be preserved during parity.
    non_contig = torch.arange(8.0, dtype=torch.float32)[::2]
    assert non_contig.stride() == (2,)
    seen_strides: list[tuple[int, ...]] = []

    def cand_stride_bug(t: Any) -> Any:
        seen_strides.append(tuple(t.stride()))
        return t * 2.0 if t.is_contiguous() else t * 3.0

    stride_res = bench(
        lambda t: t * 2.0, cand_stride_bug, (non_contig,), warmup=1, iters=2, l2_flush_mb=0
    )
    assert (2,) in seen_strides
    assert stride_res["parity_passed"] is False

    # Finding #4: Pure ops preserving NaN/Inf inputs while emitting finite outputs pass parity.
    nan_in = torch.tensor([1.0, float("nan"), float("inf"), float("-inf")])
    nan_res = bench(
        lambda t: torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=-1.0),
        lambda t: torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=-1.0),
        (nan_in,),
        warmup=1,
        iters=2,
        l2_flush_mb=0,
    )
    assert nan_res["parity_passed"] is True


# ---------------------------------------------------------------------------
# Bug 2 & Bug 5: measured_ci95_us noise gating + paired ref_median_us status
# ---------------------------------------------------------------------------


def test_observations_derives_ci_half_width_and_blocks_overlap_promotion(
    tmp_path: Path,
) -> None:
    pytest.importorskip("proofline._native.constraints")
    from proofline import OperatorOptSession
    from proofline.compiler.tuning.observations import Measurement

    sess = OperatorOptSession.create(
        tmp_path / "ci_session.json",
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        dtype="bf16",
        max_rounds=8,
        patience=4,
        target_efficiency=0.99,
        max_rel_noise=0.10,
    )
    batch = sess.request_batch(2)["proposed_candidates"]
    assert len(batch) >= 2

    # Direct parser check: [93.0, 101.0] around 97.0 -> half-width 4.0.
    m = Measurement.read(
        {
            "trial_key": batch[0]["trial_key"],
            "measured_us": 97.0,
            "measured_ci95_us": [93.0, 101.0],
            "ref_median_us": 194.0,
            "parity_passed": True,
        }
    )
    assert m.ci_half_width_us == pytest.approx(4.0)
    assert m.ref_median_us == pytest.approx(194.0)

    with pytest.raises(ValueError, match="lower bound"):
        Measurement.read(
            {
                "trial_key": batch[0]["trial_key"],
                "measured_us": 97.0,
                "measured_ci95_us": [101.0, 93.0],
                "parity_passed": True,
            }
        )

    # Incumbent at 100 us with tight CI promotes; 97 us with [93, 101] overlaps 100 -> noisy_skip.
    r0 = sess.observe(
        [
            {
                "trial_key": batch[0]["trial_key"],
                "measured_us": 100.0,
                "measured_ci95_us": [99.0, 101.0],
                "ref_median_us": 250.0,
                "parity_passed": True,
            }
        ]
    )
    assert r0["receipts"][0]["promoted"] is True
    assert r0["receipts"][0]["noisy_skip"] is False

    # Bug 5: status() uses paired measured ref_median_us rather than modeled baseline.
    st0 = r0["status"]
    assert st0["best_measured_ref_us"] == pytest.approx(250.0)
    assert st0["best_speedup_baseline_source"] == "measured_ref"
    assert st0["best_speedup_vs_measured_ref_x"] == pytest.approx(2.5)
    assert st0["best_speedup_vs_baseline_x"] == pytest.approx(2.5)
    assert st0["best_speedup_vs_predicted_baseline_x"] == pytest.approx(
        round(st0["baseline_wall_us"] / 100.0, 4)
    )

    r1 = sess.observe(
        [
            {
                "trial_key": batch[1]["trial_key"],
                "measured_us": 97.0,
                "measured_ci95_us": [93.0, 101.0],
                "ref_median_us": 250.0,
                "parity_passed": True,
            }
        ]
    )
    assert r1["receipts"][0]["noisy_skip"] is True
    assert r1["receipts"][0]["promoted"] is False
    assert r1["status"]["best_candidate_id"] == batch[0]["candidate_id"]


def test_status_labels_modeled_baseline_when_ref_median_absent(tmp_path: Path) -> None:
    pytest.importorskip("proofline._native.constraints")
    from proofline import OperatorOptSession

    sess = OperatorOptSession.create(
        tmp_path / "modeled_status.json",
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        dtype="bf16",
    )
    cid = next(iter(sess.state["candidates"]))
    sess.record_trial(cid, 50.0, parity_passed=True)
    st = sess.status()
    assert st["best_measured_ref_us"] is None
    assert st["best_speedup_vs_measured_ref_x"] is None
    assert st["best_speedup_baseline_source"] == "modeled_eager"
    assert st["best_speedup_vs_baseline_x"] == st["best_speedup_vs_predicted_baseline_x"]


def test_legacy_session_retries_worker_json_without_conflict(tmp_path: Path) -> None:
    """Sessions persisted on v3.0.0 before measured_ci95_us/ref_median_us digestion retry cleanly."""
    pytest.importorskip("proofline._native.constraints")
    from proofline import OperatorOptSession
    from proofline.compiler.tuning.observations import Measurement

    path = tmp_path / "legacy_retry.json"
    sess = OperatorOptSession.create(
        path,
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        dtype="bf16",
    )
    trial = sess.request_batch(1)["proposed_candidates"][0]
    worker_json: dict[str, Any] = {
        "trial_key": trial["trial_key"],
        "measured_us": 100.0,
        "measured_ci95_us": [99.0, 101.0],
        "ref_median_us": 250.0,
        "parity_passed": True,
        "max_abs_diff": 0.0,
    }
    first = sess.observe([worker_json])
    assert first["accepted"] == 1
    orig_round = first["receipts"][0]["round"]

    # Rewrite persisted trial to the exact pre-PR39 (v3.0.0) shape: no
    # ci_half_width_us/ref_median_us fields and legacy evidence_id digest.
    state = json.loads(path.read_text(encoding="utf-8"))
    legacy_id = Measurement.read(worker_json).legacy_identity()
    state["trials"][0].pop("ci_half_width_us", None)
    state["trials"][0].pop("ref_median_us", None)
    state["trials"][0]["evidence_id"] = legacy_id
    state["candidates"][trial["candidate_id"]].pop("ref_median_us", None)
    path.write_text(json.dumps(state), encoding="utf-8")

    reloaded = OperatorOptSession.load(path)
    retry = reloaded.observe([worker_json])
    assert retry["accepted"] == 0
    assert retry["receipts"][0]["replayed"] is True
    assert retry["receipts"][0]["round"] == orig_round

    # Genuine conflict on a legacy trial must still raise ValueError.
    with pytest.raises(ValueError, match="Conflicting"):
        reloaded.observe([{**worker_json, "parity_passed": False}])


# ---------------------------------------------------------------------------
# Bug 3 & Bug 4: Matmul fp8_quant full-row reduction & real swizzle/vec ASTs
# ---------------------------------------------------------------------------


def test_matmul_fp8_quant_uses_full_row_reduction_not_tile_max() -> None:
    for epilogue in (("fp8_quant",), ("bias", "fp8_quant"), ("fp8_quant", "bias")):
        code_16 = _sample_gemm_code(epilogue=epilogue, split_k=1, block_n=16)
        code_32 = _sample_gemm_code(epilogue=epilogue, split_k=1, block_n=32)
        ast.parse(code_16)
        ast.parse(code_32)
        assert "tl.max(" not in code_16
        assert "c.abs().amax(dim=-1, keepdim=True)" in code_16
        assert "dtype=torch.float32" in code_16
        assert "c.to(a.dtype).reshape(output_shape)" in code_16
        if epilogue == ("bias", "fp8_quant"):
            assert "bias_ptr" in code_16
            assert "c = c + bias[:, None, :].float()" not in code_16
        elif epilogue == ("fp8_quant", "bias"):
            assert "bias_ptr" not in code_16
            assert "c = c + bias[:, None, :].float()" in code_16


def test_matmul_swizzle_and_vectorize_knobs_emit_distinct_executable_asts() -> None:
    pytest.importorskip("proofline._native.constraints")
    from proofline.compiler.forge.audit import _audit_generated_triton_source

    combos = (
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    )
    asts: dict[tuple[bool, bool], str] = {}
    for swizzle, vec in combos:
        code = _sample_gemm_code(swizzle_xor=swizzle, vectorize_128b=vec)
        audit = _audit_generated_triton_source(code, smem_kb=16.0, smem_cap_kb=228.0)
        assert audit["ast_syntax_valid"] is True
        assert audit["has_vector_alignment_hints"] is vec
        if swizzle:
            assert "num_pid_in_group" in code
        else:
            assert "num_pid_in_group" not in code
            assert "pid_m = pid // num_pid_n" in code
        asts[(swizzle, vec)] = _strip_docstrings(code)
    assert len(set(asts.values())) == 4


def test_triton_swizzle_mutation_reports_cta_grouping_honestly() -> None:
    pytest.importorskip("proofline._native.constraints")
    from proofline.compiler.op_autoopt import mutate_kernel_from_evidence

    ncu_bank = (
        '"ID","Kernel Name","Metric Name","Metric Value"\n'
        '"0","gemm","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","5000000"\n'
        '"0","gemm","sm__throughput.avg.pct_of_peak_sustained_elapsed","40"\n'
    )
    res = mutate_kernel_from_evidence(
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        {
            "backend": "triton",
            "launch_mode": "cuda_graph_capture",
            "BLOCK_M": 128,
            "BLOCK_N": 128,
            "BLOCK_K": 64,
            "num_warps": 4,
            "num_stages": 3,
            "split_k": 1,
            "swizzle_xor": False,
        },
        "h100",
        floor_us=5.0,
        measured_us=20.0,
        ncu_csv=ncu_bank,
    )
    if res["mutated_config"].get("swizzle_xor") is True:
        assert all("CuTe XOR SMEM swizzle" not in c for c in res["applied_changes"])
        assert any("grouped L2 CTA" in c for c in res["applied_changes"])


# ---------------------------------------------------------------------------
# Bug 6, Bug 7, Bug 8: AutoLoop conflicting metrics, duplicate import, raw CI
# ---------------------------------------------------------------------------


def test_native_autoloop_adjudicate_respects_speedup_valid() -> None:
    pytest.importorskip("proofline._native.constraints")
    from proofline._native import autoloop as loop

    incumbent = loop.Incumbent(None, True, 1.0, 1.0, None)
    blocked = loop.Measurement(
        True, True, True, True, 100.0, 50.0, 2.0, (2.0, 2.0), speedup_valid=False
    )
    res_blocked = loop.adjudicate(incumbent, blocked)
    assert res_blocked.trusted is True
    assert res_blocked.verdict == loop.Verdict.RETAIN

    allowed = loop.Measurement(
        True, True, True, True, 100.0, 50.0, 2.0, (2.0, 2.0), speedup_valid=True
    )
    res_allowed = loop.adjudicate(incumbent, allowed)
    assert res_allowed.verdict == loop.Verdict.PROMOTE


def _make_autoloop_bench_builder(tmp_path: Path, *, patience_no_gain: int = 2) -> tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    pytest.importorskip("proofline._native.constraints")
    from proofline._native import paired as paired_native
    from proofline.experiments.autoloop import OptimizationSession
    from proofline.experiments.bench import benchmark_pair
    from proofline.experiments.measurement.contracts import (
        _OFFICIAL_BOOTSTRAP_RESAMPLES,
        _OFFICIAL_BOOTSTRAP_SEED,
    )
    from proofline.experiments.measurement.statistics import (
        PairedStatistics,
        infer_pairs,
    )

    model = torch.nn.Linear(8, 8)
    sample = torch.randn(4, 8)
    sess = OptimizationSession.create(
        tmp_path / "loop.json",
        baseline_model=model,
        example_input=sample,
        gpu="cpu_avx512",
        dtype="fp32",
        patience_no_gain=patience_no_gain,
    )
    template: dict[str, Any] = benchmark_pair(
        model,
        model,
        sample,
        backend="cpu",
        warmup=0,
        iters=40,
        check_parity=True,
        label_candidate="cand",
    )

    def _build_report(
        cand_label: str,
        base_samples: list[float],
        cand_samples: list[float],
    ) -> dict[str, Any]:
        rep: dict[str, Any] = copy.deepcopy(template)
        rep["label_candidate"] = cand_label
        rep["workload_identity"]["label_candidate"] = cand_label
        rep["raw_samples_us"] = {
            "baseline": list(base_samples),
            "candidate": list(cand_samples),
        }
        for key, arr in (("baseline_us", base_samples), ("candidate_us", cand_samples)):
            s = sorted(arr)
            n = len(s)
            med = 0.5 * (s[n // 2 - 1] + s[n // 2]) if n % 2 == 0 else s[n // 2]
            mean = sum(s) / n
            var = sum((x - mean) ** 2 for x in s) / (n - 1)
            rep[key].update(
                {
                    "n": n,
                    "min_us": round(s[0], 4),
                    "median_us": round(med, 4),
                    "median_us_raw": med,
                    "mean_us": round(mean, 4),
                    "mean_us_raw": mean,
                    "std_us": round(var**0.5, 4),
                    "p95_us": round(s[min(n - 1, int(0.95 * (n - 1)))], 4),
                    "worst_us": round(s[-1], 4),
                }
            )
        stats: PairedStatistics = infer_pairs(
            base_samples,
            cand_samples,
            n_resamples=_OFFICIAL_BOOTSTRAP_RESAMPLES,
            rng_seed=_OFFICIAL_BOOTSTRAP_SEED,
        )
        paired = stats.report()
        dec = paired_native.assess_pair(
            stats.count,
            rep["parity"]["status"],
            rep["target_isolation"] == "ISOLATED_CLONE",
            True,
            stats.regression,
            stats.confidence,
            rep["paired_comparison"].get("max_regression_pct"),
        )
        paired["statistically_distinguishable"] = dec["statistically_distinguishable"]
        rep["paired_comparison"].update(
            {
                **paired,
                "delta_median_pct": paired.get("regression_pct"),
                "point_estimate_regression_ok": dec["point_estimate_regression_ok"],
                "confidence_regression_ok": dec["confidence_regression_ok"],
            }
        )
        rep.update(
            {
                "verdict": dec["verdict"],
                "performance_verdict": dec["performance_verdict"],
                "regression_gate_status": dec["regression_gate_status"],
                "point_gate_passed": dec["point_gate_passed"],
                "confidence_gate_passed": dec["confidence_gate_passed"],
                "gate_passed": dec["gate_passed"],
                "speedup_valid": dec["speedup_valid"],
                "evidence_tier": dec["evidence_tier"],
            }
        )
        return rep

    return sess, _build_report


def test_autoloop_blocks_conflicting_metrics_promotion(tmp_path: Path) -> None:
    sess, build_report = _make_autoloop_bench_builder(tmp_path)
    # 40 AB/BA blocks where median speedup is 2.0x [2.0, 2.0] while sparse tail
    # spikes make paired mean delta significantly slower (+140 us).
    conflict_rep = build_report(
        "conflict_cand", [100.0] * 40, [50.0] * 30 + [810.0] * 10
    )
    assert conflict_rep["performance_verdict"] == "CONFLICTING_METRICS"
    assert conflict_rep["speedup_valid"] is False
    assert conflict_rep["paired_comparison"]["statistically_distinguishable"] is False

    res = sess.record_external_bench("conflict_cand", conflict_rep, est_latency_us=60.0)
    assert res["record"]["status"] == "ACCEPTED_NO_SIGNIFICANT_GAIN"
    assert res["record"]["speedup_valid"] is False
    assert sess.state["best_candidate"]["is_baseline"] is True


def test_autoloop_record_external_bench_is_idempotent(tmp_path: Path) -> None:
    sess, build_report = _make_autoloop_bench_builder(tmp_path, patience_no_gain=2)
    rep = build_report("same_cand", [100.0] * 40, [100.0] * 40)
    r0 = sess.record_external_bench("same_cand", rep, est_latency_us=95.0)
    assert r0["record"]["status"] == "ACCEPTED_NO_SIGNIFICANT_GAIN"
    hist_len = len(sess.state["history"])
    cal_len = len(sess.state["calibrator"]["samples"])

    # Re-importing the exact same external report must not duplicate history,
    # calibrator samples, or exhaust patience.
    r_dup1 = sess.record_external_bench("same_cand", rep, est_latency_us=95.0)
    r_dup2 = sess.record_external_bench("same_cand", rep, est_latency_us=95.0)
    assert r_dup1["replayed"] is True
    assert r_dup2["replayed"] is True
    assert len(sess.state["history"]) == hist_len
    assert len(sess.state["calibrator"]["samples"]) == cal_len
    assert sess.diagnose()["stopping_decision"]["reason"] != "PATIENCE_EXHAUSTED"

    # A genuinely distinct report for the same candidate appends normally.
    rep_new = build_report("same_cand", [100.0] * 40, [99.5] * 40)
    r_new = sess.record_external_bench("same_cand", rep_new, est_latency_us=95.0)
    assert not r_new.get("replayed", False)
    assert len(sess.state["history"]) == hist_len + 1


def test_autoloop_preserves_raw_speedup_ci_precision(tmp_path: Path) -> None:
    sess, build_report = _make_autoloop_bench_builder(tmp_path)
    # Fix baseline at 120.0 us; two strictly faster candidates have distinct raw
    # CIs [1.20003, 1.20003] vs [1.20004, 1.20004] that both display-round to [1.2, 1.2].
    rep_1 = build_report("raw_ci_1", [120.0] * 40, [120.0 / 1.20003] * 40)
    assert rep_1["paired_comparison"]["speedup_ci95_x"] == [1.2, 1.2]
    assert rep_1["paired_comparison"]["speedup_ci95_x_raw"] == pytest.approx(
        [1.20003, 1.20003]
    )
    r1 = sess.record_external_bench("raw_ci_1", rep_1)
    assert r1["record"]["status"] == "PROMOTED_NEW_BEST"
    assert sess.state["best_candidate"]["speedup_ci95_x_raw"] == pytest.approx(
        [1.20003, 1.20003]
    )

    rep_2 = build_report("raw_ci_2", [120.0] * 40, [120.0 / 1.20004] * 40)
    assert rep_2["paired_comparison"]["speedup_ci95_x"] == [1.2, 1.2]
    assert rep_2["paired_comparison"]["speedup_ci95_x_raw"] == pytest.approx(
        [1.20004, 1.20004]
    )
    r2 = sess.record_external_bench("raw_ci_2", rep_2)
    assert r2["record"]["status"] == "PROMOTED_NEW_BEST"
    assert sess.state["best_candidate"]["id"] == "raw_ci_2"


# ---------------------------------------------------------------------------
# Bug 9 & Bug 11: Static forward_replay & train_memory hazard guards
# ---------------------------------------------------------------------------


def test_emitted_forward_replay_guards_torch_function_and_dispatch_modes(
    tmp_path: Path,
) -> None:
    pytest.importorskip("proofline._native.constraints")
    from proofline.source import compile_files

    project = tmp_path / "src"
    project.mkdir()
    (project / "model.py").write_text(
        "from torch import nn\n"
        "class Block(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x.relu().sin().cos().tanh()\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    report = compile_files(
        project,
        project_root=project,
        stage="optimize",
        emit_source=out,
        inputs={"x": [4, 1024]},
        profile={
            "vendor": "nvidia",
            "peak_flops": 1e12,
            "bandwidth": 50e9,
            "launch_us": 2.0,
        },
    )
    assert report["deployment"]["replay_entries"] == ["model.Block.forward"]
    emitted = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(out.glob("*.py"))
    )
    assert "_is_torch_function_mode_enabled" in emitted
    assert "_len_torch_dispatch_stack" in emitted
    assert "_current_level" in emitted

    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available() and torch.version.cuda:
        from torch.overrides import TorchFunctionMode

        mod = runpy.run_path(str(out / "model.py"))["Block"]().eval().cuda()
        x = torch.ones(4, 1024, device="cuda", dtype=torch.float32)
        # Warm up to populate the CUDA Graph cache.
        _ = mod(x)
        _ = mod(x)

        class ZeroReluMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.relu or func is torch.relu:
                    return torch.zeros_like(args[0])
                return func(*args, **(kwargs or {}))

        with ZeroReluMode():
            got = mod(x)
            expected = x.relu().sin().cos().tanh()
        torch.testing.assert_close(got, expected)


def test_emitted_train_memory_guards_swapped_batchnorm_and_torch_function_mode(
    tmp_path: Path,
) -> None:
    pytest.importorskip("proofline._native.constraints")
    from proofline.source import compile_files

    source = (
        "from torch import nn\n"
        "class Block(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(8, 8)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x).relu()\n"
        "class Stack(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.layers = nn.ModuleList(Block() for _ in range(4))\n"
        "    def forward(self, x):\n"
        "        for layer in self.layers:\n"
        "            x = layer(x)\n"
        "        return x\n"
    )
    project = tmp_path / "src"
    project.mkdir()
    (project / "stack.py").write_text(source, encoding="utf-8")
    out = tmp_path / "out"
    compile_files(
        project,
        project_root=project,
        stage="optimize",
        entry="Stack",
        backend="torch",
        training=True,
        objective="memory",
        emit_source=out,
        inputs={"x": [4, 8]},
    )
    emitted_path = out / "stack.py"
    emitted = emitted_path.read_text(encoding="utf-8")
    assert "has_replay_hazard" in emitted
    assert "_is_torch_function_mode_enabled" in emitted
    assert "_len_torch_dispatch_stack" in emitted

    try:
        import torch
        from torch import nn
        from torch.overrides import TorchFunctionMode
    except ImportError:
        return

    ns_ref = runpy.run_path(str(project / "stack.py"))
    ns_opt = runpy.run_path(str(emitted_path))
    ref = ns_ref["Stack"]()
    opt = ns_opt["Stack"]()
    opt.load_state_dict(ref.state_dict())

    # Swap BatchNorm1d into a checkpointed block: static replay must detect the
    # buffer hazard and fall back so running stats update once, not twice.
    ref.layers[0] = nn.BatchNorm1d(8)
    opt.layers[0] = nn.BatchNorm1d(8)
    opt.layers[0].load_state_dict(ref.layers[0].state_dict())

    x = torch.randn(4, 8, requires_grad=True)
    x_opt = x.detach().clone().requires_grad_(True)
    ref(x).sum().backward()
    opt(x_opt).sum().backward()

    assert int(opt.layers[0].num_batches_tracked.item()) == 1
    torch.testing.assert_close(
        opt.layers[0].running_mean, ref.layers[0].running_mean
    )
    torch.testing.assert_close(opt.layers[0].running_var, ref.layers[0].running_var)
    torch.testing.assert_close(x_opt.grad, x.grad)

    # Finding #2: Swapping a pure-Python stateful layer (no buffers, no inplace)
    # into a checkpointed span must fail class verification and match exact grads.
    class CounterLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def forward(self, inp: Any) -> Any:
            self.n += 1
            return torch.sin(inp * self.n)

    ref_cnt = ns_ref["Stack"]()
    opt_cnt = ns_opt["Stack"]()
    opt_cnt.load_state_dict(ref_cnt.state_dict())
    ref_cnt.layers[0] = CounterLayer()
    opt_cnt.layers[0] = CounterLayer()
    xc = torch.ones(4, 8, requires_grad=True)
    xc_opt = xc.detach().clone().requires_grad_(True)
    ref_cnt(xc).sum().backward()
    opt_cnt(xc_opt).sum().backward()
    assert ref_cnt.layers[0].n == 1 and opt_cnt.layers[0].n == 1
    torch.testing.assert_close(xc_opt.grad, xc.grad)

    # Also verify TorchFunctionMode disables checkpoint replay.
    calls: list[str] = []

    class RecordingMode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.relu or func is torch.Tensor.relu:
                calls.append("relu")
            return func(*args, **(kwargs or {}))

    ref_clean = ns_ref["Stack"]()
    opt_clean = ns_opt["Stack"]()
    opt_clean.load_state_dict(ref_clean.state_dict())
    x2 = torch.randn(4, 8, requires_grad=True)
    with RecordingMode():
        opt_clean(x2).sum().backward()
    # Direct execution runs 4 ReLUs once (checkpoint replay would run them twice).
    assert len(calls) == 4


# ---------------------------------------------------------------------------
# Bug 10 & Bug 12: _replay.py training validation & 4-segment tag coalescing
# ---------------------------------------------------------------------------


def test_replay_variant_counts_coalesces_3_and_4_segment_tags() -> None:
    pytest.importorskip("torch")
    from proofline.export import _replay

    stats = {
        "mod": {
            "site_a": {
                "counts": {
                    "triton:admit:4x1": 1,
                    "triton:hot:4x1": 3,
                    "triton:autograd:admit:4x1": 2,
                    "triton:autograd:hot:4x1": 5,
                    "triton_interpreter:autograd:admit:8x1": 1,
                    "triton_interpreter:autograd:hot:8x1": 4,
                    "reference:guard": 9,
                }
            }
        }
    }
    counts = _replay._variant_counts(stats)
    assert counts == {
        ("mod", "site_a", "triton:4x1"): 4,
        ("mod", "site_a", "triton:autograd:4x1"): 7,
        ("mod", "site_a", "triton_interpreter:autograd:8x1"): 5,
    }


def test_replay_excludes_forward_only_next_outputs_variant_from_validated(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from proofline.export import _replay

    ref_file = tmp_path / "ref_mod.py"
    ref_file.write_text(
        "import torch\n"
        "from torch import nn\n"
        "class Net(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.w = nn.Parameter(torch.tensor([2.0]))\n"
        "    def forward(self, x):\n"
        "        return x * self.w\n",
        encoding="utf-8",
    )

    # Candidate switches to a broken-backward variant ONLY on the second forward
    # call (`next_outputs` inside `_trial`, which has no backward pass), and
    # uses it again during timed rounds.
    cand_file = tmp_path / "cand_mod.py"
    cand_file.write_text(
        "import torch\n"
        "from torch import nn\n"
        "_CALLS = 0\n"
        "_COUNTS = {}\n"
        "def proofline_dispatch_stats():\n"
        "    return {'site0': {'counts': dict(_COUNTS)}}\n"
        "class _BadBwd(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def forward(ctx, x, w):\n"
        "        ctx.save_for_backward(x, w)\n"
        "        return x * w\n"
        "    @staticmethod\n"
        "    def backward(ctx, grad):\n"
        "        x, w = ctx.saved_tensors\n"
        "        return grad * w * 3.0, (grad * x).sum().unsqueeze(0)\n"
        "class Net(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.w = nn.Parameter(torch.tensor([2.0]))\n"
        "    def forward(self, x):\n"
        "        global _CALLS\n"
        "        _CALLS += 1\n"
        "        if _CALLS == 1:\n"
        "            _COUNTS['triton:autograd:admit:good'] = _COUNTS.get('triton:autograd:admit:good', 0) + 1\n"
        "            return x * self.w\n"
        "        _COUNTS['triton:autograd:admit:bad_bwd'] = _COUNTS.get('triton:autograd:admit:bad_bwd', 0) + 1\n"
        "        return _BadBwd.apply(x, self.w)\n",
        encoding="utf-8",
    )

    (tmp_path / "optimization.json").write_text("{}", encoding="utf-8")
    config: dict[str, Any] = {
        "source": str(ref_file.name),
        "symbol": "Net",
        "mode": "training",
        "dtype": "fp32",
        "atol": 1e-5,
        "rtol": 1e-5,
        "inputs": [{"name": None, "shape": [4], "dtype": "fp32", "requires_grad": True}],
    }
    args = argparse.Namespace(
        original=ref_file,
        candidate=cand_file,
        checkpoint=None,
        inputs=None,
        input_grad=True,
        factory=None,
        constructor=None,
        device=torch.device("cpu"),
        seed=7,
        atol=None,
        rtol=None,
        warmup=0,
        rounds=1,
        compiled_baseline=False,
    )

    # Without benchmark: initial `_trial` validates ONLY `good`, NOT `bad_bwd`
    # (which was only touched during forward-only `next_outputs`).
    report_no_bench = _replay._replay(config, tmp_path, args, benchmark=False)
    validated = report_no_bench["validated_variants"]
    assert any(v.endswith("triton:autograd:good") for v in validated)
    assert not any("bad_bwd" in v for v in validated)

    # With benchmark: when `bad_bwd` later runs during timed training rounds,
    # `_measure` recognizes it as unvalidated and catches the broken backward!
    with pytest.raises(AssertionError, match="input_grads|parameter_grads"):
        _replay._replay(config, tmp_path, args, benchmark=True)
