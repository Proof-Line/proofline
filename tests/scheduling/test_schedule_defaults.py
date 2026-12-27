"""One scheduling request interpreted through Python, CLI and MCP."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from proofline import (
    prove_schedule_z3,
    solve_attention_schedule,
    solve_fused_reduction_schedule,
    solve_gemm_schedule,
    solve_moe_grouped_gemm_schedule,
    use_config,
)
from proofline.cli import main
from proofline.commands.mcp.schedule import invoke

Report = dict[str, Any]


@pytest.mark.parametrize(
    ("family", "setting", "value", "solver"),
    [
        ("attention", "backend", "triton", solve_attention_schedule),
        ("moe", "backend", "triton", solve_moe_grouped_gemm_schedule),
        ("reduction", "lowering", "streaming", solve_fused_reduction_schedule),
        ("reduction", "lowering", "triton", solve_fused_reduction_schedule),
        ("gemm", "backend", "cuda", solve_gemm_schedule),
    ],
)
def test_query_selects_the_same_physical_family(
    family: str,
    setting: str,
    value: str,
    solver: Callable[..., Report],
    capsys: pytest.CaptureFixture[str],
) -> None:
    options: Report = {setting: value, "top_k": 1}
    with use_config({"catalogs": {"formats": {"bf16": {"storage_bytes": 1}}}}):
        main(["schedule", family, "--gpu", "h100", f"--{setting}", value, "--top-k", "1", "--json"])
        cli: Report = json.loads(capsys.readouterr().out)
        rpc: Report = invoke({"family": family, "gpu": "h100", **options})
        direct: Report = solver(device="h100", **options)
    assert cli["n_feasible"] > 0
    assert cli["domain"][setting] == value
    assert cli == json.loads(json.dumps(direct)) == json.loads(json.dumps(rpc))
    with use_config({"catalogs": {"formats": {"bf16": {"storage_bytes": 1}}}}):
        main(["schedule", family, "--gpu", "h100", f"--{setting}", value, "--top-k", "1"])
        text: str = capsys.readouterr().out
    assert f"feasible={cli['n_feasible']}/{cli['n_candidates_evaluated']}" in text
    assert "CTA budget:" in text and "warps=" in text


def test_scoped_schedule_requests(capsys: pytest.CaptureFixture[str]) -> None:
    config: Report = {
        "defaults": {
            "analysis": {"gpu": "v100", "dtype": "bf16"},
            "schedule": {
                "gpu": "h100",
                "dtype": "fp16",
                "top_k": 1,
                "max_regs": 156,
                "batch": 2,
                "causal": False,
                "gated_mlp": False,
                "heads": 8,
                "kv_heads": 2,
                "q_len": 2,
                "kv_len": 48,
                "head_dim": 80,
                "v_head_dim": 32,
                "mla_rank": 64,
                "mla_rope_dim": 32,
                "paged_kv_block": 8,
                "weight_dtype": "int8",
                "kv_dtype": "fp8",
                "ffn": 128,
                "hidden": 128,
                "op": "softmax",
                "rows": 8,
                "m": 36,
                "n": 256,
                "k": 64,
                "experts": 4,
                "tokens": 4,
                "top_k_experts": 2,
                "skew": 1.5,
                "gemm_policy": "pair",
            },
        },
        "catalogs": {
            "schedules": {
                "pair": {
                    "extends": "gemm",
                    "tiles": [[16, 32], [32, 32]],
                    "modes": ["data_parallel"],
                    "warps": [4],
                    "async_stages": [1],
                    "block_k": [16],
                }
            }
        },
    }
    solves: dict[str, Callable[[], Report]] = {
        "gemm": solve_gemm_schedule,
        "attention": solve_attention_schedule,
        "moe": solve_moe_grouped_gemm_schedule,
        "reduction": solve_fused_reduction_schedule,
    }
    reports: dict[str, Report] = {}
    with use_config(config):
        for family, solve in solves.items():
            direct: Report = solve()
            reports[family] = direct
            main(["schedule", family, "--json"])
            cli: Report = json.loads(capsys.readouterr().out)
            mcp: Report = invoke({"family": family})
            assert cli == json.loads(json.dumps(direct)) == json.loads(json.dumps(mcp))
            assert direct["device"] == "H100"
            assert direct["problem"]["dtype"] == "fp16"
            assert len(direct["top_candidates"]) == 1
        assert reports["gemm"]["n_candidates_evaluated"] == 2
        assert reports["gemm"]["problem"] == {
            "batch": 2,
            "M": 36,
            "N": 256,
            "K": 64,
            "dtype": "fp16",
        }
        assert reports["moe"]["problem"]["weight_dtype"] == "int8"
        assert reports["moe"]["problem"]["gated_mlp"] is False
        assert reports["moe"]["problem"]["skew_factor"] == 1.5
        assert reports["reduction"]["op_kind"] == "softmax"
        assert reports["attention"]["problem"]["head_dim"] == 96
        assert reports["attention"]["problem"]["mla_rope_dim"] == 32
        assert reports["attention"]["problem"]["causal"] is False
        assert reports["attention"]["problem"]["kv_dtype"] == "fp8"

        # Explicit None resets optional dimensions to the operation contract,
        # not to the named experiment's MLA or paged-KV representation.
        explicit: Report = solve_attention_schedule(
            num_kv_heads=None,
            v_head_dim=None,
            mla_kv_lora_rank=None,
            kv_dtype=None,
            paged_kv_block_size=None,
            causal=True,
            top_k=3,
            dtype="bf16",
            device="a100",
        )
        expected: Report = explicit["problem"]
        assert expected["num_kv_heads"] == 8 and expected["v_head_dim"] == 80
        assert expected["head_dim"] == 80 and expected["kv_dtype"] == "bf16"
        assert expected["causal"] is True and expected["paged_kv_block_size"] is None
        assert len(explicit["top_candidates"]) == 3
        assert (
            solve_gemm_schedule(m=64, batch=3, policy="gemm", top_k=2)["n_candidates_evaluated"] > 2
        )
        with use_config({"defaults": {"schedule": {"max_regs": 1}}}):
            assert solve_gemm_schedule()["n_feasible"] == 0
            assert prove_schedule_z3()["status"] == "EMPTY_SEARCH_SPACE"
            assert solve_gemm_schedule(max_regs_per_thread=156)["n_feasible"] == 2
        assert solve_gemm_schedule() == reports["gemm"]


def test_latency_certificate_admission_policy() -> None:
    with use_config(
        {
            "defaults": {"schedule": {"gpu": "h100", "m": 16, "n": 16, "k": 16}},
            "catalogs": {
                "schedules": {
                    "gemm": {
                        "tiles": [[16, 16]],
                        "modes": ["data_parallel"],
                        "block_k": [16],
                        "warps": [4],
                        "async_stages": [1],
                        "proof_min_occupancy_pct": 100,
                    }
                }
            },
        }
    ):
        assert solve_gemm_schedule()["best_schedule"]["occupancy_pct"] < 100
        assert prove_schedule_z3()["status"] == "UNSAT"
        assert prove_schedule_z3(min_occupancy_pct=0)["status"] == "SAT"


def test_physical_schedule_text_gives_exact_scratch_and_partial_counts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    query: list[str] = [
        "schedule",
        "reduction",
        "--op",
        "rmsnorm",
        "--gpu",
        "h100",
        "--rows",
        "4",
        "--hidden",
        "16384",
        "--dtype",
        "bf16",
        "--lowering",
        "triton",
        "--top-k",
        "1",
    ]
    with use_config({"catalogs": {"devices": {"h100": {"BW": 1e12}}}}):
        main(query)
    row: str = capsys.readouterr().out
    assert "split_row=10 iteration=128 grids=40+40 CTAs" in row
    assert "shared=8 B workspace=160 B" in row
    main([*query, "--max-regs", "28"])
    reason: str = capsys.readouterr().out
    assert "feasible=0/0" in reason and "at most 24 registers/thread" in reason
    main(
        [
            "schedule",
            "attention",
            "--gpu",
            "a10g",
            "--backend",
            "triton",
            "--heads",
            "8",
            "--kv-heads",
            "1",
            "--head-dim",
            "64",
            "--q-len",
            "1",
            "--kv-len",
            "32769",
            "--dtype",
            "fp16",
            "--no-causal",
            "--top-k",
            "1",
        ]
    )
    attention: str = capsys.readouterr().out
    assert "split_kv=7" in attention and "workspace=14560 B" in attention
