"""Inspect a correlated launch family using the same generator as ranking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline import ConstraintIR, compile_constraints, solve_gemm_schedule, use_config
from proofline.cli import main
from proofline.commands.mcp.schedule import invoke

Report = dict[str, Any]


def _target(kib: int) -> ConstraintIR:
    return compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"smem_per_sm_kb": kib}}}}
    )


def test_physical_shape_and_query_bounds_are_separate() -> None:
    narrow: ConstraintIR = _target(8)
    wide: ConstraintIR = _target(32)

    def explain(target: ConstraintIR, k: int, cap: int = 255) -> Report:
        return solve_gemm_schedule(
            64,
            128,
            k,
            device=target,
            dtype="bf16",
            backend="triton",
            inspect=(16, 16, 16, 1),
            max_regs_per_thread=cap,
        )["domain"]

    small: Report = explain(narrow, 1024)
    window: Report = small["slice"]
    assert all(choice == "derive" for choice in small["axes"].values())
    assert small["physical"]["shared_bytes_per_cta"] == 7 * 1024
    assert window["status"] == "feasible"
    assert window["stages"] == list(range(1, window["storage_stages"] + 1))
    assert window["storage_stages"] == 7 * 1024 // window["stage_bytes"]
    assert window["storage_stages"] > 4
    assert explain(wide, 1024)["slice"]["storage_stages"] > window["storage_stages"]
    short: Report = explain(narrow, 17)["slice"]
    assert short["storage_stages"] == window["storage_stages"]
    assert short["stages"] == [1, 2]
    capped: Report = explain(narrow, 1024, 8)["slice"]
    assert capped["physical_register_limit"] == window["physical_register_limit"]
    assert capped["register_limit"] < capped["registers"]
    assert capped["stages"] == []
    with use_config(
        {"catalogs": {"schedules": {"gemm": {"async_stages": [1, 3], "split_k": []}}}}
    ):
        restricted: Report = explain(narrow, 1024)
        assert restricted["slice"]["stages"] == [1, 3]
        assert restricted["axes"]["warps"] == "derive"
        assert restricted["axes"]["split_k"] == ()
        assert restricted["max_split_k"] <= 1
    window["stages"].clear()
    small["grain"].clear()
    assert explain(narrow, 1024)["slice"]["stages"]
    assert explain(narrow, 1024)["grain"] == [16, 16, 16]


def test_slice_is_a_view_not_a_restriction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target: ConstraintIR = _target(24)
    file: Path = tmp_path / "env.json"
    file.write_text(json.dumps(target.to_dict()), encoding="utf-8")
    base: Report = solve_gemm_schedule(64, 128, 512, device=target, backend="triton")
    args: list[str] = [
        "schedule",
        "gemm",
        "--m",
        "64",
        "--n",
        "128",
        "--k",
        "512",
        "--backend",
        "triton",
        "--constraints",
        str(file),
        "--inspect",
        "16",
        "128",
        "16",
        "2",
        "--inspect-split-k",
        "3",
    ]
    main([*args, "--json", "--z3"])
    result: Report = json.loads(capsys.readouterr().out)
    assert result["z3_certificate"]["n_domain_candidates"] >= result["n_feasible"]
    assert result["best_schedule"] == base["best_schedule"]
    assert result["n_feasible"] == base["n_feasible"]
    window: Report = result["domain"]["slice"]
    assert window["schedule_kind"] == "split_k_two_stage"
    assert window["status"] == "feasible"
    assert window["workspace_bytes"] == 3 * 64 * 128 * 4
    assert window["useful_stages"] <= 11
    main(args)
    text: str = capsys.readouterr().out
    assert "16x128x16" in text and "admitted=" in text
    assert "usable shared memory" in text


def test_mcp_and_python_explain_inadmissible_probe_without_losing_winner() -> None:
    args: Report = {
        "m": 64,
        "n": 128,
        "k": 512,
        "backend": "triton",
        "inspect": [16, 16, 16, 4],
    }
    direct: Report = solve_gemm_schedule(**args, device="h100")
    assert direct["best_schedule"] and direct["domain"]["slice"]["stages"] == []
    remote: Report = invoke({"family": "gemm", "gpu": "h100", **args})
    assert remote["domain"] == direct["domain"]


def test_model_prices_and_triton_pointer_width_are_independent() -> None:
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"formats": {"fp32": {"storage_bytes": 1}}}}
    )
    model: Report = solve_gemm_schedule(32, 64, 256, dtype="fp32", device=target)[
        "domain"
    ]
    emitted: Report = solve_gemm_schedule(
        32, 64, 256, dtype="fp32", device=target, backend="triton"
    )["domain"]
    assert model["operand_bytes"] == emitted["traffic_operand_bytes"] == 1
    assert emitted["operand_bytes"] == 4


def test_split_wave_limit_is_a_query_not_a_device_fact() -> None:
    target: ConstraintIR = _target(16)

    def inspect() -> Report:
        return solve_gemm_schedule(
            512, 512, 128, device=target, inspect=(16, 16, 16, 1), inspect_split_k=2
        )

    all_waves: Report = inspect()
    assert all_waves["domain"]["query"]["max_split_waves"] == 0
    assert all_waves["domain"]["slice"]["stages"]
    assert 0 < all_waves["domain"]["priced"] <= all_waves["n_feasible"]
    with use_config({"catalogs": {"schedules": {"gemm": {"max_split_waves": 1}}}}):
        limited: Report = inspect()
    assert limited["constraint_revision"] == all_waves["constraint_revision"]
    assert limited["domain"]["query"]["max_split_waves"] == 1
    assert limited["domain"]["slice"]["stages"] == []
    assert limited["n_feasible"] < all_waves["n_feasible"]


def test_model_instruction_advisory_differs_from_triton_eligibility() -> None:
    study: Report = solve_gemm_schedule(64, 128, 512, device="t4", dtype="bf16")
    emitted: Report = solve_gemm_schedule(
        64, 128, 512, device="t4", dtype="bf16", backend="triton"
    )
    assert study["n_feasible"] > 0
    assert study["domain"]["instruction_status"] == "unsupported"
    assert study["domain"]["triton_unavailable_reason"]
    assert study["triton_autotune_configs"] == []
    assert emitted["best_schedule"] is None
    assert emitted["domain"]["slice"]["status"] == "instruction"
    assert (
        emitted["domain"]["triton_unavailable_reason"]
        == study["domain"]["triton_unavailable_reason"]
    )
    scalar: Report = solve_gemm_schedule(16, 16, 512, device="h100", dtype="fp32")
    assert "wgmma" not in scalar["pipeline_isa_note"]
    assert scalar["best_schedule"]["schedule_kind"] in scalar["pipeline_isa_note"]
