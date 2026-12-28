"""Exercise physical row ownership in the solver and generated Triton launcher."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    compile_constraints,
    synthesize_kernel_scaffold,
    use_config,
)
from proofline.scheduling.policies import RowLowering
from proofline.scheduling.reduction import (
    resolve_reduction_trial,
    solve_fused_reduction_schedule,
)


def _target(workspace_bytes: int | None = None) -> ConstraintIR:
    hardware: dict[str, Any] = {"BW": 1e12}
    if workspace_bytes is not None:
        hardware["vram_gb"] = workspace_bytes / (1 << 30)
    return compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": hardware}}}
    )


def _forge(op: str, **options: Any) -> dict[str, Any]:
    return synthesize_kernel_scaffold(
        "reduction",
        _target(),
        op_kind=op,
        num_rows=4,
        hidden_dim=16384,
        dtype="bf16",
        backend="triton",
        max_regs_per_thread=67,
        **options,
    )


@pytest.mark.parametrize(
    ("op", "words"),
    [
        ("rmsnorm", 1),
        ("layernorm", 2),
        ("softmax", 2),
        ("cross_entropy", 3),
        ("rmsnorm_residual_rope", 1),
    ],
)
def test_selected_partition_governs_both_launches(op: str, words: int) -> None:
    report: dict[str, Any] = _forge(op)
    row: dict[str, Any] = report["schedule_summary"]
    split: int = row["split_row"]
    assert split > 1 and report["domain"]["lowering"] == "triton"
    assert row["workspace_bytes"] == 4 * split * words * 4
    assert row["partial_words"] == words
    assert row["merge_cta_count"] == (4 if op == "cross_entropy" else 4 * split)
    assert row["chunk_hidden_dim"] * (split - 1) + row["tail_hidden_dim"] == 16384
    assert row["chunk_hidden_dim"] % row["split_alignment"] == 0
    assert row["register_grant"] == report["maxnreg"] == 64
    assert report["code"].count("maxnreg=64") == 2
    assert report["code"].count(f"SPLITS={split},") == 2
    assert report["launch_plan"]["num_kernels_in_chain"] == 2
    if op == "rmsnorm":
        assert (split, row["chunk_hidden_dim"], row["iteration_elements"]) == (
            10,
            1640,
            128,
        )


def test_workspace_bounds_generated_cuts_and_explains_forced_failures() -> None:
    def solve(limit: int, mode: RowLowering) -> dict[str, Any]:
        return solve_fused_reduction_schedule(
            device=_target(limit),
            op_kind="rmsnorm",
            num_rows=4,
            hidden_dim=16384,
            dtype="bf16",
            lowering=mode,
        )

    cases: tuple[tuple[RowLowering, int], ...] = (("any", 16), ("triton", 4))
    for mode, record_bytes in cases:
        ceiling: int = 4 * record_bytes * 10
        enough: dict[str, Any] = solve(ceiling, mode)
        smaller: dict[str, Any] = solve(ceiling - 1, mode)
        assert enough["domain"]["splits"][-1] == 10
        assert enough["best_schedule"]["workspace_bytes"] == ceiling
        assert smaller["domain"]["splits"][-1] == 9
        assert smaller["n_feasible"] < enough["n_feasible"]
        assert solve(1, mode)["domain"]["splits"] == [1]
        with use_config(
            {"catalogs": {"nongemm": {"reduction": {"splits": [10], "threads": [64]}}}}
        ):
            forced: dict[str, Any] = solve(ceiling - 1, mode)
            assert forced["best_schedule"] is None
            assert forced["rejection_histogram"] == {"workspace_cap_exceeded": 4}


def test_query_workspace_selects_partial_count_before_top_one() -> None:
    target: ConstraintIR = _target()
    query: dict[str, Any] = {
        "device": target,
        "op_kind": "rmsnorm",
        "num_rows": 4,
        "hidden_dim": 16384,
        "dtype": "bf16",
        "max_regs_per_thread": 67,
    }
    for limit, split in ((None, 10), (64, 4), (0, 1), (64, 4)):
        study: dict[str, Any] = solve_fused_reduction_schedule(
            **query, lowering="triton", top_k=1, max_workspace_bytes=limit
        )
        assert study["constraint_revision"] == target.revision()
        assert (
            study["domain"]["workspace_capacity_bytes"]
            == target.profile.usable_vram_bytes()
        )
        assert study["domain"]["max_workspace_bytes"] == limit
        assert study["best_schedule"]["split_row"] == split
        if limit is not None:
            assert study["domain"]["workspace_limit_bytes"] == limit
            assert study["best_schedule"]["workspace_bytes"] == limit
            assert study["domain"]["workspace_split_limit"] == limit // 16
    edit: dict[str, int] = {"num_warps": 2, "split_row": 4}
    assert (
        resolve_reduction_trial(**query, coordinates=edit, max_workspace_bytes=63)
        is None
    )
    report: dict[str, Any] = _forge(
        "rmsnorm", max_workspace_bytes=64, config_overrides=edit
    )
    assert report["override_in_domain"]
    assert report["schedule_summary"]["workspace_limit_bytes"] == 64
    assert "batch = min(rows, 4)" in report["code"]


def test_trial_rebinds_unlisted_vector_and_single_owner() -> None:
    target: ConstraintIR = _target()
    query: dict[str, Any] = {
        "device": target,
        "op_kind": "rmsnorm",
        "dtype": "bf16",
        "num_rows": 4,
        "hidden_dim": 16384,
        "max_regs_per_thread": 67,
    }
    trial: dict[str, int] = {
        "num_warps": 2,
        "split_row": 10,
        "iteration_elements": 64,
        "vector_elems": 1,
    }
    selected: dict[str, Any] | None = resolve_reduction_trial(
        **query, coordinates=trial
    )
    assert selected is not None and selected["chunk_hidden_dim"] == 1639
    assert (
        resolve_reduction_trial(
            **query, coordinates={**trial, "chunk_hidden_dim": 1640}
        )
        is None
    )
    edited: dict[str, Any] = _forge("rmsnorm", config_overrides=trial)
    assert edited["override_in_domain"] and edited["schedule_summary"] == selected
    assert edited["override_resources"] == {
        "registers": 36,
        "shared_bytes": 8,
        "workspace_bytes": 160,
    }
    loop: dict[str, Any] = _forge("rmsnorm", config_overrides={"split_row": 1})
    assert (
        loop["override_in_domain"] and loop["launch_plan"]["num_kernels_in_chain"] == 1
    )
    assert loop["schedule_summary"]["workspace_bytes"] == 0
    assert "proofline_reduction_merge_kernel" not in loop["code"]
    standalone: dict[str, Any] = solve_fused_reduction_schedule(
        **query, lowering="streaming"
    )
    for field in (
        "num_warps",
        "iteration_elements",
        "est_regs_per_thread",
        "shared_bytes",
        "estimated_seconds",
    ):
        assert standalone["best_schedule"][field] == loop["schedule_summary"][field]


@pytest.mark.parametrize(
    "op", ["rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope"]
)
@pytest.mark.parametrize("split", [1, 65])
def test_row_ownership_on_live_strided_inputs(
    tmp_path: Path, op: str, split: int
) -> None:
    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if (
        not torch.cuda.is_available()
        or torch.version.cuda is None
        or not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("This replay needs BF16 CUDA support")

    # 65 partial records need three one-warp merge iterations. The live
    # height also forces two batches under the exact four-row VRAM cap.
    words: int = {"layernorm": 2, "softmax": 2, "cross_entropy": 3}.get(op, 1)
    target: ConstraintIR = _target(4 * split * words * 4)
    with use_config(
        {"catalogs": {"nongemm": {"reduction": {"splits": [split], "threads": [32]}}}}
    ):
        report: dict[str, Any] = synthesize_kernel_scaffold(
            "reduction",
            target,
            dtype="bf16",
            op_kind=op,
            backend="triton",
            num_rows=4,
            hidden_dim=16384,
            max_regs_per_thread=67,
            include_launch_wrapper=False,
        )
    choice: dict[str, Any] = report["schedule_summary"]
    assert choice["split_row"] == split and choice["num_warps"] == 1
    path: Path = tmp_path / "row.py"
    path.write_text(report["code"], encoding="utf-8")
    program: dict[str, Any] = runpy.run_path(str(path))
    launch: Any = program["launch_proofline_reduction"]
    generator: Any = torch.Generator(device="cuda").manual_seed(20261227)
    for width in (2, 490 if op == "rmsnorm_residual_rope" else 491, 16384):
        rows: int = 7

        def tensor(*shape: int) -> Any:
            return torch.randn(
                *shape, generator=generator, device="cuda", dtype=torch.bfloat16
            )

        x: Any = tensor(rows, 2 * width + 3)[:, 1 : 2 * width + 1 : 2]
        w: Any = tensor(width)
        y: Any
        expected: Any
        if op == "layernorm":
            b: Any = tensor(width)
            y = launch(x, w, b)
            expected = torch.nn.functional.layer_norm(
                x.float(), (width,), w.float(), b.float()
            )
        elif op == "rmsnorm":
            y = launch(x, w)
            expected = torch.nn.functional.rms_norm(
                x.float(), (width,), w.float(), eps=1e-6
            )
        elif op == "rmsnorm_residual_rope":
            residual: Any = tensor(rows, width)
            cos: Any = tensor(rows, width // 2)
            sin: Any = tensor(rows, width // 2)
            y, u = launch(x, residual, w, cos, sin)
            added: Any = x.float() + residual.float()
            torch.testing.assert_close(u, added.to(u.dtype), atol=0, rtol=0)
            z: Any = (
                u.float()
                * torch.rsqrt(added.square().mean(-1, keepdim=True) + 1e-6)
                * w.float()
            )
            left: Any = z[:, 0::2]
            right: Any = z[:, 1::2]
            expected = torch.stack(
                (left * cos - right * sin, left * sin + right * cos), dim=-1
            ).flatten(1)
        else:
            # A leading all-masked tile must not poison later finite tiles.
            x[:, : width // 3] = -torch.inf
            if op == "softmax":
                y = launch(x)
                expected = torch.softmax(x.float(), -1)
            else:
                # The last logit can appear in the masked lanes of earlier
                # shards. Only the owner of the valid column contributes.
                labels: Any = torch.full(
                    (rows,), width - 1, device=x.device, dtype=torch.long
                )
                y = launch(x, labels)
                expected = torch.nn.functional.cross_entropy(
                    x.float(), labels, reduction="none"
                )
        torch.testing.assert_close(y, expected.to(y.dtype), rtol=0.01, atol=5e-5)
