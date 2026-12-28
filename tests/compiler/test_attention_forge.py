"""Replay attention allocations through the actual dense Triton starter."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline import ConstraintIR, compile_constraints, synthesize_kernel_scaffold
from proofline.compiler.forge.attention import (
    _attention_resources,
    plan_attention_tiles,
)
from proofline.scheduling.attention import solve_attention_schedule


def test_forge_accounts_for_padded_head_storage_separately_from_traffic() -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "architectures": {"sm90": {"max_smem_per_cta_kb": 12}},
                "formats": {"bf16": {"storage_bytes": 1.0}},
            }
        },
    )
    model: dict[str, Any] = solve_attention_schedule(
        device=target, head_dim=96, dtype="bf16"
    )
    assert model["best_schedule"]
    starter: dict[str, Any] = synthesize_kernel_scaffold(
        "attention", target, head_dim=96, dtype="bf16"
    )
    assert starter["status"] == "unplaced"
    assert starter["problem"]["head_dim"] == 96
    assert starter["domain"]["padded_head_dim"] == 128
    assert starter["domain"]["operand_bytes"] == 2
    assert starter["domain"]["shared_bytes_per_cta"] == 12288
    assert starter["domain"]["minimum_unpadded_shared_bytes"] == 13056
    assert "13056 B" in starter["reason"]
    edited: dict[str, Any] = synthesize_kernel_scaffold(
        "attention", target, head_dim=96, dtype="bf16", config_overrides={"Br": 16}
    )
    assert edited["status"] == "override" and edited["estimate_scope"] is None
    assert "BR=16" in edited["code"]


def test_triton_teams_have_distinct_fragments_in_both_dots() -> None:
    report: dict[str, Any] = synthesize_kernel_scaffold(
        "attention", "h100", num_q_heads=8, num_kv_heads=1, kv_len=8193, head_dim=96
    )
    assert report["domain"]["backend"] == "triton"
    for window in report["domain"]["windows"]:
        fragments: int = (window["Br"] // 16) * (min(window["Bc"], 128) // 8)
        assert max(window["warps"]) <= fragments


def test_forge_uses_the_pinned_execution_isa() -> None:
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"supports_bf16": False}}}}
    )
    report: dict[str, Any] = synthesize_kernel_scaffold(
        "attention", target, dtype="bf16"
    )
    assert report["status"] == "unplaced" and report["code"] is None
    assert "BF16" in report["reason"]
    assert report["domain"]["windows"] == []


def test_tuning_override_checks_its_own_shard_and_staging_budget() -> None:
    def attempt(stages: int) -> dict[str, Any]:
        return synthesize_kernel_scaffold(
            "attention",
            "h100",
            num_q_heads=8,
            num_kv_heads=1,
            kv_len=63,
            head_dim=64,
            config_overrides={
                "Br": 16,
                "Bc": 16,
                "num_warps": 2,
                "num_stages": stages,
                "split_kv": 3,
            },
        )

    active: dict[str, Any] = attempt(2)
    assert active["override_in_domain"]
    assert active["override_resources"] == {
        "shared_bytes": 2816 + 2 * 4096,
        "registers": 50,
        "workspace_bytes": 8 * 3 * (64 + 1) * 4,
    }
    # Four panels split three ways have no three-panel shard. A manual
    # edit is still available, labelled separately from the solver's price.
    edited: dict[str, Any] = attempt(3)
    assert not edited["override_in_domain"]
    assert edited["status"] == "override" and "num_stages=3" in edited["code"]


def test_emitter_carries_the_register_cap_to_both_split_stages() -> None:
    report: dict[str, Any] = synthesize_kernel_scaffold(
        "attention",
        "a10g",
        num_q_heads=8,
        num_kv_heads=1,
        kv_len=32769,
        head_dim=64,
        dtype="fp16",
        causal=False,
        max_regs_per_thread=64,
    )
    assert report["schedule_summary"]["split_kv"] > 1
    assert report["maxnreg"] == 64
    assert report["code"].count("maxnreg=64") == 2


def test_forge_workspace_ceiling_tracks_the_edited_causal_tile() -> None:
    target: ConstraintIR = compile_constraints("h100")
    shape: dict[str, int] = {
        "batch": 1,
        "num_q_heads": 1,
        "num_kv_heads": 1,
        "q_len": 17,
        "kv_len": 17,
        "head_dim": 16,
    }
    edit: dict[str, int] = {
        "Br": 16,
        "Bc": 16,
        "num_warps": 2,
        "num_stages": 1,
        "split_kv": 2,
        "gqa_packed_heads": 1,
    }
    # One full block with a single shard, then one row with two shards.
    requested: int = (16 + 2) * 4 * (16 + 1)
    for offered in (requested, requested - 1, 0):
        plan: dict[str, Any] = plan_attention_tiles(
            target, "bf16", shape, 255, "triton", top_k=1, max_workspace_bytes=offered
        )
        assert plan["domain"]["workspace_limit_bytes"] == offered
        resources: dict[str, int] | None = _attention_resources(plan, edit)
        if offered == requested:
            assert resources and resources["workspace_bytes"] == requested
        else:
            assert resources is None
            assert plan["best_schedule"]["workspace_bytes"] == 0


def test_dynamic_attention_reuses_the_admitted_workspace(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("The emitted launch uses the CUDA Triton backend")
    budget: int = 2 * 8 * 3 * (64 + 1) * 4
    report: dict[str, Any] = synthesize_kernel_scaffold(
        "attention",
        "a10g",
        batch=2,
        num_q_heads=8,
        num_kv_heads=1,
        q_len=1,
        kv_len=32769,
        head_dim=64,
        dtype="fp16",
        causal=False,
        max_workspace_bytes=budget,
    )
    assert report["schedule_summary"]["split_kv"] == 3
    assert report["schedule_summary"]["workspace_bytes"] == budget
    path: Path = tmp_path / "dynamic_decode.py"
    path.write_text(report["code"], encoding="utf-8")
    program: dict[str, Any] = runpy.run_path(str(path))
    launch: Any = program["launch_proofline_flash_attn"]
    kernel: Any = program["proofline_flash_attn_kernel"]
    owners: list[tuple[int, int]] = []
    buffers: list[tuple[Any, Any]] = []

    class ObservedKernel:
        def __getitem__(self, grid: tuple[int]) -> Any:
            def invoke(*args: Any, **kwargs: Any) -> Any:
                owners.append((args[0].shape[0], kwargs["SPLITS"]))
                if kwargs["SPLITS"] > 1:
                    buffers.append((args[4], args[5]))
                return kernel[grid](*args, **kwargs)

            return invoke

    launch.__globals__["proofline_flash_attn_kernel"] = ObservedKernel()
    generator: Any = torch.Generator(device="cuda").manual_seed(727)
    for batch, queries, expected in (
        (2, 1, [(2, 3)]),
        (5, 1, [(2, 3), (2, 3), (1, 3)]),
        (2, 3, [(2, 1)]),
    ):
        owners.clear()
        buffers.clear()
        q: Any = torch.randn(
            (batch, queries, 8, 64),
            device="cuda",
            dtype=torch.float16,
            generator=generator,
        ).transpose(1, 2)
        k: Any = torch.randn(
            (batch, 1, 32769, 64),
            device="cuda",
            dtype=torch.float16,
            generator=generator,
        )
        v: Any = torch.randn(
            k.shape, device="cuda", dtype=torch.float16, generator=generator
        )
        actual: Any = launch(q, k, v)
        reference: Any = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), enable_gqa=True
        )
        torch.testing.assert_close(actual.float(), reference, rtol=0.003, atol=0.003)
        assert owners == expected
        if queries == 1:
            output, lse = buffers[0]
            assert output.nbytes + lse.nbytes == budget
            assert all(p is output and n is lse for p, n in buffers)
        else:
            assert buffers == []


@pytest.mark.parametrize(
    ("q_len", "kv_len", "heads", "kv_heads", "width", "causal", "overrides"),
    [
        (3, 255, 24, 2, 96, True, None),  # non-divisible packed heads, padded D
        (1, 32769, 8, 1, 64, False, None),  # a nonbinary KV split chosen by the solver
        (1025, 2049, 8, 1, 64, True, None),  # odd number of paired causal blocks
        (323, 257, 2, 1, 64, True, {"Br": 16, "Bc": 32, "num_warps": 2, "split_kv": 3}),
        (
            323,
            257,
            2,
            1,
            64,
            True,
            {"Br": 64, "Bc": 16, "num_warps": 4, "split_kv": 5, "fast_math_sfu": True},
        ),
    ],
)
def test_emitted_attention_on_strided_inputs(
    tmp_path: Path,
    q_len: int,
    kv_len: int,
    heads: int,
    kv_heads: int,
    width: int,
    causal: bool,
    overrides: dict[str, Any] | None,
) -> None:
    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("The emitted launch uses the CUDA Triton backend")
    report: dict[str, Any] = synthesize_kernel_scaffold(
        "attention",
        "a10g",
        batch=1,
        num_q_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=width,
        q_len=q_len,
        kv_len=kv_len,
        dtype="fp16",
        causal=causal,
        max_regs_per_thread=64 if q_len == 1 else None,
        config_overrides=overrides,
    )
    best: dict[str, Any] = report["schedule_summary"]
    if q_len == 3:
        assert best["gqa_packed_heads"] == 5
    if q_len == 1:
        assert best["split_kv"] == 7
        assert report["launch_plan"]["num_kernels_in_chain"] == 2
    if q_len == 1025:
        assert best["schedule_order"] == "persistent_zigzag_causal"
    path: Path = tmp_path / "flash.py"
    path.write_text(report["code"], encoding="utf-8")
    program: dict[str, Any] = runpy.run_path(str(path))
    generator: Any = torch.Generator(device="cuda").manual_seed(715012)

    def tensor(*shape: int) -> Any:
        return torch.randn(
            *shape, generator=generator, device="cuda", dtype=torch.float16
        )

    q: Any = tensor(1, q_len, heads, width).transpose(1, 2)
    k: Any = tensor(1, kv_heads, kv_len, width)
    v: Any = tensor(1, kv_len, kv_heads, width).transpose(1, 2)
    mask: Any = None
    if causal:
        mask = torch.ones((q_len, kv_len), dtype=torch.bool, device="cuda").tril(
            kv_len - q_len
        )
    expected: Any = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), enable_gqa=True, attn_mask=mask
    )
    actual: Any = program["launch_proofline_flash_attn"](q, k, v)
    torch.testing.assert_close(actual.float(), expected, rtol=0.003, atol=0.003)
    if q_len == 1:
        for name in ("proofline_flash_attn_kernel", "proofline_flash_attn_merge"):
            compiled = program[name].device_caches[torch.cuda.current_device()][0]
            assert compiled and all(image.n_regs <= 64 for image in compiled.values())
    if best["split_kv"] > 1:
        # A query block contributes one partial per active shard, including
        # a final short row block; completely masked blocks use no workspace.
        br, bc, splits = best["Br"], best["Bc"], best["split_kv"]
        rows: int = 0
        for start in range(0, q_len, br):
            end: int = min(start + br, q_len)
            keys: int = max(0, end + kv_len - q_len) if causal else kv_len
            rows += (end - start) * min(splits, (keys + bc - 1) // bc)
        assert program["_workspace_rows"](q_len, kv_len, br, bc, splits, causal) == rows


@pytest.mark.parametrize("queries,keys", [(3, 97), (77, 41), (45, 45)])
def test_top_left_sdpa_counts_reachable_keys_and_issued_grid(
    queries: int, keys: int
) -> None:
    options: dict[str, Any] = {
        "batch": 1,
        "num_q_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 32,
        "q_len": queries,
        "kv_len": keys,
        "dtype": "fp16",
        "causal": True,
    }
    upper: dict[str, Any] = solve_attention_schedule(
        device="h100", causal_alignment="top_left", **options
    )
    suffix: dict[str, Any] = solve_attention_schedule(device="h100", **options)
    assert upper["work_summary"]["active_qk_pairs_per_head"] == sum(
        min(keys, row + 1) for row in range(queries)
    )
    assert suffix["work_summary"]["active_qk_pairs_per_head"] == sum(
        max(0, keys - queries + row + 1) for row in range(queries)
    )
    assert upper["work_summary"]["Q_compulsory_MB"] == round(
        32 * 2 * (2 * 2 * queries + 2 * min(keys, queries)) / 1e6, 4
    )
    assert upper["best_schedule"]["empty_q_zero_fill_ctas"] == 0
    assert upper["problem"]["kv_len"] == keys
    if queries <= keys:
        visible: dict[str, Any] = solve_attention_schedule(
            device="h100", **{**options, "kv_len": queries}
        )
        assert upper["top_candidates"] == visible["top_candidates"]


@pytest.mark.parametrize("splits", [1, 2])
def test_dynamic_upper_left_starter(tmp_path: Path, splits: int) -> None:
    """One generated module crosses both sides of Q == K, including split-KV."""
    import os

    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        device: str = "cpu"
    elif torch.cuda.is_available() and torch.version.cuda is not None:
        device = "cuda"
    else:
        pytest.skip("Set TRITON_INTERPRET=1 for CPU execution or use CUDA")
    report: dict[str, Any] = synthesize_kernel_scaffold(
        "attention",
        "h100",
        batch=1,
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=32,
        q_len=35,
        kv_len=97,
        causal=True,
        causal_alignment="top_left",
        dtype="fp16",
        config_overrides={
            "Br": 16,
            "Bc": 16,
            "num_warps": 1,
            "num_stages": 1,
            "split_kv": splits,
            "schedule_order": "standard",
        },
    )
    path: Path = tmp_path / "top_left.py"
    path.write_text(report["code"], encoding="utf-8")
    launch: Any = runpy.run_path(str(path))["launch_proofline_flash_attn"]
    rng: Any = torch.Generator(device=device).manual_seed(600008)
    for rows, keys in [(35, 97), (51, 33), (3, 97)]:
        q: Any = torch.randn(
            1, 2, rows, 32, dtype=torch.float16, device=device, generator=rng
        )
        k: Any = torch.randn(
            1, 1, keys, 32, dtype=torch.float16, device=device, generator=rng
        )
        v: Any = torch.randn(
            1, 1, keys, 32, dtype=torch.float16, device=device, generator=rng
        )
        expected: Any = torch.nn.functional.scaled_dot_product_attention(
            q.float(),
            k.float().expand(-1, 2, -1, -1),
            v.float().expand(-1, 2, -1, -1),
            is_causal=True,
        )
        torch.testing.assert_close(
            launch(q, k, v).float(), expected, rtol=0.003, atol=0.003
        )
