"""Exhaust the small physical domains forwards, independently of resource inversion."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from math import ceil
from typing import Any, NamedTuple

import pytest

from proofline import ConstraintIR, compile_constraints
from proofline._native import occupancy
from proofline._native.gemm_search import GemmDomain, GemmPlanner, GemmRequest
from proofline.scheduling.gemm_domain import prepare_gemm_planner
from proofline.scheduling.policies import GemmPolicy, resolve_policy

Shape = tuple[int, int, int]
_DATA = "data_parallel"
_SPLIT = "split_k_two_stage"
_STREAM = "stream_k_persistent"
_SPECIAL = "warp_specialized_persistent"


class Tile(NamedTuple):
    m: int
    n: int
    k: int
    warps: int
    stages: int
    split: int
    mode: str


def _tile(row: dict[str, Any]) -> Tile:
    return Tile(
        row["BLOCK_M"],
        row["BLOCK_N"],
        row["BLOCK_K"],
        row["num_warps"],
        row["num_stages"],
        row["split_k"],
        row["schedule_kind"],
    )


def _binary_axis(size: int, grain: int) -> list[int]:
    # Include the first masked tile covering the operand, even for one element.
    return [
        value
        for value in range(grain, max(grain, 2 * size - 1) + 1, grain)
        if value.bit_count() == 1
    ]


def test_fma_strip_residency_intervals_preserve_all_output_owners() -> None:
    # A three-warp team is legal here but not for Triton's binary mapping.
    # Use a conflicting traffic quote and a nonstandard block register pool.
    env: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"fp32": {"storage_bytes": 1}},
                "architectures": {
                    "sm90": {
                        "max_smem_per_cta_kb": 2,
                        "max_threads_per_cta": 96,
                        "max_regs_per_cta_hw": 4096,
                    }
                },
            }
        },
    )
    policy: GemmPolicy = resolve_policy("gemm", GemmPolicy)
    m, n, k = 13, 23, 67
    expected: set[Tile] = set()
    for bm, bn, bk in product(*(_binary_axis(axis, 1) for axis in (m, n, k))):
        for w in range(1, ceil(bm * bn / 32) + 1):
            registers: int = policy.base_registers + ceil(bm * bn / (w * 32))
            for depth in range(1, ceil(k / bk) + 1):
                shared: int = (bm + bn) * bk * 4 * depth
                result = occupancy.evaluate(env.limits, registers, w * 32, shared)
                if not result[14] and result[3] <= 65:
                    expected.add(Tile(bm, bn, bk, w, depth, 1, _DATA))
    planner: GemmPlanner = prepare_gemm_planner(env, "fp32", policy)
    domain: GemmDomain = planner.feasibility(m, n, k, 1, 65, 0.0, 0.0, None, "cuda")
    assert len(domain) == len(expected)
    assert {_tile(domain.candidate(i)[0]) for i in range(len(domain))} == expected
    assert {tile.warps for tile in expected} == {1, 2, 3}
    request: GemmRequest = GemmRequest(m, n, k, 1, 65, 1, True, True, True, False, "cuda")
    result_rows, _, _, _, _, info = planner.solve(request)
    assert result_rows[3] == result_rows[4] == len(expected)
    # The launch floor ties several output grids on time and occupancy.
    # The default ranking additionally prefers the better-filled wave.
    full: GemmRequest = GemmRequest(m, n, k, 1, 65, 0, True, True, True, False, "cuda")
    all_rows: list[dict[str, Any]] = planner.solve(full)[0][0]
    best: dict[str, Any] = min(
        all_rows,
        key=lambda row: (row["_raw_est_us"], -row["_raw_occ_pct"], -row["wave_efficiency"]),
    )
    assert result_rows[0][0] == best
    assert domain.witness is not None
    witness = domain.points()[domain.witness]
    assert (witness[0], witness[3]) == (best["_raw_est_us"], best["_raw_occ_pct"])
    assert 0 < info["priced"] < len(expected) and info["price_bounds"] > 0


def _forward(
    target: ConstraintIR,
    shape: Shape,
    policy: GemmPolicy,
    cap: int,
    *,
    dtype: str = "bf16",
    batch: int = 1,
    triton: bool = False,
) -> dict[Tile, tuple[float, int, float]]:
    """Try even impossible launches; never call capacity(), inspect() or a planner."""
    m, n, k = shape
    limits: occupancy.Limits = target.limits
    element: float = target.profile.storage_bytes(dtype)
    atom_m, atom_n, atom_k = target.instruction(dtype)["atom"]
    arch: dict[str, Any] = target.architecture_facts()
    sms: int = int(target.device_facts()["sms"])
    grouped: bool = (
        atom_m >= 16 and arch["has_setmaxnreg"] and (arch["has_wgmma"] or arch["has_tcgen05"])
    )
    grain: int = max(atom_k, 32 if triton and element == 1 else 16)
    barrier: int = policy.barrier_bytes if arch["has_tma"] and not triton else 0
    available: float = target.profile.usable_vram_bytes()
    expected: dict[Tile, tuple[float, int, float]] = {}
    for bm, bn, bk in product(_binary_axis(m, 16), _binary_axis(n, 16), _binary_axis(k, grain)):
        # All rows in these fixtures fit the catalog's 32-byte swizzle.
        assert bk * element % 32 == 0
        panel: int = ceil((bm + bn) * bk * element) + barrier
        steps: int = (k + bk - 1) // bk
        ctas: int = batch * ceil(m / bm) * ceil(n / bn)
        # A Stream-K worker writes a partial iff the next worker cuts the
        # same output tile. Count the cuts directly on the flat iteration axis.
        work: int = ctas * steps
        boundaries = (i * (work // sms) + min(i, work % sms) for i in range(1, min(work, sms)))
        partials: int = sum(1 for cut in boundaries if cut % steps)
        for mode, warps in product(policy.modes, range(1, limits.max_warps + 1)):
            specialized: bool = mode == _SPECIAL
            consumers: int = warps
            if specialized:
                producers: int = policy.producer_warps
                groups: int = (bm // atom_m) * (bn // min(atom_n, policy.specialize_n_cap))
                consumers -= producers
                if (
                    not grouped
                    or consumers <= 0
                    or consumers % producers
                    or consumers > groups * producers
                ):
                    continue
            elif warps.bit_count() != 1 or warps > (bm // 16) * (bn // 8):
                continue
            if mode == _STREAM and (steps < 2 or 4 * bm * bn * partials > available):
                continue
            threads: int = consumers * limits.warp_size
            width: int = bk if triton else min(policy.fragment_k, bk)
            fragment: float = (bm + bn) * width * element
            regs: int
            if arch["has_tmem"]:
                regs = policy.specialized_tmem_registers if specialized else policy.tmem_registers
            else:
                regs = policy.specialized_registers if specialized else policy.base_registers
                regs += ceil(bm * bn / threads) + ceil(fragment / (4 * threads))
            splits: range = range(2, steps + 1) if mode == _SPLIT else range(1, 2)
            for split in splits:
                if mode == _SPLIT and 4 * batch * m * n * split > available:
                    continue
                for stages in range(1, ceil(steps / split) + 1):
                    if mode == _STREAM and stages > ceil(work / sms):
                        continue
                    if specialized and stages < policy.specialize_min_stages:
                        continue
                    exchange: int = ceil(bm * bn * (4 if split > 1 else element))
                    shared: int = max(panel * stages, exchange if triton else 0)
                    result = occupancy.evaluate(limits, regs, warps * limits.warp_size, shared)
                    quantized, resident, infeasible = result[3], result[7], result[14]
                    if arch["has_tmem"]:
                        resident = min(resident, int(target.tensor_memory_bytes / (4 * bm * bn)))
                    if not infeasible and resident > 0 and quantized <= cap:
                        expected[Tile(bm, bn, bk, warps, stages, split, mode)] = (
                            shared / 1024,
                            quantized,
                            100 * resident * warps / limits.max_warps,
                        )
    return expected


def _materialize(
    target: ConstraintIR,
    shape: Shape,
    cap: int = 255,
    *,
    dtype: str = "bf16",
    batch: int = 1,
    modes: tuple[str, ...] = (_DATA, _SPLIT),
    triton: bool = False,
) -> set[Tile]:
    policy: GemmPolicy = replace(resolve_policy("gemm", GemmPolicy), modes=modes)
    expected = _forward(target, shape, policy, cap, dtype=dtype, batch=batch, triton=triton)
    planner: GemmPlanner = prepare_gemm_planner(target, dtype, policy)
    domain: GemmDomain = planner.feasibility(
        *shape, batch, cap, 0.0, 0.0, None, "triton" if triton else "model"
    )
    actual: dict[Tile, tuple[float, int, float]] = {}
    points: list[tuple[float, float, int, float]] = domain.points()
    for index, (latency, storage, registers, pct) in enumerate(points):
        desc, estimate = domain.candidate(index)
        key: Tile = _tile(desc)
        assert latency == estimate and key not in actual
        actual[key] = storage, registers, pct
    assert actual == expected
    assert len(domain) == domain.feasible == len(expected)
    assert domain.attempted == domain.feasible + sum(domain.histogram.values())
    if points:
        # A certificate minimizes latency and prefers the most occupied tie.
        assert domain.witness is not None
        assert (points[domain.witness][0], -points[domain.witness][3]) == min(
            (t, -o) for t, _, _, o in points
        )
    else:
        assert domain.witness is None
    return set(actual)


@pytest.mark.parametrize(
    ("name", "dtype", "shape", "registers"),
    [
        ("h100", "bf16", (1, 7, 9), 255),
        ("a100", "fp32", (31, 33, 65), 80),
        ("h100", "bf16", (49, 63, 101), 99),
        ("h100", "int8", (17, 47, 159), 128),
        ("a100", "int4", (17, 47, 159), 128),
    ],
)
def test_generated_domain_matches_forward_allocation(
    name: str, dtype: str, shape: Shape, registers: int
) -> None:
    target: ConstraintIR = compile_constraints(name)
    assert _materialize(target, shape, registers, dtype=dtype)


def test_one_more_byte_admits_the_fifth_stage() -> None:
    # Each 16x16x16 BF16 stage needs 1 KiB on Ampere. One more KiB
    # per block is reserved by the SM. The fifth stage exactly fills 6 KiB.
    def domain(size: int) -> set[Tile]:
        target: ConstraintIR = compile_constraints(
            "a100",
            config={"catalogs": {"devices": {"a100": {"smem_per_sm_kb": size / 1024}}}},
        )
        return _materialize(target, (16, 16, 80))

    before: set[Tile] = domain(6143)
    after: set[Tile] = domain(6144)
    assert before < after
    assert {Tile(16, 16, 16, team, 5, 1, _DATA) for team in (1, 2)} <= after - before
    assert Tile(16, 16, 16, 1, 2, 3, _SPLIT) in before
    assert Tile(16, 16, 16, 1, 3, 3, _SPLIT) not in after


def test_split_workspace_depends_on_actual_shape_and_batch() -> None:
    # Partial FP32 outputs are not padded to a full tile. Cut the budget
    # one byte below the three-way split, while keeping a two-way split.
    m, n, k, batch = 15, 13, 96, 2

    def domain(limit: int) -> set[Tile]:
        target: ConstraintIR = compile_constraints(
            "a100",
            config={"catalogs": {"devices": {"a100": {"usable_vram_gb": limit / 2**30}}}},
        )
        return _materialize(target, (m, n, k), batch=batch)

    required: int = 4 * batch * m * n * 3
    smaller: set[Tile] = domain(required - 1)
    larger: set[Tile] = domain(required)
    assert smaller < larger
    assert {t.split for t in smaller} == {1, 2}
    assert {t.split for t in larger - smaller} == {3}


def test_stream_workspace_counts_only_cuts_inside_a_tile() -> None:
    # Two masked output tiles, three workers. With BK=16, work divides
    # as [3, 3, 2]: both cuts need full 16x16 partials. With BK=32 it
    # divides as [2, 1, 1]: the first cut is exactly on a tile boundary.
    def domain(limit: int) -> set[Tile]:
        gpu: dict[str, float] = {"sm_count": 3, "usable_vram_gb": limit / 2**30}
        target: ConstraintIR = compile_constraints(
            "a100", config={"catalogs": {"devices": {"a100": gpu}}}
        )
        return _materialize(target, (15, 13, 64), batch=2, modes=(_STREAM,))

    smaller: set[Tile] = domain(2047)
    larger: set[Tile] = domain(2048)
    assert smaller < larger
    assert {t.k for t in smaller} == {32}
    assert {t.k for t in larger - smaller} == {16}


def test_slice_and_rank_are_projections_of_the_same_domain() -> None:
    target: ConstraintIR = compile_constraints("h100")
    shape: Shape = (17, 47, 97)
    policy: GemmPolicy = replace(resolve_policy("gemm", GemmPolicy), modes=(_DATA, _SPLIT))
    planner: GemmPlanner = prepare_gemm_planner(target, "bf16", policy)
    forward = _forward(target, shape, policy, cap=96)
    request: GemmRequest = GemmRequest(*shape, 1, 96, 0, True, False, False, True)
    result, *_, info = planner.solve(request)
    rows = result[0]
    assert {_tile(row) for row in rows} == set(forward)
    assert info["panels"] == len({row[:3] for row in forward})
    assert info["windows"] == len({(row[:4], row.split) for row in forward})
    # A two-warp tile owns two fragments; four warps cannot share that tile.
    # The next binary K panel past the masked 128-wide panel is redundant.
    for bk, warps, split, status in [
        (16, 1, 3, "feasible"),
        (16, 2, 1, "feasible"),
        (16, 4, 1, "team"),
        (256, 1, 1, "shape"),
        (32, 1, 5, "split_k"),
    ]:
        mode: str = _DATA if split == 1 else _SPLIT
        view = planner.inspect(request, 16, 16, bk, warps, mode, split)
        expected: list[int] = sorted(
            tile.stages
            for tile in forward
            if tile[:4] == (16, 16, bk, warps) and tile.split == split
        )
        assert view["status"] == status
        assert view["stages"] == expected

    # Compare against a generic stable sort, including ties and the display
    # grouping that keeps a single K/warp/stage winner per output tile.
    ordered = sorted(
        rows,
        key=lambda r: (
            r["_raw_est_us"],
            r["_raw_ws_alloc_b"],
            -r["_raw_occ_pct"],
            -r["wave_efficiency"],
        ),
    )
    winners: dict[tuple[int, int, int], Tile] = {}
    for row in ordered:
        tile = _tile(row)
        winners.setdefault((tile.m, tile.n, tile.split), tile)
    top: GemmRequest = GemmRequest(*shape, 1, 96, 7, True, False, False, True)
    shortlist = planner.solve(top)[0]
    assert shortlist[4] == len(forward)
    assert [_tile(row) for row in shortlist[0][:7]] == list(winners.values())[:7]


def test_grouped_instruction_and_stream_have_different_parallelism() -> None:
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"sm_count": 7}}}}
    )
    tiles: set[Tile] = _materialize(target, (65, 33, 99), modes=(_STREAM, _SPECIAL))
    # Two 64-by-64 matrix groups can own a 128-by-64 output; the
    # producer group participates in allocation, not accumulation.
    assert {t.warps for t in tiles if t.mode == _SPECIAL} == {8, 12}
    assert Tile(64, 64, 16, 2, 2, 1, _STREAM) in tiles
    assert Tile(64, 64, 16, 2, 3, 1, _STREAM) not in tiles
    # Hopper has warp groups, but scalar FP32 is not a grouped instruction.
    assert not _materialize(target, (64, 64, 64), dtype="fp32", modes=(_SPECIAL,))


def test_triton_exchange_can_cost_more_than_the_panels() -> None:
    # A 64-by-64 FP32 output needs 16 KiB for redistribution; its two
    # 16-wide panels only need 8 KiB. These allocations can reuse space.
    def domain(kib: int) -> set[Tile]:
        target: ConstraintIR = compile_constraints(
            "h100", config={"catalogs": {"devices": {"h100": {"smem_per_sm_kb": kib}}}}
        )
        return _materialize(target, (64, 64, 16), dtype="fp32", modes=(_DATA,), triton=True)

    smaller: set[Tile] = domain(16)
    larger: set[Tile] = domain(17)
    assert smaller < larger
    assert {t[:3] for t in larger - smaller} == {(64, 64, 16)}

    # BF16 stores exchange 8 KiB but Split-K writes FP32 partials.
    # The 64-wide K panel also needs a full register fragment in Triton.
    target: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 16}}}}
    )
    tiles: set[Tile] = _materialize(target, (64, 64, 64), triton=True)
    assert Tile(64, 64, 16, 2, 1, 1, _DATA) in tiles
    assert Tile(64, 64, 16, 2, 1, 2, _SPLIT) not in tiles
    assert Tile(16, 16, 64, 1, 1, 1, _DATA) in tiles


def test_tensor_memory_caps_both_tile_area_and_residency() -> None:
    # Each accumulator is FP32, even with BF16 input panels. Four KiB
    # permits one 32x32 CTA, two 32x16 CTAs, and zero 64x32 CTAs.
    target: ConstraintIR = compile_constraints(
        "b200", config={"catalogs": {"devices": {"b200": {"tmem_per_sm_kb": 4}}}}
    )
    tiles: set[Tile] = _materialize(target, (64, 32, 16), modes=(_DATA,))
    assert max(t.m * t.n for t in tiles) == 1024


def test_register_cap_applies_after_warp_allocation() -> None:
    # 32 base words + 8 accumulator + 6 fragment = 46 raw words/thread,
    # but SM80 allocates register files in 256-word units per warp.
    target: ConstraintIR = compile_constraints("a100")
    shape: Shape = (16, 32, 16)
    smaller: set[Tile] = _materialize(target, shape, 47)
    larger: set[Tile] = _materialize(target, shape, 48)
    assert Tile(16, 32, 16, 2, 1, 1, _DATA) in larger - smaller
    assert Tile(16, 32, 16, 4, 1, 1, _DATA) in smaller
    planner: GemmPlanner = prepare_gemm_planner(target, "bf16")
    request: GemmRequest = GemmRequest(*shape, 1, 47, 0, False, False, False, True)
    window = planner.inspect(request, *shape, 2, _DATA, 1)
    assert window["status"] == "registers"
    assert window["registers"] == 46 and window["register_limit"] == 40
