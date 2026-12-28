"""The device and measured halo induce the spatial domain, including odd widths."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    compile_constraints,
    solve_2d_tile_pareto,
    use_config,
)
from proofline.scheduling.gemm_domain import Machine, machine
from proofline.scheduling.spatial import Extent


def _target(kib: float, threads: int) -> ConstraintIR:
    config: dict[str, Any] = {
        "catalogs": {
            "devices": {"h100": {"smem_per_sm_kb": kib}},
            "architectures": {"sm90": {"max_threads_per_cta": threads}},
        }
    }
    return ConstraintIR.from_dict(compile_constraints("h100", config=config).to_dict())


def _extent(h: int, w: int) -> Extent:
    ratio: float = (h + 2) * (w + 4) / (h * w)
    return h + 2, w + 4, 2, ratio, {1: h + 2}, {1: w + 4}, {1: 1}, {1: 1}, 3e8 * ratio


def _solve(target: ConstraintIR, **extra: Any) -> dict[str, Any]:
    return solve_2d_tile_pareto(
        h_max=7,
        w_max=11,
        c_max=5,
        batch_size=3,
        n_bufs=2,
        b_elem=2,
        est_regs_fn=lambda radius: 24 + 4 * radius,
        extent_fn=_extent,
        device=target,
        **extra,
    )


@pytest.mark.parametrize(("kib", "threads"), [(1.5, 96), (3, 224), (32, 1024)])
def test_derived_count_and_winner_match_exhaustive_launch_allocation(
    kib: float, threads: int
) -> None:
    target: ConstraintIR = _target(kib, threads)
    device: Machine = machine(target)
    expected: list[tuple[float, float, float]] = []
    # Evaluate every raw integer shape and thread team independently of
    # inverse capacity, launch classes and the production skyline reduction.
    for h, w, c, nw in product(range(1, 8), range(1, 12), range(1, 6), range(1, threads // 32 + 1)):
        rh, rw, _, halo, *_, work = _extent(h, w)
        plane: int = 2 * rh * rw * c
        usage = target.evaluate_launch(nw * 32, 32, 2 * plane)
        if not usage["feasible"]:
            continue
        assert usage["occupancy_pct"] is not None and usage["resident_ctas"] is not None
        occ: float = round(usage["occupancy_pct"], 1)
        ctas: int = 3 * math.ceil(7 / h) * math.ceil(11 / w) * math.ceil(5 / c)
        wave: float = ctas / (math.ceil(ctas / device.sms) * device.sms)
        required: float = device.bandwidth / device.sms * device.dram_latency
        ratio: float = round(min(1.0, plane * usage["resident_ctas"] / required), 3)
        work_time: float = work / (device.alu_rate * min(1.0, max(0.35, occ / 50))) / wave
        memory_time: float = 3 * 7 * 11 * 5 * 2 * (halo + 1) / (device.bandwidth * max(0.4, ratio))
        expected.append((max(work_time, memory_time, device.launch) * 1e6, halo, -occ))

    report: dict[str, Any] = _solve(target)
    best: dict[str, Any] = report["best"]
    assert report["n_feasible"] == len(expected)
    assert report["domain"]["max_warps"] == threads // 32
    assert report["domain"]["shared_bytes_per_cta"] == target.capacity().shared_bytes
    assert report["constraint_revision"] == target.revision()
    assert (best["_raw_score_us"], best["halo_ratio"], -best["occ_pct"]) == min(expected)
    assert best["nh_m"] == {1: best["tile_h"] + 2}
    assert best["nw_m"] == {1: best["tile_w"] + 4}


def test_toml_axis_restrictions_and_quantized_register_cliff(tmp_path: Path) -> None:
    path: Path = tmp_path / "spatial.toml"
    path.write_text(
        """version = 1
[catalogs.schedules.strip]
extends = "spatial"
tiles = [[7, 11], [20, 15]]
warps = [3]
""",
        encoding="utf-8",
    )
    with use_config(path):
        # 1024 usable bytes after the SM reservation: only one 9*15*4
        # channel fits. Both explicit planes clip to the same output tile.
        report: dict[str, Any] = _solve(_target(2, 96), policy="strip")
        assert report["n_feasible"] == 1
        assert report["domain"]["planes_measured"] == 1
        assert report["best"]["tile_c"] == 1 and report["best"]["num_warps"] == 3
        assert _solve(_target(3, 96), policy="strip")["n_feasible"] == 3
        assert _solve(_target(2, 64), policy="strip")["best"] is None
        assert _solve(_target(2, 96), policy="strip", max_regs_per_thread=31)["best"] is None


def test_opaque_nonmonotone_callback_and_fractional_width() -> None:
    seen: set[tuple[int, int]] = set()

    def extent(h: int, w: int) -> Extent:
        assert (h, w) not in seen
        seen.add((h, w))
        # A special scalar path has an unusually large staging requirement.
        # It says nothing about the neighboring vector path.
        return _extent(h, 512 if w == 1 else w)

    result: dict[str, Any] = solve_2d_tile_pareto(
        h_max=2,
        w_max=3,
        c_max=2,
        batch_size=1,
        n_bufs=2,
        b_elem=0.5,
        est_regs_fn=lambda _: 32,
        extent_fn=extent,
        device=_target(1.5, 96),
    )
    assert len(seen) == 6
    assert result["n_feasible"] == 2 * 2 * 2 * 3
    assert result["best"]["tile_w"] != 1


def test_zero_remaining_sram_allows_register_only_plans() -> None:
    target: ConstraintIR = _target(1, 96)
    assert target.capacity().shared_bytes == 0
    assert _solve(target)["n_feasible"] == 0
    result: dict[str, Any] = solve_2d_tile_pareto(
        h_max=2,
        w_max=3,
        c_max=5,
        batch_size=1,
        n_bufs=0,
        b_elem=2,
        est_regs_fn=lambda _: 32,
        extent_fn=_extent,
        device=target,
    )
    assert result["n_candidates_evaluated"] == result["n_feasible"] == 2 * 3 * 5 * 3
    assert result["best"]["smem_b"] == 0
    assert result["domain"]["priced"] < result["n_feasible"]
