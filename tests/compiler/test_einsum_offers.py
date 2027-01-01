"""AutoOpt prices only implementations with the requested contraction boundary."""

from pathlib import Path
from runpy import run_path

import pytest
import torch

import proofline as pl


def _spec(equation):
    return {
        "mode": "einsum",
        "equation": equation,
        "dim_sizes": {axis: 2 + ord(axis) % 5 for axis in equation if axis.isalpha()},
    }


@pytest.mark.parametrize(
    "equation",
    [
        "mk,kn->nm",
        "ab,ac->bc",
        "ab,cd->abcd",
        "ij->ji",
        "ij,jk->",
        "ij,jk,kl->il",
        "ijk,jr,kr->ir",
    ],
)
def test_partial_work_never_competes_with_a_whole_tree(equation: str) -> None:
    spec = _spec(equation)
    plan = pl.auto_optimize_operator(spec, "h100", dtype="bf16")
    priced = pl.solve_einsum_and_hbl_io(
        equation,
        spec["dim_sizes"],
        "h100",
        dtype="bf16",
        dispatch="eager",
    )
    assert plan["n_surviving"] == 2 and plan["hbl_tile_hint"]
    assert {row["config"]["entry_point"] for row in plan["surviving_candidates"]} == {
        "run_left_to_right_einsum",
        "run_optimal_einsum",
    }
    for row in plan["surviving_candidates"]:
        assert row["backend"] == row["launch_mode"] == "pytorch_eager"
        basis = row["cost_basis"]
        assert basis["dispatch"] == "eager"
        assert row["predicted_wall_us"] == priced[basis["tree"]]["total_wall_us"]
    if equation.count(",") > 1:
        assert (
            plan["predicted_best_wall_us"]
            > priced["hbl_multilevel_bound"]["fused_roofline_floor_us"]
        )
    (template,) = plan["pruned_candidates"]
    assert template["prune_reasons"][0].startswith("INCOMPLETE_CONTRACTION(")
    assert template["predicted_wall_us"] is None
    assert template["code"] is None


def test_einsum_prices_retain_native_precision_through_selection() -> None:
    m = 1027
    spec = _spec("mk,kn->mn")
    spec["dim_sizes"] = dict.fromkeys("mkn", m)
    raw = 2 * m**3 / pl.GPU_PRESETS["h100"].peak_flops("fp32") * 1e6
    assert raw != round(raw, 4)
    study = pl.solve_einsum_and_hbl_io(
        spec["equation"],
        spec["dim_sizes"],
        "h100",
        dtype="fp32",
        dispatch="eager",
        search_frontier=True,
    )
    for path in (
        study["left_to_right_baseline"],
        study["hardware_optimal_tree"],
        study["flop_optimal_tree"],
        *study["binary_frontier"]["paths"],
    ):
        assert path["total_wall_us"] == path["steps"][0]["wall_us"] == raw
    assert study["hbl_multilevel_bound"]["fused_roofline_floor_us"] == raw
    plan = pl.auto_optimize_operator(spec, "h100", dtype="fp32")
    assert plan["predicted_best_wall_us"] == plan["baseline_wall_us"] == raw
    assert plan["model_floor_us"] == raw
    assert all(c["predicted_wall_us"] == raw for c in plan["surviving_candidates"])


def test_packed_projection_is_not_a_dense_torch_implementation() -> None:
    spec = _spec("mk,kn->mn")
    report = pl.solve_einsum_and_hbl_io(
        spec["equation"],
        spec["dim_sizes"],
        "h100",
        dtype="w4a16",
    )
    assert report["hardware_optimal_tree"]["algebraic_certificate"]
    with pytest.raises(ValueError, match="No direct einsum implementation"):
        pl.auto_optimize_operator(spec, "h100", dtype="w4a16")


def test_dispatch_cost_is_per_step_and_explicit() -> None:
    from proofline.hardware.devices import parse_device_spec

    gpu, _ = parse_device_spec("h100")
    equation = "ij,jk,kl->il"
    sizes = _spec(equation)["dim_sizes"]
    for mode, latency in [("eager", gpu.eager_tau), ("graph", gpu.tau_graph)]:
        report = pl.solve_einsum_and_hbl_io(equation, sizes, gpu, dispatch=mode)
        assert report["hardware_optimal_tree"]["total_wall_us"] == pytest.approx(
            2 * latency * 1e6
        )
    with pytest.raises(ValueError, match="dispatch"):
        pl.solve_einsum_and_hbl_io(equation, sizes, gpu, dispatch="unknown")


def test_step_not_tree_even_when_the_last_step_is_a_matrix() -> None:
    spec = _spec("ab,bc,cd->ad")
    spec["dim_sizes"] = {"a": 1024, "b": 1024, "c": 1, "d": 2048}
    plan = pl.auto_optimize_operator(spec, "h100", dtype="fp16")
    (template,) = plan["pruned_candidates"]
    assert template["prune_reasons"] == ["INCOMPLETE_CONTRACTION(dominant_step)"]


@pytest.mark.parametrize(
    ("device", "precision", "reason"),
    [
        ("cpu_avx512", "fp16", "REQUIRES_GPU"),
        ("h100", "fp32", "REQUIRES_FP16_OR_BF16"),
        ("v100", "bf16", "TARGET_LACKS_BF16"),
    ],
)
def test_matrix_launch_requires_compatible_target_and_dtype(
    device, precision, reason
) -> None:
    plan = pl.auto_optimize_operator(_spec("mk,kn->mn"), device, dtype=precision)
    assert all(row["backend"] != "triton" for row in plan["surviving_candidates"])
    (template,) = plan["pruned_candidates"]
    assert reason in template["prune_reasons"]


def test_complete_matrix_has_a_distinct_timed_entry_and_trial_revision(
    tmp_path: Path,
) -> None:
    path = tmp_path / "session.json"
    session = pl.OperatorOptSession.create(
        path, _spec("mk,kn->mn"), "h100", dtype="bf16"
    )
    trials = session.next_batch(8)
    trial = next(row for row in trials if row["backend"] == "triton")
    assert trial["matrix_kernel_scope"] == "full_contraction"
    assert trial["config"]["entry_point"] == "run_hbl_matrix"
    assert trial["config"]["launch_mode"] == "eager_triton_python"
    assert trial["cost_basis"]["tree"] == "hardware_optimal_tree"
    assert "smem_within_cta_cap" not in trial["static_audit"]

    # Same source file, different function: an in-flight key must no longer match.
    saved = path.read_bytes()
    row = session.state["candidates"][trial["candidate_id"]]
    row["config"]["entry_point"] = "run_optimal_einsum"
    with pytest.raises(ValueError, match="revision"):
        session.observe(
            [
                {
                    "trial_key": trial["trial_key"],
                    "measured_us": 3.0,
                    "parity_passed": True,
                }
            ]
        )
    assert path.read_bytes() == saved


def test_cpu_trials_execute_their_own_entry_after_reload(tmp_path: Path) -> None:
    equation = "ijk,jr,kr->ir"
    spec = _spec(equation)
    path = tmp_path / "session.json"
    session = pl.OperatorOptSession.create(path, spec, "cpu_avx512", dtype="fp32")
    before = session.next_batch(8)
    trials = pl.OperatorOptSession.load(path).next_batch(8)
    assert len(trials) == 2
    assert [row["trial_key"] for row in before] == [row["trial_key"] for row in trials]

    generator = torch.Generator().manual_seed(12)
    operands = [
        torch.randn([spec["dim_sizes"][axis] for axis in term], generator=generator)
        for term in equation.split("->")[0].split(",")
    ]
    expected = torch.einsum(equation, *operands)
    for row in trials:
        source = tmp_path / (row["candidate_id"] + ".py")
        source.write_text(row["code"], encoding="utf-8")
        implementation = run_path(str(source))[row["config"]["entry_point"]]
        torch.testing.assert_close(implementation(*operands), expected)
