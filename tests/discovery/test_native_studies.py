"""Use the public discovery paths, retaining labels and configuration scopes."""

from __future__ import annotations

from typing import Any

from proofline import (
    analyze_semiring_and_recurrence,
    discover_egraph_from_expr,
    format_discover_report,
    solve_einsum_and_hbl_io,
    solve_hbl_io_bound,
)
from proofline.config import use_config


def test_search_replays_the_selected_shape_and_prices_shared_terms_once() -> None:
    matrices: dict[str, dict[str, Any]] = {
        "X": {"shape": (256, 16), "label": "shared label"},
        "A": {"shape": (16, 256), "const": True, "label": "shared label"},
        "B": {"shape": (256, 16), "const": True},
    }
    for inference, kernels in ((True, 1), (False, 2)):
        study: dict[str, Any] = discover_egraph_from_expr(
            "(X @ A) @ B", matrices, "h100", eval_mode=inference, verify_numeric=True
        )
        assert study["numerical_equivalence_witness"]["verified"]
        assert study["discovered"]["flops"] == kernels * 2 * 256 * 16 * 16
        assert study["discovered"]["kernels"] == kernels
        assert ("[const-fold]" in study["discovered"]["expression"]) is inference
    with use_config({"catalogs": {"algebra": {"egraph": {"enabled_rules": []}}}}):
        study = discover_egraph_from_expr("X @ A + X @ A", matrices, "h100")
    assert study["baseline"]["flops"] == 2 * 256 * 16 * 256 + 256**2
    assert study["discovered"]["kernels"] == 2
    assert study["baseline"]["expression"] == study["discovered"]["expression"]
    # Both prices already account for the shared X @ A, not two eager calls.
    reference = study["baseline_dag"]
    assert reference == study["selected_dag"]
    assert len(reference["terms"]) == 4  # unused B was not charged
    root = reference["terms"][reference["root"]]
    assert root["inputs"] == [2, 2]


def test_view_and_opaque_recipe_keep_their_cost_boundaries() -> None:
    view = discover_egraph_from_expr("X.T", {"X": {"shape": [3, 5]}}, "h100")
    for price in (view["baseline"], view["discovered"]):
        assert price["kernels"] == price["wall_us"] == 0
        assert price["launch_mode"] is None and price["modeled_kernel_us"] is None
    from proofline import discover_egraph_rewrites

    var = discover_egraph_rewrites("variance_stability", "h100", mean_to_std_ratio=1234)
    for key in ("baseline_dag", "selected_dag"):
        graph = var[key]
        assert graph["terms"][graph["root"]]["attributes"]["mean_to_std_ratio"] == 1234


def test_views_read_the_storage_of_the_chosen_producer() -> None:
    tensors = {key: {"shape": [8, 8], "const": key != "X"} for key in "XAB"}
    for fold, expected in ((False, 576), (True, 288)):
        for expr in ("X @ (A @ B).T", "X @ (B.T @ A.T)", "X @ (B.T @ A.T).T.T"):
            result = discover_egraph_from_expr(
                expr, tensors, "h100", dtype="w4a16", eval_mode=fold
            )
            # Runtime: read A, B once (2 * 32 B), write and read the product,
            # read X, write the output (4 * 128 B). Inference: one packed
            # product plus X and the final result (32 + 2 * 128 B).
            assert result["baseline"]["hbm_bytes"] == expected
            assert result["discovered"]["hbm_bytes"] == expected
            assert result["extraction_witness"]["verified"]


def test_a_transpose_does_not_buy_an_artificially_cheaper_sibling() -> None:
    tensors = {
        "A": {"shape": [7, 64]},
        "B": {"shape": [64, 384], "const": True},
        "C": {"shape": [384, 64], "const": True},
    }
    result = discover_egraph_from_expr(
        "((A @ B) @ C).T", tensors, "mi300x", dtype="w4a16", eval_mode=False
    )
    # A @ B produces 7*384 activations; B @ C would produce 64*64.
    # Both must pay two bytes per element on *both* write and reread.
    assert result["egraph_stats"]["joint_search"]["complete"]
    assert result["discovered"]["hbm_bytes"] == 37120
    assert result["discovered"]["flops"] == 688128


def test_precision_failure_keeps_the_original_witness_and_reason() -> None:
    report: dict[str, Any] = discover_egraph_from_expr(
        "(X @ A) @ B",
        {
            "X": {"shape": (256, 16)},
            "A": {"shape": (16, 256)},
            "B": {"shape": (256, 16)},
        },
        "h100",
        dtype="fp32",
        max_rel_error_budget=1e-10,
        verify_numeric=True,
    )
    assert report["numerical_equivalence_witness"]["verified"]
    assert report["baseline"]["expression"] == report["discovered"]["expression"]
    assert not report["discovered"]["stability"]["stable"]
    assert report["egraph_stats"]["selection_source"] == "input"
    assert not report["rewrite_improved"]


def test_frozen_adapters_fold_across_transpose_and_scale_positions() -> None:
    # Actual MNIST adapter shapes. The expression excludes the shared base bias.
    for width, out in ((784, 256), (256, 256), (256, 10)):
        tensors: dict[str, dict[str, Any]] = {
            "X": {"shape": (128, width)},
            "W": {"shape": (out, width), "const": True},
            "A": {"shape": (8, width), "const": True},
            "B": {"shape": (out, 8), "const": True},
            "s": {"shape": (1,), "const": True},
        }
        for adapter in (
            "s * ((B @ A) @ X.T).T",
            "X.T.T @ (s * (B @ A).T)",
            "X @ (s * (B @ A).T)",
            "(s * X) @ A.T @ B.T",
            "(B @ (A @ (X.T * s))).T",
            "(s * (s * X)) @ A.T @ B.T",
        ):
            result: dict[str, Any] = discover_egraph_from_expr(
                f"X @ W.T + {adapter}",
                tensors,
                "h100",
                dtype="fp32",
                eval_mode=True,
                verify_numeric=True,
            )
            chosen: dict[str, Any] = result["discovered"]
            assert chosen["kernels"] == 1
            assert chosen["flops"] == 2 * 128 * width * out
            assert "^T^T" not in chosen["expression"]
            assert result["numerical_equivalence_witness"]["verified"]


def test_batched_tokens_reuse_the_same_rank_two_projection_weights() -> None:
    tensors: dict[str, dict[str, Any]] = {
        "X": {"shape": (3, 2, 1, 784)},
        "A": {"shape": (8, 784)},
        "B": {"shape": (256, 8)},
    }
    # Both orientations can project into eight channels without forming
    # the 256-by-784 matrix or replicating either weight across batches.
    for expr in ("X @ (B @ A).T", "((B @ A) @ X.T).T"):
        study: dict[str, Any] = discover_egraph_from_expr(
            expr, tensors, "h100", eval_mode=False, dtype="fp32"
        )
        assert study["discovered"]["flops"] == 2 * 3 * 2 * 8 * (784 + 256)
        assert study["discovered"]["kernels"] == 2


def test_scale_movement_respects_live_inputs_and_the_rewrite_policy() -> None:
    tensors: dict[str, dict[str, Any]] = {
        "X": {"shape": (128, 784)},
        "Y": {"shape": (128, 784)},
        "W": {"shape": (784, 256), "const": True},
        "s": {"shape": (1,)},
    }
    product: str = "(s * X) @ W"
    runtime: dict[str, Any] = discover_egraph_from_expr(
        product, tensors, "h100", eval_mode=True, verify_numeric=True
    )
    assert runtime["discovered"]["flops"] == 2 * 128 * 784 * 256 + 128 * 256
    assert runtime["numerical_equivalence_witness"]["verified"]
    tensors["s"]["const"] = True
    for expression, freeze in ((product, False), ("X @ W + Y.T.T @ (s * W)", True)):
        study: dict[str, Any] = discover_egraph_from_expr(
            expression, tensors, "h100", eval_mode=freeze, verify_numeric=True
        )
        assert study["discovered"]["kernels"] > 1
        assert study["numerical_equivalence_witness"]["verified"]
    with use_config({"catalogs": {"algebra": {"egraph": {"enabled_rules": []}}}}):
        study = discover_egraph_from_expr(
            "(s * X.T.T) @ W", tensors, "h100", eval_mode=True
        )
        assert study["baseline"]["expression"] == study["discovered"]["expression"]


def test_projection_and_joint_contraction_share_the_same_evidence() -> None:
    dims: dict[str, int] = {"i": 7, "j": 19, "k": 31}
    for axes in ((), ("i",), ("i", "j", "k")):
        expected: dict[str, Any] = solve_hbl_io_bound(
            "ii,ij,jk->k", dims, "h100", atomic_dims=axes
        )
        actual: dict[str, Any] = solve_einsum_and_hbl_io(
            "ii,ij,jk->k", dims, "h100", atomic_dims=axes
        )
        assert actual["hbl_multilevel_bound"] == expected
        assert expected["compulsory_bytes"] == 2 * (7**2 + 7 * 19 + 19 * 31 + 31)
        assert all(
            level["strong_duality_verified"]
            for level in expected["memory_levels"].values()
        )


def test_contraction_peak_includes_the_inputs_of_a_materializing_step() -> None:
    plan = solve_einsum_and_hbl_io(
        "ab,bc,cd,de,ef,fg->ag",
        dict(zip("abcdefg", (2, 3, 5, 7, 11, 13, 17), strict=True)),
        "h100",
        dtype="fp32",
        operand_bytes=[1, 2, 4, 1, 2, 4],
    )
    tree = plan["left_to_right_baseline"]
    assert tree["peak_intermediate_bytes"] == 104  # largest single factor
    assert tree["peak_live_intermediate_bytes"] == 88 + 104
    assert tree["peak_live_step"] == 3
    assert [s["temporary_bytes"] for s in tree["steps"]] == [40, 56, 88, 104, 0]


def test_liveness_counts_unary_factors_but_not_a_permuted_final_result() -> None:
    diagonal = solve_einsum_and_hbl_io(
        "ii,ij,jk->k", dict.fromkeys("ijk", 3), "h100", dtype="fp32"
    )["hardware_optimal_tree"]
    assert [s["temporary_bytes"] for s in diagonal["steps"]] == [12, 12, 0]
    assert diagonal["peak_live_intermediate_bytes"] == 24
    assert [s["modeled_launches"] for s in diagonal["steps"]] == [1, 1, 1]

    with use_config({"catalogs": {"algebra": {"hbl": {"exact_operand_limit": 2}}}}):
        permuted = solve_einsum_and_hbl_io(
            "ab,bc,cd->ad", dict.fromkeys("abcd", 3), "h100", dtype="fp32"
        )["hardware_optimal_tree"]
    assert permuted["steps"][-1]["pair"] == ("da",)
    assert [s["temporary_bytes"] for s in permuted["steps"]] == [36, 0, 0]
    assert permuted["peak_live_intermediate_bytes"] == 36
    assert [s["modeled_launches"] for s in permuted["steps"]] == [1, 1, 0]


def test_binary_frontier_does_not_add_unary_reductions_or_include_views() -> None:
    sizes = {"i": 3, "j": 4, "k": 7}
    unary = solve_einsum_and_hbl_io("ii->i", sizes, "h100", search_frontier=True)
    assert unary["binary_frontier"]["stop"] == "not_binary"
    assert not unary["binary_frontier"]["complete"]
    result = solve_einsum_and_hbl_io(
        "ii,ij,jk->k", sizes, "h100", dtype="fp32",
        operand_bytes=[1, 2, 4], search_frontier=True,
    )
    assert len(result["hardware_optimal_tree"]["steps"]) == 3
    for path in result["binary_frontier"]["paths"]:
        assert len(path["steps"]) == 2
        assert all(len(s["inputs"]) == 2 for s in path["steps"])
        # Rectangular backing of ii, all prepared inputs, final output,
        # one write and one read of the intermediate in activation precision.
        assert path["total_hbm_bytes"] == (
            9 + 12 * 2 + 28 * 4 + 7 * 4 + 2 * path["peak_live_intermediate_bytes"]
        )


def test_infeasible_zero_cost_chunk_remains_diagnostic_only() -> None:
    with use_config(
        {
            "catalogs": {
                "algebra": {"recurrence": {"chunks": [128]}},
                "recurrence_costs": {
                    "chunked": {
                        "scratch": 1e14,
                        "overhead_us": 0,
                        "work": 0,
                        "traffic": 0,
                    }
                },
            }
        }
    ):
        report: dict[str, Any] = analyze_semiring_and_recurrence(
            "mamba2", "h100", seq_len=2, emit_scaffold=False
        )
    assert report["chunk_sweep"][0]["num_chunks"] == 1
    assert not report["chunk_sweep"][0]["smem_feasible"]
    assert not report["recommended_algorithm"].startswith("chunkwise")


def test_scan_selection_respects_cta_capacity_and_names_the_actual_serial_regime() -> None:
    # H100: this fits 228 KiB per SM, but not the 227 KiB CTA limit.
    scratch = 227 * 1024 + 1
    with use_config(
        {
            "catalogs": {
                "recurrence_costs": {
                    "sequential": {"scratch": scratch},
                    "blelloch": {"scratch": scratch},
                    "chunked": {"scratch": scratch, "overhead_us": 0},
                }
            }
        }
    ):
        report = analyze_semiring_and_recurrence("mamba2", "h100", seq_len=8)
    assert all(not chunk["smem_feasible"] for chunk in report["chunk_sweep"])
    assert report["optimal_chunk_size"] is None and report["code"] is None
    rows = {row["algorithm"]: row for row in report["algorithms"]}
    assert "sequential_persistent_megakernel" not in rows
    assert rows[report["recommended_algorithm"]]["launch_mode"] == "pdl_cuda_graph_chain"
    parallel = {row["scheme"]: row for row in rows.values() if row["launch_mode"] is None}
    assert parallel.keys() == {"blelloch", "chunkwise_ssd"}
    for row in parallel.values():
        assert not row["feasible"] and row["scratch_bytes"] == scratch
    assert "infeasible" in format_discover_report(report)


def test_scan_prices_are_native_and_an_unavailable_graph_is_not_a_baseline() -> None:
    report = analyze_semiring_and_recurrence(
        "mamba2", "cpu_avx512", seq_len=32, hidden_dim=128, state_dim=16
    )
    graph = next(row for row in report["algorithms"] if row["algorithm"] == "sequential_cuda_graph")
    assert not graph["feasible"] and report["speedup_vs_sequential_graph_x"] is None
    assert "x vs CUDA Graph" not in format_discover_report(report)

    with use_config(
        {
            "catalogs": {
                "algebra": {"recurrence": {"chunks": [8, 4, 2]}},
                "recurrence_costs": {
                    "chunked": {"work": "chunk", "traffic": 0, "overhead_us": 1},
                    "blelloch": {"work": 1, "traffic": 0, "overhead_us": 1},
                },
            }
        }
    ):
        result = analyze_semiring_and_recurrence("ssm", "h100", seq_len=8, dtype="fp32")
    assert result["optimal_chunk_size"] == 2
    assert result["recommended_algorithm"] == "blelloch_parallel_prefix_scan"
    assert [r["wall_us"] for r in result["chunk_sweep"]] == [
        1 + c / 67e12 * 1e6 for c in (8, 4, 2)
    ]
