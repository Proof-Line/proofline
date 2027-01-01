"""An omitted switch inherits policy; explicit CLI and JSON booleans take precedence."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from proofline.cli import main
from proofline.commands.mcp import discover, pareto
from proofline.commands.mcp.registry import dispatch
from proofline.config import use_config


def _request(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, Any]:
    main([*argv, "--json"])
    return json.loads(capsys.readouterr().out)


def test_infeasible_scan_is_diagnostic_only_on_both_wires(capsys, tmp_path) -> None:
    argv = ("discover", "semiring", "mamba2", "--gpu", "h100", "--seq-len", "16")
    args = {"action": "semiring", "kind": "mamba2", "gpu": "h100", "seq_len": 16}
    with use_config({"catalogs": {"recurrence_costs": {"chunked": {"scratch": 1e9}}}}):
        report = _request(capsys, *argv)
        assert report == dispatch("proofline_discover", args)
        assert report["optimal_chunk_size"] is None and report["code"] is None
        path = tmp_path / "scan.py"
        path.write_text("# prior artifact")
        with pytest.raises(SystemExit) as exc:
            main([*argv, "--out", str(path)])
        assert exc.value.code == 2 and path.read_text() == "# prior artifact"
        assert "feasible chunkwise SSD" in capsys.readouterr().err


def test_precision_search_policy_is_reversible(capsys: pytest.CaptureFixture[str]) -> None:
    base: tuple[str, ...] = ("pareto", "op", "gemm", "--m", "16", "--n", "32", "--k", "64")
    args: dict[str, Any] = {"action": "operator", "op_family": "gemm", "m": 16, "n": 32, "k": 64}
    flags: dict[str, bool] = {"use_cuda_graph": False, "include_sparse": False, "include_low_rank": False}
    with use_config({"catalogs": {"precision_policy": {"search": flags}}}):
        properties: dict[str, Any] = pareto.description()["inputSchema"]["properties"]
        assert all(properties[name]["default"] is value for name, value in flags.items())
        inherited: dict[str, Any] = _request(capsys, *base)
        assert inherited == dispatch("proofline_pareto", args)
        assert inherited["spec"]["use_cuda_graph"] is False
        enabled: dict[str, Any] = _request(capsys, *base, "--use-cuda-graph", "--sparse", "--low-rank")
        assert enabled == dispatch("proofline_pareto", args | dict.fromkeys(flags, True))
        assert enabled["spec"]["use_cuda_graph"] is True
        assert enabled["n_recipes_evaluated"] > inherited["n_recipes_evaluated"]
    assert _request(capsys, *base, "--no-use-cuda-graph", "--no-sparse", "--no-low-rank") == inherited
    with pytest.raises(ValueError, match="boolean"):
        dispatch("proofline_pareto", args | {"use_cuda_graph": None})


@pytest.mark.parametrize("limit, status", [(1, "INCONCLUSIVE"), (2, "MISMATCH")])
def test_protocol_check_does_not_require_a_device(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path, limit: int, status: str
) -> None:
    from proofline import verify_protocol

    def output(symbol: str) -> dict[str, Any]:
        return {"entry": "emit", "blocks": {
            "emit": {"op": "emit", "value": symbol, "next": "done"}, "done": {"op": "halt"}
        }}

    req = {"candidate": output("b"), "reference": output("a"), "horizon": 1, "max_steps": limit}
    report = verify_protocol(**req)
    assert report["status"] == status and "device" not in report
    text = json.dumps(req)
    path = tmp_path / "check.json"
    path.write_text(text)
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    for arg in (text, str(path), "-"):
        assert _request(capsys, "discover", "protocol", arg) == report
    main(["discover", "protocol", str(path)])
    assert status in capsys.readouterr().out
    args = {"action": "protocol", **req}
    schema = discover.description()["inputSchema"]
    jsonschema.validate(args, schema)
    assert dispatch("proofline_discover", args) == report
    for invalid in ({"gpu": "h100"}, {"horizon": True}, {"max_steps": 0}, {"candidate": {}}, {"reference": None}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(args | invalid, schema)
        with pytest.raises(ValueError):
            dispatch("proofline_discover", args | invalid)
        with pytest.raises(SystemExit) as exit_info:
            main(["discover", "protocol", json.dumps(req | invalid)])
        assert exit_info.value.code == 2


def test_atomic_dims_and_action_specific_proof_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    base: tuple[str, ...] = ("discover", "einsum", "mk,kn->mn", "--dims", "m=8,n=16,k=32")
    args: dict[str, Any] = {
        "action": "einsum",
        "equation": "mk,kn->mn",
        "dim_sizes": {"m": 8, "n": 16, "k": 32},
    }
    with use_config({"defaults": {"discover": {"atomic_dims": " k "}}}):
        branches: dict[str, Any] = {
            entry["if"]["properties"]["action"]["const"]: entry["then"]["properties"]
            for entry in discover.description()["inputSchema"]["allOf"]
        }
        assert branches["einsum"]["atomic_dims"]["default"] == ["k"]
        assert branches["einsum"]["verify_z3"]["default"] is False
        assert branches["monoid"]["verify_z3"]["default"] is True
        default: dict[str, Any] = _request(capsys, *base)
        cleared: dict[str, Any] = _request(capsys, *base, "--atomic-dims", "")
        # Contraction plans use tuples internally and JSON arrays on both wires.
        assert default == json.loads(json.dumps(dispatch("proofline_discover", args)))
        assert cleared == json.loads(json.dumps(dispatch("proofline_discover", args | {"atomic_dims": []})))
        assert default["hbl_multilevel_bound"]["atomic_dims"] == ["k"]
        assert cleared["hbl_multilevel_bound"]["atomic_dims"] == []


def test_einsum_memory_frontier_is_opt_in_and_honors_the_search_cutoff(capsys) -> None:
    from proofline import solve_einsum_and_hbl_io, verify_contraction_tree

    equation = "ab,bc,cd,de,ef->af"
    dims = dict(zip("abcdef", (3, 9, 7, 11, 4, 3), strict=True))
    argv = (
        "discover", "einsum", equation, "--dims", "a=3,b=9,c=7,d=11,e=4,f=3",
        "--gpu", "h100", "--dtype", "fp32", "--frontier",
    )
    spec = dict(equation=equation, dim_sizes=dims, gpu="h100", dtype="fp32")
    args = {"action": "einsum", **spec, "search_frontier": True}
    jsonschema.validate(args, discover.description()["inputSchema"])
    with pytest.raises(ValueError, match="search_frontier"):
        solve_einsum_and_hbl_io(**spec, search_frontier=1)
    with pytest.raises(ValueError, match="boolean"):
        dispatch("proofline_discover", args | {"search_frontier": None})
    for limit, stop in [(4, "operand_limit"), (5, "exhausted")]:
        with use_config({"catalogs": {"algebra": {"hbl": {"exact_operand_limit": limit}}}}):
            original = solve_einsum_and_hbl_io(**spec)
            report = solve_einsum_and_hbl_io(**spec, search_frontier=True)
            assert report == dispatch("proofline_discover", args)
            assert _request(capsys, *argv) == json.loads(json.dumps(report))
            frontier = report.pop("binary_frontier")
            assert report == original
            assert frontier["stop"] == stop and frontier["operand_limit"] == limit
            assert frontier["complete"] is (limit == 5)
            paths = frontier["paths"]
            if limit == 4:
                assert paths == [] and report["hardware_optimal_tree"]["steps"]
                continue
            assert [p["peak_live_intermediate_bytes"] for p in paths] == [196, 216, 244]
            assert [p["total_hbm_bytes"] for p in paths] == [1488, 1456, 1416]
            for path in paths:
                proof = verify_contraction_tree(equation, path["steps"])
                assert path["algebraic_certificate"] == proof
    main(list(argv))
    assert "196 B" in capsys.readouterr().out


def test_einsum_emits_the_same_solved_plan_on_all_surfaces(tmp_path, capsys) -> None:
    from proofline import solve_einsum_and_hbl_io, synthesize_einsum_kernel

    equation = "ij,jk,kl->il"
    sizes = {"i": 7, "j": 13, "k": 9, "l": 2}
    output = tmp_path / "runner.py"
    spec = {"equation": equation, "dim_sizes": sizes, "gpu": "h100", "dtype": "fp32"}
    with use_config({"defaults": {"discover": {"atomic_dims": "j"}}}):
        original = solve_einsum_and_hbl_io(**spec)
        lowered = solve_einsum_and_hbl_io(**spec, emit_code=True)
        assert lowered == synthesize_einsum_kernel(**spec)
        assert original["hardware_optimal_tree"] == lowered["hardware_optimal_tree"]
        assert "code" not in original
        with pytest.raises(ValueError, match="emit_code"):
            solve_einsum_and_hbl_io(**spec, emit_code=1)
        cli = _request(
            capsys, "discover", "einsum", equation, "--dims", "i=7,j=13,k=9,l=2",
            "--gpu", "h100", "--dtype", "fp32", "--out", str(output),
        )
        assert lowered == dispatch(
            "proofline_discover", {"action": "einsum", "emit_code": True, **spec}
        )
        assert cli == json.loads(json.dumps(lowered))
        assert output.read_text(encoding="utf-8") == lowered["code"]


def test_bias_launches_follow_the_complete_assignment_on_both_wires(capsys) -> None:
    expr = "(W.T @ X.T).T + b"
    tensors = {
        "X": {"shape": [32, 16]},
        "W": {"shape": [16, 8], "const": True},
        "b": {"shape": [8], "const": True},
    }
    report = _request(
        capsys, "discover", "expr", expr, "--tensors", json.dumps(tensors),
        "--gpu", "h100", "--dtype", "bf16",
    )
    assert report == dispatch("proofline_discover", {
        "action": "expr", "expression": expr, "tensors": tensors, "gpu": "h100", "dtype": "bf16"
    })
    assert report["baseline"]["kernels"] == 2
    assert report["discovered"]["kernels"] == 1
    assert report["baseline"]["hbm_bytes"] - report["discovered"]["hbm_bytes"] == 2 * 32 * 8 * 2


def test_joint_placement_changes_both_the_product_and_its_uses(capsys) -> None:
    from proofline import format_discover_report

    expr = "((W.T @ X.T).T + b) + ((W.T @ X.T).T + c)"
    tensors = {
        "X": {"shape": [512, 4]}, "W": {"shape": [4, 512], "const": True},
        "b": {"shape": [512], "const": True}, "c": {"shape": [512], "const": True},
    }
    with use_config({"catalogs": {"algebra": {"egraph": {"max_schedule_trials": 3}}}}):
        report = _request(
            capsys, "discover", "expr", expr, "--tensors", json.dumps(tensors),
            "--gpu", "h100", "--dtype", "bf16",
        )
        assert report == dispatch("proofline_discover", {
            "action": "expr", "expression": expr, "tensors": tensors, "gpu": "h100", "dtype": "bf16"
        })
    assert report["egraph_stats"]["selection_source"] == "joint"
    assert report["egraph_stats"]["schedule_search"]["selected_alternative"]
    assert "exhausted (3 extra schedules)" in format_discover_report(report)
    assert report["baseline"]["hbm_bytes"] == 4_204_544
    assert report["discovered"]["hbm_bytes"] == 2_639_872
    assert report["discovered"]["flops"] == 4_980_736


@pytest.mark.parametrize("trials, stop", [(0, "disabled"), (1, "trial_limit"), (512, "exhausted")])
def test_joint_extraction_replays_across_interfaces(
    capsys: pytest.CaptureFixture[str], trials: int, stop: str
) -> None:
    from proofline import discover_egraph_from_expr

    expr = "A @ (B @ C) + Softmax(A @ (B @ D))"
    tensors = {k: {"shape": [512 if k == "A" else 384, 384], "const": False} for k in "ABCD"}
    with use_config({"catalogs": {"algebra": {"egraph": {"max_joint_trials": trials}}}}):
        report = discover_egraph_from_expr(expr, tensors, "h100", dtype="bf16")
        assert report == _request(
            capsys, "discover", "expr", expr, "--tensors", json.dumps(tensors), "--gpu", "h100", "--dtype", "bf16"
        )
        assert report == dispatch(
            "proofline_discover",
            {"action": "expr", "expression": expr, "tensors": tensors, "gpu": "h100", "dtype": "bf16"},
        )
    stats = report["egraph_stats"]
    joint = stats["joint_search"]
    assert stats["saturation_fixed_point"] and not stats["node_limit_hit"]
    assert joint["stop"] == stop and joint["max_trials"] == trials
    assert joint["complete"] is (stop == "exhausted")
    assert joint["scored"] == joint["trials"] == min(9, trials)
    assert stats["selection_source"] == ("joint" if trials else "local")
    assert report["numerical_equivalence_witness"]["verified"] is True

    # Both DAGs are bandwidth-bound on this preset. Price the body and
    # the PDL chain, without rounding either to the printed nanoseconds.
    def pdl_us(traffic: int, kernels: int) -> float:
        per_kernel = traffic / 3350e9 * 1e6 / kernels
        return kernels * per_kernel + (1 + (kernels - 1) * (0.25 + 0.4 * 2))

    baseline = pdl_us(5_898_240, 6)
    assert report["baseline"]["wall_us"] == baseline
    assert report["baseline"]["stability"]["stable"]
    assert report["baseline"]["launch_mode"] == "pdl_cuda_graph_chain"
    for price in (report["baseline"], report["discovered"]):
        assert price["wall_us"] == (
            price["modeled_kernel_us"] * price["kernels"] + price["launch_overhead_us"]
        )
    assert len([t for t in report["baseline_dag"]["terms"] if t["op"] == "matmul"]) == 4
    assert report["discovered"]["wall_us"] == (pdl_us(5_210_112, 5) if trials else baseline)
    if trials:
        assert report["discovered"]["kernels"] == 5
        terms = report["selected_dag"]["terms"]
        products = [term for term in terms if term["op"] == "matmul"]
        assert len(products) == 3
        assert products[1]["inputs"][0] == products[2]["inputs"][0]


def test_monoid_lowering_switches_follow_active_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    expression: str = "x=sum_k(A[i,k]*B[j,k]); sum_j(exp(x)*C[j,d])/sum_j(exp(x))"
    base: tuple[str, ...] = (
        "discover",
        "monoid",
        expression,
        "--dims",
        "i=16,j=128,k=16,d=32",
        "--emit-triton",
    )
    args: dict[str, Any] = {
        "action": "monoid",
        "expression": expression,
        "dim_sizes": {"i": 16, "j": 128, "k": 16, "d": 32},
        "emit_triton": True,
    }
    flags: dict[str, bool] = {
        "verify_z3": False,
        "verify_cpu": False,
        "split_axis": False,
        "emit_backward_remat": False,
    }
    with use_config({"catalogs": {"monoids": {"policy": flags}}}):
        omitted: dict[str, Any] = _request(capsys, *base)
        assert omitted["z3_proof"] is omitted["cpu_parity"] is None
        assert omitted["triton_emit"]["code"] == dispatch("proofline_discover", args)["triton_emit"]["code"]
        assert omitted["triton_emit"]["split_axis_enabled"] is False
        assert omitted["triton_emit"]["backward_remat_emitted"] is False
        enabled: dict[str, Any] = _request(capsys, *base, "--split-axis", "--backward-remat")
        assert enabled["triton_emit"]["split_axis_enabled"] is True
        assert enabled["triton_emit"]["backward_remat_emitted"] is True


def test_graph_and_recurrence_policy_with_output_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flags: dict[str, bool] = {"eval_mode": False, "verify_numeric": False, "emit_scaffold": False}
    with use_config({"defaults": {"discovery_api": flags}}):
        base: tuple[str, ...] = ("discover", "egraph", "mla_decode")
        graph: dict[str, Any] = _request(capsys, *base)
        assert graph == dispatch("proofline_discover", {"action": "egraph", "preset": "mla_decode"})
        assert graph["eval_mode"] is False and graph["numerical_equivalence_witness"]["verified"] is None
        folded: dict[str, Any] = _request(capsys, *base, "--eval-mode", "--verify")
        assert folded["eval_mode"] and folded["numerical_equivalence_witness"]["verified"]
        assert _request(capsys, "discover", "semiring", "mamba2")["code"] is None
        output: Path = tmp_path / "scan.py"
        scaffold: dict[str, Any] = _request(capsys, "discover", "semiring", "mamba2", "--out", str(output))
        assert output.read_text(encoding="utf-8") == scaffold["code"]
