"""One SSA tree supplies arithmetic guards and physical source alternatives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.config import use_config
from proofline.hardware.constraints import compile_constraints
from proofline.source import SourceSession, compile_files, from_ir

Record = dict[str, Any]
_SOURCE: str = """import torch
class Projection(torch.nn.Module):
    def forward(self, x, a, b):
        return (x @ a) @ b
"""


def _function(report: Record) -> Record:
    (fn,) = report["optimization"]["functions"]
    return fn


def test_source_and_saved_plans_expose_the_same_guard(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(_SOURCE)
    query: Record = {
        "stage": "optimize",
        "entry": "Projection",
        "inputs": {"x": [256, 16], "a": [16, 256], "b": [256, 16]},
        "gpu": "h100",
        "backend": "torch",
        "semantics": "algebraic",
    }
    cache: SourceSession = SourceSession()
    initial: Record = _function(compile_files(path, session=cache, **query))
    assert initial["decisions"][0]["selected"] == "original"
    assert not initial["matrix_chains"][0]["apply"]
    query["chain_objective"] = "work"
    planned: Record = _function(compile_files(path, session=cache, **query))
    assert cache.stats["reused_linkage"] and not cache.reused_query
    assert planned["decisions"][0]["selected"] == "work"
    # Both cache entries own their assessments. A caller editing a converted
    # guard must neither affect the next hit nor overwrite the other policy.
    target: Record = {**query, "chain_objective": "target"}
    for opts, expected in ((query, planned), (target, initial), (query, planned)):
        replay: Record = _function(compile_files(path, session=cache, **opts))
        assert cache.reused_query and replay == expected
        replay["matrix_chains"][0]["steps"].clear()
        replay["matrix_chains"].clear()
    with pytest.raises(ValueError, match="unknown choice"):
        compile_files(
            path,
            session=cache,
            **query,
            profile={"choices": {planned["decisions"][0]["site"]: "not-a-tree"}},
        )
    assert _function(compile_files(path, session=cache, **target)) == initial
    assert cache.reused_query
    (tree,) = planned["matrix_chains"]
    assert tree["apply"]
    assert tree["term"] == planned["edits"][0]["before"][0]
    assert tree["location"]["line"] == 4 and tree["location"]["column"] == 15
    assert tree["shapes"] == list(query["inputs"].values())
    assert len(set(tree["operands"])) == 3
    assert list(map(tuple, tree["original_steps"])) == [(0, 1), (3, 2)]
    assert list(map(tuple, tree["steps"])) == [(1, 2), (0, 3)]
    assert tree["costs"]["flops_before"] == 4194304
    assert tree["costs"]["flops_after"] == 262144
    assert tree["costs"]["written_elements_after"] == 16 * 16 + 256 * 16
    image: Record = json.loads(json.dumps(compile_files(path)))
    path.unlink()
    query["constraints"] = compile_constraints(query.pop("gpu"))
    assert _function(from_ir(image, **query)) == planned
    original: Record = _function(
        from_ir(
            image,
            **query,
            profile={"choices": {planned["decisions"][0]["site"]: "original"}},
        )
    )
    assert not original["matrix_chains"][0]["apply"]
    assert not original["edits"]


def test_structural_policy_is_an_input_to_the_source_query(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(_SOURCE)
    image: Record = compile_files(path)
    query: Record = {
        "stage": "optimize",
        "entry": "Projection",
        "inputs": {"x": [2, 1], "a": [1, 2], "b": [2, 8]},
        "gpu": "h100",
        "backend": "torch",
        "semantics": "algebraic",
        "chain_objective": "work",
    }
    with use_config(
        {
            "catalogs": {
                "rewrites": {
                    "compact": {"extends": "default", "write_cost": 10.0},
                    "disabled": {"extends": "default", "enabled": []},
                }
            }
        }
    ):
        plain: Record = _function(from_ir(image, **query))["matrix_chains"][0]
        compact: Record = _function(from_ir(image, **query, rewrite_policy="compact"))[
            "matrix_chains"
        ][0]
        disabled: Record = _function(from_ir(image, **query, rewrite_policy="disabled"))
    assert plain["apply"] and plain["costs"]["score_after"] == 64
    assert not compact["apply"]
    assert compact["costs"]["score_after"] == compact["costs"]["score_before"] == 272
    assert not disabled["edits"]
    assert disabled["matrix_chains"][0]["reason"] == "disabled by rewrite policy"
    strict: Record = _function(from_ir(image, **{**query, "semantics": "exact"}))
    assert not strict["edits"] and not strict["matrix_chains"][0]["apply"]
    with pytest.raises(ValueError, match="chain_objective"):
        from_ir(image, **{**query, "chain_objective": "arbitrary"})


def test_published_work_plan_matches_static_and_symbolic_evaluation(
    tmp_path: Path,
) -> None:
    import runpy

    torch: Any = pytest.importorskip("torch")
    path: Path = tmp_path / "model.py"
    path.write_text(_SOURCE)
    query: Record = {
        "stage": "optimize",
        "entry": "Projection",
        "gpu": "h100",
        "backend": "torch",
        "semantics": "algebraic",
        "chain_objective": "work",
    }
    folder: Path = tmp_path / "fixed"
    planned: Record = compile_files(
        path,
        **query,
        inputs={"x": [256, 16], "a": [16, 256], "b": [256, 16]},
        emit_source=folder,
    )
    assert _function(planned)["matrix_chains"][0]["apply"]
    assert "x @ (a @ b)" in (folder / path.name).read_text()
    generator: Any = torch.Generator().manual_seed(327)
    for cost in (0.0, 10.0):
        with use_config({"catalogs": {"rewrites": {"default": {"write_cost": cost}}}}):
            folder = tmp_path / f"dynamic_{cost}"
            compile_files(path, **query, dispatch="adaptive", emit_source=folder)
        module: Any = runpy.run_path(str(folder / path.name))["Projection"]()
        for m, k, n, p in ((2, 1, 2, 8), (256, 16, 256, 16), (12, 12, 12, 12)):
            x: Any = torch.randn(m, k, generator=generator)
            a: Any = torch.randn(k, n, generator=generator)
            b: Any = torch.randn(n, p, generator=generator)
            lhs: float = m * n * (2 * (k + p) + cost)
            rhs: float = k * p * (2 * (m + n) + cost)
            expected: Any = (x @ a) @ b if lhs <= rhs else x @ (a @ b)
            torch.testing.assert_close(module(x, a, b), expected, atol=0.0, rtol=0.0)


def test_explicit_and_linked_slots_share_policy_and_costs(tmp_path: Path) -> None:
    from proofline.compiler.source_plans import Decision, matrix_chain

    path: Path = tmp_path / "model.py"
    source: str = _SOURCE.replace("(x @ a) @ b", "((x @ a) @ (b @ a)) @ b")
    path.write_text(source)
    model: Record = compile_files(path)
    for shape in ((96, 7, 64), (7, 64, 16), (5, 5, 5)):
        m, k, n = shape
        operands: list[tuple[int, int]] = [(m, k), (k, n), (n, k), (k, n), (n, k)]
        for cost in (0.0, 4.0):
            with use_config(
                {"catalogs": {"rewrites": {"default": {"write_cost": cost}}}}
            ):
                result: Record = from_ir(
                    model,
                    stage="optimize",
                    entry="Projection",
                    inputs={"x": [m, k], "a": [k, n], "b": [n, k]},
                    chain_objective="work",
                    semantics="algebraic",
                    gpu="h100",
                    backend="torch",
                )
                (tree,) = _function(result)["matrix_chains"]
                explicit: Decision = matrix_chain(
                    operands, tree["original_steps"], semantics="algebraic"
                )
            assert len(tree["operands"]) == 5
            assert tree["operands"][1:3] == tree["operands"][3:]
            assert tree["shapes"] == [list(pair) for pair in operands]
            assert explicit.apply == tree["apply"]
            assert explicit.reason == tree["reason"]
            assert explicit.steps == tuple(tree["steps"])
            assert explicit.costs == tree["costs"]
