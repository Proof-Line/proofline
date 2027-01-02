"""Follow a problem from both IRs through the actual site query paths."""

from dataclasses import replace
from pathlib import Path

import pytest

import proofline as pl
from proofline.source import compile_files


@pytest.fixture
def model() -> pl.SemanticInput:
    path = Path(__file__).resolve().parents[2] / "examples/physical/model.py"
    return pl.SemanticInput(
        compile_files(path),
        entry="Projection",
        inputs=["x=T,1024:fp32", "weight=1024,64:fp32"],
    )


def test_one_precision_and_one_workspace_limit_across_handoffs(model) -> None:
    axes = pl.WorkloadAxes(prompt_len=256)
    study = pl.Engine("h100").study(
        model,
        region="matmul",
        domain=[axes],
        limits=pl.OptimizationLimits(max_workspace_bytes=0),
        budget=pl.SearchBudget(max_candidates=2, gpu_seconds=0),
    )
    expected = model.site_revision(0, "fp32", prompt_len=256)
    assert study.case().workload_revision == expected
    assert study.problem.domain == (expected,)
    with pl.use_config({"defaults": {"analysis": {"dtype": "bf16"}}}):
        search = study.discover()
        schedule = study.schedule()
        generated = study.forge()
        plan = study.autoopt()
    assert search["dtype"] == "fp32"
    assert schedule["region"]["dimensions"]["m"] == 256
    assert generated["code"]
    for report in (search, schedule, generated, plan):
        assert report["workload_revision"] == expected
        assert report["problem_revision"] == study.problem.revision
    assert schedule["domain"]["workspace_limit_bytes"] == 0
    assert generated["domain"]["workspace_limit_bytes"] == 0
    assert plan["spec"]["max_workspace_bytes"] == 0
    assert 0 < plan["n_surviving"] <= 2


@pytest.mark.parametrize(
    ("expression", "rows", "width"),
    [
        ("F.layer_norm(x, x.shape[-2:])", 3, 35),
        ("torch.softmax(x, dim=1)", 21, 5),
        ("torch.softmax(x, dim=-3)", 35, 3),
    ],
)
def test_discovery_and_scheduling_share_the_logical_reduction(
    tmp_path, expression, rows, width
) -> None:
    source = tmp_path / "reduce.py"
    source.write_text(
        f"""import torch
import torch.nn.functional as F

class Reduction(torch.nn.Module):
    def forward(self, x):
        return {expression}
""",
        encoding="utf-8",
    )
    model = pl.SemanticInput(
        compile_files(source), entry="Reduction", inputs=["x=3,5,7:fp32"]
    )
    study = pl.Engine("h100", "fp32").study(model, region=0)
    expected = {"num_rows": rows, "hidden_dim": width}
    assert study.discover(action="semiring")["dimensions"] == expected
    schedule = study.schedule()["region"]["dimensions"]
    assert {key: schedule[key] for key in expected} == expected


def test_multi_axis_reduction_does_not_imply_a_row_kernel() -> None:
    from proofline.host.regions import reduction_shape, region_dimensions

    site = {
        "name": "scores",
        "op": "logsumexp",
        "inputs": [{"role": "input", "shape": [3, 5, 7]}],
        "input_shapes": [[3, 5, 7]],
        "attributes": {"dim": "[0, -1]"},
    }
    assert reduction_shape(site) == (5, 21)
    assert region_dimensions(site, "reduction") is None
    site["attributes"]["dim"] = "[-1, 2]"
    with pytest.raises(ValueError, match="duplicate"):
        reduction_shape(site)


def test_study_checks_the_enclosing_graph_including_the_epilogue(model) -> None:
    study = pl.Engine("h100").study(
        model, region="matmul", domain=[pl.WorkloadAxes(prompt_len=256)]
    )
    execution = study.execution()
    assert execution.waves == ((0,), (1,))
    assert execution.region.at(0).shape == [256, 64]
    assert execution.region.at(1).name == "relu"
    with pytest.raises(ValueError, match="must follow"):
        study.execution(waves=[[0, 1]])


def test_domain_and_machine_identity_do_not_depend_on_case_order(model) -> None:
    small, large = pl.WorkloadAxes(prompt_len=3), pl.WorkloadAxes(prompt_len=64)
    engine = pl.Engine("h100", "bf16")
    cases = [small, large]
    study = engine.study(model, region=0, domain=cases)
    cases.clear()
    assert [case.axes for case in study.cases] == [small, large]
    assert (
        study.problem
        == engine.study(model, region="matmul", domain=[large, small]).problem
    )
    assert study.case(pl.WorkloadAxes(prompt_len=3, context_len=3)).dtype == "bf16"
    assert study.schedule(large)["region"]["dimensions"]["m"] == 64
    with pytest.raises(ValueError, match="Choose one"):
        study.schedule()
    with pytest.raises(ValueError, match="outside"):
        study.forge(pl.WorkloadAxes(prompt_len=4))
    with pytest.raises(ValueError, match="Duplicate"):
        engine.study(
            model,
            region=0,
            domain=[small, pl.WorkloadAxes(prompt_len=3, context_len=3)],
        )
    with pytest.raises(ValueError, match="Machine"):
        replace(study, engine=pl.Engine("h200"))
    with pytest.raises(ValueError, match="bound program"):
        replace(
            study, program=model.bind(inputs=["x=T,1024:bf16", "weight=1024,64:bf16"])
        )


def test_repricing_search_preserves_problem_but_changing_requirements_does_not(
    model,
) -> None:
    engine = pl.Engine("h100")
    problem = engine.study(model, region=0).problem
    paused = engine.study(model, region=0, budget=pl.SearchBudget(max_candidates=0))
    assert paused.problem.revision == problem.revision
    assert paused.problem.search_revision != problem.search_revision
    with pytest.raises(ValueError, match="budget"):
        paused.autoopt()
    for alternative in (
        replace(problem, objective="cost_usd"),
        replace(problem, limits=pl.OptimizationLimits(max_latency_us=1)),
        replace(problem, limits=pl.OptimizationLimits(max_live_intermediate_bytes=0)),
        replace(problem, semantics=pl.ObservationContract(rtol=1e-5)),
        engine.study(model, dtype="bf16", region=0).problem,
        engine.study(model, region=1).problem,
        pl.Engine("h200").study(model, region=0).problem,
    ):
        assert alternative.revision != problem.revision


def test_zero_logical_cap_allows_a_direct_matrix_product(model):
    study = pl.Engine("h100").study(
        model, region=0, limits=pl.OptimizationLimits(max_live_intermediate_bytes=0)
    )
    run = study.research(via="einsum", search_frontier=True)
    assert run.ids and not run.search_summary["storage_exclusions"]
    for key in run.ids:
        price = run.estimate(key)
        assert price["logical_storage"] == {"peak_bytes": 0, "limit_bytes": 0}
        assert price["workspace_bytes"] is None


def test_logical_peak_limit_is_additive_and_needs_its_own_evidence():
    from proofline.optimization.objectives import EntryCost

    problem = pl.OptimizationProblem(
        program_revision="model", domain=("case",), constraint_revision="cpu"
    )
    # The optional cap must not rename existing problems or research IDs.
    assert problem.revision == (
        "problem-v1:31da3842d65ca12260e9057209d23ffc16476a0abe096d0f70b2a1674ada68c9"
    )
    for bad in (True, -1, 1.5, float("inf")):
        with pytest.raises(ValueError, match="max_live_intermediate_bytes"):
            pl.OptimizationLimits(max_live_intermediate_bytes=bad)
    cap = pl.OptimizationLimits(max_live_intermediate_bytes=0)
    bounded = replace(problem, limits=cap)
    assert bounded.revision != problem.revision
    cost = EntryCost(latency_us=4, workspace_bytes=0)
    assert cost.assess(bounded)["exclusions"] == ["live_intermediate_unknown"]
    assert not cost.assess(bounded, logical_peak_bytes=0)["exclusions"]
    assert cost.assess(bounded, logical_peak_bytes=1)["exclusions"] == [
        "live_intermediate_above_limit"
    ]


@pytest.mark.parametrize(
    "field", ["max_trials", "max_candidates", "gpu_seconds", "cost_usd"]
)
@pytest.mark.parametrize("bad", [True, -1, float("inf"), float("nan")])
def test_invalid_budget_is_not_an_open_search(field, bad) -> None:
    with pytest.raises(ValueError, match=field):
        pl.SearchBudget(**{field: bad})
