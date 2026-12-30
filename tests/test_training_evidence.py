"""CPU-only bookkeeping checks. The records below are synthetic, never timings."""

from copy import deepcopy

import pytest

from benchmarks.community import training_evidence as evidence


def sample():
    run = {
        "version": "a",
        "nonce": "run1",
        "cpu": True,
        "seed": 10,
        "rounds": 4,
        "environment": {
            "started_utc": "yesterday",
            "benchmark_sha256": "script",
            "helper_sha256": "helper",
            "proofline_native_sha256": "native",
            "cpu_affinity": [1, 2],
            "workers": 2,
        },
    }
    run["run_id"] = evidence.run_id(run)
    case = {
        "identity": {"inputs": "X", "weights": {"w": "W"}},
        "sources": {"original": {"tree": {"model.py": "source"}}},
        "aliases": {"compile": "compile"},
        "input_shape": [1, 2],
        "regional_budget_bytes": 100,
    }
    case["case_id"] = evidence.case_id(run["run_id"], "stories", case)
    run["cases"] = {"stories": case}
    return run


def test_reuse_requires_an_unchanged_environment_and_revision():
    old = sample()
    current = deepcopy(old)
    current["environment"]["started_utc"] = "today"
    evidence.validate_resume(old, current)
    for key in ["seed", "version", "rounds", "cpu", *old["environment"]]:
        if key == "started_utc":
            continue
        changed = deepcopy(current)
        (changed if key in changed else changed["environment"])[key] = "different"
        with pytest.raises(ValueError):
            evidence.validate_resume(old, changed)
    del old["nonce"]
    with pytest.raises(ValueError):
        evidence.validate_resume(old, current)


def test_derivatives_require_run_model_route_inputs_and_offset_seed():
    run = sample()
    run["cpu"] = False
    run["run_id"] = evidence.run_id(run)
    case = run["cases"]["stories"]
    case["case_id"] = evidence.case_id(run["run_id"], "stories", case)
    point = {"case_id": case["case_id"], "route": "compile", "seed": 100010}
    data = {"compile": point}
    evidence.validate_probes(run, case, data)
    for field, changed in (("case_id", None), ("route", "other"), ("seed", 100007)):
        with pytest.raises(ValueError):
            evidence.validate_probes(run, case, {"compile": {**point, field: changed}})
    for published in ({}, {**case, "identity": {}}, sample()["cases"]["stories"]):
        with pytest.raises(ValueError):
            evidence.validate_probes(run, published, data)
    cpu = sample()
    with pytest.raises(ValueError):
        evidence.validate_probes(cpu, cpu["cases"]["stories"], {})


def test_cases_and_isolated_samples_are_not_portable_between_runs():
    run = sample()
    case = run["cases"]["stories"]
    row = {"case_id": case["case_id"], "route": "compile"}
    assert evidence.check_attachment(row, case, "compile") == row
    with pytest.raises(ValueError):
        evidence.check_attachment(row, case, "other")
    with pytest.raises(ValueError):
        evidence.check_attachment({}, {}, "compile")
    other = sample()
    other["nonce"] = "second"
    other["run_id"] = evidence.run_id(other)
    with pytest.raises(ValueError):
        evidence.validate_resume(other, run)
    for key in ("identity", "sources", "aliases", "input_shape", "regional_budget_bytes"):
        changed = deepcopy(case)
        changed[key] = {}
        changed["case_id"] = evidence.case_id(run["run_id"], "stories", changed)
        with pytest.raises(ValueError):
            evidence.check_attachment(row, changed, "compile")
    case["identity"]["inputs"] = "replaced"
    with pytest.raises(ValueError):
        evidence.validate_resume(run, sample())
