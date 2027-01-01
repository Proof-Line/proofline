"""Reproduce AutoOpt plans, mutations and persisted trials from a clean worker."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

Record = dict[str, Any]
CLI: tuple[str, ...] = (sys.executable, "-E", "-s", "-m", "proofline.cli")
LOW: Path = (
    Path(__file__).resolve().parents[2] / "examples/physical_rows/low-bandwidth.toml"
)
SPEC: Record = {
    "family": "reduction",
    "op_kind": "rmsnorm",
    "num_rows": 4,
    "hidden_dim": 16384,
}
BASE: tuple[str, ...] = ("--constraints", "target.json", "--dtype", "bf16")
ROW: tuple[str, ...] = (*BASE, "--spec-json", json.dumps(SPEC))


def _cli(cwd: Path, *args: str, stdin: str | None = None) -> Record:
    output: str = subprocess.check_output(
        [*CLI, *args, "--json"], cwd=cwd, input=stdin, text=True
    )
    return json.loads(output)


def _server(cwd: Path, *calls: Record, errors: bool = False) -> list[Record]:
    requests: list[Record] = [
        {"id": 0, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"method": "notifications/initialized"},
        *(
            {
                "id": i,
                "method": "tools/call",
                "params": {"name": "proofline_autoopt", "arguments": args},
            }
            for i, args in enumerate(calls, start=1)
        ),
    ]
    payload: str = "".join(json.dumps({"jsonrpc": "2.0", **r}) + "\n" for r in requests)
    lines: list[str] = subprocess.check_output(
        [*CLI, "mcp"], cwd=cwd, text=True, input=payload
    ).splitlines()
    assert len(lines) == len(calls) + 1
    results: list[Record] = []
    for i, line in enumerate(lines[1:], start=1):
        response: Record = json.loads(line)
        assert response["id"] == i
        result: Record = response["result"]
        text: str = result["content"][0]["text"]
        assert result["isError"] is errors, text
        results.append({"error": text} if errors else json.loads(text))
    return results


@pytest.fixture
def snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Record:
    monkeypatch.delenv("PROOFLINE_CONFIG", raising=False)
    ir: Record = _cli(
        tmp_path,
        "--config",
        str(LOW),
        "constraints",
        "--gpu",
        "h100",
        "-o",
        "target.json",
    )
    (tmp_path / "proofline.toml").write_text(
        '[defaults.autoopt]\ngpu = "a100"\nfloor_us = 11.0\n'
        '[catalogs.devices.h100]\nBW = 8.0e12\nname = "Worker preset"\n',
        encoding="utf-8",
    )
    return ir


def test_model_trials_carry_the_same_shared_products_on_both_wires(
    tmp_path: Path, snapshot: Record
) -> None:
    spec: Record = {
        "mode": "egraph",
        "expr": "A @ (B @ C) + Softmax(A @ (B @ D))",
        "tensors": {k: {"shape": [512 if k == "A" else 384, 384]} for k in "ABCD"},
    }
    plan = _cli(tmp_path, "autoopt", "plan", *BASE, "--spec-json", json.dumps(spec))
    [remote] = _server(
        tmp_path, {"action": "plan", "constraints": snapshot, "spec": spec, "dtype": "bf16"}
    )
    assert plan == remote
    assert plan["constraint_revision"] == snapshot["revision"]
    witness = plan["discovery_summary"]["extraction_witness"]
    assert witness["verified"]
    assert plan["n_surviving"] == 2
    selected, baseline = plan["surviving_candidates"]
    assert selected["cost_basis"]["kernels"] == 5
    assert baseline["cost_basis"]["kernels"] == 6
    assert witness["selected_revision"] == selected["config"]["path_revision"]
    assert witness["reference_revision"] == baseline["config"]["path_revision"]


def test_autoopt_row_mutation_uses_selected_geometry(
    tmp_path: Path, snapshot: Record
) -> None:
    args: Record = {"constraints": snapshot, "spec": SPEC, "dtype": "bf16"}
    plan: Record = _cli(tmp_path, "autoopt", "plan", *ROW)
    assert plan["constraint_revision"] == snapshot["revision"]
    trial: Record = next(
        row for row in plan["surviving_candidates"] if row["backend"] == "triton"
    )
    cfg: Record = trial["config"]
    assert cfg["split_row"] == 10 and "SPLITS=10," in trial["code"]

    race: Record = {"summary": {"primary_root_cause": "NONDETERMINISM_OR_RACE"}}
    repair: Record = _cli(
        tmp_path,
        "autoopt",
        "mutate",
        *ROW,
        "--current-config",
        "-",
        "--measured-us",
        "15",
        "--error-json",
        json.dumps(race),
        stdin=json.dumps(cfg),
    )
    assert repair["mutated_config"]["split_row"] == 1
    assert repair["schedule_summary"]["workspace_bytes"] == 0
    single: Record = repair["mutated_config"]
    (tmp_path / "single.json").write_text(json.dumps(single), encoding="utf-8")
    hint: Record = {"wave_efficiency": 0.03}
    wave: Record = _cli(
        tmp_path,
        "autoopt",
        "mutate",
        *ROW,
        "--current-config",
        "single.json",
        "--measured-us",
        "12",
        "--schedule-hint",
        json.dumps(hint),
    )
    assert wave["config_signature"] == trial["config_signature"]
    assert wave["schedule_summary"]["workspace_bytes"] == 160
    # Each mutation has a different starting point. The evidence must be
    # interpreted with the launch count and floor of the original trial.
    for mutation, previous, count in ((repair, wave, 2), (wave, repair, 1)):
        launches: Record = mutation["forge_iteration"]["launch_plan"]
        assert (
            launches["kernel_exec_floor_us"]
            == previous["schedule_summary"]["est_effective_us"]
        )
        assert launches["num_kernels_in_chain"] == count
    (tmp_path / "target.json").unlink()
    remote_plan, remote_repair, remote_wave = _server(
        tmp_path,
        {**args, "action": "plan"},
        {
            **args,
            "action": "mutate",
            "current_config": cfg,
            "measured_us": 15,
            "error_report": race,
        },
        {
            **args,
            "action": "mutate",
            "current_config": single,
            "measured_us": 12,
            "schedule_hint": hint,
        },
    )
    assert (remote_plan, remote_repair, remote_wave) == (plan, repair, wave)


def test_autoopt_explicit_and_default_floors(tmp_path: Path, snapshot: Record) -> None:
    matrix: Record = {"family": "gemm", "m": 32, "n": 64, "k": 128}
    plan: Record = _cli(tmp_path, "autoopt", "plan", *ROW)
    cfg: Record = next(
        row["config"]
        for row in plan["surviving_candidates"]
        if row["backend"] == "triton"
    )
    for spec, config, override in ((SPEC, cfg, 8.25), (matrix, {}, None)):
        args: Record = {
            "action": "mutate",
            "spec": spec,
            "constraints": snapshot,
            "current_config": config,
            "dtype": "bf16",
        }
        cli: list[str] = [
            *BASE,
            "--spec-json",
            json.dumps(spec),
            "--current-config",
            json.dumps(config),
        ]
        if override is not None:
            args["floor_us"] = override
            cli.extend(["--floor-us", str(override)])
        result: Record = _cli(tmp_path, "autoopt", "mutate", *cli)
        assert result["forge_iteration"]["launch_plan"]["kernel_exec_floor_us"] == (
            override or 11.0
        )
        assert _server(tmp_path, args) == [result]


def test_autoopt_sessions_resume_both_ways(tmp_path: Path, snapshot: Record) -> None:
    first: Record = _cli(tmp_path, "autoopt", "init", "--state", "cli.json", *ROW)
    (tmp_path / "target.json").unlink()
    (second,) = _server(
        tmp_path,
        {
            "action": "init",
            "state_path": "rpc.json",
            "spec": SPEC,
            "dtype": "bf16",
            "constraints": snapshot,
        },
    )
    for report in (first, second):
        saved: Record = json.loads((tmp_path / report["state_path"]).read_bytes())
        assert saved["constraint_ir"] == snapshot
        assert report["constraint_revision"] == snapshot["revision"]
    # Move the worker to a single-CTA policy and a different device before
    # re-opening each session through the other frontend.
    (tmp_path / "proofline.toml").write_text(
        '[defaults.autoopt]\ngpu = "v100"\n[catalogs.nongemm.reduction]\nsplits = [1]\n',
        encoding="utf-8",
    )
    via_cli: Record = _cli(tmp_path, "autoopt", "next", "--state", "rpc.json")
    (via_rpc,) = _server(tmp_path, {"action": "next", "state_path": "cli.json"})
    for batch in (via_cli, via_rpc):
        assert batch["constraint_revision"] == snapshot["revision"]
        trial: Record = next(
            row for row in batch["proposed_candidates"] if row["backend"] == "triton"
        )
        assert trial["constraint_revision"] == snapshot["revision"]
        assert trial["config"]["split_row"] == 10 and "SPLITS=10," in trial["code"]
    # A resumed search must also generate *new* split geometries under
    # its original environment. Observations here are synthetic test data.
    observations: list[Record] = [
        {"trial_key": trial["trial_key"], "measured_us": 12 + i, "parity_passed": True}
        for i, trial in enumerate(via_rpc["proposed_candidates"])
    ]
    (accepted,) = _server(
        tmp_path,
        {"action": "observe", "state_path": "cli.json", "observations": observations},
    )
    assert accepted["accepted"] == len(observations)
    neighbors: Record = _cli(
        tmp_path, "autoopt", "next", "--state", "cli.json", "--batch-size", "6"
    )
    assert neighbors["explored_neighbor_ids"]
    assert any(
        row["config"]["split_row"] > 1 for row in neighbors["proposed_candidates"]
    )


def test_new_and_resumed_autoopt_target_rules(tmp_path: Path, snapshot: Record) -> None:
    actions: list[Record] = [
        {"action": "plan"},
        {"action": "init", "state_path": "bad.json"},
        {"action": "mutate", "current_config": {}},
    ]
    conflicts: list[Record] = [
        {**action, "spec": SPEC, "constraints": snapshot, "gpu": "h100"}
        for action in actions
    ]
    resumed: Record = {
        "action": "next",
        "state_path": "trial.json",
        "constraints": snapshot,
    }
    *rejected, bound = _server(tmp_path, *conflicts, resumed, errors=True)
    assert all("either gpu or constraints" in row["error"] for row in rejected)
    assert "unsupported argument" in bound["error"] and "constraints" in bound["error"]
    for task in actions:
        cli: list[str] = [*CLI, "autoopt", task["action"], *ROW, "--gpu", "h100"]
        if task["action"] == "init":
            cli.extend(["--state", "bad.json"])
        if task["action"] == "mutate":
            cli.extend(["--current-config", "{}"])
        result: subprocess.CompletedProcess[str] = subprocess.run(
            cli, cwd=tmp_path, text=True, capture_output=True, check=False
        )
        assert (
            result.returncode == 2
            and "--gpu" in result.stderr
            and "--constraints" in result.stderr
        )
    assert not (tmp_path / "bad.json").exists()
    resume: subprocess.CompletedProcess[str] = subprocess.run(
        [
            *CLI,
            "autoopt",
            "next",
            "--state",
            "trial.json",
            "--constraints",
            "target.json",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert resume.returncode == 2 and "--constraints" in resume.stderr


def test_autoopt_advertises_constraints_only_for_new_queries(snapshot: Record) -> None:
    from proofline.commands.mcp.autoopt import description

    jsonschema = pytest.importorskip("jsonschema")
    schema: Record = description()["inputSchema"]
    allowed: set[str] = {
        branch["if"]["properties"]["action"]["const"]
        for branch in schema["allOf"]
        if "constraints" in branch["then"]["properties"]
    }
    assert allowed == {"plan", "init", "mutate"}
    request: Record = {
        "action": "mutate",
        "spec": SPEC,
        "current_config": {},
        "constraints": snapshot,
    }
    jsonschema.validate(request, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**request, "gpu": "h100"}, schema)


def _projection() -> Record:
    from proofline.source import from_spec

    return from_spec(
        {
            "name": "project",
            "inputs": {"x": {"shape": ["B", "T", 32], "dtype": "bf16"}},
            "parameters": {"w": {"shape": [32, 64], "dtype": "bf16"}},
            "nodes": [{"name": "y", "op": "matmul", "inputs": ["x", "w"]}],
        }
    )


def test_dual_ir_plan_mutate_and_resume(tmp_path: Path, snapshot: Record) -> None:
    from proofline.commands.mcp.autoopt import description
    from proofline.compiler.op_autoopt import OperatorOptSession, auto_optimize_operator
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import SemanticInput

    image: Record = _projection()
    model: Path = tmp_path / "model.json"
    model.write_text(json.dumps(image), encoding="utf-8")
    selector: tuple[str, ...] = (
        "--ir",
        "model.json",
        "--constraints",
        "target.json",
        "--region",
        "matmul",
        "--batch-size",
        "2",
        "--prompt-len",
        "128",
    )
    query: Record = {
        "ir": image["program"],
        "constraints": snapshot,
        "region": "matmul",
        "batch_size": 2,
        "prompt_len": 128,
    }
    plan: Record = _cli(tmp_path, "autoopt", "plan", *selector)
    spec: Record = {
        "mode": "family",
        "family": "gemm",
        # A shared [K,N] RHS lets all B*T rows use the same launch.
        "batch": 1,
        "m": 256,
        "n": 64,
        "k": 32,
    }
    assert plan["spec"] == spec and plan["dtype"] == "bf16"
    assert plan["semantic_revision"] == SemanticInput(image).revision
    assert plan["constraint_revision"] == snapshot["revision"]
    assert plan["region_op"] == "matmul" and plan["scope"] == "standalone_kernel"
    target: ConstraintIR = ConstraintIR.from_dict(snapshot)
    direct: Record = auto_optimize_operator(
        model, target, region=0, batch_size=2, prompt_len=128
    )
    assert direct["spec"] == spec and direct["region"] == plan["region"]
    legacy: Record = auto_optimize_operator(spec, target, dtype="bf16")
    assert direct["surviving_candidates"] == legacy["surviving_candidates"]
    config: Record = next(
        c["config"] for c in plan["surviving_candidates"] if c.get("code")
    )
    mutation: Record = _cli(
        tmp_path, "autoopt", "mutate", *selector, "--current-config", json.dumps(config)
    )
    initial: Record = _cli(
        tmp_path, "autoopt", "init", *selector, "--state", "run.json"
    )
    model.unlink()
    (tmp_path / "target.json").unlink()
    remote, repaired, batch = _server(
        tmp_path,
        {**query, "action": "plan"},
        {**query, "action": "mutate", "current_config": config},
        {"action": "next", "state_path": "run.json", "batch_size": 1},
    )
    assert remote == plan and repaired == mutation
    trial: Record = batch["proposed_candidates"][0]
    for report in (initial, mutation, batch, trial):
        for key in (
            "region",
            "semantic_revision",
            "constraint_revision",
            "region_workload",
        ):
            assert report[key] == plan[key]
    session: OperatorOptSession = OperatorOptSession.load(tmp_path / "run.json")
    assert (
        session.state["semantic_ir"] == image
        and session.state["constraint_ir"] == snapshot
    )
    # Synthetic target-side observation, using the worker's original key.
    observation: Record = {
        "trial_key": trial["trial_key"],
        "measured_us": 11.0,
        "parity_passed": True,
    }
    with pytest.raises(ValueError, match="region"):
        session.observe([{**observation, "region": "another call"}])
    assert session.observe([observation])["accepted"] == 1
    assert (
        OperatorOptSession.load(tmp_path / "run.json").observe([observation])[
            "accepted"
        ]
        == 0
    )
    before = session.state_path.read_bytes()
    session.state["spec"]["n"] += 1
    with pytest.raises(ValueError, match="region"):
        session.save()
    assert session.state_path.read_bytes() == before
    # Simulate out-of-band corruption independently of the checked save path.
    session.state_path.write_text(json.dumps(session.state), encoding="utf-8")
    with pytest.raises(ValueError, match="region"):
        OperatorOptSession.load(tmp_path / "run.json")

    jsonschema = pytest.importorskip("jsonschema")
    schema: Record = description()["inputSchema"]
    jsonschema.validate({**query, "action": "plan"}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**query, "action": "plan", "spec": spec}, schema)


def test_dual_ir_decoder_equal_shapes_have_distinct_trial_revisions(
    tmp_path: Path,
) -> None:
    from proofline.compiler.op_autoopt import OperatorOptSession, auto_optimize_operator
    from proofline.serving.ir import compile_serving_ir

    image: Record = compile_serving_ir("llama3-8b")
    with pytest.raises(ValueError, match="Ambiguous"):
        auto_optimize_operator(image, "h100", family="gemm")
    trials: list[Record] = []
    for role in ("decoder.key", "decoder.value"):
        state: Path = tmp_path / f"{role}.json"
        session: OperatorOptSession = OperatorOptSession.create(
            state, image["program"], "h100", region=role, batch_size=2, prompt_len=16
        )
        assert session.state["spec"]["m"] == 32
        trial: Record = OperatorOptSession.load(state).request_batch(1)[
            "proposed_candidates"
        ][0]
        trials.append(trial)
    first, second = trials
    assert first["config"] == second["config"]
    assert first["region"] != second["region"]
    assert first["trial_key"]["revision"] != second["trial_key"]["revision"]


def test_semantic_benchmark_carries_the_selected_operator(tmp_path: Path) -> None:
    import runpy

    from proofline.compiler.op_autoopt import OperatorOptSession

    torch = pytest.importorskip("torch")
    session: OperatorOptSession = OperatorOptSession.create(
        tmp_path / "run.json", _projection(), "h100", prompt_len=4
    )
    candidate: Record = session.request_batch(1)["proposed_candidates"][0]
    harness: Path = tmp_path / "measure.py"
    harness.write_text(session.state["bench_harness_code"], encoding="utf-8")
    worker: Record = runpy.run_path(str(harness))
    assert worker["OPERATOR_SPEC"] == session.state["spec"]
    # Exercise the generated worker on CPU; its timing belongs to this CPU only.
    inputs: tuple[Any, Any] = (
        torch.randn(1, 4, 32, dtype=torch.bfloat16),
        torch.randn(32, 64, dtype=torch.bfloat16),
    )
    result: Record = worker["benchmark_candidate"](
        torch.matmul,
        lambda x, w: x @ w,
        inputs,
        trial_key=candidate["trial_key"],
        warmup=1,
        iters=3,
        l2_flush_mb=0,
    )
    assert result["parity_passed"] and result["measured_us"] > 0
    for key in ("semantic_revision", "constraint_revision", "region", "trial_key"):
        assert result[key] == candidate[key]


def test_preserve_unflattened_in_flight_trial(tmp_path: Path) -> None:
    """The original worker scheduled a shared matrix as B independent products."""
    from proofline.compiler.op_autoopt import OperatorOptSession, auto_optimize_operator
    from proofline.host.ir import SemanticInput

    subject = SemanticInput(_projection())
    axes: Record = {"batch_size": 2, "prompt_len": 128, "context_len": None}
    current = auto_optimize_operator(subject, "h100", region=0, **axes)
    path: Path = tmp_path / "legacy.json"
    old = OperatorOptSession.create(
        path, {**current["spec"], "batch": 2, "m": 128}, "h100", dtype="bf16"
    )
    for key in (
        "semantic_revision",
        "constraint_revision",
        "region",
        "region_op",
        "region_workload",
        "scope",
    ):
        old.state[key] = current[key]
    old.state.update(semantic_ir=subject.document, semantic_options=subject.options)
    old.save()
    proposal: Record = old.request_batch(1)["proposed_candidates"][0]
    resumed = OperatorOptSession.load(path)
    assert resumed.state["spec"]["batch"] == 2
    assert (
        resumed.observe(
            [
                {
                    "trial_key": proposal["trial_key"],
                    "measured_us": 3.0,
                    "parity_passed": True,
                }
            ]
        )["accepted"]
        == 1
    )
