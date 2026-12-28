# Proofline over MCP

Run `proofline mcp` as a stdio server. The server implements the [2024-11-05 MCP tool interface](https://modelcontextprotocol.io/specification/2024-11-05/server/tools). Each line below is one JSON-RPC request; the transport also supports Content-Length framing. The server writes protocol responses to stdout and redirects model and library output to stderr while handling tool calls.

## Select a device for the session

Save this **illustrative** device as `lab.toml`. It inherits the H100 profile, then changes two rates; the numbers are chosen for easy arithmetic rather than as calibration results.

```toml
[defaults.analysis]
gpu = "rpc_device"

[catalogs.devices.rpc_device]
extends = "h100"
F = 1e12
BW = 1e11
```

Connect a client to `proofline mcp --config lab.toml`, or run the following command and paste the request lines. For an installed checkout, `python -m proofline.cli mcp --config lab.toml` is equivalent.

```sh
proofline mcp --config lab.toml
```

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"lab","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"proofline_solve","arguments":{"program":{"inputs":{"m":[32,64]},"stages":[{"name":"mul","demand":{"compute":"2*m**3"}}]}}}}
```

The client receives `result.content[0].text` as a JSON string on a successful call. Parse this field once to get the same report as `proofline.engine.solve(program)`. Selected values for request 3:

| Row | Device | m | Compute demand (FLOP) | Modeled latency (s) |
| --- | --- | ---: | ---: | ---: |
| 0 | rpc_device | 32 | 65,536 | 6.5536e-8 |
| 1 | rpc_device | 64 | 524,288 | 5.24288e-7 |

This program requests only compute, so the latency is the work divided by the configured throughput. Add memory and dispatch demands explicitly when modeling those resources. To compare machines in one call, put `"device": ["rpc_device", "h100"]` alongside `inputs` and `stages`. An explicit device affects just this request. The next request inherits the active session defaults again.

## Send a physical environment with a request

Every [published tool family](../tests/commands/test_mcp_paired_stdio.py)
has a paired workflow. Supply the saved program in the [model field for the
operation](dual-ir.md#choose-a-query), and use `constraints` for the inline
physical image. Plan and cluster accept `proofline.system.v1` in that field
as well. Session-bound actions can inherit an existing saved machine.
For a comparison, bind each arm separately with `constraints_a` and
`constraints_b`. Choose one target source:

- `gpu` selects a preset or measured profile on the server.
- `constraints` carries a complete JSON object from the client. The server
  uses its rates, effective ISA, allocation limits and format aliases for this
  call, even when the server's catalog uses the same names differently.
- Omit both to use the configured default for that operation.

For example, generate this JSON-RPC line on the client and send it after
initialization. The client can also obtain the same object by parsing
`proofline constraints --gpu h100 --json` once.

```python
import json
import proofline as pl

target = pl.compile_constraints("h100")
arguments = {
    "family": "gemm", "dtype": "fp32",
    "m": 256, "n": 64, "k": 1024,
    "inspect": [32, 32, 32, 4],
    "constraints": target.to_dict(),
}
print(json.dumps({
    "jsonrpc": "2.0", "id": 5, "method": "tools/call",
    "params": {"name": "proofline_schedule", "arguments": arguments},
}, allow_nan=False))
```

Compare the returned `constraint_revision` with `target.revision()` and
inspect `domain.slice.stages` for the admissible pipeline depths. Reuse
the object across queries; shape, backend, search policy and workload
observations remain request inputs. The server validates the snapshot
with the same reader as CLI `--constraints`. A path or JSON-encoded string
in `constraints` produces a tool error. The [cross-frontend examples](../tests/commands/test_mcp_constraints.py)
compare the reports and compiled patches under conflicting catalogs.

For [deployment planning](serving.md#fit-two-saved-images), send
`proofline_fit` a Semantic IR document as `target` alongside `constraints`.
For example, the following arguments use two prices for the same device:

```python
arguments = {
    "target": pl.compile_serving_ir("llama3-8b"),
    "constraints": target.to_dict(), "num_gpus": 1, "hourly_usd": 2.80,
    "compare_gpus": [
        {"constraints": target.to_dict(), "hourly_usd": price}
        for price in (2.80, 1.40)
    ],
}
```

Read `slo.constraint_revision`, `quant_sweep`, `economics_comparison`,
`moe_offload` and `launch_configs`. An ordinary source entry accepts
`entry`, `inputs`, `members` and `bindings` just as in Python.

For GEMM, attention and row schedules and for Forge scaffolds, pass
`max_workspace_bytes` at the top level. Zero and omission are distinct
requests. The device capacity, caller ceiling and effective bound are
visible together in `domain`. AutoOpt accepts this field inside `spec`.
For [AutoLoop](experiments.md#budget-a-physical-schedule), a candidate can
set it inside `config` and the entire request can supply `memory_budget_mb`.
An evaluation budget of zero selects workspace-free launches.
`session_eval` defaults to the saved machine and precision; explicit target
and dtype assertions resolve against the checkpoint's physical identity
and format names. See the [cross-directory replay](../tests/commands/test_autoloop_constraints.py).

## Replay an inline semantic entry

On the client, the same arguments bind a graph check and a resource study.
The server receives the documents themselves, not paths into the client.

```python
import json
from pathlib import Path

program = json.loads(Path("projection.json").read_text())["program"]
machine = json.loads(Path("machine.json").read_text())
common = {
    "constraints": machine, "entry": "Projection", "dtype": "fp32",
    "inputs": {"x": {"shape": ["T", 1024], "dtype": "fp32"},
               "weight": {"shape": [1024, 64], "dtype": "fp32"}},
    "prompt_len": 256,
}
for i, (tool, field) in enumerate([("check", "target"), ("solve", "ir")], 11):
    print(json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call",
        "params": {"name": "proofline_" + tool, "arguments": {**common, field: program}}}))
```

Use [the two-file example](dual-ir.md#start-with-two-files) to produce
the inputs. Both responses identify the same definitions, binding,
workload and physical target. Select an operation by adding `region`
and a family to `proofline_schedule`. Use `proofline_reconcile` with a
`target` and a saved benchmark or trace to compare against observations.

## Plan, mutate and resume AutoOpt trials

Send a fresh `proofline_autoopt` query using the same `tools/call` envelope
as above. This client example uses a [custom bandwidth](../examples/physical_rows/low-bandwidth.toml)
for a four-row BF16 RMSNorm:

```python
import proofline as pl

target = pl.compile_constraints("h100", config="examples/physical_rows/low-bandwidth.toml")
query = {
    "spec": {"family": "reduction", "op_kind": "rmsnorm", "num_rows": 4, "hidden_dim": 16384},
    "dtype": "bf16",
    "constraints": target.to_dict(),
}
arguments = {"action": "plan", **query}
```

After decoding the result as `plan`, use the selected candidate's
`config` as `current_config`. For example, pass a diagnostic about
nondeterministic output to request a deterministic reduction:

```python
trial = next(row for row in plan["surviving_candidates"] if row["backend"] == "triton")
arguments = {
    "action": "mutate", **query,
    "current_config": trial["config"],
    "error_report": {"summary": {"primary_root_cause": "NONDETERMINISM_OR_RACE"}},
}
```

For a recognized row trial the tool prices the **current** geometry before
interpreting evidence. The example uses ten parts per row and 160 bytes
for FP32 partial sums. The two launches have a different modeled floor from
the single-owner alternative. `floor_us` explicitly overrides the estimate;
other operators use the configured AutoOpt default when omitted.

To keep a search across requests, send `{"action": "init", **query, "state_path": "rows.json"}`.
The server saves the environment with the workload and search policy.
Use `{"action": "next", "state_path": "rows.json"}` to obtain keyed trials.
Session-bound actions take the saved target, so omit both `gpu` and
`constraints`. Compare `constraint_revision` across status, proposal and
worker records. The [CLI and stdio tests](../tests/commands/test_autoopt_constraints.py)
show how to continue a session in either frontend after a catalog change.

## Publish optimized source on the server

With the checkout as the server's working directory, submit a trusted
factory selector and either or both output destinations:

```json
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"proofline_compile","arguments":{"target":"examples/source_export.py:DynamicProjection","input_spec":"256,16","gpu":"h100","dtype":"fp32","backend":"triton","semantics":"algebraic","specialize":"hybrid","emit_source":"build/mcp_projection","emit_patch":"build/mcp_projection.patch"}}}
```

The reply includes the plan ID, per-site decisions and artifact paths.
Paths belong to the server filesystem. The `profile` field takes a JSON
object with shape observations and costs. For training, set `mode` to
`training`, `objective` to `training-throughput` and `memory_budget_mb` to
a saved-activation budget in decimal MB. Follow the [replay guide](source-export.md)
to compare actual outputs and performance.

## Using catalogs and diagnosing errors

- Discover tools and their input schemas through `tools/list`. Schemas are built in the active configuration: for example, `proofline_check` advertises the configured default GPU, and `proofline_pareto` exposes the configured precision-cost families. Tool-specific defaults can override general analysis settings. Explicit arguments take precedence.
- Use `proofline_check` or `proofline_diff` with a target such as `@small_block` to invoke a recipe from `catalogs.targets`. Supplying `input_spec` overrides the recipe input. A PyTorch target imports application code and invokes its factory; `proofline_solve` accepts a declarative program object, not a path to a Python file.
- The `policy` argument to `proofline_schedule` names a search space in `catalogs.schedules` for GEMM or `catalogs.nongemm` for the other families. In a GEMM request with `use_z3: true`, the solver and certificate share this search space. `top_k` controls how many alternatives are displayed.
- Inspect JSON-RPC `error` first (e.g. unknown tool), then `result.isError`. A malformed program such as `"compute": "2*missing**3"` produces a tool error with the field path `stages.mul.demand.compute` and the unknown name `missing`. Correct the expression and send another request on the same connection. Error text may be plain text rather than a JSON report.
- A partial PyTorch graph returns structured diagnostics marked as a tool error. Check `ok` and `error` for single-model checks and `trace_errors` for comparisons. A completed comparison can separately fail its regression budget; use `gate_passed` for that decision.

See the [stdio, config, and parity tests](../tests/commands/test_mcp_applications.py) for executable examples of overriding a device, changing an input, and recovering from a failed request.
