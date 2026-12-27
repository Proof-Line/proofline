# Use an existing editor connection or drive stdio

For a single shell task use the ordinary CLI. For a client that already
speaks MCP, start `proofline mcp` in the project directory. Put any
`--config PATH` on that server invocation: the process holds one policy
snapshot. A shell agent can inspect the wire contract without installing
a client.

```sh
proofline mcp <<'RPC'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"editor","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"proofline_check","arguments":{"target":"llama3-8b","gpu":"h100","gen_len":128}}}
RPC
```

Send `tools/list` to discover supported tools and their `inputSchema`.
Use the advertised names, for example `input_spec` and `emit_source` for
`proofline_compile`. Match replies by request ID. Check `error` first,
then `result.isError`. Parse the successful tool's `result.content[0].text`
as JSON for the analysis report. Correct the arguments and retry in the
same session after a tool error. Diagnostics go to stderr.

For `proofline_compile` and `proofline_optimize`, send a live selector in
`target` with its matching lexical image in `source_ir`, or send just the
image in `target` for a detached query. A source export writes on the
server's filesystem. Return the resulting
paths and `plan_id`; use `proofline skill replay` for evidence from the package.

## Send the two images inline

With the files from `proofline skill paired`, generate a request line
for an initialized client:

```python
import json
from pathlib import Path

args = {
    "ir": json.loads(Path("model.json").read_text()),
    "constraints": json.loads(Path("gpu.json").read_text()),
    "entry": "Projection", "inputs": {"x": {"shape": [256, 128], "dtype": "bf16"}},
    "family": "gemm", "region": 0, "dtype": "bf16",
}
print(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                  "params": {"name": "proofline_schedule", "arguments": args}}))
```

Pass JSON objects rather than client paths. `constraints` replaces
`gpu`. Use the tool's semantic field: `target` for check, fit, plan and
compile; `model` for cluster; `ir` for schedule and solve; `baseline` and
`candidate` for paired measurements. A saved program can also travel as
its bare `program` member when source locations are unnecessary.
