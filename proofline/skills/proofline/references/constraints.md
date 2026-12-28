# Compile a physical environment independently of the model

Use the same device selector as the compiler: a preset, a device from a TOML
or JSON overlay, or a measured profile. Inspect the machine and then ask
a schedule question:

```sh
proofline constraints --gpu h100 -o build/target.json
proofline constraints --constraints build/target.json
proofline schedule gemm --constraints build/target.json \
  --m 256 --n 64 --k 1024 --dtype fp32 --json
```

With a configured target, run `proofline --config lab.toml constraints --gpu lab_h100`
to inspect the effective limits; add `-o FILE` to pin them. A saved environment
includes the resolved rates, ISA, allocation rules and memory facts.
It can be used after removing the original overlay. For a self-contained
example with both model and machine files see `proofline skill paired`.

Compare `constraint_revision` with the saved revision. The device supplies
the allocation limits. The search policy, workload and optimization
objective belong to the question. Keep modeled costs distinct from timings.

To retarget a saved semantic program, use the same physical artifact:

```sh
proofline source compile model.py -o build/model.json
proofline source optimize --from ir build/model.json --constraints build/target.json \
  --entry Projection --input x=256,1024:fp32 --input weight=1024,64:fp32 \
  --backend triton --semantics numerical --objective memory --diagnostics
```

Replace `Projection` and the inputs with the actual entry and workload.
Add `--project-root DIR --emit-source OUT` to publish against matching
sources. In JSON, inspect `optimization.target.constraint_revision`,
`physical_overrides` and the alternatives' `launches[].schedule`.
`--memory-budget` limits extra storage for this query. The physical
environment supplies per-block shared memory and device capacity.

For deployment planning, pair this device with a semantic image via
`proofline fit --from ir build/model.json --constraints build/target.json`.
Supply the entry and shapes above for a projection. See `proofline skill fit`
for decoder images, fleet sizes and prices.

## Capture an entire cluster environment

```sh
proofline constraints --gpu h100 --system -o build/site.json
proofline constraints --constraints build/site.json
proofline source compile --from llm llama3-8b -o build/decoder.json
proofline cluster serve --from ir build/decoder.json --constraints build/site.json \
  --world-size 24 --hourly-usd 2.8 --json
```

Use `--system --constraints build/target.json` in place of `--gpu h100
--system` to compose a site around an existing device image. Pick an overlay
with `--config`, or supply named `--topology`, `--storage` and `--reliability`
presets. The resulting `proofline.system.v1` document contains the device,
fabric, storage, failure and straggler assumptions, network response and
latency constants. Cluster size, price per rank, checkpoint mode and
interval, request mix and search space remain query inputs.

For cluster commands, compare `system_revision` to identify a change of site
and `constraint_revision` to isolate device changes. An explicit fabric or
failure-rate override creates a different effective system. Use a single
device image for per-device compilation and scheduling.
