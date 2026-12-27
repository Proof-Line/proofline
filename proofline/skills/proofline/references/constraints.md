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
It can be used after removing the original overlay.

Compare `constraint_revision` with the saved revision. The device supplies
the allocation limits. The search policy, workload and optimization
objective belong to the question. Keep modeled costs distinct from timings.
