# Inspect a Triton launch before benchmarking

Use the kernel symbol, not the model or the Python function that launches
it. Proofline imports the target to inspect its source; the module and its
dependencies must load on this host. The analysis itself runs on CPU.

For a JIT kernel `copy_kernel(x, y, n, BLOCK_SIZE: tl.constexpr)` in
`ops.py`, copying 1,000 elements at 256 elements per program takes four programs:

```bash
proofline lint-triton ops.py:copy_kernel --grid 4 --block BLOCK_SIZE=256 --gpu h100 --dtype fp32 --json
```

Reconstruct the actual launch. `--grid` counts programs per axis, e.g.
`16,8`; `--block` supplies tile metadata such as
`BLOCK_M=128,BLOCK_N=64,BLOCK_K=32`. Recompute the grid when varying a tile.

- Check `ast_counts` against the intended kernel. Inspect `warnings` by
  `code` and `severity` even on exit 0. For `TRITON-MASK`, check the last
  block: in this example 24 indices exceed the input. Masking the store
  alone still leaves the load exposed.
- `wave_efficiency` is a fill fraction across SM waves, distinct from
  resident warp occupancy. Compare `est_smem_kb` with `smem_limit_kb`;
  `binding` and `T_floor_us` describe a modeled limit in microseconds.

Read `symbolic_status` alongside `symbolic_findings`. For instruction-level
evidence use `proofline skill verify-ptx` with the compiled variant.

## Audit a detached kernel

After the saved projection example in `proofline skill compile`, inspect
one tile choice directly from the generated source. For the 256 × 64
output, a 16 × 16 tile at split-K 1 requires 64 programs:

```sh
proofline lint-triton kernels/kernel_0.py:proofline_gemm_kernel --static-source \
  --grid 64 --block BLOCK_M=16,BLOCK_N=16,BLOCK_K=16,GROUP_M=1,SPLIT_K=1 \
  --ir model.json --entry Projection --input x=256,128:bf16 --region 0 \
  --constraints gpu.json --dtype bf16 --json
```

`--static-source` reads a top-level function without importing the file.
Compare `tile_coverage.required_programs` with `launch_programs`. For an
actual launch, substitute its grid and block metadata.
