# Spatial domains — 2026-12-27, from a456365

The [scheduler](../cpp/src/kernels/schedule.cpp) and [native graph model](../cpp/src/kernels/spatial.cpp)
share the integer plane envelope, channel inversion, warp projection and
skyline. The previous default supplied 9 planes × 5 channel widths × 2 warp
counts, plus a separate ordered 5 × 4 adjoint grid. These are now independent
query restrictions, not a basis for generation. The [TOML contract and
equations](../docs/scheduling.md#spatial-halo-domains) apply to the callback
and to the blueprint; the latter also requires binary warp teams.

## What can be removed before scoring

* The resident-CTA budget is for *user* bytes, after the allocator's
  reservation, per-CTA ceiling and quantum. Every buffer has to hold the
  larger input/output extent along each axis, including a contracted dY.
  DAG propagation is monotone, so one failed width bounds subsequent rows.
  An arbitrary callback can specialize a scalar path and is not monotone;
  [the regression](../tests/scheduling/test_spatial_domain.py) makes the
  smallest width fail while its neighbor fits.
* For fixed register demand the only occupancy changes as storage grows
  occur at `capacity(limits, resident_ctas).shared_bytes`. For each such
  class the [warp projection](../cpp/src/kernels/spatial_domain.hpp) calls
  the authoritative allocator. Strictly higher occupancy and at least as
  many resident CTAs implies weakly better time and strictly better
  occupancy. Therefore the dominated team cannot be on the frontier.
  Equal occupancy alone does not justify dropping a team.
* At one exact objective triple all representatives share any future
  dominator. Keeping the first requested number of distinct tile
  representatives is enough to reconstruct the displayed frontier.
  The premeasured C++ query retains exact ties. The Python callback only
  retains node-coordinate dictionaries when a plane becomes the best.
* A merge's soft storage/halo preferences participate in ranking before
  the partitioner asks whether the selected tile fits. A failed query
  remains infeasible even when an unrelated minimum tile could execute.
* Forward fusion's register cap is not a hardware ceiling on the separate
  adjoint. The [joint advisor case](../tests/test_v19_backward_blueprint.py)
  has four rolled depthwise steps, a 128-register partition target and a
  160-register dX on a 255-register target. Applying the forward limit to dX
  suppressed all activation, overlap and tree-reduction advice despite
  valid physical plans. The blueprint keeps the warning and uses the
  allocator's grant to determine dX feasibility.

[NVIDIA's stencil example](https://developer.nvidia.com/blog/finite-difference-methods-cuda-cc-part-1/)
and [AN5D](https://arxiv.org/abs/2001.01473) motivate keeping the input
footprint distinct from useful output. The [Triton CUDAOptions warp
rule](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py)
is a backend restriction; it does not apply to a generic modeled CTA.

## Measurements

Linux x86-64, Intel Core i9-12900H, CPython 3.13.15, GCC 13.3 release build,
integration D3. Each row is the median of seven single-threaded CPU planning
calls after one warm-up; GPU names identify modeled targets, not physical
timings. Input: one 3×3 depthwise stencil, stride and dilation 1, shape
`[16,64,H,H]`, BF16, two buffers, 48 registers/thread and a 128-register
query cap. The callback provides `required=(h+2,w+2)`, area ratio
`(h+2)(w+2)/(hw)`, four one-element provenance maps and
`work=16*64*H*H*18`. The native variant uses one equivalent immutable
`SpatialModel` node and `forward([1])`. Compare coverage, not winner
identity, across the two different backend rules.

| Target | H | Planner | Fitting planes | Covered | Priced | Median ms |
|---|---:|---|---:|---:|---:|---:|
| T4 | 128 | callback | 16,374 | 5,779,264 | 425,120 | 12.245 |
| H100 | 128 | callback | 16,384 | 13,761,952 | 1,077,160 | 19.568 |
| T4 | 128 | Triton blueprint | 16,374 | 1,083,612 | 407,453 | 5.846 |
| H100 | 128 | Triton blueprint | 16,384 | 2,580,366 | 848,433 | 11.134 |
| T4 | 512 | callback | 59,426 | 9,842,176 | 648,322 | 37.277 |
| H100 | 512 | callback | 143,671 | 32,972,000 | 2,049,758 | 97.064 |
| T4 | 512 | Triton blueprint | 59,426 | 1,845,408 | 624,609 | 12.026 |
| H100 | 512 | Triton blueprint | 143,671 | 6,182,250 | 1,806,287 | 37.614 |

The [pinned blueprint replay](../tests/compiler/test_spatial_contract.py)
traces a 3×3 stride-2 depthwise convolution + ReLU at [2,4,9,13].
At 96 hardware threads and 1.5 KiB shared per SM, its forward/dX counts
were 148/488. With 2 KiB they were 228/720. Both counts are over legal
Triton teams of 1 and 2, while a generic query can use three warps.
The [C++ regression](../cpp/tests/kernels/spatial.cpp) also exercises
register rounding, a branched strided halo and a genuinely empty query.
