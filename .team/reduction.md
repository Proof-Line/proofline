# Executable row partitions — 2026-12-27

Base a76ddaf; integrated D18 build. See [physical row derivation](derived-domains.md),
[allocator and trial projection](../cpp/src/kernels/reduction_search.cpp),
[host records](../proofline/scheduling/reduction.py) and
[Forge emitter](../proofline/compiler/forge/reduction.py).

## Protocols and authority

The analytical query (`any`) retains the four-word model for partials and
the two-statistic per-warp exchange. The one-owner shader query
(`streaming`) is also used for recurrent programs. The executable reduction
query (`triton`) includes exactly that one-owner loop plus contiguous
split-row protocols. Both shaders reuse one FP32 exchange slot per warp,
zero slots for a single warp. Their compiler budget is the quantized
per-team grant; both grids use the selected warp team and assembly limit.
Pointer width constrains instructions and cache fit independently of the
traffic price. The shader guard against sub-byte traffic hypotheses is
therefore about the actual pointer ABI.

For s shards over R rows, one owner needs zero partial bytes. Two grids
exchange R × s × W FP32 values in [row, field, shard] order:

| Pattern | Fields W | Stage-two owners |
|---|---|---|
| RMSNorm | sum of squares | R × s |
| Residual + RMSNorm + adjacent RoPE | sum of squares; U is a user-visible output | R × s |
| LayerNorm (centered) | mean, centered second moment M2 | R × s |
| Softmax | running maximum and denominator relative to it | R × s |
| Cross entropy | running maximum, denominator, target logit | R |

With B known usable VRAM bytes, the generator bounds s by floor(B / (4 W R))
before generating cuts. Whole-graph planning separately accounts for live
tensor allocations. An explicit split study keeps historical points and
reports workspace_cap_exceeded for otherwise legal launches. A live call
taller than its study batches rows through the same partial allocation.
The original launch_proofline_reduction tensor arguments and return values
remain the launcher ABI.

For each cut, the first grid reduces in increasing vector tiles. The next
grid walks increasing shard tiles, using a tree within each tile and at
most one statistic record per lane. It recomputes global statistics in
each output CTA for vector-valued rows. Scalar loss instead uses one
merge CTA per row. Distinct kernels enforce the global dependency. The
local LayerNorm update and merge combine central moments (compare
[PyTorch WelfordOps](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/SharedReduceOps.h)),
using counts inferred from cut endpoints. This avoids subtracting two
large near-equal moments. Exponential rows use the
[online normalizer](https://arxiv.org/abs/1805.02867); a finite exponent
origin for leading all-masked tiles prevents an empty local normalizer
from poisoning subsequent valid tiles. Empty trailing shards store the
identity and are masked during the merge. A loss target in a neighboring
shard can be present in the padded lane indices of an earlier CTA; its
contribution requires both index equality and the shard validity mask.

Trial identity includes num_warps, split_row, iteration_elements,
vector_elems and chunk_hidden_dim. The iteration extent can saturate at
the padded cut, so it alone is insufficient to identify a vector width.
resolve_reduction_trial intersects supplied coordinates with the same
native domain, including vector variants beyond the displayed shortlist.
A split edit without an explicit cut re-derives the partition. Manual
out-of-domain edits receive geometry without a synthetic price.

## Evidence

D18 H100 BF16 4 × 16384 study, bandwidth set to 1e12 B/s, all other
settings inherited. Each of the following launches used two warps and
128-element local iterations. With an explicit 67-register query, the
team grant and both emitted maxnreg directives were 64. See
[solver and live GPU regressions](../tests/compiler/test_reduction_forge.py),
[portfolio replay](../tests/compiler/test_row_trials.py) and
[native endpoints](../cpp/tests/kernels/reduction_search.cpp).

| Operation | Shards | Longest cut | Merge tile | Partial bytes |
|---|---:|---:|---:|---:|
| RMSNorm | 10 | 1640 | 16 | 160 |
| LayerNorm | 11 | 1490 | 16 | 352 |
| Softmax | 8 | 2048 | 8 | 256 |
| Cross entropy | 7 | 2342 | 8 | 336 |
| Residual + RMSNorm + RoPE | 19 | 864 | 32 | 304 |

The RMSNorm executable domain with 160 B available ends at ten shards;
159 B leaves at most nine. Its single-vector ten-shard edit has a
1639-element cut, while the two-wide winner has 1640. Combining the former
vector and latter cut is outside the derived domain. The analytical model
uses 640 B for its ten-shard record array; its endpoint is tested separately.

Real execution: RTX 3070 Ti Laptop, PyTorch 2.11.0+cu128, Triton 3.6.0,
torch seed 20261227, modeled environment above. The driver loaded each
generated Python module and compared against FP32 framework operations
cast to the output dtype. It exercised the five rows on 4 × 16384,
7 × 2, 3 × 491 and 2 × 39191 (even widths 490/39190 for paired rows).
The two small shapes used strided, offset input views. For exponential
rows, widths over 100 masked the first third with negative infinity; CE
targets occupied the last valid columns. Scenarios in order: base, forced
65 shards and one warp with a 67-register query, one-CTA one-warp edit,
13-way four-warp edit, 480 B of workspace, fast math, reduced accumulation,
and a four-byte BF16 traffic price. The 160 comparisons passed at
rtol=0.01/atol=5e-5, or 0.03/0.03 for reduced accumulation. All five
base scheduled shapes were bitwise equal. All logged images fit their
targets, used 15–64 registers and at most 16 dynamic shared bytes, and
reported zero spills. This validates execution and metadata rather than
predicting on-device latency from the bandwidth intervention.

An early kernel let independently aligned auxiliary weights or trigonometric
tables set a vector layout incompatible with ragged row stores. TTGIR
showed a convert_layout and 256–512 B of extra shared memory. Joining
the pair stores instead introduced up to 1 KiB for strided inputs.
The shipped JIT descriptor defers layout specialization for those auxiliary
pointers so row alignment determines the conversion-free layout. The
D18 replay saw no image above the reported shared-memory ceiling.

The archived analytical replay against the original wheel compared
1,640/1,640 records exactly after excluding only additive domain,
shared_bytes and workspace_bytes fields. See the [earlier matrix and
baseline](derived-domains.md) for shapes and targets.

## Per-query partial budget (D22, 2026-12-27)

From base 3297927 the physical capacity remains on the immutable target.
An optional max_workspace_bytes applies to the query cache, native cuts,
trial rebinding and live launcher batching. The effective limit is the
minimum of the two known bounds. Physical zero historically meant
unspecified; an explicit zero-byte request means workspace-free only.

For the H100 bandwidth intervention above, top_k=1 RMSNorm, D22 returned:

| Caller bytes | Feasible | Owners per row | Estimated µs |
|---:|---:|---:|---:|
| open | 1,688 | 10 | 2.000 |
| 64 | 94 | 4 | 2.706 |
| 63 | 71 | 3 | 3.607 |
| 0 | 24 | 1 | 6.554 |

With 63 physical bytes and a 64-byte query the winner still uses three
owners. Repeating the 64-byte query after the zero-byte query restored
the four-way plan without changing the target revision. On the RTX 3070 Ti
Laptop (same software and seed as above), launching seven live rows from
the four-row report allocated a single FP32 [4,1,4] partial tensor (64 B
logical payload). Output matched the FP32 RMS reference cast to BF16
bitwise. The zero-byte plan allocated no partial; peak BF16 difference
was 0.015625 within the same tolerance. See
[the focused projection regression](../tests/compiler/test_reduction_forge.py).
