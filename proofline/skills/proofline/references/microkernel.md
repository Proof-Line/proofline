# Co-design extreme vendor- and generation-specific micro-kernels (Tool + Agent)

Use this workflow when pushing a custom operator (such as Stick-Breaking
Attention, FlashAttention/MLA variants, GLA/Decay Attention, Mamba-2 SSD,
or custom fused reductions/GEMMs) to the physical ceiling of specific GPU
or accelerator generations across vendors.

## Strict division of labor: Proofline vs. Agent

Do not ask Proofline to invent new backward calculus, and do not let an
agent guess hardware limits or occupancy cliffs by hand. Split the loop
strictly along this boundary:

| Layer | Owner | Concrete artifact |
|---|---|---|
| **L0 Physical envelope & Constraint IR** | **Proofline** | `proofline constraints`, `proofline forge microkernel --compare-gpus ...` |
| **L1 Mathematical & numerical identity** | **Agent + FP64 oracle** | Cancellation-free forward/backward recurrence (e.g. U-Scan/P-Scan), log-domain/sign-bit packing, atomic-free 2-pass backward, causal/monotonic early exit |
| **L2 Fragment-ownership micro-kernel** | **Agent guided by Proofline contract** | Vendor-native MMA/WGMMA/TCGEN05/MFMA/SIMDGroup body, register-only sub-warp scan, multi-stage async ring, warp-private transpose pad |
| **L3 Instruction, SFU & static gate** | **Proofline** | `proofline forge audit-kernel`, 0-SFU Estrin FMA (`sfu_approx`), `verify-ptx --perf --ptxas-log` |
| **L4 Parity, paired silicon & gap loop** | **Proofline** | `proofline locate-error`, `proofline bench` (L2-flushed A/B-B/A 95% CI, `det_diff == 0.0`), `proofline gap --ncu-csv --sass`, `autoopt` |

## Phase 0: Pin $A = Q(S, \Phi)$ on zero GPU

Both `forge microkernel` and `forge audit-kernel` share Proofline's unified
Dual-IR execution path (`A = Q(S, Phi)`). Pin the model once as **Semantic IR**
($S$: saved via `proofline source compile` or captured once from a live module
via `captured = engine.capture(model, inputs).semantic`) and swap only the
physical environment **Constraint IR** ($\Phi$):

```sh
# 1. Paired Dual-IR replay (same Semantic IR S across multiple vendors/generations)
proofline source compile path/to/model.py -o build/model.json
proofline constraints --gpu rtx5090_measured -o build/rtx5090.json

proofline forge microkernel stick_breaking \
  --ir build/model.json --entry AttentionBlock --region 0 \
  --input q=4,12,2048,64:bf16 --input k=4,12,2048,64:bf16 --input v=4,12,2048,64:bf16 \
  --constraints build/rtx5090.json --training --json

# 2. Multi-vendor matrix from one Semantic IR or explicit dimensions
proofline forge microkernel stick_breaking \
  --compare-gpus a100,rtx4090,rtx5090_measured,h100,b200,mi300x,mi355x,apple_m4_pro_measured \
  --dtype bf16 --head-dim 64 --q-len 2048 --phase training --json
```

In Python, the same query runs directly on `Engine(target).forge(model, ...)`:

```python
from pathlib import Path
import proofline as pl

model = pl.SemanticInput(Path("build/model.json"), entry="AttentionBlock")
plan_5090 = pl.Engine(Path("build/rtx5090.json"), "bf16").forge(
    model, action="microkernel", family="stick_breaking", region=0, training=True
)
plan_amd = pl.Engine("mi300x", "bf16").forge(
    model, action="microkernel", family="stick_breaking", region=0, training=True
)
assert plan_5090["semantic_revision"] == plan_amd["semantic_revision"]
assert plan_5090["constraint_revision"] != plan_amd["constraint_revision"]
```

Inspect `fragment_contract`, `best_schedule`, `pipeline_staging_comparison`,
`unit_us` (`mma` / `sfu` / `fma` / `hbm` / `sync_latency`), and `sfu_offload.code`
before writing a single kernel line.

## Phase 1 (Agent · L1): Invent & freeze the numerical oracle BEFORE writing PTX/HIP/Metal

Never touch PTX/HIP/Metal until the algorithm is proven stable in pure PyTorch FP64:

1. **Write a standalone pure-PyTorch FP64 reference** implementing the exact
   forward and backward recurrences (avoiding `D - S` tail cancellation,
   `1 - sigmoid(z)` saturation at `z >= 20`, and non-deterministic `atomicAdd`).
2. **Stress-test extreme regimes on CPU before touching any GPU**:
   - Large positive/negative logits (`z = +/-40`, `gamma` extremes).
   - Suffix/prefix cancellation traps (e.g. `(2^26, 0)` and `(0, +40)`).
   - Non-power-of-two `S`, unaligned tails, `int64` `doc_id` boundaries, and `NaN` propagation.
3. **Lock bit-determinism early**: prefer atomic-free 2-pass backward
   (`Pass 1: dQ/scalar grads + block checkpoints`, `Pass 2: dK/dV` with 1 CTA/K-block)
   so repeated runs satisfy `det_diff == 0.0`.

## Phase 2 (Agent · L2): Vendor & generation micro-kernel playbooks

Follow the `fragment_contract` and `generation_traps` emitted by
`proofline forge microkernel`. Never copy one architecture's assumptions
blindly onto another generation or vendor:

- **NVIDIA Volta / Turing (`sm70` / `sm75`)**:
  - No hardware BF16 MMA (`fp16` only) and no `cp.async`.
  - On `sm75` (T4, 64 KiB/SM, 32 warps/SM), 2-tuple `tl.associative_scan` at
    `64x64` spills registers; lock compact tiles (`BM=32, BN=64`) or move to native CUDA.
- **NVIDIA Ampere / Ada (`sm80` / `sm86` / `sm89`)**:
  - Use `mma.sync.aligned.m16n8k16` + XOR-swizzled `ldmatrix.x4{.trans}` + `cp.async.cg.shared.global` (16B).
  - Run intra-tile scans **directly in MMA C-fragment registers** via `width=4`
    `__shfl_down_sync` / `__shfl_up_sync` (0 SMEM scan barriers), and transpose
    backward tiles via a 1 KiB warp-private `swiz4` SMEM pad + `__syncwarp()`.
  - Differentiate `sm80` (164 KiB SMEM, 64 warps/SM, `sfu=0.125`) from
    `sm86/sm89` (100 KiB SMEM, 48 warps/SM, `sfu=0.0625`): do not leave an
    8 KiB single-buffered `smem_kv` stalling next-K fetches when 2-stage
    (16-32 KiB) fits with zero occupancy loss.
- **NVIDIA Hopper (`sm90a`)**:
  - Compile with `-arch=sm_90a`; upgrade to `TMA (cp.async.bulk.tensor)` +
    `mbarrier` + `wgmma.mma_async` + `setmaxnreg` producer/consumer warpgroups
    with a 3-4 stage ring inside 227 KiB/CTA SMEM.
  - Because `wgmma` doubles/triples MMA throughput while `sfu_fp32_ratio=0.0625`,
    offload smooth scalar chains (`log2_1p`, `sigmoid`, `silu`) to Estrin FMA.
- **NVIDIA Datacenter Blackwell (`sm100a` / B200 / B300)**:
  - Compile with `-arch=sm_100a`; `tcgen05.mma` writes accumulators into
    **256 KiB TMEM**, NOT the register file. Always issue `tcgen05.ld`
    (TMEM -> RMEM) before register-shuffle scans.
- **NVIDIA Consumer Blackwell (`sm120` / RTX 5090)**:
  - **TRAP**: `sm120` has `TMA` + FP4 `mma.sync.aligned.block_scale`, but
    **NO `wgmma`, NO `tcgen05`, and NO TMEM**. Cap SMEM at 99 KiB/CTA and
    48 warps/SM; pair 2-3 stage TMA/cp.async rings with `m16n8k16` + `width=4`
    shuffles and 0-SFU Estrin offload.
- **AMD CDNA3 (`gfx942` / MI300X) & CDNA4 (`gfx950` / MI355X)**:
  - **TRAP**: Wavefront size is **64** (not 32). Never port `0xffffffffu` or
    `lane & 31` masks; `v_mfma_f32_16x16x16/32` assigns **16 lanes per row**,
    so implement register scans with `ds_swizzle_b32` / `v_permlane16` / wave64 `__shfl`.
  - Use direct global-to-LDS DMA (`buffer_load_dwordx4 ... lds`) + `s_waitcnt`.
  - Respect CDNA3's 64 KiB LDS (32 banks, FNUZ FP8) vs CDNA4's 160 KiB LDS
    (64 banks, OCP FP8 / MXFP4).
- **Apple Silicon (Metal MSL >= 3.1)**:
  - Use `simdgroup_multiply_accumulate` (8x8) + `simd_prefix_exclusive_sum`
    within the 32 KiB threadgroup memory limit. Because `sfu_fp32_ratio=0.04`
    (25:1 ALU:SFU), use Proofline's `emit_metal_approx_expr` Estrin FMA offload.
- **Google TPU (Pallas) / Huawei Ascend (DaVinci) / Intel Xe-HPC**:
  - Align TPU tiles to 128 for MXU + deep VMEM DMA pipelines; overlap Ascend
    Cube and Vector units via explicit MTE2/MTE3 CV ping-pong double buffering;
    use SIMD16 subgroups + Large GRF on Intel Xe-HPC.

## Phase 3 (Proofline · L3): Static source, PTX & register-cliff gate

Run the static source auditor against the same $(S, \Phi)$ pair (or standalone
`--constraints`) on every candidate before compiling or benchmarking:

```sh
proofline forge audit-kernel path/to/kernel.cu \
  --ir build/model.json --region 0 --constraints build/rtx5090.json --training
```

Or in Python via `Engine.forge`:

```python
audit = pl.Engine(Path("build/rtx5090.json"), "bf16").forge(
    model, action="audit_kernel", source="path/to/kernel.cu", region=0, training=True
)
```

Fix every `ERROR` (ISA/wavefront/dtype illegality) and inspect every `HIGH`
finding:
- `SINGLE_BUFFERED_ASYNC_PIPELINE` -> move to 2-3 stage ring buffer.
- `LOW_PREC_FMA_BLOCKED_BY_RN_INTRINSICS` -> hoist constants & restore `FFMA`
  on BF16/FP16 paths (keep strict `__fmul_rn` only on IEEE FP32 paths).
- `SFU_INNER_LOOP_CONGESTION` -> evaluate the grid-tested `proofline_estrin_*`
  helper. Inspect domain, sample maximum and target rounding; check parity
  before replacing any branch. CPU grid replay is not an all-input proof.
- `HARDCODED_TILE_MISMATCH_VS_CONSTRAINT_IR` -> template `(BM, BN, HD, NUM_STAGES)`
  and dispatch per `Constraint IR` target.

Then compile PTX / CUBIN (`nvcc -ptx --ptxas-options=-v` or `hipcc`) and run
`proofline verify-ptx kernel.ptx --perf --ptxas-log build.log --gpu <target>`
to confirm zero local-memory spill (`LDL`/`STL`) and no register-cliff occupancy drop.

## Phase 4 (Proofline · L4): Parity-gated paired silicon verification

Promote a micro-kernel change **only** when all four gates pass on real hardware:

1. **Numerical parity & determinism**: max error within target tolerance vs
   the Phase 1 FP64 oracle + `proofline locate-error` clean + `det_diff == 0.0`.
2. **Paired L2-flushed timing**: `proofline bench` interleaved A/B-B/A with
   95% bootstrap CI strictly below `1.0` (noise or `< 1.15x` on high-complexity
   rewrites does not ship).
3. **Hardware counter reconciliation**: feed `ncu --csv` / `cuobjdump --dump-sass`
   (or `rocprof`) into `proofline gap` to confirm the bottleneck actually moved
   as predicted (e.g. `MUFU` stall or `long_scoreboard` dropped).
4. **Cross-generation regression check**: keep a dispatch table keyed by
   architecture (`sm80`, `sm86`, `sm89`, `sm90`, `sm100`, `sm120`, `cdna3`, `cdna4`)
   so tuning one generation never regresses another.
