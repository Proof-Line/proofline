# Forge scalar CUDA strip — 2026-12-27

[Emitter](../proofline/compiler/forge/cuda.py) · [GPU regression](../tests/compiler/test_forge_cuda.py)

D12 comparison isolates execution from pricing: both versions use the same
A10G Constraint IR, selected geometry and launch. The synchronous strip is
`BK × stages` wide; dynamic shared storage remains
`(BM + BN) × strip × sizeof(scalar)`. With an exactly factorizable team,
`min(BN,32)` columns form a thread row. Each thread reuses its A and B
fragments across a register outer product. Otherwise the flat owner
`tid + j × threads` retains the ceil-divided accumulator count. Both
paths zero-fill K tails and preserve FMA order.

Four-element packets require complete cooperative rounds, whole tiles,
aligned pitches and actual batch-adjusted pointers. All edges and
misaligned contiguous views use guarded scalar copies. Packet loads unroll
twice and their scalar fallback stays rolled to bound live addresses.
On the large BF16 case exploratory four-launch graph samples gave 2.71 ms
for the register tile alone, 2.23 ms with unrestricted packet loads (100
registers), and 2.18 ms with bounded loads (63 registers). The final paired
measurements below use the bounded version.

**Method.** RTX 3070 Ti Laptop, SM86, NVRTC 12.8.93, PyTorch 2.11.0+cu128.
Compile both sources with `--fmad=false` and explicit `fmaf`. Use contiguous
CUDA inputs `arange % 7 - 3` and `arange % 5 - 2` and compare every element
with FP32 torch.matmul cast to the output type (exact match for all cases).
Each CUDA graph replays ten identical launches over hot data. After a warm
replay and two discarded rounds, report median event time per launch over
nine paired rounds with shuffled variant order (seed 434). Both kernels fit
the target; every measured image reported zero local bytes. First three
cases cap CTA threads at 32/64/96 respectively, set sync stages to 3 and
request 67 registers (emitted 64). Otherwise 1024 threads and 99 KiB
per CTA unless noted. Measurements describe these generated scalar kernels,
not tensor-core GEMM or end-to-end application latency.

| dtype, [batch ×] M × N × K | BM × BN × BK, warps/stages | D12 µs | revised µs | speedup | registers before → after |
|---|---|---:|---:|---:|---:|
| bf16 3 × 77 × 137 × 231 | 8 × 32 × 8, 1/3 | 131.891 | 36.966 | 3.57× | 64 → 48 |
| fp32 3 × 77 × 137 × 231 | 16 × 32 × 8, 2/3 | 91.648 | 28.058 | 3.27× | 64 → 56 |
| fp16 3 × 77 × 137 × 231 | 8 × 32 × 8, 3/3 | 36.659 | 32.250 | 1.14× | 64 → 64 |
| fp32 128 × 128 × 1024 (2 KiB) | 8 × 16 × 1, 3/21 | 131.994 | 96.154 | 1.37× | 96 → 56 |
| bf16 256 × 64 × 1024 (16 KiB) | 16 × 16 × 1, 4/69 | 71.885 | 58.778 | 1.22× | 80 → 69 |
| fp32 256 × 64 × 1024 | 16 × 32 × 32, 8/2 | 70.656 | 33.792 | 2.09× | 94 → 52 |
| bf16 128 × 384 × 4096 | 16 × 16 × 1, 4/21 | 692.122 | 500.218 | 1.38× | 80 → 48 |
| fp16 512 × 512 × 512 | 32 × 128 × 64, 16/1 | 550.074 | 130.253 | 4.22× | 96 → 71 |
| fp32 512 × 512 × 512 | 32 × 128 × 32, 16/1 | 419.738 | 163.430 | 2.57× | 96 → 80 |
| fp16 16 × 16 × 65536 | 2 × 4 × 64, 1/10 | 1612.595 | 1084.723 | 1.49× | 86 → 54 |
| fp16 1 × 256 × 4096 | 1 × 4 × 1, 1/293 | 88.144 | 81.715 | 1.08× | 88 → 80 |
| bf16 256 × 4096 × 4096 | 32 × 64 × 64, 8/1 | 11503.104 | 2099.507 | 5.48× | 96 → 63 |
