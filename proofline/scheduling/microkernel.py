"""Cross-vendor, cross-generation hardware micro-kernel contract and squeeze planner.

Derives deterministic physical contracts from Proofline's Constraint IR across
NVIDIA (sm70..sm120), AMD (CDNA3/CDNA4), Apple Metal, Intel Xe-HPC, Google TPU,
Huawei Ascend DaVinci, Habana Gaudi3, and CPU targets:

1. Fragment ownership & register-only intra-tile scan topology (e.g. NVIDIA
   m16n8k16 width=4 __shfl vs Hopper wgmma vs Blackwell tcgen05 TMEM->RMEM vs
   AMD CDNA wave64 MFMA 16-lane ds_swizzle/bpermute vs Metal simdgroup).
2. Constraint-IR-driven multi-stage ring-buffer & tile inversion across SMEM/LDS/
   VMEM/UB limits, register occupancy cliffs, bank-conflict XOR swizzles, and
   backward checkpoint HBM traffic.
3. Per-tile four-unit cycle breakdown (MMA/Matrix vs SFU vs FMA vs HBM) with
   certified 0-SFU Estrin FMA offload synthesis via ``proofline.discovery.sfu_approx``.
4. Explicit Tool-vs-Agent responsibility boundary for co-design workflows
   (paired with ``proofline skill microkernel``).

All latency/cycle estimates are zero-GPU analytical bounds under stated hardware
models; runtime speedups require on-device paired benchmarking.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from proofline.discovery.sfu_approx import (
    emit_native_approx_expr,
    synthesize_scalar_approx,
)
from proofline.hardware.arch_specs import (
    ArchCapability,
    compute_littles_law_hiding,
    compute_sm_occupancy,
    device_smem_limit_kb,
    get_arch_capability,
)
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.host.ir import physical
from proofline.scheduling.causal_tiles import (
    _causal_qblock_kv_counts,
    _exact_causal_active_pairs,
    attention_grid,
)
from proofline.scheduling.layout_analyzer import analyze_smem_bank_conflicts
from proofline.scheduling.tight_bounds import (
    arch_resident_warps,
    estrin_critical_path_cycles,
    littles_law_effective_bw,
    microkernel_optimal_offload,
    occupancy_cliff_veto,
)

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR

MICROKERNEL_FAMILIES: tuple[str, ...] = (
    "stick_breaking",
    "flash_attention",
    "gla_decay",
    "mamba2_ssd",
    "gemm",
    "fused_reduction",
)


@dataclass(frozen=True, slots=True)
class _ArchMicrokernelProfile:
    arch: str
    vendor: str
    native_backend: str
    language_stack: str
    async_copy_primitive: str
    barrier_primitive: str
    matrix_instruction_family: str
    accumulator_location: str
    fragment_row_lanes: int
    scan_primitive: str
    transpose_scratch_strategy: str
    supported_low_dtypes: tuple[str, ...]
    triton_scan_spill_risk: str
    generation_traps: tuple[str, ...]
    recommended_stages_range: tuple[int, int]
    tile_bm_choices: tuple[int, ...]
    tile_bn_choices: tuple[int, ...]
    warps_choices: tuple[int, ...]


_PROFILES: dict[str, _ArchMicrokernelProfile] = {
    "sm70": _ArchMicrokernelProfile(
        arch="sm70",
        vendor="nvidia",
        native_backend="cuda",
        language_stack="CUDA C++ / PTX (sm_70)",
        async_copy_primitive="synchronous LDG->RMEM->STS (no cp.async)",
        barrier_primitive="__syncthreads()",
        matrix_instruction_family="mma.sync.aligned.m8n8k4 / wmma.m16n16k16 (FP16 only)",
        accumulator_location="register_file",
        fragment_row_lanes=4,
        scan_primitive="width=4 __shfl_up_sync / __shfl_down_sync in FP32 RF",
        transpose_scratch_strategy="warp-private padded SMEM tile + __syncwarp()",
        supported_low_dtypes=("fp16",),
        triton_scan_spill_risk="high",
        generation_traps=(
            "No hardware BF16 Tensor Core MMA on sm_70 (Volta); must use FP16 or FP32.",
            "No cp.async hardware DMA; double-buffering consumes extra registers for staging.",
        ),
        recommended_stages_range=(1, 2),
        tile_bm_choices=(32, 64),
        tile_bn_choices=(32, 64),
        warps_choices=(4, 8),
    ),
    "sm75": _ArchMicrokernelProfile(
        arch="sm75",
        vendor="nvidia",
        native_backend="cuda",
        language_stack="CUDA C++ / PTX (sm_75)",
        async_copy_primitive="synchronous LDG->RMEM->STS (no cp.async)",
        barrier_primitive="__syncthreads()",
        matrix_instruction_family="mma.sync.aligned.m16n8k8 (FP16) + ldmatrix.x4",
        accumulator_location="register_file",
        fragment_row_lanes=4,
        scan_primitive="width=4 __shfl_up_sync / __shfl_down_sync directly in MMA C-frag",
        transpose_scratch_strategy="warp-private XOR-swizzled SMEM pad + __syncwarp()",
        supported_low_dtypes=("fp16", "int8", "int4"),
        triton_scan_spill_risk="critical",
        generation_traps=(
            "64 KiB/SM hard SMEM cap and 32 warps/SM limit; 64x64 2-tuple Triton scans spill registers.",
            "No hardware BF16 Tensor Core MMA on sm_75 (Turing); use FP16 or FP32.",
            "No cp.async hardware DMA; keep staging compact to preserve >=2 CTAs/SM.",
        ),
        recommended_stages_range=(1, 2),
        tile_bm_choices=(32, 64),
        tile_bn_choices=(32, 64),
        warps_choices=(4,),
    ),
    "sm80": _ArchMicrokernelProfile(
        arch="sm80",
        vendor="nvidia",
        native_backend="cuda",
        language_stack="CUDA C++ / PTX (sm_80)",
        async_copy_primitive="cp.async.cg.shared.global (16B) + commit/wait_group",
        barrier_primitive="__syncthreads() (coalesced per ring slot)",
        matrix_instruction_family="mma.sync.aligned.m16n8k16 + ldmatrix.x4{.trans}",
        accumulator_location="register_file",
        fragment_row_lanes=4,
        scan_primitive="width=4 __shfl_up_sync / __shfl_down_sync directly in MMA C-frag (0 SMEM barriers)",
        transpose_scratch_strategy="1 KiB warp-private swiz4 SMEM pad + ldmatrix.x4.trans + __syncwarp()",
        supported_low_dtypes=("bf16", "fp16", "tf32", "int8"),
        triton_scan_spill_risk="high",
        generation_traps=(
            "164 KiB/SM SMEM (163 KiB/CTA) & 64 warps/SM: single-buffered 8 KiB SMEM wastes >90% SMEM headroom.",
            "2-stage or 3-stage cp.async K/V ring overlaps next-K fetch with current AV MMA at zero occupancy loss.",
            "sfu_fp32_ratio=0.125 (16 SFU/SM/clk): >=3 SFU ops/elem in inner loop competes directly with Tensor Core.",
        ),
        recommended_stages_range=(2, 4),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(32, 64),
        warps_choices=(4, 8),
    ),
    "sm86": _ArchMicrokernelProfile(
        arch="sm86",
        vendor="nvidia",
        native_backend="cuda",
        language_stack="CUDA C++ / PTX (sm_86)",
        async_copy_primitive="cp.async.cg.shared.global (16B) + commit/wait_group",
        barrier_primitive="__syncthreads() (coalesced per ring slot)",
        matrix_instruction_family="mma.sync.aligned.m16n8k16 + ldmatrix.x4{.trans}",
        accumulator_location="register_file",
        fragment_row_lanes=4,
        scan_primitive="width=4 __shfl_up_sync / __shfl_down_sync directly in MMA C-frag (0 SMEM barriers)",
        transpose_scratch_strategy="1 KiB warp-private swiz4 SMEM pad + ldmatrix.x4.trans + __syncwarp()",
        supported_low_dtypes=("bf16", "fp16", "tf32", "int8"),
        triton_scan_spill_risk="high",
        generation_traps=(
            "100 KiB/SM (99 KiB/CTA) & 48 warps/SM (tighter than A100 sm_80's 164 KiB / 64 warps).",
            "sfu_fp32_ratio=0.0625 (2x tighter than sm_80): SFU-heavy inner loops (ex2+lg2+rcp) bottleneck earlier.",
            "Prefer 2-stage cp.async ring (16-32 KiB) so 2-3 CTAs/SM fit inside 100 KiB SMEM.",
        ),
        recommended_stages_range=(2, 3),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(32, 64),
        warps_choices=(4, 8),
    ),
    "sm89": _ArchMicrokernelProfile(
        arch="sm89",
        vendor="nvidia",
        native_backend="cuda",
        language_stack="CUDA C++ / PTX (sm_89)",
        async_copy_primitive="cp.async.cg.shared.global (16B) + commit/wait_group",
        barrier_primitive="__syncthreads() (coalesced per ring slot)",
        matrix_instruction_family="mma.sync.aligned.m16n8k16 (BF16/FP16) / m16n8k32 (FP8) + ldmatrix.x4",
        accumulator_location="register_file",
        fragment_row_lanes=4,
        scan_primitive="width=4 __shfl_up_sync / __shfl_down_sync directly in MMA C-frag (0 SMEM barriers)",
        transpose_scratch_strategy="1 KiB warp-private swiz4 SMEM pad + ldmatrix.x4.trans + __syncwarp()",
        supported_low_dtypes=("bf16", "fp16", "tf32", "fp8", "fp8_e4m3", "fp8_e5m2", "int8"),
        triton_scan_spill_risk="high",
        generation_traps=(
            "100 KiB/SM & 48 warps/SM with 24 CTAs/SM and large L2 cache (48-72 MiB).",
            "sfu_fp32_ratio=0.0625: offload smooth SFU chains (log2(1+u), sigmoid) to Estrin FMA.",
        ),
        recommended_stages_range=(2, 3),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(32, 64),
        warps_choices=(4, 8),
    ),
    "sm90": _ArchMicrokernelProfile(
        arch="sm90",
        vendor="nvidia",
        native_backend="cuda",
        language_stack="CUDA C++ / PTX / CuTe (sm_90a)",
        async_copy_primitive="TMA cp.async.bulk.tensor + mbarrier.arrive.expect_tx",
        barrier_primitive="mbarrier.try_wait.parity + bar.sync (producer/consumer warpgroups)",
        matrix_instruction_family="wgmma.mma_async.m64nNk16 (sm_90a, 4-warp warpgroup)",
        accumulator_location="register_file",
        fragment_row_lanes=4,
        scan_primitive="width=4 __shfl_up_sync / __shfl_down_sync per warp in wgmma C-frag (0 SMEM barriers)",
        transpose_scratch_strategy="warpgroup SMEM swizzle + wgmma B-desc transpose (or warp swiz4 pad)",
        supported_low_dtypes=("bf16", "fp16", "tf32", "fp8", "fp8_e4m3", "fp8_e5m2", "int8"),
        triton_scan_spill_risk="medium",
        generation_traps=(
            "Requires -arch=sm_90a for wgmma.mma_async and setmaxnreg producer/consumer specialization.",
            "228 KiB/SM (227 KiB/CTA): 3-4 stage TMA ring + warp-group specialization hides both K and V latency.",
            "wgmma throughput is 2-3x sm_80 while sfu_fp32_ratio=0.0625: SFU becomes the #1 ceiling if un-offloaded.",
        ),
        recommended_stages_range=(2, 4),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(64, 128),
        warps_choices=(4, 8),
    ),
    "sm100": _ArchMicrokernelProfile(
        arch="sm100",
        vendor="nvidia",
        native_backend="cuda",
        language_stack="CUDA C++ / PTX / CuTe (sm_100a)",
        async_copy_primitive="TMA cp.async.bulk.tensor + 2CTA cluster multicast + mbarrier",
        barrier_primitive="mbarrier.try_wait.parity + tcgen05.commit",
        matrix_instruction_family="tcgen05.mma (sm_100a, m128n128k16 BF16 / k32 FP8 / k64 FP4) + 256 KiB TMEM",
        accumulator_location="tensor_memory_tmem",
        fragment_row_lanes=4,
        scan_primitive="tcgen05.ld (TMEM -> RMEM) followed by width=4 __shfl_up/down_sync (or VPU warp scan)",
        transpose_scratch_strategy="TMEM-resident accumulators + SMEM TMA descriptor transpose",
        supported_low_dtypes=("bf16", "fp16", "tf32", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "nvfp4", "mxfp4"),
        triton_scan_spill_risk="medium",
        generation_traps=(
            "CRITICAL: tcgen05.mma writes accumulators into 256 KiB TMEM, NOT RF — must issue tcgen05.ld before register shuffle scan.",
            "Requires -arch=sm_100a; do not reuse sm_90a wgmma code verbatim on B200/B300.",
            "Huge MMA-to-SFU gap: every un-offloaded SFU instruction stalls behind tcgen05; aggressively offload log2(1+u)/activations to Estrin FMA.",
        ),
        recommended_stages_range=(3, 5),
        tile_bm_choices=(128,),
        tile_bn_choices=(64, 128),
        warps_choices=(4, 8),
    ),
    "sm120": _ArchMicrokernelProfile(
        arch="sm120",
        vendor="nvidia",
        native_backend="cuda",
        language_stack="CUDA C++ / PTX (sm_120 / sm_120a)",
        async_copy_primitive="TMA cp.async.bulk.tensor (or cp.async.cg 16B/32B) + mbarrier",
        barrier_primitive="mbarrier.try_wait.parity or coalesced __syncthreads()",
        matrix_instruction_family="mma.sync.aligned.m16n8k16 (BF16/FP16) / m16n8k32 (FP8) / block_scale.m16n8k64 (FP4)",
        accumulator_location="register_file",
        fragment_row_lanes=4,
        scan_primitive="width=4 __shfl_up_sync / __shfl_down_sync directly in MMA C-frag (0 SMEM barriers)",
        transpose_scratch_strategy="1 KiB warp-private swiz4 SMEM pad + ldmatrix.x4.trans + __syncwarp()",
        supported_low_dtypes=("bf16", "fp16", "tf32", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "nvfp4", "mxfp4"),
        triton_scan_spill_risk="high",
        generation_traps=(
            "CRITICAL: RTX 5090 (sm_120) has TMA + FP4 MMA, but NO wgmma, NO tcgen05, and NO TMEM.",
            "100 KiB/SM (99 KiB/CTA opt-in) & 48 warps/SM with 96 MiB L2: keep 2-3 stage TMA/cp.async ring inside <=32-48 KiB/CTA.",
            "sfu_fp32_ratio=0.0625 while Tensor Core + 1.79 TB/s GDDR7 are fast: SFU + per-tile __syncthreads() dominate if unoptimized.",
        ),
        recommended_stages_range=(2, 3),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(32, 64),
        warps_choices=(4, 8),
    ),
    "cdna3": _ArchMicrokernelProfile(
        arch="cdna3",
        vendor="amd",
        native_backend="hip",
        language_stack="HIP / AMDGCN inline asm / Composable Kernel (gfx942)",
        async_copy_primitive="buffer_load_dwordx4 ... lds (direct global->LDS DMA) + s_waitcnt vmcnt",
        barrier_primitive="__builtin_amdgcn_s_barrier() + s_waitcnt lgkmcnt",
        matrix_instruction_family="v_mfma_f32_16x16x16_bf16 / v_mfma_f32_16x16x32_fp8_fp8 (wavefront=64)",
        accumulator_location="agpr_and_vgpr_unified_512",
        fragment_row_lanes=16,
        scan_primitive="wave64 16-lane cross-lane scan via ds_swizzle_b32 / v_permlane16 / __shfl (NOT warp32 width=4!)",
        transpose_scratch_strategy="LDS 32-bank XOR/pad swizzle (64 KiB/CU) + ds_read_b128",
        supported_low_dtypes=("bf16", "fp16", "fp8", "fp8_e4m3fnuz", "fp8_e5m2fnuz", "int8"),
        triton_scan_spill_risk="high",
        generation_traps=(
            "CRITICAL: AMD CDNA wavefront size is 64 (NOT 32); NVIDIA width=4 / mask 0xffffffffu shuffles break silently.",
            "CDNA3 uses FNUZ FP8 (e4m3fnuz/e5m2fnuz), NOT IEEE/OCP FP8.",
            "64 KiB LDS per CU (32 banks): size K/V ring carefully (2 stages at BN=32/64) and exploit 256 VGPR + 256 AGPR.",
        ),
        recommended_stages_range=(2, 2),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(32, 64),
        warps_choices=(4,),
    ),
    "cdna4": _ArchMicrokernelProfile(
        arch="cdna4",
        vendor="amd",
        native_backend="hip",
        language_stack="HIP / AMDGCN inline asm / Composable Kernel (gfx950)",
        async_copy_primitive="buffer_load_dwordx4 ... lds (direct global->LDS DMA) + s_waitcnt vmcnt",
        barrier_primitive="__builtin_amdgcn_s_barrier() + s_waitcnt lgkmcnt",
        matrix_instruction_family="v_mfma_f32_16x16x32_bf16 / v_mfma_scale_f32_16x16x128_f8f6f4 (wavefront=64)",
        accumulator_location="agpr_and_vgpr_unified_512",
        fragment_row_lanes=16,
        scan_primitive="wave64 16-lane cross-lane scan via ds_swizzle_b32 / v_permlane16 / __shfl",
        transpose_scratch_strategy="LDS 64-bank swizzle (160 KiB/CU) + ds_read_b128",
        supported_low_dtypes=("bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "mxfp4", "int8"),
        triton_scan_spill_risk="medium",
        generation_traps=(
            "160 KiB LDS & 64 banks (2.5x CDNA3): expand to 2-4 stage global->LDS ring and BN=64/128 tiles.",
            "CDNA4 switches from FNUZ FP8 to OCP FP8 + MXFP4; wave64 fragment ownership still requires 16-lane scan.",
        ),
        recommended_stages_range=(2, 4),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(64, 128),
        warps_choices=(4,),
    ),
    "apple": _ArchMicrokernelProfile(
        arch="apple",
        vendor="apple",
        native_backend="metal",
        language_stack="Metal Shading Language (MSL >= 3.1)",
        async_copy_primitive="staged threadgroup memory load (unified memory, 160 ns DRAM)",
        barrier_primitive="threadgroup_barrier(mem_flags::mem_threadgroup)",
        matrix_instruction_family="simdgroup_multiply_accumulate (8x8x8, simdgroup=32)",
        accumulator_location="simdgroup_matrix_registers",
        fragment_row_lanes=8,
        scan_primitive="simd_prefix_exclusive_sum / simd_shuffle_up/down across 32-lane simdgroup",
        transpose_scratch_strategy="threadgroup memory 16B-aligned tile (32 KiB hard cap)",
        supported_low_dtypes=("bf16", "fp16"),
        triton_scan_spill_risk="unsupported",
        generation_traps=(
            "32 KiB hard threadgroup memory limit per block: keep BN<=32 and 1-2 stages to fit Q/K/V.",
            "Very tight sfu_fp32_ratio=0.04 (25:1 ALU:SFU): Estrin FMA polynomial offload yields large gains.",
            "Unified memory eliminates PCIe transfer cost; optimize directly for memory bandwidth + register residency.",
        ),
        recommended_stages_range=(1, 2),
        tile_bm_choices=(32, 64),
        tile_bn_choices=(16, 32),
        warps_choices=(4,),
    ),
    "xe_hpc": _ArchMicrokernelProfile(
        arch="xe_hpc",
        vendor="intel",
        native_backend="sycl",
        language_stack="SYCL / ESIMD / OpenCL (Intel Xe-HPC XPU)",
        async_copy_primitive="2D block prefetch (lsc_prefetch_2d) -> 128 KiB SLM",
        barrier_primitive="sycl::group_barrier (SLM fence)",
        matrix_instruction_family="xmx_dpas_8x16x16 (SIMD16 subgroup)",
        accumulator_location="large_grf_256",
        fragment_row_lanes=16,
        scan_primitive="sub_group_shuffle_up/down across SIMD16 subgroup",
        transpose_scratch_strategy="SLM 128 KiB/Xe-core + 2D block transpose load",
        supported_low_dtypes=("bf16", "fp16", "tf32", "int8"),
        triton_scan_spill_risk="medium",
        generation_traps=(
            "Subgroup width is 16 (SIMD16), not 32 or 64; align BN multiples to 16.",
            "Use Large GRF mode (256 regs/thread) for attention/scan kernels with large accumulators.",
        ),
        recommended_stages_range=(2, 3),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(32, 64),
        warps_choices=(8, 16),
    ),
    "tpu": _ArchMicrokernelProfile(
        arch="tpu",
        vendor="google",
        native_backend="pallas",
        language_stack="JAX Pallas Mosaic (TPU XLA)",
        async_copy_primitive="async DMA -> 16 MiB VMEM (double/triple buffered pipeline)",
        barrier_primitive="pltpu.async_copy wait (hardware DMA semaphore)",
        matrix_instruction_family="MXU 128x128 systolic array (BF16/FP8) + 8x128 VPU",
        accumulator_location="vmem_and_vreg",
        fragment_row_lanes=128,
        scan_primitive="VPU lax.associative_scan / chunked 128x128 triangular matmul scan on MXU",
        transpose_scratch_strategy="VMEM native DMA transpose (zero bank-conflict manual swizzle)",
        supported_low_dtypes=("bf16", "fp8"),
        triton_scan_spill_risk="unsupported",
        generation_traps=(
            "All tile dimensions (BM, BN, HD) MUST align to 128 (or 8x128 sublanes) to avoid 50-75% MXU padding waste.",
            "16 MiB VMEM makes deep multi-stage DMA pipelining cheap; prefer large BM=128/256, BN=128/256 tiles.",
        ),
        recommended_stages_range=(2, 3),
        tile_bm_choices=(128, 256),
        tile_bn_choices=(128, 256),
        warps_choices=(1,),
    ),
    "huawei": _ArchMicrokernelProfile(
        arch="huawei",
        vendor="huawei",
        native_backend="ascendc",
        language_stack="Ascend C / BiSheng (DaVinci Cube+Vector)",
        async_copy_primitive="MTE2/MTE3 explicit ping-pong DMA (GM <-> L1/L0/UB, 256 KiB UB)",
        barrier_primitive="PipeBarrier / SetFlag-WaitFlag (Cube-Vector CV-pipeline)",
        matrix_instruction_family="DaVinci Cube 16x16x16 (BF16/FP16) + decoupled Vector unit",
        accumulator_location="l0c_and_ub",
        fragment_row_lanes=16,
        scan_primitive="Vector UB prefix/suffix scan overlapped with next Cube tile via CV-pipeline",
        transpose_scratch_strategy="Cube L0A/L0B fractal NZ layout + MTE1 hardware transpose",
        supported_low_dtypes=("bf16", "fp16", "int8"),
        triton_scan_spill_risk="unsupported",
        generation_traps=(
            "Cube (matmul) and Vector (scan/softplus) are physically separate pipelines; overlap them via CV ping-pong double buffering.",
            "256 KiB Unified Buffer (UB) hard cap: minimize intermediate FP32 UB tensors and keep BN aligned to 16.",
        ),
        recommended_stages_range=(2, 2),
        tile_bm_choices=(64, 128),
        tile_bn_choices=(64, 128),
        warps_choices=(1,),
    ),
    "gaudi3": _ArchMicrokernelProfile(
        arch="gaudi3",
        vendor="habana",
        native_backend="tpc_c",
        language_stack="TPC-C / SynapseAI (MME + TPC)",
        async_copy_primitive="DMA -> 1536 KiB SRAM double-buffered tiling",
        barrier_primitive="MME-TPC hardware sync event",
        matrix_instruction_family="MME 128x128 matrix engine + TPC VLIW vector core",
        accumulator_location="sram_and_vrf",
        fragment_row_lanes=64,
        scan_primitive="TPC VLIW vector scan overlapped with MME contraction",
        transpose_scratch_strategy="MME hardware descriptor transpose",
        supported_low_dtypes=("bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2"),
        triton_scan_spill_risk="unsupported",
        generation_traps=(
            "Align tiles to 128 for MME utilization; overlap TPC nonlinear scan with MME GEMMs.",
        ),
        recommended_stages_range=(2, 2),
        tile_bm_choices=(128,),
        tile_bn_choices=(128,),
        warps_choices=(1,),
    ),
    "cpu": _ArchMicrokernelProfile(
        arch="cpu",
        vendor="cpu",
        native_backend="cpp",
        language_stack="C++23 + AVX-512/AMX or ARM NEON/SVE",
        async_copy_primitive="hardware L1/L2 prefetch (_mm_prefetch)",
        barrier_primitive="OpenMP / std::barrier across cores",
        matrix_instruction_family="AVX-512 FMA / AMX TMUL / ARM SME",
        accumulator_location="vector_registers",
        fragment_row_lanes=16,
        scan_primitive="SIMD vector prefix scan + L1-resident blocking",
        transpose_scratch_strategy="L1 packed micro-panel",
        supported_low_dtypes=("bf16", "fp16", "fp32"),
        triton_scan_spill_risk="unsupported",
        generation_traps=("Block working set into L1/L2 cache; avoid cross-NUMA thread contention.",),
        recommended_stages_range=(1, 1),
        tile_bm_choices=(32, 64),
        tile_bn_choices=(32, 64),
        warps_choices=(1,),
    ),
}


@dataclass(frozen=True, slots=True)
class _FamilySpec:
    family: str
    has_intra_tile_scan: bool
    scan_kind: str
    fwd_gemms_per_tile: int
    bwd_gemms_per_tile: int
    fwd_sfu_ops_per_elem: float
    bwd_sfu_ops_per_elem: float
    fwd_fma_ops_per_elem: float
    bwd_fma_ops_per_elem: float
    sfu_offload_function: str | None
    sfu_offload_domain: tuple[float, float] | None
    sfu_offload_saved_fwd: float
    sfu_offload_saved_bwd: float
    bwd_passes: int
    checkpoint_bytes_per_q_per_kblock: int
    est_regs_fwd: int
    est_regs_bwd: int
    l1_agent_responsibilities: tuple[str, ...]
    l2_agent_responsibilities: tuple[str, ...]


_FAMILIES: dict[str, _FamilySpec] = {
    "stick_breaking": _FamilySpec(
        family="stick_breaking",
        has_intra_tile_scan=True,
        scan_kind="exclusive_suffix_log2_1mp + exclusive_prefix_alpha_u (cancellation-free)",
        fwd_gemms_per_tile=2,
        bwd_gemms_per_tile=5,  # QK, dOV, dQ, dK, dV across 2-pass atomic-free bwd
        fwd_sfu_ops_per_elem=3.0,  # ex2(-|z|) + lg2(1+u) + ex2(alpha)
        bwd_sfu_ops_per_elem=4.0,  # ex2(-|z|) + lg2(1+u) + rcp(1+u) + ex2(alpha)
        fwd_fma_ops_per_elem=6.0,
        bwd_fma_ops_per_elem=12.0,
        sfu_offload_function="log2_1p",
        sfu_offload_domain=(0.0, 1.0),
        sfu_offload_saved_fwd=1.0,
        sfu_offload_saved_bwd=1.0,
        bwd_passes=2,
        checkpoint_bytes_per_q_per_kblock=8,  # Log2RemBlk (4B) + PBlk/UBlk (4B)
        est_regs_fwd=96,
        est_regs_bwd=128,
        l1_agent_responsibilities=(
            "Derive/verify cancellation-free backward recurrence (U-Scan / P-Scan) immune to (2^26,0) & z=+40.",
            "Prove per-row causal early-exit & monotonic doc_id pruning bounds against pure-PyTorch FP64 oracle.",
            "Design compact sign-bit state packing (e.g. s_usp) and atomic-free 2-pass bit-deterministic backward.",
        ),
        l2_agent_responsibilities=(
            "Implement MMA C-fragment register-only sub-warp scan (__shfl / ds_swizzle / simd_prefix) with 0 SMEM scan barriers.",
            "Wire multi-stage async K/V ring buffer, coalesced barriers, warp-private transpose pad, and Proofline Estrin offload.",
        ),
    ),
    "flash_attention": _FamilySpec(
        family="flash_attention",
        has_intra_tile_scan=False,
        scan_kind="online_safe_softmax_max_sum_reduction",
        fwd_gemms_per_tile=2,
        bwd_gemms_per_tile=5,
        fwd_sfu_ops_per_elem=1.0,  # exp2(z - m) over (-inf, 0]; keep hardware ex2.approx or range-reduced 2^k*2^f
        bwd_sfu_ops_per_elem=1.0,  # exp2(z - lse)
        fwd_fma_ops_per_elem=4.0,
        bwd_fma_ops_per_elem=8.0,
        sfu_offload_function=None,
        sfu_offload_domain=None,
        sfu_offload_saved_fwd=0.0,
        sfu_offload_saved_bwd=0.0,
        bwd_passes=1,
        checkpoint_bytes_per_q_per_kblock=0,  # only O(S) LSE, not O(S * num_kb)
        est_regs_fwd=96,
        est_regs_bwd=128,
        l1_agent_responsibilities=(
            "Specify exact causal/sliding-window/doc mask, softcap, or MLA latent absorption contract + FP64 oracle.",
        ),
        l2_agent_responsibilities=(
            "Implement vendor-native MMA/WGMMA/TCGEN05/MFMA online softmax rescaling + async K/V ring pipeline.",
        ),
    ),
    "gla_decay": _FamilySpec(
        family="gla_decay",
        has_intra_tile_scan=True,
        scan_kind="multiplicative_log_decay_prefix_scan",
        fwd_gemms_per_tile=2,
        bwd_gemms_per_tile=5,
        fwd_sfu_ops_per_elem=2.0,  # sigmoid/log_decay + exp2
        bwd_sfu_ops_per_elem=2.0,
        fwd_fma_ops_per_elem=5.0,
        bwd_fma_ops_per_elem=10.0,
        sfu_offload_function="sigmoid",
        sfu_offload_domain=(-10.0, 10.0),
        sfu_offload_saved_fwd=1.0,
        sfu_offload_saved_bwd=1.0,
        bwd_passes=2,
        checkpoint_bytes_per_q_per_kblock=4,
        est_regs_fwd=96,
        est_regs_bwd=128,
        l1_agent_responsibilities=(
            "Derive numerically stable chunkwise log-decay + state-carry recurrence and FP64 gradient oracle.",
        ),
        l2_agent_responsibilities=(
            "Implement intra-chunk fragment scan + inter-chunk state handoff on target vendor ISA.",
        ),
    ),
    "mamba2_ssd": _FamilySpec(
        family="mamba2_ssd",
        has_intra_tile_scan=True,
        scan_kind="chunkwise_ssd_dual_intra_matmul_plus_inter_state_scan",
        fwd_gemms_per_tile=2,
        bwd_gemms_per_tile=4,
        fwd_sfu_ops_per_elem=1.0,
        bwd_sfu_ops_per_elem=1.0,
        fwd_fma_ops_per_elem=4.0,
        bwd_fma_ops_per_elem=8.0,
        sfu_offload_function=None,
        sfu_offload_domain=None,
        sfu_offload_saved_fwd=0.0,
        sfu_offload_saved_bwd=0.0,
        bwd_passes=1,
        checkpoint_bytes_per_q_per_kblock=0,
        est_regs_fwd=96,
        est_regs_bwd=120,
        l1_agent_responsibilities=(
            "Verify chunkwise SSD semiring associativity & FP64 inter-chunk boundary stability.",
        ),
        l2_agent_responsibilities=(
            "Implement chunkwise matmul + state-transition scan overlapped with async DMA staging.",
        ),
    ),
    "gemm": _FamilySpec(
        family="gemm",
        has_intra_tile_scan=False,
        scan_kind="none",
        fwd_gemms_per_tile=1,
        bwd_gemms_per_tile=2,
        fwd_sfu_ops_per_elem=0.0,
        bwd_sfu_ops_per_elem=0.0,
        fwd_fma_ops_per_elem=1.0,
        bwd_fma_ops_per_elem=1.0,
        sfu_offload_function=None,
        sfu_offload_domain=None,
        sfu_offload_saved_fwd=0.0,
        sfu_offload_saved_bwd=0.0,
        bwd_passes=1,
        checkpoint_bytes_per_q_per_kblock=0,
        est_regs_fwd=96,
        est_regs_bwd=96,
        l1_agent_responsibilities=("Define custom epilogue or fused quantization scale contract.",),
        l2_agent_responsibilities=("Implement multi-stage async A/B ring + XOR swizzle + epilogue fusion.",),
    ),
    "fused_reduction": _FamilySpec(
        family="fused_reduction",
        has_intra_tile_scan=False,
        scan_kind="warp_and_block_tree_reduction",
        fwd_gemms_per_tile=0,
        bwd_gemms_per_tile=0,
        fwd_sfu_ops_per_elem=1.0,
        bwd_sfu_ops_per_elem=1.0,
        fwd_fma_ops_per_elem=4.0,
        bwd_fma_ops_per_elem=6.0,
        sfu_offload_function="silu",
        sfu_offload_domain=(-10.0, 10.0),
        sfu_offload_saved_fwd=1.0,
        sfu_offload_saved_bwd=1.0,
        bwd_passes=1,
        checkpoint_bytes_per_q_per_kblock=0,
        est_regs_fwd=48,
        est_regs_bwd=64,
        l1_agent_responsibilities=("Define fused norm/activation/loss backward Jacobian + numerical contract.",),
        l2_agent_responsibilities=("Implement vectorized 16B/32B loads + persistent register/SMEM reduction.",),
    ),
}


def _arch_profile(cap: ArchCapability) -> _ArchMicrokernelProfile:
    key = cap.arch.lower()
    if key in _PROFILES:
        return _PROFILES[key]
    for prefix in ("sm120", "sm100", "sm90", "sm89", "sm86", "sm80", "sm75", "sm70", "cdna4", "cdna3"):
        if key.startswith(prefix):
            return _PROFILES[prefix]
    vendor = cap.vendor.lower()
    if vendor == "amd":
        return _PROFILES["cdna3"]
    if vendor == "apple":
        return _PROFILES["apple"]
    if vendor == "google":
        return _PROFILES["tpu"]
    if vendor == "huawei":
        return _PROFILES["huawei"]
    if vendor == "habana":
        return _PROFILES["gaudi3"]
    if vendor == "intel":
        return _PROFILES["xe_hpc"]
    if vendor == "cpu":
        return _PROFILES["cpu"]
    return _PROFILES["sm80"]


def _align_up(val: int, gran: int) -> int:
    if gran <= 1:
        return val
    return ((val + gran - 1) // gran) * gran


def _peak_mma_flops(ir: ConstraintIR, dev: GPU, dtype: str) -> float:
    """Peak tensor/matrix compute throughput in FLOP/s straight from ConstraintIR."""
    d = ir.canonical_format(dtype)
    try:
        rate = float(ir.profile.peak_flops(d))
        if math.isfinite(rate) and rate > 0.0:
            return rate
    except Exception:
        pass
    dl = d.lower()
    if dl in ("fp4", "nvfp4", "mxfp4") and getattr(dev, "F_fp4", None):
        return float(dev.F_fp4)
    if dl.startswith("fp8") and getattr(dev, "F_fp8", None):
        return float(dev.F_fp8)
    if dl == "fp32" and getattr(dev, "F_fp32", None):
        return float(dev.F_fp32)
    return max(1.0, float(dev.F))


def _peak_fp32_flops(ir: ConstraintIR, dev: GPU) -> float:
    """Peak FP32 ALU compute throughput in FLOP/s (2 FLOPs per FMA)."""
    try:
        rate = float(ir.profile.peak_flops("fp32"))
        if math.isfinite(rate) and rate > 0.0:
            return rate
    except Exception:
        pass
    f32 = getattr(dev, "F_fp32", None)
    if f32 and float(f32) > 0:
        return float(f32)
    return max(1.0, float(dev.F) * 0.25)


def _compute_smem_bytes(
    *,
    bm: int,
    bn: int,
    hd: int,
    elem_bytes: float,
    num_stages: int,
    num_warps: int,
    family: _FamilySpec,
    cap: ArchCapability,
    training: bool,
) -> int:
    if family.family == "fused_reduction":
        chunk_w = min(hd, 64 if elem_bytes >= 4.0 else 128)
        raw = math.ceil(bm * chunk_w * elem_bytes) + num_warps * 64
        return _align_up(raw + cap.smem_reserved_per_cta_bytes, cap.smem_alloc_granularity_bytes)
    if family.family == "gemm":
        bk = min(hd, 64 if elem_bytes <= 2.0 else 32)
        raw = math.ceil(num_stages * (bm + bn) * bk * elem_bytes)
        return _align_up(raw + cap.smem_reserved_per_cta_bytes, cap.smem_alloc_granularity_bytes)

    # Attention / scan families: K + V staged across `num_stages`, Q loaded once (can reuse stage-0 if stages==1)
    kv_ring = math.ceil(num_stages * 2 * bn * hd * elem_bytes)
    q_init = math.ceil(bm * hd * elem_bytes)
    main_buf = max(kv_ring, q_init)
    # 2-pass backward needs warp-private transpose pad + doc_id / warp-max scratch
    transpose_pad = math.ceil(num_warps * 16 * bn * elem_bytes) if (training and family.bwd_passes >= 2) else 0
    meta = bn * 8 + num_warps * 16 + 64
    raw = main_buf + transpose_pad + meta
    return _align_up(raw + cap.smem_reserved_per_cta_bytes, cap.smem_alloc_granularity_bytes)


def _swizzle_summary(bn: int, hd: int, elem_bytes: int, dev: GPU, cap: ArchCapability) -> dict[str, Any]:
    if cap.vendor in ("google", "huawei", "habana", "cpu"):
        return {
            "conflict_free": True,
            "strategy": "hardware_dma_or_cache_blocked",
            "desc": "hardware_managed",
        }
    vec_b = 16 if (hd * elem_bytes) >= 16 else max(4, elem_bytes)
    res = analyze_smem_bank_conflicts(
        max(1, bn),
        max(1, hd),
        max(1, elem_bytes),
        access_mode="col",
        vec_bytes=vec_b,
        device=dev,
    )
    swiz = res.get("xor_swizzle_fix")
    if isinstance(swiz, dict) and swiz.get("conflict_free"):
        cp = swiz.get("cute_params") or {}
        return {
            "conflict_free": True,
            "strategy": "xor_swizzle",
            "desc": f"Swizzle<{cp.get('B', 0)},{cp.get('M', 0)},{cp.get('S', 0)}>",
        }
    if res.get("conflict_free"):
        return {"conflict_free": True, "strategy": "natural", "desc": "none"}
    pad = res.get("padding_fix") or {}
    return {
        "conflict_free": bool(pad.get("conflict_free")),
        "strategy": "padding",
        "desc": f"pad+{int(pad.get('pad_elems') or 0)}e",
    }


@lru_cache(maxsize=64)
def _cached_estrin_with_cert(
    fn_name: str,
    domain: tuple[float, float],
    tol: float,
    max_degree: int = 7,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Cached Estrin-only scalar approximation + Lean minimax degree certificate lookup."""
    synth = synthesize_scalar_approx(
        fn_name,
        domain=domain,
        max_abs_err=tol,
        max_degree=max_degree,
        families=("estrin_poly",),
    )
    estrin = synth.get("best_by_family", {}).get("estrin_poly")
    cert_meta = synth.get("certified_min_degree")
    return (
        dict(estrin) if isinstance(estrin, dict) else None,
        dict(cert_meta) if isinstance(cert_meta, dict) else None,
    )


def _cached_estrin_approx(
    fn_name: str,
    domain: tuple[float, float],
    tol: float,
    max_degree: int = 7,
) -> dict[str, Any] | None:
    """Cached Estrin-only scalar approximation lookup (skips slow VarPro families)."""
    estrin, _ = _cached_estrin_with_cert(fn_name, domain, tol, max_degree)
    return estrin


def _synthesize_offload_bundle(
    spec: _FamilySpec,
    prof: _ArchMicrokernelProfile,
    dtype: str,
    max_abs_err: float | None,
    op_kind: str | None = None,
) -> tuple[dict[str, Any] | None, str, str | None, dict[str, Any] | None]:
    if spec.family == "fused_reduction":
        kind = (op_kind or "").strip().lower()
        if not any(tok in kind for tok in ("silu", "swiglu")):
            return None, "not_applicable", None, None
    if spec.sfu_offload_function is None or spec.sfu_offload_domain is None:
        return None, "not_applicable", None, None
    tol = max_abs_err
    if tol is None:
        d = dtype.lower()
        tol = 5e-5 if d in ("bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "nvfp4", "mxfp4") else 1e-6
    estrin, cert_meta = _cached_estrin_with_cert(
        spec.sfu_offload_function,
        spec.sfu_offload_domain,
        float(tol),
        7,
    )
    if not isinstance(estrin, dict):
        return None, "unavailable", None, None
    degree_p = int(estrin.get("degree_p", 0))
    estrin_crit_cycles = float(estrin_critical_path_cycles(degree_p, 4.0))
    scalar_fit: dict[str, Any] = {
        "function": spec.sfu_offload_function,
        "domain": list(spec.sfu_offload_domain),
        "degree_p": degree_p,
        "fma_count": int(estrin["fma_ops"]),
        "dep_depth": int(estrin["dep_depth"]),
        "estrin_critical_path_cycles": estrin_crit_cycles,
        "sfu_count": int(estrin["sfu_ops"]),
        "max_abs_err": float(estrin["max_abs_err"]),
        "target_max_abs_err": float(tol),
        "meets_eps": bool(estrin.get("meets_eps", False)),
        "certified_min_degree": cert_meta,
    }
    if not scalar_fit["meets_eps"]:
        err = scalar_fit["max_abs_err"]
        note = (
            f"SFU offload for '{spec.sfu_offload_function}' on {list(spec.sfu_offload_domain)} "
            f"rejected: best Estrin max_abs_err={err:.2e} exceeds tol={float(tol):.2e}; "
            "keeping hardware SFU."
        )
        return None, "rejected_tolerance", note, scalar_fit
    if prof.native_backend not in ("cuda", "hip", "metal", "triton"):
        note = (
            f"Scalar Estrin fit for '{spec.sfu_offload_function}' meets tol={float(tol):.2e} "
            f"(err={scalar_fit['max_abs_err']:.2e}), but no native code emitter exists for "
            f"backend '{prof.native_backend}'; keeping baseline SFU model."
        )
        return None, "unsupported_backend", note, scalar_fit
    emit_backend = prof.native_backend
    fn_name = f"proofline_estrin_{spec.sfu_offload_function}"
    code = emit_native_approx_expr(estrin, backend=emit_backend, var="u", fn_name=fn_name)
    return (
        {
            "function": spec.sfu_offload_function,
            "domain": list(spec.sfu_offload_domain),
            "backend": emit_backend,
            "fn_name": fn_name,
            "certified": True,
            "degree_p": degree_p,
            "fma_count": int(estrin["fma_ops"]),
            "dep_depth": int(estrin["dep_depth"]),
            "estrin_critical_path_cycles": estrin_crit_cycles,
            "certified_min_degree": cert_meta,
            "sfu_count": int(estrin["sfu_ops"]),
            "max_abs_err": float(estrin["max_abs_err"]),
            "target_max_abs_err": float(tol),
            "sfu_saved_fwd_per_elem": spec.sfu_offload_saved_fwd,
            "sfu_saved_bwd_per_elem": spec.sfu_offload_saved_bwd,
            "sfu_reduction_fwd_pct": round(
                100.0 * spec.sfu_offload_saved_fwd / max(spec.fwd_sfu_ops_per_elem, 1e-9), 1
            ),
            "sfu_reduction_bwd_pct": round(
                100.0 * spec.sfu_offload_saved_bwd / max(spec.bwd_sfu_ops_per_elem, 1e-9), 1
            ),
            "code": code,
        },
        "certified",
        None,
        scalar_fit,
    )


def plan_microkernel_squeeze(
    target: GPU | ConstraintIR | str,
    family: str = "stick_breaking",
    *,
    dtype: str = "bf16",
    batch: int = 4,
    num_heads: int = 12,
    q_len: int = 2048,
    kv_len: int | None = None,
    head_dim: int = 64,
    causal: bool = True,
    causal_alignment: str = "bottom_right",
    op_kind: str | None = None,
    training: bool = True,
    emit_sfu_offload: bool = True,
    sfu_max_abs_err: float | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Derive a cross-vendor, cross-generation hardware micro-kernel squeeze plan from Constraint IR."""
    fam_key = str(family).strip().lower()
    if fam_key not in _FAMILIES:
        raise ValueError(
            f"Unknown microkernel family {family!r}; expected one of {MICROKERNEL_FAMILIES}"
        )
    spec = _FAMILIES[fam_key]
    from proofline._utils import strict_bool, strict_int

    batch = strict_int(batch, "batch", min_val=1)
    num_heads = strict_int(num_heads, "num_heads", min_val=1)
    q_len = strict_int(q_len, "q_len", min_val=1)
    kv_l = q_len if kv_len is None else strict_int(kv_len, "kv_len", min_val=1)
    head_dim = strict_int(head_dim, "head_dim", min_val=1)
    strict_bool(causal, "causal")
    strict_bool(training, "training")
    top_k = strict_int(top_k, "top_k", min_val=1, max_val=32)
    if causal_alignment not in ("top_left", "bottom_right"):
        raise ValueError("causal_alignment must be 'top_left' or 'bottom_right'")
    d_str = str(dtype).strip().lower()
    eb_f = max(0.125, float(dtype_bytes(d_str)))
    swizzle_eb = max(1, math.ceil(eb_f))

    with physical(target) as bound:
        dev: GPU = bound.gpu
        ir: ConstraintIR = bound.constraints
        cap: ArchCapability = get_arch_capability(ir)
        identity: dict[str, Any] = bound.identity()

    prof = _arch_profile(cap)
    smem_cap_kb = float(device_smem_limit_kb(ir))
    smem_cap_bytes = int(smem_cap_kb * 1024)
    mma_info = cap.mma_atom_info(d_str)
    dtype_warnings: list[str] = []
    if d_str in ("bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "nvfp4", "mxfp4"):
        if d_str not in prof.supported_low_dtypes:
            dtype_warnings.append(
                f"dtype '{d_str}' is not natively supported by {cap.arch} Tensor/Matrix units "
                f"(supported low-precision: {', '.join(prof.supported_low_dtypes)})."
            )
    if cap.arch == "cdna3" and d_str in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        dtype_warnings.append(
            "AMD CDNA3 (gfx942) implements FNUZ FP8 (e4m3fnuz/e5m2fnuz), not OCP FP8; adjust scale/range."
        )

    f_mma = _peak_mma_flops(ir, dev, d_str)  # FLOP/s (SI)
    f_fp32 = _peak_fp32_flops(ir, dev)  # FP32 FLOP/s (2 FLOP/FMA)
    fma_rate = f_fp32 * 0.5  # FMA ops/s
    dev_sfu = getattr(dev, "F_sfu", None)
    sfu_rate = (
        float(dev_sfu)
        if (dev_sfu is not None and math.isfinite(float(dev_sfu)) and float(dev_sfu) > 0.0)
        else fma_rate * float(cap.sfu_fp32_ratio)
    )
    bw_bytes_s = max(1.0, float(ir.profile.bandwidth()))
    sm_count = max(1, int(getattr(dev, "sm_count", 1) or 1))
    effective_causal = bool(causal) if fam_key not in ("gemm", "fused_reduction") else False
    logical_pairs_per_head: int | None = None
    if fam_key == "fused_reduction":
        active_elems = float(batch) * float(num_heads) * float(q_len) * float(head_dim)
    elif fam_key == "gemm":
        active_elems = float(batch) * float(num_heads) * float(q_len) * float(kv_l)
    else:
        logical_pairs_per_head, _ = _exact_causal_active_pairs(
            q_len, kv_l, effective_causal, causal_alignment
        )
        active_elems = float(batch) * float(num_heads) * float(logical_pairs_per_head)
    gemm_bk = min(int(head_dim), 64 if eb_f <= 2.0 else 32) if fam_key == "gemm" else None

    if emit_sfu_offload:
        offload, offload_status, offload_note, scalar_fit = _synthesize_offload_bundle(
            spec, prof, d_str, sfu_max_abs_err, op_kind=op_kind
        )
    else:
        offload, offload_status, offload_note, scalar_fit = None, "disabled", None, None
    offload_applied = offload is not None
    offload_fma_cost = float(offload["fma_count"]) if offload_applied else 0.0

    # Enumerate physical tile x warp x stage domain
    min_st, max_st = prof.recommended_stages_range
    stage_choices = tuple(sorted({1, *range(min_st, max_st + 1)}))
    candidates: list[dict[str, Any]] = []
    rejections: dict[str, int] = {}

    for bm in prof.tile_bm_choices:
        for bn in prof.tile_bn_choices:
            if cap.mxu_min_dim > 0 and (bm % cap.mxu_min_dim != 0 or bn % cap.mxu_min_dim != 0):
                rejections["mxu_alignment"] = rejections.get("mxu_alignment", 0) + 1
                continue
            for num_warps in prof.warps_choices:
                threads = num_warps * cap.warp_size
                if threads > cap.max_threads_per_cta:
                    rejections["max_threads_per_cta"] = rejections.get("max_threads_per_cta", 0) + 1
                    continue
                for num_stages in stage_choices:
                    smem_b = _compute_smem_bytes(
                        bm=bm,
                        bn=bn,
                        hd=head_dim,
                        elem_bytes=eb_f,
                        num_stages=num_stages,
                        num_warps=num_warps,
                        family=spec,
                        cap=cap,
                        training=training,
                    )
                    if smem_b > smem_cap_bytes:
                        rejections["smem_exceeds_cta_cap"] = (
                            rejections.get("smem_exceeds_cta_cap", 0) + 1
                        )
                        continue
                    est_regs = spec.est_regs_bwd if training else spec.est_regs_fwd
                    # Larger tiles add accumulator register pressure unless TMEM absorbs accumulators
                    if not cap.has_tmem and (bm * bn) >= 8192 and spec.fwd_gemms_per_tile > 0:
                        est_regs = min(cap.max_regs_per_thread_hw, est_regs + 32)
                    if head_dim >= 128 and not cap.has_tmem and spec.fwd_gemms_per_tile > 0:
                        est_regs = min(cap.max_regs_per_thread_hw, est_regs + 32)

                    if cap.occupancy_model_supported:
                        occ = compute_sm_occupancy(
                            regs_per_thread=est_regs,
                            threads_per_cta=threads,
                            smem_bytes_per_cta=smem_b,
                            device=ir,
                        )
                        active_ctas = int(occ["resident_ctas_per_sm"] or 0)
                        occ_pct = float(occ["occupancy_pct"] or 0.0)
                        occ_limiter = str(occ["limiting_resource"])
                        if active_ctas <= 0 or occ.get("infeasible"):
                            rejections["zero_occupancy"] = rejections.get("zero_occupancy", 0) + 1
                            continue
                    else:
                        active_ctas = max(1, min(cap.max_ctas_per_sm, smem_cap_bytes // max(1, smem_b)))
                        occ_pct = round(100.0 * min(1.0, active_ctas / max(1, cap.max_ctas_per_sm)), 1)
                        occ_limiter = "sram_capacity"

                    # Wave quantization & per-family geometry
                    n_q_blocks = math.ceil(q_len / bm)
                    visited_kv_tiles: int | None = None
                    valid_kv_pos_per_head = 0.0
                    if fam_key == "gemm":
                        assert gemm_bk is not None
                        n_n_blocks = math.ceil(kv_l / bn)
                        n_k_blocks = math.ceil(head_dim / max(1, gemm_bk))
                        total_ctas = batch * num_heads * n_q_blocks * n_n_blocks
                        iters_per_cta = max(1.0, float(n_k_blocks))
                    elif fam_key == "fused_reduction":
                        n_k_blocks = math.ceil(head_dim / max(1, bn))
                        total_ctas = batch * num_heads * n_q_blocks
                        iters_per_cta = max(1.0, float(n_k_blocks))
                    else:
                        eff_kv, prune_grid = attention_grid(
                            q_len, kv_l, effective_causal, causal_alignment
                        )
                        qblk_stats = _causal_qblock_kv_counts(
                            q_len, eff_kv, bm, bn, prune_grid
                        )
                        visited_kv_tiles = int(qblk_stats["total_tiles"])
                        active_q_blocks = max(1, int(qblk_stats["active_q_blocks"]))
                        valid_kv_pos_per_head = float(qblk_stats["valid_kv_positions_per_group"])
                        total_ctas = batch * num_heads * active_q_blocks
                        iters_per_cta = max(1.0, float(visited_kv_tiles) / float(active_q_blocks))
                    slots = sm_count * active_ctas
                    wave_eff = total_ctas / (math.ceil(total_ctas / slots) * slots)

                    # 4-unit time breakdown (us) for full step (fwd + optional bwd)
                    gemms = spec.fwd_gemms_per_tile + (spec.bwd_gemms_per_tile if training else 0)
                    mma_flops = 2.0 * active_elems * float(head_dim) * float(gemms) if gemms > 0 else 0.0
                    mma_us = (mma_flops / max(f_mma, 1.0)) * 1e6

                    sfu_ops_base = active_elems * (
                        spec.fwd_sfu_ops_per_elem + (spec.bwd_sfu_ops_per_elem if training else 0.0)
                    )
                    saved_fwd = spec.sfu_offload_saved_fwd if offload_applied else 0.0
                    saved_bwd = spec.sfu_offload_saved_bwd if offload_applied else 0.0
                    sfu_ops_offload = active_elems * (
                        max(0.0, spec.fwd_sfu_ops_per_elem - saved_fwd)
                        + (
                            max(0.0, spec.bwd_sfu_ops_per_elem - saved_bwd)
                            if training
                            else 0.0
                        )
                    )
                    sfu_us_base = (sfu_ops_base / max(sfu_rate, 1.0)) * 1e6
                    sfu_us_offload = (sfu_ops_offload / max(sfu_rate, 1.0)) * 1e6

                    fma_ops_base = active_elems * (
                        spec.fwd_fma_ops_per_elem + (spec.bwd_fma_ops_per_elem if training else 0.0)
                    )
                    fma_ops_offload = fma_ops_base + (
                        active_elems * offload_fma_cost * (2.0 if training else 1.0)
                        if offload_applied
                        else 0.0
                    )
                    fma_us_base = (fma_ops_base / max(fma_rate, 1.0)) * 1e6
                    fma_us_offload = (fma_ops_offload / max(fma_rate, 1.0)) * 1e6

                    # HBM traffic by kernel family
                    if fam_key == "gemm":
                        a_b = float(batch) * float(num_heads) * float(q_len) * float(head_dim) * eb_f
                        b_b = float(batch) * float(num_heads) * float(head_dim) * float(kv_l) * eb_f
                        c_b = float(batch) * float(num_heads) * float(q_len) * float(kv_l) * eb_f
                        ckpt_bytes = 0.0
                        hbm_bytes = (a_b + b_b + c_b) * (3.0 if training else 1.0)
                    elif fam_key == "fused_reduction":
                        ckpt_bytes = 0.0
                        hbm_bytes = active_elems * eb_f * (5.0 if training else 2.0)
                    else:
                        assert visited_kv_tiles is not None
                        q_o_bytes = float(batch) * float(num_heads) * float(q_len) * float(head_dim) * eb_f
                        kv_stream_bytes = (
                            float(batch) * float(num_heads) * valid_kv_pos_per_head * float(head_dim) * 2.0 * eb_f
                        )
                        pass_mult = (1.0 + float(spec.bwd_passes)) if training else 1.0
                        ckpt_bytes = (
                            float(batch) * float(num_heads) * float(visited_kv_tiles) * float(min(bm, q_len))
                            * float(spec.checkpoint_bytes_per_q_per_kblock) * 2.0  # write + read
                            if training
                            else 0.0
                        )
                        hbm_bytes = q_o_bytes * (2.0 + (6.0 if training else 0.0)) + kv_stream_bytes * pass_mult + ckpt_bytes
                    hbm_us = (hbm_bytes / bw_bytes_s) * 1e6

                    # Exposed K-fetch latency & barrier tax when single-buffered on async-capable HW
                    barrier_ns = 35.0 * (4.0 if num_stages == 1 else 2.0) * iters_per_cta
                    exposed_dram_ns = (
                        cap.est_dram_latency_ns * iters_per_cta * (0.45 if num_stages == 1 else 0.05)
                        if cap.has_async_copy
                        else cap.est_dram_latency_ns * iters_per_cta * 0.35
                    )
                    sync_lat_us = (
                        (barrier_ns + exposed_dram_ns) * 1e-3 * math.ceil(total_ctas / slots)
                        * (1.0 + (float(spec.bwd_passes) if training else 0.0))
                    )

                    compute_base_us = max(mma_us, sfu_us_base, fma_us_base)
                    compute_offload_us = max(mma_us, sfu_us_offload, fma_us_offload)
                    # Wave quantization & occupancy penalty
                    eff_scale = max(0.35, wave_eff * min(1.0, occ_pct / 50.0 + 0.35))
                    est_base_us = (max(compute_base_us, hbm_us) + sync_lat_us) / eff_scale
                    est_offload_us = (max(compute_offload_us, hbm_us) + sync_lat_us) / eff_scale

                    units = {
                        "mma": mma_us,
                        "sfu": sfu_us_base,
                        "fma": fma_us_base,
                        "hbm": hbm_us,
                        "sync_latency": sync_lat_us,
                    }
                    dominant_base = max(units, key=units.__getitem__)
                    units_after = {**units, "sfu": sfu_us_offload, "fma": fma_us_offload}
                    dominant_after = max(units_after, key=units_after.__getitem__)

                    # Machine-checked Wave-2 tight microkernel bounds (MicrokernelMinimaxSFU.lean & KTierHierarchyBounds.lean)
                    saved_per_elem = saved_fwd + (saved_bwd if training else 0.0)
                    s_off_total = active_elems * saved_per_elem
                    estrin_crit_cyc = (
                        float(offload["estrin_critical_path_cycles"])
                        if offload_applied and offload is not None
                        else 0.0
                    )
                    cont_offload: dict[str, Any] | None = None
                    cliff_info: dict[str, Any] | None = None
                    if offload_applied and offload is not None and s_off_total > 0.0 and offload_fma_cost > 0.0:
                        d_ratio = (offload_fma_cost * (2.0 if training else 1.0)) / saved_per_elem
                        s_fixed_ops = max(0.0, sfu_ops_base - s_off_total)
                        r_sfu_us = max(sfu_rate * 1e-6, 1e-12)
                        r_fma_us = max(fma_rate * 1e-6, 1e-12)
                        r_iss_us = r_fma_us + r_sfu_us
                        base_mk_params = {
                            "t_tc": mma_us,
                            "t_hbm": hbm_us,
                            "s_fixed": s_fixed_ops,
                            "s_off": s_off_total,
                            "f_0": fma_ops_base,
                            "i_0": sfu_ops_base + fma_ops_base,
                            "r_sfu": r_sfu_us,
                            "r_fma": r_fma_us,
                            "r_issue": r_iss_us,
                            "d_fma": d_ratio,
                            "c_issue": max(0.0, d_ratio - 1.0),
                        }
                        cont_offload = microkernel_optimal_offload(**base_mk_params)
                        estrin_depth_i = max(1, int(offload.get("dep_depth", 1)))
                        est_regs_offload = min(cap.max_regs_per_thread_hw, est_regs + 4 * estrin_depth_i)
                        regs_per_sm_32b = (
                            int(round(float(cap.max_regfile_kb) * 256.0))
                            if cap.max_regfile_kb is not None and cap.max_regfile_kb > 0.0
                            else max(int(cap.max_regs_per_cta_hw), 65536)
                        )
                        reg_gran = max(1, int(cap.reg_alloc_granularity_per_warp))
                        warps_base = arch_resident_warps(
                            regs_per_sm_32b, max(1, cap.warp_size), reg_gran, cap.max_warps_per_sm, max(1, est_regs)
                        )
                        warps_offload = arch_resident_warps(
                            regs_per_sm_32b, max(1, cap.warp_size), reg_gran, cap.max_warps_per_sm, max(1, est_regs_offload)
                        )
                        cliff_hbm_scale = 1.0
                        if cap.occupancy_model_supported and est_regs_offload > est_regs:
                            occ_off = compute_sm_occupancy(
                                regs_per_thread=est_regs_offload,
                                threads_per_cta=threads,
                                smem_bytes_per_cta=smem_b,
                                device=ir,
                            )
                            off_ctas = int(occ_off.get("resident_ctas_per_sm") or 0)
                            if off_ctas <= 0:
                                cliff_hbm_scale = float(active_ctas + 1)
                            elif off_ctas < active_ctas:
                                cliff_hbm_scale = float(active_ctas) / float(off_ctas)
                        elif warps_offload < warps_base:
                            cliff_hbm_scale = float(warps_base) / float(max(1, warps_offload))
                        cliff_mk_params = {**base_mk_params, "t_hbm": hbm_us * cliff_hbm_scale}
                        cliff_info = occupancy_cliff_veto(
                            base_params=base_mk_params, cliff_params=cliff_mk_params
                        )
                        cliff_info["base_regs_per_thread"] = est_regs
                        cliff_info["offload_regs_per_thread"] = est_regs_offload
                        cliff_info["base_resident_warps"] = warps_base
                        cliff_info["offload_resident_warps"] = warps_offload
                        cliff_info["cliff_hbm_scale"] = round(cliff_hbm_scale, 4)

                    ll_bw = littles_law_effective_bw(
                        q_bytes=hbm_bytes,
                        latency_s=max(1.0, float(cap.est_dram_latency_ns)) * 1e-9,
                        inflight_cap_bytes=max(1.0, float(sm_count * smem_b * active_ctas)),
                        peak_bw_bps=bw_bytes_s,
                    )

                    cand: dict[str, Any] = {
                        "BM": bm,
                        "BN": bn,
                        "HD": head_dim,
                        "num_warps": num_warps,
                        "threads_per_cta": threads,
                        "num_stages": num_stages,
                        "smem_bytes": smem_b,
                        "smem_kb": round(smem_b / 1024.0, 2),
                        "smem_util_pct": round(100.0 * smem_b / max(1, smem_cap_bytes), 1),
                        "est_regs_per_thread": est_regs,
                        "active_ctas_per_sm": active_ctas,
                        "occupancy_pct": round(occ_pct, 1),
                        "occupancy_limiter": occ_limiter,
                        "wave_efficiency": round(wave_eff, 3),
                        "checkpoint_hbm_mb": round(ckpt_bytes / (1024.0 * 1024.0), 2),
                        "est_base_us": round(est_base_us, 2),
                        "est_with_sfu_offload_us": round(est_offload_us, 2),
                        "sfu_offload_est_speedup": round(est_base_us / max(est_offload_us, 1e-9), 3),
                        "unit_us": {k: round(v, 2) for k, v in units.items()},
                        "unit_us_after_offload": {k: round(v, 2) for k, v in units_after.items()},
                        "dominant_unit": dominant_base,
                        "dominant_unit_after_offload": dominant_after,
                        "estrin_critical_path_cycles": estrin_crit_cyc,
                        "continuous_sfu_offload": (
                            {
                                "rho_star": round(float(cont_offload["rho_star"]), 4),
                                "makespan_0_us": round(float(cont_offload["makespan_0"]), 2),
                                "makespan_1_us": round(float(cont_offload["makespan_1"]), 2),
                                "makespan_star_us": round(float(cont_offload["makespan_star"]), 2),
                                "is_zero_gain": bool(cont_offload["is_zero_gain"]),
                                "beats_both_binary": bool(cont_offload["beats_both_binary"]),
                                "speedup_vs_no_offload": round(float(cont_offload["speedup_vs_no_offload"]), 3),
                                "speedup_vs_binary_best": round(float(cont_offload["speedup_vs_binary_best"]), 3),
                            }
                            if cont_offload is not None
                            else None
                        ),
                        "occupancy_cliff_veto": (
                            {
                                "cliff_vetoed": bool(cliff_info["cliff_vetoed"]),
                                "coupled_rho_star": round(float(cliff_info["coupled_rho_star"]), 4),
                                "coupled_makespan_us": round(float(cliff_info["coupled_makespan_star"]), 2),
                                "base_regs_per_thread": int(cliff_info["base_regs_per_thread"]),
                                "offload_regs_per_thread": int(cliff_info["offload_regs_per_thread"]),
                                "base_resident_warps": int(cliff_info["base_resident_warps"]),
                                "offload_resident_warps": int(cliff_info["offload_resident_warps"]),
                                "cliff_hbm_scale": float(cliff_info["cliff_hbm_scale"]),
                                "false_speedup_eliminated_ratio": round(
                                    float(cliff_info["false_speedup_eliminated_ratio"]), 3
                                ),
                            }
                            if cliff_info is not None
                            else None
                        ),
                        "littles_law_bw_bound": {
                            "effective_bw_ceiling_gbs": round(ll_bw["effective_bw_ceiling_bps"] / 1e9, 2),
                            "bdp_bytes": round(ll_bw["bdp_bytes"], 1),
                            "bdp_starved": bool(ll_bw["bdp_starved"]),
                            "coupled_makespan_us": round(ll_bw["coupled_makespan_seconds"] * 1e6, 2),
                            "lift_vs_peak_bw": round(ll_bw["lift_vs_peak_bw"], 3),
                        },
                    }
                    if gemm_bk is not None:
                        cand["BK"] = gemm_bk
                    if visited_kv_tiles is not None:
                        cand["visited_kv_tiles"] = visited_kv_tiles
                    candidates.append(cand)

    candidates.sort(key=lambda r: (r["est_with_sfu_offload_us"], r["est_base_us"], -r["occupancy_pct"]))
    best = candidates[0] if candidates else None
    swizzle_cols = (
        gemm_bk
        if gemm_bk is not None
        else (min(head_dim, 64 if eb_f >= 4.0 else 128) if fam_key == "fused_reduction" else head_dim)
    )
    swizzle = _swizzle_summary(
        best["BN"] if best else 32,
        swizzle_cols,
        swizzle_eb,
        dev,
        cap,
    )
    littles = compute_littles_law_hiding(
        float(best["smem_bytes"] * best["active_ctas_per_sm"]) if best else 0.0,
        ir,
    )

    # Compare single-stage vs best multi-stage if both exist
    single_best = next((c for c in candidates if c["num_stages"] == 1), None)
    multi_best = next((c for c in candidates if c["num_stages"] >= 2), None)
    pipeline_gain: dict[str, Any] | None = None
    if single_best is not None and multi_best is not None:
        pipeline_gain = {
            "single_stage_us": single_best["est_with_sfu_offload_us"],
            "multi_stage_us": multi_best["est_with_sfu_offload_us"],
            "best_stages": multi_best["num_stages"],
            "est_speedup": round(
                single_best["est_with_sfu_offload_us"] / max(multi_best["est_with_sfu_offload_us"], 1e-9),
                3,
            ),
            "single_smem_kb": single_best["smem_kb"],
            "multi_smem_kb": multi_best["smem_kb"],
        }

    return {
        "kind": "microkernel_squeeze_plan",
        "evidence_level": "ANALYTICAL_ZERO_GPU",
        **identity,
        "device": dev.name,
        "vendor": cap.vendor,
        "arch": cap.arch,
        "family": fam_key,
        "dtype": d_str,
        "training": bool(training),
        "workload": {
            "batch": int(batch),
            "num_heads": int(num_heads),
            "q_len": int(q_len),
            "kv_len": kv_l,
            "head_dim": int(head_dim),
            "causal": bool(effective_causal),
            **(
                {
                    "causal_alignment": causal_alignment,
                    "logical_active_pairs_per_head": int(logical_pairs_per_head),
                }
                if logical_pairs_per_head is not None
                else {}
            ),
            **({"op_kind": op_kind} if op_kind else {}),
        },
        "hardware_envelope": {
            "sm_count": sm_count,
            "warp_size": cap.warp_size,
            "max_warps_per_sm": cap.max_warps_per_sm,
            "max_ctas_per_sm": cap.max_ctas_per_sm,
            "smem_limit_per_cta_kb": round(smem_cap_kb, 1),
            "smem_banks": cap.smem_banks,
            "has_cp_async": cap.has_cp_async,
            "has_tma": cap.has_tma,
            "has_wgmma": cap.has_wgmma,
            "has_tcgen05": cap.has_tcgen05,
            "has_tmem": cap.has_tmem,
            "sfu_fp32_ratio": cap.sfu_fp32_ratio,
            "peak_mma_tflops": round(f_mma / 1e12, 2),
            "peak_fp32_tflops": round(f_fp32 / 1e12, 2),
            "peak_bw_gbs": round(bw_bytes_s / 1e9, 1),
            "littles_law_min_bytes_per_sm": littles.get("required_inflight_bytes_per_sm"),
        },
        "fragment_contract": {
            "native_backend": prof.native_backend,
            "language_stack": prof.language_stack,
            "mma_atom": mma_info,
            "matrix_instruction_family": prof.matrix_instruction_family,
            "accumulator_location": prof.accumulator_location,
            "fragment_row_lanes": prof.fragment_row_lanes,
            "scan_kind": spec.scan_kind,
            "scan_primitive": prof.scan_primitive if spec.has_intra_tile_scan else "none",
            "async_copy_primitive": prof.async_copy_primitive,
            "barrier_primitive": prof.barrier_primitive,
            "transpose_scratch_strategy": prof.transpose_scratch_strategy,
            "smem_swizzle": swizzle,
            "triton_scan_spill_risk": prof.triton_scan_spill_risk if spec.has_intra_tile_scan else "low",
        },
        "dtype_warnings": dtype_warnings,
        "generation_traps": list(prof.generation_traps),
        "n_feasible": len(candidates),
        "rejection_histogram": rejections,
        "best_schedule": best,
        "top_candidates": candidates[:top_k],
        "pipeline_staging_comparison": pipeline_gain,
        "sfu_offload_status": offload_status,
        "sfu_offload_note": offload_note,
        "sfu_scalar_fit": scalar_fit,
        "sfu_offload": offload,
        "tight_bounds_summary": {
            "continuous_sfu_offload": best["continuous_sfu_offload"] if best else None,
            "occupancy_cliff_veto": best["occupancy_cliff_veto"] if best else None,
            "estrin_critical_path_cycles": best["estrin_critical_path_cycles"] if best else 0.0,
            "littles_law_bw_bound": best["littles_law_bw_bound"] if best else None,
            "certified_min_degree": (
                scalar_fit.get("certified_min_degree") if isinstance(scalar_fit, dict) else None
            ),
        },
        "tool_vs_agent_handoff": {
            "skill_topic": "proofline skill microkernel",
            "proofline_deterministic_scope": [
                "Constraint IR physical envelope, occupancy cliffs, and multi-stage SMEM/LDS/VMEM inversion",
                "Vendor/gen fragment ownership contract, XOR swizzle, and generation trap checks",
                "0-SFU Estrin/VarPro scalar replacement synthesis & static source/PTX/ptxas audit",
                "L2-flushed paired benchmarking (bench), FP32/FP64 error localization (locate-error), and NCU/rocprof gap reconciliation",
            ],
            "agent_creative_scope": {
                "L1_math_and_numerical_identity": list(spec.l1_agent_responsibilities),
                "L2_native_fragment_microkernel": list(spec.l2_agent_responsibilities),
            },
            "mandatory_gates": [
                "Pure-PyTorch FP64 reference + extreme-regime witnesses (z=+/-40, cancellation, boundary shapes, NaN)",
                "proofline forge audit-kernel <source> --constraints <target.json>",
                "proofline verify-ptx --perf --ptxas-log (NVIDIA) or hipcc/rocprof register & LDS check (AMD)",
                "proofline bench (L2-flushed A/B-B/A 95% CI + det_diff == 0.0) & proofline locate-error",
            ],
        },
    }


def compare_microkernel_targets(
    targets: Sequence[GPU | ConstraintIR | str],
    family: str = "stick_breaking",
    *,
    dtype: str = "bf16",
    batch: int = 4,
    num_heads: int = 12,
    q_len: int = 2048,
    kv_len: int | None = None,
    head_dim: int = 64,
    causal: bool = True,
    causal_alignment: str = "bottom_right",
    op_kind: str | None = None,
    training: bool = True,
    emit_sfu_offload: bool = True,
    sfu_max_abs_err: float | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Compare micro-kernel squeeze plans across multiple GPU vendors and generations."""
    plans: list[dict[str, Any]] = [
        plan_microkernel_squeeze(
            t,
            family,
            dtype=dtype,
            batch=batch,
            num_heads=num_heads,
            q_len=q_len,
            kv_len=kv_len,
            head_dim=head_dim,
            causal=causal,
            causal_alignment=causal_alignment,
            op_kind=op_kind,
            training=training,
            emit_sfu_offload=emit_sfu_offload,
            sfu_max_abs_err=sfu_max_abs_err,
            top_k=top_k,
        )
        for t in targets
    ]
    return microkernel_matrix(plans)


def microkernel_matrix(plans: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize the actual per-device plans, including any linked site identities."""
    if not plans:
        raise ValueError("targets must contain at least one device or ConstraintIR")
    first = plans[0]
    rows: list[dict[str, Any]] = []
    for pl in plans:
        best = pl["best_schedule"]
        rows.append(
            {
                "device": pl["device"],
                "vendor": pl["vendor"],
                "arch": pl["arch"],
                "backend": pl["fragment_contract"]["native_backend"],
                "warp_size": pl["hardware_envelope"]["warp_size"],
                "smem_cap_kb": pl["hardware_envelope"]["smem_limit_per_cta_kb"],
                "fragment_row_lanes": pl["fragment_contract"]["fragment_row_lanes"],
                "best_tile": f"{best['BM']}x{best['BN']}x{best['HD']}" if best else None,
                "best_stages": best["num_stages"] if best else None,
                "occupancy_pct": best["occupancy_pct"] if best else 0.0,
                "dominant_unit": best["dominant_unit"] if best else None,
                "est_base_us": best["est_base_us"] if best else None,
                "est_offload_us": best["est_with_sfu_offload_us"] if best else None,
                "sfu_offload_speedup": best["sfu_offload_est_speedup"] if best else None,
                **({"constraint_revision": pl["constraint_revision"]} if "region" in pl else {}),
                "dtype_warnings": pl["dtype_warnings"],
            }
        )
    return {
        "kind": "microkernel_multi_target_comparison",
        "evidence_level": "ANALYTICAL_ZERO_GPU",
        **{k: first[k] for k in ("semantic_revision", "binding_revision", "region") if k in first},
        "family": first["family"],
        "dtype": first["dtype"],
        "training": first["training"],
        "rows": rows,
        "plans": plans,
    }


def format_microkernel_report(report: Mapping[str, Any]) -> str:
    """Format a concise human-readable micro-kernel squeeze report."""
    if report.get("kind") == "microkernel_multi_target_comparison":
        lines = [
            f"[Microkernel Squeeze Matrix] family={report['family']} dtype={report['dtype']} "
            f"training={report['training']} (ANALYTICAL_ZERO_GPU)",
            f"{'Device':<22} {'Arch':<7} {'Backend':<7} {'Tile':<12} {'Stg':>3} {'Occ%':>5} "
            f"{'Dom':<12} {'Base(us)':>9} {'Offl(us)':>9}",
            "-" * 96,
        ]
        for r in report.get("rows", ()):
            lines.append(
                f"{str(r['device']):<22} {str(r['arch']):<7} {str(r['backend']):<7} "
                f"{str(r['best_tile'] or '-'):<12} {str(r['best_stages'] or '-'):>3} "
                f"{float(r['occupancy_pct']):>5.1f} {str(r['dominant_unit'] or '-'):<12} "
                f"{str(r['est_base_us'] if r['est_base_us'] is not None else '-'):>9} "
                f"{str(r['est_offload_us'] if r['est_offload_us'] is not None else '-'):>9}"
            )
        return "\n".join(lines)

    env = report["hardware_envelope"]
    fc = report["fragment_contract"]
    best = report["best_schedule"]
    lines = [
        f"[Microkernel Squeeze] {report['family']} on {report['device']} "
        f"({report['vendor']}/{report['arch']}, {report['dtype']}, training={report['training']})",
        f"  MMA/Matrix : {fc['matrix_instruction_family']} | Accum: {fc['accumulator_location']}",
        f"  Async Pipe : {fc['async_copy_primitive']}",
        f"  Scan       : {fc['scan_primitive']} (row_lanes={fc['fragment_row_lanes']}, "
        f"Triton spill risk={fc['triton_scan_spill_risk']})",
        f"  SMEM/LDS   : {env['smem_limit_per_cta_kb']} KiB/CTA cap | Swizzle: {fc['smem_swizzle']['desc']}",
    ]
    if best:
        lines.append(
            f"  Best Tile  : BM={best['BM']} BN={best['BN']} HD={best['HD']} "
            f"warps={best['num_warps']} stages={best['num_stages']} "
            f"SMEM={best['smem_kb']} KiB ({best['smem_util_pct']}%) "
            f"Occ={best['occupancy_pct']}% ({best['occupancy_limiter']})"
        )
        lines.append(
            f"  4-Unit Est : base={best['est_base_us']} us -> sfu_offload={best['est_with_sfu_offload_us']} us "
            f"({best['sfu_offload_est_speedup']}x) | dominant={best['dominant_unit']} -> "
            f"{best['dominant_unit_after_offload']} | ckpt_hbm={best['checkpoint_hbm_mb']} MiB"
        )
    off = report.get("sfu_offload")
    if isinstance(off, Mapping):
        lines.append(
            f"  SFU Offload: {off['function']} -> {off['fn_name']} ({off['backend']}, "
            f"FMA={off['fma_count']}, SFU={off['sfu_count']}, max_err={off['max_abs_err']:.2e}, "
            f"fwd -{off['sfu_reduction_fwd_pct']}% / bwd -{off['sfu_reduction_bwd_pct']}% SFU)"
        )
    elif report.get("sfu_offload_note"):
        lines.append(f"  SFU Offload: none ({report['sfu_offload_note']})")
    for w in report.get("dtype_warnings", ()):
        lines.append(f"  [WARN] {w}")
    for t in report.get("generation_traps", ()):
        lines.append(f"  [TRAP] {t}")
    lines.append("  Agent Co-Design: run `proofline skill microkernel` for L1 math + L2 fragment workflow.")
    return "\n".join(lines)
