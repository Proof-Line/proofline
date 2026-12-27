"""CUDA starters use exactly the team admitted by the selected schedule."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from proofline.compiler.forge.common import _maxnreg
from proofline.compiler.forge.launches import _supports_pdl
from proofline.hardware.constraints import ConstraintIR

if TYPE_CHECKING:
    from proofline.scheduling.policies import GemmBackend

# NVRTC can compile these directly, without a particular toolkit include path.
_FORMATS: dict[str, tuple[int, str, str, str]] = {
    "fp32": (4, "float", "return x;", "return x;"),
    "fp16": (
        2,
        "unsigned short",
        'float y; asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x)); return y;',
        'scalar y; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x)); return y;',
    ),
    "bf16": (
        2,
        "unsigned short",
        "return __uint_as_float((unsigned)x << 16);",
        """unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;""",
    ),
}


def gemm_backend(backend: str, target: ConstraintIR, dtype: str) -> GemmBackend:
    """CuTe exercises describe matrix instructions; the executable strip uses scalar FMA."""
    if backend == "triton":
        return "triton"
    return "cuda" if target.canonical_format(dtype) in _FORMATS else "model"


def _declaration(symbol: str, threads: int, maxnreg: int | None) -> str:
    # NVIDIA forbids __launch_bounds__ and __maxnreg__ on the same entry point.
    qualifier: str = (
        f"void __maxnreg__({maxnreg})"
        if maxnreg is not None
        else f"__launch_bounds__({threads}, 1) void"
    )
    return f"__global__ {qualifier} {symbol}"


def _portable_fma(
    declaration: str,
    dtype: str,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    threads: int,
    group_m: int,
    epilogue: Sequence[str],
) -> str:
    _, storage, decode, encode = _FORMATS[dtype]
    operations: dict[str, str] = {
        "silu": "value /= 1.f + expf(-value);",
        "relu": "value = fmaxf(value, 0.f);",
        "sigmoid": "value = 1.f / (1.f + expf(-value));",
        "gelu": "value *= .5f * (1.f + erff(value * .7071067811865475f));",
        "bias": "value += decode(bias[col]);",
    }
    names: list[str] = [op.lower().strip() for op in epilogue]
    if any(op not in operations for op in names):
        raise ValueError(f"CUDA FMA epilogue requires one of {sorted(operations)}")
    expression: str = " ".join(operations[op] for op in names)
    bias: str = "const scalar* bias, " if "bias" in names else ""
    # A rectangular thread grid keeps a warp's B references contiguous.
    # Require exact factors: padding the grid would change the priced number
    # of accumulators and could leave outputs without an owner.
    columns: int = min(32, bn)
    rows: int = threads // columns
    rectangular: bool = threads % columns == 0 and bm % rows == 0 and bn % columns == 0
    grid: str = ""
    if rectangular:
        grid = f"""
    constexpr int COLS = {columns}, ROWS = {rows};
    constexpr int RM = BM / ROWS, RN = BN / COLS;"""
        index: str = "(tid / COLS + j / RN * ROWS) * BN + tid % COLS + j % RN * COLS"
        product: str = """
            float a[RM], b[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a[i] = decode(left[(tid / COLS + i * ROWS) * STRIP + k]);
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b[j] = decode(right[k * BN + tid % COLS + j * COLS]);
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i * RN + j] = fmaf(a[i], b[j], acc[i * RN + j]);
            }"""
    else:
        index = "tid + j * THREADS"
        product = """
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                // Inactive slots may read a duplicate; only owners store.
                const int index = (tid + j * THREADS) % (BM * BN);
                float a = decode(left[(index / BN) * STRIP + k]);
                float b = decode(right[k * BN + index % BN]);
                acc[j] = fmaf(a, b, acc[j]);
            }"""

    # Use four-element transfers only for whole rounds of both panels.
    # Vector alignment is a property of the actual views, not their dtypes.
    strip: int = bk * stages
    packed: bool = (
        strip % 4 == 0
        and bn % 4 == 0
        and bm * strip % (4 * threads) == 0
        and bn * strip % (4 * threads) == 0
    )
    packet: str = "uint4" if dtype == "fp32" else "uint2"
    if packed:
        grid += f"\n    using Packet = {packet};"
    fast: str = (
        """
        if (row0 <= M - BM && col0 <= N - BN && start <= K - STRIP
            && K % 4 == 0 && N % 4 == 0
            && (unsigned long long)A % sizeof(Packet) == 0
            && (unsigned long long)B % sizeof(Packet) == 0) {
            #pragma unroll 2
            for (int v = tid; v < BM * STRIP / 4; v += THREADS) {
                const int i = v * 4;
                const long long row = (long long)row0 + i / STRIP;
                reinterpret_cast<Packet*>(left)[v] =
                    *reinterpret_cast<const Packet*>(A + row * K + start + i % STRIP);
            }
            #pragma unroll 2
            for (int v = tid; v < STRIP * BN / 4; v += THREADS) {
                const int i = v * 4;
                const long long k = start + i / BN;
                reinterpret_cast<Packet*>(right)[v] =
                    *reinterpret_cast<const Packet*>(B + k * N + col0 + i % BN);
            }
        } else"""
        if packed
        else ""
    )
    # Hide latency with independent loads on long scalar strips. On shorter
    # panels bound the live addresses, especially in the packed tail path.
    copy_unroll: str = ""
    if packed:
        copy_unroll = "#pragma unroll 1"
    elif strip * max(bm, bn) < 8 * threads:
        copy_unroll = "#pragma unroll 2"
    k_unroll: int = 8 if bm * bn < threads else 4
    return f"""
// Contiguous [batch,M,K] x [batch,K,N]. Each CTA owns one output tile.
// Load all stages of a K strip before reusing its shared storage.
using scalar = {storage};
__device__ __forceinline__ float decode(scalar x) {{ {decode} }}
__device__ __forceinline__ scalar encode(float x) {{ {encode} }}
extern "C" {declaration}(
    const scalar* A, const scalar* B, {bias}scalar* C, int M, int N, int K) {{
    constexpr int BM = {bm}, BN = {bn}, BK = {bk}, STAGES = {stages}, THREADS = {threads};
    constexpr int STRIP = BK * STAGES, ITEMS = (BM * BN + THREADS - 1) / THREADS;
    extern __shared__ __align__(16) scalar panels[];{grid}
    const int tid = threadIdx.x;
    const int rows = (M - 1) / BM + 1, cols = (N - 1) / BN + 1;
    const long long tiles = (long long)rows * cols;
    const long long batch = blockIdx.x / tiles;
    const long long tile_id = blockIdx.x % tiles;
    const long long group_size = (long long){group_m} * cols;
    const int first = (tile_id / group_size) * {group_m};
    const int count = min(rows - first, {group_m});
    const int row0 = (first + tile_id % group_size % count) * BM;
    const int col0 = (tile_id % group_size / count) * BN;
    A += batch * M * K;
    B += batch * K * N;
    C += batch * M * N;
    float acc[ITEMS] = {{}};
    scalar* left = panels;
    scalar* right = panels + BM * STRIP;
    for (long long start = 0; start < K; start += STRIP) {{
        {fast} {{
            {copy_unroll}
            for (int i = tid; i < BM * STRIP; i += THREADS) {{
                const long long row = (long long)row0 + i / STRIP;
                const long long k = start + i % STRIP;
                left[i] = row < M && k < K ? A[row * K + k] : scalar{{}};
            }}
            {copy_unroll}
            for (int i = tid; i < STRIP * BN; i += THREADS) {{
                const long long k = start + i / BN;
                const long long col = (long long)col0 + i % BN;
                right[i] = k < K && col < N ? B[k * N + col] : scalar{{}};
            }}
        }}
        __syncthreads();
        // Both operands are zero beyond K, so the trip count is static.
        #pragma unroll {k_unroll}
        for (int k = 0; k < STRIP; ++k) {{{product}
        }}
        __syncthreads();
    }}
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {{
        const int index = {index};
        const long long row = (long long)row0 + index / BN;
        const long long col = (long long)col0 + index % BN;
        if (index < BM * BN && row < M && col < N) {{
            float value = acc[j];
            {expression}
            C[row * N + col] = encode(value);
        }}
    }}
}}
"""


def _cute_example(
    target: ConstraintIR,
    dtype: str,
    instruction: Mapping[str, Any],
    declaration: str,
    warps: int,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    blocks: int,
) -> str:
    """Instruction-side exercise with a separately admitted matrix schedule."""
    facts: dict[str, Any] = target.architecture_facts()
    atom_m, atom_n, atom_k = instruction["atom"]
    if instruction["status"] != "native" or bm < atom_m or bn < atom_n or bk % atom_k:
        return ""
    isa: str = instruction["instruction_family"]
    tma: bool = facts["has_tma"]
    comment: str = ""
    if "tcgen05" in isa:
        if not (facts["has_tcgen05"] and tma and facts["has_tmem"] and warps >= 4):
            return ""
        if dtype == "nvfp4":
            comment = "    // Use mxf4nvf4 block scales with FP32 accumulation.\n"
        if (
            facts["has_cluster_dsm"]
            and target.device_facts()["cluster_size"] >= 2
            and blocks % 2 == 0
        ):
            declaration = declaration.replace(
                "__global__", "__global__ __cluster_dims__(2, 1, 1)"
            )
        comment += "    // Load the resulting TMEM accumulator into registers for the epilogue.\n"
    elif "wgmma" in isa:
        if not (facts["has_wgmma"] and tma and warps >= 4 and warps % 4 == 0):
            return ""
        if facts["has_setmaxnreg"]:
            comment = "    // setmaxnreg redistribution requires a separate warp-specialized schedule.\n"
    elif "mma.sync" not in isa:
        return ""
    params: str = (
        "CUtensorMap a, CUtensorMap b" if tma else "const void* a, const void* b"
    )
    copy: str = "TMA" if tma else "cp.async" if facts["has_cp_async"] else "cooperative"
    return f"""
// Educational CuTe layout and instruction contract. Supply copy, MMA and store operations.
#include <cuda.h>
#include <cute/tensor.hpp>
{declaration}({params}, void* output) {{
    using namespace cute;
    auto a_layout = make_layout(make_shape(Int<{bm}>{{}}, Int<{bk}>{{}}, Int<{stages}>{{}}));
    auto b_layout = make_layout(make_shape(Int<{bn}>{{}}, Int<{bk}>{{}}, Int<{stages}>{{}}));
    // Stage both operands with {copy} loads, then issue {isa}.
{comment}}}
"""


def _render_cuda_cute_scaffold(
    family: str,
    target: ConstraintIR,
    bs: Mapping[str, Any],
    *,
    dtype: str,
    problem: Mapping[str, Any],
    warps: int,
    epilogue: Sequence[str],
    maxnreg: int | None,
    matrix_example: Mapping[str, Any] | None = None,
    requested_registers: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    ov: dict[str, Any] = dict(config_overrides or {})
    instruction: dict[str, Any] = target.instruction(dtype)
    dtype = target.canonical_format(dtype)
    product: bool = family in ("gemm", "fused_mlp")
    threads: int = warps * target.limits.warp_size
    if (
        target.architecture_facts()["vendor"] != "nvidia"
        or target.limits.warp_size != 32
    ):
        raise ValueError("CUDA requires an NVIDIA target with 32-lane warps")
    channels: Mapping[str, Any] = target.device_facts()["channels"]
    property_name: str = f"supports_{dtype}"
    if (
        product
        and dtype not in _FORMATS
        and (
            instruction["status"] == "unsupported"
            or (
                property_name in channels and not target.profile.supports(property_name)
            )
        )
    ):
        raise ValueError(
            f"{target.arch}: unsupported CUDA product instruction for {dtype}"
        )
    if warps > target.capacity().warps:
        raise ValueError(f"{target.arch}: a {warps}-warp CTA exceeds target capacity")
    bm: int = int(ov.get("BLOCK_M") or bs.get("BLOCK_M", bs.get("Br", 16)))
    bn: int = int(ov.get("BLOCK_N") or bs.get("BLOCK_N", bs.get("Bc", 16)))
    bk: int = int(ov.get("BLOCK_K") or bs.get("BLOCK_K", 16))
    stages: int = int(ov.get("num_stages") or bs.get("num_stages", 1))
    group_m: int = int(ov.get("group_m") or ov.get("GROUP_M") or bs.get("group_m", 1))
    if product and int(ov.get("split_k") or ov.get("SPLIT_K") or 1) != 1:
        raise ValueError(
            "This CUDA starter requires a single data-parallel owner per output tile"
        )
    blocks: int = (
        problem["batch"]
        * ((problem["M"] + bm - 1) // bm)
        * ((problem["N"] + bn - 1) // bn)
        if product
        else int(bs.get("cta_count", 1))
    )
    symbol: str = f"proofline_{family}_kernel"
    declaration: str = _declaration(symbol, threads, maxnreg)
    label: str = "Starter" if ov else "Solved"
    code: str = (
        f"// Proofline Forge CUDA | family={family} | {target.arch} | dtype={dtype}\n"
        f"// {label} tile: BM={bm}, BN={bn}, BK={bk}, stages={stages}, warps={warps}\n"
    )
    if _supports_pdl(target.arch):
        code += "// Optional PDL integration: cudaTriggerProgrammaticLaunchCompletion() after the final write.\n"
    shared: int | None = None
    tutorial: dict[str, int] | None = None
    if product:
        if dtype in _FORMATS:
            width: int = _FORMATS[dtype][0]
            shared = stages * (bm + bn) * bk * width
            code += (
                f"// Launch {blocks} blocks of {threads} threads, dynamic shared memory = {shared} bytes.\n"
                "// Use cudaFuncAttributeMaxDynamicSharedMemorySize above the default per-block limit.\n"
            )
            code += _portable_fma(
                declaration, dtype, bm, bn, bk, stages, threads, group_m, epilogue
            )
            if matrix_example:
                # The optional MMA exercise can use a different team and operand
                # layout. Never reinterpret the scalar launch as a matrix tile.
                team: int = matrix_example["num_warps"]
                example: str = _cute_example(
                    target,
                    dtype,
                    instruction,
                    _declaration(
                        symbol + "_cute",
                        team * target.limits.warp_size,
                        _maxnreg(target, team, requested_registers),
                    ),
                    team,
                    matrix_example["BLOCK_M"],
                    matrix_example["BLOCK_N"],
                    matrix_example["BLOCK_K"],
                    matrix_example["num_stages"],
                    matrix_example["cta_count"],
                )
                if example:
                    tutorial = {
                        key: matrix_example[key]
                        for key in (
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "num_warps",
                            "num_stages",
                        )
                    }
                    code += (
                        "\n#if defined(PROOFLINE_CUTE_EXAMPLE)\n" + example + "#endif\n"
                    )
            implementation: str = "portable_fma"
        else:
            example = _cute_example(
                target,
                dtype,
                instruction,
                declaration,
                warps,
                bm,
                bn,
                bk,
                stages,
                blocks,
            )
            if not example:
                raise ValueError(
                    f"{target.arch}: {dtype} has no CUDA template for the selected {warps}-warp team"
                )
            code += example
            implementation = "cute_skeleton"
    else:
        # Non-product CUDA scaffolds are editing contracts, not tensor-core GEMMs.
        code += f"""// Educational {family} skeleton. Launch {threads} threads per CTA.
// Supply a device callable implementing the {bs.get("schedule_kind", family)} work partition.
template<class TileBody>
{declaration}(TileBody body) {{
    body(blockIdx.x, threadIdx.x, {warps}, {stages});
}}
"""
        implementation = "family_skeleton"
    return code, {
        "implementation": implementation,
        "requires_device_body": implementation != "portable_fma",
        "cute_example": tutorial,
        "symbol": symbol,
        "num_warps": warps,
        "threads": threads,
        "num_stages": stages,
        "dynamic_shared_bytes": shared,
        "grid_blocks": blocks if product else None,
        "group_m": group_m if product else None,
    }
