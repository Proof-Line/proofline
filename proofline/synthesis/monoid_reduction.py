"""0-LLM Deterministic Associative Monoid-Reduction Triton Synthesizer.

Decouples mathematical semantics (`RowMonoidSpec` + `MonoidDef`) from hardware schedule
derivation (`ScheduleCandidate`), then prunes the schedule space on pure CPU via
0-GPU `triton.compile` + `ptxas -v` + Lean-verified Pareto dominance before optional
P0-locked GPU baking.

Zero operator-specific hand-written kernel templates:
  - One unified algebraic compiler emits Triton kernels for ANY associative monoid
    row/chunk reduction + optional elementwise epilogue:
      * Single-tile register-resident (`single_tile`: exact 1.0x HBM pass when row fits)
      * Streaming chunked 1-CTA-per-row (`chunked_1cta`: unmasked full-tile loop + masked
        non-pow2 tail + `IS_CONTIG` 128-bit coalesced fast path + `exp2` SFU lowering)
      * 2-pass Split-N associative merge (`split_n`: uses the exact same `MonoidDef.combine`
        across CTAs when M < 2 * num_sms on wide reductions)
  - Every emitted module natively supports:
      * Arbitrary non-power-of-2 `(M, N)`
      * Arbitrary non-contiguous / non-zero storage-offset inputs (fast-path `IS_CONTIG=True`
        when last-dim stride == 1, exact strided path `IS_CONTIG=False` otherwise)
      * Zero input mutation, zero runtime `@triton.autotune`, zero `.item()` host sync
      * Pure-CPU `TRITON_INTERPRET=1` execution for 0-GPU differential verification.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from proofline.hardware.occupancy_diagnosis import get_sm_profile


@dataclass(frozen=True)
class TensorInputSpec:
    """Input tensor declaration for a 2D logical `(M, N)` row-reduction operator."""

    name: str
    rank: int  # 2 -> (M, N), 1 -> (M,) if row_indexed else (N,)
    row_indexed: bool = True  # only meaningful when rank == 1 (True -> (M,), False -> (N,))
    cast_fp32: bool = True


@dataclass(frozen=True)
class OutputSpec:
    """Output tensor declaration."""

    rank: int  # 1 -> (M,), 2 -> (M, N)
    dtype_expr: str  # e.g. "torch.float32" or "x.dtype"


@dataclass(frozen=True)
class MonoidDef:
    """Associative monoid `(identity, chunk_reduce, combine)` over a 1D chunk vector `h`."""

    name: str
    # List of (var_name, triton_identity_expr)
    state_vars: tuple[tuple[str, str], ...]
    # Statements computing local chunk state `loc_<var>` from `(h, mask)` where `h` is fp32 vector
    # of length BLOCK_N; `is_masked` flag tells generator whether masked lanes may contain garbage.
    chunk_reduce_unmasked: tuple[str, ...]
    chunk_reduce_masked: tuple[str, ...]
    # Associative combine statements merging `(acc_var, loc_var)` -> updated `acc_var`.
    # Uses placeholders `{a}` (accumulator prefix) and `{b}` (incoming prefix), e.g. `{a}m`, `{b}m`.
    combine_template: tuple[str, ...]
    # Optional boolean: if True, pass-2 elementwise epilogue only needs pass-1 reduction state
    # (for `single_tile`, `h` stays live in registers and pass 2 costs 0 extra HBM loads!).
    uses_exp2: bool = False


@dataclass(frozen=True)
class RowMonoidSpec:
    """Pure mathematical specification of a fused row-reduction / map-reduce-map operator."""

    op_name: str
    fn_name: str
    primary_input: str  # 2D (M, N) tensor defining M, N, device
    inputs: tuple[TensorInputSpec, ...]
    scalar_args: tuple[tuple[str, str], ...]  # (arg_name, default_py_repr)
    output: OutputSpec
    monoid: MonoidDef
    # Statements computing `h` (fp32 vector of len BLOCK_N) from loaded input vectors `<name>_v`
    elem_expr_lines: tuple[str, ...]
    # Optional per-row prologue (e.g. load target, check ignore_index early exit)
    row_prologue_lines: tuple[str, ...] = ()
    # For rank==1 output: statements computing scalar `out_val` from reduced monoid state `acc_<v>`
    row_epilogue_lines: tuple[str, ...] = ()
    # For rank==2 output: statements computing vector `out_v` from `h` and reduced `acc_<v>`
    elem_epilogue_lines: tuple[str, ...] = ()
    # Extra constants (name, value) emitted inside kernel
    extra_consts: tuple[tuple[str, str], ...] = ()
    # Whether runtime guard like `ignore_index` can short-circuit a row
    supports_split_n: bool = False


@dataclass(frozen=True)
class ScheduleCandidate:
    """One concrete hardware schedule point in the deterministic search space."""

    schedule_id: str
    family: str  # "single_tile" | "chunked_1cta" | "split_n"
    block_n: int
    num_warps: int
    num_stages: int
    split_n: int = 1
    evict_first: bool = False


# ---------------------------------------------------------------------------
# Standard Associative Monoid Library (Algebraic Primitives, NOT Op Templates)
# ---------------------------------------------------------------------------

MONOID_ONLINE_LSE_SUM = MonoidDef(
    name="online_lse_sum",
    state_vars=(("m", "-float('inf')"), ("s", "0.0"), ("sum_h", "0.0")),
    chunk_reduce_unmasked=(
        "loc_m = tl.max(h, axis=0)",
        "loc_s = tl.sum(tl.exp2((h - loc_m) * LOG2E), axis=0)",
        "loc_sum_h = tl.sum(h, axis=0)",
    ),
    chunk_reduce_masked=(
        "h_max = tl.where(mask, h, -float('inf'))",
        "loc_m = tl.max(h_max, axis=0)",
        "loc_s = tl.sum(tl.where(mask, tl.exp2((h_max - loc_m) * LOG2E), 0.0), axis=0)",
        "loc_sum_h = tl.sum(tl.where(mask, h, 0.0), axis=0)",
    ),
    combine_template=(
        "new_m = tl.maximum({a}m, {b}m)",
        "{a}s = {a}s * tl.exp2(({a}m - new_m) * LOG2E) + {b}s * tl.exp2(({b}m - new_m) * LOG2E)",
        "{a}m = new_m",
        "{a}sum_h = {a}sum_h + {b}sum_h",
    ),
    uses_exp2=True,
)

MONOID_ONLINE_LSE = MonoidDef(
    name="online_lse",
    state_vars=(("m", "-float('inf')"), ("s", "0.0")),
    chunk_reduce_unmasked=(
        "loc_m = tl.max(h, axis=0)",
        "loc_s = tl.sum(tl.exp2((h - loc_m) * LOG2E), axis=0)",
    ),
    chunk_reduce_masked=(
        "h_max = tl.where(mask, h, -float('inf'))",
        "loc_m = tl.max(h_max, axis=0)",
        "loc_s = tl.sum(tl.where(mask, tl.exp2((h_max - loc_m) * LOG2E), 0.0), axis=0)",
    ),
    combine_template=(
        "new_m = tl.maximum({a}m, {b}m)",
        "{a}s = {a}s * tl.exp2(({a}m - new_m) * LOG2E) + {b}s * tl.exp2(({b}m - new_m) * LOG2E)",
        "{a}m = new_m",
    ),
    uses_exp2=True,
)

MONOID_SUM_SQ = MonoidDef(
    name="sum_sq",
    state_vars=(("ss", "0.0"),),
    chunk_reduce_unmasked=("loc_ss = tl.sum(h * h, axis=0)",),
    chunk_reduce_masked=(
        "h_z = tl.where(mask, h, 0.0)",
        "loc_ss = tl.sum(h_z * h_z, axis=0)",
    ),
    combine_template=("{a}ss = {a}ss + {b}ss",),
    uses_exp2=False,
)

MONOID_SUM_SUMSQ = MonoidDef(
    name="sum_sumsq",
    state_vars=(("s1", "0.0"), ("s2", "0.0")),
    chunk_reduce_unmasked=(
        "loc_s1 = tl.sum(h, axis=0)",
        "loc_s2 = tl.sum(h * h, axis=0)",
    ),
    chunk_reduce_masked=(
        "h_z = tl.where(mask, h, 0.0)",
        "loc_s1 = tl.sum(h_z, axis=0)",
        "loc_s2 = tl.sum(h_z * h_z, axis=0)",
    ),
    combine_template=(
        "{a}s1 = {a}s1 + {b}s1",
        "{a}s2 = {a}s2 + {b}s2",
    ),
    uses_exp2=False,
)


# ---------------------------------------------------------------------------
# Declarative Specs (Pure Mathematical What — ~15 lines each, ZERO kernel code)
# ---------------------------------------------------------------------------

def builtin_cross_entropy_spec() -> RowMonoidSpec:
    """Declarative spec for P4 Fused Online Softmax Cross-Entropy with label_smoothing & ignore_index."""
    return RowMonoidSpec(
        op_name="fused_cross_entropy",
        fn_name="fused_cross_entropy",
        primary_input="logits",
        inputs=(
            TensorInputSpec("logits", rank=2, cast_fp32=True),
            TensorInputSpec("targets", rank=1, row_indexed=True, cast_fp32=False),
        ),
        scalar_args=(("label_smoothing", "0.1"), ("ignore_index", "-100")),
        output=OutputSpec(rank=1, dtype_expr="torch.float32"),
        monoid=MONOID_ONLINE_LSE_SUM,
        elem_expr_lines=("h = logits_v",),
        row_prologue_lines=(
            "tgt = tl.load(targets_ptr + row * stride_targets_0).to(tl.int64)",
            "if tgt == ignore_index:",
            "    tl.store(out_ptr + row * stride_out_0, 0.0)",
            "    return",
        ),
        row_epilogue_lines=(
            "tgt_ptr = logits_ptr + row * stride_logits_0 + (tgt if IS_CONTIG else tgt * stride_logits_1)",
            "tgt_v = tl.load(tgt_ptr).to(tl.float32)",
            "lse = acc_m + tl.log2(acc_s) * LN2",
            "nll = lse - tgt_v",
            "smooth = lse - acc_sum_h / N",
            "out_val = (1.0 - label_smoothing) * nll + label_smoothing * smooth",
        ),
        supports_split_n=True,
    )


def builtin_rmsnorm_residual_spec() -> RowMonoidSpec:
    """Declarative spec for Fused RMSNorm + Residual Add."""
    return RowMonoidSpec(
        op_name="fused_rmsnorm_residual",
        fn_name="fused_rmsnorm_residual",
        primary_input="x",
        inputs=(
            TensorInputSpec("x", rank=2, cast_fp32=True),
            TensorInputSpec("residual", rank=2, cast_fp32=True),
            TensorInputSpec("weight", rank=1, row_indexed=False, cast_fp32=True),
        ),
        scalar_args=(("eps", "1e-6"),),
        output=OutputSpec(rank=2, dtype_expr="x.dtype"),
        monoid=MONOID_SUM_SQ,
        elem_expr_lines=("h = x_v + residual_v",),
        elem_epilogue_lines=(
            "inv_rms = tl.rsqrt(acc_ss / N + eps)",
            "out_v = h * inv_rms * weight_v",
        ),
        supports_split_n=False,
    )


def builtin_log_softmax_spec() -> RowMonoidSpec:
    """Declarative spec for Fused Online LogSoftmax (arbitrary non-pow2 width)."""
    return RowMonoidSpec(
        op_name="fused_log_softmax",
        fn_name="fused_log_softmax",
        primary_input="x",
        inputs=(TensorInputSpec("x", rank=2, cast_fp32=True),),
        scalar_args=(),
        output=OutputSpec(rank=2, dtype_expr="x.dtype"),
        monoid=MONOID_ONLINE_LSE,
        elem_expr_lines=("h = x_v",),
        elem_epilogue_lines=(
            "lse = acc_m + tl.log2(acc_s) * LN2",
            "out_v = h - lse",
        ),
        supports_split_n=False,
    )


# ---------------------------------------------------------------------------
# Schedule Space Derivation (Deterministic, Physics-Informed)
# ---------------------------------------------------------------------------

def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def enumerate_schedules(
    spec: RowMonoidSpec,
    *,
    sample_m: int,
    sample_n: int,
    gpu_preset: str = "rtx5090",
) -> list[ScheduleCandidate]:
    """Derive a physics-grounded deterministic schedule search space from `(M, N)` & GPU SM count."""
    prof = get_sm_profile(gpu_preset)
    cands: list[ScheduleCandidate] = []

    # Family 1: Single-tile register-resident (exact 1.0x HBM pass for rank==2 outputs when row fits!)
    np2 = _next_pow2(sample_n)
    if np2 <= 8192:
        bsz = max(64, np2)
        for nw in (4, 8, 16) if bsz >= 2048 else (2, 4, 8):
            cands.append(
                ScheduleCandidate(
                    schedule_id=f"single_b{bsz}_w{nw}_s1",
                    family="single_tile",
                    block_n=bsz,
                    num_warps=nw,
                    num_stages=1,
                )
            )

    # Family 2: Streaming chunked 1-CTA-per-row (full-tile unmasked loop + masked tail)
    if sample_n >= 1024 or spec.output.rank == 1:
        block_choices = [1024, 2048, 4096, 8192] if sample_n >= 4096 else [256, 512, 1024, 2048]
        for bsz in block_choices:
            if bsz > max(4096, np2):
                continue
            warp_choices = (4, 8, 16) if bsz >= 2048 else (4, 8)
            stage_choices = (1, 2, 3) if bsz <= 4096 else (1, 2)
            for nw in warp_choices:
                for ns in stage_choices:
                    cands.append(
                        ScheduleCandidate(
                            schedule_id=f"chunk_b{bsz}_w{nw}_s{ns}",
                            family="chunked_1cta",
                            block_n=bsz,
                            num_warps=nw,
                            num_stages=ns,
                            evict_first=(sample_n >= 8192),
                        )
                    )

    # Family 3: 2-pass Split-N associative monoid reduction when M is small relative to SM count
    if spec.supports_split_n and sample_n >= 8192 and sample_m < prof.num_sms * 4:
        for sp in (2, 4, 8):
            if sample_m * sp >= prof.num_sms:
                for bsz in (2048, 4096):
                    cands.append(
                        ScheduleCandidate(
                            schedule_id=f"split{sp}_b{bsz}_w8_s2",
                            family="split_n",
                            block_n=bsz,
                            num_warps=8,
                            num_stages=2,
                            split_n=sp,
                            evict_first=True,
                        )
                    )

    return cands


# ---------------------------------------------------------------------------
# Algebraic Code Generation (RowMonoidSpec + ScheduleCandidate -> Triton Source)
# ---------------------------------------------------------------------------

def _emit_load_expr(inp: TensorInputSpec, *, masked: bool, evict_first: bool, ptr_var: str = "offs") -> str:
    ev = ", eviction_policy='evict_first'" if evict_first else ""
    cast = ".to(tl.float32)" if inp.cast_fp32 else ""
    if inp.rank == 2:
        addr = f"{inp.name}_ptr + row * stride_{inp.name}_0 + ({ptr_var} if IS_CONTIG else {ptr_var} * stride_{inp.name}_1)"
    else:
        # rank == 1, col-indexed (N,)
        addr = f"{inp.name}_ptr + ({ptr_var} if IS_CONTIG else {ptr_var} * stride_{inp.name}_0)"
    if masked:
        return f"{inp.name}_v = tl.load({addr}, mask=mask, other=0.0{ev}){cast}"
    return f"{inp.name}_v = tl.load({addr}{ev}){cast}"


def synthesize_triton_module(spec: RowMonoidSpec, sched: ScheduleCandidate) -> str:
    """Deterministically compile `(RowMonoidSpec, ScheduleCandidate)` into standalone Triton Python source."""
    mon = spec.monoid
    row_2d_inputs = [i for i in spec.inputs if i.rank == 2]
    col_1d_inputs = [i for i in spec.inputs if i.rank == 1 and not i.row_indexed]
    row_1d_inputs = [i for i in spec.inputs if i.rank == 1 and i.row_indexed]

    # Kernel parameter list
    k_params: list[str] = []
    for inp in spec.inputs:
        k_params.append(f"{inp.name}_ptr")
    k_params.append("out_ptr")
    for inp in spec.inputs:
        if inp.rank == 2:
            k_params.extend([f"stride_{inp.name}_0", f"stride_{inp.name}_1"])
        else:
            k_params.append(f"stride_{inp.name}_0")
    if spec.output.rank == 2:
        k_params.extend(["stride_out_0", "stride_out_1"])
    else:
        k_params.append("stride_out_0")
    k_params.append("N")
    for sname, _ in spec.scalar_args:
        k_params.append(sname)
    k_params.extend(["BLOCK_N: tl.constexpr", "IS_CONTIG: tl.constexpr"])

    lines: list[str] = [
        f'"""0-LLM Synthesized Triton Kernel for `{spec.op_name}` ({sched.schedule_id})."""',
        "from __future__ import annotations",
        "import os",
        "import torch",
        "import triton",
        "import triton.language as tl",
        "",
        f'SYNTH_SCHEDULE_ID = "{sched.schedule_id}"',
        f"SYNTH_BLOCK_N = {sched.block_n}",
        f"SYNTH_NUM_WARPS = {sched.num_warps}",
        f"SYNTH_NUM_STAGES = {sched.num_stages}",
        f"SYNTH_SPLIT_N = {sched.split_n}",
        "",
    ]

    if sched.family == "single_tile":
        lines.append("@triton.jit")
        lines.append(f"def _{spec.op_name}_kernel({', '.join(k_params)}):")
        lines.append("    LOG2E: tl.constexpr = 1.4426950408889634")
        lines.append("    LN2: tl.constexpr = 0.6931471805599453")
        lines.append("    row = tl.program_id(0).to(tl.int64)")
        for pl in spec.row_prologue_lines:
            lines.append(f"    {pl}")
        lines.append("    offs = tl.arange(0, BLOCK_N)")
        lines.append("    mask = offs < N")
        for inp in row_2d_inputs + col_1d_inputs:
            lines.append(f"    {_emit_load_expr(inp, masked=True, evict_first=False)}")
        for el in spec.elem_expr_lines:
            lines.append(f"    {el}")
        for cr in mon.chunk_reduce_masked:
            lines.append(f"    {cr}")
        for vname, _ in mon.state_vars:
            lines.append(f"    acc_{vname} = loc_{vname}")
        if spec.output.rank == 1:
            for ep in spec.row_epilogue_lines:
                lines.append(f"    {ep}")
            lines.append("    tl.store(out_ptr + row * stride_out_0, out_val)")
        else:
            for ep in spec.elem_epilogue_lines:
                lines.append(f"    {ep}")
            out_addr = "out_ptr + row * stride_out_0 + (offs if IS_CONTIG else offs * stride_out_1)"
            lines.append(f"    tl.store({out_addr}, out_v, mask=mask)")
        lines.append("")

    elif sched.family == "chunked_1cta":
        lines.append("@triton.jit")
        lines.append(f"def _{spec.op_name}_kernel({', '.join(k_params)}):")
        lines.append("    LOG2E: tl.constexpr = 1.4426950408889634")
        lines.append("    LN2: tl.constexpr = 0.6931471805599453")
        lines.append("    row = tl.program_id(0).to(tl.int64)")
        for pl in spec.row_prologue_lines:
            lines.append(f"    {pl}")
        for vname, id_expr in mon.state_vars:
            lines.append(f"    acc_{vname} = {id_expr}")
        lines.append("    base_offs = tl.arange(0, BLOCK_N)")
        lines.append("    n_full = N // BLOCK_N")
        # Full unmasked tiles: mathematically proven offs < N -> zero mask overhead in hot loop!
        lines.append("    for tile_idx in range(0, n_full):")
        lines.append("        offs = tile_idx * BLOCK_N + base_offs")
        for inp in row_2d_inputs:
            lines.append(f"        {_emit_load_expr(inp, masked=False, evict_first=sched.evict_first)}")
        for el in spec.elem_expr_lines:
            lines.append(f"        {el}")
        for cr in mon.chunk_reduce_unmasked:
            lines.append(f"        {cr}")
        for cb in mon.combine_template:
            lines.append(f"        {cb.format(a='acc_', b='loc_')}")
        # Masked non-pow2 tail tile
        lines.append("    tail_start = n_full * BLOCK_N")
        lines.append("    if tail_start < N:")
        lines.append("        offs = tail_start + base_offs")
        lines.append("        mask = offs < N")
        for inp in row_2d_inputs:
            lines.append(f"        {_emit_load_expr(inp, masked=True, evict_first=sched.evict_first)}")
        for el in spec.elem_expr_lines:
            lines.append(f"        {el}")
        for cr in mon.chunk_reduce_masked:
            lines.append(f"        {cr}")
        for cb in mon.combine_template:
            lines.append(f"        {cb.format(a='acc_', b='loc_')}")

        if spec.output.rank == 1:
            for ep in spec.row_epilogue_lines:
                lines.append(f"    {ep}")
            lines.append("    tl.store(out_ptr + row * stride_out_0, out_val)")
            if spec.supports_split_n:
                # Also emit wave-tail Split-N=2 companion kernels for low-M / wide-N regimes (e.g. M=1024, V=65521)
                n_state = len(mon.state_vars)
                p1_params = [p for p in k_params if p != "out_ptr" and not p.startswith("stride_out")]
                p1_params.insert(len(spec.inputs), "part_ptr")
                p1_params.append("SPLIT_N: tl.constexpr")
                lines.append("")
                lines.append("@triton.jit")
                lines.append(f"def _{spec.op_name}_wave_part_kernel({', '.join(p1_params)}):")
                lines.append("    LOG2E: tl.constexpr = 1.4426950408889634")
                lines.append("    row = tl.program_id(0).to(tl.int64)")
                lines.append("    sp = tl.program_id(1).to(tl.int64)")
                if row_1d_inputs and any("ignore_index" in pl for pl in spec.row_prologue_lines):
                    lines.append("    tgt = tl.load(targets_ptr + row * stride_targets_0).to(tl.int64)")
                    lines.append("    if tgt == ignore_index:")
                    lines.append("        return")
                lines.append("    chunk_span = (N + SPLIT_N - 1) // SPLIT_N")
                lines.append("    c_start = sp * chunk_span")
                lines.append("    c_end = tl.minimum(N, c_start + chunk_span)")
                for vname, id_expr in mon.state_vars:
                    lines.append(f"    acc_{vname} = {id_expr}")
                lines.append("    base_offs = tl.arange(0, BLOCK_N)")
                lines.append("    n_full = (tl.maximum(0, c_end - c_start)) // BLOCK_N")
                lines.append("    for tile_idx in range(0, n_full):")
                lines.append("        offs = c_start + tile_idx * BLOCK_N + base_offs")
                for inp in row_2d_inputs:
                    lines.append(f"        {_emit_load_expr(inp, masked=False, evict_first=sched.evict_first)}")
                for el in spec.elem_expr_lines:
                    lines.append(f"        {el}")
                for cr in mon.chunk_reduce_unmasked:
                    lines.append(f"        {cr}")
                for cb in mon.combine_template:
                    lines.append(f"        {cb.format(a='acc_', b='loc_')}")
                lines.append("    tail_start = c_start + n_full * BLOCK_N")
                lines.append("    if tail_start < c_end:")
                lines.append("        offs = tail_start + base_offs")
                lines.append("        mask = offs < c_end")
                for inp in row_2d_inputs:
                    lines.append(f"        {_emit_load_expr(inp, masked=True, evict_first=sched.evict_first)}")
                for el in spec.elem_expr_lines:
                    lines.append(f"        {el}")
                for cr in mon.chunk_reduce_masked:
                    lines.append(f"        {cr}")
                for cb in mon.combine_template:
                    lines.append(f"        {cb.format(a='acc_', b='loc_')}")
                lines.append(f"    pbase = (row * SPLIT_N + sp) * {n_state}")
                for idx_s, (vname, _) in enumerate(mon.state_vars):
                    lines.append(f"    tl.store(part_ptr + pbase + {idx_s}, acc_{vname})")
                lines.append("")
                m_params = ["part_ptr"] + k_params + ["SPLIT_N: tl.constexpr"]
                lines.append("@triton.jit")
                lines.append(f"def _{spec.op_name}_wave_merge_kernel({', '.join(m_params)}):")
                lines.append("    LOG2E: tl.constexpr = 1.4426950408889634")
                lines.append("    LN2: tl.constexpr = 0.6931471805599453")
                lines.append("    row = tl.program_id(0).to(tl.int64)")
                for pl in spec.row_prologue_lines:
                    lines.append(f"    {pl}")
                for vname, id_expr in mon.state_vars:
                    lines.append(f"    acc_{vname} = {id_expr}")
                lines.append("    for sp in range(0, SPLIT_N):")
                lines.append(f"        pbase = (row * SPLIT_N + sp) * {n_state}")
                for idx_s, (vname, _) in enumerate(mon.state_vars):
                    lines.append(f"        loc_{vname} = tl.load(part_ptr + pbase + {idx_s})")
                for cb in mon.combine_template:
                    lines.append(f"        {cb.format(a='acc_', b='loc_')}")
                for ep in spec.row_epilogue_lines:
                    lines.append(f"    {ep}")
                lines.append("    tl.store(out_ptr + row * stride_out_0, out_val)")
        else:
            # Pass 2: streaming elementwise epilogue
            lines.append("    for tile_idx in range(0, n_full):")
            lines.append("        offs = tile_idx * BLOCK_N + base_offs")
            for inp in row_2d_inputs + col_1d_inputs:
                lines.append(f"        {_emit_load_expr(inp, masked=False, evict_first=False)}")
            for el in spec.elem_expr_lines:
                lines.append(f"        {el}")
            for ep in spec.elem_epilogue_lines:
                lines.append(f"        {ep}")
            out_addr = "out_ptr + row * stride_out_0 + (offs if IS_CONTIG else offs * stride_out_1)"
            lines.append(f"        tl.store({out_addr}, out_v)")
            lines.append("    if tail_start < N:")
            lines.append("        offs = tail_start + base_offs")
            lines.append("        mask = offs < N")
            for inp in row_2d_inputs + col_1d_inputs:
                lines.append(f"        {_emit_load_expr(inp, masked=True, evict_first=False)}")
            for el in spec.elem_expr_lines:
                lines.append(f"        {el}")
            for ep in spec.elem_epilogue_lines:
                lines.append(f"        {ep}")
            lines.append(f"        tl.store({out_addr}, out_v, mask=mask)")
        lines.append("")

    elif sched.family == "split_n":
        # 2-pass associative monoid split-reduction across `SPLIT_N` CTAs per row!
        n_state = len(mon.state_vars)
        p1_params = [p for p in k_params if p != "out_ptr" and not p.startswith("stride_out")]
        p1_params.insert(len(spec.inputs), "part_ptr")
        p1_params.append("SPLIT_N: tl.constexpr")
        lines.append("@triton.jit")
        lines.append(f"def _{spec.op_name}_part_kernel({', '.join(p1_params)}):")
        lines.append("    LOG2E: tl.constexpr = 1.4426950408889634")
        lines.append("    row = tl.program_id(0).to(tl.int64)")
        lines.append("    sp = tl.program_id(1).to(tl.int64)")
        if row_1d_inputs and any("ignore_index" in pl for pl in spec.row_prologue_lines):
            lines.append("    tgt = tl.load(targets_ptr + row * stride_targets_0).to(tl.int64)")
            lines.append("    if tgt == ignore_index:")
            lines.append("        return")
        lines.append("    chunk_span = (N + SPLIT_N - 1) // SPLIT_N")
        lines.append("    c_start = sp * chunk_span")
        lines.append("    c_end = tl.minimum(N, c_start + chunk_span)")
        for vname, id_expr in mon.state_vars:
            lines.append(f"    acc_{vname} = {id_expr}")
        lines.append("    base_offs = tl.arange(0, BLOCK_N)")
        lines.append("    n_full = (tl.maximum(0, c_end - c_start)) // BLOCK_N")
        lines.append("    for tile_idx in range(0, n_full):")
        lines.append("        offs = c_start + tile_idx * BLOCK_N + base_offs")
        for inp in row_2d_inputs:
            lines.append(f"        {_emit_load_expr(inp, masked=False, evict_first=sched.evict_first)}")
        for el in spec.elem_expr_lines:
            lines.append(f"        {el}")
        for cr in mon.chunk_reduce_unmasked:
            lines.append(f"        {cr}")
        for cb in mon.combine_template:
            lines.append(f"        {cb.format(a='acc_', b='loc_')}")
        lines.append("    tail_start = c_start + n_full * BLOCK_N")
        lines.append("    if tail_start < c_end:")
        lines.append("        offs = tail_start + base_offs")
        lines.append("        mask = offs < c_end")
        for inp in row_2d_inputs:
            lines.append(f"        {_emit_load_expr(inp, masked=True, evict_first=sched.evict_first)}")
        for el in spec.elem_expr_lines:
            lines.append(f"        {el}")
        for cr in mon.chunk_reduce_masked:
            lines.append(f"        {cr}")
        for cb in mon.combine_template:
            lines.append(f"        {cb.format(a='acc_', b='loc_')}")
        lines.append(f"    pbase = (row * SPLIT_N + sp) * {n_state}")
        for idx_s, (vname, _) in enumerate(mon.state_vars):
            lines.append(f"    tl.store(part_ptr + pbase + {idx_s}, acc_{vname})")
        lines.append("")

        m_params = ["part_ptr"] + k_params + ["SPLIT_N: tl.constexpr"]
        lines.append("@triton.jit")
        lines.append(f"def _{spec.op_name}_merge_kernel({', '.join(m_params)}):")
        lines.append("    LOG2E: tl.constexpr = 1.4426950408889634")
        lines.append("    LN2: tl.constexpr = 0.6931471805599453")
        lines.append("    row = tl.program_id(0).to(tl.int64)")
        for pl in spec.row_prologue_lines:
            lines.append(f"    {pl}")
        for vname, id_expr in mon.state_vars:
            lines.append(f"    acc_{vname} = {id_expr}")
        lines.append("    for sp in range(0, SPLIT_N):")
        lines.append(f"        pbase = (row * SPLIT_N + sp) * {n_state}")
        for idx_s, (vname, _) in enumerate(mon.state_vars):
            lines.append(f"        loc_{vname} = tl.load(part_ptr + pbase + {idx_s})")
        for cb in mon.combine_template:
            lines.append(f"        {cb.format(a='acc_', b='loc_')}")
        for ep in spec.row_epilogue_lines:
            lines.append(f"    {ep}")
        lines.append("    tl.store(out_ptr + row * stride_out_0, out_val)")
        lines.append("")

    # Host launcher (zero @triton.autotune, zero .item() sync, cached scratch for split_n, fast IS_CONTIG dispatch)
    sig_parts = [f"{inp.name}: torch.Tensor" for inp in spec.inputs]
    for sname, sdef in spec.scalar_args:
        sig_parts.append(f"{sname} = {sdef}")
    lines.append("_PART_CACHE: dict[tuple, torch.Tensor] = {}")
    lines.append("")
    lines.append(f"def {spec.fn_name}({', '.join(sig_parts)}) -> torch.Tensor:")
    lines.append(f"    M, N = {spec.primary_input}.shape")
    if spec.output.rank == 1:
        lines.append(f"    out = torch.empty((M,), device={spec.primary_input}.device, dtype={spec.output.dtype_expr})")
    else:
        lines.append(f"    out = torch.empty((M, N), device={spec.primary_input}.device, dtype={spec.output.dtype_expr})")
    lines.append("    if M == 0:")
    lines.append("        return out")
    contig_checks = [f"{i.name}.stride(1) == 1" for i in row_2d_inputs] + [f"{i.name}.stride(0) == 1" for i in col_1d_inputs]
    if spec.output.rank == 2:
        contig_checks.append("out.stride(1) == 1")
    lines.append(f"    is_contig = bool({' and '.join(contig_checks) if contig_checks else 'True'})")

    # Determine runtime BLOCK_N (for single_tile if N > sched.block_n, adapt up via next_pow2; else use baked sched.block_n)
    if sched.family == "single_tile":
        lines.append(f"    bn = max(64, triton.next_power_of_2(N)) if N != {sched.block_n} and N > {sched.block_n} else {sched.block_n}")
    else:
        lines.append(f"    bn = {sched.block_n}")

    # Common stride args
    s_args: list[str] = []
    for inp in spec.inputs:
        if inp.rank == 2:
            s_args.extend([f"{inp.name}.stride(0)", f"{inp.name}.stride(1)"])
        else:
            s_args.append(f"{inp.name}.stride(0)")
    out_s_args = ["out.stride(0)", "out.stride(1)"] if spec.output.rank == 2 else ["out.stride(0)"]
    in_names = [inp.name for inp in spec.inputs]
    sc_names = [sn for sn, _ in spec.scalar_args]

    if sched.family in ("single_tile", "chunked_1cta"):
        call_args = in_names + ["out"] + s_args + out_s_args + ["N"] + sc_names
        if sched.family == "chunked_1cta" and spec.output.rank == 1 and spec.supports_split_n:
            n_state = len(mon.state_vars)
            lines.append("    if M <= 1280 and N >= 49152:")
            lines.append(f"        key = (M, 2, {spec.primary_input}.device)")
            lines.append("        part = _PART_CACHE.get(key)")
            lines.append("        if part is None:")
            lines.append(f"            part = torch.empty((M, 2, {n_state}), device={spec.primary_input}.device, dtype=torch.float32)")
            lines.append("            _PART_CACHE[key] = part")
            p1_args = in_names + ["part"] + s_args + ["N"] + sc_names
            lines.append(
                f"        _{spec.op_name}_wave_part_kernel[(M, 2)]("
                f"{', '.join(p1_args)}, "
                f"BLOCK_N=bn, IS_CONTIG=is_contig, SPLIT_N=2, num_warps={sched.num_warps}, num_stages={sched.num_stages})"
            )
            m_args = ["part"] + in_names + ["out"] + s_args + out_s_args + ["N"] + sc_names
            lines.append(
                f"        _{spec.op_name}_wave_merge_kernel[(M,)]("
                f"{', '.join(m_args)}, "
                f"BLOCK_N=bn, IS_CONTIG=is_contig, SPLIT_N=2, num_warps=1, num_stages=1)"
            )
            lines.append("        return out")
        lines.append(
            f"    _{spec.op_name}_kernel[(M,)]("
            f"{', '.join(call_args)}, "
            f"BLOCK_N=bn, IS_CONTIG=is_contig, num_warps={sched.num_warps}, num_stages={sched.num_stages})"
        )
    else:
        n_state = len(mon.state_vars)
        lines.append(f"    key = (M, {sched.split_n}, {spec.primary_input}.device)")
        lines.append("    part = _PART_CACHE.get(key)")
        lines.append("    if part is None:")
        lines.append(f"        part = torch.empty((M, {sched.split_n}, {n_state}), device={spec.primary_input}.device, dtype=torch.float32)")
        lines.append("        _PART_CACHE[key] = part")
        p1_args = in_names + ["part"] + s_args + ["N"] + sc_names
        lines.append(
            f"    _{spec.op_name}_part_kernel[(M, {sched.split_n})]("
            f"{', '.join(p1_args)}, "
            f"BLOCK_N=bn, IS_CONTIG=is_contig, SPLIT_N={sched.split_n}, num_warps={sched.num_warps}, num_stages={sched.num_stages})"
        )
        m_args = ["part"] + in_names + ["out"] + s_args + out_s_args + ["N"] + sc_names
        lines.append(
            f"    _{spec.op_name}_merge_kernel[(M,)]("
            f"{', '.join(m_args)}, "
            f"BLOCK_N=bn, IS_CONTIG=is_contig, SPLIT_N={sched.split_n}, num_warps=1, num_stages=1)"
        )
    lines.append("    return out")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 0-GPU Offline PTX Pareto Pruner + Optional P0-Locked GPU Static Baker
# ---------------------------------------------------------------------------

def _compile_signature_for_spec(
    spec: RowMonoidSpec,
    sched: ScheduleCandidate,
    *,
    sample_dtypes: dict[str, str],
) -> dict[str, Any]:
    """Build exact `ASTSource` signature dict for clean-subprocess 0-GPU `ptxas -v` audit."""
    sig: dict[str, str] = {}
    for inp in spec.inputs:
        sig[f"{inp.name}_ptr"] = f"*{sample_dtypes.get(inp.name, 'bf16')}"
    if sched.family == "split_n":
        sig["part_ptr"] = "*fp32"
        kname = f"_{spec.op_name}_part_kernel"
    else:
        out_dt = "fp32" if "float32" in spec.output.dtype_expr else sample_dtypes.get(spec.primary_input, "bf16")
        sig["out_ptr"] = f"*{out_dt}"
        kname = f"_{spec.op_name}_kernel"
    for inp in spec.inputs:
        if inp.rank == 2:
            sig[f"stride_{inp.name}_0"] = "i64"
            sig[f"stride_{inp.name}_1"] = "i64"
        else:
            sig[f"stride_{inp.name}_0"] = "i64"
    if sched.family != "split_n":
        sig["stride_out_0"] = "i64"
        if spec.output.rank == 2:
            sig["stride_out_1"] = "i64"
    sig["N"] = "i32"
    for sname, sdef in spec.scalar_args:
        sig[sname] = "fp32" if ("." in sdef or "e" in sdef.lower()) else "i32"
    consts: dict[str, Any] = {"BLOCK_N": int(sched.block_n), "IS_CONTIG": True}
    if sched.family == "split_n":
        consts["SPLIT_N"] = int(sched.split_n)
    return {
        "name": kname,
        "signature": sig,
        "constexprs": consts,
        "options": {"num_warps": int(sched.num_warps), "num_stages": int(sched.num_stages)},
    }


def synthesize_and_select_zero_llm(
    spec: RowMonoidSpec,
    *,
    sample_m: int,
    sample_n: int,
    sample_dtypes: dict[str, str] | None = None,
    gpu_preset: str = "rtx5090",
    max_survivors: int = 5,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Full 0-LLM, 0-GPU synthesis pipeline: enumerate -> emit -> `ptxas -v` audit -> Lean Pareto prune."""
    from proofline.hardware.triton_offline_audit import (
        offline_compile_specs_in_clean_subprocess,
        pareto_prune_offline_configs,
    )

    t0 = time.perf_counter()
    dtypes = sample_dtypes or {spec.primary_input: "bf16"}
    cands = enumerate_schedules(spec, sample_m=sample_m, sample_n=sample_n, gpu_preset=gpu_preset)

    work_dir = out_dir if out_dir is not None else Path(tempfile.mkdtemp(prefix=f"pl_synth_{spec.op_name}_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    # Batch 0-GPU compile per unique (family, block_n, split_n) source module (different warps/stages share source!)
    # Group candidates by source code key so we minimize file writes & subprocesses
    audited: list[dict[str, Any]] = []
    source_map: dict[str, str] = {}
    groups: dict[tuple[str, int, int, bool], list[ScheduleCandidate]] = {}
    for c in cands:
        src = synthesize_triton_module(spec, c)
        source_map[c.schedule_id] = src
        groups.setdefault((c.family, c.block_n, c.split_n, c.evict_first), []).append(c)

    from concurrent.futures import ThreadPoolExecutor

    repo_root = str(Path(__file__).resolve().parents[2])

    def _audit_group(item: tuple[tuple[str, int, int, bool], list[ScheduleCandidate]]) -> list[dict[str, Any]]:
        (_fam, _bn, _sp, _ev), grp = item
        rep_cand = grp[0]
        mod_path = work_dir / f"{rep_cand.schedule_id}.py"
        mod_path.write_text(source_map[rep_cand.schedule_id], encoding="utf-8")
        specs = [_compile_signature_for_spec(spec, c, sample_dtypes=dtypes) for c in grp]
        res_list = offline_compile_specs_in_clean_subprocess(mod_path, specs, gpu_preset=gpu_preset, repo_root=repo_root)
        rows_out: list[dict[str, Any]] = []
        for c, oc in zip(grp, res_list):
            rows_out.append({
                "schedule_id": c.schedule_id,
                "family": c.family,
                "block_n": c.block_n,
                "split_n": c.split_n,
                "num_warps": c.num_warps,
                "num_stages": c.num_stages,
                "ok": bool(oc.get("ok")),
                "n_regs": oc.get("n_regs"),
                "n_spills": oc.get("n_spills"),
                "spill_bytes": oc.get("spill_bytes"),
                "shared_bytes": oc.get("shared_bytes"),
                "active_ctas_per_sm": oc.get("active_ctas_per_sm"),
                "warp_occupancy_pct": oc.get("warp_occupancy_pct"),
                "limiter": oc.get("limiter"),
                "error": oc.get("error"),
            })
        return rows_out

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(groups)))) as ex:
        for grp_rows in ex.map(_audit_group, list(groups.items())):
            audited.extend(grp_rows)

    # Apply Lean-verified Pareto pruning within each (family, block_n, split_n) and across overall frontier
    pruned_all: list[dict[str, Any]] = []
    infeasible_total = 0
    dominated_total = 0
    for (_fam, _bn, _sp, _ev), grp in groups.items():
        gids = {c.schedule_id for c in grp}
        rows = [a for a in audited if a["schedule_id"] in gids]
        pr = pareto_prune_offline_configs(rows, max_survivors=2)
        infeasible_total += int(pr.get("infeasible_count", 0))
        dominated_total += int(pr.get("dominated_count", 0))
        pruned_all.extend(pr["survivors"])

    # Rank survivors cleanly: prefer single_tile (1.0x HBM pass) if present, zero spills, high occupancy, wider block_n
    def _rank_key(r: dict[str, Any]) -> tuple[Any, ...]:
        fam_pri = 0 if r["family"] == "single_tile" else (1 if r["family"] == "chunked_1cta" else 2)
        return (
            fam_pri,
            int(r.get("n_spills") or 0),
            -(float(r.get("warp_occupancy_pct") or 0.0)),
            -int(r.get("block_n") or 0),
            int(r.get("shared_bytes") or 0),
        )

    pruned_all.sort(key=_rank_key)
    survivors = pruned_all[:max_survivors]

    # Write final surviving modules to work_dir
    for s in survivors:
        sid = s["schedule_id"]
        p = work_dir / f"{sid}.py"
        p.write_text(source_map[sid], encoding="utf-8")
        s["path"] = str(p)

    return {
        "op_name": spec.op_name,
        "gpu_preset": gpu_preset,
        "total_candidates": len(cands),
        "infeasible_pruned": infeasible_total,
        "dominated_pruned": dominated_total,
        "survivors": survivors,
        "best_zero_gpu_candidate": survivors[0] if survivors else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
