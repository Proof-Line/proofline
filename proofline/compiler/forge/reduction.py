"""Reduction for kernel_forge."""

from __future__ import annotations

from collections.abc import Mapping
from textwrap import indent
from typing import Any

from proofline._utils import ceil_div, strict_int
from proofline.compiler.forge.common import _next_pow2, _register_option
from proofline.compiler.forge.launches import _emit_cuda_graph_wrapper
from proofline.hardware.constraints import ConstraintIR
from proofline.scheduling.defaults import workspace_domain


def _reduction_override(
    problem: Mapping[str, Any],
    best: Mapping[str, Any],
    overrides: Mapping[str, Any],
    warps: int,
    *,
    target: ConstraintIR,
    max_regs: int,
    max_workspace_bytes: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Re-price an edit by intersecting the physical domain, not the shortlist."""
    from proofline.scheduling.reduction import resolve_reduction_trial

    coordinates: dict[str, int] = {"num_warps": warps}
    for key in ("split_row", "iteration_elements", "vector_elems", "chunk_hidden_dim"):
        if overrides.get(key) is not None:
            coordinates[key] = strict_int(overrides[key], key, min_val=1)
    if "split_row" not in coordinates:
        coordinates["split_row"] = int(best.get("split_row", 1))
    op: str = problem["op_kind"]
    width: int = problem["hidden_dim"]
    rows: int = problem["num_rows"]
    candidate: dict[str, Any] | None = resolve_reduction_trial(
        num_rows=rows,
        hidden_dim=width,
        op_kind=op,
        dtype=problem["dtype"],
        device=target,
        max_regs_per_thread=max_regs,
        max_workspace_bytes=max_workspace_bytes,
        coordinates=coordinates,
    )
    if candidate is not None and overrides.get("regime") in (None, candidate["regime"]):
        return candidate, True

    # Editable scaffolds outside the physical study carry geometry only.
    # A new split count changes the partition, tail and workspace together.
    split: int = coordinates["split_row"]
    threads: int = warps * target.limits.warp_size
    vector: int = coordinates.get("vector_elems", int(best.get("vector_elems", 1)))
    align: int = max(2, vector) if op == "rmsnorm_residual_rope" else vector
    chunk: int = width if split == 1 else ceil_div(width, split * align) * align
    chunk = coordinates.get("chunk_hidden_dim", chunk)
    tile: int = coordinates.get(
        "iteration_elements", min(_next_pow2(chunk), threads * vector)
    )
    words: int = problem["partial_words"] if split > 1 else 0
    scalar: bool = op == "cross_entropy"
    if split > 1:
        regime: str = "split_row_online_merge" if scalar else "split_row_two_kernel"
    else:
        regime = "looped_online_one_pass" if scalar else "looped_two_pass"
    return {
        "regime": overrides.get("regime", regime),
        "num_warps": warps,
        "block_threads": threads,
        "split_row": split,
        "split_alignment": align,
        "chunk_hidden_dim": chunk,
        "iteration_elements": tile,
        "vector_elems": vector,
        "partial_words": words,
        "workspace_bytes": rows * split * words * 4,
        **workspace_domain(
            problem.get("workspace_capacity_bytes"), max_workspace_bytes
        ),
        "merge_iteration_elements": min(threads, _next_pow2(split)) if split > 1 else 0,
    }, False


def _tensor_arguments(names: tuple[str, ...]) -> tuple[str, str, str]:
    """Bind the same tensor/stride ABI on both sides of a stage launch."""
    params: list[str] = []
    actual: list[str] = []
    auxiliary: list[int] = []
    for name in names:
        # Independently aligned weights or angles can force a different
        # register layout from a strided row's stores. Triton then inserts
        # a tile-sized shared transpose. Let row alignment own the layout.
        if name in ("w", "b", "cos", "sin", "residual"):
            auxiliary.append(len(params))
        params.extend((f"{name}_ptr", f"{name}_rs"))
        actual.extend((name, f"{name}.stride(0)"))
        if name in ("x", "y", "u", "residual", "cos", "sin"):
            params.append(f"{name}_cs")
            actual.append(f"{name}.stride(1)")
    decorator: str = (
        f"@triton.jit(do_not_specialize={auxiliary})" if auxiliary else "@triton.jit"
    )
    return decorator, ", ".join(params), ", ".join(actual)


def _render_reduction_triton(
    op_kind: str,
    hidden_dim: int,
    bs: Mapping[str, Any],
    include_wrapper: bool,
    *,
    maxnreg: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
) -> str:
    """Share local statistics and output code between the two ownership protocols."""
    op: str = op_kind
    options: Mapping[str, Any] = config_overrides or {}
    accum: str = "tl.float32" if options.get("fp32_accum", True) else "tl.float16"
    fast: bool = bool(options.get("fast_math_sfu", False))
    wrapper: str = (
        ("\n\n" + _emit_cuda_graph_wrapper("FusedReduction", True))
        if include_wrapper
        else ""
    )
    split: int = int(bs.get("split_row", 1))
    warps: int = int(bs.get("num_warps", 1))
    tile: int = int(bs.get("iteration_elements", _next_pow2(hidden_dim)))
    loop: str = "0, N" if split == 1 else "start, stop"
    scalar: bool = op == "cross_entropy"
    paired: bool = op == "rmsnorm_residual_rope"
    online: bool = scalar or op == "softmax"
    centered: bool = op == "layernorm"
    flags: str = f"num_warps={warps}, num_stages=1{_register_option(maxnreg)}"
    rsqrt: str = "tl.extra.cuda.libdevice.rsqrt" if fast else "tl.rsqrt"

    def exp(value: str) -> str:
        return (
            f"tl.math.exp2(({value}) * 1.4426950408889634)"
            if fast
            else f"tl.exp({value})"
        )

    # Every record is completely initialized, including CTAs beyond the end
    # of a shorter live row. Inactive shards merge as the identity element.
    local_inputs: tuple[str, ...] = ("x",)
    output_inputs: tuple[str, ...]
    signature: str
    setup: str = "    y = torch.empty_like(x)"
    returned: str = "y"
    step: str
    combine: str
    finish: str
    apply: str
    fields: tuple[str, ...]
    init: str
    padding: str = "float('-inf')" if online else "0.0"
    if online:
        fields = ("maximum", "denominator") + (("target_logit",) if scalar else ())
        init = "maximum = float('-inf')\ndenominator = 0.0"
        # The safe exponent origin handles leading tiles of masked logits.
        step = f"""new_max = tl.maximum(maximum, tl.max(value, axis=0))
origin = tl.where(new_max == float('-inf'), 0.0, new_max)
denominator = denominator * {exp("maximum - origin")} + tl.sum({exp("value - origin")}, axis=0)
maximum = new_max"""
        combine = f"""local_max = tl.load(stats + ids, mask=valid, other=float('-inf'))
local_sum = tl.load(stats + SPLITS + ids, mask=valid, other=0.0)
new_max = tl.maximum(maximum, tl.max(local_max, axis=0))
origin = tl.where(new_max == float('-inf'), 0.0, new_max)
denominator = denominator * {exp("maximum - origin")} + tl.sum(local_sum * {exp("local_max - origin")}, axis=0)
maximum = new_max"""
        if scalar:
            signature = "logits: torch.Tensor, targets: torch.Tensor"
            dtype: str = "torch.float32" if accum == "tl.float32" else "logits.dtype"
            setup = f"    x = logits\n    loss = torch.empty((rows,), device=x.device, dtype={dtype})"
            returned = "loss"
            local_inputs = ("x", "targets")
            output_inputs = ("loss",)
            init += "\ntarget_logit = 0.0"
            step += "\ntarget_logit += tl.sum(tl.where(mask & (cols == target), value, 0.0), axis=0)"
            combine += "\ntarget_logit += tl.sum(tl.load(stats + 2 * SPLITS + ids, mask=valid, other=0.0), axis=0)"
            log: str = (
                "tl.math.log2(denominator) * 0.6931471805599453"
                if fast
                else "tl.log(denominator)"
            )
            finish = f"loss = (maximum - target_logit) + {log}\ntl.store(loss_ptr + row * loss_rs, loss)"
            apply = ""
        else:
            signature = "x: torch.Tensor"
            output_inputs = ("x", "y")
            finish = (
                "inverse = tl.extra.cuda.libdevice.fast_dividef(1.0, denominator)"
                if fast
                else "inverse = 1.0 / denominator"
            )
            apply = f"""value = tl.load(x_ptr + row * x_rs + cols * x_cs, mask=mask, other=float('-inf')).to({accum})
result = {exp("value - maximum")} * inverse"""
    elif centered:
        # Combine central moments using the parallel variance identity.
        # Counts follow from shard boundaries and require no workspace word.
        signature = (
            "x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5"
        )
        output_inputs = ("x", "w", "b", "y")
        fields = ("mean", "m2")
        init = "count = 0.0\nmean = 0.0\nm2 = 0.0"
        update: str = """total = count + size
delta = tile_mean - mean
weight = size / tl.maximum(total, 1.0)
m2 += tile_m2 + delta * delta * count * weight
mean += delta * weight
count = total"""
        step = (
            """size = tl.minimum(stop - col0, BLOCK_N).to(tl.float32)
tile_mean = tl.sum(value, axis=0) / size
centered = tl.where(mask, value - tile_mean, 0.0)
tile_m2 = tl.sum(centered * centered, axis=0)
"""
            + update
        )
        combine = (
            """means = tl.load(stats + ids, mask=valid, other=0.0)
moments = tl.load(stats + SPLITS + ids, mask=valid, other=0.0)
sizes = tl.where(valid, tl.minimum(chunk, N - ids * chunk), 0).to(tl.float32)
size = tl.sum(sizes, axis=0)
tile_mean = tl.sum(means * sizes, axis=0) / tl.maximum(size, 1.0)
deviation = means - tile_mean
tile_m2 = tl.sum(moments + sizes * deviation * deviation, axis=0)
"""
            + update
        )
        finish = f"rstd = {rsqrt}(tl.maximum(m2 / N, 0.0) + eps)"
        apply = f"""value = tl.load(x_ptr + row * x_rs + cols * x_cs, mask=mask, other=0.0).to({accum})
weight = tl.load(w_ptr + cols * w_rs, mask=mask, other=1.0).to({accum})
bias = tl.load(b_ptr + cols * b_rs, mask=mask, other=0.0).to({accum})
result = (value - mean) * rstd * weight + bias"""
    else:
        fields = ("sum_sq",)
        init = "sum_sq = 0.0"
        step = "sum_sq += tl.sum(value * value, axis=0)"
        combine = (
            "sum_sq += tl.sum(tl.load(stats + ids, mask=valid, other=0.0), axis=0)"
        )
        finish = f"rstd = {rsqrt}(sum_sq / N + eps)"
        if paired:
            tile = max(2, tile)
            signature = "x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6"
            setup += "\n    u = torch.empty_like(x)"
            returned = "y, u"
            local_inputs = ("x", "residual", "u")
            output_inputs = ("u", "w", "cos", "sin", "y")
            step = (
                f"""value += tl.load(residual_ptr + row * residual_rs + cols * residual_cs, mask=mask, other=0.0).to({accum})
tl.store(u_ptr + row * u_rs + cols * u_cs, value, mask=mask)
"""
                + step
            )
            apply = f"""pairs = col0 // 2 + tl.arange(0, BLOCK_N // 2)
even = 2 * pairs
odd = even + 1
mask = odd < stop
left = tl.load(u_ptr + row * u_rs + even * u_cs, mask=mask, other=0.0).to({accum})
right = tl.load(u_ptr + row * u_rs + odd * u_cs, mask=mask, other=0.0).to({accum})
left = left * rstd * tl.load(w_ptr + even * w_rs, mask=mask, other=1.0).to({accum})
right = right * rstd * tl.load(w_ptr + odd * w_rs, mask=mask, other=1.0).to({accum})
cs = tl.load(cos_ptr + row * cos_rs + pairs * cos_cs, mask=mask, other=1.0).to({accum})
sn = tl.load(sin_ptr + row * sin_rs + pairs * sin_cs, mask=mask, other=0.0).to({accum})
tl.store(y_ptr + row * y_rs + even * y_cs, left * cs - right * sn, mask=mask)
tl.store(y_ptr + row * y_rs + odd * y_cs, left * sn + right * cs, mask=mask)"""
        else:
            signature = "x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6"
            output_inputs = ("x", "w", "y")
            apply = f"""value = tl.load(x_ptr + row * x_rs + cols * x_cs, mask=mask, other=0.0).to({accum})
weight = tl.load(w_ptr + cols * w_rs, mask=mask, other=1.0).to({accum})
result = value * rstd * weight"""

    local_init: str = init
    if scalar:
        local_init += "\ntarget = tl.load(targets_ptr + row * targets_rs)"
    if not scalar:
        if not paired:
            apply = "cols = col0 + tl.arange(0, BLOCK_N)\nmask = cols < stop\n" + apply
            apply += "\ntl.store(y_ptr + row * y_rs + cols * y_cs, result, mask=mask)"
        finish += f"\nfor col0 in range({loop}, BLOCK_N):\n" + indent(apply, "    ")
    eps: str = "" if online else "eps, "
    matrix: str = "logits" if scalar else "x"
    check_pairs: str = (
        "    if N % 2:\n        raise ValueError('Adjacent RoPE pairs require an even width')\n"
        if paired
        else ""
    )
    returns: str = "tuple[torch.Tensor, torch.Tensor]" if paired else "torch.Tensor"
    launch: str = f"""def launch_proofline_reduction({signature}) -> {returns}:
    rows, N = {matrix}.shape
{check_pairs}{setup}
    if rows == 0:
        return {returned}"""
    local: str = f"""{indent(local_init, "    ")}
    for col0 in range({loop}, BLOCK_N):
        cols = col0 + tl.arange(0, BLOCK_N)
        mask = cols < stop
        value = tl.load(x_ptr + row * x_rs + cols * x_cs, mask=mask, other={padding}).to({accum})
{indent(step, "        ")}"""
    if split == 1:
        inputs: tuple[str, ...] = tuple(dict.fromkeys((*local_inputs, *output_inputs)))
        shader, params, call = _tensor_arguments(inputs)
        # Rotation pairs in the second pass can read U written by another
        # lane. The split path obtains this ordering at the grid boundary.
        if paired:
            finish = "tl.debug_barrier()\n" + finish
        return f'''"""Proofline Forge {op}: one streaming CTA per row, BLOCK_N={tile}, warps={warps}."""
import torch
import triton
import triton.language as tl


{shader}
def proofline_fused_reduction_kernel({params}, N, {eps}BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    stop = N
{local}
{indent(finish, "    ")}


{launch}
    proofline_fused_reduction_kernel[(rows,)]({call}, N, {eps}BLOCK_N={tile}, {flags})
    return {returned}
{wrapper}'''

    alignment: int = bs["split_alignment"]
    chunk: int = bs["chunk_hidden_dim"]
    merge_tile: int = bs["merge_iteration_elements"]
    words: int = bs["partial_words"]
    capacity: int | None = bs.get(
        "workspace_limit_bytes", bs.get("workspace_capacity_bytes")
    )
    if words != len(fields):
        raise ValueError(f"{op} requires {len(fields)} partial words, got {words}")
    owner: str = """    pid = tl.program_id(0).to(tl.int64)
    local_row = pid // SPLITS
    row = first_row + local_row
    shard = pid % SPLITS
    start = shard * chunk
    stop = tl.minimum(start + chunk, N)"""
    merge_owner: str = (
        "    local_row = tl.program_id(0).to(tl.int64)\n    row = first_row + local_row"
        if scalar
        else owner
    )
    stores: str = "\n".join(
        f"    tl.store(stats + {index} * SPLITS + shard, {field})"
        for index, field in enumerate(fields)
    )
    merge_blocks: str = "count" if scalar else f"count * {split}"
    # A launcher may receive a taller tensor than the study. Reuse its
    # partial buffer in row batches under the exact same workspace ceiling.
    batch: str = (
        "rows" if capacity is None else f"min(rows, {capacity // (split * words * 4)})"
    )
    local_jit, local_params, local_call = _tensor_arguments(local_inputs)
    merge_jit, merge_params, merge_call = _tensor_arguments(output_inputs)
    return f'''"""Proofline Forge {op}: {split} aligned shards, FP32 {", ".join(fields)}; merge in ascending shard tiles."""
import torch
import triton
import triton.language as tl


{local_jit}
def proofline_fused_reduction_kernel({local_params}, partial, first_row, N, chunk, SPLITS: tl.constexpr, BLOCK_N: tl.constexpr):
{owner}
    stats = partial + local_row * ({words} * SPLITS)
{local}
{stores}


{merge_jit}
def proofline_reduction_merge_kernel({merge_params}, partial, first_row, N, chunk, {eps}SPLITS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr):
{merge_owner}
    stats = partial + local_row * ({words} * SPLITS)
{indent(init, "    ")}
    for off in range(0, SPLITS, BLOCK_S):
        ids = (off + tl.arange(0, BLOCK_S)).to(tl.int64)
        valid = (ids < SPLITS) & (ids * chunk < N)
{indent(combine, "        ")}
{indent(finish, "    ")}


{launch}
    batch = {batch}
    if batch == 0:
        raise ValueError("The edited split exceeds the workspace capacity for one row")
    chunk = {chunk} if N == {hidden_dim} else triton.cdiv(N, {split * alignment}) * {alignment}
    if chunk * {split} < N or chunk % {2 if paired else 1}:
        raise ValueError("The edited shard boundaries must cover a full row without breaking pairs")
    partial = torch.empty((batch, {words}, {split}), device=x.device, dtype=torch.float32)
    for first in range(0, rows, batch):
        count = min(batch, rows - first)
        proofline_fused_reduction_kernel[(count * {split},)]({local_call}, partial, first, N, chunk, SPLITS={split}, BLOCK_N={tile}, {flags})
        proofline_reduction_merge_kernel[({merge_blocks},)]({merge_call}, partial, first, N, chunk, {eps}SPLITS={split}, BLOCK_N={tile}, BLOCK_S={merge_tile}, {flags})
    return {returned}
{wrapper}'''
