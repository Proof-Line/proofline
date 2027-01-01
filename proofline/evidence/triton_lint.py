"""Preflight advice for Triton programs."""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._native import hardware
from proofline.config import Catalog, effective_settings, settings
from proofline.evidence._shapes import _prod
from proofline.evidence.triton_launch import launch_parameters
from proofline.hardware.devices import GPU

if TYPE_CHECKING:
    from proofline.engine.expression import Expression
    from proofline.evidence.inspection import Inspection, TritonInvocation
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import SemanticInput

_COLUMNS: tuple[str, ...] = (
    "M",
    "N",
    "K",
    "stages",
    "element_bytes",
    "loops",
    "loads",
    "stores",
    "dots",
    "special",
    "reductions",
)


@dataclass(frozen=True)
class _KernelModel:
    loop_multiplier: int
    sfu: tuple[str, ...]
    reductions: tuple[str, ...]
    low_wave_fill: float
    warn_wave_fill: float
    target_wave_fill: float
    block_m: int
    block_n: int
    block_k: int
    stages: int
    smem_bytes: Expression
    work: Expression
    traffic: Expression


def _model(name: str, row: Mapping[str, Any]) -> _KernelModel:
    from proofline.engine import compile_expression

    for field in ("loop_multiplier", "block_m", "block_n", "block_k", "stages"):
        if type(row[field]) is not int or row[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    for field in ("sfu", "reductions"):
        if not isinstance(row[field], tuple) or any(not isinstance(s, str) for s in row[field]):
            raise ValueError(f"{field} must contain operator names")
    params: dict[str, Any] = dict(row)
    for field in ("smem_bytes", "work", "traffic"):
        params[field] = compile_expression(row[field], _COLUMNS)
    model: _KernelModel = _KernelModel(**params)
    if not 0 <= model.low_wave_fill <= model.warn_wave_fill <= model.target_wave_fill <= 1:
        raise ValueError("expected 0 ≤ low_wave_fill ≤ warn_wave_fill ≤ target_wave_fill ≤ 1")
    return model


_MODELS: Catalog[_KernelModel] = Catalog("triton_lint", _model)


_TRITON_RUNTIME_KWARGS: frozenset[str] = frozenset(
    {
        "num_warps",
        "num_stages",
        "num_ctas",
        "maxnreg",
        "enable_fp_fusion",
        "waves_per_eu",
        "matrix_instr_nonkdim",
        "kpack",
        "debug",
        "warmup",
    }
)


def audit_triton_module_source(source: str, filename: str = "<string>") -> list[dict[str, str]]:
    """Pure-AST, zero-GPU preflight audit for common Triton 3.x compile/launch defects.

    Catches two real-world agent/developer failure modes before burning GPU time:
      1. `TRITON-NON-CONSTEXPR-GLOBAL`: `@triton.jit` kernel referencing a module-level
         global that is NOT instantiated as `tl.constexpr(...)` (raises `NameError` in Triton 3.x).
      2. `TRITON-LAUNCH-ARITY`: `kernel[grid](...)` launch call passing too few/too many
         positional arguments, duplicate keywords, or unknown keyword arguments relative to
         the `@triton.jit` signature (ignoring Triton runtime kwargs like `num_warps`).
    """
    tree = ast.parse(source, filename=filename)
    findings: list[dict[str, str]] = []

    non_constexpr_globals: set[str] = set()
    for top in tree.body:
        if isinstance(top, ast.Assign):
            rhs = ast.unparse(top.value)
            is_ce = "constexpr(" in rhs
            for tgt in top.targets:
                if isinstance(tgt, ast.Name) and not is_ce:
                    non_constexpr_globals.add(tgt.id)
        elif isinstance(top, ast.AnnAssign) and isinstance(top.target, ast.Name):
            rhs = ast.unparse(top.value) if top.value is not None else ""
            if "constexpr(" not in rhs:
                non_constexpr_globals.add(top.target.id)

    kernel_defs: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        is_jit = False
        for dec in node.decorator_list:
            d_txt = ast.unparse(dec)
            if "triton.jit" in d_txt or "triton.autotune" in d_txt:
                is_jit = True
                break
        if not is_jit:
            continue
        kernel_defs[node.name] = node

        local_names: set[str] = (
            {a.arg for a in node.args.posonlyargs}
            | {a.arg for a in node.args.args}
            | {a.arg for a in node.args.kwonlyargs}
        )
        if node.args.vararg is not None:
            local_names.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            local_names.add(node.args.kwarg.arg)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local_names.add(sub.id)
        bad_refs: list[tuple[str, int]] = []
        seen_bad: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id in non_constexpr_globals and sub.id not in local_names and sub.id not in seen_bad:
                    seen_bad.add(sub.id)
                    bad_refs.append((sub.id, getattr(sub, "lineno", 0)))
        if bad_refs:
            ref_desc = ", ".join(f"{name}@L{ln}" for name, ln in bad_refs)
            findings.append(
                {
                    "code": "TRITON-NON-CONSTEXPR-GLOBAL",
                    "severity": "high",
                    "message": (
                        f"@triton.jit kernel '{node.name}' references non-constexpr module global(s): {ref_desc}. "
                        "Pass them as ': tl.constexpr' parameters, wrap with tl.constexpr(...), or inline literals."
                    ),
                }
            )

    # Check kernel[grid](...) launch arity and keyword names against kernel_defs
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)):
            continue
        target = node.func.value
        kname = target.id if isinstance(target, ast.Name) else (target.attr if isinstance(target, ast.Attribute) else "")
        if kname not in kernel_defs:
            continue
        kdef = kernel_defs[kname]
        # Skip strict arity checks when @triton.autotune injects meta kwargs
        has_autotune = any("autotune" in ast.unparse(d) for d in kdef.decorator_list)
        all_pos = [*kdef.args.posonlyargs, *kdef.args.args]
        pos_names = [a.arg for a in all_pos]
        kwonly_names = [a.arg for a in kdef.args.kwonlyargs]
        all_param_names = set(pos_names) | set(kwonly_names)
        n_pos_defaults = len(kdef.args.defaults)
        req_pos_names = pos_names[: len(pos_names) - n_pos_defaults]
        req_kwonly_names = [
            a.arg for a, dv in zip(kdef.args.kwonlyargs, kdef.args.kw_defaults) if dv is None
        ]

        has_star_args = any(isinstance(a, ast.Starred) for a in node.args)
        has_star_kwargs = any(kw.arg is None for kw in node.keywords)
        call_kw_names = [kw.arg for kw in node.keywords if kw.arg is not None]
        user_kw_names = [k for k in call_kw_names if k not in _TRITON_RUNTIME_KWARGS]

        if kdef.args.kwarg is None:
            unknown_kw = [k for k in user_kw_names if k not in all_param_names]
            if unknown_kw:
                findings.append(
                    {
                        "code": "TRITON-LAUNCH-ARITY",
                        "severity": "high",
                        "message": (
                            f"Launch '{kname}[...]' at L{getattr(node, 'lineno', 0)} passes unknown keyword argument(s): "
                            f"{', '.join(unknown_kw)}."
                        ),
                    }
                )

        if not has_star_args and not has_star_kwargs and not has_autotune:
            n_pos_given = len(node.args)
            if kdef.args.vararg is None and n_pos_given > len(pos_names):
                findings.append(
                    {
                        "code": "TRITON-LAUNCH-ARITY",
                        "severity": "high",
                        "message": (
                            f"Launch '{kname}[...]' at L{getattr(node, 'lineno', 0)} passes {n_pos_given} positional "
                            f"arg(s) but kernel accepts at most {len(pos_names)}."
                        ),
                    }
                )
            covered = set(pos_names[:n_pos_given]) | set(user_kw_names)
            dup_pos_kw = [k for k in user_kw_names if k in set(pos_names[:n_pos_given])]
            if dup_pos_kw:
                findings.append(
                    {
                        "code": "TRITON-LAUNCH-ARITY",
                        "severity": "high",
                        "message": (
                            f"Launch '{kname}[...]' at L{getattr(node, 'lineno', 0)} passes parameter(s) both "
                            f"positionally and by keyword: {', '.join(dup_pos_kw)}."
                        ),
                    }
                )
            missing = [p for p in (*req_pos_names, *req_kwonly_names) if p not in covered]
            if missing:
                findings.append(
                    {
                        "code": "TRITON-LAUNCH-ARITY",
                        "severity": "high",
                        "message": (
                            f"Launch '{kname}[...]' at L{getattr(node, 'lineno', 0)} is missing {len(missing)} "
                            f"required argument(s): {', '.join(missing[:8])}."
                        ),
                    }
                )

    return findings


def default_block_m() -> int:
    """Dimension assumed by the linter and unmasked-store analysis when unspecified."""
    return _MODELS["default"].block_m


def validate_catalogs() -> None:
    launch_parameters(None, None)
    limit: int = settings("verify_ptx")["max_dim"]
    if type(limit) is not int or limit <= 0:
        raise ValueError("defaults.verify_ptx.max_dim must be a positive integer")
    magnitude: float = settings("verify_ptx")["input_bound"]
    if type(magnitude) not in (int, float) or magnitude <= 0:
        raise ValueError("defaults.verify_ptx.input_bound must be a positive number")


def lint_triton_kernel(
    kernel_obj: Any,
    *,
    grid: int | tuple[int, ...] | None = None,
    block_sizes: dict[str, int] | None = None,
    tensor_bytes_read: float | None = None,
    tensor_bytes_written: float | None = None,
    dtype: str | None = None,
    gpu: GPU | str | ConstraintIR | None = None,
    constraints: ConstraintIR | None = None,
    ir: SemanticInput | Mapping[str, Any] | Path | None = None,
    region: str | int | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    verify_symbolic: bool = True,
    max_dim: int | None = None,
) -> dict[str, Any]:
    """Static pre-GPU Roofline, SM-wave, SMEM-tile, coalescing, and optional Z3 symbolic safety audit for a `@triton.jit` kernel."""
    from proofline.evidence.inspection import TritonInvocation, inspection

    if gpu is not None and constraints is not None:
        raise ValueError("Supply either gpu or constraints, not both")
    defaults: Mapping[str, Any] = effective_settings("lint_triton")
    with inspection(
        constraints or gpu or defaults["gpu"],
        ir,
        region,
        dtype,
        defaults["dtype"],
        batch_size,
        prompt_len,
        context_len,
    ) as scope:
        call: TritonInvocation = TritonInvocation.resolve(kernel_obj, grid, block_sizes)
        return _lint_triton(
            call,
            scope=scope,
            tensor_bytes_read=tensor_bytes_read,
            tensor_bytes_written=tensor_bytes_written,
            verify_symbolic=verify_symbolic,
            max_dim=max_dim,
        )


def _lint_triton(
    call: TritonInvocation,
    *,
    scope: Inspection,
    tensor_bytes_read: float | None = None,
    tensor_bytes_written: float | None = None,
    verify_symbolic: bool = True,
    max_dim: int | None = None,
) -> dict[str, Any]:
    """Cost the parsed kernel and its concrete launch on one pinned target."""
    if max_dim is None:
        max_dim = settings("verify_ptx")["max_dim"]
    if not isinstance(verify_symbolic, bool):
        raise ValueError(f"verify_symbolic must be a bool, got {verify_symbolic!r}")
    if isinstance(max_dim, bool) or not isinstance(max_dim, int) or max_dim <= 0:
        raise ValueError(f"max_dim must be a positive integer, got {max_dim!r}")

    device: GPU = scope.target.gpu
    dtype: str = scope.dtype
    grid, meta, fn_def = call.grid, call.meta, call.function

    # Count static AST ops inside kernel body
    n_loads = 0
    n_unmasked_loads = 0
    n_stores = 0
    n_dots = 0
    n_atomics = 0
    has_loop: bool = False
    warnings: list[dict[str, str]] = []

    calls: list[str] = []
    if fn_def is not None:
        for node in ast.walk(fn_def):
            if isinstance(node, ast.For):
                has_loop = True
            if isinstance(node, ast.Call):
                fn = node.func
                cname = (
                    fn.attr
                    if isinstance(fn, ast.Attribute)
                    else (fn.id if isinstance(fn, ast.Name) else "")
                )
                if cname == "load":
                    n_loads += 1
                    has_mask = len(node.args) >= 2 or any(kw.arg == "mask" for kw in node.keywords)
                    if not has_mask:
                        n_unmasked_loads += 1
                elif cname == "store":
                    n_stores += 1
                elif cname == "dot":
                    n_dots += 1
                elif cname.startswith("atomic_"):
                    n_atomics += 1
                else:
                    calls.append(cname)

    model: _KernelModel = _MODELS["dot" if n_dots else "default"]
    n_sfu: int = sum(name in model.sfu for name in calls)
    n_reduce: int = sum(name in model.reductions for name in calls)
    loop_mult: int = model.loop_multiplier if has_loop else 1

    # Grid & SM wave quantization
    if isinstance(grid, int):
        n_programs = max(1, int(grid))
    else:
        n_programs = max(1, _prod(grid))
    n_sm = max(1, int(device.sm_count))
    waves = int(math.ceil(float(n_programs) / float(n_sm)))
    wave_eff = float(n_programs) / float(waves * n_sm)

    # Tile geometry & SMEM pressure estimate
    bm: int = int(
        meta.get("BLOCK_M", meta.get("BLOCK_SIZE_M", meta.get("BLOCK_SIZE", model.block_m)))
    )
    bn: int = int(meta.get("BLOCK_N", meta.get("BLOCK_SIZE_N", model.block_n)))
    bk: int = int(meta.get("BLOCK_K", meta.get("BLOCK_SIZE_K", model.block_k)))
    num_stages: int = int(meta.get("num_stages", model.stages))
    b_dt: float = scope.target.constraints.profile.storage_bytes(dtype)
    args: tuple[float, ...] = (
        bm,
        bn,
        bk,
        max(1, num_stages),
        b_dt,
        loop_mult,
        n_loads,
        n_stores,
        n_dots,
        n_sfu,
        n_reduce,
    )
    est_smem_kb: float = model.smem_bytes.evaluate(args) / 1024.0
    flops_per_prog: float = model.work.evaluate(args)
    bytes_per_prog: float = model.traffic.evaluate(args)
    if min(est_smem_kb, flops_per_prog, bytes_per_prog) < 0:
        raise ValueError(f"negative Triton cost for tile {(bm, bn, bk)}")

    total_flops = flops_per_prog * float(n_programs)
    total_bytes = (
        float(tensor_bytes_read or 0.0) + float(tensor_bytes_written or 0.0)
        if (tensor_bytes_read is not None or tensor_bytes_written is not None)
        else bytes_per_prog * float(n_programs)
    )
    ai = total_flops / max(total_bytes, 1.0)
    f_eff = float(device.peak_flops(dtype)) if n_dots > 0 else float(device.peak_flops("fp32"))
    ridge_ai = f_eff / max(float(device.BW), 1.0)

    # Collapse the compute and special-function demands to their slower
    # duration before applying the common bandwidth/launch envelope.
    compute: float = total_flops / f_eff
    special: float = (n_sfu * bm * max(1, bn) * loop_mult * n_programs) / device.sfu_flops()
    wave_seconds: float = max(compute, special) / wave_eff
    _, seconds, wall, _ = hardware.rank(
        [(wave_seconds, total_bytes, 1, 1.0)], device.BW, device.tau_graph
    )[0]
    t_floor_us: float = seconds * 1e6
    binding: str = {"compute":"compute_wave","serial":"launch","memory":"memory"}[wall]

    # Actionable pre-GPU lint checks
    if wave_eff < model.warn_wave_fill:
        warnings.append(
            {
                "code": "TRITON-WAVE",
                "severity": "high" if wave_eff < model.low_wave_fill else "medium",
                "message": f"Grid launches {n_programs} programs on {n_sm} SMs ({waves} wave(s), fill={wave_eff * 100:.1f}%); tune BLOCK sizes or add split-K to lift wave fill above {model.target_wave_fill:.0%}.",
            }
        )
    smem_limit: float = float(device.smem_per_sm_kb)
    extras = scope.report()
    constraints = scope.target.constraints
    # The cost model describes a single CTA, not the entire SM.
    cta: float = constraints.limits.smem_per_cta / 1024.0
    if cta > 0:
        smem_limit = min(smem_limit, cta) if smem_limit > 0 else cta
    extras["smem_per_sm_kb"] = device.smem_per_sm_kb
    extras["smem_per_cta_kb"] = cta
    coverage = scope.tiles(bm, bn, n_programs, n_dots)
    if coverage is not None:
        extras["tile_coverage"] = coverage
        if not coverage["covers_output"]:
            warnings.append(
                {
                    "code": "TRITON-REGION-GRID",
                    "severity": "medium",
                    "message": f"Grid has {n_programs} programs; the selected region requires {coverage['required_programs']} assuming one output tile per program. Check the mapping for persistent kernels.",
                }
            )
    if est_smem_kb > smem_limit:
        level: str = "per-CTA"
        warnings.append(
            {
                "code": "TRITON-SMEM",
                "severity": "high",
                "message": f"Estimated shared memory ({est_smem_kb:.1f} KB across num_stages={num_stages}) exceeds {device.name} {level} limit ({smem_limit:.0f} KB); lower BLOCK_K or num_stages.",
            }
        )
    for k, v in meta.items():
        if k.startswith("BLOCK") and isinstance(v, int) and v > 1 and (v & (v - 1)) != 0:
            warnings.append(
                {
                    "code": "TRITON-POW2",
                    "severity": "medium",
                    "message": f"{k}={v} is not a power of 2; Triton vector loads/MMA instructions require power-of-2 tile dims.",
                }
            )
    if n_atomics > 0:
        warnings.append(
            {
                "code": "TRITON-ATOMIC",
                "severity": "medium",
                "message": f"Kernel uses {n_atomics} global atomic op(s); serialize reduction in SRAM or use a two-stage split-K epilogue to avoid L2 atomic contention.",
            }
        )
    if n_unmasked_loads > 0:
        warnings.append(
            {
                "code": "TRITON-MASK",
                "severity": "low",
                "message": f"Found {n_unmasked_loads} `tl.load` call(s) without an explicit `mask=`; verify input dims are guaranteed multiples of BLOCK size.",
            }
        )

    kernel_name: str = call.name
    symbolic_findings: list[dict[str, Any]] = []
    if not verify_symbolic:
        symbolic_status = "disabled"
    elif fn_def is None:
        symbolic_status = "unavailable"
        warnings.append(
            {
                "code": "TRITON-SYMBOLIC-UNAVAILABLE",
                "severity": "medium",
                "message": (
                    f"Requested symbolic safety audit could not run for '{kernel_name}': "
                    "Python AST source is unavailable."
                ),
            }
        )
    else:
        from proofline.evidence.ptx.triton_symbolic import _audit_triton_ast_symbolic

        symbolic_status = "checked"
        int_meta = {
            str(k): int(v)
            for k, v in meta.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        symbolic_findings, _sym_solver, _sym_stats = _audit_triton_ast_symbolic(
            fn_def,
            kernel_name,
            meta=int_meta,
            max_dim=max_dim,
            use_z3=True,
            grid=grid,
        )
        seen_warn = {(w["code"], w["message"]) for w in warnings}
        for sf in symbolic_findings:
            if sf.get("severity") == "high":
                w_key = (str(sf["code"]), str(sf["message"]))
                if w_key not in seen_warn:
                    seen_warn.add(w_key)
                    warnings.append(
                        {
                            "code": str(sf["code"]),
                            "severity": str(sf["severity"]),
                            "message": str(sf["message"]),
                        }
                    )

    return {
        "kernel": kernel_name,
        "device": device.name,
        "dtype": dtype,
        "n_programs": n_programs,
        "sm_count": n_sm,
        "waves": waves,
        "wave_efficiency": round(wave_eff, 4),
        "ast_counts": {
            "loads": n_loads,
            "stores": n_stores,
            "dots": n_dots,
            "atomics": n_atomics,
            "sfu": n_sfu,
            "reduces": n_reduce,
        },
        "est_smem_kb": round(est_smem_kb, 2),
        "smem_limit_kb": smem_limit,
        **extras,
        "arithmetic_intensity": round(ai, 2),
        "device_ridge_ai": round(ridge_ai, 2),
        "binding": binding,
        "T_floor_us": round(t_floor_us, 3),
        "warnings": warnings,
        "symbolic_status": symbolic_status,
        "symbolic_findings": symbolic_findings,
    }
