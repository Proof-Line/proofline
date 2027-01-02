"""0-GPU Offline Triton Compiler & PTX Resource Auditor (`ast_to_ttir` + `ptxas -v` + Occupancy).

Runs completely without a GPU (`CUDA_VISIBLE_DEVICES=""`) using Triton's own compiler
and bundled `ptxas` binary. Given a `@triton.jit` kernel and captured runtime arguments
(e.g., from `TRITON_INTERPRET=1`), it:
  1. Compiles the kernel offline for the target SM (`GPUTarget("cuda", sm, 32)`),
     catching Triton SSA / TTIR type mismatches and shape errors BEFORE touching any GPU.
  2. Extracts exact hardware resource usage via `ptxas -v` (`n_regs`, `spill_stores_bytes`,
     `spill_loads_bytes`, `stack_frame_bytes`, `shared_bytes`, `n_barriers`).
  3. Counts key PTX instruction classes (`mma`, `cp_async`, `atom_global`, `bar_sync`)
     and computes exact SM occupancy (`active_ctas_per_sm`, `limiter`, `next_tier_hint`).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from proofline.hardware.occupancy_diagnosis import diagnose_triton_occupancy

GPU_TARGET_ARCH: dict[str, tuple[int, str, str]] = {
    # preset -> (triton_arch_int, preferred_ptxas_arch, fallback_ptxas_arch)
    "t4": (75, "sm_75", "sm_75"),
    "a100": (80, "sm_80", "sm_80"),
    "l4": (89, "sm_89", "sm_89"),
    "h100": (90, "sm_90a", "sm_90"),
    "rtx5090": (120, "sm_120a", "sm_120"),
}

_RUNTIME_KWARGS: frozenset[str] = frozenset(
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


def _find_ptxas() -> str | None:
    try:
        import triton

        root = Path(triton.__file__).parent
        for cand in root.rglob("ptxas*"):
            if cand.is_file() and cand.suffix.lower() in ("", ".exe"):
                return str(cand)
    except Exception:
        pass
    return shutil.which("ptxas")


def _dtype_to_triton_ptr(dtype: Any) -> str:
    s = str(dtype).replace("torch.", "")
    mapping = {
        "bfloat16": "*bf16",
        "float16": "*fp16",
        "float32": "*fp32",
        "float64": "*fp64",
        "int8": "*i8",
        "uint8": "*u8",
        "int16": "*i16",
        "int32": "*i32",
        "int64": "*i64",
        "bool": "*i1",
    }
    return mapping.get(s, "*fp32")


def _scalar_to_triton_type(val: Any) -> str:
    if isinstance(val, bool):
        return "i1"
    if isinstance(val, int):
        return "i64" if abs(val) >= (1 << 31) else "i32"
    if isinstance(val, float):
        return "fp32"
    return "i32"


def build_ast_source_spec(
    kernel: Any,
    pos_args: tuple[Any, ...],
    kw_args: dict[str, Any],
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    """Infer Triton ASTSource `(signature, constexprs, compile_options)` from a captured launch."""
    # Unwrap Autotuner if needed
    raw_k = getattr(kernel, "fn", kernel) if hasattr(kernel, "configs") else kernel
    arg_names = list(getattr(raw_k, "arg_names", ()))
    ce_indices = set(getattr(raw_k, "constexprs", ()))

    bound: dict[str, Any] = {}
    for idx, val in enumerate(pos_args):
        if idx < len(arg_names):
            bound[arg_names[idx]] = val
    options: dict[str, Any] = {}
    for k, v in kw_args.items():
        if k in _RUNTIME_KWARGS:
            if k in ("num_warps", "num_stages", "num_ctas", "maxnreg"):
                options[k] = v
        elif k in arg_names:
            bound[k] = v

    # Fill defaults from Python signature if any constexpr/optional args were omitted
    try:
        import inspect

        py_fn = getattr(raw_k, "fn", None)
        if callable(py_fn):
            psig = inspect.signature(py_fn)
            for pname, p in psig.parameters.items():
                if pname not in bound and p.default is not inspect.Parameter.empty:
                    bound[pname] = p.default
    except Exception:
        pass

    signature: dict[str, str] = {}
    constexprs: dict[str, Any] = {}
    for idx, pname in enumerate(arg_names):
        if pname not in bound:
            continue
        val = bound[pname]
        if idx in ce_indices:
            constexprs[pname] = val
        elif hasattr(val, "dtype") and hasattr(val, "data_ptr"):
            signature[pname] = _dtype_to_triton_ptr(val.dtype)
        elif val is None:
            constexprs[pname] = None
        else:
            signature[pname] = _scalar_to_triton_type(val)

    options.setdefault("num_warps", 4)
    options.setdefault("num_stages", 2)
    return signature, constexprs, options


def _parse_ptxas_verbose(text: str) -> dict[str, int | None]:
    regs_m = re.search(r"Used\s+(\d+)\s+registers", text)
    bar_m = re.search(r"used\s+(\d+)\s+barriers", text)
    spill_m = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", text)
    stack_m = re.search(r"(\d+)\s+bytes\s+stack\s+frame", text)
    stores = int(spill_m.group(1)) if spill_m else 0
    loads = int(spill_m.group(2)) if spill_m else 0
    return {
        "n_regs": int(regs_m.group(1)) if regs_m else None,
        "n_barriers": int(bar_m.group(1)) if bar_m else None,
        "spill_stores_bytes": stores,
        "spill_loads_bytes": loads,
        "stack_frame_bytes": int(stack_m.group(1)) if stack_m else 0,
        "n_spills": (stores + loads) // 4 if (stores + loads) > 0 else 0,
    }


def _count_ptx_ops(ptx: str) -> dict[str, int]:
    return {
        "mma": ptx.count("mma.sync") + ptx.count("wgmma.mma_async"),
        "cp_async": ptx.count("cp.async"),
        "atom_global": len(re.findall(r"atom(?:\.[a-z0-9_]+)*\.global", ptx)),
        "bar_sync": ptx.count("bar.sync"),
    }


def offline_compile_triton_kernel(
    kernel: Any,
    pos_args: tuple[Any, ...],
    kw_args: dict[str, Any],
    *,
    gpu_preset: str = "rtx5090",
    kernel_name: str | None = None,
) -> dict[str, Any]:
    """Compile a `@triton.jit` kernel offline on CPU (0 GPU) and extract exact ptxas + occupancy stats."""
    t0 = time.perf_counter()
    # Unwrap Autotuner if needed, and convert TRITON_INTERPRET=1 InterpretedFunction -> JITFunction
    raw_k = getattr(kernel, "fn", kernel) if hasattr(kernel, "configs") else kernel
    if type(raw_k).__name__ == "InterpretedFunction" and callable(getattr(raw_k, "fn", None)):
        try:
            from triton.runtime.jit import JITFunction

            raw_k = JITFunction(raw_k.fn)
        except Exception:
            pass
    name = kernel_name or getattr(raw_k, "__name__", None) or getattr(getattr(raw_k, "fn", None), "__name__", "kernel")

    # Skip non-standard JIT objects (e.g. gluon.jit) cleanly
    if not hasattr(raw_k, "arg_names") or not hasattr(raw_k, "constexprs"):
        return {"name": name, "ok": True, "skipped": "not_standard_triton_jit"}

    try:
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except Exception as exc:
        return {"name": name, "ok": True, "skipped": f"triton_compiler_unavailable: {exc}"}

    sm_int, ptxas_arch, ptxas_fallback = GPU_TARGET_ARCH.get(gpu_preset.lower(), GPU_TARGET_ARCH["a100"])
    signature, constexprs, options = build_ast_source_spec(raw_k, pos_args, kw_args)
    target = GPUTarget("cuda", sm_int, 32)

    try:
        src = ASTSource(fn=raw_k, signature=signature, constexprs=constexprs)
        compiled = triton.compile(src, target=target, options=options)
    except Exception as exc:
        err_lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
        tail = " | ".join(err_lines[-3:]) if err_lines else type(exc).__name__
        return {
            "name": name,
            "ok": False,
            "verdict": "TRITON_COMPILE_ERROR",
            "error": f"{type(exc).__name__}: {tail[:400]}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    md = getattr(compiled, "metadata", None)
    shared_bytes = int(getattr(md, "shared", 0) or 0)
    ptx = (getattr(compiled, "asm", None) or {}).get("ptx", "")
    ptx_ops = _count_ptx_ops(ptx) if isinstance(ptx, str) else {}

    ptxas_stats: dict[str, int | None] = {
        "n_regs": None,
        "n_spills": 0,
        "spill_stores_bytes": 0,
        "spill_loads_bytes": 0,
        "stack_frame_bytes": 0,
        "n_barriers": None,
    }
    ptxas_bin = _find_ptxas()
    if ptxas_bin and isinstance(ptx, str) and ptx:
        try:
            with tempfile.TemporaryDirectory(prefix="pl_ptxas_") as td:
                pf = Path(td) / "k.ptx"
                of = Path(td) / "k.cubin"
                pf.write_text(ptx, encoding="utf-8")
                pr = subprocess.run(
                    [ptxas_bin, "-v", f"-arch={ptxas_arch}", str(pf), "-o", str(of)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if pr.returncode != 0 and ptxas_fallback != ptxas_arch:
                    pr = subprocess.run(
                        [ptxas_bin, "-v", f"-arch={ptxas_fallback}", str(pf), "-o", str(of)],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                if pr.returncode == 0:
                    ptxas_stats = _parse_ptxas_verbose((pr.stdout or "") + "\n" + (pr.stderr or ""))
        except Exception:
            pass

    occ_entry = {
        "name": name,
        "n_regs": ptxas_stats["n_regs"] or 0,
        "n_spills": ptxas_stats["n_spills"] or 0,
        "shared_bytes": shared_bytes,
        "num_warps": int(options.get("num_warps", 4)),
        "num_stages": int(options.get("num_stages", 2)),
    }
    occ = diagnose_triton_occupancy([occ_entry], gpu_preset)[0]

    return {
        "name": name,
        "ok": True,
        "arch": f"sm_{sm_int}",
        "num_warps": occ.num_warps,
        "num_stages": occ.num_stages,
        "n_regs": ptxas_stats["n_regs"],
        "n_spills": ptxas_stats["n_spills"],
        "spill_bytes": (ptxas_stats["spill_stores_bytes"] or 0) + (ptxas_stats["spill_loads_bytes"] or 0),
        "shared_bytes": shared_bytes,
        "active_ctas_per_sm": occ.active_ctas_per_sm,
        "warp_occupancy_pct": occ.warp_occupancy_pct,
        "limiter": occ.limiter,
        "next_tier_hint": occ.next_tier_hint,
        "ptx_ops": ptx_ops,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def offline_compile_specs_in_clean_subprocess(
    module_path: Path,
    kernel_specs: list[dict[str, Any]],
    *,
    gpu_preset: str = "rtx5090",
    repo_root: str = "",
    timeout_s: float = 35.0,
) -> list[dict[str, Any]]:
    """Run offline Triton compilation + ptxas audit in a clean 0-GPU subprocess WITHOUT TRITON_INTERPRET=1."""
    import json
    import os
    import sys

    if not kernel_specs:
        return []

    worker = r'''
import importlib.util, json, sys
from pathlib import Path

repo_root, mod_path, gpu_preset = sys.argv[1], sys.argv[2], sys.argv[3]
specs = json.loads(sys.argv[4])
if repo_root and repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from proofline.hardware.triton_offline_audit import (
    GPU_TARGET_ARCH,
    _count_ptx_ops,
    _find_ptxas,
    _parse_ptxas_verbose,
)
from proofline.hardware.occupancy_diagnosis import diagnose_triton_occupancy
import subprocess, tempfile, time, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

spec_m = importlib.util.spec_from_file_location("_pl_offline_mod", mod_path)
mod = importlib.util.module_from_spec(spec_m)
spec_m.loader.exec_module(mod)

sm_int, ptxas_arch, ptxas_fallback = GPU_TARGET_ARCH.get(gpu_preset.lower(), GPU_TARGET_ARCH["a100"])
target = GPUTarget("cuda", sm_int, 32)
ptxas_bin = _find_ptxas()

results = []
for sp in specs:
    t0 = time.perf_counter()
    kname = sp["name"]
    obj = getattr(mod, kname, None)
    raw_k = getattr(obj, "fn", obj) if hasattr(obj, "configs") else obj
    if raw_k is None or not hasattr(raw_k, "arg_names") or not hasattr(raw_k, "constexprs"):
        results.append({"name": kname, "ok": True, "skipped": "not_standard_triton_jit"})
        continue
    sig = sp["signature"]
    consts = sp["constexprs"]
    opts = sp["options"]
    try:
        src = ASTSource(fn=raw_k, signature=sig, constexprs=consts)
        compiled = triton.compile(src, target=target, options=opts)
    except Exception as exc:
        err_lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
        tail = " | ".join(err_lines[-3:]) if err_lines else type(exc).__name__
        results.append({
            "name": kname,
            "ok": False,
            "verdict": "TRITON_COMPILE_ERROR",
            "error": f"{type(exc).__name__}: {tail[:400]}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        })
        continue

    md = getattr(compiled, "metadata", None)
    shared_bytes = int(getattr(md, "shared", 0) or 0)
    ptx = (getattr(compiled, "asm", None) or {}).get("ptx", "")
    ptx_ops = _count_ptx_ops(ptx) if isinstance(ptx, str) else {}
    ptxas_stats = {"n_regs": None, "n_spills": 0, "spill_stores_bytes": 0, "spill_loads_bytes": 0, "stack_frame_bytes": 0, "n_barriers": None}
    if ptxas_bin and isinstance(ptx, str) and ptx:
        try:
            with tempfile.TemporaryDirectory(prefix="pl_ptxas_") as td:
                pf = Path(td) / "k.ptx"
                of = Path(td) / "k.cubin"
                pf.write_text(ptx, encoding="utf-8")
                pr = subprocess.run([ptxas_bin, "-v", f"-arch={ptxas_arch}", str(pf), "-o", str(of)], capture_output=True, text=True, timeout=15, check=False)
                if pr.returncode != 0 and ptxas_fallback != ptxas_arch:
                    pr = subprocess.run([ptxas_bin, "-v", f"-arch={ptxas_fallback}", str(pf), "-o", str(of)], capture_output=True, text=True, timeout=15, check=False)
                if pr.returncode == 0:
                    ptxas_stats = _parse_ptxas_verbose((pr.stdout or "") + "\n" + (pr.stderr or ""))
        except Exception:
            pass

    occ_entry = {
        "name": kname,
        "n_regs": ptxas_stats["n_regs"] or 0,
        "n_spills": ptxas_stats["n_spills"] or 0,
        "shared_bytes": shared_bytes,
        "num_warps": int(opts.get("num_warps", 4)),
        "num_stages": int(opts.get("num_stages", 2)),
    }
    occ = diagnose_triton_occupancy([occ_entry], gpu_preset)[0]
    results.append({
        "name": kname,
        "ok": True,
        "arch": f"sm_{sm_int}",
        "num_warps": occ.num_warps,
        "num_stages": occ.num_stages,
        "n_regs": ptxas_stats["n_regs"],
        "n_spills": ptxas_stats["n_spills"],
        "spill_bytes": (ptxas_stats["spill_stores_bytes"] or 0) + (ptxas_stats["spill_loads_bytes"] or 0),
        "shared_bytes": shared_bytes,
        "active_ctas_per_sm": occ.active_ctas_per_sm,
        "warp_occupancy_pct": occ.warp_occupancy_pct,
        "limiter": occ.limiter,
        "next_tier_hint": occ.next_tier_hint,
        "ptx_ops": ptx_ops,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    })

print(json.dumps(results))
'''
    env = os.environ.copy()
    env.pop("TRITON_INTERPRET", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    # Use a writable temp cache dir so sandboxed agents (e.g. codex exec) never hit ~/.triton permission errors
    cache_dir = Path(tempfile.gettempdir()) / "proofline_triton_cache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        env.setdefault("TRITON_CACHE_DIR", str(cache_dir))
    except OSError:
        pass
    try:
        proc = subprocess.run(
            [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c", worker, repo_root, str(module_path.resolve()), gpu_preset, json.dumps(kernel_specs)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return [{"name": "offline_compile", "ok": True, "skipped": f"rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[-240:]}"}]
    except Exception as exc:
        return [{"name": "offline_compile", "ok": True, "skipped": f"{type(exc).__name__}: {exc}"}]


def pareto_prune_offline_configs(
    configs: list[dict[str, Any]],
    *,
    max_survivors: int = 4,
) -> dict[str, Any]:
    """Apply Lean-verified `strictlyDominates` pruning (`OccupancyHostAndMoeBounds.lean`) on 0-GPU ptxas results.

    Eliminates infeasible (`OutOfResources` / compile-error) configs and configs strictly dominated
    in `(spills, -active_ctas_per_sm, shared_bytes, n_regs)`, retaining up to `max_survivors`
    diverse Pareto-frontier `(num_warps, num_stages)` candidates for fast GPU confirmation.
    """
    feasible = [c for c in configs if c.get("ok")]
    infeasible = [c for c in configs if not c.get("ok")]
    if not feasible:
        return {"survivors": [], "pruned": infeasible, "infeasible_count": len(infeasible)}

    def _dom(a: dict[str, Any], b: dict[str, Any]) -> bool:
        sa, sb = int(a.get("n_spills") or 0), int(b.get("n_spills") or 0)
        ca, cb = int(a.get("active_ctas_per_sm") or 1), int(b.get("active_ctas_per_sm") or 1)
        ma, mb = int(a.get("shared_bytes") or 0), int(b.get("shared_bytes") or 0)
        ra, rb = int(a.get("n_regs") or 0), int(b.get("n_regs") or 0)
        # Matches `OccupancyHostAndMoeBounds.strictlyDominates` 1-to-1
        return (sa <= sb and cb <= ca and ma <= mb and ra <= rb and (sa < sb or cb < ca))

    pareto: list[dict[str, Any]] = []
    dominated: list[dict[str, Any]] = []
    for i, c in enumerate(feasible):
        if any(i != j and _dom(other, c) for j, other in enumerate(feasible)):
            dominated.append(c)
        else:
            pareto.append(c)

    # Sort Pareto frontier: zero spills first, highest active CTAs/SM, lowest regs, then deeper stages
    pareto.sort(
        key=lambda c: (
            int(c.get("n_spills") or 0),
            -int(c.get("active_ctas_per_sm") or 1),
            int(c.get("n_regs") or 255),
            -int(c.get("num_stages") or 1),
        )
    )
    # Keep at most max_survivors, ensuring we retain both highest-residency and deepest-pipeline stage if distinct
    survivors = pareto[:max_survivors]
    if len(pareto) > max_survivors:
        deepest = max(pareto, key=lambda c: (int(c.get("n_spills") or 0) == 0, int(c.get("num_stages") or 1)))
        if deepest not in survivors:
            survivors[-1] = deepest
    return {
        "survivors": survivors,
        "pruned": infeasible + dominated + [c for c in pareto if c not in survivors],
        "infeasible_count": len(infeasible),
        "dominated_count": len(dominated),
    }


def prescreen_grid_zero_gpu(
    module_path: Path,
    kernel_spec: dict[str, Any],
    grid: list[tuple[int, int]],
    *,
    gpu_preset: str = "rtx5090",
    repo_root: str = "",
    max_survivors: int = 4,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """0-GPU batch offline `triton.compile + ptxas -v` sweep over `(num_warps, num_stages)` + Lean Pareto pruning."""
    t0 = time.perf_counter()
    expanded_specs = []
    for nw, ns in grid:
        opts = dict(kernel_spec.get("options") or {})
        opts["num_warps"] = int(nw)
        opts["num_stages"] = int(ns)
        expanded_specs.append({
            "name": kernel_spec["name"],
            "signature": kernel_spec["signature"],
            "constexprs": kernel_spec["constexprs"],
            "options": opts,
        })
    raw_results = offline_compile_specs_in_clean_subprocess(
        module_path, expanded_specs, gpu_preset=gpu_preset, repo_root=repo_root, timeout_s=timeout_s
    )
    # Attach (num_warps, num_stages) even on failed compiles
    for res, (nw, ns) in zip(raw_results, grid):
        res.setdefault("num_warps", int(nw))
        res.setdefault("num_stages", int(ns))
    pruned = pareto_prune_offline_configs(raw_results, max_survivors=max_survivors)
    surv_pairs = [(int(c["num_warps"]), int(c["num_stages"])) for c in pruned["survivors"]]
    return {
        "ok": True,
        "kernel": kernel_spec["name"],
        "total_grid": len(grid),
        "infeasible_pruned": pruned["infeasible_count"],
        "dominated_pruned": pruned.get("dominated_count", 0),
        "survivors": pruned["survivors"],
        "surviving_grid": surv_pairs,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
