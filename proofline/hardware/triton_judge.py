"""Zero-Config Pure-CPU Universal Triton Judge CLI (Agent-First, 0-GPU).

Works out-of-the-box on ANY Python/Triton kernel file without operator-specific templates:
  1. Static AST + Z3 SMT symbolic preflight (`triton_z3_audit.py`):
       - `TRITON-NON-CONSTEXPR-GLOBAL`, `TRITON-LAUNCH-ARITY`
       - Z3 unmasked tiled OOB counterexamples (`Z3-UNMASKED-TILE-MEMOP`)
       - Z3 shared-memory bank-conflict analysis (`Z3-SMEM-BANK-CONFLICT`)
       - L3 short-kernel host-tax warnings (`TRITON-RUNTIME-AUTOTUNE`, `HOST-SYNC-BUBBLE`)
  2. Optional differential CPU execution (`--ref ref.py --fn <name> --inputs <py_expr>`):
       - Runs actual `@triton.jit` kernels on pure CPU via `TRITON_INTERPRET=1` (with Triton 3.x
         BF16 `tl.dot` & NumPy 2.x scalar-index patches built in).
       - Automatically mines algebraic/memory invariants on `ref.py` (`blackbox_property_miner.py`:
         linearity, zero-absorption, adjointness, leading-axis permutation equivariance,
         output-buffer independence, poison-padded non-contiguous & SHA-256 storage immutability)
         and differentially verifies `candidate.py`.
  3. Clean-subprocess 0-GPU Offline `triton.compile` + `ptxas -v` Audit (`triton_offline_audit.py`):
       - Catches Triton SSA / TTIR type & shape compile errors before touching any GPU.
       - Extracts exact `n_regs`, `n_spills`, `shared_bytes`, `active_ctas_per_sm`, `limiter`,
         `next_tier_hint`, and PTX op counts (`mma`, `cp_async`, `atom_global`, `bar_sync`).
  4. Optional `--prescreen`: 0-GPU batch `ptxas -v` + Lean Pareto dominance pruning over
     `PROOFLINE_TUNE` (or default `(num_warps, num_stages)` grid).

Usage:
    python -m proofline.hardware.triton_judge candidate.py --gpu rtx5090
    python -m proofline.hardware.triton_judge candidate.py --ref ref.py --fn my_op \\
        --inputs "(torch.randn(19, 64, dtype=torch.bfloat16), torch.randn(64, dtype=torch.bfloat16))" \\
        --gpu rtx5090 --prescreen
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proofline.tcb.triton_z3_audit import audit_triton_source_with_z3

MAX_OUT_CHARS = 3800


def _run_zero_gpu_sim_and_ptx(
    cand_path: Path,
    *,
    ref_path: Path | None,
    fn_name: str,
    inputs_expr: str,
    gpu_preset: str,
    prescreen: bool,
    timeout_s: float = 55.0,
) -> dict[str, Any]:
    """Run TRITON_INTERPRET=1 CPU simulation + black-box property mining + clean-subprocess 0-GPU ptxas audit."""
    worker = r'''
import importlib.util, json, math, os, sys
from pathlib import Path
import torch

repo_root, cand_p, ref_p, fn_name, inputs_expr, gpu_preset, prescreen_flag = sys.argv[1:8]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# Patch Triton 3.x CPU interpreter for unmodified BF16 tl.dot and NumPy 2.x scalar range()
try:
    import numpy as _np
    import triton.language as _tl
    import triton.runtime.interpreter as _ti
    _orig_dot = _ti.InterpreterBuilder.create_dot
    def _patched_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        if a.dtype.is_bf16() or b.dtype.is_bf16():
            ad = _ti._convert_float(a.data, a.dtype, _tl.float32, None).view(_np.float32) if a.dtype.is_bf16() else a.data.astype(_np.float32)
            bd = _ti._convert_float(b.data, b.dtype, _tl.float32, None).view(_np.float32) if b.dtype.is_bf16() else b.data.astype(_np.float32)
            out_arr = _np.matmul(ad, bd)
            if d is not None:
                dd = _ti._convert_float(d.data, d.dtype, _tl.float32, None).view(_np.float32) if d.dtype.is_bf16() else d.data.astype(_np.float32)
                out_arr = out_arr + dd
                if d.dtype.is_bf16():
                    out_bf = _ti._convert_float(out_arr.astype(_np.float32), _tl.float32, _tl.bfloat16, None)
                    return _ti.TensorHandle(out_bf, _tl.bfloat16)
                return _ti.TensorHandle(out_arr.astype(d.data.dtype), d.dtype.scalar)
            return _ti.TensorHandle(out_arr.astype(_np.float32), _tl.float32)
        return _orig_dot(self, a, b, d, input_precision, max_num_imprecise_acc)
    _ti.InterpreterBuilder.create_dot = _patched_dot
    if hasattr(_ti, "_patch_lang_tensor"):
        _orig_plt = _ti._patch_lang_tensor
        def _patched_plt(tensor, scope):
            _orig_plt(tensor, scope)
            scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.item()) if hasattr(self.handle, "data") else 0)
        _ti._patch_lang_tensor = _patched_plt
except Exception:
    pass

cand_mod = load_mod("_pl_cand", cand_p)
ref_mod = load_mod("_pl_ref", ref_p) if ref_p else None

# Auto-detect entry function if omitted (prefer shared public callable between ref & cand)
if not fn_name:
    if ref_mod is not None:
        for k, v in vars(ref_mod).items():
            if not k.startswith("_") and callable(v) and getattr(v, "__module__", "") == ref_mod.__name__:
                if not hasattr(v, "fn") and hasattr(cand_mod, k) and callable(getattr(cand_mod, k)):
                    fn_name = k
                    break
    if not fn_name:
        search_mod = ref_mod if ref_mod is not None else cand_mod
        for k, v in vars(search_mod).items():
            if not k.startswith("_") and callable(v) and getattr(v, "__module__", "") == search_mod.__name__:
                if not hasattr(v, "fn"):  # skip @triton.jit kernels
                    fn_name = k
                    break

if not fn_name or not hasattr(cand_mod, fn_name):
    print(json.dumps({"passed": False, "verdict": "ENTRYPOINT_MISSING", "error": f"Function '{fn_name}' not found in candidate"}))
    sys.exit(0)

# Instrument every @triton.jit kernel to count invocations and capture launch signatures
triton_calls = [0]
captured = {}
for attr, val in list(vars(cand_mod).items()):
    if hasattr(val, "fn") and hasattr(val, "__getitem__") and callable(val):
        class _Wrap:
            def __init__(self, inner, kname):
                self._inner = inner; self._kname = kname
            def __getitem__(self, grid):
                launcher = self._inner[grid]
                def _run(*a, **kw):
                    triton_calls[0] += 1
                    if self._kname not in captured:
                        captured[self._kname] = (self._inner, a, dict(kw))
                    return launcher(*a, **kw)
                return _run
            def __getattr__(self, name):
                return getattr(self._inner, name)
        setattr(cand_mod, attr, _Wrap(val, attr))

def input_factory(seed):
    torch.manual_seed(seed)
    env_ns = {"__builtins__": __builtins__, "torch": torch, "math": math, "seed": seed}
    vals = eval(inputs_expr, env_ns, env_ns)
    return vals if isinstance(vals, tuple) else (vals,)

cand_fn = getattr(cand_mod, fn_name)
ref_fn = getattr(ref_mod, fn_name) if (ref_mod is not None and hasattr(ref_mod, fn_name)) else None

failures = []
mined_summary = []
if ref_fn is not None:
    from proofline.tcb.blackbox_property_miner import mine_blackbox_properties, verify_candidate_against_mined_spec
    mined = mine_blackbox_properties(ref_fn, input_factory, n_trials=3)
    mined_summary = [p["kind"] + (f"({p['params']})" if p["params"] else "") for p in mined["mined_properties"]]
    chk = verify_candidate_against_mined_spec(mined, ref_fn, cand_fn, input_factory)
    if not chk["passed"]:
        for v in chk["violations"][:3]:
            failures.append({"verdict": "PROPERTY_VIOLATION", **v})
else:
    # Single-file smoke call without reference
    _ = cand_fn(*input_factory(0))

offline_audit = []
prescreen_res = None
if captured:
    from proofline.hardware.triton_offline_audit import (
        build_ast_source_spec,
        offline_compile_specs_in_clean_subprocess,
        prescreen_grid_zero_gpu,
    )
    from triton.runtime.jit import JITFunction
    specs = []
    for kname, (kobj, kargs, kkwargs) in captured.items():
        eff_kw = dict(kkwargs)
        raw_k = kobj
        if hasattr(kobj, "configs"):
            if getattr(kobj, "configs", None):
                cfg0 = kobj.configs[0]
                for ck, cv in getattr(cfg0, "kwargs", {}).items():
                    eff_kw.setdefault(ck, cv)
                if getattr(cfg0, "num_warps", None) is not None:
                    eff_kw.setdefault("num_warps", int(cfg0.num_warps))
                if getattr(cfg0, "num_stages", None) is not None:
                    eff_kw.setdefault("num_stages", int(cfg0.num_stages))
            raw_k = getattr(kobj, "fn", kobj)
        if type(raw_k).__name__ == "InterpretedFunction" and callable(getattr(raw_k, "fn", None)):
            raw_k = JITFunction(raw_k.fn)
        if not hasattr(raw_k, "arg_names") or not hasattr(raw_k, "constexprs"):
            continue
        sig, consts, opts = build_ast_source_spec(raw_k, kargs, eff_kw)
        specs.append({"name": kname, "signature": sig, "constexprs": consts, "options": opts})

    offline_audit = offline_compile_specs_in_clean_subprocess(Path(cand_p), specs, gpu_preset=gpu_preset, repo_root=repo_root)
    for oc in offline_audit:
        if not oc.get("ok", True):
            failures.append({"verdict": "TRITON_COMPILE_ERROR", "kernel": oc.get("name"), "detail": oc.get("error")})

    if prescreen_flag == "1" and specs and all(oc.get("ok", True) for oc in offline_audit):
        # Prescreen primary (largest reg/shared) kernel over PROOFLINE_TUNE or compact default grid
        primary_spec = specs[0]
        if len(offline_audit) == len(specs):
            best_idx = max(range(len(offline_audit)), key=lambda i: (offline_audit[i].get("n_regs") or 0) + (offline_audit[i].get("shared_bytes") or 0) // 64)
            primary_spec = specs[best_idx]
        grid = [(4, 1), (4, 2), (4, 3), (4, 5), (8, 1), (8, 2), (8, 3), (8, 5)]
        pt = getattr(cand_mod, "PROOFLINE_TUNE", None)
        if isinstance(pt, dict):
            ws = [int(w) for w in pt.get("num_warps", [4, 8])]
            ss = [int(s) for s in pt.get("num_stages", [1, 2, 3, 5])]
            if ws and ss:
                grid = [(w, s) for w in ws for s in ss][:12]
        ps = prescreen_grid_zero_gpu(Path(cand_p), primary_spec, grid, gpu_preset=gpu_preset, repo_root=repo_root, max_survivors=4)
        prescreen_res = {
            "kernel": ps["kernel"],
            "total_grid": ps["total_grid"],
            "infeasible_pruned": ps["infeasible_pruned"],
            "dominated_pruned": ps["dominated_pruned"],
            "surviving_grid": ps["surviving_grid"],
            "elapsed_ms": ps["elapsed_ms"],
        }

print(json.dumps({
    "passed": len(failures) == 0,
    "verdict": "PASS" if not failures else failures[0]["verdict"],
    "fn_name": fn_name,
    "triton_kernel_simulated": triton_calls[0] > 0,
    "triton_kernel_calls": triton_calls[0],
    "mined_properties": mined_summary,
    "offline_ptx_audit": offline_audit,
    "zero_gpu_prescreen": prescreen_res,
    "failures": failures,
}))
'''
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        proc = subprocess.run(
            [
                sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c", worker,
                str(REPO_ROOT), str(cand_path.resolve()), str(ref_path.resolve()) if ref_path else "",
                fn_name, inputs_expr, gpu_preset, "1" if prescreen else "0",
            ],
            capture_output=True, text=True, timeout=timeout_s, env=env, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"passed": False, "verdict": "TIMEOUT", "error": f"0-GPU simulation timed out after {timeout_s}s"}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"passed": False, "verdict": "RUNTIME_FAULT", "error": (proc.stderr or proc.stdout).strip()[-600:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def judge_triton_file(
    candidate_path: Path,
    *,
    ref_path: Path | None = None,
    fn_name: str = "",
    inputs_expr: str = "",
    gpu_preset: str = "rtx5090",
    prescreen: bool = False,
) -> dict[str, Any]:
    """Run zero-config pure-CPU universal Triton audit (AST+Z3 + Black-Box PBT + 0-GPU ptxas)."""
    t0 = time.perf_counter()
    src = candidate_path.read_text(encoding="utf-8")
    static = audit_triton_source_with_z3(src, str(candidate_path))
    high_static = [f for f in static["findings"] if f["severity"] == "high"]

    sim: dict[str, Any] | None = None
    if high_static:
        sim = {"passed": False, "verdict": "SKIPPED_STATIC_BLOCK"}
    elif inputs_expr:
        sim = _run_zero_gpu_sim_and_ptx(
            candidate_path,
            ref_path=ref_path,
            fn_name=fn_name,
            inputs_expr=inputs_expr,
            gpu_preset=gpu_preset,
            prescreen=prescreen,
        )

    hints: list[str] = []
    if sim is not None:
        if static["triton_kernels"] and sim.get("passed") and not sim.get("triton_kernel_simulated"):
            hints.append("Triton kernel body did not run on CPU; gate with `q.is_cuda or os.environ.get('TRITON_INTERPRET') == '1'` for full 0-GPU compile+PTX audit.")
        for oc in sim.get("offline_ptx_audit") or []:
            if not oc.get("ok", True):
                hints.append(f"0-GPU TRITON COMPILE BLOCK '{oc.get('name')}': {oc.get('error')}")
            elif (oc.get("n_spills") or 0) > 0:
                hints.append(f"0-GPU PTX SPILL '{oc.get('name')}': {oc.get('spill_bytes')}B spills ({oc.get('n_regs')} regs)")
            elif oc.get("next_tier_hint"):
                hints.append(f"0-GPU OCCUPANCY: {oc.get('next_tier_hint')}")

    ready = (len(high_static) == 0) and (sim is None or bool(sim.get("passed")))
    return {
        "tool": "triton_judge",
        "mode": "pure_cpu_zero_gpu",
        "gpu_target": gpu_preset,
        "ready_for_gpu": ready,
        "verdict": "READY_FOR_GPU" if ready else "BLOCK_FIX_FIRST",
        "triton_kernels": static["triton_kernels"],
        "static_z3_findings": static["findings"],
        "dynamic_and_ptx": sim,
        "actionable_hints": hints,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def brief_reference_file(
    ref_path: Path,
    *,
    fn_name: str = "",
    inputs_expr: str = "",
    gpu_preset: str = "rtx5090",
    timeout_s: float = 35.0,
) -> dict[str, Any]:
    """Zero-config pure-CPU Operator Physics Card (`--brief`): hardware floors + L2/SMEM cliffs + black-box mined contracts (ZERO algorithm prescription)."""
    t0 = time.perf_counter()
    from proofline.hardware.occupancy_diagnosis import get_sm_profile

    prof = get_sm_profile(gpu_preset)
    worker = r'''
import importlib.util, json, math, sys
import torch
repo_root, ref_p, fn_name, inputs_expr = sys.argv[1:5]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
spec = importlib.util.spec_from_file_location("_pl_ref_b", ref_p)
mod = importlib.util.module_from_spec(spec)
sys.modules["_pl_ref_b"] = mod
spec.loader.exec_module(mod)
if not fn_name:
    for k, v in vars(mod).items():
        if not k.startswith("_") and callable(v) and getattr(v, "__module__", "") == mod.__name__:
            fn_name = k
            break
ref_fn = getattr(mod, fn_name)
def input_factory(seed):
    torch.manual_seed(seed)
    env_ns = {"__builtins__": __builtins__, "torch": torch, "math": math, "seed": seed}
    vals = eval(inputs_expr, env_ns, env_ns)
    return vals if isinstance(vals, tuple) else (vals,)

s0 = input_factory(0)
out0 = ref_fn(*s0)
outs = out0 if isinstance(out0, tuple) else (out0,)
in_bytes = sum(t.numel() * t.element_size() for t in s0 if isinstance(t, torch.Tensor))
out_bytes = sum(t.numel() * t.element_size() for t in outs if isinstance(t, torch.Tensor))
from proofline.tcb.blackbox_property_miner import mine_blackbox_properties
mined = mine_blackbox_properties(ref_fn, input_factory, n_trials=2)
props = [p["kind"] + (f"({p['params']})" if p["params"] else "") for p in mined["mined_properties"]]
print(json.dumps({
    "fn_name": fn_name,
    "input_shapes": [list(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__ for t in s0],
    "output_shapes": [list(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__ for t in outs],
    "sample_io_bytes": in_bytes + out_bytes,
    "mined_implicit_contracts": props,
}))
'''
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    dyn: dict[str, Any] = {}
    if inputs_expr:
        pr = subprocess.run(
            [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c", worker, str(REPO_ROOT), str(ref_path.resolve()), fn_name, inputs_expr],
            capture_output=True, text=True, timeout=timeout_s, env=env, check=False,
        )
        if pr.returncode == 0 and pr.stdout.strip():
            dyn = json.loads(pr.stdout.strip().splitlines()[-1])
        else:
            dyn = {"error": (pr.stderr or pr.stdout).strip()[-400:]}
    io_bytes = int(dyn.get("sample_io_bytes") or 0)
    sample_hbm_us = round((io_bytes / (prof.eff_hbm_bw_gbs * 1e9)) * 1e6, 2) if io_bytes else None
    two_cta_smem_kb = prof.smem_per_sm_bytes // 2048
    return {
        "tool": "triton_judge_brief",
        "mode": "pure_cpu_zero_prescription_physics_card",
        "gpu_target": gpu_preset,
        "hardware_envelope": {
            "num_sms": prof.num_sms,
            "eff_bf16_tflops": prof.eff_bf16_tflops,
            "eff_hbm_bw_gbs": prof.eff_hbm_bw_gbs,
            "l2_mib": prof.l2_bytes // (1024 * 1024),
            "smem_per_sm_kib": prof.smem_per_sm_bytes // 1024,
            "two_cta_smem_cliff_kib": two_cta_smem_kb,
            "l3_eager_launch_us": 12.7,
            "l3_item_sync_us": 39.5,
        },
        "sample_probe": {
            **dyn,
            "sample_hbm_floor_us": sample_hbm_us,
            "fits_in_l2": bool(io_bytes < prof.l2_bytes) if io_bytes else None,
        },
        "hard_constraints_no_prescription": [
            f"Keep SMEM <= {two_cta_smem_kb} KiB & n_spills=0 to maintain >=2 CTAs/SM residency.",
            "Avoid runtime `@triton.autotune` (+40-80 us Python dispatch tax) and `.item()` syncs (+40 us) on sub-ms kernels.",
            "Handle arbitrary non-power-of-2 shapes, non-contiguous/offset views, and zero input mutation; gate with `x.is_cuda or os.environ.get('TRITON_INTERPRET') == '1'`.",
        ],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-config pure-CPU universal Triton judge & physics brief (AST+Z3 + Black-Box PBT + 0-GPU ptxas)")
    ap.add_argument("candidate", nargs="?", default="", help="Path to candidate.py containing @triton.jit kernel(s)")
    ap.add_argument("--brief", action="store_true", help="Emit zero-prescription Operator Physics Card for `--ref` (pure CPU)")
    ap.add_argument("--ref", default="", help="Optional reference.py for black-box property mining & differential check")
    ap.add_argument("--fn", default="", help="Entrypoint function name (auto-detected if omitted)")
    ap.add_argument("--inputs", default="", help="Python expression producing sample input tuple (uses `torch`, `math`, `seed`)")
    ap.add_argument("--gpu", default="rtx5090", help="Target GPU preset (rtx5090, h100, a100, l4, t4)")
    ap.add_argument("--prescreen", action="store_true", help="Also run 0-GPU ptxas Lean Pareto config prescreening")
    ap.add_argument("--log", default="", help="Optional JSONL path to append telemetry for agent benchmarks")
    args = ap.parse_args()

    if args.brief:
        if not args.ref:
            print(json.dumps({"error": "--brief requires --ref <ref.py>"}))
            return 2
        res = brief_reference_file(
            Path(args.ref),
            fn_name=args.fn,
            inputs_expr=args.inputs,
            gpu_preset=args.gpu,
        )
        txt = json.dumps(res, indent=2, ensure_ascii=False)
        print(txt[:MAX_OUT_CHARS])
        return 0

    if not args.candidate:
        print(json.dumps({"error": "candidate.py path is required unless --brief is set"}))
        return 2

    res = judge_triton_file(
        Path(args.candidate),
        ref_path=Path(args.ref) if args.ref else None,
        fn_name=args.fn,
        inputs_expr=args.inputs,
        gpu_preset=args.gpu,
        prescreen=args.prescreen,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if len(txt) > MAX_OUT_CHARS:
        txt = txt[:MAX_OUT_CHARS] + "\n... [truncated]"
    if args.log:
        try:
            with open(args.log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "tool": "triton_judge",
                    "verb": "triton_judge",
                    "verdict": res.get("verdict"),
                    "ready_for_gpu": res.get("ready_for_gpu"),
                    "elapsed_ms": res.get("elapsed_ms"),
                    "output_tokens": max(1, len(txt) // 4),
                    "ts": time.time(),
                }) + "\n")
        except OSError:
            pass
    print(txt)
    return 0 if res["ready_for_gpu"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
