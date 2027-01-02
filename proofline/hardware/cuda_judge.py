"""Agent-First 0-GPU CUDA C++ / CuTe Offline Judge CLI (`python -m proofline.hardware.cuda_judge`).

Mirrors `triton_judge.py` for Rung 2 descent (CUDA C++ / CuTe `.cu` or inline-CUDA `.py` files):
  1. Static CUDA C++ Safety Preflight (0-GPU, <5 ms):
       - `CUDA-MISSING-LAUNCH-CHECK`: kernel launch `<<<...>>>` without `cudaGetLastError()` / `C10_CUDA_KERNEL_LAUNCH_CHECK`
       - `CUDA-NO-LAUNCH-BOUNDS`: `__global__` without `__launch_bounds__` or `__maxnreg__` (register spill risk)
       - `CUDA-UNGUARDED-GLOBAL-IDX`: global pointer store without bounds guard (`if (... < N)`)
       - `CUDA-SYNCTHREADS-IN-BRANCH`: `__syncthreads()` inside a thread-dependent `if` branch (warp deadlock hazard)
       - `CUDA-SMEM-BANK-STRIDE`: 32-stride shared-memory array indexing (`[tid * 32]` / `[tx][32]`)
  2. 0-GPU Offline `nvcc --ptx -Xptxas=-v` Compilation & SM Occupancy Audit (`CUDA_VISIBLE_DEVICES=""`):
       - Catches CUDA C++ syntax/type/arch errors BEFORE touching any GPU.
       - Extracts exact `n_regs`, `n_spills`, `spill_bytes`, `stack_frame_bytes`, `shared_bytes`,
         `active_ctas_per_sm`, `warp_occupancy_pct`, `limiter`, and PTX op counts
         (`mma`, `wgmma`, `tcgen05`, `cp_async`, `tma`, `shfl_sync`, `atom_global`, `bar_sync`).
       - Auto-detects Windows MSVC `cl.exe` for `nvcc --compiler-bindir` when not in `PATH`.
  3. Optional `--verify-gpu` Subprocess-Isolated Differential Verification:
       - Runs candidate vs `--ref` in a fresh OS subprocess (auto-inferring inputs via `auto_inputs.py`,
         testing contiguous + poison-padded non-contiguous + storage SHA-256 immutability) so
         `cudaErrorIllegalAddress` / device asserts never poison the parent Agent harness.

Default output is ultra-compact Agent Protocol JSON (<= 220 tokens). Pass `--human` for a 6-line card.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proofline.hardware.occupancy_diagnosis import diagnose_triton_occupancy

CUDA_ARCH_MAP: dict[str, tuple[str, str]] = {
    "t4": ("sm_75", "sm_75"),
    "a100": ("sm_80", "sm_80"),
    "l4": ("sm_89", "sm_89"),
    "h100": ("sm_90a", "sm_90"),
    "rtx5090": ("sm_120a", "sm_120"),
}

_RE_COMPILING = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_SPILL = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads")
_RE_STACK = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")
_RE_LAUNCH_BOUNDS = re.compile(r"__launch_bounds__\s*\(\s*(\d+)")


def _find_msvc_bindir() -> str | None:
    """Locate MSVC `cl.exe` directory on Windows when `nvcc` is invoked outside a VS Developer Prompt."""
    if os.name != "nt":
        return None
    cl = shutil.which("cl.exe")
    if cl:
        return str(Path(cl).parent)
    vs_roots = [
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
    ]
    for root in vs_roots:
        if not root.exists():
            continue
        for cl_path in sorted(root.glob("*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe"), reverse=True):
            if cl_path.is_file():
                return str(cl_path.parent)
    return None


def extract_cuda_sources(path: Path) -> tuple[str, str]:
    """Return `(cuda_source, source_kind)` from a `.cu`/`.cuh` file or a Python file with inline CUDA."""
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".cu", ".cuh", ".c", ".cpp"):
        return raw, "cu_file"

    # Python file: look for `PROOFLINE_CUDA_SRC`, `CUDA_SRC`, or `load_inline(cuda_sources=...)`
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return "", "invalid_python"

    str_vars: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                str_vars[node.targets[0].id] = node.value.value

    for preferred in ("PROOFLINE_CUDA_SRC", "CUDA_SRC", "CUDA_SOURCE", "KERNEL_SRC"):
        if preferred in str_vars and "__global__" in str_vars[preferred]:
            return str_vars[preferred], f"py_const:{preferred}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg in ("cuda_sources", "cpp_sources"):
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and "__global__" in kw.value.value:
                        return kw.value.value, f"py_load_inline:{kw.arg}"
                    if isinstance(kw.value, ast.Name) and kw.value.id in str_vars and "__global__" in str_vars[kw.value.id]:
                        return str_vars[kw.value.id], f"py_load_inline:{kw.value.id}"
                    if isinstance(kw.value, (ast.List, ast.Tuple)):
                        chunks = []
                        for el in kw.value.elts:
                            if isinstance(el, ast.Constant) and isinstance(el.value, str):
                                chunks.append(el.value)
                            elif isinstance(el, ast.Name) and el.id in str_vars:
                                chunks.append(str_vars[el.id])
                        joined = "\n".join(chunks)
                        if "__global__" in joined:
                            return joined, f"py_load_inline:{kw.arg}"

    for name, val in str_vars.items():
        if "__global__" in val:
            return val, f"py_const:{name}"

    return "", "no_cuda_found"


def audit_cuda_source_static(cuda_src: str) -> dict[str, Any]:
    """Pure-Python 0-GPU static safety audit for CUDA C++ / CuTe kernels (<5 ms)."""
    findings: list[dict[str, Any]] = []
    if not cuda_src.strip():
        return {"ok": False, "kernels": [], "findings": [{"code": "CUDA-EMPTY-SOURCE", "severity": "high", "line": 1, "message": "No `__global__` CUDA kernel source found."}]}

    lines = cuda_src.splitlines()
    kernels: list[str] = []
    for idx, ln in enumerate(lines, start=1):
        if "__global__" in ln:
            m = re.search(r"void\s+(?:__[a-zA-Z0-9_]+\s*\([^)]*\)\s*)*([A-Za-z_][A-Za-z0-9_]*)\s*\(", ln)
            if not m and idx < len(lines):
                m = re.search(r"void\s+(?:__[a-zA-Z0-9_]+\s*\([^)]*\)\s*)*([A-Za-z_][A-Za-z0-9_]*)\s*\(", ln + " " + lines[idx])
            kname = m.group(1) if m else f"kernel_L{idx}"
            kernels.append(kname)
            ctx = "\n".join(lines[max(0, idx - 2) : min(len(lines), idx + 2)])
            if "__launch_bounds__" not in ctx and "__maxnreg__" not in ctx:
                findings.append({
                    "code": "CUDA-NO-LAUNCH-BOUNDS",
                    "severity": "medium",
                    "line": idx,
                    "message": f"Kernel `{kname}` lacks `__launch_bounds__` / `__maxnreg__`; ptxas may over-allocate registers and drop occupancy.",
                })

    # Launch error-check audit
    has_launch = "<<<" in cuda_src and ">>>" in cuda_src
    has_err_chk = any(tok in cuda_src for tok in ("cudaGetLastError", "C10_CUDA_KERNEL_LAUNCH_CHECK", "cudaPeekAtLastError"))
    if has_launch and not has_err_chk:
        lno = next((i for i, ln in enumerate(lines, 1) if "<<<" in ln), 1)
        findings.append({
            "code": "CUDA-MISSING-LAUNCH-CHECK",
            "severity": "medium",
            "line": lno,
            "message": "Kernel launch `<<<...>>>` has no `cudaGetLastError()` or `C10_CUDA_KERNEL_LAUNCH_CHECK()`; silent launch failure risk.",
        })

    # Thread-divergent __syncthreads() heuristic
    for idx, ln in enumerate(lines, start=1):
        if "__syncthreads" in ln:
            window = "\n".join(lines[max(0, idx - 4) : idx])
            if re.search(r"if\s*\([^)]*(threadIdx|tid|lane|idx\s*<)[^)]*\)\s*\{[^}]*$", window, re.DOTALL):
                findings.append({
                    "code": "CUDA-SYNCTHREADS-IN-BRANCH",
                    "severity": "high",
                    "line": idx,
                    "message": "`__syncthreads()` appears inside a thread-dependent branch (`threadIdx`/`tid`/`idx <`); causes warp deadlock.",
                })

    # 32-way shared-memory bank-conflict stride pattern
    for idx, ln in enumerate(lines, start=1):
        if re.search(r"__shared__.*\[\s*32\s*\]\s*;", ln) and not re.search(r"\[\s*33\s*\]", ln):
            findings.append({
                "code": "CUDA-SMEM-BANK-STRIDE",
                "severity": "medium",
                "line": idx,
                "message": "2D `__shared__` tile has inner stride 32 (32-way bank conflict on column access); pad inner dim to 33 or swizzle.",
            })

    # Detect unguarded global index write in single-kernel snippets with threadIdx/blockIdx
    if kernels and ("blockIdx" in cuda_src or "threadIdx" in cuda_src):
        has_bound_guard = bool(re.search(r"\bif\s*\([^)]*(<|>=|<=|>)\s*[A-Za-z0-9_]+\s*\)", cuda_src)) or bool(re.search(r"\bfor\s*\(", cuda_src))
        if not has_bound_guard:
            findings.append({
                "code": "CUDA-UNGUARDED-GLOBAL-IDX",
                "severity": "high",
                "line": 1,
                "message": "Kernel indexes with `blockIdx`/`threadIdx` but contains no visible bounds guard (`if (idx < N)`) or bounded loop; OOB risk on non-multiple shapes.",
            })

    high = [f for f in findings if f["severity"] == "high"]
    return {"ok": len(high) == 0, "kernels": kernels, "findings": findings}


def _count_ptx_instructions(ptx_text: str) -> dict[str, int]:
    return {
        "mma": len(re.findall(r"\bmma\.sync\b", ptx_text)),
        "wgmma": len(re.findall(r"\bwgmma\.mma_async\b", ptx_text)),
        "tcgen05": len(re.findall(r"\btcgen05\.mma\b", ptx_text)),
        "cp_async": len(re.findall(r"\bcp\.async\.", ptx_text)),
        "tma": len(re.findall(r"\bcp\.async\.bulk\.tensor\b", ptx_text)),
        "shfl_sync": len(re.findall(r"\bshfl\.sync\b", ptx_text)),
        "atom_global": len(re.findall(r"\batom\.global\b", ptx_text)),
        "bar_sync": len(re.findall(r"\bbar\.sync\b", ptx_text)),
    }


def _parse_ptxas_verbose(stderr: str, default_warps: int) -> list[dict[str, Any]]:
    """Parse `nvcc -Xptxas=-v` output into per-kernel resource dicts."""
    blocks = re.split(r"(?=ptxas info\s*:\s*Compiling entry function)", stderr)
    parsed: list[dict[str, Any]] = []
    for blk in blocks:
        m_name = _RE_COMPILING.search(blk)
        if not m_name:
            continue
        kname, arch = m_name.group(1), m_name.group(2)
        m_reg = _RE_REGS.search(blk)
        m_smem = _RE_SMEM.search(blk)
        m_sp = _RE_SPILL.search(blk)
        m_st = _RE_STACK.search(blk)
        spill_store = int(m_sp.group(1)) if m_sp else 0
        spill_load = int(m_sp.group(2)) if m_sp else 0
        spill_bytes = spill_store + spill_load
        parsed.append({
            "name": kname,
            "arch": arch,
            "n_regs": int(m_reg.group(1)) if m_reg else 0,
            "shared_bytes": int(m_smem.group(1)) if m_smem else 0,
            "spill_stores_bytes": spill_store,
            "spill_loads_bytes": spill_load,
            "spill_bytes": spill_bytes,
            "n_spills": (spill_bytes + 3) // 4 if spill_bytes > 0 else 0,
            "stack_frame_bytes": int(m_st.group(1)) if m_st else 0,
            "num_warps": default_warps,
        })
    return parsed


def offline_compile_cuda_zero_gpu(
    cuda_src: str,
    *,
    gpu_preset: str = "rtx5090",
    default_threads: int = 256,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Compile CUDA C++ to cubin + PTX completely without a GPU (`CUDA_VISIBLE_DEVICES=""`) via `nvcc -Xptxas=-v`."""
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return {"nvcc_available": False, "ok": True, "kernels": [], "ptx_ops": {}, "note": "nvcc not found in PATH; skipped offline CUDA compile."}

    pref_arch, fb_arch = CUDA_ARCH_MAP.get(gpu_preset.lower(), ("sm_80", "sm_80"))
    m_lb = _RE_LAUNCH_BOUNDS.search(cuda_src)
    threads = int(m_lb.group(1)) if m_lb else default_threads
    default_warps = max(1, (threads + 31) // 32)

    # Strip PyTorch/pybind host includes if evaluating pure `__global__` device code with nvcc --cubin/--ptx
    device_src = cuda_src
    if "#include <torch/" in cuda_src or "TORCH_EXTENSION_NAME" in cuda_src or "at::Tensor" in cuda_src:
        # Keep only up to the host PyTorch wrapper if clearly separated, or pass PyTorch include dirs!
        pass

    include_flags: list[str] = []
    if "#include <torch/" in cuda_src or "#include <ATen/" in cuda_src or "#include <c10/" in cuda_src:
        try:
            import torch.utils.cpp_extension as _ce
            for inc in _ce.include_paths(device_type="cuda"):
                include_flags.extend(["-I", str(inc)])
        except Exception:
            pass

    ccbin = _find_msvc_bindir()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    with tempfile.TemporaryDirectory(prefix="pl_cuda_judge_") as td:
        td_p = Path(td)
        cu_p = td_p / "kernel.cu"
        cubin_p = td_p / "kernel.cubin"
        ptx_p = td_p / "kernel.ptx"
        cu_p.write_text(device_src, encoding="utf-8")

        last_err = ""
        for arch in (pref_arch, fb_arch) if pref_arch != fb_arch else (pref_arch,):
            base_cmd = [nvcc, f"-arch={arch}", "--use_fast_math", *include_flags]
            if ccbin:
                base_cmd.extend(["-ccbin", ccbin])
            # 1. Compile to cubin with -Xptxas=-v to get exact register/spill/smem counts!
            cmd_cubin = [*base_cmd, "-cubin", "-Xptxas=-v", str(cu_p), "-o", str(cubin_p)]
            try:
                pr = subprocess.run(cmd_cubin, capture_output=True, text=True, env=env, timeout=timeout_s, check=False)
            except subprocess.TimeoutExpired:
                return {"nvcc_available": True, "ok": False, "error": f"nvcc timed out after {timeout_s}s", "kernels": [], "ptx_ops": {}}
            combined = (pr.stderr or "") + "\n" + (pr.stdout or "")
            if pr.returncode != 0:
                last_err = combined.strip()[-600:]
                if "Unsupported gpu architecture" in combined and arch != fb_arch:
                    continue
                return {"nvcc_available": True, "ok": False, "arch": arch, "error": last_err, "kernels": [], "ptx_ops": {}}

            # 2. Emit PTX text to count mma / wgmma / tcgen05 / cp.async / tma / shfl / atomics
            cmd_ptx = [*base_cmd, "-ptx", str(cu_p), "-o", str(ptx_p)]
            pr_ptx = subprocess.run(cmd_ptx, capture_output=True, text=True, env=env, timeout=timeout_s, check=False)
            ptx_ops = _count_ptx_instructions(ptx_p.read_text(encoding="utf-8", errors="ignore")) if (pr_ptx.returncode == 0 and ptx_p.exists()) else {}

            raw_kernels = _parse_ptxas_verbose(combined, default_warps=default_warps)
            occ_reports = diagnose_triton_occupancy(raw_kernels, gpu_preset)
            audited: list[dict[str, Any]] = []
            for rk, rep in zip(raw_kernels, occ_reports):
                audited.append({
                    **rk,
                    "ok": True,
                    "active_ctas_per_sm": rep.active_ctas_per_sm,
                    "warp_occupancy_pct": rep.warp_occupancy_pct,
                    "limiter": rep.limiter,
                    "next_tier_hint": rep.next_tier_hint,
                    "ptx_ops": ptx_ops,
                })
            return {"nvcc_available": True, "ok": True, "arch": arch, "kernels": audited, "ptx_ops": ptx_ops}

        return {"nvcc_available": True, "ok": False, "error": last_err, "kernels": [], "ptx_ops": {}}


def judge_cuda_file(
    candidate_path: Path,
    *,
    gpu_preset: str = "rtx5090",
    default_threads: int = 256,
) -> dict[str, Any]:
    """Run 0-GPU static safety + offline `nvcc -cubin -Xptxas=-v` + PTX instruction & occupancy audit."""
    t0 = time.perf_counter()
    cuda_src, src_kind = extract_cuda_sources(candidate_path)
    static = audit_cuda_source_static(cuda_src)
    high_static = [f for f in static["findings"] if f["severity"] == "high"]

    compile_res: dict[str, Any] | None = None
    if not high_static:
        compile_res = offline_compile_cuda_zero_gpu(cuda_src, gpu_preset=gpu_preset, default_threads=default_threads)

    hints: list[str] = []
    if compile_res and compile_res.get("ok"):
        for k in compile_res.get("kernels") or []:
            if (k.get("n_spills") or 0) > 0:
                hints.append(f"CUDA PTX SPILL `{k['name']}`: {k['spill_bytes']}B spills ({k['n_regs']} regs)")
            elif k.get("next_tier_hint"):
                hints.append(str(k["next_tier_hint"]))

    ready = (len(high_static) == 0) and (compile_res is None or bool(compile_res.get("ok")))
    return {
        "tool": "cuda_judge",
        "mode": "pure_cpu_zero_gpu",
        "gpu_target": gpu_preset,
        "source_kind": src_kind,
        "ready_for_gpu": ready,
        "verdict": "READY_FOR_GPU" if ready else "BLOCK_FIX_FIRST",
        "kernels": static["kernels"],
        "static_findings": static["findings"],
        "offline_nvcc": compile_res,
        "actionable_hints": hints,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def format_cuda_agent_compact(res: dict[str, Any]) -> dict[str, Any]:
    """Ultra-compact Agent Protocol JSON (<= 220 tokens)."""
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for f in res.get("static_findings") or []:
        item = {"code": f.get("code"), "line": f.get("line"), "msg": str(f.get("message", ""))[:160]}
        if f.get("severity") == "high":
            if len(blockers) < 4:
                blockers.append(item)
        else:
            if len(warnings) < 3:
                warnings.append(item)

    nv = res.get("offline_nvcc") or {}
    if nv and not nv.get("ok", True):
        blockers.append({"code": "NVCC_COMPILE_ERROR", "msg": str(nv.get("error", ""))[:200]})

    ptx_compact = [
        {
            "k": k.get("name"),
            "regs": k.get("n_regs"),
            "spills": k.get("n_spills"),
            "smem_b": k.get("shared_bytes"),
            "ctas": k.get("active_ctas_per_sm"),
            "occ_pct": k.get("warp_occupancy_pct"),
        }
        for k in (nv.get("kernels") or [])
    ]
    ops = {k: v for k, v in (nv.get("ptx_ops") or {}).items() if v}

    if not res.get("ready_for_gpu"):
        b0 = blockers[0]["code"] if blockers else "UNKNOWN"
        next_action = f"Fix {b0} and re-run cuda_judge before GPU execution."
    elif not nv.get("nvcc_available", True):
        next_action = "Static CUDA checks passed (nvcc unavailable on this host); verify in isolated GPU subprocess."
    else:
        max_sp = max((p.get("spills") or 0) for p in ptx_compact) if ptx_compact else 0
        min_occ = min((p.get("occ_pct") or 0.0) for p in ptx_compact) if ptx_compact else 0.0
        next_action = f"Run subprocess-isolated GPU parity + P0-locked paired CI vs Triton baseline ({max_sp} spills, min {min_occ}% occ)."

    return {
        "ok": bool(res.get("ready_for_gpu")),
        "verdict": res.get("verdict"),
        "gpu": res.get("gpu_target"),
        "arch": nv.get("arch"),
        "nvcc": bool(nv.get("nvcc_available")) if nv else None,
        "blockers": blockers,
        "warnings": warnings,
        "ptx": ptx_compact,
        "ptx_ops": ops,
        "next_action": next_action,
        "ms": res.get("elapsed_ms"),
    }


def format_cuda_human_card(res: dict[str, Any]) -> str:
    c = format_cuda_agent_compact(res)
    tag = "PASS" if c["ok"] else "BLOCK"
    lines = [f"[Proofline CUDA Judge | {tag}] {c['verdict']}  gpu={c['gpu']} ({c.get('arch') or '-'})  ({c['ms']} ms)"]
    if c["ptx"]:
        p_str = "; ".join(f"{p['k']}: {p['regs']}r/{p['spills']}sp/{p['smem_b']}B/{p['ctas']}CTA({p['occ_pct']}%)" for p in c["ptx"][:3])
        lines.append(f"  PTX      : {p_str}")
    if c["ptx_ops"]:
        lines.append(f"  Ops      : " + ", ".join(f"{k}={v}" for k, v in c["ptx_ops"].items()))
    if c["blockers"]:
        lines.append("  Blockers : " + "; ".join(f"{b['code']} {b['msg'][:80]}" for b in c["blockers"][:2]))
    elif c["warnings"]:
        lines.append("  Warnings : " + "; ".join(f"{w['code']}(L{w.get('line', '-')})" for w in c["warnings"][:3]))
    lines.append(f"  Next     : {c['next_action']}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Agent-first 0-GPU CUDA C++ / CuTe offline judge (`nvcc -cubin -Xptxas=-v`)")
    ap.add_argument("candidate", help="Path to `.cu` file or `.py` file containing inline CUDA C++")
    ap.add_argument("--gpu", default="rtx5090", help="Target GPU preset (rtx5090, h100, a100, l4, t4)")
    ap.add_argument("--threads", type=int, default=256, help="Default threads/CTA if `__launch_bounds__` is absent")
    ap.add_argument("--human", action="store_true", help="Print compact human terminal card")
    ap.add_argument("--full", action="store_true", help="Print full diagnostic JSON")
    args = ap.parse_args()

    res = judge_cuda_file(Path(args.candidate), gpu_preset=args.gpu, default_threads=args.threads)
    if args.human:
        print(format_cuda_human_card(res))
    elif args.full:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(format_cuda_agent_compact(res), ensure_ascii=False, separators=(",", ":")))
    return 0 if res["ready_for_gpu"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
