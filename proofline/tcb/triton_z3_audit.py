"""AST-to-Z3 Symbolic Audit for Triton Kernels (0-GPU, Pure Python + Z3 SMT).

Extracts indexing expressions, masking guards, runtime launch traps, and strided shared-memory
patterns directly from `@triton.jit` Python ASTs and discharges them with Z3 5.x (`QF_LIA`):
  1. Static Triton 3.x compile blockers:
       - `TRITON-NON-CONSTEXPR-GLOBAL`
       - `TRITON-LAUNCH-ARITY`
  2. L3 short-kernel host-tax warnings:
       - `TRITON-RUNTIME-AUTOTUNE` (40-80 us Python key-dispatch tax on sub-ms kernels)
       - `HOST-SYNC-BUBBLE` (`.item()` / `.tolist()` inside hot dispatch path)
  3. Z3 SMT Symbolic Unmasked Tile OOB Check (`Z3-UNMASKED-TILE-MEMOP`):
       - Tracks vector variables derived from `tl.arange(0, B)` that include a program-id/loop
         offset and are NOT clamped (`tl.minimum`/`tl.where`/`%`) and NOT inside a static
         divisibility guard (`if N % B == 0:`).
       - When used in `tl.load`/`tl.store` without `mask=`, asks Z3 to synthesize a minimal
         non-power-of-2 OOB counterexample `(N, pid, lane, oob_idx)`.
  4. Z3 SMT Modular Bank-Conflict Check (`Z3-SMEM-BANK-CONFLICT`):
       - Checks constant integer strides `lane * S` on shared-memory / inline PTX accesses without
         XOR swizzling (`^`) via `z3_analyze_bank_conflict` (`gcd(S, 32)`).
"""

from __future__ import annotations

import ast
import math
from typing import Any

from proofline.tcb.blackbox_property_miner import z3_analyze_bank_conflict
from proofline.tcb.property_miner import z3_verify_tile_bounds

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


def _is_triton_jit_func(node: ast.FunctionDef) -> bool:
    return any(
        "triton.jit" in ast.unparse(d) or "triton.autotune" in ast.unparse(d)
        for d in node.decorator_list
    )


def _extract_const_int(node: ast.AST, const_map: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name) and node.id in const_map:
        return const_map[node.id]
    return None


def _is_divisibility_guard(test: ast.AST) -> bool:
    """Detect static guard patterns like `N % BN == 0` or `K % BK == 0`."""
    txt = ast.unparse(test)
    return ("%" in txt and "== 0" in txt) or ("IS_DIVISIBLE" in txt.upper())


def _expr_uses_clamp(node: ast.AST) -> bool:
    txt = ast.unparse(node)
    return any(tok in txt for tok in ("tl.minimum", "tl.maximum", "tl.where", "%"))


def _expr_uses_pid_or_loop(node: ast.AST, loop_vars: set[str], pid_vars: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and "program_id" in ast.unparse(sub.func):
            return True
        if isinstance(sub, ast.Name) and (sub.id in loop_vars or sub.id in pid_vars):
            return True
    return False


def _expr_uses_stride_or_ptr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            low = sub.id.lower()
            if "stride" in low or low.endswith("_ptr") or low == "ptr":
                return True
    return False


def _audit_kernel_z3_memory(kdef: ast.FunctionDef, module_consts: dict[str, int]) -> list[dict[str, Any]]:
    """Walk one `@triton.jit` kernel body, track arange/pid vector vars, and query Z3 on unmasked ops."""
    findings: list[dict[str, Any]] = []
    # Track vars holding `tl.arange(0, B)` -> block size B (None if symbolic)
    arange_vars: dict[str, int | None] = {}
    # Track vars holding unclamped tiled indices derived from pid/loop + arange -> block size B
    tiled_unclamped_vars: dict[str, int | None] = {}
    pid_vars: set[str] = set()
    loop_vars: set[str] = set()
    const_map = dict(module_consts)
    memop_hits = 0

    def _visit_block(stmts: list[ast.stmt], *, in_div_guard: bool = False) -> None:
        nonlocal memop_hits
        for st in stmts:
            if isinstance(st, ast.Assign):
                rhs = st.value
                rhs_s = ast.unparse(rhs)
                if "tl.arange" in rhs_s and isinstance(rhs, ast.Call):
                    bval = _extract_const_int(rhs.args[1], const_map) if len(rhs.args) >= 2 else None
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            arange_vars[t.id] = bval
                elif "program_id" in rhs_s:
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            pid_vars.add(t.id)
                else:
                    used_names = {n.id for n in ast.walk(rhs) if isinstance(n, ast.Name)}
                    hit_ar = [arange_vars[v] for v in used_names if v in arange_vars]
                    if not hit_ar and "tl.arange" in rhs_s:
                        hit_ar = [None]
                    has_pid_loop = _expr_uses_pid_or_loop(rhs, loop_vars, pid_vars) or any(
                        v in tiled_unclamped_vars for v in used_names
                    )
                    if hit_ar and has_pid_loop and not _expr_uses_clamp(rhs) and not _expr_uses_stride_or_ptr(rhs):
                        bval = next((b for b in hit_ar if b is not None), 64)
                        for t in st.targets:
                            if isinstance(t, ast.Name):
                                tiled_unclamped_vars[t.id] = bval
                    elif has_pid_loop and not hit_ar and not _expr_uses_stride_or_ptr(rhs):
                        # Propagate scalar block starts like `block_start = pid * BLOCK_SIZE`
                        for t in st.targets:
                            if isinstance(t, ast.Name):
                                pid_vars.add(t.id)
                    elif isinstance(rhs, ast.Constant) and isinstance(rhs.value, int):
                        for t in st.targets:
                            if isinstance(t, ast.Name):
                                const_map[t.id] = int(rhs.value)
                    else:
                        if _expr_uses_clamp(rhs):
                            for t in st.targets:
                                if isinstance(t, ast.Name):
                                    tiled_unclamped_vars.pop(t.id, None)

            elif isinstance(st, ast.For):
                if isinstance(st.target, ast.Name):
                    loop_vars.add(st.target.id)
                _visit_block(st.body, in_div_guard=in_div_guard)
                _visit_block(st.orelse, in_div_guard=in_div_guard)
                continue

            elif isinstance(st, ast.If):
                # Check for Triton SSA pointer-type divergence: same var assigned from distinct non-constexpr params across branches
                if st.body and st.orelse:
                    runtime_params = {
                        a.arg
                        for a in (*kdef.args.posonlyargs, *kdef.args.args, *kdef.args.kwonlyargs)
                        if not (a.annotation is not None and "constexpr" in ast.unparse(a.annotation))
                    }
                    def _branch_ptr_roots(block: list[ast.stmt]) -> dict[str, set[str]]:
                        out_map: dict[str, set[str]] = {}
                        for bst in block:
                            if isinstance(bst, ast.Assign):
                                # Only look at the leftmost base name of pointer arithmetic (`Ptr + ...`)
                                base = bst.value
                                while isinstance(base, ast.BinOp) and isinstance(base.op, (ast.Add, ast.Sub)):
                                    base = base.left
                                if isinstance(base, ast.Name) and base.id in runtime_params:
                                    for t in bst.targets:
                                        if isinstance(t, ast.Name):
                                            out_map.setdefault(t.id, set()).add(base.id)
                        return out_map
                    m_then = _branch_ptr_roots(st.body)
                    m_else = _branch_ptr_roots(st.orelse)
                    for vname in set(m_then) & set(m_else):
                        if m_then[vname] != m_else[vname] and len(m_then[vname]) == 1 and len(m_else[vname]) == 1:
                            p_a = next(iter(m_then[vname]))
                            p_b = next(iter(m_else[vname]))
                            findings.append({
                                "severity": "medium",
                                "code": "TRITON-SSA-PTR-DIVERGENCE",
                                "kernel": kdef.name,
                                "line": getattr(st, "lineno", 0),
                                "msg": (
                                    f"Branch@L{getattr(st, 'lineno', 0)} in '{kdef.name}' assigns `{vname}` from `{p_a}` vs `{p_b}`; "
                                    "if dtypes differ (e.g., bf16* vs fp32*), Triton SSA phi-node fails to compile — use separate `tl.store` calls instead."
                                ),
                            })
                guard_then = in_div_guard or _is_divisibility_guard(st.test)
                _visit_block(st.body, in_div_guard=guard_then)
                _visit_block(st.orelse, in_div_guard=in_div_guard)
                continue

            for sub in ast.walk(st):
                if not isinstance(sub, ast.Call):
                    continue
                fn_s = ast.unparse(sub.func)
                if fn_s in ("tl.load", "tl.store") and not in_div_guard and memop_hits < 3:
                    has_mask = any(kw.arg in ("mask", "boundary_check") for kw in sub.keywords) or (
                        fn_s == "tl.load" and len(sub.args) >= 2
                    ) or (fn_s == "tl.store" and len(sub.args) >= 3)
                    if not has_mask and sub.args:
                        ptr_expr = sub.args[0]
                        if _expr_uses_clamp(ptr_expr):
                            continue
                        names_in_ptr = {n.id for n in ast.walk(ptr_expr) if isinstance(n, ast.Name)}
                        risky = [v for v in names_in_ptr if v in tiled_unclamped_vars]
                        bsz: int | None = None
                        risky_label = ""
                        if risky:
                            risky_label = risky[0]
                            bsz = tiled_unclamped_vars[risky[0]] or 64
                        else:
                            # Also catch inline `x_ptr + pid * BLOCK + offs` (without stride)
                            ar_hits = [v for v in names_in_ptr if v in arange_vars]
                            if ar_hits and _expr_uses_pid_or_loop(ptr_expr, loop_vars, pid_vars):
                                has_stride = any("stride" in v.lower() for v in names_in_ptr)
                                if not has_stride:
                                    risky_label = ar_hits[0]
                                    bsz = arange_vars[ar_hits[0]] or 64
                        if risky_label:
                            memop_hits += 1
                            z3_res = z3_verify_tile_bounds(
                                block_size=int(bsz or 64),
                                dim_min=1,
                                dim_max=65536,
                                require_power_of_two=False,
                                guarded_with_mask=False,
                            )
                            findings.append({
                                "severity": "medium",
                                "code": "Z3-UNMASKED-TILE-MEMOP",
                                "kernel": kdef.name,
                                "line": getattr(sub, "lineno", 0),
                                "msg": (
                                    f"Unmasked `{fn_s}`@L{getattr(sub, 'lineno', 0)} in '{kdef.name}' uses tiled index "
                                    f"`{risky_label}` without `mask=` or divisibility guard; Z3 OOB witness: "
                                    f"{z3_res.get('counterexample')}"
                                ),
                                "z3_proof": {
                                    "status": z3_res.get("status"),
                                    "counterexample": z3_res.get("counterexample"),
                                },
                            })
                elif "inline_asm_elementwise" in fn_s:
                    call_txt = ast.unparse(sub)
                    if ".shared" in call_txt and "^" not in call_txt:
                        for kw in sub.keywords:
                            if kw.arg == "args" and isinstance(kw.value, ast.List):
                                for arg_el in kw.value.elts:
                                    for bnode in ast.walk(arg_el):
                                        if isinstance(bnode, ast.BinOp) and isinstance(bnode.op, ast.Mult):
                                            c_val = _extract_const_int(bnode.right, const_map) or _extract_const_int(bnode.left, const_map)
                                            if c_val is not None and c_val >= 8 and c_val % 4 == 0:
                                                stride_words = c_val // 4
                                                if stride_words > 1 and math.gcd(stride_words, 32) > 1:
                                                    z3_bc = z3_analyze_bank_conflict(stride_words=stride_words, num_banks=32)
                                                    if not z3_bc.get("conflict_free", True):
                                                        findings.append({
                                                            "severity": "low",
                                                            "code": "Z3-SMEM-BANK-CONFLICT",
                                                            "kernel": kdef.name,
                                                            "line": getattr(sub, "lineno", 0),
                                                            "msg": (
                                                                f"Inline PTX shared access@L{getattr(sub, 'lineno', 0)} uses stride={stride_words} words "
                                                                f"without XOR swizzle -> Z3 proves {z3_bc['conflict_way']}-way bank conflict (lanes {z3_bc['colliding_lanes']})."
                                                            ),
                                                            "z3_proof": {
                                                                "conflict_way": z3_bc.get("conflict_way"),
                                                                "colliding_lanes": z3_bc.get("colliding_lanes"),
                                                            },
                                                        })

    _visit_block(kdef.body)
    return findings


def audit_triton_source_with_z3(src: str, filename: str = "candidate.py") -> dict[str, Any]:
    """Run full zero-GPU AST + Z3 symbolic preflight audit on arbitrary Triton Python source."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        return {
            "ok": False,
            "triton_kernels": [],
            "findings": [{"severity": "high", "code": "SYNTAX-ERROR", "msg": f"SyntaxError@L{exc.lineno}: {exc.msg}"}],
        }

    findings: list[dict[str, Any]] = []
    non_constexpr_globals: set[str] = set()
    module_consts: dict[str, int] = {}

    for top in tree.body:
        if isinstance(top, ast.Assign):
            rhs = ast.unparse(top.value)
            is_ce = "constexpr(" in rhs
            for tgt in top.targets:
                if isinstance(tgt, ast.Name):
                    if isinstance(top.value, ast.Constant) and isinstance(top.value.value, int) and not isinstance(top.value.value, bool):
                        module_consts[tgt.id] = int(top.value.value)
                    if not is_ce:
                        non_constexpr_globals.add(tgt.id)
        elif isinstance(top, ast.AnnAssign) and isinstance(top.target, ast.Name):
            rhs = ast.unparse(top.value) if top.value is not None else ""
            if "constexpr(" not in rhs:
                non_constexpr_globals.add(top.target.id)

    kernel_defs: dict[str, ast.FunctionDef] = {}
    has_runtime_autotune = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and _is_triton_jit_func(node):
            kernel_defs[node.name] = node
            if any("autotune" in ast.unparse(d) for d in node.decorator_list):
                has_runtime_autotune = True
            locals_set = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
            if node.args.vararg:
                locals_set.add(node.args.vararg.arg)
            if node.args.kwarg:
                locals_set.add(node.args.kwarg.arg)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    locals_set.add(sub.id)
            bad: list[str] = []
            seen: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    if sub.id in non_constexpr_globals and sub.id not in locals_set and sub.id not in seen:
                        seen.add(sub.id)
                        bad.append(f"{sub.id}@L{getattr(sub, 'lineno', 0)}")
            if bad:
                findings.append({
                    "severity": "high",
                    "code": "TRITON-NON-CONSTEXPR-GLOBAL",
                    "kernel": node.name,
                    "msg": f"@triton.jit '{node.name}' reads non-constexpr global(s): {', '.join(bad)}. Pass as `: tl.constexpr` or inline literal.",
                })
            # Z3 symbolic unmasked OOB & shared bank conflict audit
            findings.extend(_audit_kernel_z3_memory(node, module_consts))
        elif isinstance(node, ast.Call):
            fn_txt = ast.unparse(node.func)
            if "triton.autotune" in fn_txt or fn_txt.endswith(".autotune"):
                has_runtime_autotune = True

    # Launch arity & kwarg checks
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)):
            continue
        tgt = node.func.value
        kname = tgt.id if isinstance(tgt, ast.Name) else (tgt.attr if isinstance(tgt, ast.Attribute) else "")
        if kname not in kernel_defs:
            continue
        kdef = kernel_defs[kname]
        has_autotune = any("autotune" in ast.unparse(d) for d in kdef.decorator_list)
        all_pos = [*kdef.args.posonlyargs, *kdef.args.args]
        pos_names = [a.arg for a in all_pos]
        kwonly_names = [a.arg for a in kdef.args.kwonlyargs]
        all_params = set(pos_names) | set(kwonly_names)
        req_pos = pos_names[: len(pos_names) - len(kdef.args.defaults)]
        req_kw = [a.arg for a, dv in zip(kdef.args.kwonlyargs, kdef.args.kw_defaults) if dv is None]
        has_star = any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords)
        user_kw = [kw.arg for kw in node.keywords if kw.arg is not None and kw.arg not in _TRITON_RUNTIME_KWARGS]

        if kdef.args.kwarg is None:
            unk = [k for k in user_kw if k not in all_params]
            if unk:
                findings.append({
                    "severity": "high",
                    "code": "TRITON-LAUNCH-ARITY",
                    "kernel": kname,
                    "msg": f"Launch '{kname}[...]'@L{getattr(node, 'lineno', 0)} passes unknown kwarg(s): {', '.join(unk)}.",
                })
        if not has_star and not has_autotune:
            n_pos = len(node.args)
            if kdef.args.vararg is None and n_pos > len(pos_names):
                findings.append({
                    "severity": "high",
                    "code": "TRITON-LAUNCH-ARITY",
                    "kernel": kname,
                    "msg": f"Launch '{kname}[...]'@L{getattr(node, 'lineno', 0)} passes {n_pos} positional args, max {len(pos_names)}.",
                })
            covered = set(pos_names[:n_pos]) | set(user_kw)
            missing = [p for p in (*req_pos, *req_kw) if p not in covered]
            if missing:
                findings.append({
                    "severity": "high",
                    "code": "TRITON-LAUNCH-ARITY",
                    "kernel": kname,
                    "msg": f"Launch '{kname}[...]'@L{getattr(node, 'lineno', 0)} missing {len(missing)} required arg(s): {', '.join(missing[:8])}.",
                })

    if has_runtime_autotune:
        findings.append({
            "severity": "medium",
            "code": "TRITON-RUNTIME-AUTOTUNE",
            "msg": "Runtime `triton.autotune` adds 40-80 us Python dispatch tax on sub-ms kernels; prefer static `num_warps`/`num_stages`.",
        })

    # Host sync check & raw-pointer CUDAGraph capture trap outside fallback helpers
    for top in tree.body:
        if isinstance(top, ast.FunctionDef) and not top.name.startswith(("_torch", "_cpu", "_ref")):
            fn_src = ast.unparse(top)
            if ".item()" in fn_src or ".tolist()" in fn_src:
                findings.append({
                    "severity": "medium",
                    "code": "HOST-SYNC-BUBBLE",
                    "msg": f"Function '{top.name}' calls `.item()`/`.tolist()`, which triggers a ~40 us CUDA stream sync bubble.",
                })
            if "CUDAGraph(" in fn_src or "torch.cuda.graph(" in fn_src:
                if ".copy_(" not in fn_src and "data_ptr()" not in fn_src:
                    findings.append({
                        "severity": "high",
                        "code": "CUDA-GRAPH-RAW-PTR-TRAP",
                        "msg": (
                            f"Function '{top.name}' captures a CUDAGraph without static buffer `.copy_()` or `data_ptr()` keying; "
                            "replaying on new caller tensors reads/writes freed addresses (CUDA illegal memory access)!"
                        ),
                    })

    has_high = any(f["severity"] == "high" for f in findings)
    # Keep medium Z3-UNMASKED-TILE-MEMOP compact (max 2 per file) to stay token-lean for agents
    compact_findings: list[dict[str, Any]] = []
    oob_seen = 0
    for f in findings:
        if f.get("code") == "Z3-UNMASKED-TILE-MEMOP":
            oob_seen += 1
            if oob_seen > 2:
                continue
        compact_findings.append(f)
    return {
        "ok": not has_high,
        "triton_kernels": list(kernel_defs.keys()),
        "findings": compact_findings,
    }
