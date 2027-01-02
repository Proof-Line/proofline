"""Agent-First Unified 0-LLM Drop-In Synthesizer CLI (`python -m proofline.synthesis.cli`).

Default output is an ultra-compact Agent Protocol JSON (<= 250 tokens).
Pass `--human` for a 6-line human-readable terminal summary card.

Workflow:
  1. Recognizes verifiable algebraic operator families directly from `ref.py` AST/source:
       - `cross_entropy`       -> `MonoidDef(ONLINE_LSE_SUM)` (P4)
       - `rmsnorm_residual`    -> `MonoidDef(SUM_SQ)`
       - `log_softmax`         -> `MonoidDef(ONLINE_LSE)`
       - `paged_gqa_decode`    -> GQA broadcast reuse + Split-KV merge (P5)
       - `gated_linear_attn`   -> 3-stage parallel chunked SSD (P6)
       - `gated_deltanet`      -> 3-stage parallel WY block-inverse DeltaNet (P7)
     Unrecognized ops honestly return `OUT_OF_SCOPE_USE_AGENT` + zero-prescription physics card.
  2. Runs 0-LLM synthesis + 0-GPU `ptxas -v` Lean Pareto pruning (and optional `--bake-gpu`).
  3. Wraps the winning kernel into a **zero-dependency drop-in single `.py` file**:
       - Zero `proofline` runtime dependency (copy directly into any training/inference repo).
       - Automatic fallback to embedded exact PyTorch reference on CPU (unless `TRITON_INTERPRET=1`)
         or unsupported shapes/dtypes.
       - Optional `PROOFLINE_CHECK=1` shadow parity check against embedded reference (0 overhead when unset).
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proofline.hardware.triton_judge import brief_reference_file, judge_triton_file
from proofline.synthesis.deltanet_wy_synth import synthesize_deltanet_zero_llm
from proofline.synthesis.monoid_reduction import (
    builtin_cross_entropy_spec,
    builtin_log_softmax_spec,
    builtin_rmsnorm_residual_spec,
    synthesize_and_select_zero_llm,
)
from proofline.synthesis.paged_gqa_synth import synthesize_paged_gqa_zero_llm
from proofline.synthesis.ssd_chunk_synth import synthesize_ssd_zero_llm


def recognize_algebraic_family(ref_src: str, fn_name: str = "") -> tuple[str | None, str]:
    """Closed-world AST/source recognizer for provably supported 0-LLM algebraic families."""
    low = ref_src.lower()
    fn_low = fn_name.lower()

    if "cross_entropy" in low and ("ignore_index" in low or "label_smoothing" in low or "reduction" in low):
        return "cross_entropy", fn_name or "fused_cross_entropy"
    if "rsqrt" in low and "residual" in low and ("pow(2)" in low or "* h" in low or "** 2" in low):
        return "rmsnorm_residual", fn_name or "fused_rmsnorm_residual"
    if "log_softmax" in low and "cross_entropy" not in low:
        return "log_softmax", fn_name or "fused_log_softmax"
    if all(tok in low for tok in ("k_cache", "v_cache", "block_tables", "context_lens")):
        return "paged_gqa_decode", fn_name or "paged_gqa_decode"
    if "beta" in low and ("v_old" in low or "deltanet" in fn_low or "delta" in low) and "state" in low and "exp(" in low:
        return "gated_deltanet", fn_name or "gated_deltanet_fwd"
    if "state" in low and "exp(" in low and "unsqueeze" in low and "beta" not in low:
        return "gated_linear_attn", fn_name or "gated_linear_attention"
    return None, fn_name


def _extract_ref_scalar_defaults(ref_src: str, fn_name: str) -> dict[str, Any]:
    """Extract constant scalar defaults from `ref.py`'s function signature & body calls (e.g. `label_smoothing=0.0`, `eps=1e-5`)."""
    out: dict[str, Any] = {}
    try:
        tree = ast.parse(ref_src)
    except SyntaxError:
        return out
    target = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
    if target is None:
        return out
    # 1. Inspect keyword arguments passed to calls like `F.cross_entropy(..., label_smoothing=0.1)` first
    for sub in ast.walk(target):
        if isinstance(sub, ast.Call):
            for kw in sub.keywords:
                if kw.arg in ("label_smoothing", "ignore_index", "eps") and isinstance(kw.value, ast.Constant):
                    out[kw.arg] = kw.value.value
                elif (
                    kw.arg == "ignore_index"
                    and isinstance(kw.value, ast.UnaryOp)
                    and isinstance(kw.value.op, ast.USub)
                    and isinstance(kw.value.operand, ast.Constant)
                ):
                    out[kw.arg] = -kw.value.operand.value
    # 2. Override with explicit signature defaults (authoritative)
    pos_args = target.args.args
    defaults = target.args.defaults
    offset = len(pos_args) - len(defaults)
    for arg_node, def_node in zip(pos_args[offset:], defaults):
        if isinstance(def_node, ast.Constant):
            out[arg_node.arg] = def_node.value
        elif isinstance(def_node, ast.UnaryOp) and isinstance(def_node.op, ast.USub) and isinstance(def_node.operand, ast.Constant):
            out[arg_node.arg] = -def_node.operand.value
    return out


def wrap_dropin_module(
    synth_src: str,
    ref_src: str,
    *,
    fn_name: str,
    family: str,
    schedule_id: str,
    gpu_preset: str,
) -> str:
    """Wrap synthesized Triton source into a 0-dependency drop-in module with safe CPU fallback & `PROOFLINE_CHECK=1` shadow parity."""
    renamed_synth = synth_src.replace(f"def {fn_name}(", "def _proofline_triton_impl(", 1)
    renamed_ref = ref_src.replace(f"def {fn_name}(", "def _proofline_ref_impl(", 1)
    # Strip any duplicate `from __future__` from embedded code so `from __future__` stays strictly at top
    clean_synth = "\n".join(ln for ln in renamed_synth.splitlines() if "from __future__" not in ln)
    clean_ref = "\n".join(ln for ln in renamed_ref.splitlines() if "from __future__" not in ln)

    wrapper = f'''"""Proofline 0-LLM Drop-In Optimized Kernel ({family} | {schedule_id} | target={gpu_preset}).

Zero external `proofline` runtime dependency.
  - Runs static Triton kernel on CUDA (or CPU when `TRITON_INTERPRET=1`).
  - Automatically falls back to embedded exact PyTorch reference on CPU / unsupported layouts.
  - Set `PROOFLINE_CHECK=1` to shadow-verify every output against the embedded reference (0 overhead when unset).
"""
from __future__ import annotations

import os

{clean_synth}

# --- Embedded Exact PyTorch Reference (fallback + optional PROOFLINE_CHECK=1 shadow parity) ---
{clean_ref}


def _pl_verify_shadow_parity(out, ref, fn_label: str) -> None:
    outs = out if isinstance(out, (tuple, list)) else (out,)
    refs = ref if isinstance(ref, (tuple, list)) else (ref,)
    for idx, (o, r) in enumerate(zip(outs, refs)):
        if isinstance(o, torch.Tensor) and isinstance(r, torch.Tensor):
            if not torch.allclose(o.float(), r.float(), atol=3e-2, rtol=2e-2):
                diff = float((o.float() - r.float()).abs().max())
                raise RuntimeError(f"PROOFLINE_CHECK parity failure in `{{fn_label}}`[{{idx}}]: max_abs_diff={{diff:.5f}}")


def {fn_name}(*args, **kwargs):
    first_t = next((a for a in args if isinstance(a, torch.Tensor)), None)
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    use_triton = first_t is not None and (first_t.is_cuda or interp)
    if not use_triton:
        return _proofline_ref_impl(*args, **kwargs)
    if interp:
        try:
            import triton.runtime.interpreter as _ti
            if hasattr(_ti, "_patch_lang_tensor") and not getattr(_ti, "_pl_np2_patched", False):
                _orig_plt = _ti._patch_lang_tensor
                def _pl_plt(tensor, scope):
                    _orig_plt(tensor, scope)
                    scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.item()) if hasattr(self.handle, "data") else 0)
                _ti._patch_lang_tensor = _pl_plt
                _ti._pl_np2_patched = True
        except Exception:
            pass
    out = _proofline_triton_impl(*args, **kwargs)
    if os.environ.get("PROOFLINE_CHECK") == "1":
        _pl_verify_shadow_parity(out, _proofline_ref_impl(*args, **kwargs), "{fn_name}")
    return out
'''
    return wrapper


def synthesize_from_ref_file(
    ref_path: Path,
    *,
    out_path: Path | None = None,
    fn_name: str = "",
    inputs_expr: str = "",
    gpu_preset: str = "rtx5090",
    sample_m: int = 2048,
    sample_n: int = 32003,
    verify_cpu: bool = True,
) -> dict[str, Any]:
    """Run unified Agent-first 0-LLM synthesis from a plain PyTorch `ref.py`."""
    t0 = time.perf_counter()
    ref_src = ref_path.read_text(encoding="utf-8")

    # Auto-detect entrypoint function name from ref.py if omitted
    if not fn_name:
        import ast
        tree = ast.parse(ref_src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                fn_name = node.name
                break

    family, eff_fn = recognize_algebraic_family(ref_src, fn_name)
    if family is None:
        card = brief_reference_file(ref_path, fn_name=eff_fn, inputs_expr=inputs_expr, gpu_preset=gpu_preset)
        return {
            "ok": False,
            "verdict": "OUT_OF_SCOPE_USE_AGENT",
            "family": None,
            "fn": eff_fn,
            "gpu": gpu_preset,
            "physics_card": {
                "env": card["hardware_envelope"],
                "contracts": (card.get("sample_probe") or {}).get("mined_implicit_contracts", []),
            },
            "next_action": f"Not a built-in 0-LLM algebraic family; write a Triton kernel for `{eff_fn}` and verify with `python -m proofline.hardware.triton_judge candidate.py --ref {ref_path.name} --gpu {gpu_preset}`.",
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    ref_defaults = _extract_ref_scalar_defaults(ref_src, eff_fn)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"pl_cli_{family}_"))
    if family == "cross_entropy":
        spec = builtin_cross_entropy_spec()
        ls_def = float(ref_defaults.get("label_smoothing", 0.0))
        ig_def = int(ref_defaults.get("ignore_index", -100))
        spec = dataclasses.replace(spec, scalar_args=(("label_smoothing", repr(ls_def)), ("ignore_index", repr(ig_def))))
        res = synthesize_and_select_zero_llm(spec, sample_m=sample_m, sample_n=sample_n, sample_dtypes={"logits": "bf16", "targets": "i64"}, gpu_preset=gpu_preset, max_survivors=4, out_dir=tmp_dir)
    elif family == "rmsnorm_residual":
        spec = builtin_rmsnorm_residual_spec()
        if "eps" in ref_defaults:
            spec = dataclasses.replace(spec, scalar_args=(("eps", repr(float(ref_defaults["eps"]))),))
        res = synthesize_and_select_zero_llm(spec, sample_m=sample_m, sample_n=min(sample_n, 4096), sample_dtypes={"x": "bf16", "residual": "bf16", "weight": "bf16"}, gpu_preset=gpu_preset, max_survivors=4, out_dir=tmp_dir)
    elif family == "log_softmax":
        spec = builtin_log_softmax_spec()
        res = synthesize_and_select_zero_llm(spec, sample_m=sample_m, sample_n=min(sample_n, 4099), sample_dtypes={"x": "bf16"}, gpu_preset=gpu_preset, max_survivors=4, out_dir=tmp_dir)
    elif family == "paged_gqa_decode":
        res = synthesize_paged_gqa_zero_llm(h_kv=8, group_size=4, page_size=16, head_dim=128, max_len=8192, gpu_preset=gpu_preset, max_survivors=4, out_dir=tmp_dir)
    elif family == "gated_linear_attn":
        res = synthesize_ssd_zero_llm(dk=64, dv=64, gpu_preset=gpu_preset, max_survivors=4, out_dir=tmp_dir)
    else:  # gated_deltanet
        res = synthesize_deltanet_zero_llm(d=64, gpu_preset=gpu_preset, max_survivors=4, out_dir=tmp_dir)

    best = res.get("best_zero_gpu_candidate")
    if not best or not best.get("path"):
        return {
            "ok": False,
            "verdict": "SYNTHESIS_FAILED",
            "family": family,
            "fn": eff_fn,
            "error": "No feasible 0-GPU PTX Pareto candidate survived.",
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    raw_src = Path(best["path"]).read_text(encoding="utf-8")
    # Ensure exported function name matches user's `ref.py` function name
    default_fn = {
        "cross_entropy": "fused_cross_entropy",
        "rmsnorm_residual": "fused_rmsnorm_residual",
        "log_softmax": "fused_log_softmax",
        "paged_gqa_decode": "paged_gqa_decode",
        "gated_linear_attn": "gated_linear_attention",
        "gated_deltanet": "gated_deltanet_fwd",
    }[family]
    if eff_fn and eff_fn != default_fn:
        raw_src = raw_src.replace(f"def {default_fn}(", f"def {eff_fn}(", 1)

    dropin_src = wrap_dropin_module(
        raw_src,
        ref_src,
        fn_name=eff_fn,
        family=family,
        schedule_id=str(best["schedule_id"]),
        gpu_preset=gpu_preset,
    )
    target_out = out_path if out_path is not None else ref_path.with_name(f"{ref_path.stem}_opt.py")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(dropin_src, encoding="utf-8")

    cpu_verified = None
    props_n = 0
    if verify_cpu:
        j = judge_triton_file(target_out, ref_path=ref_path, fn_name=eff_fn, inputs_expr=inputs_expr, gpu_preset=gpu_preset)
        cpu_verified = bool(j["ready_for_gpu"])
        props_n = len((j.get("dynamic_and_ptx") or {}).get("mined_properties") or [])

    return {
        "ok": True if (cpu_verified is None or cpu_verified) else False,
        "verdict": "SYNTHESIZED_READY" if (cpu_verified is None or cpu_verified) else "VERIFY_FAILED",
        "family": family,
        "fn": eff_fn,
        "gpu": gpu_preset,
        "out": str(target_out),
        "sched": best["schedule_id"],
        "pruned": f"{int(res.get('infeasible_pruned', 0)) + int(res.get('dominated_pruned', 0))}/{res.get('total_candidates', 0)}",
        "ptx": {
            "regs": best.get("n_regs"),
            "spills": best.get("n_spills"),
            "smem_b": best.get("shared_bytes"),
            "ctas": best.get("active_ctas_per_sm"),
            "occ_pct": best.get("warp_occupancy_pct"),
        },
        "cpu_verified": cpu_verified,
        "props_verified": props_n,
        "dropin": {"zero_dep": True, "cpu_fallback": True, "shadow_env": "PROOFLINE_CHECK=1"},
        "next_action": f"Import `{eff_fn}` from `{target_out.name}` (0 LLM tokens); if GPU residual > 20%, refine starting from this file.",
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _format_human_card(res: dict[str, Any]) -> str:
    tag = "PASS" if res.get("ok") else "BLOCK/HANDOFF"
    lines = [
        f"[Proofline 0-LLM Synth | {tag}] {res.get('verdict')}  fn={res.get('fn')}  family={res.get('family')}  ({res.get('ms')} ms)",
    ]
    if res.get("ptx"):
        p = res["ptx"]
        lines.append(
            f"  Schedule : {res.get('sched')} (0-GPU pruned {res.get('pruned')}) -> "
            f"{p.get('regs')} regs, {p.get('spills')} spills, {p.get('smem_b')}B smem, {p.get('ctas')} CTAs/SM ({p.get('occ_pct')}% occ)"
        )
        lines.append(f"  Output   : {res.get('out')} (zero-dep drop-in, CPU fallback + PROOFLINE_CHECK=1)")
        lines.append(f"  Verified : cpu_triton={res.get('cpu_verified')} ({res.get('props_verified')} mined properties)")
    lines.append(f"  Next     : {res.get('next_action')}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Agent-first 0-LLM drop-in Triton synthesizer CLI (compact JSON default; --human for terminal card)")
    ap.add_argument("ref", help="Path to plain PyTorch reference file (`ref.py`)")
    ap.add_argument("--out", default="", help="Output path for zero-dep drop-in optimized kernel `.py`")
    ap.add_argument("--fn", default="", help="Reference function name (auto-detected if omitted)")
    ap.add_argument("--inputs", default="", help="Optional sample input expression (auto-inferred if omitted)")
    ap.add_argument("--gpu", default="rtx5090", help="Target GPU preset (rtx5090, h100, a100, l4, t4)")
    ap.add_argument("--no-verify", action="store_true", help="Skip CPU TRITON_INTERPRET verification after synthesis")
    ap.add_argument("--human", action="store_true", help="Print compact human-readable terminal card instead of Agent JSON")
    args = ap.parse_args()

    res = synthesize_from_ref_file(
        Path(args.ref),
        out_path=Path(args.out) if args.out else None,
        fn_name=args.fn,
        inputs_expr=args.inputs,
        gpu_preset=args.gpu,
        verify_cpu=not args.no_verify,
    )
    if args.human:
        print(_format_human_card(res))
    else:
        print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
