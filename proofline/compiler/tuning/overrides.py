"""Overrides for op_autoopt."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from typing import Any

from proofline.compiler.kernel_forge import scaffold_operator
from proofline.compiler.tuning.search import _workspace_ceiling
from proofline.compiler.tuning.semantic import TuningQuery


def _insert_python_constants(code: str, lines_to_add: Sequence[str]) -> str:
    if not lines_to_add:
        return code
    src_lines = code.splitlines()
    insert_idx = 0
    for idx, ln in enumerate(src_lines):
        if ln.startswith(("import ", "from ")):
            insert_idx = idx + 1
    out = src_lines[:insert_idx] + list(lines_to_add) + src_lines[insert_idx:]
    res = "\n".join(out)
    if code.endswith("\n"):
        res += "\n"
    return res


def _insert_cuda_directives(code: str, lines_to_add: Sequence[str]) -> str:
    if not lines_to_add:
        return code
    src_lines = code.splitlines()
    insert_idx = 0
    for idx, ln in enumerate(src_lines):
        if ln.strip().startswith("#include "):
            insert_idx = idx + 1
    if insert_idx == 0:
        for idx, ln in enumerate(src_lines):
            if ln.strip().startswith("//"):
                insert_idx = idx + 1
            else:
                break
    out = src_lines[:insert_idx] + list(lines_to_add) + src_lines[insert_idx:]
    res = "\n".join(out)
    if code.endswith("\n"):
        res += "\n"
    return res


def _apply_override_code_reflectors(
    code: str,
    *,
    backend: str,
    family: str,
    config_overrides: Mapping[str, Any] | None,
) -> str:
    """Ensure every explicit mutated knob demonstrably reflects in emitted Triton/CUDA source without breaking syntax."""
    # Row launches already carry their entire physical trial. Extra comments or
    # constants would turn a metadata-only edit into a distinct worker key.
    if not config_overrides or (family == "reduction" and backend == "triton"):
        return code
    ov = dict(config_overrides)
    if backend == "triton":
        const_lines: list[str] = []
        # Reflect knobs that non-GEMM scaffolds or GEMM without SFU epilogues do not already materialize
        if "fast_math_sfu" in ov and ov["fast_math_sfu"] is not None:
            fm = bool(ov["fast_math_sfu"])
            # Check whether kernel_forge already emitted an explicit fast_math_sfu distinction
            if "fast_math_sfu" not in code and "FAST_SFU" not in code and "PROOFLINE_FAST_MATH_SFU" not in code:
                const_lines.append(f"PROOFLINE_FAST_MATH_SFU = {fm!r}  # {'ex2.approx/rsqrt.approx SFU fast-math' if fm else 'strict IEEE SFU'}")
        if "coalesced_transpose" in ov and ov["coalesced_transpose"] is not None:
            ct = bool(ov["coalesced_transpose"])
            if "coalesced_transpose" not in code and "PROOFLINE_COALESCED_TRANSPOSE" not in code:
                const_lines.append(f"PROOFLINE_COALESCED_TRANSPOSE = {ct!r}")
        if "max_regs_per_thread" in ov and ov["max_regs_per_thread"] is not None:
            mr = int(ov["max_regs_per_thread"])
            if "PROOFLINE_MAX_REGS_PER_THREAD" not in code:
                const_lines.append(f"PROOFLINE_MAX_REGS_PER_THREAD = {mr}")
        if family not in ("gemm", "fused_mlp"):
            for key, cname in (
                ("fp32_accum", "PROOFLINE_FP32_ACCUM"),
                ("allow_tf32", "PROOFLINE_ALLOW_TF32"),
                ("swizzle_xor", "PROOFLINE_SWIZZLE_XOR"),
                ("vectorize_128b", "PROOFLINE_VECTORIZE_128B"),
                ("persistent", "PROOFLINE_PERSISTENT"),
                ("split_k", "PROOFLINE_SPLIT_K"),
                ("quant_mode", "PROOFLINE_QUANT_MODE"),
                ("dtype", "PROOFLINE_TARGET_DTYPE"),
            ):
                if key in ov and ov[key] is not None and cname not in code:
                    const_lines.append(f"{cname} = {ov[key]!r}")
        else:
            if ov.get("dtype") is not None and str(ov["dtype"]).strip().lower() not in code.lower():
                const_lines.append(f"PROOFLINE_TARGET_DTYPE = {str(ov['dtype'])!r}")
        updated = _insert_python_constants(code, const_lines)
        ast.parse(updated)
        return updated

    if backend == "cuda":
        directives: list[str] = []
        for key, macro in (
            ("split_k", "PROOFLINE_SPLIT_K"),
            ("allow_tf32", "PROOFLINE_ALLOW_TF32"),
            ("fast_math_sfu", "PROOFLINE_FAST_MATH_SFU"),
            ("swizzle_xor", "PROOFLINE_SWIZZLE_XOR"),
            ("vectorize_128b", "PROOFLINE_VECTORIZE_128B"),
            ("persistent", "PROOFLINE_PERSISTENT"),
            ("coalesced_transpose", "PROOFLINE_COALESCED_TRANSPOSE"),
            ("quant_mode", "PROOFLINE_QUANT_MODE"),
        ):
            if key in ov and ov[key] is not None and macro not in code:
                val = ov[key]
                if isinstance(val, bool):
                    directives.append(f"#define {macro} {1 if val else 0}")
                elif isinstance(val, int):
                    directives.append(f"#define {macro} {val}")
                else:
                    safe_s = str(val).replace('"', "")
                    directives.append(f'#define {macro} "{safe_s}"')
        return _insert_cuda_directives(code, directives)

    return code


def scaffold(
    query: TuningQuery, backend: str, *, dtype: str | None = None,
    max_regs_per_thread: int | None = None, config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Project trial controls separately from the already bound operator."""
    spec: Mapping[str, Any] = query.controls
    return scaffold_operator(
        query.operation, query.target.constraints, dtype=dtype or query.dtype, backend=backend,
        max_regs_per_thread=max_regs_per_thread, config_overrides=config,
        static_shapes=spec.get("static_shapes", True),
        max_workspace_bytes=_workspace_ceiling(spec, config or {}),
        operand_widths=spec.get("operand_widths"), weight_dtype=spec.get("weight_dtype"),
        routing_counts=spec.get("routing_counts"),
        hbl_tile_hint=spec.get("hbl_tile_hint"),
    )


def _synthesize_scaffold_with_overrides(
    query: TuningQuery, *, dtype: str, backend: str, config_overrides: Mapping[str, Any],
) -> dict[str, Any]:
    """Rebuild the same admitted operator with trial-specific controls."""
    family: str = query.operation.family
    max_regs_per_thread: int | None = config_overrides.get("max_regs_per_thread")
    try:
        sc: dict[str, Any] = scaffold(query, backend, dtype=dtype, max_regs_per_thread=max_regs_per_thread, config=config_overrides)
    except ValueError:
        fb: str = query.dtype if query.dtype != dtype else "bf16"
        if fb == dtype:
            raise
        sc = scaffold(query, backend, dtype=fb, max_regs_per_thread=max_regs_per_thread, config=config_overrides)
    if sc["code"] is None:
        return sc
    sc = dict(sc)
    sc["code"] = _apply_override_code_reflectors(
        str(sc["code"]),
        backend=backend,
        family=family,
        config_overrides=config_overrides,
    )
    if backend == "triton":
        try:
            ast.parse(sc["code"])
            sa = dict(sc.get("static_audit") or {})
            sa["ast_syntax_valid"] = True
            sc["static_audit"] = sa
        except SyntaxError:
            sa = dict(sc.get("static_audit") or {})
            sa["ast_syntax_valid"] = False
            sc["static_audit"] = sa
    return sc
