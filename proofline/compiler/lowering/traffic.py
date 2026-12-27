"""Traffic for fx_triton_codegen."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline.compiler.lowering.partition import KernelProgram, _node_fx_inputs
from proofline.compiler.lowering.patterns import _node_tensor_meta
from proofline.compiler.lowering.precision import _elem_bytes_for_role
from proofline.compiler.lowering.types import _prod
from proofline.hardware.constraints import ConstraintIR


def _estimate_group_hbm_and_launches(
    group: Mapping[str, Any],
    prec: Mapping[str, Any],
    constraints: ConstraintIR,
    program: KernelProgram,
) -> tuple[float, float, int, int]:
    """Return `(unfused_bytes, fused_bytes, unfused_kernels, fused_kernels)` for one lowered group."""
    pat = group["pattern"]
    act_b = _elem_bytes_for_role(prec, "act", constraints)
    w_b = _elem_bytes_for_role(prec, "weight", constraints)
    out_b = _elem_bytes_for_role(prec, "out", constraints)
    fp8_out_b = float(constraints.profile.storage_bytes("fp8_block"))  # 1.03125 B/elem (1B FP8 + 4B/128 scale)

    def _node_numel(n: Any) -> int:
        sh, _ = _node_tensor_meta(n)
        return _prod(sh) if sh is not None else 0

    def width(consumer: Any, tensor: Any) -> float:
        return program.operand_width(consumer, tensor, w_b, act_b)

    seen_ext: set[Any]
    if pat == "fused_gemm_epilogue":
        g = group["gemm"]
        m, n, k = int(g["m"]), int(g["n"]), int(g["k"])
        a_bytes = float(m * k) * width(g["node"], g["a_node"])
        w_bytes = float(k * n) * width(g["node"], g["b_node"])
        bias_bytes = float(n) * width(g["node"], g["bias_node"]) if g["bias_kind"] is not None else 0.0
        y_bytes = float(m * n) * out_b
        ep_steps = group["epilogue"]
        fp8_ep = bool(prec["fuse_fp8_epilogue"])

        # Unfused: base GEMM + each epilogue op + (separate FP8 quant pass if enabled)
        unfused_b = a_bytes + w_bytes + bias_bytes + y_bytes
        unfused_k = 1
        seen_ext = set()
        ext_unique_b = 0.0
        for st in ep_steps:
            ext_b = float(_node_numel(st["ext_node"])) * width(st["node"], st["ext_node"]) if st["ext_node"] is not None else 0.0
            unfused_b += y_bytes + ext_b + y_bytes
            unfused_k += 1
            if st["ext_node"] is not None and st["ext_node"] not in seen_ext:
                seen_ext.add(st["ext_node"])
                ext_unique_b += ext_b
        if fp8_ep:
            # Separate unfused blockwise FP8 quant kernel reads full output & writes FP8 + 1x128 scales
            unfused_b += y_bytes + float(m * n) * fp8_out_b
            unfused_k += 1

        final_write_b = float(m * n) * fp8_out_b if fp8_ep else y_bytes
        fused_b = a_bytes + w_bytes + bias_bytes + ext_unique_b + final_write_b
        return unfused_b, min(unfused_b, fused_b), unfused_k, 1

    if pat == "fused_rowwise_reduction":
        r = group["reduction"]
        rows, hidden = int(r["rows"]), int(r["hidden_dim"])
        row_elems = float(rows * hidden)
        x_bytes = row_elems * out_b
        w_bytes = float(hidden) * width(r["out_node"], r["weight_node"]) if r["weight_kind"] is not None else 0.0
        b_bytes = float(hidden) * width(r["out_node"], r["bias_node"]) if r["bias_kind"] is not None else 0.0
        has_res = group["residual_node"] is not None
        save_res = bool(group["save_residual"])
        ep_steps = group["epilogue"]

        # Unfused cost of every FX op inside the group
        unfused_b = 0.0
        unfused_k = 0
        if has_res:
            # Residual add: read x + read res + write h
            unfused_b += 3.0 * x_bytes
            unfused_k += 1
        if r["decomposed"]:
            # Decomposed RMSNorm executes each core FX op separately (pow/mul, mean, add, rsqrt, mul, optional mul w)
            for cn in r["core_nodes"]:
                in_b = sum(float(_node_numel(inp)) * width(cn, inp) for inp in _node_fx_inputs(cn))
                o_b = float(_node_numel(cn)) * out_b
                unfused_b += in_b + o_b
                unfused_k += 1
        else:
            unfused_b += x_bytes + w_bytes + b_bytes + x_bytes
            unfused_k += 1

        seen_ext = set()
        ext_unique_b = 0.0
        for st in ep_steps:
            eb = float(_node_numel(st["ext_node"])) * width(st["node"], st["ext_node"]) if st["ext_node"] is not None else 0.0
            unfused_b += x_bytes + eb + x_bytes
            unfused_k += 1
            if st["ext_node"] is not None and st["ext_node"] not in seen_ext:
                seen_ext.add(st["ext_node"])
                ext_unique_b += eb

        # Fused: read x (+ res if fused) + w + b + unique epilogue inputs ONCE; write y (+ res_out if needed externally) ONCE
        fused_b = (2.0 * x_bytes if has_res else x_bytes) + w_bytes + b_bytes + ext_unique_b + (2.0 * x_bytes if save_res else x_bytes)
        return unfused_b, min(unfused_b, fused_b), unfused_k, 1

    if pat == "fused_pointwise_dag":
        unfused_b = 0.0
        for n in group["nodes"]:
            in_b = sum(float(_node_numel(inp)) * width(n, inp) for inp in _node_fx_inputs(n))
            o_b = float(_node_numel(n)) * out_b
            unfused_b += in_b + o_b
        external: dict[Any, Any] = {
            inp: n for n in group["nodes"] for inp in _node_fx_inputs(n) if inp not in group["node_set"]
        }
        fused_in_b = sum(float(_node_numel(inp)) * width(consumer, inp) for inp, consumer in external.items())
        fused_out_b = sum(float(_node_numel(on)) * out_b for on in group["out_nodes"])
        fused_b = fused_in_b + fused_out_b
        return unfused_b, min(unfused_b, fused_b), len(group["nodes"]), 1

    # unfused_fallback
    if group.get("is_view"):
        return 0.0, 0.0, 0, 0
    node = group["node"]
    in_b = sum(float(_node_numel(inp)) * width(node, inp) for inp in _node_fx_inputs(node))
    o_b = float(_node_numel(node)) * out_b
    tot = in_b + o_b
    return tot, tot, 1, 1
