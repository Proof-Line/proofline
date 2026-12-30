"""Module for fx_triton_codegen."""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from typing import Any

from proofline.compiler.lowering.expressions import _emit_cuda_graph_runner
from proofline.compiler.lowering.patterns import _format_py_literal
from proofline.compiler.lowering.types import _safe_ident
from proofline.hardware.constraints import ConstraintIR


def _emit_fx_expr_for_node(node: Any, var_map: Mapping[Any, str]) -> str:
    """Render a valid Python expression reproducing a single FX `unfused_fallback` node."""
    if hasattr(node, "render"):
        return node.render(var_map)
    import torch
    import torch.nn.functional as F

    def _fmt(obj: Any) -> str:
        if hasattr(obj, "all_input_nodes"):
            return var_map[obj]
        if isinstance(obj, torch.device):
            # repr(device) uses the bare name "device", not imported by the launcher.
            return f"torch.device({str(obj)!r})"
        if isinstance(obj, tuple):
            if len(obj) == 1:
                return f"({_fmt(obj[0])},)"
            return "(" + ", ".join(_fmt(x) for x in obj) + ")"
        if isinstance(obj, list):
            return "[" + ", ".join(_fmt(x) for x in obj) + "]"
        if isinstance(obj, dict):
            return "{" + ", ".join(f"{_format_py_literal(k)}: {_fmt(v)}" for k, v in obj.items()) + "}"
        return _format_py_literal(obj)

    def _fmt_call_args(args: Sequence[Any], kwargs: Mapping[str, Any]) -> str:
        parts = [_fmt(a) for a in args]
        parts.extend(f"{k}={_fmt(v)}" for k, v in kwargs.items())
        return ", ".join(parts)

    if node.op == "call_module":
        return f"_get_attr(model, {str(node.target)!r})({_fmt_call_args(node.args, node.kwargs)})"
    if node.op == "call_method":
        recv = _fmt(node.args[0])
        return f"{recv}.{node.target}({_fmt_call_args(node.args[1:], node.kwargs)})"
    if node.op == "call_function":
        tgt = node.target
        if tgt is operator.getitem and len(node.args) == 2:
            return f"{_fmt(node.args[0])}[{_fmt(node.args[1])}]"
        if tgt is getattr and len(node.args) == 2:
            return f"getattr({_fmt(node.args[0])}, {_fmt(node.args[1])})"
        op_bin = {
            operator.add: "+",
            operator.sub: "-",
            operator.mul: "*",
            operator.truediv: "/",
            operator.floordiv: "//",
            operator.matmul: "@",
            operator.pow: "**",
            operator.and_: "&",
            operator.or_: "|",
            operator.lt: "<",
            operator.le: "<=",
            operator.gt: ">",
            operator.ge: ">=",
            operator.eq: "==",
            operator.ne: "!=",
        }
        if tgt in op_bin and len(node.args) == 2:
            return f"({_fmt(node.args[0])} {op_bin[tgt]} {_fmt(node.args[1])})"
        if tgt is operator.neg and len(node.args) == 1:
            return f"(-{_fmt(node.args[0])})"
        fn_name = getattr(tgt, "__name__", None)
        fn_mod = getattr(tgt, "__module__", "") or ""
        if fn_name:
            if "nn.functional" in fn_mod or getattr(F, fn_name, None) is tgt:
                return f"F.{fn_name}({_fmt_call_args(node.args, node.kwargs)})"
            if getattr(torch, fn_name, None) is tgt:
                return f"torch.{fn_name}({_fmt_call_args(node.args, node.kwargs)})"
            if fn_mod == "builtins":
                return f"{fn_name}({_fmt_call_args(node.args, node.kwargs)})"
            if fn_mod:
                return f"getattr(__import__({fn_mod!r}, fromlist=[{fn_name!r}]), {fn_name!r})({_fmt_call_args(node.args, node.kwargs)})"
        return f"None  # unsupported callable {tgt!r}"
    return "None"


def _emit_combined_module(
    all_nodes: Sequence[Any],
    groups: Sequence[Mapping[str, Any]],
    emitted: Sequence[Mapping[str, Any]],
    cap: ConstraintIR,
    dtype: str,
    summary: Mapping[str, Any] | None,
) -> str:
    placeholders = [n for n in all_nodes if n.op == "placeholder"]
    get_attrs = [n for n in all_nodes if n.op == "get_attr"]
    out_fx = next((n for n in all_nodes if n.op == "output"), None)

    var_map: dict[Any, str] = {}
    arg_names: list[str] = []
    for ph in placeholders:
        vn = _safe_ident(ph.name, prefix="arg_")
        var_map[ph] = vn
        arg_names.append(vn)

    description: str = "Execute the linked tensor program." if summary is None else "Execute the full FX module through Proofline fused Triton kernels + preserved fallbacks."
    orchestrator_lines: list[str] = [
        f"def run_fused_module(model: torch.nn.Module | Mapping, {', '.join(arg_names)}):" if arg_names else "def run_fused_module(model: torch.nn.Module | Mapping):",
        f'    """{description}"""',
    ]
    for ga in get_attrs:
        vn = _safe_ident(ga.name, prefix="attr_")
        var_map[ga] = vn
        orchestrator_lines.append(f"    {vn} = _get_attr(model, {str(ga.target)!r})")

    kernel_sections: list[str] = []

    for g, em in zip(groups, emitted):
        pat = g["pattern"]
        if pat == "fused_gemm_epilogue":
            kernel_sections.append(em["kernel_and_launcher_code"])
            gi = g["gemm"]
            a_var = var_map[gi["a_node"]]
            if gi["b_kind"] == "module_weight":
                b_expr = f"_get_attr(model, {gi['b_target']!r})"
            else:
                b_expr = var_map[gi["b_node"]]
            call_args = [a_var, b_expr]
            if gi["bias_kind"] == "module_bias":
                call_args.append(f"_get_attr(model, {gi['bias_target']!r})")
            elif gi["bias_kind"] == "node":
                call_args.append(var_map[gi["bias_node"]])
            for en, _, _ in em["ext_tensors"]:
                call_args.append(var_map[en])
            out_v = _safe_ident(g["out_node"].name, prefix="v_")
            var_map[g["out_node"]] = out_v
            orchestrator_lines.append(
                f"    {out_v} = {em['launcher_name']}({', '.join(call_args)}, _defer=True)"
            )
            orchestrator_lines.append(f"    if {out_v} is None:")
            for operation in g["nodes"]:
                result: str = _safe_ident(operation.name, prefix="v_")
                fallback: str = _emit_fx_expr_for_node(operation, var_map)
                var_map[operation] = result
                orchestrator_lines.append(f"        {result} = {fallback}")

        elif pat == "fused_rowwise_reduction":
            kernel_sections.append(em["kernel_and_launcher_code"])
            r = g["reduction"]
            if em["has_res"]:
                call_args = [var_map[g["residual_lhs"]], var_map[g["residual_rhs"]]]
            else:
                call_args = [var_map[r["x_node"]]]
            if em["has_w"]:
                call_args.append(
                    f"_get_attr(model, {r['weight_target']!r})" if r["weight_kind"] == "module_attr" else var_map[r["weight_node"]]
                )
            if em["has_b"]:
                call_args.append(
                    f"_get_attr(model, {r['bias_target']!r})" if r["bias_kind"] == "module_attr" else var_map[r["bias_node"]]
                )
            for en, _, _ in em["ext_tensors"]:
                call_args.append(var_map[en])
            if r["red_kind"] != "softmax":
                call_args.append(f"eps={float(r['eps'])!r}")
            out_v = _safe_ident(g["out_node"].name, prefix="v_")
            var_map[g["out_node"]] = out_v
            if em["save_res"]:
                res_v = _safe_ident(g["residual_node"].name, prefix="v_")
                var_map[g["residual_node"]] = res_v
                orchestrator_lines.append(f"    {out_v}, {res_v} = {em['launcher_name']}({', '.join(call_args)})")
            else:
                orchestrator_lines.append(f"    {out_v} = {em['launcher_name']}({', '.join(call_args)})")

        elif pat == "fused_pointwise_dag":
            kernel_sections.append(em["kernel_and_launcher_code"])
            call_args = [var_map[inp] for inp, _ in em["ext_inputs"]]
            out_vars: list[str] = []
            for on in em["out_nodes"]:
                ov = _safe_ident(on.name, prefix="v_")
                var_map[on] = ov
                out_vars.append(ov)
            lhs = out_vars[0] if len(out_vars) == 1 else ", ".join(out_vars)
            orchestrator_lines.append(f"    {lhs} = {em['launcher_name']}({', '.join(call_args)})")

        else:
            node = g["node"]
            ov = _safe_ident(node.name, prefix="v_")
            var_map[node] = ov
            expr = _emit_fx_expr_for_node(node, var_map)
            orchestrator_lines.append(f"    {ov} = {expr}  # unfused_fallback")

    def _fmt_out(obj: Any) -> str:
        if hasattr(obj, "all_input_nodes"):
            return var_map[obj]
        if isinstance(obj, tuple):
            if len(obj) == 1:
                return f"({_fmt_out(obj[0])},)"
            return "(" + ", ".join(_fmt_out(x) for x in obj) + ")"
        if isinstance(obj, list):
            return "[" + ", ".join(_fmt_out(x) for x in obj) + "]"
        if isinstance(obj, dict):
            return "{" + ", ".join(f"{_format_py_literal(k)}: {_fmt_out(v)}" for k, v in obj.items()) + "}"
        return _format_py_literal(obj)

    if out_fx is not None and len(out_fx.args) > 0:
        orchestrator_lines.append(f"    return {_fmt_out(out_fx.args[0])}")
    else:
        orchestrator_lines.append("    return None")

    imports: str = (
        "from __future__ import annotations\n\n"
        "from collections.abc import Mapping\n"
        "import torch\n"
        "import torch.nn.functional as F\n"
        "def _get_attr(mod: torch.nn.Module | Mapping, target: str):\n"
        "    if isinstance(mod, Mapping):\n"
        "        return mod[target]\n"
        "    obj = mod\n"
        "    for atom in target.split('.'):\n"
        "        obj = getattr(obj, atom)\n"
        "    return obj\n\n"
    )
    body: str = "\n".join(orchestrator_lines) + "\n"
    if summary is None:
        return imports + body
    header = (
        f'"""Proofline FX->Triton Stitched Module | gpu={cap.profile.name} ({cap.arch}) | dtype={dtype} | '
        f'kernels={summary["unfused_kernels"]}->{summary["fused_kernels"]} ({summary["launch_reduction_x"]:.2f}x) | '
        f'HBM={summary["unfused_hbm_mb"]:.4f}->{summary["fused_hbm_mb"]:.4f} MB ({summary["hbm_reduction_x"]:.2f}x)."""\n'
        + imports
        + "import triton\nimport triton.language as tl\n\n"
        + _emit_cuda_graph_runner("FusedModuleGraphRunner")
        + "\n"
    )
    builder = (
        "\ndef build_cuda_graph_runner(model: torch.nn.Module, warmup: int = 3) -> FusedModuleGraphRunner:\n"
        "    return FusedModuleGraphRunner(lambda *xs: run_fused_module(model, *xs), warmup=warmup)\n"
    )
    return header + "\n".join(kernel_sections) + "\n" + body + builder
