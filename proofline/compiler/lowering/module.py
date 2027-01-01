"""Stitch ordered launcher calls and original framework expressions."""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from typing import Any

from proofline.compiler.lowering.expressions import _emit_cuda_graph_runner
from proofline.compiler.lowering.launcher import guard_source
from proofline.compiler.lowering.patterns import _format_py_literal
from proofline.compiler.lowering.types import _safe_ident
from proofline.hardware.constraints import ConstraintIR


def _value(obj: Any, names: Mapping[Any, str]) -> str:
    """Render graph references and literals in an argument or the returned tree."""
    if hasattr(obj, "all_input_nodes"):
        return names[obj]
    if isinstance(obj, tuple):
        elements = ", ".join(_value(x, names) for x in obj)
        return f"({elements},)" if len(obj) == 1 else f"({elements})"
    if isinstance(obj, list):
        return "[" + ", ".join(_value(x, names) for x in obj) + "]"
    if isinstance(obj, dict):
        pairs = (f"{_format_py_literal(k)}: {_value(v, names)}" for k, v in obj.items())
        return "{" + ", ".join(pairs) + "}"
    return _format_py_literal(obj)


def _emit_fx_expr_for_node(node: Any, var_map: Mapping[Any, str]) -> str:
    """Render a valid Python expression reproducing a single FX `unfused_fallback` node."""
    if hasattr(node, "render"):
        return node.render(var_map)
    import torch
    import torch.nn.functional as F

    def _fmt(obj: Any) -> str:
        return _value(obj, var_map)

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


def _live_helpers() -> str:
    from proofline.compiler.portable import portable_helpers
    from proofline.experiments.measurement.inspection import _NN_INTERNAL_DICT_KEYS

    dispatch = portable_helpers("proofline.compiler.specialization", "_dispatch.py")
    helpers = portable_helpers(__package__, "_live.py")
    return "\n\n\n".join((
        "import hashlib\nfrom collections import OrderedDict\nfrom typing import Any as _pl_Any",
        f"_NN_INTERNAL_DICT_KEYS = frozenset({tuple(sorted(_NN_INTERNAL_DICT_KEYS))!r})",
        dispatch["_pl_plain"],
        helpers["_pl_literal"],
        helpers["_pl_module_signature"],
    )) + "\n\n\n"


def _emit_combined_module(
    all_nodes: Sequence[Any],
    groups: Sequence[Mapping[str, Any]],
    emitted: Sequence[Mapping[str, Any]],
    cap: ConstraintIR,
    dtype: str,
    summary: Mapping[str, Any] | None,
    *,
    module_signature: str | None = None,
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

    parameters = ["model: torch.nn.Module | Mapping", *arg_names]
    description = "Execute the linked tensor program."
    if summary is not None:
        parameters.append("*, _routes=None")
        description = "Execute the stitched program and optionally record each group route."
    orchestrator_lines = [
        f"def run_fused_module({', '.join(parameters)}):",
        f'    """{description}"""',
    ]
    if module_signature is not None:
        # A mapping explicitly requests graph replay. Only the live-module
        # form has the original Python program to delegate to on a miss.
        orchestrator_lines.extend([
            "    if not isinstance(model, Mapping) and (",
            "        _pl_execution_mode()",
            f"        or _pl_module_signature(model) != {module_signature!r}",
            "    ):",
            "        if _routes is not None:",
            "            _routes['module'] = 'eager'",
            f"        return model({', '.join(arg_names)})",
        ])
    for ga in get_attrs:
        vn = _safe_ident(ga.name, prefix="attr_")
        var_map[ga] = vn
        orchestrator_lines.append(f"    {vn} = _get_attr(model, {str(ga.target)!r})")

    kernel_sections: list[str] = []

    for group, kernel in zip(groups, emitted, strict=True):
        pattern = group["pattern"]
        if pattern == "unfused_fallback":
            node = group["node"]
            result = _safe_ident(node.name)
            expr = _emit_fx_expr_for_node(node, var_map)
            var_map[node] = result
            orchestrator_lines.append(f"    {result} = {expr}  # unfused_fallback")
            if summary is not None:
                orchestrator_lines.extend([
                    "    if _routes is not None:",
                    f"        _routes[{kernel['kernel_id']!r}] = 'reference'",
                ])
            continue

        kernel_sections.append(kernel["kernel_and_launcher_code"])
        arguments = [port.argument(var_map) for port in kernel["ports"]]
        arguments.append("_defer=True")
        call = f"{kernel['launcher_name']}({', '.join(arguments)})"
        orchestrator_lines.append(f"    _result = {call}")
        orchestrator_lines.append("    if _result is None:")
        for node in group["nodes"]:
            expr = _emit_fx_expr_for_node(node, var_map)
            var_map[node] = _safe_ident(node.name)
            orchestrator_lines.append(f"        {var_map[node]} = {expr}")
        lhs = ", ".join(var_map[node] for node in kernel["outputs"])
        orchestrator_lines.append("    else:")
        orchestrator_lines.append(f"        {lhs} = _result")
        orchestrator_lines.extend([
            "    if _routes is not None:",
            f"        _routes[{kernel['kernel_id']!r}] = 'reference' if _result is None else 'triton'",
        ])

    if out_fx is not None and len(out_fx.args) > 0:
        orchestrator_lines.append(f"    return {_value(out_fx.args[0], var_map)}")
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
        + guard_source()
        + (_live_helpers() if module_signature is not None else "")
        + _emit_cuda_graph_runner("FusedModuleGraphRunner")
        + "\n"
    )
    builder = (
        "\ndef build_cuda_graph_runner(model: torch.nn.Module, warmup: int = 3) -> FusedModuleGraphRunner:\n"
        "    return FusedModuleGraphRunner(lambda *xs: run_fused_module(model, *xs), warmup=warmup)\n"
    )
    return header + "\n".join(kernel_sections) + "\n" + body + builder
