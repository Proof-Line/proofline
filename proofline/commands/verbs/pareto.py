"""Proofline pareto command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import Any

from proofline.commands.options import (
    CommandParser,
    add_ir_input,
    add_physical_target,
    ir_input,
)
from proofline.commands.verbs.arguments import (
    _materialize_fx_cli_inputs,
    _parse_cli_float_bounds,
    _parse_cli_ge1_float,
    _parse_cli_nonempty_str,
    _parse_cli_pos_float,
    _parse_cli_pos_int,
    _parse_cli_seed_arg,
)
from proofline.config import effective_settings

# User-visible option, domain field, help. The solver owns shape defaults.
DIMENSIONS: tuple[tuple[str, str, str], ...] = (
    ("--m", "m", "GEMM/MLP rows M"),
    ("--n", "n", "GEMM/MLP output cols N"),
    ("--k", "k", "GEMM/MLP reduction dim K"),
    ("--batch", "batch", "Batch size"),
    ("--heads", "num_q_heads", "Attention query heads"),
    ("--kv-heads", "num_kv_heads", "Attention KV heads"),
    ("--q-len", "q_len", "Attention query length"),
    ("--kv-len", "kv_len", "Attention KV length"),
    ("--head-dim", "head_dim", "Attention head dim"),
    ("--rows", "num_rows", "Reduction/norm/softmax rows"),
    ("--hidden", "hidden_dim", "Reduction/norm/softmax/MoE hidden dim"),
    ("--c-in", "c_in", "Conv2d input channels"),
    ("--c-out", "c_out", "Conv2d output channels"),
    ("--h", "h", "Conv2d height"),
    ("--w", "w", "Conv2d width"),
    ("--kernel-size", "kernel_size", "Conv2d kernel size"),
    ("--groups", "groups", "Conv2d groups"),
    ("--experts", "num_experts", "MoE total experts"),
    ("--tokens", "total_tokens", "MoE total tokens"),
    ("--top-k-experts", "top_k_experts", "MoE active top-k experts"),
    ("--ffn", "ffn_dim", "MoE FFN hidden dim"),
)



def _parse_args(argv: list[str]) -> argparse.Namespace:
    from proofline.discovery.accuracy_pareto import PARETO_OP_FAMILIES

    p: CommandParser = CommandParser(
        section="pareto",
        prog="proofline pareto",
        description=(
            "Zero-GPU Error-Bounded Precision & Approximation Pareto optimizer: "
            "single-operator Pareto frontier with overflow/conditioning cliff gating ('op') "
            "or whole-model per-layer mixed-precision MCKP ('module')."
        ),
        allow_abbrev=False,
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="pareto_action", required=True)

    p_op: CommandParser = sub.add_parser(
        "op", help="Compute Error-Speedup Pareto frontier for a single operator family", allow_abbrev=False
    )
    p_op.add_argument("family", nargs="?", choices=PARETO_OP_FAMILIES, help="Operator family")
    add_ir_input(p_op, positional=False)
    p_op.add_argument("--region", help="Linked operation id, full name, or unique operator")
    for flag, parameter, hint in DIMENSIONS:
        p_op.add_argument(flag, dest=parameter, type=_parse_cli_pos_int, help=hint)
    p_op.add_argument("--causal-alignment", choices=("top_left", "bottom_right"))
    p_op.add_argument("--window-size", type=_parse_cli_pos_int, help="Visible causal keys per query")
    p_op.add_argument("--causal", action=argparse.BooleanOptionalAction, help="Apply a causal attention mask")
    p_op.add_argument(
        "--use-cuda-graph", action=argparse.BooleanOptionalAction, help="Model CUDA Graph launch costs"
    )
    p_op.add_argument(
        "--input-bound", type=_parse_cli_pos_float, setting="input_bound", help="Peak input magnitude bound"
    )
    p_op.add_argument(
        "--outlier-ratio",
        type=_parse_cli_ge1_float,
        setting="outlier_ratio",
        help="Peak-to-RMS activation outlier ratio",
    )
    p_op.add_argument(
        "--condition-number",
        type=_parse_cli_ge1_float,
        setting="condition_number",
        help="Operator condition number",
    )
    p_op.add_argument(
        "--max-rel-error", type=_parse_cli_pos_float, default=None, help="Target relative error budget"
    )
    p_op.add_argument(
        "--min-sqnr-db",
        type=lambda v: _parse_cli_float_bounds(v, min_val=-20.0, max_val=240.0),
        default=None,
        help="Target minimum SQNR in dB",
    )
    p_op.add_argument(
        "--error-mode", choices=("typical_rms", "worst_case", "empirical_rms"), setting="error_mode"
    )
    p_op.add_argument(
        "--verify-cpu",
        action=argparse.BooleanOptionalAction,
        help="Run CPU reference fake-quantization simulation",
    )
    p_op.add_argument(
        "--sparsity-calibrated",
        action=argparse.BooleanOptionalAction,
        help="Assume 2:4 sparse weights are calibrated",
    )
    p_op.add_argument("--sparse", action=argparse.BooleanOptionalAction, help="Include 2:4 sparsity recipes")
    p_op.add_argument(
        "--low-rank", action=argparse.BooleanOptionalAction, help="Include low-rank SVD recipes"
    )
    p_op.add_argument(
        "--winograd", action=argparse.BooleanOptionalAction, help="Include Winograd Conv2d recipes"
    )
    p_op.add_argument("--seed", type=_parse_cli_seed_arg, setting="seed")
    p_op.add_argument("--json", action="store_true")

    p_mod: CommandParser = sub.add_parser(
        "module",
        help="Solve whole-model per-layer mixed-precision MCKP on a PyTorch nn.Module or saved program",
        allow_abbrev=False,
    )
    p_mod.add_argument("target", help="Python model factory or saved Semantic IR with --from ir")
    add_ir_input(p_mod, input_flag=None)
    p_mod.add_argument(
        "--input", action="append", type=_parse_cli_nonempty_str,
        help="Live model shapes, e.g. '4,128;4,128', or repeatable semantic input bindings",
    )
    p_mod.add_argument("--input-bound", type=_parse_cli_pos_float, help="IR peak input magnitude")
    p_mod.add_argument("--outlier-ratio", type=_parse_cli_ge1_float, help="IR peak-to-RMS ratio")
    p_mod.add_argument("--condition-number", type=_parse_cli_ge1_float, help="IR condition number")
    for parser in (p_op, p_mod):
        add_physical_target(parser, default=effective_settings("pareto")["gpu"])
        parser.add_argument("--batch-size", type=_parse_cli_pos_int, help="IR batch size")
        parser.add_argument("--prompt-len", type=_parse_cli_pos_int, help="IR prompt length")
        parser.add_argument("--context-len", type=_parse_cli_pos_int, help="IR context length")
    p_mod.add_argument(
        "--max-rel-error", type=_parse_cli_pos_float, default=None, help="Target relative error budget"
    )
    p_mod.add_argument(
        "--min-sqnr-db",
        type=lambda v: _parse_cli_float_bounds(v, min_val=-20.0, max_val=240.0),
        default=None,
        help="Target minimum SQNR in dB",
    )
    p_mod.add_argument(
        "--verify-cpu",
        action=argparse.BooleanOptionalAction,
        help="Run end-to-end CPU mixed-precision verification",
    )
    p_mod.add_argument(
        "--auto-tighten", action=argparse.BooleanOptionalAction, help="Tighten layers on coupling overshoot"
    )
    p_mod.add_argument(
        "--cast-cost",
        action=argparse.BooleanOptionalAction,
        help="Include inter-layer cast boundary traffic cost",
    )
    p_mod.add_argument("--seed", type=_parse_cli_seed_arg, setting="seed")
    p_mod.add_argument("--json", action="store_true")

    return p.parse_args(argv)


def _cmd_pareto(argv: list[str]) -> None:
    """Error-bounded precision & approximation Pareto optimizer (`proofline pareto <op|module>`)."""
    a: argparse.Namespace = _parse_args(argv)
    from proofline.discovery.accuracy_pareto import (
        analyze_operator_pareto,
        format_pareto_report,
        solve_mixed_precision_pareto,
    )
    from proofline.discovery.precision_ir import pareto_ir
    from proofline.discovery.target import study_target

    op: bool = a.pareto_action == "op"
    subject = ir_input(a) if op else ir_input(a, a.target, inputs=a.input)
    target = a.constraints or a.gpu
    axes: dict[str, Any] = {
        key: getattr(a, key) for key in ("batch_size", "prompt_len", "context_len")
        if getattr(a, key) is not None
    }
    if subject is None and (axes or getattr(a, "region", None) is not None):
        raise ValueError("Region and IR dimensions require --ir or --from ir")
    options: dict[str, Any] = dict(max_rel_error=a.max_rel_error, min_sqnr_db=a.min_sqnr_db, seed=a.seed)
    for key in ("input_bound", "outlier_ratio", "condition_number"):
        if getattr(a, key) is not None:
            if not op and subject is None:
                raise ValueError(f"{key} is measured for live modules; supply --from ir to set it")
            options[key] = getattr(a, key)
    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        if op:
            options.update({name: dim for _, name, _ in DIMENSIONS if (dim := getattr(a, name)) is not None})
            for name in ("causal", "causal_alignment", "window_size", "use_cuda_graph"):
                if getattr(a, name) is not None:
                    options[name] = getattr(a, name)
            options.update(
                error_mode=a.error_mode, verify_cpu=a.verify_cpu, sparsity_calibrated=a.sparsity_calibrated,
                include_sparse=a.sparse, include_low_rank=a.low_rank, include_winograd=a.winograd,
            )
            if subject is not None:
                rep: dict[str, Any] = pareto_ir(
                    subject, target, action="operator", op_family=a.family, region=a.region, **axes, **options
                )
            elif a.family:
                rep = analyze_operator_pareto(a.family, target, **options)
            else:
                raise ValueError("pareto op requires an operator family or --ir")
        else:
            options.update(
                verify_end_to_end_cpu=a.verify_cpu, auto_tighten=a.auto_tighten, include_cast_boundary_cost=a.cast_cost,
            )
            with study_target(target,"pareto") as device:
                model: Any = subject
                sample: Any = None
                if subject is None:
                    from proofline.host.models import _instantiate_model

                    if not a.input or len(a.input) != 1:
                        raise ValueError("A live module requires one --input with semicolon-separated shapes")
                    _, model = _instantiate_model(a.target, meta_init=False)
                    sample = _materialize_fx_cli_inputs(a.input[0])
                rep = solve_mixed_precision_pareto(model, sample, device, **axes, **options)

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_pareto_report(rep))
