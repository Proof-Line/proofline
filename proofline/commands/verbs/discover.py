"""Proofline discover command support."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from proofline.commands.options import (
    CommandParser,
    add_ir_input,
    add_physical_target,
    ir_input,
)
from proofline.commands.verbs.arguments import (
    _materialize_fx_cli_inputs,
    _parse_cli_object,
    _parse_kv_dims,
)
from proofline.config import effective_settings, settings
from proofline.discovery.semantic import _discover_monoid, discover_ir
from proofline.host.ir import SemanticInput, physical

if TYPE_CHECKING:
    from proofline.host.ir import BoundTarget


def _parse_args(argv: list[str]) -> argparse.Namespace:
    from proofline.discovery.alg_discover import (
        EGRAPH_PRESETS,
        ONLINE_MONOID_OPS,
        SEMIRING_KINDS,
    )
    from proofline.discovery.monoid_policy import POLICIES, MonoidPolicy
    from proofline.discovery.policies import parse_atomic_dims

    flags: MonoidPolicy = POLICIES["policy"]
    api: Mapping[str, Any] = settings("discovery_api")

    def add_verification(parser: CommandParser, *, can_fold: bool) -> None:
        if can_fold:
            parser.add_argument(
                "--eval-mode",
                action=argparse.BooleanOptionalAction,
                default=api["eval_mode"],
                help="Allow eval-time constant weight folding",
            )
            parser.add_argument(
                "--train-mode",
                dest="eval_mode",
                action="store_false",
                default=argparse.SUPPRESS,
                help="Disable eval-time constant weight folding",
            )
        parser.add_argument(
            "--verify",
            action=argparse.BooleanOptionalAction,
            default=api["verify_numeric"],
            help="Check numerical parity",
        )

    p: CommandParser = CommandParser(
        section="discover",
        prog="proofline discover",
        description=(
            "Theoretical algorithmic discovery & multi-level HBL I/O bounds: "
            "Tensor E-Graph equality saturation ('egraph'), generalized Einsum contraction + Shearer/HBL LP ('einsum'), "
            "semiring recurrence parallelization / online monoids ('semiring'), or live PyTorch FX lowering ('fx')."
        ),
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="action", required=True)

    protocol = sub.add_parser("protocol", help="Compare finite output laws and rollback invariants")
    protocol.add_argument("request", type=_parse_cli_object, help="JSON object, file or - for stdin")
    protocol.add_argument("--json", action="store_true")

    pm: CommandParser = sub.add_parser(
        "monoid", help="Discover an online reduction law and optionally emit Triton"
    )
    pm.add_argument("expr", nargs="?")
    pm.add_argument("--dims", required=False)
    pm.add_argument("--dtype", setting="dtype")
    pm.add_argument("--max-rel-error", type=float)
    pm.add_argument("--input-scale", type=float, setting="input_scale")
    pm.add_argument("--z3", action=argparse.BooleanOptionalAction, default=flags.verify_z3)
    pm.add_argument("--verify-cpu", action=argparse.BooleanOptionalAction, default=flags.verify_cpu)
    pm.add_argument("--emit-triton", action="store_true")
    pm.add_argument("--block-r", type=int, default=None)
    pm.add_argument("--block-out", type=int, default=None)
    pm.add_argument("--split-axis", action=argparse.BooleanOptionalAction, default=flags.split_axis)
    pm.add_argument(
        "--backward-remat", action=argparse.BooleanOptionalAction, default=flags.emit_backward_remat
    )
    pm.add_argument("--out")
    pm.add_argument("--json", action="store_true")

    pe: CommandParser = sub.add_parser(
        "egraph", help="Tensor E-Graph equality saturation + GPU cost + numerical stability gate"
    )
    pe.add_argument("preset", nargs="?", choices=EGRAPH_PRESETS, help="Algebraic workload preset")
    pe.add_argument("--dtype", setting="dtype")
    add_verification(pe, can_fold=True)
    pe.add_argument("--max-rel-err", type=float, setting="max_rel_err")
    pe.add_argument("--batch-tokens", type=int, setting="batch_tokens")
    pe.add_argument("--seq-len", type=int, setting="seq_len")
    pe.add_argument("--hidden", type=int, setting="hidden")
    pe.add_argument("--latent", type=int, setting="latent")
    pe.add_argument("--rank", type=int, setting="rank")
    pe.add_argument("--kernel-size", type=int, setting="kernel_size")
    pe.add_argument("--mean-to-std", type=float, setting="mean_to_std")
    pe.add_argument("--json", action="store_true")

    pi: CommandParser = sub.add_parser(
        "einsum",
        help="Optimal Einsum contraction tree + exact rational Shearer/HBL multi-level I/O bound",
    )
    pi.add_argument(
        "equation",
        nargs="?",
        help="Explicit einsum string, e.g. 'mk,kn->mn', 'ijk,jr,kr->ir', 'bqd,bkd,bkd->bqd'",
    )
    pi.add_argument(
        "--dims", required=False, help="Comma-separated index sizes, e.g. 'm=4096,n=4096,k=4096'"
    )
    pi.add_argument("--dtype", setting="dtype")
    pi.add_argument(
        "--atomic-dims",
        type=parse_atomic_dims,
        help="Comma-separated barrier-coupled atomic dims, e.g. 'd' for FlashAttention",
    )
    pi.add_argument(
        "--verify-z3",
        action=argparse.BooleanOptionalAction,
        default=api["verify_z3"],
        help="Independently cross-check HBL alpha via Z3",
    )
    pi.add_argument(
        "--frontier",
        action="store_true",
        help="Explore modeled cost versus live intermediate bytes for binary trees",
    )
    pi.add_argument(
        "--out", default=None, help="Optional path to emit runnable optimal Einsum + HBL Triton module"
    )
    pi.add_argument("--json", action="store_true")

    px: CommandParser = sub.add_parser(
        "expr", help="Saturate an arbitrary user tensor expression in DAG-aware TensorEGraph"
    )
    px.add_argument(
        "expression", nargs="?", help="Tensor expression, e.g. 'RMSNorm(X, g) @ W1 + RMSNorm(X, g) @ W2'"
    )
    px.add_argument(
        "--tensors", required=False, help="JSON object mapping symbol -> {'shape': [...], 'const': bool}"
    )
    px.add_argument("--dtype", setting="dtype")
    add_verification(px, can_fold=True)
    px.add_argument("--max-rel-err", type=float, setting="max_rel_err")
    px.add_argument("--json", action="store_true")

    ps: CommandParser = sub.add_parser(
        "semiring",
        help="Semiring associativity check, Blelloch scan vs Chunkwise SSD Dual, and online monoids",
    )
    ps.add_argument("kind", nargs="?", choices=SEMIRING_KINDS)
    ps.add_argument("--dtype", setting="dtype")
    ps.add_argument("--batch", type=int, setting="batch")
    ps.add_argument("--seq-len", type=int, setting="seq_len")
    ps.add_argument("--hidden", type=int, setting="semiring_hidden")
    ps.add_argument("--state-dim", type=int, setting="state_dim")
    ps.add_argument("--op-kind", setting="op_kind", choices=ONLINE_MONOID_OPS)
    ps.add_argument("--emit-scaffold", action=argparse.BooleanOptionalAction)
    ps.add_argument(
        "--out", default=None, help="Optional path to write generated Chunkwise SSD Triton scaffold"
    )
    ps.add_argument("--json", action="store_true")

    pf: CommandParser = sub.add_parser(
        "fx",
        help="Discover and lower algebraic rewrites on a real PyTorch nn.Module with FP32 parity witness",
    )
    pf.add_argument("target", help="Python model factory spec 'module:fn' or 'file.py:fn'")
    pf.add_argument(
        "--input", required=True, help="Input tensor shape(s), e.g. '2,16,128' or '1,4,256;1,512,32'"
    )
    pf.add_argument("--dtype", setting="dtype")
    add_verification(pf, can_fold=False)
    pf.add_argument("--json", action="store_true")

    pr: CommandParser = sub.add_parser(
        "recurrence-fx",
        help="Trace a PyTorch recurrent nn.Module and auto-classify linear semiring vs nonlinear blocker",
    )
    pr.add_argument("target", help="Python model factory spec 'module:fn' or 'file.py:fn'")
    pr.add_argument("--input", required=True, help="Input tensor shape(s)")
    pr.add_argument("--dtype", setting="dtype")
    pr.add_argument(
        "--emit-scaffold", action=argparse.BooleanOptionalAction, default=api["emit_scaffold"]
    )
    pr.add_argument("--json", action="store_true")

    for parser in (pe, px, pi, pm, ps, pf, pr):
        add_physical_target(parser, default=effective_settings("discover")["gpu"])
        if parser in (pf, pr):
            continue
        add_ir_input(parser, positional=False)
        parser.add_argument("--region", help="Linked site id, full name or unique operation")
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--prompt-len", type=int)
        parser.add_argument("--context-len", type=int)

    args: argparse.Namespace = p.parse_args(argv)
    if args.action in ("fx", "recurrence-fx", "protocol"):
        return args
    required: tuple[str, ...] = {
        "egraph": ("preset",),
        "einsum": ("equation", "dims"),
        "expr": ("expression", "tensors"),
        "monoid": ("expr", "dims"),
        "semiring": ("kind",),
    }[args.action]
    if args.ir is None:
        if any(getattr(args, key) is None for key in required):
            p.error(f"{args.action} requires {' and '.join(required)} or --ir")
        if any(
            getattr(args, key) is not None
            for key in ("region", "batch_size", "prompt_len", "context_len")
        ):
            p.error("Region and IR dimensions require --ir")
    elif any(getattr(args, key) is not None for key in required) or CommandParser.supplied(args) - {
        "dtype",
        "max_rel_err",
        "input_scale",
    }:
        p.error("The linked Semantic IR supplies the expression and dimensions")
    return args


def _cmd_discover(argv: list[str]) -> None:
    """Dispatch a protocol check, a linked region or a device-specific discovery query."""
    a: argparse.Namespace = _parse_args(argv)
    subject: SemanticInput | None = ir_input(a)
    if a.action == "protocol":
        from proofline.discovery.protocol import verify_request

        rep = verify_request(a.request)
    elif subject is not None:
        rep = _linked(a, subject)
    else:
        with physical(a.constraints or a.gpu) as target:
            if target.count != 1:
                raise ValueError("Multi-GPU spec is not supported by single-GPU discover")
            rep = _literal(a, target)
            if a.constraints is not None:
                rep.update(target.identity())
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return
    if subject is not None:
        print(f"Region: {rep['region']} (per invocation)")
        if "scope" in rep:
            print(rep["scope"])
        if rep.get("stability_scope") == "activation_arithmetic_only":
            print(
                f"Stability: {rep['arithmetic_dtype']} activation arithmetic only; weight quantization is separate."
            )
    if a.action == "monoid":
        from proofline.discovery.monoid_synth import format_monoid_report

        print(format_monoid_report(rep))
        if "triton_emit" in rep:
            from proofline.discovery.monoid_triton_emit import format_monoid_emit_report

            print(format_monoid_emit_report(rep["triton_emit"]))
    else:
        from proofline.discovery.alg_discover import format_discover_report

        print(format_discover_report(rep))


def _linked(a: argparse.Namespace, subject: SemanticInput) -> dict[str, Any]:
    from pathlib import Path

    options: dict[str, Any] = {
        name: getattr(a, name)
        for name in ("batch_size", "prompt_len", "context_len")
        if getattr(a, name) is not None
    }
    if a.action in ("egraph", "expr"):
        options.update(
            eval_mode=a.eval_mode, verify_numeric=a.verify, max_rel_error_budget=a.max_rel_err
        )
    elif a.action == "einsum":
        options.update(
            atomic_dims=a.atomic_dims,
            verify_z3=a.verify_z3,
            emit_code=bool(a.out),
            search_frontier=a.frontier,
        )
    elif a.action == "monoid":
        options.update(_monoid_options(a))
    elif a.out or a.emit_scaffold is True:
        raise ValueError("Online semiring analysis has no scan scaffold; use monoid --emit-triton")
    rep: dict[str, Any] = discover_ir(
        subject, a.constraints or a.gpu, action=a.action, region=a.region, dtype=a.dtype, **options
    )
    if a.action == "einsum" and a.out:
        Path(a.out).write_text(rep["code"], encoding="utf-8")
    return rep


def _monoid_options(a: argparse.Namespace) -> dict[str, Any]:
    return dict(
        max_rel_error=a.max_rel_error,
        input_scale=a.input_scale,
        verify_z3=a.z3,
        verify_cpu=a.verify_cpu,
        emit_triton=a.emit_triton,
        block_r=a.block_r,
        block_out=a.block_out,
        split_axis=a.split_axis,
        emit_backward_remat=a.backward_remat,
        out_path=a.out,
    )


def _literal(a: argparse.Namespace, device: BoundTarget) -> dict[str, Any]:
    from proofline.discovery.alg_discover import (
        analyze_semiring_and_recurrence,
        detect_recurrence_semiring_in_module,
        discover_egraph_from_expr,
        discover_egraph_rewrites,
        discover_fx_rewrites,
        solve_einsum_and_hbl_io,
    )

    if a.action == "monoid":
        return _discover_monoid(
            a.expr, _parse_kv_dims(str(a.dims), "dims"), device, dtype=a.dtype, **_monoid_options(a)
        )

    if a.action == "egraph":
        rep = discover_egraph_rewrites(
            a.preset,
            device,
            dtype=a.dtype,
            eval_mode=a.eval_mode,
            verify_numeric=a.verify,
            max_rel_error_budget=a.max_rel_err,
            batch_tokens=a.batch_tokens,
            seq_len=a.seq_len,
            hidden_dim=a.hidden,
            latent_dim=a.latent,
            rank=a.rank,
            kernel_size=a.kernel_size,
            mean_to_std_ratio=a.mean_to_std,
        )
    elif a.action == "einsum":
        dim_map: dict[str, int] = _parse_kv_dims(str(a.dims), "dims")
        rep = solve_einsum_and_hbl_io(
            a.equation,
            dim_map,
            device,
            dtype=a.dtype,
            atomic_dims=a.atomic_dims,
            verify_z3=a.verify_z3,
            emit_code=bool(a.out),
            search_frontier=a.frontier,
        )
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(rep["code"])
    elif a.action == "expr":
        tensors_obj: Any = json.loads(str(a.tensors))
        if not isinstance(tensors_obj, dict):
            raise ValueError("--tensors must decode to a JSON object")
        rep = discover_egraph_from_expr(
            a.expression,
            tensors_obj,
            device,
            dtype=a.dtype,
            eval_mode=a.eval_mode,
            verify_numeric=a.verify,
            max_rel_error_budget=a.max_rel_err,
        )
    elif a.action == "semiring":
        if a.out and a.emit_scaffold is False:
            raise ValueError("--out requires --emit-scaffold")
        rep = analyze_semiring_and_recurrence(
            a.kind,
            device,
            dtype=a.dtype,
            batch=a.batch,
            seq_len=a.seq_len,
            hidden_dim=a.hidden,
            state_dim=a.state_dim,
            op_kind=a.op_kind,
            emit_scaffold=True if a.out else a.emit_scaffold,
        )
        if a.out:
            if not rep.get("code"):
                raise ValueError("--out requires a feasible chunkwise SSD scaffold")
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(str(rep["code"]))
    else:
        from proofline.host.models import _instantiate_model

        _lbl, mod = _instantiate_model(a.target, meta_init=False)
        ex_in: Any = _materialize_fx_cli_inputs(str(a.input))
        if a.action == "recurrence-fx":
            rep = detect_recurrence_semiring_in_module(
                mod, ex_in, device, dtype=a.dtype, emit_scaffold=a.emit_scaffold
            )
        else:
            _, rep = discover_fx_rewrites(mod, ex_in, device, dtype=a.dtype, verify_numeric=a.verify)

    return rep
