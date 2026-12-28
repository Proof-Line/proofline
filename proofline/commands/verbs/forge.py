"""Proofline forge command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from typing import TYPE_CHECKING, Any

from proofline.commands.kernel_inputs import (
    add_kernel_input,
    cli_kernel_options,
    cli_subject,
    routing_counts,
)
from proofline.commands.options import CommandParser, add_physical_target
from proofline.commands.verbs.arguments import (
    _materialize_fx_cli_inputs,
    _parse_cli_float_bounds,
    _parse_cli_ge1_float,
    _parse_cli_int_bounds,
    _parse_cli_nonempty_raw_str,
    _parse_cli_nonempty_str,
    _parse_cli_nonneg_float,
    _parse_cli_pos_float,
    _parse_cli_pos_int,
    _parse_cli_regs_int,
)
from proofline.commands.verbs.schedule import (
    add_workspace_budget,
    print_workspace_budget,
)
from proofline.config import effective_settings, use_config
from proofline.host.analysis import _parse_single_gpu_spec
from proofline.host.kernels import forge_ir

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="forge",
        prog="proofline forge",
        description="Launch-aware executable kernel synthesizer & closed-loop refinement engine (Triton / CUDA + launch optimization).",
        allow_abbrev=False,
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="forge_action", required=True)

    p_l: CommandParser = sub.add_parser(
        "launch",
        help="Compare 6 launch/dispatch regimes (eager Triton, C++ AOT, CUDA Graph, PDL, grouped, megakernel)",
        allow_abbrev=False,
    )
    p_l.add_argument(
        "--exec-us", type=_parse_cli_nonneg_float, help="Per-kernel execution floor in microseconds"
    )
    add_physical_target(p_l, default=effective_settings("forge")["gpu"])
    p_l.add_argument("--kernels", type=_parse_cli_pos_int, setting="kernels", help="Number of kernels in chain/batch")
    p_l.add_argument("--dynamic-shapes", action="store_true")
    p_l.add_argument("--host-sync", action="store_true")
    p_l.add_argument(
        "--grouped", action="store_true", help="Homogeneous batch launches eligible for grouped single-launch"
    )
    p_l.add_argument("--megakernel", action="store_true", help="Eligible for persistent megakernel fusion")
    p_l.add_argument("--smem-kb", type=_parse_cli_nonneg_float, default=None)
    p_l.add_argument("--regs", type=lambda v: _parse_cli_int_bounds(v, min_val=1, max_val=512), default=None)
    p_l.add_argument("--json", action="store_true")

    p_s: CommandParser = sub.add_parser(
        "scaffold",
        help="Synthesize AST-verified Triton/CUDA kernel scaffold with solved tiles + launch wrapper",
        allow_abbrev=False,
    )
    p_s.add_argument("family", choices=("gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel"))
    add_physical_target(p_s, default=effective_settings("forge")["gpu"])
    p_s.add_argument("--dtype", setting="dtype")
    p_s.add_argument("--backend", choices=("triton", "cuda"), setting="backend")
    p_s.add_argument("--no-launch-wrapper", action="store_true")
    p_s.add_argument("--dynamic-shapes", action="store_true")
    p_s.add_argument("--max-regs", type=_parse_cli_regs_int, help="Register limit per thread for search and emission")
    add_workspace_budget(p_s)
    p_s.add_argument("--m", type=_parse_cli_pos_int, setting="m")
    p_s.add_argument("--n", type=_parse_cli_pos_int, setting="n")
    p_s.add_argument("--k", type=_parse_cli_pos_int, setting="k")
    p_s.add_argument("--batch", type=_parse_cli_pos_int, setting="batch")
    p_s.add_argument("--heads", type=_parse_cli_pos_int, setting="heads")
    p_s.add_argument("--kv-heads", type=_parse_cli_pos_int, setting="kv_heads")
    p_s.add_argument("--q-len", type=_parse_cli_pos_int, setting="q_len")
    p_s.add_argument("--kv-len", type=_parse_cli_pos_int, setting="kv_len")
    p_s.add_argument("--head-dim", type=_parse_cli_pos_int, setting="head_dim")
    p_s.add_argument("--causal", action=argparse.BooleanOptionalAction)
    p_s.add_argument("--causal-alignment", choices=("top_left", "bottom_right"))
    p_s.add_argument("--gated-mlp", action=argparse.BooleanOptionalAction)
    p_s.add_argument("--routing-counts", help="Comma-separated per-expert token counts")
    p_s.add_argument(
        "--op-kind",
        choices=("rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope"),
        setting="op_kind",
    )
    p_s.add_argument("--rows", type=_parse_cli_pos_int, setting="rows")
    p_s.add_argument("--hidden", type=_parse_cli_pos_int, setting="hidden")
    p_s.add_argument("--steps", type=lambda v: _parse_cli_int_bounds(v, min_val=2, max_val=256), setting="steps")
    p_s.add_argument("--experts", type=_parse_cli_pos_int, setting="experts")
    p_s.add_argument("--tokens", type=_parse_cli_pos_int, setting="tokens")
    p_s.add_argument("--top-k-experts", type=_parse_cli_pos_int, setting="top_k_experts")
    p_s.add_argument("--ffn", type=_parse_cli_pos_int, setting="ffn")
    p_s.add_argument("--skew", type=_parse_cli_ge1_float, setting="skew")
    p_s.add_argument(
        "--out",
        type=_parse_cli_nonempty_str,
        default=None,
        help="Write generated kernel code when a schedule fits the target",
    )
    p_s.add_argument("--json", action="store_true")

    p_i: CommandParser = sub.add_parser(
        "iterate",
        help="Closed-loop mutation step from PTX/ptxas/SASS/NCU/parity/bench + launch overhead",
        allow_abbrev=False,
    )
    p_i.add_argument("--floor-us", type=_parse_cli_pos_float)
    add_physical_target(p_i, default=effective_settings("forge")["gpu"])
    p_i.add_argument("--measured-us", type=_parse_cli_pos_float, default=None)
    p_i.add_argument(
        "--launch-mode",
        choices=(
            "eager_triton_python",
            "eager_cpp_aot_launcher",
            "cuda_graph_capture",
            "pdl_cuda_graph_chain",
            "grouped_single_launch",
            "persistent_megakernel",
        ),
        setting="launch_mode",
    )
    p_i.add_argument("--kernels", type=_parse_cli_pos_int, setting="kernels")
    p_i.add_argument("--dynamic-shapes", action="store_true")
    p_i.add_argument("--grouped", action="store_true")
    p_i.add_argument("--megakernel", action="store_true")
    p_i.add_argument(
        "--target-eff", type=lambda v: _parse_cli_float_bounds(v, min_val=0.1, max_val=1.0), setting="target_eff"
    )
    p_i.add_argument("--ptx", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--ptxas-log", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--ncu-csv", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--sass", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--error-json", type=_parse_cli_nonempty_str, default=None)
    p_i.add_argument("--schedule-hint", type=_parse_cli_nonempty_str, help="Schedule summary JSON file")
    p_i.add_argument("--bench-json", type=_parse_cli_nonempty_str, default=None)
    p_i.add_argument("--json", action="store_true")

    p_fx: CommandParser = sub.add_parser(
        "fx-codegen",
        help="Lower a PyTorch FX module into fused runnable Triton kernels with CPU parity",
        allow_abbrev=False,
    )
    p_fx.add_argument("target", help="Model factory (module:fn or file.py:Class) or saved Semantic IR (--from ir)")
    add_kernel_input(p_fx, whole=True)
    for parser in (p_l, p_i, p_s):
        add_kernel_input(parser)
    for parser in (p_l, p_i):
        parser.add_argument("--dtype", type=_parse_cli_nonempty_str, help="Storage and compute format for the semantic chain")
    add_physical_target(p_fx, default=effective_settings("forge")["fx_gpu"])
    p_fx.add_argument("--dtype", setting="dtype")
    p_fx.add_argument(
        "--max-rel-error",
        type=_parse_cli_pos_float,
        default=None,
        help="Optional relative error budget for automatic mixed-precision planning",
    )
    p_fx.add_argument(
        "--fuse-fp8-epilogue", action="store_true", help="Fuse blockwise FP8 quantization epilogue into GEMM kernels"
    )
    p_fx.add_argument("--no-verify-cpu", action="store_true", help="Skip CPU FP32 semantic parity verification")
    p_fx.add_argument(
        "--out", type=_parse_cli_nonempty_str, default=None, help="Write combined runnable Triton module to file"
    )
    p_fx.add_argument("--json", action="store_true")

    from proofline.scheduling.microkernel import MICROKERNEL_FAMILIES

    p_mk: CommandParser = sub.add_parser(
        "microkernel",
        help="Derive cross-vendor/cross-gen fragment contract, multi-stage pipeline, and 0-SFU Estrin offload (supports --ir + --constraints)",
        allow_abbrev=False,
    )
    p_mk.add_argument("family", nargs="?", choices=MICROKERNEL_FAMILIES)
    add_physical_target(p_mk, default=effective_settings("forge")["gpu"])
    add_kernel_input(p_mk)
    p_mk.add_argument(
        "--compare-gpus",
        type=_parse_cli_nonempty_str,
        default=None,
        help="Comma-separated GPU/accelerator targets for side-by-side matrix (e.g. a100,rtx5090_measured,h100,mi300x,mi355x)",
    )
    p_mk.add_argument("--dtype", setting="dtype")
    p_mk.add_argument("--batch", type=_parse_cli_pos_int, default=4)
    p_mk.add_argument("--heads", type=_parse_cli_pos_int, default=12)
    p_mk.add_argument("--q-len", type=_parse_cli_pos_int, default=2048)
    p_mk.add_argument("--kv-len", type=_parse_cli_pos_int, default=None)
    p_mk.add_argument("--head-dim", type=_parse_cli_pos_int, default=64)
    p_mk.add_argument("--causal", action=argparse.BooleanOptionalAction, default=True)
    p_mk.add_argument(
        "--causal-alignment",
        choices=("top_left", "bottom_right"),
        default=None,
        help="Causal mask corner alignment for rectangular Q != KV attention",
    )
    p_mk.add_argument(
        "--phase",
        choices=("training", "inference"),
        default=None,
        help="Optimize for full training (fwd+bwd) or inference only",
    )
    p_mk.add_argument("--no-sfu-offload", action="store_true")
    p_mk.add_argument("--sfu-max-abs-err", type=_parse_cli_pos_float, default=None)
    p_mk.add_argument("--top-k", type=_parse_cli_pos_int, default=5)
    p_mk.add_argument("--json", action="store_true")

    p_ak: CommandParser = sub.add_parser(
        "audit-kernel",
        help="Audit a CUDA/HIP/Metal/Triton kernel source against a Semantic IR + Constraint IR pair",
        allow_abbrev=False,
    )
    p_ak.add_argument("source", type=_parse_cli_nonempty_str, help="Path to .cu/.hip/.metal/.py kernel file")
    add_physical_target(p_ak, default=effective_settings("forge")["gpu"])
    add_kernel_input(p_ak)
    p_ak.add_argument("--dtype", setting="dtype")
    p_ak.add_argument("--family", choices=MICROKERNEL_FAMILIES, default=None)
    p_ak.add_argument("--batch", type=_parse_cli_pos_int, default=4)
    p_ak.add_argument("--heads", type=_parse_cli_pos_int, default=12)
    p_ak.add_argument("--q-len", type=_parse_cli_pos_int, default=2048)
    p_ak.add_argument("--kv-len", type=_parse_cli_pos_int, default=None)
    p_ak.add_argument("--head-dim", type=_parse_cli_pos_int, default=None)
    p_ak.add_argument("--causal", action=argparse.BooleanOptionalAction, default=True)
    p_ak.add_argument(
        "--causal-alignment",
        choices=("top_left", "bottom_right"),
        default=None,
        help="Causal mask corner alignment for rectangular Q != KV attention",
    )
    p_ak.add_argument(
        "--phase",
        choices=("training", "inference"),
        default=None,
        help="Audit for full training (fwd+bwd) or inference only",
    )
    p_ak.add_argument("--json", action="store_true")

    args: argparse.Namespace = p.parse_args(argv)
    if args.forge_action == "microkernel":
        if args.ir is None and args.family is None:
            p_mk.error("supply a microkernel family or --ir")
        return args
    if args.forge_action == "audit-kernel":
        return args
    if args.forge_action == "fx-codegen":
        if args.frontend == "original" and not args.inputs:
            p_fx.error("--input is required for a live FX module")
    elif args.ir is None:
        if args.forge_action in ("launch", "iterate") and args.dtype is not None:
            p.error("--dtype requires --ir for chain pricing")
        if args.forge_action == "launch" and args.exec_us is None:
            p_l.error("supply --exec-us or --ir")
        if args.forge_action == "iterate" and args.floor_us is None:
            p_i.error("supply --floor-us or --ir")
    return args


def _cmd_forge(argv: list[str]) -> None:
    from proofline.hardware.constraints import host_configuration

    a: argparse.Namespace = _parse_args(argv)
    with use_config(host_configuration(a.constraints)):
        target: GPU | ConstraintIR = a.constraints or _parse_single_gpu_spec(
            a.gpu, command=f"forge {a.forge_action}"
        )
        _forge(a, target)


def _forge(a: argparse.Namespace, target: GPU | ConstraintIR) -> None:
    from proofline.compiler.kernel_forge import format_forge_report

    subject = cli_subject(a)

    def query(**params: Any) -> dict[str, Any]:
        if subject is not None:
            params = cli_kernel_options(a, params)
            if a.forge_action in ("launch", "iterate") and a.dtype is not None:
                params["dtype"] = a.dtype
        return forge_ir(subject, target, a.forge_action, **params)

    if a.forge_action == "microkernel":
        from proofline.scheduling.microkernel import format_microkernel_report

        cmp_list = (
            [s.strip() for s in a.compare_gpus.split(",") if s.strip()]
            if a.compare_gpus
            else None
        )
        rep = query(
            family=a.family,
            compare_gpus=cmp_list,
            dtype=a.dtype,
            batch=a.batch,
            num_q_heads=a.heads,
            q_len=a.q_len,
            kv_len=a.kv_len,
            head_dim=a.head_dim,
            causal=a.causal,
            causal_alignment=a.causal_alignment or "bottom_right",
            phase=a.phase,
            emit_sfu_offload=not a.no_sfu_offload,
            sfu_max_abs_err=a.sfu_max_abs_err,
            top_k=a.top_k,
        )
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(format_microkernel_report(rep))
        return

    if a.forge_action == "audit-kernel":
        from proofline.evidence.kernel_source_audit import format_microkernel_audit_report

        if not os.path.isfile(a.source):
            raise ValueError(f"Kernel source file not found: {a.source!r}")
        rep = query(
            source=a.source,
            family=a.family,
            dtype=a.dtype,
            batch=a.batch,
            num_q_heads=a.heads,
            q_len=a.q_len,
            kv_len=a.kv_len,
            head_dim=a.head_dim,
            causal=a.causal,
            causal_alignment=a.causal_alignment or "bottom_right",
            phase=a.phase,
        )
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(format_microkernel_audit_report(rep))
        return

    rep: dict[str, Any]
    if a.forge_action == "launch":
        rep = query(
            kernel_est_us=a.exec_us,
            num_kernels_in_chain=a.kernels,
            static_shapes=not a.dynamic_shapes,
            has_host_sync=a.host_sync,
            homogeneous_batch_launches=a.grouped,
            can_fuse_megakernel=a.megakernel,
            smem_union_kb=a.smem_kb,
            regs_union=a.regs,
        )
    elif a.forge_action == "scaffold":
        rep = query(
            family=a.family,
            dtype=a.dtype,
            backend=a.backend,
            include_launch_wrapper=not a.no_launch_wrapper,
            static_shapes=not a.dynamic_shapes,
            max_regs_per_thread=a.max_regs,
            max_workspace_bytes=a.max_workspace_bytes,
            m=a.m,
            n=a.n,
            k=a.k,
            batch=a.batch,
            num_q_heads=a.heads,
            num_kv_heads=a.kv_heads,
            q_len=a.q_len,
            kv_len=a.kv_len,
            head_dim=a.head_dim,
            causal=True if a.causal is None else a.causal,
            causal_alignment=a.causal_alignment or "bottom_right",
            gated_mlp=True if a.gated_mlp is None else a.gated_mlp,
            routing_counts=routing_counts(a.routing_counts),
            op_kind=a.op_kind,
            num_rows=a.rows,
            hidden_dim=a.hidden,
            recurrent_steps=a.steps,
            num_experts=a.experts,
            total_tokens=a.tokens,
            top_k_experts=a.top_k_experts,
            ffn_dim=a.ffn,
            skew_factor=a.skew,
        )
        if a.out and rep["code"] is not None:
            out_p: str = os.path.abspath(a.out)
            if os.path.isdir(out_p):
                raise ValueError(f"--out points to an existing directory: {a.out!r}")
            parent: str = os.path.dirname(out_p)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(str(rep["code"]))
    elif a.forge_action == "fx-codegen":
        from proofline.compiler.fx_triton_codegen import (
            LiveModule,
            format_fx_codegen_report,
        )
        from proofline.host.models import _instantiate_model

        out_p_fx: str | None = None
        if a.out:
            out_p_fx = os.path.abspath(a.out)
            if os.path.isdir(out_p_fx):
                raise ValueError(f"--out points to an existing directory: {a.out!r}")
        with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
            options: dict[str, Any] = {
                "dtype": a.dtype,
                "max_rel_error": a.max_rel_error,
                "fuse_fp8_epilogue": a.fuse_fp8_epilogue,
                "verify_cpu": not a.no_verify_cpu,
            }
            if subject is None:
                _lbl, mod = _instantiate_model(a.target, meta_init=False)
                ex_in: Any = _materialize_fx_cli_inputs(a.input)
                options["live"] = LiveModule(mod, ex_in)
            rep = query(**options)
            if out_p_fx is not None:
                parent = os.path.dirname(out_p_fx)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(out_p_fx, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(str(rep.get("combined_code", rep.get("code", ""))))
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(format_fx_codegen_report(rep))
        return
    else:  # iterate

        def _load_json_dict(path_s: str | None, flag: str) -> dict[str, Any] | None:
            if not path_s:
                return None
            if not os.path.isfile(path_s):
                raise ValueError(f"{flag} file not found: {path_s!r}")
            try:
                with open(path_s, "r", encoding="utf-8") as fh:
                    obj: Any = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"failed to load {flag} JSON {path_s!r}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{flag} JSON root must be an object")
            return obj

        rep = query(
            kernel_floor_us=a.floor_us,
            measured_us=a.measured_us,
            current_launch_mode=a.launch_mode,
            num_kernels_in_chain=a.kernels,
            static_shapes=not a.dynamic_shapes,
            homogeneous_batch_launches=a.grouped,
            can_fuse_megakernel=a.megakernel,
            target_efficiency=a.target_eff,
            ptx_source=a.ptx,
            ptxas_log=a.ptxas_log,
            ncu_csv=a.ncu_csv,
            sass_dump=a.sass,
            error_report=_load_json_dict(a.error_json, "--error-json"),
            bench_report=_load_json_dict(a.bench_json, "--bench-json"),
            schedule_hint=_load_json_dict(a.schedule_hint, "--schedule-hint"),
        )
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        if a.forge_action == "scaffold":
            print_workspace_budget(rep.get("domain", {}))
        print(format_forge_report(rep))
    # A domain query can legitimately have an empty result. A shell pipeline
    # requesting a file must be able to tell if this run actually wrote it.
    if a.forge_action == "scaffold" and a.out and rep["code"] is None:
        raise SystemExit(1)
