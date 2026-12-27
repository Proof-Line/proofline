"""Proofline schedule command support."""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from typing import TYPE_CHECKING, Any, get_args

from proofline.commands.options import CommandParser, add_physical_target
from proofline.commands.verbs.arguments import (
    _parse_cli_nonempty_str,
    _parse_cli_nonneg_int,
    _parse_cli_pos_int,
)
from proofline.config import effective_settings
from proofline.host.analysis import _parse_single_gpu_spec
from proofline.scheduling.policies import (
    GEMM_MODES,
    DotBackend,
    GemmBackend,
    RowLowering,
)

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU


def add_workspace_budget(parser: CommandParser) -> None:
    parser.add_argument(
        "--max-workspace-bytes",
        type=_parse_cli_nonneg_int,
        metavar="BYTES",
        help="Limit split workspace before ranking (0 selects schedules without workspace).",
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="schedule",
        prog="proofline schedule",
        description="Direct low-level discrete kernel schedule solver for Attention/MLA, MoE Grouped GEMM, Fused Reductions, or Dense GEMM.",
        allow_abbrev=False,
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="family", required=True)

    def _add_common(sp: CommandParser, family: str) -> None:
        add_physical_target(sp, default=effective_settings("schedule")["gpu"])
        sp.add_argument(
            "--policy",
            setting=f"{family}_policy",
            type=_parse_cli_nonempty_str,
            help="Named search space in catalogs.schedules (GEMM) or catalogs.nongemm",
        )
        sp.add_argument("--dtype", setting="dtype")
        sp.add_argument("--top-k", type=int, setting="top_k")
        sp.add_argument("--max-regs", type=int, setting="max_regs")
        if family != "moe":
            add_workspace_budget(sp)
        if family in ("attention", "moe"):
            sp.add_argument(
                "--backend", choices=get_args(DotBackend), default="model",
                help="Use analytical storage or the direct-pointer Triton layout.",
            )
        sp.add_argument("--json", action="store_true")

    sp_attn: CommandParser = sub.add_parser(
        "attention", help="FlashAttention / GQA / MLA / FlashDecoding / Paged-KV schedule", allow_abbrev=False
    )
    _add_common(sp_attn, "attention")
    sp_attn.add_argument("--kv-dtype", setting="kv_dtype")
    sp_attn.add_argument("--batch", type=int, setting="batch")
    sp_attn.add_argument("--heads", type=int, setting="heads")
    sp_attn.add_argument("--kv-heads", type=int, setting="kv_heads")
    sp_attn.add_argument("--q-len", type=int, setting="q_len")
    sp_attn.add_argument("--kv-len", type=int, setting="kv_len")
    sp_attn.add_argument("--head-dim", type=int, setting="head_dim")
    sp_attn.add_argument("--v-head-dim", type=int, setting="v_head_dim")
    sp_attn.add_argument("--mla-rank", type=int, setting="mla_rank")
    sp_attn.add_argument("--mla-rope-dim", type=int, setting="mla_rope_dim")
    sp_attn.add_argument("--paged-kv-block", type=int, setting="paged_kv_block")
    sp_attn.add_argument("--causal", action=argparse.BooleanOptionalAction, setting="causal")

    sp_moe: CommandParser = sub.add_parser(
        "moe", help="MoE Grouped GEMM routing skew & persistent schedule", allow_abbrev=False
    )
    _add_common(sp_moe, "moe")
    sp_moe.add_argument("--weight-dtype", setting="weight_dtype")
    sp_moe.add_argument("--experts", type=int, setting="experts")
    sp_moe.add_argument("--tokens", type=int, setting="tokens")
    sp_moe.add_argument("--top-k-experts", type=int, setting="top_k_experts")
    sp_moe.add_argument("--hidden", type=int, setting="hidden")
    sp_moe.add_argument("--ffn", type=int, setting="ffn")
    sp_moe.add_argument("--skew", type=float, setting="skew")
    sp_moe.add_argument("--routing-counts", default=None, help="Comma-separated per-expert token counts")
    sp_moe.add_argument("--gated-mlp", action=argparse.BooleanOptionalAction, setting="gated_mlp")
    sp_moe.add_argument("--ungated", dest="gated_mlp", action="store_false", default=argparse.SUPPRESS)

    sp_red: CommandParser = sub.add_parser(
        "reduction",
        help="Row-wise fused reduction (RMSNorm/LayerNorm/Softmax/CE) schedule",
        allow_abbrev=False,
    )
    _add_common(sp_red, "reduction")
    sp_red.add_argument(
        "--op",
        type=_parse_cli_nonempty_str,
        setting="op",
        help="Named reduction operation in the active catalog",
    )
    sp_red.add_argument("--rows", type=int, setting="rows")
    sp_red.add_argument("--hidden", type=int, setting="hidden")
    sp_red.add_argument(
        "--lowering", choices=get_args(RowLowering), default="any",
        help="Compare all row models, one-owner streaming, or executable Triton reductions.",
    )

    sp_gemm: CommandParser = sub.add_parser(
        "gemm", help="Dense GEMM competitive tile/Split-K/Stream-K schedule", allow_abbrev=False
    )
    _add_common(sp_gemm, "gemm")
    sp_gemm.add_argument("--batch", type=int, setting="batch")
    sp_gemm.add_argument("--m", type=int, setting="m")
    sp_gemm.add_argument("--n", type=int, setting="n")
    sp_gemm.add_argument("--k", type=int, setting="k")
    sp_gemm.add_argument(
        "--backend", choices=get_args(GemmBackend), default="model",
        help="Inspect the model, Triton dot or CUDA FMA lowering family.",
    )
    sp_gemm.add_argument(
        "--inspect",
        type=_parse_cli_pos_int,
        nargs=4,
        metavar=("BM", "BN", "BK", "WARPS"),
        help="Explain feasible pipeline depths for this tile without changing the search.",
    )
    sp_gemm.add_argument(
        "--inspect-mode",
        choices=sorted(GEMM_MODES),
        help="Family to inspect (default: data_parallel, or split_k_two_stage with a split).",
    )
    sp_gemm.add_argument(
        "--inspect-split-k",
        type=_parse_cli_pos_int,
        metavar="S",
        help="Inspect a reduction split into S partitions.",
    )
    sp_gemm.add_argument("--z3", "--formal-z3", dest="z3", action="store_true")

    return p.parse_args(argv)


def solve_schedule(
    family: str,
    *,
    device: GPU | ConstraintIR,
    kwargs: dict[str, Any],
    use_z3: bool = False,
) -> dict[str, Any]:
    """Solve one validated CLI/MCP request; the certificate shares its search domain."""
    if family == "gemm":
        from proofline.scheduling.schedule_solver import (
            prove_schedule_z3,
            solve_gemm_schedule,
        )

        report: dict[str, Any] = solve_gemm_schedule(device=device, **kwargs)
        if use_z3:
            # Neither the displayed shortlist nor an explanation changes the proof domain.
            display: set[str] = {"top_k", "inspect", "inspect_mode", "inspect_split_k"}
            domain: dict[str, Any] = {k: v for k, v in kwargs.items() if k not in display}
            report["z3_certificate"] = prove_schedule_z3(device=device, **domain)
        return report
    if use_z3:
        raise ValueError("Schedule certificates are only supported for GEMM")
    if family == "attention":
        from proofline.scheduling.non_gemm_solvers import solve_attention_schedule

        return solve_attention_schedule(device=device, **kwargs)
    if family == "moe":
        from proofline.scheduling.non_gemm_solvers import (
            solve_moe_grouped_gemm_schedule,
        )

        return solve_moe_grouped_gemm_schedule(device=device, **kwargs)
    if family == "reduction":
        from proofline.scheduling.non_gemm_solvers import solve_fused_reduction_schedule

        return solve_fused_reduction_schedule(device=device, **kwargs)
    raise ValueError(f"Unknown schedule family: {family!r}")


def _bytes(value: float) -> str:
    # Keep the byte boundary visible even for large workspaces and for
    # analytical formats with a fractional byte price.
    amount: int | float = int(value) if isinstance(value, float) and value.is_integer() else value
    return f"{amount} B"


def print_workspace_budget(domain: dict[str, Any]) -> None:
    if domain.get("max_workspace_bytes") is None:
        return
    capacity: int | None = domain["workspace_capacity_bytes"]
    physical: str = "unknown" if capacity is None else _bytes(capacity)
    print(
        f"  Split workspace: physical={physical} | query={_bytes(domain['max_workspace_bytes'])} "
        f"| effective limit={_bytes(domain['workspace_limit_bytes'])}"
    )


def _print_gemm_domain(domain: dict[str, Any]) -> None:
    physical: dict[str, Any] = domain["physical"]
    window: dict[str, Any] = domain["slice"]
    axes: dict[str, Any] = domain["axes"]
    explicit: str = ", ".join(name for name, value in axes.items() if value != "derive")
    scope: str = (
        "explicit grid replay" if domain["source"] == "explicit_grid"
        else f"{domain['panels']} panels, {domain['windows']} nonempty stage windows"
    )
    bounds: str = f" | interval bounds={domain['price_bounds']}" if domain["price_bounds"] else ""
    print(
        f"  Domain [{domain['policy']}/{domain['backend']}]: {scope} "
        f"| priced={domain['priced']}{bounds} | explicit axes: {explicit or 'none'}"
    )
    if domain["backend"] == "cuda" and domain["unavailable_reason"]:
        print(f"  CUDA unavailable: {domain['unavailable_reason']}")
    elif domain["triton_unavailable_reason"]:
        print(f"  Triton unavailable: {domain['triton_unavailable_reason']}")
    print(
        f"  CTA budget: {physical['shared_bytes_per_cta']} B usable shared memory, "
        f"{physical['warps_per_cta']} warps | query cap: "
        f"{domain['query']['max_regs_per_thread']} registers/thread"
    )
    print(
        f"  Slice [{window['source']}]: {window['schedule_kind']} "
        f"{window['BLOCK_M']}x{window['BLOCK_N']}x{window['BLOCK_K']}, "
        f"{window['num_warps']} warps, split_k={window['split_k']}, "
        f"group_m={window['group_m']} -> {window['status']}"
    )
    print(
        f"    {window['stage_bytes']:g} B/stage, {window['exchange_bytes']:g} B exchange, "
        f"{window['registers']} registers/thread (physical: {window['physical_register_limit']}, "
        f"effective: {window['register_limit']})"
    )
    if window["schedule_kind"] in ("split_k_two_stage", "stream_k_persistent"):
        detail: str = (
            f", split upper bound={window['max_split_k']}"
            if window["schedule_kind"] == "split_k_two_stage" else ""
        )
        print(f"    Partial storage: {_bytes(window['workspace_bytes'])}{detail}")
    stages: list[int] = window["stages"]
    choices: str = (
        f"{stages[0]}..{stages[-1]}"
        if len(stages) > 2 and all(b == a + 1 for a, b in pairwise(stages))
        else str(stages)
    )
    print(
        f"    Stage bounds: storage={window['storage_stages']}, useful={window['useful_stages']}, "
        f"resources={window['resource_stages']} | admitted={choices} | limit={', '.join(window['limiters'])}"
    )


def _print_family_domain(family: str, report: dict[str, Any]) -> None:
    domain: dict[str, Any] = report["domain"]
    lowering: str = domain.get("backend") or domain["lowering"]
    if family == "attention":
        scope: str = f"{len(domain['windows'])} tile windows, up to {domain['max_stages']} stages"
    elif family == "moe":
        scope = f"{domain['admitted_tiles']} admitted tiles, {domain['priced_tiles']} priced"
        if domain["stage_windows"]:
            scope += (
                f" | {domain['team_windows']} team windows, "
                f"{domain['stage_windows']} stage windows"
            )
    else:
        scope = f"threads={domain['threads']}, {len(domain['splits'])} row partitions"
    print(f"  Domain [{lowering}]: {scope} | derived: {', '.join(domain['derived']) or 'none'}")
    print(
        f"  CTA budget: {domain['shared_bytes_per_cta']} B usable shared memory, "
        f"max warps={domain['max_warps_per_cta']}"
    )
    if domain.get("triton_unavailable_reason"):
        print(f"  Triton unavailable: {domain['triton_unavailable_reason']}")
    if not report["best_schedule"]:
        if (
            domain.get("empty_reason")
            and not domain.get("triton_unavailable_reason")
            and not report["rejection_histogram"]
        ):
            print(f"  {domain['empty_reason']}")
        for reason in report.get("alerts", ()):
            print(f"  {reason}")
        for limit, count in report["rejection_histogram"].items():
            print(f"  {limit}: {count}")


def _cmd_schedule(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)

    gpu: GPU | ConstraintIR = a.constraints or _parse_single_gpu_spec(
        a.gpu, command="proofline schedule"
    )
    params: dict[str, Any] = {
        "dtype": a.dtype,
        "max_regs_per_thread": a.max_regs,
        "top_k": a.top_k,
    }
    if a.policy is not None:
        params["policy"] = a.policy
    if a.family != "moe":
        params["max_workspace_bytes"] = a.max_workspace_bytes
    if a.family == "attention":
        params.update(
            backend=a.backend,
            batch=a.batch,
            num_q_heads=a.heads,
            num_kv_heads=a.kv_heads,
            q_len=a.q_len,
            kv_len=a.kv_len,
            head_dim=a.head_dim,
            v_head_dim=a.v_head_dim,
            causal=a.causal,
            kv_dtype=a.kv_dtype,
            mla_kv_lora_rank=a.mla_rank,
            mla_rope_dim=a.mla_rope_dim,
            paged_kv_block_size=a.paged_kv_block,
        )
    elif a.family == "moe":
        counts: list[int] | None = None
        if a.routing_counts is not None:
            raw_counts: list[str] = a.routing_counts.split(",")
            if any(not x.strip() for x in raw_counts):
                raise ValueError(
                    f"--routing-counts must be a non-empty comma-separated list of non-negative integers without missing slots, got {a.routing_counts!r}"
                )
            counts = [int(x.strip()) for x in raw_counts]
        params.update(
            backend=a.backend,
            num_experts=a.experts,
            total_tokens=a.tokens,
            top_k_experts=a.top_k_experts,
            hidden_dim=a.hidden,
            ffn_dim=a.ffn,
            routing_counts=counts,
            skew_factor=a.skew,
            gated_mlp=a.gated_mlp,
            weight_dtype=a.weight_dtype,
        )
    elif a.family == "reduction":
        params.update(num_rows=a.rows, hidden_dim=a.hidden, op_kind=a.op, lowering=a.lowering)
    else:
        params.update(
            m=a.m, n=a.n, k=a.k, batch=a.batch,
            backend=a.backend, inspect=a.inspect, inspect_mode=a.inspect_mode, inspect_split_k=a.inspect_split_k,
        )

    rep: dict[str, Any] = solve_schedule(
        a.family,
        device=gpu,
        kwargs=params,
        use_z3=a.family == "gemm" and a.z3,
    )
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return
    best: dict[str, Any] = rep.get("best_schedule") or {}
    print(
        f"[Schedule:{a.family}] {rep.get('device')} ({rep.get('arch')}) | feasible={rep.get('n_feasible')}/{rep.get('n_candidates_evaluated')}"
    )
    if a.family == "gemm":
        _print_gemm_domain(rep["domain"])
    else:
        _print_family_domain(a.family, rep)
    print_workspace_budget(rep["domain"])
    if best:
        print(
            f"  Best [{best.get('schedule_kind')}]: est={best.get('est_effective_us')} us ({best.get('binding')}) | occ={best.get('occupancy_pct')}%"
        )
    z3c: dict[str, Any] | None = rep.get("z3_certificate")
    if isinstance(z3c, dict):
        print(
            f"  [Z3 Certificate] status={z3c.get('status')} | solver={z3c.get('solver')} | "
            f"roofline_floor={z3c.get('abs_roofline_floor_us')} us"
        )
    for c in rep.get("top_candidates") or []:
        tile: str
        if a.family == "gemm":
            tile = (
                f"{c['BLOCK_M']}x{c['BLOCK_N']}x{c['BLOCK_K']} stages={c['num_stages']} "
                f"split_k={c['split_k']} group_m={c['group_m']}"
            )
        elif a.family == "attention":
            tile = (
                f"{c['Br']}x{c['Bc']} packed_heads={c['gqa_packed_heads']} "
                f"split_kv={c['split_kv']} stages={c['num_stages']}"
            )
        elif a.family == "moe":
            tile = f"{c['BLOCK_M']}x{c['BLOCK_N']}x{c['BLOCK_K']} stages={c['num_stages']}"
        else:
            tile = (
                f"chunk={c['chunk_hidden_dim']} vector={c['vector_load_bytes']} B "
                f"split_row={c['split_row']}"
            )
            if "iteration_elements" in c:
                tile += f" iteration={c['iteration_elements']}"
            if c.get("merge_cta_count"):
                tile += f" grids={c['cta_count']}+{c['merge_cta_count']} CTAs"
        workspace: str = f" workspace={_bytes(c['workspace_bytes'])}" if "workspace_bytes" in c else ""
        print(
            f"  - {c['schedule_kind']} {tile} warps={c['num_warps']} "
            f"shared={_bytes(c['shared_bytes'])}{workspace} regs/thread={c['est_regs_per_thread']} "
            f"est={c['est_effective_us']} us"
        )
