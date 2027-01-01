"""Bind complete contraction implementations before native portfolio selection."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from proofline.compiler.forge.einsum import (
    BASELINE_ENTRY,
    FRONTIER_ENTRY,
    MATRIX_DTYPES,
    MATRIX_ENTRY,
    MATRIX_STAGES,
    MATRIX_WARPS,
    PRESCRIBED_ENTRY,
    TREE_ENTRY,
    emit_prescribed,
)
from proofline.compiler.tuning.search import _config_signature, _safe_stability_dtype
from proofline.compiler.tuning.semantic import TuningQuery
from proofline.discovery.contractions import solve_einsum_and_hbl_io
from proofline.discovery.stability import check_algebraic_stability
from proofline.hardware.devices import dtype_bytes
from proofline.host.ir import BoundTarget

Record = dict[str, Any]
_EAGER = {"backend": "pytorch_eager", "launch_mode": "pytorch_eager"}


def _matrix_exclusions(target: BoundTarget, scope: str, dtype: str) -> list[str]:
    reasons: list[str] = []
    if scope != "full_contraction":
        reasons.append(f"INCOMPLETE_CONTRACTION({scope})")
    device = target.gpu
    if device.vendor not in ("nvidia", "amd"):
        reasons.append("REQUIRES_GPU")
    elif target.constraints.limits.warp_size <= 0:
        reasons.append("UNKNOWN_WARP_SIZE")
    if dtype not in MATRIX_DTYPES:
        reasons.append("REQUIRES_FP16_OR_BF16")
    elif dtype == "bf16" and not device.supports_bf16:
        reasons.append("TARGET_LACKS_BF16")
    return reasons


def _offer(
    plan: Record,
    name: str,
    strategy: str,
    entry: str,
    *,
    tree: str,
    config: Record,
) -> Record:
    path = plan[tree]
    precision = _safe_stability_dtype(plan["dtype"])
    rule = "direct" if entry == BASELINE_ENTRY else "matmul_reassoc"
    return {
        "candidate_id": name,
        "strategy": strategy,
        "backend": config["backend"],
        "launch_mode": config["launch_mode"],
        "algebraic_certificate": path["algebraic_certificate"],
        "cost_basis": {
            "model": "contraction_roofline",
            "dispatch": plan["dispatch"],
            "tree": tree,
            "steps": path["steps"],
            "flops": path["total_flops"],
            "hbm_bytes": path["total_hbm_bytes"],
            "peak_intermediate_bytes": path["peak_intermediate_bytes"],
            "peak_live_intermediate_bytes": path["peak_live_intermediate_bytes"],
            "peak_live_step": path["peak_live_step"],
        },
        "predicted_wall_us": path["total_wall_us"],
        # Library calls do not declare their internal CTA resources.
        "smem_kb": 0.0,
        "regs_per_thread": 0,
        "resource_basis": "library_managed",
        "stability": check_algebraic_stability(rule, precision),
        "ast_valid": plan["ast_syntax_valid"],
        "static_audit": {"ast_syntax_valid": plan["ast_syntax_valid"]},
        "config": {**config, "strategy": strategy, "entry_point": entry},
        "code": plan["code"],
    }


def prescribed_offer(
    boundary: Record, dtype: str, path: Record, *, frontier: bool = False
) -> Record:
    """Lower a checked sequence once, preserving who chose the order."""
    if frontier:
        name, strategy = "einsum_binary_frontier", "depth_first_binary"
        entry, tree = FRONTIER_ENTRY, "binary_frontier"
        path_id = path["algebraic_certificate"]["tree_revision"]
        config = {**_EAGER, "path_revision": path_id}
    else:
        name, strategy = "prescribed_contraction", "prescribed_contraction_order"
        entry, tree = PRESCRIBED_ENTRY, "prescribed_tree"
        config = _EAGER
    code = emit_prescribed(
        boundary["equation"], len(boundary["operands"]), path["steps"], entry=entry
    )
    plan = {
        "dtype": dtype,
        "dispatch": "eager",
        tree: path,
        "code": code,
        "ast_syntax_valid": True,
    }
    return _offer(plan, name, strategy, entry, tree=tree, config=config)


def _frontier_offers(plan: Record, eager: list[Record]) -> list[Record]:
    """Feed native selection the best frontier score first for equal prices.

    Reuse the original baseline or winner if the checked sequence matches.
    An alternate order for the same arithmetic is a different sequence.
    """
    paths = plan["binary_frontier"]["paths"]
    priority = {
        path["algebraic_certificate"]["tree_revision"]: i
        for i, path in enumerate(reversed(paths))
    }

    def path_id(row: Record) -> str:
        return row["algebraic_certificate"]["tree_revision"]

    existing = {path_id(row) for row in eager}
    extra = [
        prescribed_offer(plan, plan["dtype"], path, frontier=True)
        for path in paths
        if path_id(path) not in existing
    ]
    return sorted(
        eager + extra, key=lambda row: priority.get(path_id(row), len(priority))
    )


def contraction_offers(query: TuningQuery) -> tuple[Record, list[Record], list[Record]]:
    """Return the priced study, full offers and excluded templates."""
    spec = query.operation.dimensions
    equation = str(spec.get("equation", "")).strip()
    sizes = spec.get("dim_sizes")
    if not equation or not isinstance(sizes, Mapping):
        raise ValueError("einsum mode requires 'equation' and 'dim_sizes'")
    plan = solve_einsum_and_hbl_io(
        equation,
        sizes,
        query.target,
        dtype=query.dtype,
        atomic_dims=spec.get("atomic_dims", ()),
        verify_z3=spec.get("verify_z3", False),
        emit_code=True,
        dispatch="eager",
    )
    offers, templates = solved_offers(plan, query.target)
    return plan, offers, templates


def solved_offers(
    plan: Record, target: BoundTarget
) -> tuple[list[Record], list[Record]]:
    """Consume the same solved tree for linked and standalone contraction offers."""
    if target.revision != plan["constraint_revision"] or plan["dispatch"] != "eager":
        raise ValueError("Expected a contraction priced for eager calls on this target")
    dtype = plan["dtype"]
    layout = target.constraints.layouts[dtype]
    if layout["packed"] or layout["trace_dtype"] != dtype:
        raise ValueError(
            f"No direct einsum implementation for {dtype}; "
            "use contraction discovery to inspect the mathematical plan"
        )
    offers = [
        _offer(
            plan,
            "einsum_left_to_right_baseline",
            "naive_left_to_right",
            BASELINE_ENTRY,
            tree="left_to_right_baseline",
            config=_EAGER,
        ),
        _offer(
            plan,
            "einsum_optimal_tree_torch",
            "hw_optimal_contraction_tree",
            TREE_ENTRY,
            tree="hardware_optimal_tree",
            config=_EAGER,
        ),
    ]
    if "binary_frontier" in plan:
        offers = _frontier_offers(plan, offers)
    name = "einsum_fused_hbl_triton"
    strategy = "fused_hbl_tiled_triton"
    tiles = plan["hbl_triton_tiles"]
    config = {
        "strategy": strategy,
        "backend": "triton",
        "launch_mode": "eager_triton_python",
        "num_warps": MATRIX_WARPS,
        "num_stages": MATRIX_STAGES,
        "fp32_accum": True,
        **tiles,
    }
    scope = plan["matrix_kernel_scope"]
    reasons = _matrix_exclusions(target, scope, dtype)
    if reasons:
        # Keep the advisory tiles, never a price or a trial for a different job.
        template = {
            "candidate_id": name,
            "strategy": strategy,
            "backend": config["backend"],
            "launch_mode": config["launch_mode"],
            "matrix_kernel_scope": scope,
            "dominant_contraction": plan["dominant_contraction"],
            "predicted_wall_us": None,
            "prune_reasons": reasons,
            "config": config,
            "config_signature": _config_signature(config),
            "code": None,
        }
        return offers, [template]

    matrix = _offer(
        plan,
        name,
        strategy,
        MATRIX_ENTRY,
        tree="hardware_optimal_tree",
        config=config,
    )
    # The full tree is a single launch here. Its roofline is a model, not
    # compiler resource evidence or a claim to reach the fused HBL bound.
    m, n, k = tiles["BLOCK_M"], tiles["BLOCK_N"], tiles["BLOCK_K"]
    threads = MATRIX_WARPS * target.constraints.limits.warp_size
    matrix.update(
        matrix_kernel_scope=scope,
        smem_kb=(m + n) * k * MATRIX_STAGES * dtype_bytes(dtype) / 1024,
        regs_per_thread=math.ceil(m * n / threads),
        resource_basis="input_stages_and_fp32_accumulators_only",
    )
    return [*offers, matrix], []
