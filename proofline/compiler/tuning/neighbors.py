"""Materialize the native search neighborhood using the configured code generators."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from typing import Any

from proofline._native import tuning
from proofline.compiler.forge.policy import TUNING, Tuning
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _estimate_neighbor_metrics,
)
from proofline.compiler.tuning.observations import Pending
from proofline.compiler.tuning.overrides import _synthesize_scaffold_with_overrides
from proofline.compiler.tuning.portfolio import _select_neighbors
from proofline.compiler.tuning.search import (
    _CONFIG_SIG_KEYS,
    _SCAFFOLD_KWARGS,
    _allowed_row_team,
    _allows_split_k,
    _config_signature,
    _physical_config_signature,
    _register_budget,
    _row_choices,
    _row_config,
    _safe_stability_dtype,
    _workspace_ceiling,
    _workspace_fields,
    schedule_coordinates,
)
from proofline.discovery.alg_discover import check_algebraic_stability
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU


def _schedule_moves(
    family: str,
    seed: dict[str, Any],
    device: GPU,
    dtype: str,
    shape: Mapping[str, Any],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Move between complete admitted points without materializing the search space."""
    policy: Tuning = TUNING["default"]
    triton: bool = seed["backend"] == "triton"
    budget: int = _register_budget(seed)
    precision: str = seed.get("dtype") or dtype
    schedule: dict[str, Any]
    if family == "reduction" and triton:
        for index, row in enumerate(_row_choices(shape, device, precision, budget, seed)):
            yield f"panel{index}", _row_config(seed, row)
        return
    if family in ("gemm", "fused_mlp"):
        from proofline.compiler.forge.cuda import gemm_backend
        from proofline.scheduling.schedule_solver import solve_gemm_schedule

        schedule = solve_gemm_schedule(
            shape["m"],
            shape["n"],
            shape["k"],
            batch=shape["batch"],
            dtype=precision,
            device=device,
            backend=gemm_backend(seed["backend"], device.constraint_ir(), precision),
            allow_stream_k=False,
            allow_warp_spec=False,
            allow_split_k=_allows_split_k(family, seed, shape),
            epilogue_ops=shape.get("epilogue_ops") or (["silu"] if family == "fused_mlp" else []),
            max_regs_per_thread=budget,
            max_workspace_bytes=_workspace_ceiling(shape, seed),
            top_k=policy.autotune_limit,
        )
    elif family == "attention":
        from proofline.compiler.forge.attention import plan_attention_tiles

        schedule = plan_attention_tiles(
            device.constraint_ir(),
            precision,
            shape,
            budget,
            seed["backend"],
            policy.autotune_limit,
            max_workspace_bytes=_workspace_ceiling(shape, seed),
        )
    elif family == "moe":
        from proofline.scheduling.moe import solve_moe_grouped_gemm_schedule

        schedule = solve_moe_grouped_gemm_schedule(
            num_experts=shape["num_experts"],
            total_tokens=shape["total_tokens"],
            top_k_experts=shape["top_k_experts"],
            hidden_dim=shape["hidden_dim"],
            ffn_dim=shape["ffn_dim"],
            skew_factor=shape["skew_factor"],
            routing_counts=shape.get("routing_counts"),
            backend="triton" if triton else "model",
            dtype=precision,
            device=device,
            gated_mlp=shape.get("gated_mlp", True),
            weight_dtype=None,
            max_regs_per_thread=budget,
            top_k=policy.autotune_limit,
        )
    else:
        from proofline.scheduling.reduction import solve_fused_reduction_schedule

        schedule = solve_fused_reduction_schedule(
            op_kind=shape["op_kind"] if family == "reduction" else "rmsnorm",
            num_rows=shape["num_rows"],
            hidden_dim=shape["hidden_dim"],
            dtype=precision,
            lowering="streaming"
            if family == "recurrent_megakernel"
            else "triton"
            if triton
            else "any",
            device=device,
            max_regs_per_thread=budget,
            max_workspace_bytes=_workspace_ceiling(shape, seed),
            top_k=policy.autotune_limit,
        )
    for index, row in enumerate(
        schedule["top_candidates"] + schedule.get("alternatives", [])
    ):
        if (
            family == "moe"
            and triton
            and row["schedule_kind"] != "persistent_grouped_gemm"
        ):
            continue
        yield f"panel{index}", {**seed, **schedule_coordinates(row)}


def _moves(
    family: str,
    seed: dict[str, Any],
    winner: Mapping[str, Any],
    dev: GPU,
    dtype: str,
    shape: Mapping[str, Any],
) -> Iterator[tuple[str, dict[str, Any]]]:
    policy: Tuning = TUNING["default"]
    matrix: bool = family in ("gemm", "fused_mlp", "moe")
    split: bool = _allows_split_k(family, seed, shape) or (
        family == "attention" and seed["backend"] == "triton"
    )
    if family == "attention" and "persistent" in seed:
        # Legacy sessions carried a stand-alone flag. Actual paired attention
        # ownership is represented by schedule_order and the associated tile.
        seed = {key: value for key, value in seed.items() if key != "persistent"}
    if matrix and not split and int(seed.get("split_k") or 1) > 1:
        # Keep a legacy trial intact while projecting its descendants onto
        # the currently implemented emitter family.
        seed = {**seed, "split_k": 1}
    fields: dict[tuning.Parameter, tuple[str, str]] = {
        tuning.Parameter.ROWS: ("BLOCK_M", "bm") if matrix else ("Br", "br"),
        tuning.Parameter.COLUMNS: ("BLOCK_N", "bn") if matrix else ("Bc", "bc"),
        tuning.Parameter.STAGES: ("num_stages", "st"),
        tuning.Parameter.WARPS: ("num_warps", "nw"),
        tuning.Parameter.SPLITS: ("split_k", "sk") if matrix else ("split_kv", "skv"),
        tuning.Parameter.REGISTERS: ("max_regs_per_thread", "reg"),
        tuning.Parameter.PERSISTENT: ("persistent", "persistent"),
        tuning.Parameter.FAST_MATH: ("fast_math_sfu", "fast_sfu"),
    }
    tiles = policy.tiles if matrix else policy.attention_tiles
    axes = tiles, policy.warps, policy.stages, policy.split_k
    if family == "reduction" or "derive" in axes:
        yield from _schedule_moves(family, seed, dev, dtype, shape)
    ceiling: int = _register_budget({})
    grants: tuple[int, ...] = policy.register_budgets(
        dev.constraint_ir(), seed.get("num_warps")
    )
    # A query may request 255 words on a device which grants at most 64.
    # Search from the actual team limit instead of proposing the same binary.
    register_seed: int = _register_budget(seed)
    if winner.get("backend") == seed["backend"] and winner.get("maxnreg"):
        register_seed = min(register_seed, int(winner["maxnreg"]))
    moves: list[tuple[tuning.Parameter, int, bool]] = tuning.neighbors(
        _family_enum(family),
        _knobs_tuple(family, {**seed, "max_regs_per_thread": register_seed}),
        (
            () if tiles == "derive" else tiles,
            () if policy.warps == "derive" else policy.warps,
            () if policy.stages == "derive" else policy.stages,
            () if policy.split_k == "derive" or not split else policy.split_k,
            tuple(grant for grant in grants if grant <= ceiling),
        ),
    )
    for knob, value, reset in moves:
        if knob == tuning.Parameter.PERSISTENT and (
            seed["backend"] == "cuda" or family == "attention"
        ):
            # Neither the scalar CUDA strip nor attention has this switch.
            continue
        if family == "reduction" and knob not in (
            tuning.Parameter.REGISTERS,
            tuning.Parameter.FAST_MATH,
        ):
            # Warps and vectorization come from complete row panels. There is
            # no persistent implementation of the two-grid handoff.
            continue
        name, tag = fields[knob]
        flag: bool = knob in (tuning.Parameter.PERSISTENT, tuning.Parameter.FAST_MATH)
        configuration: dict[str, Any] = {**seed, name: bool(value) if flag else value}
        if reset:
            if knob == tuning.Parameter.SPLITS:
                configuration["persistent"] = False
            else:
                configuration["split_k"] = 1
        if family == "reduction":
            configuration = _row_config(configuration, configuration)
        yield tag if flag else f"{tag}{value}", configuration


def _family_enum(family: str) -> tuning.Family:
    if family in ("gemm", "fused_mlp", "moe"):
        return tuning.Family.PRODUCTS
    if family == "attention":
        return tuning.Family.ATTENTION
    return tuning.Family.OTHER


def _knobs_tuple(
    family: str, cfg: Mapping[str, Any]
) -> tuple[int, int, int, int, int, int, bool, bool]:
    matrix: bool = family in ("gemm", "fused_mlp", "moe")
    row_k, col_k, split_k = (
        ("BLOCK_M", "BLOCK_N", "split_k") if matrix else ("Br", "Bc", "split_kv")
    )
    default_tile: int = 128 if matrix else 64
    return (
        int(cfg.get(row_k) or default_tile),
        int(cfg.get(col_k) or default_tile),
        int(cfg.get("num_warps") or 4),
        int(cfg.get("num_stages") or 2),
        int(cfg.get(split_k) or 1),
        _register_budget(cfg),
        bool(cfg.get("persistent")),
        bool(cfg.get("fast_math_sfu")),
    )


def merge_configs(
    family: str,
    ancestor: Mapping[str, Any],
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    prefer_left: bool = True,
) -> dict[str, Any]:
    """Three-way configuration merge relative to a common ancestor, preserving hardware invariants."""
    matrix: bool = family in ("gemm", "fused_mlp", "moe")
    row_k, col_k, split_k = (
        ("BLOCK_M", "BLOCK_N", "split_k") if matrix else ("Br", "Bc", "split_kv")
    )
    rows, cols, warps, stages, splits, regs, persistent, fast_math = (
        tuning.three_way_merge(
            _family_enum(family),
            _knobs_tuple(family, ancestor),
            _knobs_tuple(family, left),
            _knobs_tuple(family, right),
            prefer_left,
        )
    )
    merged: dict[str, Any] = {}
    all_keys: set[str] = (set(ancestor) | set(left) | set(right)) & set(
        _CONFIG_SIG_KEYS
    )
    all_keys.discard("strategy")
    for key in sorted(all_keys):
        a = ancestor.get(key)
        l = left.get(key)
        r = right.get(key)
        if l == r:
            val = l
        elif l == a:
            val = r
        elif r == a:
            val = l
        else:
            val = l if prefer_left else r
        if val is not None:
            merged[key] = val

    # Apply native-validated hardware knobs (including persistent/split_k mutual exclusion).
    if row_k in left or row_k in right or row_k in ancestor:
        merged[row_k] = rows
    if col_k in left or col_k in right or col_k in ancestor:
        merged[col_k] = cols
    merged["num_warps"] = warps
    merged["num_stages"] = stages
    if split_k in left or split_k in right or split_k in ancestor or splits > 1:
        merged[split_k] = splits
    if "max_regs_per_thread" in merged:
        merged["max_regs_per_thread"] = regs
    if family == "attention":
        merged.pop("persistent", None)
    elif persistent or "persistent" in left or "persistent" in right:
        merged["persistent"] = persistent
    if fast_math or "fast_math_sfu" in left or "fast_math_sfu" in right:
        merged["fast_math_sfu"] = fast_math
    workspace: int | None = _workspace_ceiling(ancestor, left, right)
    if workspace is not None:
        merged["max_workspace_bytes"] = workspace
    merged["strategy"] = "pareto_three_way_merge"
    if family == "reduction":
        # Pick an entire owner's geometry instead of merging dependent axes
        # independently (e.g. split count from one and chunk from the other).
        source: Mapping[str, Any] = left if prefer_left else right
        if schedule_coordinates(source) == schedule_coordinates(ancestor):
            source = right if prefer_left else left
        return _row_config(merged, source)
    return merged


def _materialize_candidate(
    fam: str,
    spec: Mapping[str, Any],
    dev: GPU,
    cap: ArchCapability,
    dtype: str,
    shape_kw: Mapping[str, Any],
    fit: tuning.Forecast,
    pending: Pending,
    cfg: dict[str, Any],
    *,
    cid: str,
    parent_id: str,
    strategy: str,
    extra: Mapping[str, Any],
) -> dict[str, Any] | None:
    eff_backend: str = (
        str(cfg.get("backend", "triton"))
        if cfg.get("backend") in ("triton", "cuda")
        else "triton"
    )
    cfg = {**cfg, "backend": eff_backend}
    eff_dt: str = str(cfg.get("dtype") or dtype)
    if int(cfg.get("split_k") or 1) > 1 and not _allows_split_k(fam, cfg, shape_kw):
        return None
    try:
        sc: dict[str, Any] = _synthesize_scaffold_with_overrides(
            fam,
            dev,
            dtype=eff_dt,
            backend=eff_backend,
            include_launch_wrapper=True,
            config_overrides=cfg,
            fallback_dtype=dtype,
            **shape_kw,
        )
    except ValueError:
        return None
    if (
        sc["launch_plan"] is None
        or sc.get("override_in_domain") is False
        or sc.get("cuda", {}).get("requires_device_body")
    ):
        return None
    code: str = sc["code"]
    if eff_backend == "triton":
        try:
            ast.parse(code)
        except SyntaxError:
            return None
    bs: dict[str, Any] = sc["schedule_summary"]
    lp: dict[str, Any] = sc["launch_plan"]
    if fam == "reduction":
        if not _allowed_row_team(bs):
            return None
        cfg = _row_config(cfg, bs)
        cfg["launch_mode"] = lp["recommended_regime"]
    pred_wall, smem_kb, regs, feats = _estimate_neighbor_metrics(
        fam,
        spec,
        dev,
        cap,
        eff_dt,
        bs,
        lp,
        cfg,
        float(lp["recommended_wall_us"]),
    )
    if sc.get("override_in_domain"):
        # The surrogate predicts performance; exact admission and its resource
        # footprint belong to the same window that supplied the geometry.
        smem_kb = sc["override_resources"]["shared_bytes"] / 1024
        regs = sc["override_resources"]["registers"]
    entry: dict[str, Any] = {
        "candidate_id": cid,
        "parent_id": parent_id,
        "strategy": strategy,
        "backend": eff_backend,
        "launch_mode": str(cfg.get("launch_mode") or lp["recommended_regime"]),
        "predicted_wall_us": round(pred_wall, 4),
        "smem_kb": smem_kb,
        **_workspace_fields(sc, spec, cfg),
        "regs_per_thread": regs,
        "requested_max_regs": sc["requested_max_regs"],
        "maxnreg": sc["maxnreg"],
        "stability": check_algebraic_stability("direct", _safe_stability_dtype(eff_dt)),
        "ast_valid": True,
        "static_audit": sc["static_audit"],
        "config": cfg,
        "config_signature": _config_signature(cfg),
        "code": code,
        "status": "pending",
        **extra,
    }
    if "cuda" in sc:
        entry["cuda"] = sc["cuda"]
    _attach_physical_features(entry, *feats)
    entry["calibrated_pred_us"] = fit.predict(pending.bind(entry))
    return entry


def generate_merged_candidates(
    state: dict[str, Any], pending: Pending, max_to_add: int, dev: GPU
) -> list[dict[str, Any]]:
    """Synthesize common-ancestor 3-way merges across complementary Pareto frontier winners."""
    if max_to_add <= 0:
        return []
    spec: dict[str, Any] = state.get("spec") or {}
    if str(spec.get("mode", "")).strip().lower() != "family":
        return []
    frontier: Mapping[str, Any] = state.get("pareto_frontier") or {}
    pairs: list[Mapping[str, Any]] = list(frontier.get("merge_pairs") or [])
    if not pairs:
        return []
    cands: dict[str, dict[str, Any]] = state.get("candidates") or {}
    cap: ArchCapability = get_arch_capability(dev)
    fam: str = str(spec["family"]).strip().lower()
    dtype: str = str(state["dtype"])
    shape_kw: dict[str, Any] = {k: v for k, v in spec.items() if k in _SCAFFOLD_KWARGS}
    fit: tuning.Forecast = pending.forecast
    rnd: int = int(state.get("round", 0))

    # Fallback root ancestor when two initial portfolio roots are complementary Pareto winners.
    default_root_id: str = ""
    default_root_cfg: Mapping[str, Any] = {}
    for root_id, row in cands.items():
        if not row.get("parent_id") and row.get("backend") in ("triton", "cuda"):
            default_root_id = root_id
            default_root_cfg = row.get("config") or {}
            break

    seen_sigs: set[str] = set(state.get("seen_signatures") or [])
    seen_phys: set[str] = {
        _physical_config_signature(c.get("config") or {}) for c in cands.values()
    }
    valid_merges: list[dict[str, Any]] = []
    idx: int = 0
    for pair in pairs:
        left_id: str = str(pair.get("left_id") or "")
        right_id: str = str(pair.get("right_id") or "")
        anc_id: str = str(pair.get("ancestor_id") or "")
        left_row = cands.get(left_id)
        right_row = cands.get(right_id)
        if not left_row or not right_row:
            continue
        if left_row.get("backend") not in ("triton", "cuda") or right_row.get(
            "backend"
        ) not in (
            "triton",
            "cuda",
        ):
            continue
        anc_row = cands.get(anc_id) if anc_id else None
        if anc_row and anc_row.get("backend") in ("triton", "cuda"):
            anc_cfg: Mapping[str, Any] = anc_row.get("config") or {}
            resolved_anc: str = anc_id
        else:
            anc_cfg = default_root_cfg
            resolved_anc = default_root_id
        left_cfg: Mapping[str, Any] = left_row.get("config") or {}
        right_cfg: Mapping[str, Any] = right_row.get("config") or {}
        left_faster: bool = float(left_row.get("measured_us") or 1e18) <= float(
            right_row.get("measured_us") or 1e18
        )
        for prefer_left in (left_faster, not left_faster):
            merged_cfg: dict[str, Any] = merge_configs(
                fam, anc_cfg, left_cfg, right_cfg, prefer_left=prefer_left
            )
            sig: str = _config_signature(merged_cfg)
            psig: str = _physical_config_signature(merged_cfg)
            if sig in seen_sigs or psig in seen_phys:
                continue
            idx += 1
            cid: str = f"mrg_r{rnd}_{idx}"
            while cid in cands or any(m["candidate_id"] == cid for m in valid_merges):
                idx += 1
                cid = f"mrg_r{rnd}_{idx}"
            entry = _materialize_candidate(
                fam,
                spec,
                dev,
                cap,
                dtype,
                shape_kw,
                fit,
                pending,
                merged_cfg,
                cid=cid,
                parent_id=left_id if prefer_left else right_id,
                strategy=f"pareto_merge_{left_id}_x_{right_id}",
                extra={
                    "merge_parents": [left_id, right_id],
                    "merge_ancestor": resolved_anc,
                    "merge_left_wins": list(pair.get("left_wins") or []),
                    "merge_right_wins": list(pair.get("right_wins") or []),
                },
            )
            if entry is None:
                continue
            if fam == "reduction":
                sig = entry["config_signature"]
                psig = _physical_config_signature(entry["config"])
                if sig in seen_sigs or psig in seen_phys:
                    continue
            valid_merges.append(entry)
            seen_sigs.add(sig)
            seen_phys.add(psig)
    return _select_neighbors(valid_merges, dev, max_to_add)


def generate_neighbors(
    state: dict[str, Any], pending: Pending, max_to_add: int, dev: GPU
) -> list[dict[str, Any]]:
    """Materialize feasible neighbors without committing to the persisted catalog."""
    if max_to_add <= 0:
        return []
    fit: tuning.Forecast = pending.forecast
    spec: dict[str, Any] = state.get("spec") or {}
    if str(spec.get("mode", "")).strip().lower() != "family":
        return []
    best_id: str | None = state.get("best_candidate_id")
    cands: dict[str, dict[str, Any]] = state.get("candidates") or {}
    if not best_id or best_id not in cands:
        return []

    cap: ArchCapability = get_arch_capability(dev)
    fam: str = str(spec["family"]).strip().lower()
    dtype: str = str(state["dtype"])
    shape_kw: dict[str, Any] = {k: v for k, v in spec.items() if k in _SCAFFOLD_KWARGS}

    pareto_ids: list[str] = list(
        (state.get("pareto_frontier") or {}).get("pareto_ids") or []
    )
    seed_ids: list[str] = [best_id]
    for pid in pareto_ids:
        if pid in cands and pid not in seed_ids:
            seed_ids.append(pid)

    seen_sigs: set[str] = set(state.get("seen_signatures") or [])
    seen_phys: set[str] = {
        _physical_config_signature(c.get("config") or {}) for c in cands.values()
    }
    valid_neighbors: list[dict[str, Any]] = []
    rnd: int = int(state.get("round", 0))

    for seed_id in seed_ids:
        winner: dict[str, Any] = cands[seed_id]
        if winner.get("requires_external_implementation"):
            continue
        win_cfg: dict[str, Any] = dict(winner.get("config") or {})
        seed_cfg: dict[str, Any] = dict(win_cfg)
        # If winner is pytorch_eager, seed hardware knobs from best Triton candidate if available
        if str(seed_cfg.get("backend", "")) not in ("triton", "cuda"):
            if seed_id != best_id:
                continue
            triton_cands: list[dict[str, Any]] = [
                c for c in cands.values() if c.get("backend") == "triton"
            ]
            if triton_cands:
                triton_cands.sort(
                    key=lambda c: float(
                        c.get("measured_us") or c.get("predicted_wall_us") or 1e18
                    )
                )
                seed_cfg = dict(triton_cands[0].get("config") or {})
            else:
                seed_cfg = {
                    "strategy": "solver_optimal_triton",
                    "backend": "triton",
                    "launch_mode": "cuda_graph_capture",
                    "fp32_accum": True,
                }

        eff_backend: str = (
            str(seed_cfg.get("backend", "triton"))
            if seed_cfg.get("backend") in ("triton", "cuda")
            else "triton"
        )
        seed_cfg["backend"] = eff_backend

        for tag, nb_cfg in _moves(fam, seed_cfg, winner, dev, dtype, shape_kw):
            sig: str = _config_signature(nb_cfg)
            psig: str = _physical_config_signature(nb_cfg)
            if sig in seen_sigs or psig in seen_phys:
                continue
            cid: str = f"nbr_r{rnd}_{tag}"
            suffix: int = 1
            while cid in cands or any(
                n["candidate_id"] == cid for n in valid_neighbors
            ):
                suffix += 1
                cid = f"nbr_r{rnd}_{tag}_{suffix}"
            nb_entry = _materialize_candidate(
                fam,
                spec,
                dev,
                cap,
                dtype,
                shape_kw,
                fit,
                pending,
                nb_cfg,
                cid=cid,
                parent_id=seed_id,
                strategy=f"surrogate_neighbor_{tag}",
                extra={"explored_from": seed_id, "neighbor_move": tag},
            )
            if nb_entry is None:
                continue
            if fam == "reduction":
                sig = nb_entry["config_signature"]
                psig = _physical_config_signature(nb_entry["config"])
                if sig in seen_sigs or psig in seen_phys:
                    continue
            valid_neighbors.append(nb_entry)
            seen_sigs.add(sig)
            seen_phys.add(psig)
    return _select_neighbors(valid_neighbors, dev, max_to_add)
