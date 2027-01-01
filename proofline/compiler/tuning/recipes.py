"""Analytical strategies are research proposals, not generated implementations."""

from __future__ import annotations

from typing import Any

from proofline.compiler.tuning.search import _config_signature

Record = dict[str, Any]


def recipe(
    candidate_id: str,
    strategy: str,
    launch: str,
    wall_us: float,
    stability: Record,
    basis: Record,
    *,
    coordinates: Record | None = None,
    reasons: tuple[str, ...] = (),
) -> Record:
    """Preserve declared demands without inventing a body, registers or a syntax check."""
    config = {
        **(coordinates or {}),
        "strategy": strategy,
        "backend": "model",
        "launch_mode": launch,
        "requires_external_implementation": True,
    }
    scratch = basis.get("scratch_bytes")
    return {
        "candidate_id": candidate_id,
        "strategy": strategy,
        "backend": config["backend"],
        "launch_mode": launch,
        "requires_external_implementation": True,
        "code": None,
        "predicted_wall_us": wall_us,
        "cost_basis": basis,
        "smem_kb": None if scratch is None else scratch / 1024.0,
        "regs_per_thread": None,
        "stability": stability,
        "config": config,
        "config_signature": _config_signature(config),
        **({"prune_reasons": list(reasons)} if reasons else {}),
    }


def current_recipes(state: Record) -> bool:
    """Older catalogs could issue a different computation as a recipe's winner."""
    if str(state["spec"].get("mode")).strip().lower() not in ("semiring", "egraph"):
        return True
    return all(
        row.get("backend") == "model"
        and row.get("requires_external_implementation") is True
        and row.get("code") is None
        and not row.get("prune_reasons")
        and isinstance(row.get("config"), dict)
        and row["config"].get("backend") == "model"
        and not row["config"].get("entry_point")
        and row["config"].get("requires_external_implementation") is True
        for row in state["candidates"].values()
    )
