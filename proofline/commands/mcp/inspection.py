"""MCP code-to-semantic-site correspondence."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import _req_nonempty_str, _req_strict_int
from proofline.commands.mcp.physical import CONSTRAINTS
from proofline.commands.mcp.schema import _b, _i, _ns
from proofline.commands.mcp.semantic import fields, read
from proofline.config import effective_settings
from proofline.evidence.triton_launch import parse_blocks, parse_grid


IR_DEPENDENCIES: dict[str, list[str]] = {
    key: ["ir"]
    for key in (
        "entry",
        "inputs",
        "members",
        "bindings",
        "batch_size",
        "prompt_len",
        "context_len",
        "region",
    )
}


def properties() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("lint_triton")
    return {
        "static_source": _b(default=False),
        "grid": {
            "type": "array",
            "minItems": 1,
            "items": _i(1),
            "default": list(parse_grid(policy["grid"])),
        },
        "block_sizes": {"type": "object", "additionalProperties": _i(1)},
        **fields("ir", optional=True),
        "constraints": CONSTRAINTS,
        "region": {
            "anyOf": [_i(0), _ns("Site name, function%term, or unique operation")]
        },
        "batch_size": _i(1),
        "prompt_len": _i(1),
        "context_len": _i(1),
    }


def region_args(args: dict[str, Any]) -> dict[str, Any]:
    subject = read(args, "ir")
    if subject is None:
        if any(
            key in args for key in ("region", "batch_size", "prompt_len", "context_len")
        ):
            raise ValueError(
                "Supply ir to select a semantic region or specialize its workload"
            )
        return {}
    result: dict[str, Any] = {"ir": subject}
    if "region" in args:
        result["region"] = (
            _req_nonempty_str(args, "region")
            if isinstance(args["region"], str)
            else _req_strict_int(args, "region", 0, min_val=0)
        )
    for key in ("batch_size", "prompt_len", "context_len"):
        if key in args:
            result[key] = _req_strict_int(args, key, 1, min_val=1)
    return result


def launch(args: dict[str, Any]) -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("lint_triton")
    if "grid" in args:
        raw_grid = args["grid"]
        if not isinstance(raw_grid, list) or len(raw_grid) == 0:
            raise ValueError("'grid' must be a non-empty list of positive integers")
        grid_vals: list[int] = []
        for gx in raw_grid:
            if isinstance(gx, bool) or not isinstance(gx, int) or gx <= 0:
                raise ValueError(
                    f"'grid' entries must be positive integers, got {gx!r}"
                )
            grid_vals.append(gx)
        grid = tuple(grid_vals)
    else:
        grid = parse_grid(policy["grid"])
    if "block_sizes" in args:
        block_sizes = args["block_sizes"]
        if not isinstance(block_sizes, dict):
            raise ValueError(
                "'block_sizes' must be an object mapping block names to positive integers"
            )
        clean_bs: dict[str, int] = {}
        for bk, bv in block_sizes.items():
            if not isinstance(bk, str) or not bk.strip():
                raise ValueError(
                    f"'block_sizes' keys must be non-empty strings, got {bk!r}"
                )
            bk_s = bk.strip()
            if bk_s in clean_bs:
                raise ValueError(
                    f"Duplicate 'block_sizes' key after stripping whitespace: {bk_s!r}"
                )
            if isinstance(bv, bool) or not isinstance(bv, int) or bv <= 0:
                raise ValueError(
                    f"'block_sizes[{bk!r}]' must be a positive integer, got {bv!r}"
                )
            clean_bs[bk_s] = bv
        block_sizes = clean_bs
    else:
        block_sizes = parse_blocks(policy["block"]) or None
    return {"grid": grid, "block_sizes": block_sizes}
