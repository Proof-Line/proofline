"""MCP schema and request adapter for proofline_discover."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import (
    _materialize_fx_inputs,
    _opt_nonempty_str,
    _opt_strict_bool,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.physical import CONSTRAINTS, EXCLUSIVE_TARGET, selector
from proofline.commands.mcp.schema import _OBJ, _act_branch, _b, _i, _n, _ns, _s
from proofline.commands.mcp.semantic import fields, read
from proofline.config import catalog, effective_settings, settings

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import BoundTarget, SemanticInput

_MONOID_KEYS = (
    "expression",
    "dim_sizes",
    "gpu",
    "dtype",
    "verify_z3",
    "verify_cpu",
    "emit_triton",
    "max_rel_error",
    "input_scale",
    "block_r",
    "block_out",
    "split_axis",
    "emit_backward_remat",
    "out_path",
)


_LINK = {
    **fields("ir", optional=True),
    "region": {"anyOf": [_ns(), _i(0)]},
    "batch_size": _i(1),
    "prompt_len": _i(1),
    "context_len": _i(1),
}
_LITERALS: dict[str, tuple[str, ...]] = {
    "egraph": (
        "preset",
        "batch_tokens",
        "seq_len",
        "hidden_dim",
        "latent_dim",
        "rank",
        "kernel_size",
        "mean_to_std_ratio",
    ),
    "expr": ("expression", "tensors"),
    "einsum": ("equation", "dim_sizes"),
    "monoid": ("expression", "dim_sizes"),
    "semiring": ("kind", "batch", "seq_len", "hidden_dim", "state_dim", "op_kind", "emit_scaffold"),
}


def _branch(
    action: str,
    props: dict[str, Any],
    keys: list[str] | tuple[str, ...] | None = None,
    *,
    req: list[str],
) -> dict[str, Any]:
    selected: dict[str, Any] = {key: props[key] for key in keys} if keys else dict(props)
    selected["constraints"] = CONSTRAINTS
    if action not in _LITERALS:
        return _act_branch(action, selected, req=req)
    return _act_branch(
        action,
        selected | _LINK,
        extra={
            "oneOf": [
                {"required": req, "not": {"anyOf": [{"required": [key]} for key in _LINK]}},
                {
                    "required": ["ir"],
                    "not": {"anyOf": [{"required": [key]} for key in _LITERALS[action]]},
                },
            ]
        },
    )


def _protocol_branch() -> dict[str, Any]:
    from proofline.discovery import protocol

    operands = {
        "choices": {
            "type": "object",
            "description": "Destination labels to exact rational masses summing to one.",
            "minProperties": 1,
            "maxProperties": protocol._MAX_CHOICES,
            "additionalProperties": {"anyOf": [_i(0, 1), _s(pattern=protocol._MASS)]},
        },
        "field": _s(enum=[*protocol._COUNTS, *protocol._SYMBOLS]),
        "equals": {"anyOf": [_i(0, protocol._MAX_HORIZON), _ns(), {"type": "null"}]},
        "count": _i(1, protocol._MAX_HORIZON),
    }
    instructions = [
        {
            "type": "object",
            "required": ["op", *sorted(keys)],
            "properties": {"op": {"const": op}, **{k: operands.get(k, _ns()) for k in sorted(keys)}},
            "additionalProperties": False,
        }
        for op, keys in protocol._FIELDS.items()
    ]
    program = {
        "type": "object",
        "required": ["entry", "blocks"],
        "properties": {
            "entry": _ns(),
            "blocks": {
                "type": "object",
                "minProperties": 1,
                "maxProperties": protocol._MAX_BLOCKS,
                "additionalProperties": {"oneOf": instructions},
            },
        },
        "additionalProperties": False,
    }
    return _act_branch(
        "protocol",
        {
            "candidate": program,
            "reference": program,
            "horizon": _i(0, protocol._MAX_HORIZON),
            "max_steps": _i(1, protocol._MAX_STEPS, default=protocol._DEFAULT_STEPS),
            "max_transitions": _i(1, protocol._MAX_TRANSITIONS, default=protocol._DEFAULT_TRANSITIONS),
            "include_laws": _b(default=False),
        },
        req=["candidate", "reference", "horizon"],
    )


def description() -> dict[str, Any]:
    from proofline.discovery.monoid_policy import POLICIES, MonoidPolicy
    from proofline.discovery.policies import (
        ONLINE_MONOID_OPS,
        SEMIRING_KINDS,
        configured_atomic_dims,
    )

    flags: MonoidPolicy = POLICIES["policy"]
    api: Mapping[str, Any] = settings("discovery_api")
    policy: dict[str, Any] = effective_settings("discover")
    properties: dict[str, Any] = {
        "verify_cpu": _b(default=flags.verify_cpu),
        "emit_triton": _b(),
        "max_rel_error": _n(gt=0.0, desc="Also search approximate alternatives for an exact match"),
        "input_scale": _n(gt=0.0, default=policy["input_scale"]),
        "block_r": _i(1, default=flags.block_r),
        "block_out": _i(1, default=flags.block_out),
        "split_axis": _b(default=flags.split_axis),
        "emit_backward_remat": _b(default=flags.emit_backward_remat),
        "out_path": _ns("Write the generated Triton module for an exact match"),
        "preset": _s("An e-graph catalog template name", enum=list(catalog("egraphs"))),
        "gpu": _ns(default=policy["gpu"]),
        "dtype": _ns(default=policy["dtype"]),
        "eval_mode": _b(default=api["eval_mode"]),
        "verify_numeric": _b(default=api["verify_numeric"]),
        "max_rel_error_budget": _n(gt=0.0, default=policy["max_rel_err"]),
        "batch_tokens": _i(1, default=policy["batch_tokens"]),
        "seq_len": _i(1, default=policy["seq_len"]),
        "hidden_dim": _i(2, default=policy["hidden"]),
        "latent_dim": _i(1, default=policy["latent"]),
        "rank": _i(1, default=policy["rank"]),
        "kernel_size": _i(1, default=policy["kernel_size"]),
        "mean_to_std_ratio": _n(0.0, default=policy["mean_to_std"]),
        "equation": _s(min_len=3, pattern="->"),
        "dim_sizes": {"type": "object", "additionalProperties": _i(1)},
        "atomic_dims": {
            "type": "array",
            "items": _s(min_len=1, max_len=1),
            "default": list(configured_atomic_dims()),
        },
        "verify_z3": _b(default=api["verify_z3"]),
        "emit_code": _b(),
        "search_frontier": _b(default=False),
        "expression": _ns(),
        "tensors": _OBJ,
        "kind": _s(enum=list(SEMIRING_KINDS)),
        "batch": _i(1, default=policy["batch"]),
        "state_dim": _i(1, default=policy["state_dim"]),
        "op_kind": _s(enum=list(ONLINE_MONOID_OPS), default=policy["op_kind"]),
        "emit_scaffold": _b(default=api["emit_scaffold"]),
        "target": _ns(),
        "input_shape": _ns(),
    }

    return {
        "description": (
            "Supply ir and optional region instead of literal inputs for egraph, expr, einsum, monoid or semiring. "
            "For protocol, compare finite stochastic programs (entry and blocks) and check prefix transactions; no GPU. "
            "Theoretical algorithmic discovery & multi-level I/O bounds engine: "
            "discover online reduction laws from indexed expressions and optionally emit Triton ('monoid'), "
            "run Tensor E-Graph equality saturation with GPU cost + FP16/BF16 numerical stability gate ('egraph'), "
            "solve optimal Einsum contraction trees + exact rational Shearer/HBL multi-level Red-Blue Pebble I/O lower bounds & tile ratios ('einsum'), "
            "certify semiring associativity & derive Blelloch O(log T) scan / Chunkwise SSD Dual / online monoid fusion ('semiring'), "
            "or lower algebraic rewrites (MLA absorption, LoRA merge, RMSNorm/LayerNorm affine absorption) on a PyTorch nn.Module with FP32 parity ('fx')."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            **EXCLUSIVE_TARGET,
            "properties": {"action": _s(enum=[*_ACTIONS, "protocol"])},
            "allOf": [
                _protocol_branch(),
                _branch(
                    "monoid",
                    properties | {"verify_z3": _b(default=flags.verify_z3)},
                    _MONOID_KEYS,
                    req=["expression", "dim_sizes"],
                ),
                _branch(
                    "egraph",
                    properties,
                    [
                        "preset",
                        "gpu",
                        "dtype",
                        "eval_mode",
                        "verify_numeric",
                        "max_rel_error_budget",
                        "batch_tokens",
                        "seq_len",
                        "hidden_dim",
                        "latent_dim",
                        "rank",
                        "kernel_size",
                        "mean_to_std_ratio",
                    ],
                    req=["preset"],
                ),
                _branch(
                    "einsum",
                    properties,
                    [
                        "equation", "dim_sizes", "gpu", "dtype", "atomic_dims",
                        "verify_z3", "emit_code", "search_frontier",
                    ],
                    req=["equation", "dim_sizes"],
                ),
                _branch(
                    "expr",
                    properties,
                    [
                        "expression",
                        "tensors",
                        "gpu",
                        "dtype",
                        "eval_mode",
                        "verify_numeric",
                        "max_rel_error_budget",
                    ],
                    req=["expression", "tensors"],
                ),
                _branch(
                    "semiring",
                    {
                        k: properties[k]
                        for k in (
                            "kind",
                            "gpu",
                            "dtype",
                            "batch",
                            "hidden_dim",
                            "state_dim",
                            "op_kind",
                            "emit_scaffold",
                        )
                    }
                    | {
                        "seq_len": _i(2, default=policy["seq_len"]),
                        "hidden_dim": _i(1, default=policy["semiring_hidden"]),
                    },
                    req=["kind"],
                ),
                _branch(
                    "fx",
                    properties,
                    ["target", "input_shape", "gpu", "dtype", "verify_numeric"],
                    req=["target", "input_shape"],
                ),
                _branch(
                    "recurrence_fx",
                    properties,
                    ["target", "input_shape", "gpu", "dtype", "emit_scaffold"],
                    req=["target", "input_shape"],
                ),
            ],
        },
    }


def _monoid(args: dict[str, Any], device: BoundTarget) -> dict[str, Any]:
    from proofline.discovery.monoid_policy import POLICIES, MonoidPolicy
    from proofline.discovery.semantic import _discover_monoid

    policy: dict[str, Any] = effective_settings("discover")
    flags: MonoidPolicy = POLICIES["policy"]

    if not isinstance(args.get("dim_sizes"), dict):
        raise ValueError("proofline_discover(monoid) requires object 'dim_sizes'")
    return _discover_monoid(
        _req_nonempty_str(args, "expression"),
        args["dim_sizes"],
        device,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        max_rel_error=(
            _req_strict_float(args, "max_rel_error", 0.05, min_val=0, exclusive_min=True)
            if "max_rel_error" in args
            else None
        ),
        input_scale=_req_strict_float(
            args, "input_scale", policy["input_scale"], min_val=0, exclusive_min=True
        ),
        verify_z3=_req_strict_bool(args, "verify_z3", flags.verify_z3),
        verify_cpu=_req_strict_bool(args, "verify_cpu", flags.verify_cpu),
        emit_triton=_req_strict_bool(args, "emit_triton", False),
        block_r=_req_strict_int(args, "block_r", 1, min_val=1) if "block_r" in args else None,
        block_out=_req_strict_int(args, "block_out", 1, min_val=1) if "block_out" in args else None,
        split_axis=_req_strict_bool(args, "split_axis", flags.split_axis),
        emit_backward_remat=_req_strict_bool(args, "emit_backward_remat", flags.emit_backward_remat),
        out_path=_opt_nonempty_str(args, "out_path"),
    )


def _egraph(args: dict[str, Any], device: BoundTarget) -> dict[str, Any]:
    from proofline.discovery.alg_discover import discover_egraph_rewrites

    policy: dict[str, Any] = effective_settings("discover")
    return discover_egraph_rewrites(
        _req_nonempty_str(args, "preset"),
        device,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        eval_mode=_opt_strict_bool(args, "eval_mode"),
        verify_numeric=_opt_strict_bool(args, "verify_numeric"),
        max_rel_error_budget=_req_strict_float(
            args, "max_rel_error_budget", policy["max_rel_err"], min_val=0.0, exclusive_min=True
        ),
        batch_tokens=_req_strict_int(args, "batch_tokens", policy["batch_tokens"], min_val=1),
        seq_len=_req_strict_int(args, "seq_len", policy["seq_len"], min_val=1),
        hidden_dim=_req_strict_int(args, "hidden_dim", policy["hidden"], min_val=2),
        latent_dim=_req_strict_int(args, "latent_dim", policy["latent"], min_val=1),
        rank=_req_strict_int(args, "rank", policy["rank"], min_val=1),
        kernel_size=_req_strict_int(args, "kernel_size", policy["kernel_size"], min_val=1),
        mean_to_std_ratio=_req_strict_float(
            args, "mean_to_std_ratio", policy["mean_to_std"], min_val=0.0
        ),
    )


def _atomic_dims(args: dict[str, Any]) -> list[str] | None:
    atoms_raw: list[str] | None = args.get("atomic_dims")
    if "atomic_dims" in args and (
        not isinstance(atoms_raw, list) or not all(isinstance(x, str) and len(x) == 1 for x in atoms_raw)
    ):
        raise ValueError("'atomic_dims' must be a list of single-character strings")
    return atoms_raw


def _einsum(args: dict[str, Any], device: BoundTarget) -> dict[str, Any]:
    from proofline.discovery.contractions import solve_einsum_and_hbl_io

    policy: dict[str, Any] = effective_settings("discover")
    if "dim_sizes" not in args or not isinstance(args["dim_sizes"], dict):
        raise ValueError("proofline_discover(einsum) requires object 'dim_sizes'")
    return solve_einsum_and_hbl_io(
        _req_nonempty_str(args, "equation"),
        args["dim_sizes"],
        device,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        atomic_dims=_atomic_dims(args),
        emit_code=_req_strict_bool(args, "emit_code", False),
        search_frontier=_req_strict_bool(args, "search_frontier", False),
        verify_z3=_opt_strict_bool(args, "verify_z3"),
    )


def _expr(args: dict[str, Any], device: BoundTarget) -> dict[str, Any]:
    from proofline.discovery.alg_discover import discover_egraph_from_expr

    policy: dict[str, Any] = effective_settings("discover")
    if "tensors" not in args or not isinstance(args["tensors"], dict):
        raise ValueError("proofline_discover(expr) requires object 'tensors'")
    return discover_egraph_from_expr(
        _req_nonempty_str(args, "expression"),
        args["tensors"],
        device,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        eval_mode=_opt_strict_bool(args, "eval_mode"),
        verify_numeric=_opt_strict_bool(args, "verify_numeric"),
        max_rel_error_budget=_req_strict_float(
            args, "max_rel_error_budget", policy["max_rel_err"], min_val=0.0, exclusive_min=True
        ),
    )


def _semiring(args: dict[str, Any], device: BoundTarget) -> dict[str, Any]:
    from proofline.discovery.alg_discover import analyze_semiring_and_recurrence

    policy: dict[str, Any] = effective_settings("discover")
    return analyze_semiring_and_recurrence(
        _req_nonempty_str(args, "kind"),
        device,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        batch=_req_strict_int(args, "batch", policy["batch"], min_val=1),
        seq_len=_req_strict_int(args, "seq_len", policy["seq_len"], min_val=2),
        hidden_dim=_req_strict_int(args, "hidden_dim", policy["semiring_hidden"], min_val=1),
        state_dim=_req_strict_int(args, "state_dim", policy["state_dim"], min_val=1),
        op_kind=_req_nonempty_str(args, "op_kind", policy["op_kind"]),
        emit_scaffold=_opt_strict_bool(args, "emit_scaffold"),
    )


def _fx(args: dict[str, Any], device: BoundTarget) -> dict[str, Any]:
    from proofline.cli import _instantiate_model
    from proofline.discovery.alg_discover import (
        detect_recurrence_semiring_in_module,
        discover_fx_rewrites,
    )

    policy: dict[str, Any] = effective_settings("discover")
    act_d: str = _req_nonempty_str(args, "action")
    _lbl, mod = _instantiate_model(_req_nonempty_str(args, "target"), meta_init=False)
    ex_in = _materialize_fx_inputs(_req_nonempty_str(args, "input_shape"))
    dt_d = _req_nonempty_str(args, "dtype", policy["dtype"])
    if act_d == "fx":
        _, rep_fx = discover_fx_rewrites(
            mod, ex_in, device, dtype=dt_d, verify_numeric=_opt_strict_bool(args, "verify_numeric")
        )
        return rep_fx
    return detect_recurrence_semiring_in_module(
        mod, ex_in, device, dtype=dt_d, emit_scaffold=_opt_strict_bool(args, "emit_scaffold")
    )


_ACTIONS: dict[str, Callable[[dict[str, Any], BoundTarget], dict[str, Any]]] = {
    "egraph": _egraph,
    "expr": _expr,
    "einsum": _einsum,
    "semiring": _semiring,
    "fx": _fx,
    "recurrence_fx": _fx,
    "monoid": _monoid,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.discovery.semantic import discover_ir
    from proofline.host.ir import physical

    action: str = _req_nonempty_str(args, "action")
    if action == "protocol":
        from proofline.discovery.protocol import verify_request

        return verify_request({k: v for k, v in args.items() if k != "action"})
    target: str | ConstraintIR = selector(args, effective_settings("discover")["gpu"])
    subject: SemanticInput | None = read(args, "ir")
    if subject is not None:
        conflicts: set[str] = set(args).intersection(_LITERALS[action])
        if conflicts:
            raise ValueError(
                f"Semantic IR supplies the expression and dimensions; remove {sorted(conflicts)}"
            )
        options: dict[str, Any] = {
            k: v
            for k, v in args.items()
            if k not in {"action", "gpu", "constraints", *fields("ir", optional=True)}
        }
        for key in (
            "eval_mode",
            "verify_numeric",
            "verify_z3",
            "verify_cpu",
            "emit_triton",
            "split_axis",
            "emit_backward_remat",
            "emit_code",
            "search_frontier",
        ):
            if key in options:
                options[key] = _req_strict_bool(args, key, False)
        for key in ("dtype", "out_path"):
            if key in options:
                options[key] = _req_nonempty_str(args, key)
        for key in ("block_r", "block_out", "batch_size", "prompt_len", "context_len"):
            if key in options:
                options[key] = _req_strict_int(args, key, 1, min_val=1)
        for key in ("input_scale", "max_rel_error_budget", "max_rel_error"):
            if key in options:
                options[key] = _req_strict_float(args, key, 1.0, min_val=0.0, exclusive_min=True)
        if "atomic_dims" in options:
            _atomic_dims(args)
        return discover_ir(subject, target, action=action, **options)
    if set(args).intersection(_LINK):
        raise ValueError("Region and IR dimensions require an inline Semantic IR")
    with physical(target) as device:
        if device.count != 1:
            raise ValueError("Multi-GPU spec is not supported by single-GPU discover")
        result: dict[str, Any] = _ACTIONS[action](args, device)
        if "constraints" in args:
            result.update(device.identity())
        return result
