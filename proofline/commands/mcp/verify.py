"""MCP schema and request adapter for proofline_verify (unified Agent soundness oracle)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _INT64_MAX, _OBJ, _act_branch, _b, _i, _n, _ns, _s


def description() -> dict[str, Any]:
    props: dict[str, Any] = {
        "action": _s(
            "Verification oracle mode: 'model' (baseline vs candidate), 'fx' (optimize_fx_module self-check), "
            "'ops' (PyTorch op-contract probe), or 'cert' (pcc-v1 Python/Lean certificate check)",
            enum=["model", "fx", "ops", "cert"],
        ),
        "baseline": _ns("Baseline PyTorch model/callable selector"),
        "candidate": _ns("Candidate PyTorch model/callable selector"),
        "target": _ns("Single PyTorch model selector for FX rewrite verification"),
        "input_spec": _ns("Input tensor spec, e.g. '4,64' or '4,64:bf16;4,64:bf16'"),
        "dtype": _ns("Default input dtype", default="fp32"),
        "semantics": _s("FX rewrite semantics", enum=["exact", "algebraic"], default="algebraic"),
        "rewrite_policy": _ns("Optional named rewrite policy"),
        "num_calls": _i(1, 32, default=2, desc="Consecutive forward calls to catch multi-call state drift"),
        "check_backward": _b("Verify backward input & parameter gradients", default=False),
        "stress_layouts": _b("Also run non-contiguous offset & 4D channels_last stress inputs", default=False),
        "check_strides": _b("Verify output stride & contiguity parity", default=True),
        "check_aliasing": _b("Verify output-output and input-output storage aliasing parity", default=True),
        "check_state": _b("Verify parameter/buffer values and _version deltas", default=True),
        "eval_mode": _b("Run models in eval() mode", default=True),
        "localize_on_fail": _b("Run error locator on value drift to pinpoint first diverging op", default=False),
        "rtol": _n(0.0, default=1e-4),
        "atol": _n(0.0, default=1e-4),
        "seed": _i(0, _INT64_MAX, default=42),
        "include_contiguous": _b(default=True),
        "include_preserve_format": _b(default=True),
        "include_pure": _b(default=True),
        "include_views": _b(default=True),
        "certificate": {
            "anyOf": [_ns("Path to pcc-v1 JSON file or inline JSON text"), _OBJ],
            "description": "pcc-v1 certificate JSON object, JSON string, or file path",
        },
        "verify_lean": _b("Also invoke standalone Lean 4 checker", default=False),
        "lean_exe": _ns("Optional explicit Lean 4 executable path"),
    }
    return {
        "description": (
            "Zero-GPU soundness & equivalence oracle for coding agents: differentially verify candidate "
            "PyTorch models (forward, backward gradients, multi-call state, strides, aliasing, stress layouts), "
            "audit FX rewrites, probe live PyTorch op contracts, or verify pcc-v1 Lean certificates."
        ),
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": ["action"],
            "allOf": [
                _act_branch(
                    "model",
                    props,
                    (
                        "baseline", "candidate", "input_spec", "dtype", "num_calls",
                        "check_backward", "stress_layouts", "check_strides", "check_aliasing",
                        "check_state", "eval_mode", "localize_on_fail", "rtol", "atol", "seed",
                    ),
                    req=("baseline", "candidate", "input_spec"),
                ),
                _act_branch(
                    "fx",
                    props,
                    (
                        "target", "input_spec", "dtype", "semantics", "rewrite_policy",
                        "num_calls", "check_backward", "stress_layouts", "localize_on_fail",
                        "rtol", "atol", "seed",
                    ),
                    req=("target", "input_spec"),
                ),
                _act_branch(
                    "ops",
                    props,
                    ("seed", "include_contiguous", "include_preserve_format", "include_pure", "include_views"),
                ),
                _act_branch(
                    "cert",
                    props,
                    ("certificate", "verify_lean", "lean_exe"),
                    req=("certificate",),
                ),
            ],
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    action = _req_nonempty_str(args, "action")

    if action == "model":
        from proofline.commands.verbs.verify import _load_model_pair
        from proofline.compiler.op_contract_probe import verify_model_equivalence

        baseline = _req_nonempty_str(args, "baseline")
        candidate = _req_nonempty_str(args, "candidate")
        input_spec = _req_nonempty_str(args, "input_spec")
        dtype = _req_nonempty_str(args, "dtype", "fp32")
        seed = _req_strict_int(args, "seed", 42, min_val=0, max_val=_INT64_MAX)
        num_calls = _req_strict_int(args, "num_calls", 2, min_val=1, max_val=32)
        rtol = _req_strict_float(args, "rtol", 1e-4, min_val=0.0)
        atol = _req_strict_float(args, "atol", 1e-4, min_val=0.0)
        ref_mod, cand_mod, inputs = _load_model_pair(baseline, candidate, input_spec, dtype=dtype, seed=seed)
        rep = verify_model_equivalence(
            ref_mod,
            cand_mod,
            inputs,
            num_calls=num_calls,
            rtol=rtol,
            atol=atol,
            check_strides=_req_strict_bool(args, "check_strides", True),
            check_data_ptr_independence=_req_strict_bool(args, "check_aliasing", True),
            check_state_parity=_req_strict_bool(args, "check_state", True),
            check_backward=_req_strict_bool(args, "check_backward", False),
            stress_layouts=_req_strict_bool(args, "stress_layouts", False),
            eval_mode=_req_strict_bool(args, "eval_mode", True),
            localize_on_fail=_req_strict_bool(args, "localize_on_fail", False),
        )
        return rep.to_dict()

    if action == "fx":
        from proofline.commands.verbs.random_state import _seed_all_rngs_for_init
        from proofline.commands.verbs.verify import _isolated_verify_rng, _materialize_cpu_inputs
        from proofline.compiler.op_contract_probe import verify_fx_equivalence
        from proofline.host.models import _instantiate_model, parse_input_spec

        target = _req_nonempty_str(args, "target")
        input_spec = _req_nonempty_str(args, "input_spec")
        dtype = _req_nonempty_str(args, "dtype", "fp32")
        semantics = _req_nonempty_str(args, "semantics", "algebraic")
        if semantics not in ("exact", "algebraic"):
            raise ValueError(f"semantics must be 'exact' or 'algebraic', got {semantics!r}")
        seed = _req_strict_int(args, "seed", 42, min_val=0, max_val=_INT64_MAX)
        num_calls = _req_strict_int(args, "num_calls", 2, min_val=1, max_val=32)
        rtol = _req_strict_float(args, "rtol", 1e-4, min_val=0.0)
        atol = _req_strict_float(args, "atol", 1e-4, min_val=0.0)
        with _isolated_verify_rng(seed):
            parsed = parse_input_spec(input_spec, default_dtype=dtype)
            inputs = _materialize_cpu_inputs(parsed, dtype)
            _seed_all_rngs_for_init(seed)
            _, model = _instantiate_model(target, meta_init=False)
        rep_fx = verify_fx_equivalence(
            model,
            inputs,
            semantics=semantics,
            rewrite_policy=_opt_nonempty_str(args, "rewrite_policy"),
            num_calls=num_calls,
            rtol=rtol,
            atol=atol,
            check_backward=_req_strict_bool(args, "check_backward", False),
            stress_layouts=_req_strict_bool(args, "stress_layouts", False),
            localize_on_fail=_req_strict_bool(args, "localize_on_fail", False),
            allow_all_exceptions=False,
        )
        return rep_fx.to_dict()

    if action == "ops":
        from proofline.compiler.op_contract_probe import probe_torch_op_contracts

        rep_ops = probe_torch_op_contracts(
            seed=_req_strict_int(args, "seed", 0, min_val=0, max_val=_INT64_MAX),
            include_contiguous=_req_strict_bool(args, "include_contiguous", True),
            include_preserve_format=_req_strict_bool(args, "include_preserve_format", True),
            include_pure=_req_strict_bool(args, "include_pure", True),
            include_views=_req_strict_bool(args, "include_views", True),
        )
        return rep_ops.to_dict()

    if action == "cert":
        from proofline.graph.certificates import verify_certificate, verify_certificate_lean

        raw_cert = args.get("certificate")
        cert_input: Any
        if isinstance(raw_cert, dict):
            cert_input = raw_cert
        elif isinstance(raw_cert, str) and raw_cert.strip():
            stripped = raw_cert.strip()
            if stripped.startswith("{"):
                cert_input = json.loads(stripped)
            else:
                cert_input = Path(stripped).read_text(encoding="utf-8")
        else:
            raise ValueError("certificate must be a pcc-v1 JSON object, JSON string, or file path")
        py_res = verify_certificate(cert_input)
        out: dict[str, Any] = {
            "verified": py_res.verified,
            "claim_kind": py_res.claim_kind,
            "python_verified": py_res.verified,
            "checks_passed": list(py_res.checks_passed),
            "failures": list(py_res.failures),
        }
        if _req_strict_bool(args, "verify_lean", False):
            lean_res = verify_certificate_lean(cert_input, lean_exe=_opt_nonempty_str(args, "lean_exe"))
            out.update(
                {
                    "verified": bool(py_res.verified and lean_res.verified),
                    "lean_verified": lean_res.verified,
                    "python_math_verified": lean_res.python_math_verified,
                    "agrees_with_python": lean_res.agrees_with_python,
                    "lean_verdict": lean_res.verdict_line,
                    "lean_exit_code": lean_res.exit_code,
                }
            )
        return out

    raise ValueError(f"Unsupported proofline_verify action={action!r}")
