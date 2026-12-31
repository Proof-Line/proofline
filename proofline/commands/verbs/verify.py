"""Proofline verify command: unified Agent-ready oracle for models, FX rewrites, ops, and PCC certs."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

from proofline.commands.verbs.arguments import (
    _parse_cli_nonempty_str,
    _parse_cli_nonneg_float,
    _parse_cli_pos_int,
    _parse_cli_seed_arg,
)


def _format_model_report(rep: dict[str, Any], label: str) -> str:
    lines = [
        f"[Verify:{label}] passed={rep['passed']} | verdict={rep['verdict']} | "
        f"calls={rep['checked_calls']} (matched_exc={rep.get('matched_exception_calls', 0)}) | "
        f"layouts={','.join(rep.get('layouts_tested', []))}",
    ]
    if rep.get("max_fwd_abs_diff") is not None or rep.get("max_grad_abs_diff") is not None:
        lines.append(
            f"  Diffs        : max_fwd_abs={rep.get('max_fwd_abs_diff')} | "
            f"max_grad_abs={rep.get('max_grad_abs_diff')}"
        )
    if rep.get("first_diverging_op"):
        lines.append(f"  First Op     : {rep['first_diverging_op']}")
    if rep.get("first_failure"):
        ff = rep["first_failure"]
        lines.append(
            f"  First Failure: [{ff.get('layout')}] call={ff.get('call_index')} "
            f"{ff.get('check')}: {ff.get('detail')}"
        )
    lines.append(f"  Next Action  : {rep.get('suggested_action', '')}")
    return "\n".join(lines)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="proofline verify",
        description=(
            "Zero-GPU reliability oracle for AI coding agents: differentially verify candidate models, "
            "FX rewrites, live PyTorch operator contracts, and Proof-Carrying Certificates (pcc-v1)."
        ),
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="action", required=True)

    # 1) proofline verify model <baseline> <candidate> --input ...
    sp_mod = sub.add_parser(
        "model",
        help="Differentially verify baseline vs candidate PyTorch models (values, grads, strides, aliasing, multi-call state)",
        allow_abbrev=False,
    )
    sp_mod.add_argument("baseline", type=_parse_cli_nonempty_str, help="Baseline PyTorch model/callable spec")
    sp_mod.add_argument("candidate", type=_parse_cli_nonempty_str, help="Candidate PyTorch model/callable spec")
    sp_mod.add_argument("--input", action="append", required=True, dest="inputs", metavar="SPEC", help="Input tensor spec")
    sp_mod.add_argument("--dtype", default="fp32", help="Default input dtype (fp32|bf16|fp16)")
    sp_mod.add_argument("--num-calls", type=_parse_cli_pos_int, default=2, help="Consecutive calls to check state drift")
    sp_mod.add_argument("--backward", action="store_true", help="Verify backward input & parameter gradients")
    sp_mod.add_argument("--stress-layouts", action="store_true", help="Test noncontig+offset and 4D channels_last layouts")
    sp_mod.add_argument("--train", action="store_true", help="Run models in training mode (eval_mode=False)")
    sp_mod.add_argument("--check-strides", action=argparse.BooleanOptionalAction, default=True)
    sp_mod.add_argument("--check-aliasing", action=argparse.BooleanOptionalAction, default=True)
    sp_mod.add_argument("--check-state", action=argparse.BooleanOptionalAction, default=True)
    sp_mod.add_argument("--localize", action="store_true", help="Run error locator on value drift to find first diverging op")
    sp_mod.add_argument("--rtol", type=_parse_cli_nonneg_float, default=1e-4)
    sp_mod.add_argument("--atol", type=_parse_cli_nonneg_float, default=1e-4)
    sp_mod.add_argument("--seed", type=_parse_cli_seed_arg, default=42)
    sp_mod.add_argument("--json", action="store_true")

    # 2) proofline verify fx <target> --input ...
    sp_fx = sub.add_parser(
        "fx",
        help="Verify optimize_fx_module equivalence on a single PyTorch model",
        allow_abbrev=False,
    )
    sp_fx.add_argument("target", type=_parse_cli_nonempty_str, help="PyTorch model spec")
    sp_fx.add_argument("--input", action="append", required=True, dest="inputs", metavar="SPEC", help="Input tensor spec")
    sp_fx.add_argument("--dtype", default="fp32")
    sp_fx.add_argument("--semantics", choices=("exact", "algebraic"), default="algebraic")
    sp_fx.add_argument("--rewrite-policy", default=None)
    sp_fx.add_argument("--num-calls", type=_parse_cli_pos_int, default=2)
    sp_fx.add_argument("--backward", action="store_true")
    sp_fx.add_argument("--stress-layouts", action="store_true")
    sp_fx.add_argument("--localize", action="store_true")
    sp_fx.add_argument("--rtol", type=_parse_cli_nonneg_float, default=1e-4)
    sp_fx.add_argument("--atol", type=_parse_cli_nonneg_float, default=1e-4)
    sp_fx.add_argument("--seed", type=_parse_cli_seed_arg, default=42)
    sp_fx.add_argument("--json", action="store_true")

    # 3) proofline verify ops
    sp_ops = sub.add_parser(
        "ops",
        help="Probe live PyTorch operator contracts against Proofline static purity/view/contiguity tables",
        allow_abbrev=False,
    )
    sp_ops.add_argument("--seed", type=_parse_cli_seed_arg, default=0)
    sp_ops.add_argument("--json", action="store_true")

    # 4) proofline verify cert <path>
    sp_cert = sub.add_parser(
        "cert",
        help="Zero-trust verify a pcc-v1 JSON certificate in exact Python rationals (and optional Lean 4)",
        allow_abbrev=False,
    )
    sp_cert.add_argument("path", type=_parse_cli_nonempty_str, help="Certificate JSON file path (or '-' for stdin)")
    sp_cert.add_argument("--lean", action="store_true", help="Also run standalone Lean 4 checker cross-verification")
    sp_cert.add_argument("--lean-exe", default=None, help="Explicit path to lean executable")
    sp_cert.add_argument("--json", action="store_true")

    return p.parse_args(argv)


@contextlib.contextmanager
def _isolated_verify_rng(seed: int) -> Any:
    """Save/restore Python, NumPy, and PyTorch CPU RNG states without importing _native."""
    import random as _random

    import torch

    py_state = _random.getstate()
    torch_state = torch.random.get_rng_state()
    np_mod: Any = None
    np_state: Any = None
    try:
        import numpy as _np

        np_mod = _np
        np_state = _np.random.get_state()
    except Exception:
        pass
    try:
        _random.seed(seed)
        if np_mod is not None:
            np_mod.random.seed(int(seed) % (2**32))
        torch.default_generator.manual_seed(seed)
        yield
    finally:
        _random.setstate(py_state)
        torch.random.set_rng_state(torch_state)
        if np_mod is not None and np_state is not None:
            np_mod.random.set_state(np_state)


def _resolve_torch_dtype(name: str) -> Any:
    import torch

    key = name.strip().lower().removeprefix("torch.")
    table = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp64": torch.float64,
        "float64": torch.float64,
        "double": torch.float64,
        "int64": torch.int64,
        "long": torch.int64,
        "int32": torch.int32,
        "int": torch.int32,
        "int16": torch.int16,
        "int8": torch.int8,
        "uint8": torch.uint8,
        "bool": torch.bool,
    }
    if key not in table:
        raise ValueError(f"Unsupported torch dtype {name!r}")
    return table[key]


def _materialize_cpu_inputs(spec_obj: Any, default_dtype: str) -> Any:
    """Turn parsed tensor shapes or meta tensors into concrete CPU tensors for verification."""
    import torch

    dt = _resolve_torch_dtype(default_dtype)

    def _make_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if dtype.is_floating_point:
            return torch.randn(shape, dtype=dtype, device="cpu")
        if dtype == torch.bool:
            return torch.randint(0, 2, shape, dtype=torch.bool, device="cpu")
        return torch.randint(0, 8, shape, dtype=dtype, device="cpu")

    if isinstance(spec_obj, tuple) and spec_obj and all(isinstance(d, int) and not isinstance(d, bool) for d in spec_obj):
        return _make_tensor(spec_obj, dt)

    def _walk(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            if x.device.type == "meta":
                return _make_tensor(tuple(int(d) for d in x.shape), x.dtype)
            return x.detach().to(device="cpu").clone()
        if isinstance(x, tuple):
            return tuple(_walk(item) for item in x)
        if isinstance(x, list):
            return [_walk(item) for item in x]
        if isinstance(x, dict):
            return {k: _walk(v) for k, v in x.items()}
        return x

    return _walk(spec_obj)


def _load_model_pair(
    baseline: str,
    candidate: str,
    input_spec: str,
    *,
    dtype: str,
    seed: int,
) -> tuple[Any, Any, Any]:
    """Instantiate baseline/candidate PyTorch models and concrete CPU inputs without requiring _native."""
    from proofline.commands.verbs.random_state import _seed_all_rngs_for_init
    from proofline.host.models import _instantiate_model, parse_input_spec

    with _isolated_verify_rng(seed):
        parsed = parse_input_spec(input_spec, default_dtype=dtype)
        inputs = _materialize_cpu_inputs(parsed, dtype)
        _seed_all_rngs_for_init(seed)
        _, ref_mod = _instantiate_model(baseline, meta_init=False)
        _seed_all_rngs_for_init(seed)
        _, cand_mod = _instantiate_model(candidate, meta_init=False)
        return ref_mod, cand_mod, inputs


def _cmd_verify(argv: list[str]) -> None:
    a = _parse_args(argv)
    redirect = contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()

    if a.action == "model":
        from proofline.compiler.op_contract_probe import verify_model_equivalence

        with redirect:
            ref_mod, cand_mod, inputs = _load_model_pair(
                a.baseline,
                a.candidate,
                ";".join(a.inputs),
                dtype=a.dtype,
                seed=a.seed,
            )
            rep = verify_model_equivalence(
                ref_mod,
                cand_mod,
                inputs,
                num_calls=a.num_calls,
                rtol=a.rtol,
                atol=a.atol,
                check_strides=a.check_strides,
                check_data_ptr_independence=a.check_aliasing,
                check_state_parity=a.check_state,
                check_backward=a.backward,
                stress_layouts=a.stress_layouts,
                eval_mode=not a.train,
                localize_on_fail=a.localize,
            )
        payload = rep.to_dict()
        if a.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(_format_model_report(payload, "model"))
        if not rep.passed:
            raise SystemExit(1)
        return

    if a.action == "fx":
        from proofline.commands.verbs.random_state import _seed_all_rngs_for_init
        from proofline.compiler.op_contract_probe import verify_fx_equivalence
        from proofline.host.models import _instantiate_model, parse_input_spec

        with redirect:
            with _isolated_verify_rng(a.seed):
                parsed = parse_input_spec(";".join(a.inputs), default_dtype=a.dtype)
                inputs = _materialize_cpu_inputs(parsed, a.dtype)
                _seed_all_rngs_for_init(a.seed)
                _, model = _instantiate_model(a.target, meta_init=False)
            rep_fx = verify_fx_equivalence(
                model,
                inputs,
                semantics=a.semantics,
                rewrite_policy=a.rewrite_policy,
                num_calls=a.num_calls,
                rtol=a.rtol,
                atol=a.atol,
                check_backward=a.backward,
                stress_layouts=a.stress_layouts,
                localize_on_fail=a.localize,
                allow_all_exceptions=False,
            )
        payload = rep_fx.to_dict()
        if a.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(_format_model_report(payload, f"fx:{a.semantics}"))
        if not rep_fx.passed:
            raise SystemExit(1)
        return

    if a.action == "ops":
        from proofline.compiler.op_contract_probe import probe_torch_op_contracts

        with redirect:
            rep_ops = probe_torch_op_contracts(seed=a.seed)
        payload = rep_ops.to_dict()
        if a.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(
                f"[Verify:ops] torch={payload['torch_version']} | passed={payload['passed']} | "
                f"probed={payload['total_probed']} | skipped={len(payload['skipped_ops'])} | "
                f"violations={len(payload['violations'])}"
            )
            for v in payload["violations"][:10]:
                print(f"  - [{v['category']}] {v['op_name']} ({v['layout_case']}): {v['detail']}")
        if not rep_ops.passed:
            raise SystemExit(1)
        return

    if a.action == "cert":
        from proofline.graph.certificates import verify_certificate, verify_certificate_lean

        raw_text = sys.stdin.read() if a.path == "-" else Path(a.path).read_text(encoding="utf-8")
        with redirect:
            py_res = verify_certificate(raw_text)
            out: dict[str, Any] = {
                "verified": py_res.verified,
                "claim_kind": py_res.claim_kind,
                "python_verified": py_res.verified,
                "checks_passed": list(py_res.checks_passed),
                "failures": list(py_res.failures),
            }
            if a.lean:
                lean_res = verify_certificate_lean(raw_text, lean_exe=a.lean_exe)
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
        if a.json:
            print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(
                f"[Verify:cert] kind={out['claim_kind']} | verified={out['verified']} | "
                f"checks={len(out['checks_passed'])} | failures={len(out['failures'])}"
            )
            for f in out["failures"][:10]:
                print(f"  - {f}")
        if not out["verified"]:
            raise SystemExit(1)
        return

    raise ValueError(f"Unsupported verify action: {a.action!r}")
