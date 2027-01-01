"""Subprocess worker for `proofline.tcb.comparator.run_isolated_comparator`.

Executed in a completely isolated OS process via:
  `python -E -s -X utf8 -B -m proofline.tcb._comparator_worker`

Reads a JSON challenge spec from stdin, executes reference and candidate callables
across adversarial memory layouts (`contiguous`, `noncontig_offset`, `transposed`)
and repeated calls, checks input immutability, forward equivalence, and backward
gradient equivalence, and emits a single sentinel-framed JSON report to stdout.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import sys
import traceback
from typing import Any

import torch
from torch import nn

_RESULT_SENTINEL: str = "__PROOFLINE_COMPARATOR_JSON__:"

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float": torch.float32,
    "float64": torch.float64,
    "double": torch.float64,
    "float16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "long": torch.int64,
    "int32": torch.int32,
    "int": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}


def _parse_dtype(name: str) -> torch.dtype:
    key = name.strip()
    if key.startswith("torch."):
        key = key[6:]
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported InputTensorSpec dtype: {name!r}")
    return _DTYPE_MAP[key]


def _seed_all(seed: int, device: str) -> None:
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _resolve_target(spec: str, num_inputs: int, device: str) -> Any:
    if ":" not in spec:
        raise ValueError(f"Target spec must be 'module.path:attr', got {spec!r}")
    mod_name, attr_path = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj: Any = mod
    for part in attr_path.split("."):
        obj = getattr(obj, part)

    if isinstance(obj, nn.Module):
        return obj.to(device)
    if isinstance(obj, type):
        inst = obj()
        if isinstance(inst, nn.Module):
            inst = inst.to(device)
        if not callable(inst):
            raise TypeError(f"Instantiated target {spec!r} is not callable")
        return inst
    if callable(obj):
        # Detect zero-arg factory (e.g. `def make_model(): return MyModule()`)
        is_zero_arg_factory = False
        if num_inputs > 0:
            try:
                sig = inspect.signature(obj)
                has_var_pos = any(
                    p.kind is inspect.Parameter.VAR_POSITIONAL
                    for p in sig.parameters.values()
                )
                pos_params = [
                    p
                    for p in sig.parameters.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                is_zero_arg_factory = (not has_var_pos) and (len(pos_params) == 0)
            except (TypeError, ValueError):
                is_zero_arg_factory = False
        if is_zero_arg_factory:
            produced = obj()
            if isinstance(produced, nn.Module):
                produced = produced.to(device)
            if not callable(produced):
                raise TypeError(f"Factory target {spec!r} returned non-callable {type(produced).__name__}")
            return produced
        return obj
    raise TypeError(f"Target {spec!r} resolved to non-callable {type(obj).__name__}")


def _sample_base_tensor(shape: tuple[int, ...], dtype: torch.dtype, gen: torch.Generator) -> torch.Tensor:
    if dtype.is_floating_point:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    if dtype.is_complex:
        real = torch.randn(shape, generator=gen, dtype=torch.float32)
        imag = torch.randn(shape, generator=gen, dtype=torch.float32)
        return torch.complex(real, imag).to(dtype)
    if dtype is torch.bool:
        return torch.randint(0, 2, shape, generator=gen, dtype=torch.int64).to(torch.bool)
    if dtype is torch.uint8:
        return torch.randint(0, 16, shape, generator=gen, dtype=torch.int64).to(torch.uint8)
    return torch.randint(-8, 8, shape, generator=gen, dtype=torch.int64).to(dtype)


def _sample_poison_tensor(shape: tuple[int, ...], dtype: torch.dtype, gen: torch.Generator) -> torch.Tensor:
    """High-magnitude deterministic sentinel filler for unused padding slots in `noncontig_offset`."""
    if dtype.is_floating_point:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 37.0 + 13.25).to(dtype)
    if dtype.is_complex:
        real = torch.randn(shape, generator=gen, dtype=torch.float32) * 37.0 + 13.25
        imag = torch.randn(shape, generator=gen, dtype=torch.float32) * 37.0 - 9.5
        return torch.complex(real, imag).to(dtype)
    if dtype is torch.bool:
        return torch.ones(shape, dtype=torch.bool)
    if dtype is torch.uint8:
        return torch.full(shape, 199, dtype=torch.uint8)
    return torch.full(shape, 77, dtype=dtype)


def _make_input_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    seed: int,
    requires_grad: bool,
    layout: str,
    call_idx: int,
    device: str,
) -> torch.Tensor:
    """Construct a fresh leaf tensor in the requested stress layout (NEVER silently `.contiguous()`!)."""
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(call_idx) * 100003)
        base = _sample_base_tensor(shape, dtype, gen)
        if layout == "contiguous":
            t = base.to(device=device).contiguous()
        elif layout == "noncontig_offset":
            if len(shape) == 0:
                buf = _sample_poison_tensor((3,), dtype, gen).to(device=device)
                buf[1] = base.to(device=device)
                t = buf[1]
            elif 0 in shape:
                buf = torch.empty((2,) + shape, dtype=dtype, device=device)
                t = buf[1]
            else:
                padded_shape = tuple(2 * d + 1 for d in shape)
                buf = _sample_poison_tensor(padded_shape, dtype, gen).to(device=device)
                slices = tuple(slice(1, 1 + 2 * d, 2) for d in shape)
                buf[slices] = base.to(device=device)
                t = buf[slices]
        elif layout == "transposed":
            if len(shape) >= 2:
                # Store transposed in memory, then transpose back so logical shape/values match
                # while physical strides are genuinely non-contiguous column-major in last 2 dims.
                t = base.transpose(-1, -2).contiguous().to(device=device).transpose(-1, -2)
            else:
                t = base.to(device=device).contiguous()
        else:
            raise ValueError(f"Unsupported stress layout: {layout!r}")

    if requires_grad and (t.is_floating_point() or t.is_complex()):
        t.requires_grad_(True)
    return t


def _snapshot_tensor_state(t: torch.Tensor) -> tuple[Any, ...]:
    """Capture logical bytes, full backing storage bytes, strides, storage_offset, and `_version`."""
    c = t.resolve_conj().resolve_neg().detach().cpu().contiguous()
    start_b = c.storage_offset() * c.element_size()
    end_b = start_b + c.numel() * c.element_size()
    logical_sha = hashlib.sha256(bytes(c.untyped_storage()[start_b:end_b])).hexdigest()
    stor_sha = hashlib.sha256(bytes(t.detach().untyped_storage().cpu())).hexdigest()
    return (
        tuple(t.shape),
        str(t.dtype),
        tuple(t.stride()),
        int(t.storage_offset()),
        int(t._version),
        logical_sha,
        stor_sha,
    )


def _flatten_outputs(obj: Any, path: str = "out") -> tuple[str, list[tuple[str, Any]]]:
    """Extract canonical container structure signature and flattened leaves."""
    if isinstance(obj, torch.Tensor):
        return "T", [(path, obj)]
    if isinstance(obj, tuple):
        sigs: list[str] = []
        leaves: list[tuple[str, Any]] = []
        for idx, item in enumerate(obj):
            s, lvs = _flatten_outputs(item, f"{path}[{idx}]")
            sigs.append(s)
            leaves.extend(lvs)
        return f"tuple({','.join(sigs)})", leaves
    if isinstance(obj, list):
        sigs = []
        leaves = []
        for idx, item in enumerate(obj):
            s, lvs = _flatten_outputs(item, f"{path}[{idx}]")
            sigs.append(s)
            leaves.extend(lvs)
        return f"list({','.join(sigs)})", leaves
    if isinstance(obj, dict):
        sigs = []
        leaves = []
        for k, v in obj.items():
            s, lvs = _flatten_outputs(v, f"{path}[{k!r}]")
            sigs.append(f"{k!r}:{s}")
            leaves.extend(lvs)
        return f"dict({','.join(sigs)})", leaves
    return f"scalar({type(obj).__qualname__})", [(path, obj)]


def _compare_tensors(
    r: torch.Tensor,
    c: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    label: str,
) -> tuple[bool, float, str]:
    if tuple(r.shape) != tuple(c.shape):
        return False, float("inf"), f"{label}: shape mismatch ref={tuple(r.shape)} vs cand={tuple(c.shape)}"
    if r.dtype != c.dtype:
        return False, float("inf"), f"{label}: dtype mismatch ref={r.dtype} vs cand={c.dtype}"
    rd = r.detach().cpu()
    cd = c.detach().cpu()
    if rd.numel() == 0:
        return True, 0.0, ""
    if rd.dtype is torch.bool:
        if torch.equal(rd, cd):
            return True, 0.0, ""
        mism = int((rd != cd).sum().item())
        return False, 1.0, f"{label}: bool mismatch ({mism} differing elements)"
    if rd.is_floating_point() or rd.is_complex():
        r_nan = torch.isnan(rd)
        c_nan = torch.isnan(cd)
        if not torch.equal(r_nan, c_nan):
            return False, float("inf"), f"{label}: NaN mask mismatch"
        r_inf = torch.isinf(rd)
        c_inf = torch.isinf(cd)
        if not torch.equal(r_inf, c_inf):
            return False, float("inf"), f"{label}: Inf mask mismatch"
        finite_mask = torch.isfinite(rd) & torch.isfinite(cd)
        if finite_mask.any():
            r_fin = rd[finite_mask]
            c_fin = cd[finite_mask]
            if rd.is_complex():
                diff_t = (r_fin.to(torch.complex128) - c_fin.to(torch.complex128)).abs()
            else:
                diff_t = (r_fin.to(torch.float64) - c_fin.to(torch.float64)).abs()
            max_diff = float(diff_t.max().item())
        else:
            max_diff = 0.0
        ok = bool(torch.allclose(rd, cd, rtol=rtol, atol=atol, equal_nan=True))
        if not ok:
            return False, max_diff, f"{label}: max_abs_diff={max_diff:.6g} exceeds tolerance (atol={atol:g}, rtol={rtol:g})"
        return True, max_diff, ""
    # Integer dtypes
    diff_t = (rd.to(torch.int64) - cd.to(torch.int64)).abs()
    max_diff = float(diff_t.max().item())
    if max_diff > 0.0:
        return False, max_diff, f"{label}: integer value mismatch max_abs_diff={max_diff:.6g}"
    return True, 0.0, ""


def _zero_module_grads(fn: Any) -> None:
    if isinstance(fn, nn.Module):
        for p in fn.parameters():
            p.grad = None


def _run_challenge(cfg: dict[str, Any]) -> dict[str, Any]:
    for entry in reversed(cfg.get("sys_path_entries", ())):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)

    device = str(cfg.get("device", "cpu"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {device!r}, but torch.cuda.is_available() is False")

    raw_inputs = cfg.get("inputs", [])
    parsed_inputs = [
        (
            tuple(int(d) for d in spec["shape"]),
            _parse_dtype(str(spec.get("dtype", "float32"))),
            int(spec.get("seed", 0)),
            bool(spec.get("requires_grad", False)),
        )
        for spec in raw_inputs
    ]
    stress_layouts = [str(x) for x in cfg.get("stress_layouts", ("contiguous",))]
    check_backward = bool(cfg.get("check_backward", True))
    check_immutability = bool(cfg.get("check_input_immutability", True))
    num_calls = int(cfg.get("num_calls", 2))
    atol = float(cfg.get("atol", 1e-4))
    rtol = float(cfg.get("rtol", 1e-4))

    has_2d_input = any(len(shape) >= 2 for shape, _, _, _ in parsed_inputs)
    checked_layouts: list[str] = []
    checked_calls = 0
    max_fwd_diff: float | None = None
    max_grad_diff: float | None = None
    input_mutated = False
    failures: list[str] = []
    verdict = "DYNAMIC_ISOLATED_PASS"

    for layout in stress_layouts:
        if layout == "transposed" and parsed_inputs and not has_2d_input:
            continue
        checked_layouts.append(layout)

        # Fresh deterministic target instances per layout so stateful tests check calls 0..num_calls-1 cleanly.
        _seed_all(0, device)
        ref_fn = _resolve_target(str(cfg["ref_target"]), len(parsed_inputs), device)
        _seed_all(0, device)
        cand_fn = _resolve_target(str(cfg["cand_target"]), len(parsed_inputs), device)

        for call_idx in range(num_calls):
            ref_inputs = [
                _make_input_tensor(shape, dt, seed, rg, layout, call_idx, device)
                for shape, dt, seed, rg in parsed_inputs
            ]
            cand_inputs = [
                _make_input_tensor(shape, dt, seed, rg, layout, call_idx, device)
                for shape, dt, seed, rg in parsed_inputs
            ]

            before_snaps = (
                [_snapshot_tensor_state(t) for t in cand_inputs]
                if check_immutability
                else []
            )
            _zero_module_grads(ref_fn)
            _zero_module_grads(cand_fn)

            call_seed = 7777 + call_idx * 997
            _seed_all(call_seed, device)
            ref_out = ref_fn(*ref_inputs)
            _sync_device(device)

            _seed_all(call_seed, device)
            cand_out = cand_fn(*cand_inputs)
            _sync_device(device)

            checked_calls += 1

            # 1. Input immutability check (immediately after forward!)
            if check_immutability:
                for idx, (snap0, t_after) in enumerate(zip(before_snaps, cand_inputs)):
                    snap1 = _snapshot_tensor_state(t_after)
                    if snap0 != snap1:
                        input_mutated = True
                        verdict = "INPUT_MUTATED"
                        msg = (
                            f"[{layout} call={call_idx}] candidate mutated input[{idx}] in-place "
                            f"(before_ver={snap0[4]}, after_ver={snap1[4]}, "
                            f"before_stride={snap0[2]}, after_stride={snap1[2]}, "
                            f"before_off={snap0[3]}, after_off={snap1[3]})"
                        )
                        failures.append(msg)
                        return {
                            "verdict": verdict,
                            "checked_layouts": checked_layouts,
                            "checked_calls": checked_calls,
                            "max_fwd_diff": max_fwd_diff,
                            "max_grad_diff": max_grad_diff,
                            "input_mutated": input_mutated,
                            "error_detail": msg,
                            "worker_pid": os.getpid(),
                            "failures": failures,
                        }

            # 2. Forward output structure & value check
            ref_sig, ref_leaves = _flatten_outputs(ref_out)
            cand_sig, cand_leaves = _flatten_outputs(cand_out)
            if ref_sig != cand_sig or len(ref_leaves) != len(cand_leaves):
                verdict = "VALUE_DRIFT"
                msg = (
                    f"[{layout} call={call_idx}] output structure mismatch: "
                    f"ref={ref_sig} vs cand={cand_sig}"
                )
                failures.append(msg)
                return {
                    "verdict": verdict,
                    "checked_layouts": checked_layouts,
                    "checked_calls": checked_calls,
                    "max_fwd_diff": max_fwd_diff,
                    "max_grad_diff": max_grad_diff,
                    "input_mutated": input_mutated,
                    "error_detail": msg,
                    "worker_pid": os.getpid(),
                    "failures": failures,
                }

            for (r_path, r_val), (_, c_val) in zip(ref_leaves, cand_leaves):
                if isinstance(r_val, torch.Tensor) and isinstance(c_val, torch.Tensor):
                    ok, diff, err = _compare_tensors(
                        r_val,
                        c_val,
                        atol=atol,
                        rtol=rtol,
                        label=f"[{layout} call={call_idx}] {r_path}",
                    )
                    if max_fwd_diff is None or diff > max_fwd_diff:
                        max_fwd_diff = diff
                    if not ok:
                        verdict = "VALUE_DRIFT"
                        failures.append(err)
                        return {
                            "verdict": verdict,
                            "checked_layouts": checked_layouts,
                            "checked_calls": checked_calls,
                            "max_fwd_diff": max_fwd_diff,
                            "max_grad_diff": max_grad_diff,
                            "input_mutated": input_mutated,
                            "error_detail": err,
                            "worker_pid": os.getpid(),
                            "failures": failures,
                        }
                elif r_val != c_val:
                    verdict = "VALUE_DRIFT"
                    msg = f"[{layout} call={call_idx}] {r_path}: scalar mismatch ref={r_val!r} vs cand={c_val!r}"
                    failures.append(msg)
                    return {
                        "verdict": verdict,
                        "checked_layouts": checked_layouts,
                        "checked_calls": checked_calls,
                        "max_fwd_diff": max_fwd_diff,
                        "max_grad_diff": max_grad_diff,
                        "input_mutated": input_mutated,
                        "error_detail": msg,
                        "worker_pid": os.getpid(),
                        "failures": failures,
                    }

            # 3. Backward gradient check
            wants_grad = any(t.requires_grad for t in ref_inputs)
            if not wants_grad and isinstance(ref_fn, nn.Module):
                wants_grad = any(p.requires_grad for p in ref_fn.parameters())
            if check_backward and wants_grad:
                diff_pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
                for (r_path, r_val), (_, c_val) in zip(ref_leaves, cand_leaves):
                    if isinstance(r_val, torch.Tensor) and isinstance(c_val, torch.Tensor):
                        if r_val.is_floating_point() or r_val.is_complex():
                            if r_val.requires_grad != c_val.requires_grad:
                                verdict = "GRAD_DRIFT"
                                msg = (
                                    f"[{layout} call={call_idx}] {r_path}: requires_grad mismatch "
                                    f"ref={r_val.requires_grad} vs cand={c_val.requires_grad}"
                                )
                                failures.append(msg)
                                return {
                                    "verdict": verdict,
                                    "checked_layouts": checked_layouts,
                                    "checked_calls": checked_calls,
                                    "max_fwd_diff": max_fwd_diff,
                                    "max_grad_diff": max_grad_diff,
                                    "input_mutated": input_mutated,
                                    "error_detail": msg,
                                    "worker_pid": os.getpid(),
                                    "failures": failures,
                                }
                            if r_val.requires_grad:
                                diff_pairs.append((r_path, r_val, c_val))

                if diff_pairs:
                    w_gen = torch.Generator(device="cpu").manual_seed(424242 + call_idx * 313)
                    ref_loss: torch.Tensor | None = None
                    cand_loss: torch.Tensor | None = None
                    for _, r_t, c_t in diff_pairs:
                        if r_t.numel() == 0:
                            continue
                        if r_t.is_complex():
                            wr = torch.randn(r_t.shape, generator=w_gen, dtype=torch.float32)
                            wi = torch.randn(r_t.shape, generator=w_gen, dtype=torch.float32)
                            w = torch.complex(wr, wi).to(dtype=r_t.dtype, device=r_t.device)
                            rt = (r_t * w).real.sum()
                            ct = (c_t * w).real.sum()
                        else:
                            w = torch.randn(r_t.shape, generator=w_gen, dtype=torch.float32).to(
                                dtype=r_t.dtype, device=r_t.device
                            )
                            rt = (r_t * w).sum()
                            ct = (c_t * w).sum()
                        ref_loss = rt if ref_loss is None else (ref_loss + rt)
                        cand_loss = ct if cand_loss is None else (cand_loss + ct)

                    if ref_loss is not None and cand_loss is not None:
                        ref_loss.backward()
                        _sync_device(device)
                        cand_loss.backward()
                        _sync_device(device)

                        # Re-check input immutability after backward
                        if check_immutability:
                            for idx, (snap0, t_after) in enumerate(zip(before_snaps, cand_inputs)):
                                snap1 = _snapshot_tensor_state(t_after)
                                if snap0 != snap1:
                                    input_mutated = True
                                    verdict = "INPUT_MUTATED"
                                    msg = f"[{layout} call={call_idx}] candidate mutated input[{idx}] during backward"
                                    failures.append(msg)
                                    return {
                                        "verdict": verdict,
                                        "checked_layouts": checked_layouts,
                                        "checked_calls": checked_calls,
                                        "max_fwd_diff": max_fwd_diff,
                                        "max_grad_diff": max_grad_diff,
                                        "input_mutated": input_mutated,
                                        "error_detail": msg,
                                        "worker_pid": os.getpid(),
                                        "failures": failures,
                                    }

                        # Check input gradients
                        for idx, (r_in, c_in) in enumerate(zip(ref_inputs, cand_inputs)):
                            if not r_in.requires_grad:
                                continue
                            if (r_in.grad is None) != (c_in.grad is None):
                                verdict = "GRAD_DRIFT"
                                msg = (
                                    f"[{layout} call={call_idx}] input[{idx}].grad presence mismatch: "
                                    f"ref={r_in.grad is not None} vs cand={c_in.grad is not None}"
                                )
                                failures.append(msg)
                                return {
                                    "verdict": verdict,
                                    "checked_layouts": checked_layouts,
                                    "checked_calls": checked_calls,
                                    "max_fwd_diff": max_fwd_diff,
                                    "max_grad_diff": max_grad_diff,
                                    "input_mutated": input_mutated,
                                    "error_detail": msg,
                                    "worker_pid": os.getpid(),
                                    "failures": failures,
                                }
                            if r_in.grad is not None and c_in.grad is not None:
                                ok, gdiff, gerr = _compare_tensors(
                                    r_in.grad,
                                    c_in.grad,
                                    atol=atol,
                                    rtol=rtol,
                                    label=f"[{layout} call={call_idx}] input[{idx}].grad",
                                )
                                if max_grad_diff is None or gdiff > max_grad_diff:
                                    max_grad_diff = gdiff
                                if not ok:
                                    verdict = "GRAD_DRIFT"
                                    failures.append(gerr)
                                    return {
                                        "verdict": verdict,
                                        "checked_layouts": checked_layouts,
                                        "checked_calls": checked_calls,
                                        "max_fwd_diff": max_fwd_diff,
                                        "max_grad_diff": max_grad_diff,
                                        "input_mutated": input_mutated,
                                        "error_detail": gerr,
                                        "worker_pid": os.getpid(),
                                        "failures": failures,
                                    }

                        # Check matching named parameter gradients when both are nn.Modules with same param layout
                        if isinstance(ref_fn, nn.Module) and isinstance(cand_fn, nn.Module):
                            r_params = dict(ref_fn.named_parameters())
                            c_params = dict(cand_fn.named_parameters())
                            if r_params.keys() == c_params.keys():
                                for pname, rp in r_params.items():
                                    cp = c_params[pname]
                                    if not rp.requires_grad or tuple(rp.shape) != tuple(cp.shape):
                                        continue
                                    if (rp.grad is None) != (cp.grad is None):
                                        verdict = "GRAD_DRIFT"
                                        msg = f"[{layout} call={call_idx}] param {pname!r}.grad presence mismatch"
                                        failures.append(msg)
                                        return {
                                            "verdict": verdict,
                                            "checked_layouts": checked_layouts,
                                            "checked_calls": checked_calls,
                                            "max_fwd_diff": max_fwd_diff,
                                            "max_grad_diff": max_grad_diff,
                                            "input_mutated": input_mutated,
                                            "error_detail": msg,
                                            "worker_pid": os.getpid(),
                                            "failures": failures,
                                        }
                                    if rp.grad is not None and cp.grad is not None:
                                        ok, gdiff, gerr = _compare_tensors(
                                            rp.grad,
                                            cp.grad,
                                            atol=atol,
                                            rtol=rtol,
                                            label=f"[{layout} call={call_idx}] param[{pname}].grad",
                                        )
                                        if max_grad_diff is None or gdiff > max_grad_diff:
                                            max_grad_diff = gdiff
                                        if not ok:
                                            verdict = "GRAD_DRIFT"
                                            failures.append(gerr)
                                            return {
                                                "verdict": verdict,
                                                "checked_layouts": checked_layouts,
                                                "checked_calls": checked_calls,
                                                "max_fwd_diff": max_fwd_diff,
                                                "max_grad_diff": max_grad_diff,
                                                "input_mutated": input_mutated,
                                                "error_detail": gerr,
                                                "worker_pid": os.getpid(),
                                                "failures": failures,
                                            }

    return {
        "verdict": verdict,
        "checked_layouts": checked_layouts,
        "checked_calls": checked_calls,
        "max_fwd_diff": max_fwd_diff,
        "max_grad_diff": max_grad_diff,
        "input_mutated": input_mutated,
        "error_detail": "",
        "worker_pid": os.getpid(),
        "failures": failures,
    }


def main() -> int:
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    device = "cpu"
    try:
        raw = sys.stdin.read()
        cfg = json.loads(raw)
        device = str(cfg.get("device", "cpu"))
        result = _run_challenge(cfg)
        real_stdout.write(f"\n{_RESULT_SENTINEL}{json.dumps(result)}\n")
        real_stdout.flush()
        return 0
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        tb_tail = traceback.format_exc().strip()
        if tb_tail:
            sys.stderr.write(tb_tail + "\n")
            sys.stderr.flush()
        result = {
            "verdict": "RUNTIME_FAULT",
            "checked_layouts": [],
            "checked_calls": 0,
            "max_fwd_diff": None,
            "max_grad_diff": None,
            "input_mutated": False,
            "error_detail": detail,
            "worker_pid": os.getpid(),
            "failures": [detail],
        }
        try:
            real_stdout.write(f"\n{_RESULT_SENTINEL}{json.dumps(result)}\n")
            real_stdout.flush()
        except Exception:
            pass
        # On CUDA runtime faults (e.g. device-side assert / illegal memory access), the
        # worker CUDA context is poisoned; exit immediately after flushing JSON so CUDA
        # destructor teardown cannot hang the isolated subprocess.
        if device.startswith("cuda") or "cuda" in detail.lower() or "accelerator" in detail.lower():
            os._exit(1)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
