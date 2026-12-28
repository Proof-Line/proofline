"""Proofline verify-ptx command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU

from proofline.commands.inspection import (
    add_region,
    print_region,
    region_args,
    triton_target,
)
from proofline.commands.options import CommandParser, add_physical_target
from proofline.host.analysis import _parse_single_gpu_spec


def resolve_ptx_arch(arch: str | None, *, command: str) -> str | None:
    """Keep raw SM targets precise; the PTX source can also declare its own target."""
    if arch is None or re.fullmatch(r"sm_?[0-9]+[a-z]?", arch.strip(), re.IGNORECASE):
        return arch

    gpu: GPU = _parse_single_gpu_spec(arch, command=command)
    return gpu.arch if gpu.arch.startswith("sm") else arch


def bind_ptx_arch(
    arch: str | None, binding: dict[str, Any], *, command: str
) -> str | None:
    """Retain the specific deployment profile when mapping a semantic site."""
    if arch and not re.fullmatch(r"sm_?[0-9]+[a-z]?", arch.strip(), re.IGNORECASE):
        binding["constraints"] = _parse_single_gpu_spec(
            arch, command=command
        ).constraint_ir()
        return None
    return resolve_ptx_arch(arch, command=command)


def resolve_triton_gpu(arch: str | None, *, command: str) -> str | GPU | None:
    """Triton verification needs a device rather than an instruction-set target."""
    if arch is None:
        return None
    from proofline.evidence.ptx_policy import preferred_device
    from proofline.hardware.devices import GPU_PRESETS

    key: str = arch.strip().lower()
    spec: str | None = (
        preferred_device(key) if re.fullmatch(r"sm_?[0-9]+[a-z]?", key) else None
    )
    if spec is None:
        spec = key if key in GPU_PRESETS else arch
    # Preserve stable preset keys for extensions. A measured profile path
    # must be consumed once, before importing or executing a user kernel.
    return (
        spec if spec in GPU_PRESETS else _parse_single_gpu_spec(spec, command=command)
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="verify_ptx",
        prog="proofline verify-ptx",
        description="Static/symbolic PTX & Triton kernel verification (HB/sync/race/deadlock, Z3 bounds, FP round-off).",
    )
    p.add_argument(
        "target", help="'.ptx' file path OR 'file.py:triton_kernel' / 'module:kernel'"
    )
    add_region(p)
    p.add_argument("--grid", help="Triton launch grid dimensions")
    p.add_argument("--block", help="Triton launch metadata, e.g. BLOCK_SIZE=256")
    add_physical_target(p, "--arch")
    p.add_argument("--kernel", help="PTX entry to associate with the selected region")
    p.add_argument(
        "--max-dim",
        type=int,
        setting="max_dim",
        help="Symbolic dimension bound for Z3 index/loop checks",
    )
    p.add_argument(
        "--dtype",
        default=None,
        help="Format for the logical IR region or Triton kernel; PTX operand types remain encoded",
    )
    p.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="Relative numerical specification tolerance",
    )
    p.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Absolute numerical specification tolerance",
    )
    p.add_argument(
        "--tol-mode",
        choices=("allclose", "scaled", "equal"),
        default=None,
        help="Tolerance comparison mode",
    )
    p.add_argument(
        "--input-bound",
        type=float,
        setting="input_bound",
        help="Bounded input magnitude [-B, B] for FP error bounds",
    )
    p.add_argument(
        "--no-z3", action="store_true", help="Disable Z3 symbolic offset/loop checks"
    )
    p.add_argument(
        "--perf",
        action="store_true",
        help="Also run static PTX performance/pipeline/spill audit",
    )
    p.add_argument(
        "--ptxas-log",
        default=None,
        help="Optional ptxas --verbose output file for COMPILED register/spill audit",
    )
    p.add_argument("--json", action="store_true", help="Emit strict JSON report")
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on high-severity findings or fail/parse_error status",
    )
    return p.parse_args(argv)


def _cmd_verify_ptx(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    import math
    from pathlib import Path

    from proofline.config import settings
    from proofline.evidence.ptx_verify import (
        _normalize_fp_dtype,
        is_ptx_file_path,
        verify_ptx_kernel,
        verify_triton_kernel,
    )

    if a.max_dim <= 0:
        raise ValueError(f"--max-dim must be > 0, got {a.max_dim}")
    if a.dtype is not None and a.ir is None and a.constraints is None:
        _normalize_fp_dtype(str(a.dtype), "--dtype")
    if not math.isfinite(a.input_bound) or a.input_bound <= 0.0:
        raise ValueError(f"--input-bound must be finite and > 0, got {a.input_bound}")
    if a.rtol is not None and (not math.isfinite(a.rtol) or a.rtol < 0.0):
        raise ValueError(f"--rtol must be finite and >= 0, got {a.rtol}")
    if a.atol is not None and (not math.isfinite(a.atol) or a.atol < 0.0):
        raise ValueError(f"--atol must be finite and >= 0, got {a.atol}")

    spec_tol: dict[str, Any] | None = None
    if a.rtol is not None or a.atol is not None or a.tol_mode is not None:
        spec_tol = {}
        if a.tol_mode is not None:
            spec_tol["mode"] = a.tol_mode
        if a.rtol is not None:
            spec_tol["rtol"] = float(a.rtol)
        if a.atol is not None:
            spec_tol["atol"] = float(a.atol)

    target_str: str = str(a.target).strip()
    if not target_str or "\x00" in target_str:
        raise ValueError(
            "target must be a non-empty '.ptx' path or 'file.py:kernel' spec"
        )

    binding: dict[str, Any] = region_args(a)
    if a.constraints is not None:
        binding["constraints"] = a.constraints
    use_z3: bool = not a.no_z3
    is_ptx_file: bool = is_ptx_file_path(target_str)
    s_ptx: str = target_str.lstrip()
    while True:
        if s_ptx.startswith("/*"):
            end_c: int = s_ptx.find("*/", 2)
            if end_c < 0:
                break
            s_ptx = s_ptx[end_c + 2 :].lstrip()
        elif s_ptx.startswith("//"):
            nl_c: int = s_ptx.find("\n")
            if nl_c < 0:
                s_ptx = ""
                break
            s_ptx = s_ptx[nl_c + 1 :].lstrip()
        else:
            break
    is_raw_ptx: bool = not is_ptx_file and (
        "\n" in target_str
        or "\r" in target_str
        or s_ptx.startswith(
            (".version", ".target", ".entry", ".visible", ".func", ".address_size")
        )
    )
    if is_ptx_file or is_raw_ptx:
        if a.static_source or a.block is not None or a.grid is not None:
            raise ValueError(
                "--static-source, --grid and --block apply to Triton targets"
            )
        if a.dtype is not None and a.ir is None:
            raise ValueError(
                "--dtype is only supported for Triton targets; PTX instructions encode operand types directly"
            )
        if is_ptx_file:
            if not os.path.isfile(target_str):
                raise ValueError(f"PTX file not found: {target_str!r}")
            try:
                ptx_src: str = Path(target_str).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"cannot read PTX file {target_str!r}: {exc}") from exc
        else:
            ptx_src = target_str
        ptx_arch: str | None = bind_ptx_arch(
            a.gpu, binding, command="proofline verify-ptx"
        )
        with (
            contextlib.redirect_stdout(sys.stderr)
            if a.json
            else contextlib.nullcontext()
        ):
            rep: dict[str, Any] = verify_ptx_kernel(
                ptx_src,
                arch=ptx_arch,
                dtype=a.dtype,
                kernel=a.kernel,
                perf=a.perf,
                ptxas_log=a.ptxas_log,
                **binding,
                spec_tol=spec_tol,
                max_dim=a.max_dim,
                use_z3=use_z3,
                input_bound=a.input_bound,
            )
    else:
        if a.kernel is not None:
            raise ValueError(
                "--kernel selects a PTX entry; use file.py:function for Triton"
            )
        if a.perf or a.ptxas_log:
            raise ValueError(
                "--perf and --ptxas-log currently require a '.ptx' file or raw PTX target (not a Python Triton target)"
            )
        from proofline.evidence.triton_launch import parse_blocks, parse_grid

        triton_gpu: str | GPU | None = resolve_triton_gpu(
            a.gpu, command="proofline verify-ptx"
        )
        with (
            contextlib.redirect_stdout(sys.stderr)
            if a.json
            else contextlib.nullcontext()
        ):
            fn: Any = triton_target(target_str, a.static_source)
            triton_dtype: str | None = (
                a.dtype if "ir" in binding else a.dtype or settings("analysis")["dtype"]
            )
            rep = verify_triton_kernel(
                fn,
                dtype=triton_dtype,
                gpu=triton_gpu,
                grid=parse_grid(a.grid) if a.grid is not None else None,
                block_sizes=parse_blocks(a.block) if a.block is not None else None,
                **binding,
                max_dim=a.max_dim,
                use_z3=use_z3,
                spec_tol=spec_tol,
                input_bound=a.input_bound,
            )

    perf_rep: object = rep.get("perf_audit")
    if a.json:
        print(
            json.dumps(rep, indent=2, ensure_ascii=False, default=str, allow_nan=False)
        )
    else:
        status: str = rep.get("status", "unknown")
        arch_lbl: str = (
            rep.get("target_arch")
            or rep.get("arch")
            or rep.get("device")
            or a.gpu
            or "auto"
        )
        findings: list[Any] = []
        seen_f: set[str] = set()
        for item in [*(rep.get("findings") or []), *(rep.get("warnings") or [])]:
            sig: str = (
                json.dumps(item, sort_keys=True, default=str)
                if isinstance(item, dict)
                else repr(item)
            )
            if sig not in seen_f:
                seen_f.add(sig)
                findings.append(item)
        print(
            f"[Verify-PTX] {target_str} (arch={arch_lbl}) | status={status} | "
            f"findings={len(findings)} | z3={'on' if use_z3 else 'off'}"
        )
        print_region(rep)
        for item in findings:
            if isinstance(item, dict):
                sev: str = str(item.get("severity", "info")).upper()
                code: str = str(item.get("code", item.get("bug_class", "CHECK")))
                msg: str = str(item.get("message", item.get("detail", "")))
                print(f"  [{sev} {code}] {msg}")
            else:
                print(f"  - {item}")
        if isinstance(perf_rep, dict):
            print(
                f"[Perf-Audit] arch={perf_rep.get('target_arch')} | kernels={perf_rep.get('n_kernels')} | "
                f"findings={perf_rep.get('n_findings')} (high={perf_rep.get('high_severity_count')})"
            )
            for pf in perf_rep.get("findings") or []:
                print(
                    f"  [{str(pf.get('severity', 'info')).upper()} {pf.get('code')}] {pf.get('message')}"
                )
                if pf.get("fix"):
                    print(f"    Fix: {pf['fix']}")

    if a.strict:
        perf_findings: list[Any] = (
            (perf_rep.get("findings") or []) if isinstance(perf_rep, dict) else []
        )
        findings = [
            *(rep.get("findings") or []),
            *(rep.get("warnings") or []),
            *perf_findings,
        ]
        has_high: bool = any(
            isinstance(f, dict)
            and str(f.get("severity", "")).lower() in ("high", "critical", "error")
            for f in findings
        )
        incomplete: bool = (
            (rep.get("analysis_complete") is False)
            or (
                isinstance(rep.get("ptx_audit"), dict)
                and rep["ptx_audit"].get("analysis_complete") is False
            )
            or any(
                isinstance(k, dict) and k.get("analysis_complete") is False
                for k in (rep.get("kernels") or [])
            )
        )
        if (
            rep.get("status") in ("fail", "parse_error", "inconclusive")
            or has_high
            or incomplete
        ):
            raise SystemExit(1)
