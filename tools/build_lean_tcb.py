"""Cross-platform builder and axiom auditor for Proofline's zero-dep Lean 4 TCB binary.

Compiles `proofs/tcb/DagTcb.lean` and `proofs/tcb/DagTcbCli.lean` into a single
native executable `proofline/bin/proofline-tcb` (or `.exe` on Windows) that has
ZERO runtime dependency on Lean/elan/GMP.

Also mechanically audits `#print axioms` (allowing ONLY Lean's standard core
axioms `{propext, Classical.choice, Quot.sound}` and rejecting `sorryAx` or any
custom axiom) and runs a live framed-protocol self-test on the built binary.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[1]
TCB_SRC_DIR: Path = ROOT / "proofs" / "tcb"
DEFAULT_OUT: Path = (
    ROOT / "proofline" / "bin" / ("proofline-tcb.exe" if sys.platform == "win32" else "proofline-tcb")
)

ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
REQUIRED_THEOREMS: tuple[str, ...] = (
    "Proofline.DagTCB.checkFxDagRewrite_sound",
    "Proofline.DagTCB.checkLinearPackDag_sound",
    "Proofline.DagTCB.checkEpilogueFusion_sound",
    "Proofline.DagTCB.checkGuardedReplay_sound",
    "Proofline.DagTCB.checkMatrixChainReassoc_sound",
    "Proofline.DagTCB.checkRevolveSchedule_sound",
)
_AXIOM_LINE_RE = re.compile(r"^'([^']+)'\s+depends on axioms:\s+\[([^\]]*)\]\s*$")


def _find_lean_toolchain() -> tuple[Path, Path]:
    """Locate `lean` and `leanc` executables via env, PATH, or ~/.elan/toolchains."""
    exe = ".exe" if sys.platform == "win32" else ""
    env_dir = os.environ.get("PROOFLINE_LEAN_BIN")
    if env_dir:
        d = Path(env_dir)
        lean, leanc = d / f"lean{exe}", d / f"leanc{exe}"
        if lean.is_file() and leanc.is_file():
            return lean, leanc

    which_lean = shutil.which("lean")
    which_leanc = shutil.which("leanc")
    if which_lean and which_leanc:
        # Ensure elan proxy actually has a default toolchain configured.
        probe = subprocess.run([which_lean, "--version"], capture_output=True, text=True, check=False)
        if probe.returncode == 0:
            return Path(which_lean), Path(which_leanc)

    elan_home = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan")) / "toolchains"
    if elan_home.is_dir():
        candidates = sorted(elan_home.iterdir(), reverse=True)
        for tc in candidates:
            lean = tc / "bin" / f"lean{exe}"
            leanc = tc / "bin" / f"leanc{exe}"
            if lean.is_file() and leanc.is_file():
                return lean, leanc

    raise FileNotFoundError(
        "Could not locate Lean 4 `lean` and `leanc`. Install via elan or set PROOFLINE_LEAN_BIN."
    )


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _audit_axioms(output: str) -> None:
    seen: dict[str, set[str]] = {}
    for line in output.splitlines():
        m = _AXIOM_LINE_RE.match(line.strip())
        if not m:
            continue
        thm = m.group(1)
        axioms = {tok.strip() for tok in m.group(2).split(",") if tok.strip()}
        seen[thm] = axioms
        disallowed = axioms - ALLOWED_AXIOMS
        if disallowed:
            raise RuntimeError(f"Theorem {thm} uses disallowed axioms: {sorted(disallowed)}")

    missing = [t for t in REQUIRED_THEOREMS if t not in seen]
    if missing:
        raise RuntimeError(f"Axiom audit missed required theorems: {missing}\nRaw output:\n{output}")


def _selftest_binary(binary: Path) -> None:
    # 1. Single-shot ping
    p = subprocess.run([str(binary), "ping"], capture_output=True, text=True, check=False, timeout=10)
    if p.returncode != 0 or not p.stdout.strip().startswith("PONG|"):
        raise RuntimeError(f"Single-shot ping failed: rc={p.returncode} out={p.stdout!r} err={p.stderr!r}")

    # 2. Framed persistent session: ping + valid + invalid + newline injection + invalid UTF-8
    proc = subprocess.Popen(
        [str(binary), "--framed"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send_frame(payload: bytes) -> str:
        hdr = f"{len(payload):08x}:".encode("ascii")
        proc.stdin.write(hdr + payload)
        proc.stdin.flush()
        resp_hdr = proc.stdout.read(9)
        if len(resp_hdr) != 9 or resp_hdr[8:9] != b":":
            raise RuntimeError(f"Malformed response header: {resp_hdr!r}")
        rlen = int(resp_hdr[:8].decode("ascii"), 16)
        body = b""
        while len(body) < rlen:
            chunk = proc.stdout.read(rlen - len(body))
            if not chunk:
                raise RuntimeError("Truncated response body from proofline-tcb")
            body += chunk
        return body.decode("utf-8")

    try:
        assert send_frame(b"ping").startswith("PONG|")
        assert send_frame(b"epilogue|1|bias|fp8_quant|bias,fp8_quant|1").startswith("VERIFIED|")
        assert send_frame(b"epilogue|1|bias,fp8_quant||bias,fp8_quant|1").startswith("REJECTED|")
        # Algorithm 5: Matrix-chain reassociation (256x16 @ 16x256 @ 256x16)
        assert send_frame(b"matrix_chain|256,16,256,16|0,1,*,2,*|0,1,2,*,*").startswith("VERIFIED|")
        assert send_frame(b"matrix_chain|256,16,256,16|0,1,2,*,*|0,1,*,2,*").startswith("REJECTED|")
        # Algorithm 6: Revolve recurrent checkpoint schedule
        g = "NoTorchFunctionMode,NoTorchDispatchMode,NoForwardAD,NoHooks,StepSharedWeights,ZeroClockLeak,NoMutableBuffers"
        assert send_frame(f"revolve_window|16|4|4,8,12|block|{g}".encode("ascii")).startswith("VERIFIED|")
        assert send_frame(f"revolve_window|16|2|4,8,12|block|{g}".encode("ascii")).startswith("REJECTED|")
        # Newline injection inside framed payload must be rejected WITHOUT desyncing stream
        r_nl = send_frame(b"epilogue|1|bias||bias|1\nping")
        assert r_nl.startswith("REJECTED|") and "illegal_newline" in r_nl
        assert send_frame(b"ping").startswith("PONG|")
        # Invalid UTF-8 bytes must be rejected WITHOUT crashing or desyncing stream
        r_utf = send_frame(b"\xff\xfe\x80\x81")
        assert r_utf.startswith("REJECTED|") and "invalid_utf8" in r_utf
        assert send_frame(b"ping").startswith("PONG|")
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)


def build_tcb(output: Path, *, check_axioms: bool = True, selftest: bool = True) -> Path:
    lean, leanc = _find_lean_toolchain()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="proofline_tcb_build_") as td:
        work = Path(td)
        for name in ("DagTcb.lean", "DagTcbCli.lean", "CheckAxioms.lean"):
            shutil.copy2(TCB_SRC_DIR / name, work / name)

        env = os.environ.copy()
        env["LEAN_PATH"] = str(work)

        _run(
            [str(lean), "-R", str(work), "-o", str(work / "DagTcb.olean"), "-c", str(work / "DagTcb.c"), str(work / "DagTcb.lean")],
            cwd=work,
            env=env,
        )
        _run(
            [str(lean), "-R", str(work), "-o", str(work / "DagTcbCli.olean"), "-c", str(work / "DagTcbCli.c"), str(work / "DagTcbCli.lean")],
            cwd=work,
            env=env,
        )
        if check_axioms:
            ax = _run([str(lean), "-R", str(work), str(work / "CheckAxioms.lean")], cwd=work, env=env)
            _audit_axioms(ax.stdout)

        link_cmd = [str(leanc), "-O2"]
        if sys.platform.startswith("linux"):
            link_cmd.extend(["-Wl,--gc-sections", "-s"])
        elif sys.platform == "darwin":
            link_cmd.extend(["-Wl,-dead_strip"])
        link_cmd.extend([str(work / "DagTcb.c"), str(work / "DagTcbCli.c")])
        link_cmd.extend(["-o", str(output)])
        _run(link_cmd, cwd=work, env=env)

    if sys.platform != "win32":
        output.chmod(0o755)
    if selftest:
        _selftest_binary(output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Destination executable path")
    parser.add_argument("--skip-axioms", action="store_true", help="Skip #print axioms audit")
    parser.add_argument("--skip-selftest", action="store_true", help="Skip framed protocol self-test")
    args = parser.parse_args()
    out = build_tcb(args.output, check_axioms=not args.skip_axioms, selftest=not args.skip_selftest)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"PROOFLINE_TCB_BUILT path={out} size_mb={size_mb:.2f} axioms=verified selftest=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
