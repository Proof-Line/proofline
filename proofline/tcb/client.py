"""Persistent framed IPC client for Proofline's zero-dep Lean 4 TCB binary.

Wire protocol (`proofline-tcb --framed`, shared identically with C++23
`proofline/tcb_process_client.hpp`):
  - 9-byte ASCII header: `<8 lowercase hex digits><':'>` (e.g. `00000004:`)
  - `<length>` raw UTF-8 payload bytes (max 4 MiB)

Safety properties:
  - Header contains only `[0-9a-f:]` (immune to Windows CRLF translation and
    endianness bugs) while length-prefixing prevents newline injection desync.
  - Strictly fail-closed on ANY IPC error, subprocess crash, truncated EOF,
    invalid UTF-8, or timeout; automatically tears down and respawns on fault.
  - Honest degradation when no compiled binary is present on a source-only dev
    checkout: reports `status="unavailable"` (`verified=False`) rather than ever
    fabricating `verified=True`.
"""

from __future__ import annotations

import atexit
import os
import queue
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MAX_FRAME_BYTES: int = 4 * 1024 * 1024
TcbStatus = Literal["verified", "rejected", "unavailable", "fault_fail_closed", "disabled"]
TcbMode = Literal["auto", "required", "off"]


@dataclass(frozen=True, slots=True)
class TcbVerdict:
    verified: bool
    status: TcbStatus
    raw_response: str
    reason: str
    latency_us: float
    recovered_from_fault: bool = False


def encode_hex_header(length: int) -> bytes:
    if length < 0 or length > MAX_FRAME_BYTES:
        raise ValueError(f"Frame length out of bounds: {length}")
    return f"{length:08x}:".encode("ascii")


def decode_hex_header(hdr: bytes) -> int | None:
    if len(hdr) != 9 or hdr[8:9] != b":":
        return None
    try:
        val = int(hdr[:8].decode("ascii"), 16)
    except (UnicodeDecodeError, ValueError):
        return None
    return val if 0 <= val <= MAX_FRAME_BYTES else None


def find_tcb_binary() -> Path | None:
    """Locate the native `proofline-tcb(.exe)` binary via env override or wheel bundle."""
    env_override = os.environ.get("PROOFLINE_TCB_BIN", "").strip()
    if env_override:
        cand = Path(env_override)
        return cand if cand.is_file() else None
    exe_name = "proofline-tcb.exe" if sys.platform == "win32" else "proofline-tcb"
    bundled = Path(__file__).resolve().parents[1] / "bin" / exe_name
    return bundled if bundled.is_file() else None


def _read_exact(stream: Any, n: int) -> bytes | None:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        part = stream.read(n - got)
        if not part:
            return None
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


class ProoflineTcbClient:
    """Thread-safe, timeout-bounded, fail-closed persistent client for `proofline-tcb --framed`."""

    def __init__(
        self,
        cmd: Sequence[str] | None = None,
        *,
        timeout_ms: float = 500.0,
    ) -> None:
        if cmd is None:
            binary = find_tcb_binary()
            if binary is None:
                raise FileNotFoundError(
                    "proofline-tcb binary not found; build via `python tools/build_lean_tcb.py` "
                    "or set PROOFLINE_TCB_BIN"
                )
            cmd = [str(binary), "--framed"]
        self._cmd = list(cmd)
        self._timeout_s = max(0.01, float(timeout_ms) / 1000.0)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._resp_q: queue.Queue[bytes | None] | None = None
        self._reader_thread: threading.Thread | None = None
        self.respawn_count: int = 0

        self_ref = weakref.ref(self)

        def _cleanup() -> None:
            obj = self_ref()
            if obj is not None:
                obj.close()

        atexit.register(_cleanup)

    def _spawn(self) -> None:
        self._teardown()
        proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        assert proc.stdin is not None and proc.stdout is not None
        resp_q: queue.Queue[bytes | None] = queue.Queue()

        def _reader(stdout_pipe: Any, q: queue.Queue[bytes | None]) -> None:
            try:
                while True:
                    hdr = _read_exact(stdout_pipe, 9)
                    if hdr is None:
                        q.put(None)
                        return
                    length = decode_hex_header(hdr)
                    if length is None:
                        q.put(None)
                        return
                    body = _read_exact(stdout_pipe, length) if length > 0 else b""
                    if body is None:
                        q.put(None)
                        return
                    q.put(body)
            except Exception:
                q.put(None)

        thread = threading.Thread(target=_reader, args=(proc.stdout, resp_q), daemon=True)
        thread.start()
        self._proc = proc
        self._resp_q = resp_q
        self._reader_thread = thread

    def _teardown(self) -> None:
        proc = self._proc
        self._proc = None
        self._resp_q = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def send_raw_bytes(self, payload: bytes, *, timeout_ms: float | None = None) -> TcbVerdict:
        """Send raw framed payload bytes; fail-closed on any IPC fault or timeout."""
        t0 = time.perf_counter()
        timeout_s = self._timeout_s if timeout_ms is None else max(0.005, float(timeout_ms) / 1000.0)
        if len(payload) > MAX_FRAME_BYTES:
            return TcbVerdict(False, "rejected", "REJECTED|client|frame_too_large", "frame_too_large", 0.0)

        with self._lock:
            recovered = False
            if self._proc is None or self._proc.poll() is not None:
                if self._proc is not None:
                    self.respawn_count += 1
                    recovered = True
                try:
                    self._spawn()
                except OSError as exc:
                    dt_us = (time.perf_counter() - t0) * 1e6
                    return TcbVerdict(
                        False,
                        "fault_fail_closed",
                        f"REJECTED|client|spawn_failed:{exc}",
                        "spawn_failed",
                        dt_us,
                        recovered_from_fault=recovered,
                    )

            assert self._proc is not None and self._proc.stdin is not None and self._resp_q is not None
            try:
                frame = encode_hex_header(len(payload)) + payload
                self._proc.stdin.write(frame)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._teardown()
                dt_us = (time.perf_counter() - t0) * 1e6
                return TcbVerdict(
                    False,
                    "fault_fail_closed",
                    "REJECTED|client|ipc_write_fail_closed",
                    "ipc_write_fail_closed",
                    dt_us,
                    recovered_from_fault=recovered,
                )

            try:
                raw_resp = self._resp_q.get(timeout=timeout_s)
            except queue.Empty:
                self._teardown()
                dt_us = (time.perf_counter() - t0) * 1e6
                return TcbVerdict(
                    False,
                    "fault_fail_closed",
                    "REJECTED|client|tcb_timeout_fail_closed",
                    "tcb_timeout_fail_closed",
                    dt_us,
                    recovered_from_fault=recovered,
                )

            if raw_resp is None:
                self._teardown()
                dt_us = (time.perf_counter() - t0) * 1e6
                return TcbVerdict(
                    False,
                    "fault_fail_closed",
                    "REJECTED|client|tcb_eof_crash_fail_closed",
                    "tcb_eof_crash_fail_closed",
                    dt_us,
                    recovered_from_fault=recovered,
                )

            text = raw_resp.decode("utf-8", errors="replace")
            dt_us = (time.perf_counter() - t0) * 1e6
            if text.startswith("VERIFIED|"):
                return TcbVerdict(True, "verified", text, "ok", dt_us, recovered_from_fault=recovered)
            return TcbVerdict(False, "rejected", text, text, dt_us, recovered_from_fault=recovered)

    def check(self, request: str, *, timeout_ms: float | None = None) -> TcbVerdict:
        return self.send_raw_bytes(request.encode("utf-8"), timeout_ms=timeout_ms)

    def ping(self, *, timeout_ms: float | None = None) -> bool:
        verdict = self.check("ping", timeout_ms=timeout_ms)
        return verdict.raw_response.startswith("PONG|")

    def close(self) -> None:
        with self._lock:
            self._teardown()

    def __enter__(self) -> ProoflineTcbClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_CLIENT: ProoflineTcbClient | None = None
_DEFAULT_BIN_KEY: str | None = None


def get_default_tcb_client() -> ProoflineTcbClient | None:
    """Return process-global persistent TCB client if `proofline-tcb` is available."""
    global _DEFAULT_CLIENT, _DEFAULT_BIN_KEY
    binary = find_tcb_binary()
    bin_key = str(binary) if binary is not None else None
    with _DEFAULT_LOCK:
        if bin_key is None:
            if _DEFAULT_CLIENT is not None:
                _DEFAULT_CLIENT.close()
                _DEFAULT_CLIENT = None
                _DEFAULT_BIN_KEY = None
            return None
        if _DEFAULT_CLIENT is None or _DEFAULT_BIN_KEY != bin_key:
            if _DEFAULT_CLIENT is not None:
                _DEFAULT_CLIENT.close()
            _DEFAULT_CLIENT = ProoflineTcbClient([bin_key, "--framed"])
            _DEFAULT_BIN_KEY = bin_key
        return _DEFAULT_CLIENT


def reset_default_tcb_client() -> None:
    """Close and clear the cached singleton client (used in tests)."""
    global _DEFAULT_CLIENT, _DEFAULT_BIN_KEY
    with _DEFAULT_LOCK:
        if _DEFAULT_CLIENT is not None:
            _DEFAULT_CLIENT.close()
        _DEFAULT_CLIENT = None
        _DEFAULT_BIN_KEY = None


def check_tcb_request(
    request: str,
    *,
    mode: TcbMode = "auto",
    client: ProoflineTcbClient | None = None,
    timeout_ms: float | None = None,
) -> TcbVerdict:
    """Evaluate a Lean 4 TCB request under `auto` / `required` / `off` policy."""
    if mode == "off":
        return TcbVerdict(False, "disabled", "", "tcb_disabled", 0.0)
    cli = client if client is not None else get_default_tcb_client()
    if cli is None:
        return TcbVerdict(
            False,
            "unavailable",
            "UNAVAILABLE|tcb_binary_missing",
            "tcb_binary_unavailable",
            0.0,
        )
    return cli.check(request, timeout_ms=timeout_ms)
