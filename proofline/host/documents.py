"""Read JSON inputs and publish complete artifacts for the two compiler IRs."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory


def read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{exc.lineno}:{exc.colno}: {exc.msg}") from exc


def write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_file():
        # A pipe or device (e.g. /dev/stdout) is itself the destination.
        path.write_text(content, encoding="utf-8", newline="\n")
        return
    # Replace the directory entry, so even a hard-linked report from a prior
    # run leaves the other checkout's IR intact.
    with TemporaryDirectory(dir=path.parent, prefix=".proofline-") as staging:
        report: Path = Path(staging) / path.name
        report.write_text(content, encoding="utf-8", newline="\n")
        report.replace(path)
