"""Content identities for JSON records, independent of the host and backends."""

from __future__ import annotations

import hashlib
import json


def json_digest(value: object, *, ensure_ascii: bool = True) -> str:
    """The unprefixed, ASCII-escaped form is part of the tuning wire format."""
    encoded = json.dumps(
        value,
        ensure_ascii=ensure_ascii,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def revision(kind: str, value: object, *, ensure_ascii: bool = False) -> str:
    """Name a record within a scope. This detects drift, not correctness."""
    return f"{kind}-v1:{json_digest(value, ensure_ascii=ensure_ascii)}"
