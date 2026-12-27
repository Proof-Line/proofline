"""Inspect launch wrappers without importing a live framework."""

from __future__ import annotations

import inspect
from typing import Any


def _unwrap_triton_jit(kernel_obj: Any) -> tuple[Any, dict[str, Any]]:
    """Unwrap Autotuner / Heuristics / Config wrappers down to JITFunction + default META dict."""
    meta_defaults: dict[str, Any] = {}
    cur = kernel_obj
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        configs = getattr(cur, "configs", None)
        if isinstance(configs, (list, tuple)) and configs:
            first_cfg = configs[0]
            cfg_kw = getattr(first_cfg, "kwargs", None)
            if isinstance(cfg_kw, dict):
                for k, v in cfg_kw.items():
                    meta_defaults.setdefault(k, v)
        if hasattr(cur, "_src") and hasattr(cur, "signature"):
            return cur, meta_defaults
        nxt = getattr(cur, "fn", None)
        if nxt is None or inspect.isfunction(nxt):
            break
        cur = nxt
    return cur, meta_defaults
