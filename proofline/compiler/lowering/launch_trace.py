"""Observe launches on a private generated module, never process-wide Triton hooks."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any


def _backend(kernel: Any, device: Any) -> str:
    # Triton chooses the decorator at import time. The environment variable
    # alone doesn't tell us which runner has actually been installed.
    interpreter = sys.modules.get("triton.runtime.interpreter")
    jit = sys.modules.get("triton.runtime.jit")
    if device.type == "cpu" and type(kernel) is getattr(
        interpreter, "InterpretedFunction", None
    ):
        return "triton_cpu_interpreter"
    if device.type == "cuda" and type(kernel) is getattr(jit, "JITFunction", None):
        return "triton_gpu"
    return "unobserved"


@dataclass
class _Kernel:
    """Record the kernel[grid](...) call, not merely the launcher's return value."""

    kernel: Any
    key: str
    trace: LaunchTrace

    def __getitem__(self, grid: Any) -> Callable[..., Any]:
        def launch(*args: Any, **kwargs: Any) -> Any:
            device = args[0].device
            backend = _backend(self.kernel, device)
            event = {
                "call_index": len(self.trace.routes) - 1,
                "kernel_id": self.key,
                "device": str(device),
                "backend": backend,
                "status": "raised",
            }
            self.trace.kernel_calls.append(event)
            result = self.kernel[grid](*args, **kwargs)
            if backend == "triton_gpu":
                import torch

                # This is a correctness check, not timing. Submission alone
                # is insufficient even if a later group discards the output.
                torch.cuda.current_stream(device).synchronize()
            event["status"] = "completed"
            return result

        return launch


@dataclass
class LaunchTrace:
    kernel_ids: tuple[str, ...]
    routes: list[dict[str, str]] = field(default_factory=list)
    kernel_calls: list[dict[str, Any]] = field(default_factory=list)
    entry_exceptions: list[dict[str, Any]] = field(default_factory=list)

    def observe(self, module: ModuleType) -> Callable[..., Any]:
        for key in self.kernel_ids:
            name = key + "_kernel"
            kernel = getattr(module, name, None)
            if kernel is not None:
                setattr(module, name, _Kernel(kernel, key, self))

        def run(private: Any, *args: Any) -> Any:
            call: dict[str, str] = {}
            self.routes.append(call)
            try:
                return module.run_fused_module(private, *args, _routes=call)
            except Exception as exc:
                self.entry_exceptions.append(
                    {
                        "call_index": len(self.routes) - 1,
                        "type": type(exc).__name__,
                    }
                )
                raise

        return run

    def summary(self, num_calls: int) -> dict[str, Any]:
        completed: list[list[str]] = [[] for _ in self.routes]
        backends: set[str] = set()
        for event in self.kernel_calls:
            backends.add(event["backend"])
            if event["status"] == "completed" and event["backend"] != "unobserved":
                completed[event["call_index"]].append(event["kernel_id"])
        for routes, observed in zip(self.routes, completed, strict=True):
            keys = set(observed)
            for key, route in routes.items():
                if route == "triton" and key not in keys:
                    routes[key] = "unobserved"
                    backends.add("unobserved")

        if backends:
            basis = next(iter(backends)) if len(backends) == 1 else "mixed"
        elif not self.routes:
            basis = "not_executed"
        elif all(call.get("module") == "eager" for call in self.routes):
            basis = "eager_only"
        elif self.entry_exceptions:
            basis = "entry_failed"
        else:
            basis = "framework_only"
        covered = (
            bool(self.kernel_ids)
            and len(self.routes) == num_calls
            and len(self.kernel_calls) == num_calls * len(self.kernel_ids)
            and all(tuple(keys) == self.kernel_ids for keys in completed)
            and all(
                call.get(key) == "triton"
                for call in self.routes
                for key in self.kernel_ids
            )
        )
        return {
            "basis": basis,
            "executed_generated_code": bool(self.routes),
            "routes": self.routes,
            "kernel_calls": self.kernel_calls,
            "entry_exceptions": self.entry_exceptions,
            "all_kernels_exercised": covered,
        }
