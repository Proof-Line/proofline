"""Mutable experiment checkpoint. Identity traversal excludes these control-plane objects."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from functools import wraps
from pathlib import Path
from typing import Any, Concatenate, ParamSpec, TypeVar

from proofline.config import use_config
from proofline.experiments.optimization.residuals import OnlineResidualCalibrator
from proofline.experiments.optimization.runtime import (
    _atomic_write_json,
    _resolve_gpu_device,
    _session_gpu,
)
from proofline.hardware.constraints import ConstraintIR, host_configuration
from proofline.hardware.devices import GPU


class SessionStore:
    def __init__(
        self, state_path: str | Path, state: dict[str, Any], device: GPU | None = None
    ) -> None:
        self._device: GPU = device if device is not None else _session_gpu(state["config"])
        self.state_path = Path(state_path).resolve()
        self.state = state

    def _save(self) -> None:
        self.state["updated_at_epoch_s"] = round(time.time(), 3)
        _atomic_write_json(self.state_path, self.state)

    def _gpu(
        self,
        gpu_override: GPU | ConstraintIR | str | Path | None = None,
        *,
        allow_retarget: bool = False,
    ) -> GPU:
        cfg: Mapping[str, Any] = self.state["config"]
        if not isinstance(cfg.get("gpu_profile"), Mapping):
            raise ValueError(  # noqa: TRY004 - preserve checkpoint error type
                "Corrupted OptimizationSession state: missing persisted config.gpu_profile"
            )
        if gpu_override is None or gpu_override is self._device:
            return self._device
        other: GPU = _resolve_gpu_device(gpu_override)
        # Compare after resolution in the caller's environment. Names and
        # acquisition metadata can differ even when the machines agree.
        requested: str = other.constraint_ir().revision()
        recorded: str = self._device.constraint_ir().revision()
        if requested == recorded:
            return self._device
        if allow_retarget:
            return other
        raise ValueError(
            f"gpu_override {other.name!r} conflicts with session gpu {self._device.name!r}: "
            f"{requested} != {recorded}"
        )

    def _calibrator(self) -> OnlineResidualCalibrator:
        return OnlineResidualCalibrator.from_dict(self.state.get("calibrator"))


_Store = TypeVar("_Store", bound=SessionStore)
_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")


def _with_session_formats(
    action: Callable[Concatenate[_Store, _Args], _Result],
) -> Callable[Concatenate[_Store, _Args], _Result]:
    """Check caller overrides before binding the session's aliases to benchmark I/O."""

    @wraps(action)
    def bound(self: _Store, /, *args: _Args.args, **kwargs: _Args.kwargs) -> _Result:
        override: Any = kwargs.get("gpu_override")
        device: GPU = self._gpu(override)
        if override is not None:
            kwargs["gpu_override"] = device
        with use_config(host_configuration(device)):
            return action(self, *args, **kwargs)

    return bound
