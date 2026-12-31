"""One invocation, projected to user options, resolved extents or native symbols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from proofline._utils import strict_bool, strict_int


@dataclass(frozen=True, slots=True)
class WorkloadAxes:
    """Bind B/T/S without losing whether the caller supplied S.

    Saved sessions distinguish an omitted argument from an explicit one.
    Computation and revision keys use the effective value in both cases.
    """

    batch_size: int = 1
    prompt_len: int = 1
    context_len: int | None = None
    _allow_integral: ClassVar[bool] = True

    def __post_init__(self) -> None:
        for name in ("batch_size", "prompt_len", "context_len"):
            value = getattr(self, name)
            if name == "context_len" and value is None:
                continue
            extent = strict_int(
                value, name, min_val=1, allow_integral=self._allow_integral
            )
            object.__setattr__(self, name, extent)

    @property
    def total_context(self) -> int:
        return self.prompt_len if self.context_len is None else self.context_len

    def options(self, *, training: bool = False) -> dict[str, int | None]:
        result: dict[str, int | None] = {
            "batch_size": self.batch_size,
            "prompt_len": self.prompt_len,
            "context_len": self.context_len,
        }
        if strict_bool(training, "training"):
            result["training"] = True
        return result

    def resolved(self) -> dict[str, int]:
        return {
            "batch_size": self.batch_size,
            "prompt_len": self.prompt_len,
            "context_len": self.total_context,
        }

    def symbols(self) -> dict[str, int]:
        return {"B": self.batch_size, "T": self.prompt_len, "S": self.total_context}
