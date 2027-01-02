"""Compare two private call transitions, not just their visible tensor values."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from torch import Tensor, nn

from .continuity import _post_call_input_continuity_bundle
from .inspection import _static_named_buffers, _static_named_parameters
from .mutation import _input_mutated
from .parity_state import (
    AliasTracker,
    ParityStats,
    _build_unfrozen_phys_map,
    _IdentityPairs,
)
from .snapshots import _snapshot_input_state


def bindings(module: Any) -> dict[str, Tensor]:
    if not isinstance(module, nn.Module):
        return {}
    return {
        **{
            f"param:{name}": t
            for name, t in _static_named_parameters(module, remove_duplicate=False)
        },
        **{
            f"buffer:{name}": t
            for name, t in _static_named_buffers(module, remove_duplicate=False)
        },
    }


class CallEffects:
    """Watch common bindings together with the arguments, including on errors.

    Packing or folding can give one implementation additional parameters.
    Those bindings have no counterpart and must remain read-only.
    """

    def __init__(self, module: Any, inputs: Any, common: set[str]) -> None:
        self.module = module
        self.inputs = inputs
        state = bindings(module)
        self.private = state.keys() - common
        self.versions = {k: t._version for k, t in state.items() if k in common}
        self.exclusive = _snapshot_input_state(tuple(state[k] for k in sorted(self.private)))
        self.before = _snapshot_input_state(self._frame(state))

    def _frame(self, state: dict[str, Tensor]) -> tuple[Any, ...]:
        # The synthetic wrapper itself has no identity. Its children do.
        return (self.inputs, *(state[k] for k in sorted(state.keys() - self.private)))

    def _post(self) -> tuple[bool, dict[str, int], Any]:
        state = bindings(self.module)
        own = tuple(state.get(k) for k in sorted(self.private))
        writes_private = _input_mutated(self.exclusive, own)
        deltas = {
            k: t._version - self.versions.get(k, 0)
            for k, t in state.items()
            if k not in self.private
        }
        frame = self._frame(state)
        signature = None
        if _input_mutated(self.before, frame):
            # Reuse paired measurement's full storage and object continuity
            # check. No casting or numerical tolerance for writes.
            signature, _ = _post_call_input_continuity_bundle(self.before, frame, None)
        return writes_private, deltas, signature

    def compare(self, other: CallEffects) -> Iterator[tuple[str, str]]:
        left_write, left, left_post = self._post()
        right_write, right, right_post = other._post()
        if left_write or right_write:
            yield "state_value_drift", "write to state without a corresponding binding"
        if left.keys() != right.keys():
            yield "state_presence_drift", "different state bindings after the call"
        for key in sorted(left.keys() & right.keys()):
            if left[key] != right[key]:
                yield (
                    "state_version_delta",
                    f"{key} version delta: ref={left[key]}, cand={right[key]}",
                )
        if left_post != right_post:
            yield (
                "state_value_drift",
                "different input or state writes, layout, storage or identity",
            )


def alias_drift(
    reference: list[tuple[str, Tensor]],
    candidate: list[tuple[str, Tensor]],
) -> tuple[str, str] | None:
    """Check object, pointer, view and storage relationships in one traversal."""
    if len(reference) != len(candidate):
        return "storage_aliasing", "tensor count differs"
    tracker = AliasTracker(
        ParityStats(),
        True,
        _build_unfrozen_phys_map(reference),
        _build_unfrozen_phys_map(candidate),
    )
    pointers = _IdentityPairs()
    for (path, ref), (_, cand) in zip(reference, candidate, strict=True):
        tracker.record_object(ref, cand)
        tracker.record_storage(ref, cand)
        if not tracker.stats.output_alias_consistent:
            return "object_aliasing", f"{path}: repeated tensor identity differs"
        if not tracker.stats.output_storage_alias_consistent:
            return "storage_aliasing", f"{path}: storage or view relationship differs"
        if (
            ref.numel()
            and cand.numel()
            and not pointers.bind(ref.data_ptr(), cand.data_ptr())
        ):
            return "data_ptr_aliasing", f"{path}: shared data pointer differs"
    return None
