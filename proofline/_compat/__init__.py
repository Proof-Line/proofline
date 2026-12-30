"""Stable serialization names for records shared with the original Python API."""

from __future__ import annotations

import sys
from typing import Any, TypeVar, get_type_hints

_RecordT = TypeVar("_RecordT")


def positional_setstate(cls: type[_RecordT]) -> type[_RecordT]:
    """Restore frozen slots via the constructor, filling fields absent from old pickles.

    Install after @dataclass(slots=True): Python 3.10 replaces an in-class hook.
    """
    def __setstate__(self: Any, state: list[Any]) -> None:
        type(self).__init__(self, *state)

    setattr(cls, "__setstate__", __setstate__)
    return cls


def preserve_record_paths(module: str, *records: type[Any]) -> None:
    """Keep the original pickle path where the old module still re-exports these types.

    The facade owns its module entry and may contain unrelated command syntax.
    Importing a host adapter must not install it as a wholesale replacement.
    """
    for record in records:
        record.__module__ = module


def publish_records(module: str, *records: type[Any]) -> None:
    """Keep the original pickle GLOBAL paths while moving implementation files.

    Called at the end of the defining module. Resolve field annotations there,
    before the public module name changes; a facade might re-export the record
    without importing the type names used in its fields.
    """
    record: type[Any]
    for record in records:
        implementation: str = record.__module__
        if implementation.rpartition(".")[2] == module.rpartition(".")[2]:
            # A whole-module rename already has all the required type names.
            sys.modules.setdefault(module, sys.modules[implementation])
        elif record.__annotations__:
            hints: dict[str, Any] = get_type_hints(record, include_extras=True)
            record.__annotations__ = {
                name: hints[name] for name in record.__annotations__
            }
    preserve_record_paths(module, *records)
