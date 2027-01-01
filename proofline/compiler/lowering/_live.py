"""A structural preflight for a live FX entry, shared with its exported code."""

import hashlib
from collections import OrderedDict

import torch

from proofline.compiler.specialization._dispatch import _pl_plain
from proofline.experiments.measurement.inspection import _NN_INTERNAL_DICT_KEYS


def _pl_literal(value):
    """Only inspect plain configuration, never a user repr or comparison."""
    if type(value) is tuple:
        return all(_pl_literal(item) for item in value)
    return value is None or any(
        type(value) is cls for cls in (bool, int, float, str, torch.dtype, torch.device)
    )


def _pl_module_signature(root, *, assume_eval=False):
    """Bind module options and ties, not parameter values or data pointers.

    FX can inline Python options and collapse repeated reads of a shared
    module or parameter to a single path. A launcher guard alone cannot
    recover an erased path after the caller replaces one of the bindings.
    """
    indices = {}

    def slot(value):
        return None if value is None else indices.setdefault(id(value), len(indices))

    queue = [root]
    records = []
    for module in queue:
        cls = type(module)
        if (
            type(cls) is not type
            or not issubclass(cls, torch.nn.Module)
            or cls.__getattribute__ is not object.__getattribute__
            or cls.__getattr__ is not torch.nn.Module.__getattr__
            or any(
                "__dict__" in vars(base) or "__slots__" in vars(base)
                for base in cls.__mro__
                if base is not torch.nn.Module
            )
            or not _pl_plain(module, cls)
        ):
            return None
        attrs = vars(module)
        if not assume_eval and attrs.get("training") is not False:
            return None
        options = []
        for key, value in attrs.items():
            if type(key) is not str:
                return None
            if key not in _NN_INTERNAL_DICT_KEYS:
                if not _pl_literal(value):
                    return None
                options.append((key, value))

        bindings = []
        slot(module)
        for table in ("_parameters", "_buffers", "_modules"):
            registry = attrs.get(table)
            if type(registry) is not dict and type(registry) is not OrderedDict:
                return None
            for name, item in registry.items():
                if type(name) is not str:
                    return None
                if table == "_modules" and item is not None and id(item) not in indices:
                    queue.append(item)
                bindings.append((table, name, slot(item)))
        records.append((cls.__module__, cls.__qualname__, options, bindings))

    # Only a digest of the configuration goes into the standalone file.
    # A CPU capture can target a CUDA build of the same Torch release.
    release = str(torch.__version__).partition("+")[0]
    return hashlib.sha256(repr((release, records)).encode()).hexdigest()
