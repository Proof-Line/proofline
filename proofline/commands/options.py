"""Resolve user policy once at the CLI or MCP boundary."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, overload

from proofline.config import effective_settings, settings
from proofline.config.domains import validate_option

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import SemanticInput

_Namespace = TypeVar("_Namespace")
_INHERIT: object = object()


def _saved_target(path: str) -> ConstraintIR:
    from proofline.hardware.constraints import load_constraints

    try:
        return load_constraints(path)
    except (OSError, TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_physical_target(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup,
    *aliases: str,
    default: str | None = None,
    loader: Callable[[str], Any] = _saved_target,
) -> None:
    """Keep the caller's selector default separate from explicit replay."""
    target: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--gpu",
        *aliases,
        metavar="DEVICE",
        default=default,
        help="Preset, configured device or measured JSON profile",
    )
    target.add_argument(
        "--constraints",
        type=loader,
        metavar="FILE",
        help="Use a saved physical environment produced by proofline constraints",
    )


def add_semantic_bindings(cmd: argparse.ArgumentParser, *, input_flag: str | None = "--input") -> None:
    """Preserve the same native linkage syntax for source and deployment queries."""
    cmd.add_argument("--entry", default="", help="Root model or function symbol")
    if input_flag is not None:
        cmd.add_argument(
            input_flag,
            action="append",
            dest="inputs",
            metavar="[NAME=]SHAPE[:DTYPE][@DEVICE]",
            help=(
                "Bind a tensor input, e.g. x=B,S,512:bf16@cuda:0 or "
                "lengths=B@cpu. The device describes execution, not the compile host"
            ),
        )
    cmd.add_argument(
        "--member",
        action="append",
        dest="members",
        metavar="QUALNAME=SHAPE[:DTYPE][@DEVICE]",
        help="Bind a tensor member, e.g. Layer.W=16,64:fp32@cuda:0 (repeatable)",
    )
    cmd.add_argument(
        "--bind",
        action="append",
        dest="bindings",
        metavar="NAME=VALUE",
        help="Bind a dimension, e.g. B=8 (repeatable)",
    )


def add_ir_input(
    parser: argparse.ArgumentParser, *, positional: bool = True, input_flag: str | None = "--input"
) -> None:
    """Pair a positional model or an explicit region input with shared linkage options."""
    if positional:
        parser.add_argument(
            "--from", dest="frontend", choices=("original", "ir"), default="original",
            help="Use ir to read the positional target as a saved Semantic IR",
        )
    else:
        parser.add_argument("--ir", type=Path, metavar="FILE", help="Saved Semantic IR document")
    add_semantic_bindings(parser, input_flag=input_flag)


def ir_input(
    args: argparse.Namespace, target: str | Path | None = None, *, inputs: Any = None
) -> SemanticInput | None:
    """Select an image explicitly. File names alone never change selector semantics."""
    path: str | Path | None = getattr(args, "ir", None)
    if getattr(args, "frontend", None) == "ir":
        path = target
        if not path:
            raise ValueError("--from ir requires a saved Semantic IR path")
    if path is None:
        if any(getattr(args, field, None) for field in ("entry", "inputs", "members", "bindings")):
            raise ValueError("Supply a saved Semantic IR to bind its entry, inputs, members or dimensions")
        return None
    from proofline.host.ir import SemanticInput

    return SemanticInput(
        Path(path),
        entry=getattr(args, "entry", "") or "",
        inputs=inputs if inputs is not None else getattr(args, "inputs", None),
        members=getattr(args, "members", None),
        bindings=getattr(args, "bindings", None),
    )


class CommandParser(argparse.ArgumentParser):
    """An option with setting='key' reads defaults.<section>.key if omitted."""

    def __init__(self, *, section: str, **kwargs: Any) -> None:
        self.section: str = section
        self._settings: dict[str, tuple[str, argparse.Action]] = {}
        super().__init__(**kwargs)

    def add_subparsers(self, **kwargs: Any) -> Any:
        kwargs.setdefault("parser_class", partial(type(self), section=self.section))
        return super().add_subparsers(**kwargs)

    def add_target(self, key: str, *, help: str) -> argparse.Action:
        """Only make a positional optional if this invocation supplies it by policy."""
        target: str | None = settings(self.section)[key]
        if target is None:
            return self.add_argument(key, help=help)
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"defaults.{self.section}.{key}: expected a non-empty target")
        return self.add_argument(key, nargs="?", default=target, help=help)

    def add_argument(self, *args: str, setting: str | None = None, **kwargs: Any) -> argparse.Action:
        action: argparse.Action = super().add_argument(*args, **kwargs)
        if setting is not None:
            self._settings[action.dest] = (setting, action)
            action.default = _INHERIT
        return action

    @staticmethod
    def supplied(namespace: object) -> frozenset[str]:
        """Settings supplied on the command line, before applying policy defaults."""
        return getattr(namespace, "_ir_supplied", frozenset())

    def _resolve(self, action: argparse.Action, setting: str, raw: Any) -> Any:
        if raw is None:
            return None
        # argparse converts only string defaults and skips choices checks for
        # defaults. Reuse its converter registry and choices semantics, including
        # registered type aliases, for the selected command's omitted options.
        try:
            value: Any = raw if action.type is None else self._get_value(action, str(raw))
            self._check_value(action, value)
        except argparse.ArgumentError as exc:
            raise ValueError(f"defaults.{self.section}.{setting}={raw!r}: {exc}") from exc
        return value

    def defaults_for(self, namespace: object) -> dict[str, Any]:
        """Resolve omitted options after the command's mode and target are known."""
        return effective_settings(self.section)

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: None = None
    ) -> tuple[argparse.Namespace, list[str]]: ...

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None, namespace: _Namespace
    ) -> tuple[_Namespace, list[str]]: ...

    @overload
    def parse_known_args(self, *, namespace: _Namespace) -> tuple[_Namespace, list[str]]: ...

    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: _Namespace | None = None
    ) -> tuple[argparse.Namespace | _Namespace, list[str]]:
        parsed: argparse.Namespace | _Namespace
        remaining: list[str]
        if namespace is None:
            parsed, remaining = super().parse_known_args(args)
        else:
            parsed, remaining = super().parse_known_args(args, namespace)
        if getattr(parsed, "ir", None) is not None or getattr(parsed, "frontend", "") == "ir":
            supplied: frozenset[str] = self.supplied(parsed).union(
                key for key in self._settings if getattr(parsed, key) is not _INHERIT
            )
            if supplied:
                setattr(parsed, "_ir_supplied", supplied)
        values: dict[str, Any] | None = None
        for key, (setting, action) in self._settings.items():
            value: Any = getattr(parsed, key)
            if value is _INHERIT:
                if values is None:
                    values = self.defaults_for(parsed)
                setattr(parsed, key, self._resolve(action, setting, values[setting]))
            else:
                # Only CLI-supplied values still need domain validation. The
                # config loader has already validated the inherited settings.
                validate_option(self.section, setting, value)
        return parsed, remaining
