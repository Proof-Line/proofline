"""Reusable program API. All per-point decisions are executed by the C++ interpreter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._native.resource_study import ResourceStudy
from proofline.config import ConfigError, Configuration, current_config, use_config

from .bindings import Axis, Environment, Inputs, ProgramSource, Samples, Table, axis, contexts, read_program
from .lowering import link

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.ir import SemanticInput


@dataclass(frozen=True, slots=True)
class CompiledProgram:
    """Linked immutable model. The same instance can be solved from multiple threads."""

    _model: ResourceStudy
    _revisions: tuple[tuple[str,str], ...] = ()
    _semantic_revision: str | None = None
    _stages: tuple[tuple[str,str], ...] = ()

    @property
    def name(self) -> str:
        return self._model.name

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(self._model.inputs)

    @property
    def results(self) -> tuple[str, ...]:
        return tuple(self._model.results)

    def solve(
        self, inputs: Inputs | None = None, *, frontier_only: bool = False
    ) -> dict[str, Any]:
        """Run the full product of numeric axes, optionally returning only Pareto witnesses."""
        overrides: list[tuple[str, Axis]] = []
        if inputs is not None:
            if not isinstance(inputs, Mapping):
                raise ConfigError("inputs: expected a name-to-value mapping")
            for name, values in inputs.items():
                if not isinstance(name, str):
                    raise ConfigError(f"inputs.{name}: unknown program input")
                overrides.append((name, axis(name, values)))
        try:
            report: dict[str, Any] = self._model.solve(overrides, frontier_only)
            if self._revisions:
                revisions: dict[str,str] = dict(self._revisions)
                if len(set(revisions.values())) == 1:
                    report["constraint_revision"] = next(iter(revisions.values()))
                if self._semantic_revision:
                    report["semantic_revision"] = self._semantic_revision
                    report["ir_stages"] = dict(self._stages)
                for row in report["rows"]:
                    row["constraint_revision"] = revisions[row["device"]]
                    if self._semantic_revision:
                        row["semantic_revision"] = self._semantic_revision
            return report
        except (ValueError, OverflowError) as exc:
            raise ConfigError(f"program {self.name!r}: {exc}") from exc


def compile_program(
    program: ProgramSource | SemanticInput = None,
    *,
    config: Configuration | None = None,
    device: str | None = None,
    dtype: str | None = None,
    constraints: ConstraintIR | None = None,
    semantic: SemanticInput | Table | Path | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    gen_len: int = 0,
    context_len: int | None = None,
    num_gpus: int | None = None,
    hourly_usd: float | None = None,
) -> CompiledProgram:
    """Compile a resource program, a semantic image, or their composition.

    A positional mapping can be a saved image or a resource program. Pass a
    saved image path as semantic=Path(...). Explicit constraints override the
    document device selector. The linked study owns its inputs for replay.
    """
    from proofline.host.ir import SemanticInput

    if device is not None and constraints is not None:
        raise ConfigError("Supply either device or constraints")
    if isinstance(program, SemanticInput) or (
        isinstance(program, Mapping) and
        (program.get("schema") == "proofline.source.v1" or ("functions" in program and "models" in program))
    ):
        if semantic is not None:
            raise ConfigError("Supply a single semantic image")
        semantic, program = program, None
    snapshot: Configuration = config if config is not None else current_config()
    origin: str = (
        str(program) if isinstance(program, (str, Path)) else snapshot.sources[-1]
    )
    data: Table
    try:
        if semantic is not None and program is None:
            data = {}
        else:
            data, snapshot = read_program(program, snapshot)
        if device is not None:
            data = {**data, "device": device}
        if dtype is not None:
            data = {**data, "dtype": dtype}
        with use_config(snapshot):
            environment: Environment = Environment(constraints, num_gpus, hourly_usd)
            revision: str | None = None
            origins: tuple[tuple[str, str], ...] = ()
            if semantic is not None:
                from .semantic import Invocation

                subject: SemanticInput = SemanticInput.coerce(semantic)
                invocation: Invocation = Invocation(subject, batch_size, prompt_len, gen_len, context_len)
                data, origins = invocation.lower(data)
                revision = subject.revision
                environment = Environment(constraints, num_gpus, hourly_usd, invocation.fields)
            elif (batch_size,prompt_len,gen_len,context_len) != (1,1,0,None):
                raise ConfigError("Workload dimensions require a semantic image; use --set for program inputs")
            samples: Samples = contexts(data, environment)
            return CompiledProgram(link(data, samples), samples.revisions, revision, origins)
    except (ValueError, OverflowError) as exc:
        raise ConfigError(f"{origin}: {exc}") from exc


def solve(
    program: ProgramSource | SemanticInput = None,
    *,
    inputs: Inputs | None = None,
    config: Configuration | None = None,
    frontier_only: bool = False,
    device: str | None = None,
    dtype: str | None = None,
    constraints: ConstraintIR | None = None,
    semantic: SemanticInput | Table | Path | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    gen_len: int = 0,
    context_len: int | None = None,
    num_gpus: int | None = None,
    hourly_usd: float | None = None,
) -> dict[str, Any]:
    """Compile and run a program once; use compile_program() to reuse the linked model."""
    return compile_program(
        program, config=config, device=device, dtype=dtype, constraints=constraints,
        semantic=semantic, batch_size=batch_size, prompt_len=prompt_len,
        gen_len=gen_len, context_len=context_len, num_gpus=num_gpus, hourly_usd=hourly_usd,
    ).solve(inputs, frontier_only=frontier_only)
