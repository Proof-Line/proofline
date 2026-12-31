"""A local research notebook over one engine-issued set of comparable offers."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from proofline.compiler.forge.einsum import MATRIX_ENTRY
from proofline.host.models import load_source_file

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

    from proofline.host.study import OptimizationStudy, ProposalSource
    from proofline.host.workload import WorkloadAxes
    from proofline.optimization.candidate import OptimizationCandidate


class OptimizationResearch:
    """Resolve IDs in the local study, never import a submitted source artifact."""

    def __init__(
        self, study: OptimizationStudy, axes: WorkloadAxes | None, via: ProposalSource
    ) -> None:
        offers = study.propose(axes, via=via)
        self._machine = study.engine.constraints
        self._offers = {item.revision: item for item in offers}
        if len({item.comparison_revision for item in offers}) > 1:
            raise ValueError("The proposed work boundaries differ")

    @property
    def ids(self) -> tuple[str, ...]:
        """Stable, in initial model rank order; no source text in the index."""
        return tuple(self._offers)

    def inspect(self, candidate_id: str) -> OptimizationCandidate:
        """Read one proposal with its source, decision inputs and current evidence."""
        if candidate_id not in self._offers:
            raise ValueError("Unknown candidate in this study")
        return self._offers[candidate_id]

    def inspect_build(self, candidate_id: str) -> OptimizationCandidate:
        """Add compiled resource facts, without treating them as runtime evidence."""
        from proofline.compiler.forge.offline import inspect_matrix

        candidate = self.inspect(candidate_id)
        if candidate.entry_point != MATRIX_ENTRY:
            raise ValueError(
                "Offline inspection currently requires a Triton contraction"
            )
        with _generated_module(candidate) as module:
            updated = inspect_matrix(module, candidate, self._machine)
        self._offers[candidate_id] = updated
        return updated


@contextmanager
def _generated_module(candidate: OptimizationCandidate) -> Iterator[ModuleType]:
    """Keep the trusted source file alive for JIT inspection; discard it afterwards."""
    if not candidate.source or not candidate.entry_point:
        raise ValueError("The candidate needs a generated implementation")
    with TemporaryDirectory(prefix="proofline-study-") as directory:
        path = Path(directory) / "implementation.py"
        path.write_text(candidate.source, encoding="utf-8", newline="\n")
        module = load_source_file(str(path))
        if not callable(getattr(module, candidate.entry_point, None)):
            raise ValueError("Missing generated entry point")
        yield module
