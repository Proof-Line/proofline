"""Bind a native semantic cost fragment to each physical offer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from proofline._native.semantic_cost import Projection, Workload
from proofline._utils import strict_int
from proofline.config import settings
from proofline.serving.generation import _routing, serving_policy
from proofline.serving.quantization import LLMQuantSpec, native_encoding

if TYPE_CHECKING:
    from proofline._native.serving_ir import Model
    from proofline.hardware.formats import NumericFormat
    from proofline.host.ir import BoundTarget, SemanticInput


@dataclass(frozen=True, slots=True)
class Invocation:
    """One graph specialization; rates and byte widths remain machine fields."""

    projection: Projection
    gated: bool
    kv_dtype: str | None
    lm_head_dtype: str | None
    embed_dtype: str | None
    identity: tuple[tuple[str, str], ...]

    @classmethod
    def prepare(
        cls,
        subject: SemanticInput,
        batch_size: int,
        prompt_len: int,
        gen_len: int,
        context_len: int | None,
        *,
        kv_dtype: str | None = None,
        lm_head_dtype: str | None = None,
        embed_dtype: str | None = None,
    ) -> Invocation:
        batch_size = strict_int(batch_size, "batch_size", min_val=1)
        prompt_len = strict_int(prompt_len, "prompt_len", min_val=1)
        gen_len = strict_int(gen_len, "gen_len", min_val=0)
        if context_len is not None:
            context_len = strict_int(context_len, "context_len", min_val=1)
        workload: Workload = Workload(batch_size, prompt_len, gen_len, context_len)
        model: Model = subject.model
        # The serving reader also recognizes decoders in linked Python source.
        decoder: bool = model.shape is not None
        if not decoder and any(
            option is not None for option in (kv_dtype, lm_head_dtype, embed_dtype)
        ):
            raise ValueError("Cache and vocabulary formats require a decoder")
        projection: Projection = Projection(
            model if decoder else subject.graph, workload
        )
        revision: str = subject.workload_revision(
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
            **({"gen_len": gen_len} if decoder else {}),
        )
        return cls(
            projection,
            model.gated,
            kv_dtype,
            lm_head_dtype,
            embed_dtype,
            (
                ("semantic_revision", subject.revision),
                ("binding_revision", subject.binding_revision),
                ("workload_revision", revision),
            ),
        )

    def fields(self, target: BoundTarget, fmt: NumericFormat) -> dict[str, float]:
        """Resolve host policy in the offer's private format vocabulary."""
        return self.projection.fields(
            target.constraints,
            target.count,
            target.hourly_usd,
            native_encoding(
                LLMQuantSpec(
                    fmt.name,
                    kv_dtype=self.kv_dtype,
                    lm_head_dtype=self.lm_head_dtype,
                    embed_dtype=self.embed_dtype,
                )
            ),
            serving_policy().coefficients(gated=self.gated),
            _routing(settings("serving")["moe_mode"]),
        )
