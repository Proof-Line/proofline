"""One planning request shared by the SDK, CLI and MCP transports."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.config import effective_settings, settings
from proofline.host.ir import SemanticInput, physical
from proofline.host.targets import Target, resolve_target

if TYPE_CHECKING:
    from torch.nn import Module

    from proofline.fleet.communication import ParallelStrategy
    from proofline.fleet.system import SystemIR
    from proofline.graph.meta_inputs import TensorInputs
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.serving.models import LLMConfig


PARALLEL_PHASES: tuple[str, ...] = ("train", "forward", "prefill", "decode", "both")
MODES: tuple[str, ...] = ("lora", "grpo", "train", "diffusion", "parallel", "fuse")
_MODE_OPTIONS: dict[str, tuple[str, ...]] = {
    "base_quant": ("lora", "grpo"),
    "lora_rank": ("lora", "grpo"),
    "context_len": ("train", "parallel", "diffusion", "lora", "fuse"),
    "gen_len": ("grpo", "parallel"),
    "strategy": ("parallel",),
    "phase": ("parallel",),
    "group_size": ("grpo",),
    "steps": ("diffusion",),
    "grad_accum_steps": ("train", "lora"),
    "vram_reserve_gib": ("train", "lora", "grpo"),
    "lock_batch_size": ("train",),
    "world_size": ("grpo", "parallel"),
    "train": ("fuse",),
    "backward": ("fuse",),
    "recompute": ("fuse",),
    "mem_budget_mb": ("fuse",),
    "max_regs": ("fuse",),
    "emit_tensorlean": ("fuse",),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanRequest:
    """Shared CLI/MCP training plan. Resolve only the active mode's defaults."""

    mode: str
    target: str | SemanticInput
    gpu: str | GPU | DeviceSelection | ConstraintIR | SystemIR
    dtype: str
    input_spec: str | None = None
    base_quant: str | None = None
    lora_rank: int | None = None
    world_size: int | None = None
    strategy: ParallelStrategy | None = None
    phase: str | None = None
    group_size: int | None = None
    batch_size: int | None = None
    seq_len: int | None = None
    prompt_len: int | None = None
    context_len: int | None = None
    gen_len: int | None = None
    steps: int | None = None
    grad_accum_steps: int | None = None
    vram_reserve_gib: float | None = None
    lock_batch_size: bool | None = None
    online: bool = False
    train: bool = False
    backward: bool = False
    recompute: str | None = None
    mem_budget_mb: float | None = None
    max_regs: int | None = None
    emit_tensorlean: bool = False

    def _integer(self, key: str, *, minimum: int = 1) -> int:
        value: int | None = getattr(self, key)
        if value is None:
            value = settings(f"plan_{self.mode}")[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(
                f"--{key.replace('_', '-')} must be >= {minimum} for --mode {self.mode}, got {value}"
            )
        return value

    def _grpo(self, cfg: LLMConfig, gpu: GPU, count: int) -> dict[str, Any]:
        from proofline.fleet.training_and_concurrency import analyze_grpo_step

        prompt: int
        generated: int
        if self.seq_len is None:
            prompt = self._integer("prompt_len")
            generated = self._integer("gen_len")
        else:
            if self.prompt_len is not None or self.gen_len is not None:
                raise ValueError(
                    "--seq-len cannot be combined with --prompt-len or --gen-len for --mode grpo"
                )
            total: int = self._integer("seq_len", minimum=2)
            prompt = total // 2
            generated = total - prompt
        return analyze_grpo_step(
            cfg,
            gpu,
            num_gpus=count,
            prompt_len=prompt,
            gen_len=generated,
            group_size=self._integer("group_size"),
            prompts_per_batch=self._integer("batch_size"),
            quant_rollout=self.dtype if self.base_quant is None else self.base_quant,
            train_dtype=self.dtype,
            lora_rank=self._integer("lora_rank", minimum=0),
            vram_reserve_gib=self.vram_reserve_gib,
        )

    def _module(self, target: Target) -> tuple[Module, TensorInputs]:
        if not target.inputs:
            raise ValueError(f"--input required for --mode {self.mode} with PyTorch modules")
        from torch.nn import Module

        from proofline.host.models import _instantiate_model, parse_input_spec

        inputs: TensorInputs = parse_input_spec(target.inputs, default_dtype=self.dtype)
        model: object
        _, model = _instantiate_model(target.spec, meta_init=True)
        if not isinstance(model, Module):
            raise TypeError(f"{target.spec!r} must produce a torch.nn.Module for --mode {self.mode}")
        return model, inputs

    def _validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown planning mode: {self.mode}")
        if isinstance(self.target, str) and self.target.strip().lower().endswith(".gguf"):
            raise ValueError("GGUF targets are supported by check/fit/advise, not 'proofline plan'")
        for key, modes in _MODE_OPTIONS.items():
            value: Any = getattr(self, key)
            if value is not None and value is not False and self.mode not in modes:
                raise ValueError(
                    f"--{key.replace('_', '-')} is only supported with --mode {'|'.join(modes)}, got --mode {self.mode}"
                )
        if self.phase is not None and self.phase not in PARALLEL_PHASES:
            raise ValueError(f"Unknown parallel phase: {self.phase!r}")
        if self.mode != "grpo" and self.prompt_len is not None and self.seq_len is not None:
            raise ValueError("Supply either --seq-len or --prompt-len")
        if self.mode == "parallel" and self.gen_len is not None:
            self._integer("gen_len", minimum=0)
        if self.vram_reserve_gib is not None and (
            isinstance(self.vram_reserve_gib, bool)
            or not math.isfinite(self.vram_reserve_gib)
            or self.vram_reserve_gib < 0
        ):
            raise ValueError("--vram-reserve-gib requires a nonnegative finite size")
        for key in ("batch_size", "seq_len", "prompt_len", "context_len", "grad_accum_steps"):
            if getattr(self, key) is not None:
                self._integer(key)
        if self.recompute is not None and self.recompute not in ("auto", "store_all", "recompute_cheap"):
            raise ValueError("Unknown recompute policy; choose auto, store_all or recompute_cheap")
        if self.input_spec and (isinstance(self.target, SemanticInput) or self.mode == "grpo"):
            raise ValueError("input_spec is only supported for PyTorch modules; use inputs for Semantic IR")
        if self.max_regs is not None and not 16 <= self.max_regs <= 255:
            raise ValueError(f"--max-regs must be in [16, 255], got {self.max_regs}")
        if self.mem_budget_mb is not None and (
            isinstance(self.mem_budget_mb, bool)
            or not math.isfinite(self.mem_budget_mb)
            or self.mem_budget_mb <= 0
        ):
            raise ValueError(f"--mem-budget-mb must be finite and > 0, got {self.mem_budget_mb}")
        if not self.backward and (self.recompute is not None or self.mem_budget_mb is not None):
            raise ValueError("--recompute and --mem-budget-mb require --backward")

    def execute(self) -> dict[str, Any]:
        self._validate()
        from proofline.fleet.system import SystemIR

        system: SystemIR | None = self.gpu if isinstance(self.gpu, SystemIR) else None
        with physical(self.gpu.device if isinstance(self.gpu, SystemIR) else self.gpu) as bound:
            count: int = bound.count
            if self.strategy is not None:
                requested: int = self._integer("world_size") if self.world_size is not None else count
                count = self.strategy.world_size
                if (self.world_size is not None or requested > 1) and requested != count:
                    raise ValueError(f"Parallel strategy requires {count} ranks, got {requested}")
            elif self.world_size is not None or (self.mode == "parallel" and count == 1):
                count = self._integer("world_size")
            if count != 1 and self.mode not in ("parallel", "grpo"):
                raise ValueError(f"Multi-GPU planning requires --mode parallel|grpo, got --mode {self.mode}")
            report: dict[str, Any] = self._run(bound.gpu, count, system)
            if isinstance(self.target, SemanticInput):
                report.update(bound.identity(self.target))
            elif not isinstance(self.gpu, str):
                report.update(bound.identity())
            if system is not None:
                report["system_revision"] = system.revision()
            return report

    @property
    def _tokens(self) -> int | None:
        return self.seq_len if self.prompt_len is None else self.prompt_len

    def _parallel(
        self,
        gpu: GPU,
        count: int,
        system: SystemIR | None,
        cfg: LLMConfig | None,
        model: Module | SemanticInput | None,
        example: TensorInputs | None,
    ) -> dict[str, Any]:
        from proofline.fleet.distributed import (
            InterconnectSpec,
            analyze_distributed_llm,
            analyze_distributed_module,
            recommend_optimal_parallelism,
        )

        phase: str = self.phase or ("both" if cfg is not None else "train")
        length: int | None = self._tokens
        if length is None:
            length = settings("legacy")["prompt_len"]
        fabric: InterconnectSpec | None = system.interconnect(count) if system is not None else None
        if cfg is not None and phase == "train":
            # Use full token logits and gradients for a decoder training step.
            # The serving estimator measures prefill/decode, not backpropagation.
            from proofline.serving.ir import compile_serving_ir

            model = (
                self.target
                if isinstance(self.target, SemanticInput)
                else SemanticInput(compile_serving_ir(cfg))
            )
            cfg = None
        if cfg is None:
            if phase not in ("train", "forward") or self.gen_len is not None:
                raise ValueError("Tensor parallel plans use train or forward; generation requires a decoder")
        elif self.context_len is not None:
            raise ValueError("A generation trajectory derives context from the prompt and decode horizon")
        if self.strategy is None:
            return recommend_optimal_parallelism(
                llm_config=cfg,
                model=model,
                example_input=example,
                gpu=gpu,
                world_size=count,
                interconnect=fabric,
                dtype=self.dtype,
                phase=phase,
                global_batch_size=self.batch_size,
                prompt_len=length,
                context_len=self.context_len,
                gen_len=self.gen_len,
            )
        if cfg is not None:
            report: dict[str, Any] = analyze_distributed_llm(
                cfg,
                gpu=gpu,
                strategy=self.strategy,
                interconnect=fabric,
                quant=self.dtype,
                phase=phase,
                batch_size=self.batch_size or settings("fleet_api")["parallel_global_batch_size"],
                prompt_len=length,
                gen_len=self.gen_len,
            )
            report["device"] = gpu.name
            return report
        assert model is not None
        return analyze_distributed_module(
            model,
            example,
            gpu=gpu,
            strategy=self.strategy,
            interconnect=fabric,
            dtype=self.dtype,
            phase=phase,
            global_batch_size=self.batch_size,
            prompt_len=length,
            context_len=self.context_len,
        )

    def _run(self, gpu: GPU, count: int, system: SystemIR | None) -> dict[str, Any]:
        from proofline.serving.models import is_llm_like, resolve_llm_config

        model: Module | SemanticInput | None = None
        cfg: LLMConfig | None = None
        example: TensorInputs | None = None
        if isinstance(self.target, SemanticInput):
            if self.mode == "grpo" or (self.mode in ("parallel", "lora") and self.target.graph.is_decoder):
                cfg = self.target.decoder()
            else:
                model = self.target
        else:
            target: Target = resolve_target(self.target, self.input_spec)
            if self.mode == "grpo" or is_llm_like(target.spec):
                cfg = resolve_llm_config(target.spec, allow_hub=self.online)
                if self.mode in ("train", "fuse", "diffusion"):
                    from proofline.serving.ir import compile_serving_ir

                    model = SemanticInput(compile_serving_ir(cfg))
            else:
                if (
                    self.mode not in ("lora", "parallel")
                    and self.batch_size is not None
                    or (self.mode != "lora" and self._tokens is not None)
                    or self.context_len is not None
                ):
                    raise ValueError(
                        "Set tensor dimensions in --input for a PyTorch module, or use --from ir"
                    )
                model, example = self._module(target)

        if self.mode == "grpo":
            assert cfg is not None
            return self._grpo(cfg, gpu, count)
        if self.mode == "parallel":
            return self._parallel(gpu, count, system, cfg, model, example)
        if self.mode == "lora":
            if cfg is not None and self.context_len is not None:
                raise ValueError("Decoder LoRA uses a single sequence; use --seq-len")
            from proofline.fleet.post_training import analyze_lora_training

            return analyze_lora_training(
                cfg if cfg is not None else model,
                gpu,
                example_input=example,
                dtype=self.dtype,
                base_quant=self.base_quant,
                rank=self._integer("lora_rank"),
                batch_size=self.batch_size,
                seq_len=self._tokens,
                context_len=self.context_len,
                grad_accum_steps=self.grad_accum_steps,
                vram_reserve_gib=self.vram_reserve_gib,
            )
        assert model is not None
        if self.mode == "diffusion":
            from proofline.fleet.post_training import analyze_diffusion_generation

            return analyze_diffusion_generation(
                model,
                example,
                gpu=gpu,
                num_steps=self._integer("steps"),
                dtype=self.dtype,
                batch_size=self.batch_size,
                seq_len=self._tokens,
                context_len=self.context_len,
            )
        if self.mode == "train":
            from proofline.fleet.training_and_concurrency import (
                analyze_training_saturation,
            )

            return analyze_training_saturation(
                model,
                example,
                gpu=gpu,
                dtype=self.dtype,
                batch_size=self.batch_size,
                seq_len=self._tokens,
                context_len=self.context_len,
                grad_accum_steps=self.grad_accum_steps,
                vram_reserve_gib=self.vram_reserve_gib,
                lock_batch_size=self.lock_batch_size,
            )

        from proofline.compiler.fusion_blueprint import plan_fusion_blueprint

        return plan_fusion_blueprint(
            model,
            example,
            gpu=gpu,
            dtype=self.dtype,
            eval_mode=not (self.train or self.backward),
            max_regs_per_thread=self.max_regs
            if self.max_regs is not None
            else settings("blueprint")["max_regs"],
            include_backward=self.backward,
            recompute_policy=self.recompute or "auto",
            memory_budget_mb=self.mem_budget_mb,
            emit_tensorlean=self.emit_tensorlean,
            batch_size=self.batch_size or 1,
            prompt_len=self._tokens or 1,
            context_len=self.context_len,
        )


def plan_model(
    model: str | SemanticInput | Path | Mapping[str, Any],
    target: str | GPU | DeviceSelection | ConstraintIR | SystemIR | None = None,
    *,
    mode: str | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Plan a named model or a saved semantic entry against one physical snapshot."""
    policy: dict[str, Any] = effective_settings("plan")
    facts: dict[str, Any] = {
        key: options.pop(key) for key in ("entry", "inputs", "members", "bindings") if key in options
    }
    subject: str | SemanticInput
    if isinstance(model, str):
        if facts:
            raise ValueError("Use SemanticInput, a document or a Path to supply semantic linkage facts")
        subject = model
    else:
        subject = SemanticInput.coerce(model, **facts)
    dtype: str | None = options.pop("dtype", None)
    if "strategy" in options:
        from proofline.fleet.communication import ParallelStrategy

        strategy: object = options["strategy"]
        if isinstance(strategy, Mapping):
            options["strategy"] = ParallelStrategy(**strategy)
        elif strategy is not None and not isinstance(strategy, ParallelStrategy):
            raise TypeError("strategy must be a ParallelStrategy or mapping")
    return PlanRequest(
        mode=mode if mode is not None else policy["mode"],
        target=subject,
        gpu=target if target is not None else policy["gpu"],
        dtype=dtype if dtype is not None else policy["dtype"],
        **options,
    ).execute()
