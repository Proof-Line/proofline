"""Proofline plan command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import Any

from proofline.commands.options import (
    CommandParser,
    add_ir_input,
    add_physical_target,
    ir_input,
)
from proofline.config import effective_settings
from proofline.host.analysis import _suppress_faketensor_logs
from proofline.host.ir import SemanticInput
from proofline.host.planning import MODES, PARALLEL_PHASES, PlanRequest


def _parse_args(argv: list[str]) -> argparse.Namespace:
    from proofline.commands.models import _parse_parallel_strategy
    from proofline.commands.verbs.constraints import _environment

    p: CommandParser = CommandParser(
        section="plan",
        prog="proofline plan",
        description="Plan full training saturation, LoRA/QLoRA, GRPO post-training, Diffusion, or multi-GPU parallelism.",
    )
    p.add_argument("target", help="Model spec, LLM preset / HF config.json or saved Semantic IR (--from ir)")
    p.add_argument("--mode", choices=MODES, setting="mode")
    add_ir_input(p)
    add_physical_target(p, loader=_environment, default=effective_settings("plan")["gpu"])
    p.add_argument("--dtype", setting="dtype")
    p.add_argument(
        "--base-quant",
        default=None,
        help="Base weight quant for --mode lora or rollout quant for --mode grpo (default dtype)",
    )
    p.add_argument(
        "--lora-rank",
        type=int,
        default=None,
        help="LoRA rank (positive for --mode lora, optional for --mode grpo)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch B, global batch for parallel, prompts per batch for GRPO",
    )
    p.add_argument("--seq-len", type=int, default=None, help="Sequence length T (splits prompt/gen for GRPO)")
    p.add_argument("--prompt-len", type=int, default=None, help="Prompt length or tensor token extent T")
    p.add_argument("--gen-len", type=int, default=None, help="Generation length for GRPO or parallel decoder")
    p.add_argument("--context-len", type=int, help="Tensor context extent S (default T)")
    p.add_argument("--group-size", type=int, default=None, help="GRPO group size for --mode grpo")
    p.add_argument("--grad-accum-steps", type=int, help="Gradient accumulation for train and LoRA")
    p.add_argument("--vram-reserve-gib", type=float, help="Per-GPU reserve for train, LoRA and GRPO")
    p.add_argument(
        "--lock-batch-size",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep the training batch fixed and consider concurrent jobs",
    )
    p.add_argument("--steps", type=int, default=None, help="Denoising steps for --mode diffusion")
    p.add_argument(
        "--world-size",
        "--num-gpus",
        type=int,
        default=None,
        help="Cluster GPU count (>= 1) for --mode grpo|parallel",
    )
    p.add_argument(
        "--strategy",
        type=_parse_parallel_strategy,
        help="Fixed layout for parallel, e.g. dp=2,tp=2,microbatches=3; omit to search",
    )
    p.add_argument(
        "--phase",
        choices=PARALLEL_PHASES,
        help="Parallel workload (defaults: train for tensors, both for decoders)",
    )
    p.add_argument("--train", action="store_true", help="plan in training mode for --mode fuse")
    p.add_argument(
        "--backward", action="store_true", help="include joint forward+backward blueprint for --mode fuse"
    )
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="activation rematerialization policy for --mode fuse --backward",
    )
    p.add_argument(
        "--mem-budget-mb",
        type=float,
        default=None,
        help="saved-activation memory budget in MB (> 0) for --mode fuse --backward",
    )
    p.add_argument("--max-regs", type=int, default=None, help="per-thread register ceiling for --mode fuse")
    p.add_argument(
        "--emit-tensorlean", action="store_true", help="emit Lean 4 KernelSpec skeleton for --mode fuse"
    )
    p.add_argument("--online", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def _cmd_plan(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    sample: str | None = None
    if a.frontend == "original" and a.inputs:
        if len(a.inputs) > 1:
            raise ValueError(
                "Use one --input specification for a PyTorch module or --from ir for named inputs"
            )
        sample, a.inputs = a.inputs[0], None
    subject: SemanticInput | None = ir_input(a, a.target)
    request: PlanRequest = PlanRequest(
        mode=a.mode,
        target=subject or a.target,
        gpu=a.constraints or a.gpu,
        dtype=a.dtype,
        input_spec=sample,
        base_quant=a.base_quant,
        lora_rank=a.lora_rank,
        world_size=a.world_size,
        strategy=a.strategy,
        phase=a.phase,
        group_size=a.group_size,
        batch_size=a.batch_size,
        seq_len=a.seq_len,
        prompt_len=a.prompt_len,
        context_len=a.context_len,
        gen_len=a.gen_len,
        steps=a.steps,
        online=a.online,
        train=a.train,
        backward=a.backward,
        grad_accum_steps=a.grad_accum_steps,
        vram_reserve_gib=a.vram_reserve_gib,
        lock_batch_size=a.lock_batch_size,
        recompute=a.recompute,
        mem_budget_mb=a.mem_budget_mb,
        max_regs=a.max_regs,
        emit_tensorlean=a.emit_tensorlean,
    )
    with (
        contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext(),
        _suppress_faketensor_logs(),
    ):
        rep: dict[str, Any] = request.execute()
    if a.mode == "fuse":
        from proofline.commands.verbs.blueprint import _render_blueprint

        a.html, a.d2k, a.mermaid = None, False, False
        _render_blueprint(a, rep)
        return
    from proofline.commands.summaries import (
        _print_distributed_summary,
        _print_train_saturation_summary,
    )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return

    if a.mode == "lora":
        print(
            f"[{rep['mode']}] {rep['model']} on {rep['device']} (rank={rep['lora_rank']}, base={rep['base_quant']}): "
            f"trainable={rep['trainable_params_M']:.2f}M ({rep['trainable_ratio_pct']:.3f}%)"
        )
        print(
            f"  VRAM={rep['vram_total_GiB']:.2f} GiB vs Full-FT={rep['vram_full_ft_GiB']:.1f} GiB "
            f"({rep['vram_savings_vs_full_ft_x']:.1f}x smaller) | fits={rep['fits_vram']} | "
            f"step={rep['T_step_ms']:.2f} ms ({rep['tokens_per_sec_ceiling']:.0f} tok/s, {rep['binding']})"
        )
    elif a.mode == "grpo":
        pb: dict[str, Any] = rep["phase_breakdown_ms"]
        print(
            f"[GRPO] {rep['model']} on {rep['num_gpus']}x{rep['device']} (B={rep['prompts_per_batch']}xG={rep['group_size']}): "
            f"step={rep['T_step_total_ms']:.1f} ms | rollout={pb['rollout_gen_ms']:.1f}ms ({rep['rollout_share_pct']:.1f}%) | "
            f"ref={pb['ref_logprob_fwd_ms']:.1f}ms | train={pb['policy_train_ms']:.1f}ms"
        )
        print(
            f"  Peak VRAM={rep['vram_peak_cluster_GiB']:.1f}/{rep['usable_vram_cluster_GiB']:.1f} GiB | fits={rep['fits_vram']}"
        )
        for tip in rep["advice"]:
            print(f"  -> {tip}")
    elif a.mode == "diffusion":
        print(
            f"[Diffusion] {rep['model']} on {rep['device']} ({rep['num_steps']} steps x CFG={rep['cfg_multiplier']}): "
            f"E2E={rep['T_e2e_stage_ms']:.2f} ms (abs={rep['T_e2e_abs_ms']:.2f} ms) | "
            f"per_step={rep['T_per_step_stage_ms']:.2f} ms | binding={rep['step_binding']}"
        )
    elif a.mode == "parallel":
        name: str = subject.name if subject else a.target
        if "TTFT_ms" in rep:
            from proofline.commands.summaries import print_distributed_llm

            print_distributed_llm(name, rep["device"], rep)
        else:
            _print_distributed_summary(name, rep, is_recommend=a.strategy is None)
    else:
        _print_train_saturation_summary(subject.name if subject else a.target, rep)
