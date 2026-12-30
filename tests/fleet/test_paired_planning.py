"""Replay fixed and symbolic tensor jobs and compact decoders across all plan transports."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.source import from_spec

Record = dict[str, Any]


def _projection(shape: list[int | str]) -> Record:
    return from_spec(
        {
            "name": "project",
            "inputs": {"x": shape},
            "parameters": {"w": [128, 128]},
            "nodes": [
                {"op": "matmul", "inputs": ["x", "w"], "name": "hidden"},
                {"op": "matmul", "inputs": ["hidden", "w"], "name": "out"},
            ],
        }
    )


@pytest.fixture
def site() -> pl.SystemIR:
    with pl.use_config(
        {
            "catalogs": {
                "devices": {"station": {"extends": "h100", "name": "Station"}},
                "formats": {
                    "w4a16": {"aliases": ["compact"], "storage_bytes": 0.75},
                    "bf16": {"aliases": ["station_math"]},
                },
                "topologies": {
                    "rack": {
                        "extends": "h100_8gpu_ib_ndr_rail",
                        "scale_up_domain_size": 4,
                        "scale_up_bw_uni_gbs": 231.5,
                        "scale_up_symmem": False,
                    }
                },
            }
        }
    ):
        data: Record = pl.compile_system("station", topology="rack").to_dict()
    return pl.SystemIR.from_dict(json.loads(json.dumps(data)))


def test_locked_microbatch_can_accumulate_without_pipeline(site: pl.SystemIR) -> None:
    subject: pl.SemanticInput = pl.SemanticInput(_projection([3, 128]))
    engine: pl.Engine = pl.Engine(site, dtype="station_math")
    row: Record = engine.plan(subject, mode="parallel", world_size=1, batch_size=15)
    assert row["fixed_microbatch_size"] == 3
    best: Record = row["best"]
    assert best["batch_per_dp_microbatch"] == 3
    assert best["strategy"]["num_microbatches"] == 5
    assert best["global_batch_size"] == 15
    step: Record = pl.analyze_distributed_module(
        subject,
        gpu=site.device,
        dtype="station_math",
        interconnect=site.interconnect(1),
        strategy=pl.ParallelStrategy(num_microbatches=5),
    )
    assert best["T_step_floor_us"] == step["T_step_floor_us"]
    assert best["model_work_flops_per_gpu"] == step["model_work_flops_per_gpu"]
    assert step["semantic_revision"] == row["semantic_revision"]
    impossible: Record = engine.plan(subject, mode="parallel", world_size=4, batch_size=11)
    assert impossible["best"] is None and impossible["num_candidates"] == 0
    assert "microbatch of 3" in " ".join(impossible["advice"])
    implied: Record = engine.plan(subject, mode="parallel", world_size=4)
    for candidate in [implied["best"], *implied["pareto_frontier"]]:
        strategy: Record = candidate["strategy"]
        assert candidate["global_batch_size"] == 3 * strategy["dp"] * strategy["num_microbatches"]


@pytest.mark.parametrize(
    ("mode", "kwargs", "args"),
    [
        ("parallel", {"world_size": 8, "batch_size": 24}, ["--world-size", "8", "--batch-size", "24"]),
        (
            "train",
            {"grad_accum_steps": 3, "vram_reserve_gib": 0, "lock_batch_size": True},
            ["--grad-accum-steps", "3", "--vram-reserve-gib", "0", "--lock-batch-size"],
        ),
        ("lora", {"base_quant": "compact", "lora_rank": 8}, ["--base-quant", "compact", "--lora-rank", "8"]),
        ("diffusion", {"steps": 14}, ["--steps", "14"]),
        ("fuse", {"backward": True}, ["--backward"]),
    ],
)
def test_fixed_plans_portable_across_transports(
    site: pl.SystemIR,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    kwargs: Record,
    args: list[str],
) -> None:
    image: Record = _projection([6, 128])["program"]
    model: Path = tmp_path / "model.json"
    device: Path = tmp_path / "site.json"
    model.write_text(json.dumps(image))
    device.write_text(json.dumps(site.to_dict()))
    query: Record = {"mode": mode, "dtype": "station_math", **kwargs}
    sdk: Record = pl.Engine(device).plan(model, **query)
    main(
        [
            "plan",
            "--from",
            "ir",
            str(model),
            "--constraints",
            str(device),
            "--mode",
            mode,
            "--dtype",
            "station_math",
            *args,
            "--json",
        ]
    )
    cli: Record = json.loads(capsys.readouterr().out)
    wire: Record = dispatch("proofline_plan", {"target": image, "constraints": site.to_dict(), **query})
    assert cli == json.loads(json.dumps(sdk)) == json.loads(json.dumps(wire))
    assert sdk["semantic_revision"] == pl.SemanticInput(image).revision
    assert sdk["constraint_revision"] == site.device.revision()
    assert sdk["system_revision"] == site.revision()
    if mode == "parallel":
        best: Record = sdk["best"]
        assert best["batch_per_dp_microbatch"] == 6
        assert best["interconnect"]["bw_uni_gbs"] == 231.5
        assert best["interconnect"]["ranks_per_node"] == 4
        assert best["interconnect"]["supports_symmetric_mem"] is False
        assert sdk["symmetric_sol_upgrade_gain"] is None
    if mode == "train":
        assert sdk["batch_domain"] == "fixed"
        assert sdk["batch_size_current"] == sdk["B_saturation"] == 6
        assert sdk["multi_job_packing"]
    if mode == "lora":
        assert sdk["frozen_base_bytes"] == 0.75 * 128**2
        assert sdk["weight_reads"] == 2 * 128**2
        assert sdk["trainable_params_M"] == round(8 * 256 / 1e6, 3)


def test_symbolic_jobs_preserve_batch_and_canonical_storage(site: pl.SystemIR) -> None:
    model: pl.SemanticInput = pl.SemanticInput(_projection(["B", "T", 128]))
    engine: pl.Engine = pl.Engine(site, dtype="compact")
    plan: Record = engine.plan(model, mode="train", batch_size=5, seq_len=11)
    dag = model.dag("bf16", batch_size=5, prompt_len=11, training=True)
    assert plan["saved_activation_bytes"] == sum(n.act_save_bytes for n in dag.nodes)
    assert plan["external_input_bytes"] == 5 * 11 * 128 * 2
    assert plan["forward_flops"] == 4 * 5 * 11 * 128**2
    study: Record = engine.plan(model, mode="parallel", world_size=4, batch_size=16, seq_len=11)
    assert "fixed_microbatch_size" not in study
    assert study["best"]["global_batch_size"] == 16
    assert study["best"]["batch_per_dp_microbatch"] >= 1
    assert study["constraint_revision"] == plan["constraint_revision"]
    slow = replace(site, topology=replace(site.topology, scale_up_bw_uni_gbs=2.0))
    assert slow.interconnect(4).bw_uni_gbs == 2.0
    assert slow.revision() != site.revision()
    assert slow.device.revision() == site.device.revision()


def test_shared_decode_packing_and_checkpoint_replay(site: pl.SystemIR) -> None:
    model: pl.SemanticInput = pl.SemanticInput(pl.compile_serving_ir("llama3-8b"))
    job = pl.workload_from_llm(model, gpu=site.device, quant="compact")
    other = pl.workload_from_llm(model, gpu=site.device, quant="w4a16", prompt_len=64)
    wide = pl.workload_from_llm(model, gpu=site.device, quant="bf16")
    assert job.semantic_revision == model.revision
    assert job.weight_key == other.weight_key != wide.weight_key
    assert job.shared_static_vram_bytes < wide.shared_static_vram_bytes
    engine = pl.Engine(site)
    common: Record = {
        "action": "train",
        "checkpoint_mode": "sync_parallel_fs",
        "checkpoint_interval_min": 7.5,
        "tp": 2,
        "pp": 2,
        "world_size": 8,
    }
    train: Record = engine.cluster(model, **common)
    assert train["reliability"]["active_checkpoint_interval_min"] == 7.5
    assert train["system_revision"] == site.revision()
    assert train == dispatch(
        "proofline_cluster", {**common, "model": model.document, "constraints": site.to_dict()}
    )
    serve: Record = engine.cluster(model, prompt_len=512, gen_len=16)
    assert serve == dispatch(
        "proofline_cluster",
        {
            "action": "serve",
            "model": model.document,
            "constraints": site.to_dict(),
            "prompt_len": 512,
            "gen_len": 16,
        },
    )


@pytest.mark.parametrize("tied", [False, True])
def test_wide_vocabulary_in_a_packed_decoder(site: pl.SystemIR, tied: bool) -> None:
    from proofline.serving.models import MODEL_PRESETS, LLMConfig

    cfg: LLMConfig = replace(
        MODEL_PRESETS["llama3-8b"],
        tie_word_embeddings=tied,
        unquantized_embeddings=True,
        unquantized_lm_head=True,
    )
    decoder: pl.SemanticInput = pl.SemanticInput(pl.compile_serving_ir(cfg))
    engine: pl.Engine = pl.Engine(site)
    check: Record = engine.check(decoder, quant="compact", prompt_len=16, gen_len=8).payload()
    parallel: Record = engine.plan(
        decoder, mode="parallel", dtype="compact", world_size=1, seq_len=16, batch_size=1
    )
    adapter: Record = engine.plan(decoder, mode="lora", base_quant="compact")
    query: Record = {
        "action": "train",
        "quant": "compact",
        "world_size": 1,
        "tp": 1,
        "pp": 1,
        "seq_len": 16,
        "global_batch_seqs": 1,
    }
    train: Record = engine.cluster(decoder, **query)
    expected: float = check["vram_weights_GB"] * 1e9 / 2**30
    assert parallel["best"]["vram_weights_per_gpu_GiB"] == pytest.approx(expected)
    assert adapter["vram_frozen_base_GiB"] == pytest.approx(expected, abs=0.0005)
    assert train["vram_breakdown_GiB"]["weights"] == pytest.approx(expected, abs=0.0005)
    compact: LLMConfig = replace(cfg, unquantized_lm_head=False, unquantized_embeddings=False)
    uniform: Record = engine.cluster(pl.compile_serving_ir(compact), **query)
    for component in ("grads", "optimizer", "activations"):
        assert train["vram_breakdown_GiB"][component] == uniform["vram_breakdown_GiB"][component]
    delta: float = (2 - int(tied)) * cfg.d_model * cfg.vocab_size * (2 - 0.75) / 2**30
    assert train["reliability"]["unique_checkpoint_GiB"] == pytest.approx(
        uniform["reliability"]["unique_checkpoint_GiB"] + delta, abs=0.01
    )


def test_replay_one_strategy_with_detached_fabric(
    site: pl.SystemIR,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model: Record = _projection([4, 128])
    subject: pl.SemanticInput = pl.SemanticInput(model)
    saved: Path = tmp_path / "model.json"
    system: Path = tmp_path / "system.json"
    saved.write_text(json.dumps(model))
    system.write_text(json.dumps(site.to_dict()))
    strategy: pl.ParallelStrategy = pl.ParallelStrategy(dp=2, tp=2, num_microbatches=3)
    engine: pl.Engine = pl.Engine(site, dtype="bf16")
    fixed: Record = engine.plan(subject, mode="parallel", strategy=strategy, batch_size=24)
    assert fixed["strategy"] == strategy.to_dict()
    assert fixed["world_size"] == 4 and fixed["batch_per_dp_microbatch"] == 4
    assert fixed["interconnect"]["bw_uni_gbs"] == 231.5
    main(
        [
            "plan",
            "--from",
            "ir",
            str(saved),
            "--constraints",
            str(system),
            "--dtype",
            "bf16",
            "--mode",
            "parallel",
            "--strategy",
            "dp=2,tp=2,microbatches=3",
            "--batch-size",
            "24",
            "--json",
        ]
    )
    cli: Record = json.loads(capsys.readouterr().out)
    wire: Record = dispatch(
        "proofline_plan",
        {
            "target": model,
            "constraints": site.to_dict(),
            "dtype": "bf16",
            "mode": "parallel",
            "strategy": strategy.to_dict(),
            "batch_size": 24,
        },
    )
    assert fixed == wire == cli
    with pytest.raises(ValueError, match="requires 4 ranks"):
        engine.plan(subject, mode="parallel", strategy=strategy, world_size=8)
    with pytest.raises(ValueError, match="divisible"):
        engine.plan(subject, mode="parallel", strategy=strategy, batch_size=23)
    with pytest.raises(ValueError, match="fixes the input batch"):
        engine.plan(subject, mode="parallel", strategy=strategy, batch_size=12)
    ranking: Record = engine.plan(subject, mode="parallel", world_size=4, batch_size=24)
    best: Record = ranking["best"]
    replay: Record = engine.plan(subject, mode="parallel", strategy=best["strategy"], batch_size=24)
    assert replay["T_step_floor_us"] == best["latency_us"]
    assert replay["global_samples_per_sec"] == best["throughput_per_sec"]


def test_parallel_decoder_can_select_generation_or_training(site: pl.SystemIR) -> None:
    from proofline.serving.models import MODEL_PRESETS

    image: Record = pl.compile_serving_ir(replace(MODEL_PRESETS["llama3-8b"], n_layers=2))
    engine: pl.Engine = pl.Engine(site, dtype="bf16")
    query: Record = {"mode": "parallel", "strategy": {"dp": 2}, "batch_size": 6, "prompt_len": 128}
    train: Record = engine.plan(image, **query, phase="train")
    assert train["phase"] == "train" and train["batch_per_dp_microbatch"] == 3
    assert train["model_work_flops_per_gpu"] > 0
    serve: Record = engine.plan(image, **query, phase="decode", gen_len=16)
    assert serve["phase"] == "decode" and serve["TPOT_mean_ms"] > 0
    assert serve == dispatch(
        "proofline_plan",
        {
            "target": image,
            "constraints": site.to_dict(),
            "dtype": "bf16",
            **query,
            "phase": "decode",
            "gen_len": 16,
        },
    )
    assert train["semantic_revision"] == serve["semantic_revision"]
    assert train["constraint_revision"] == serve["constraint_revision"]


def test_detached_request_mix_and_checkpoint_policy(
    site: pl.SystemIR,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model: Record = pl.compile_serving_ir("llama3-8b")
    image: Path = tmp_path / "model.json"
    device: Path = tmp_path / "site.json"
    image.write_text(json.dumps(model))
    device.write_text(json.dumps(site.to_dict()))
    common: list[str] = [
        "--from",
        "ir",
        str(image),
        "--constraints",
        str(device),
        "--world-size",
        "8",
        "--json",
    ]
    mix: list[Record] = [
        {"prompt_len": 128, "gen_len": 32, "weight": 4},
        {"prompt_len": 1024, "gen_len": 256},
    ]
    with pl.use_config({"defaults": {"fleet": {"chunked_prefill": False, "layerwise_kv_transfer": False}}}):
        engine: pl.Engine = pl.Engine(site)
        main(["cluster", "serve", *common, "--request-mix", json.dumps(mix)])
        cli: Record = json.loads(capsys.readouterr().out)
        wire: Record = dispatch(
            "proofline_cluster",
            {
                "action": "serve",
                "model": model,
                "world_size": 8,
                "constraints": site.to_dict(),
                "request_mix": mix,
            },
        )
        assert cli == wire == engine.cluster(image, world_size=8, request_mix=mix)
        context = {
            "engine": "test",
            "engine_version": "1.0",
            "weights_revision": "weights-1",
            "concurrency": 8,
            "window_id": "run-1",
            "expected_requests": 100,
        }
        main(
            [
                "cluster",
                "serve",
                *common,
                "--arrival-qps",
                "2",
                "--serving-context",
                json.dumps(context),
            ]
        )
        bound = json.loads(capsys.readouterr().out)
        options: Record = {
            "world_size": 8,
            "arrival_qps": 2,
            "serving_context": context,
        }
        assert (
            bound
            == dispatch(
                "proofline_cluster",
                {
                    "action": "serve",
                    "model": model,
                    "constraints": site.to_dict(),
                    **options,
                },
            )
            == engine.cluster(image, **options)
        )
        assert bound["serving_identity"].items() >= context.items()
        assert bound["serving_identity"]["chunked_prefill"] is False
        assert (
            engine.cluster(image, **{**options, "world_size": 4})["deployment_revision"]
            != bound["deployment_revision"]
        )
        with pytest.raises(ValueError, match="arrival_qps"):
            engine.cluster(image, serving_context=context)
        with pytest.raises(ValueError, match="expected_requests"):
            engine.cluster(
                image,
                arrival_qps=2,
                serving_context={**context, "expected_requests": True},
            )
    main(
        [
            "cluster",
            "recommend-train",
            *common,
            "--ckpt-mode",
            "sync_parallel_fs",
            "--ckpt-interval-min",
            "17",
        ]
    )
    recommendation: Record = json.loads(capsys.readouterr().out)
    assert recommendation == dispatch(
        "proofline_cluster",
        {
            "action": "recommend_train",
            "model": model,
            "world_size": 8,
            "constraints": site.to_dict(),
            "checkpoint_mode": "sync_parallel_fs",
            "checkpoint_interval_min": 17,
        },
    )
    assert recommendation["best"]["reliability"]["active_checkpoint_interval_min"] == 17
    assert recommendation["system_revision"] == site.revision()


def test_tensor_training_preserves_context_and_new_token_axes(
    site: pl.SystemIR,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model: Record = from_spec(
        {
            "name": "project",
            "inputs": {"q": ["B", "T", 128], "k": ["B", "S", 128]},
            "parameters": {"w": [128, 128]},
            "nodes": [
                {"op": "matmul", "name": "query", "inputs": ["q", "w"]},
                {"op": "matmul", "name": "context", "inputs": ["k", "w"]},
            ],
            "outputs": ["query", "context"],
        }
    )
    image: Path = tmp_path / "model.json"
    device: Path = tmp_path / "site.json"
    image.write_text(json.dumps(model))
    device.write_text(json.dumps(site.to_dict()))
    query: Record = {"dtype": "compact", "prompt_len": 5, "context_len": 37, "batch_size": 3}
    engine: pl.Engine = pl.Engine(site)
    train: Record = engine.plan(image, mode="train", **query)
    work: int = 2 * 3 * (5 + 37) * 128**2
    assert train["parameter_elements"] == 128**2
    assert train["external_input_bytes"] == 2 * 3 * (5 + 37) * 128
    assert train["forward_flops"] == pytest.approx(work)
    main(
        [
            "plan",
            "--from",
            "ir",
            str(image),
            "--constraints",
            str(device),
            "--dtype",
            "compact",
            "--mode",
            "train",
            "--prompt-len",
            "5",
            "--context-len",
            "37",
            "--batch-size",
            "3",
            "--json",
        ]
    )
    assert train == json.loads(capsys.readouterr().out)
    assert train == dispatch(
        "proofline_plan",
        {
            "target": model,
            "constraints": site.to_dict(),
            "mode": "train",
            **query,
        },
    )
    step: Record = engine.plan(image, mode="parallel", strategy={"tp": 1}, phase="forward", **query)
    assert step["model_work_flops_per_gpu"] == pytest.approx(work)
    ranking: Record = engine.plan(image, mode="parallel", world_size=1, phase="forward", **query)
    assert ranking["best"]["model_work_flops_per_gpu"] == pytest.approx(work)
