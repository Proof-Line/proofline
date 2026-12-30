# Community Benchmark: DeepSeek-V4.1-Flash-1214 on 2× B300 & 1× GB300

- **Contributor**: `@Hanamantana` ([Issue #33](https://github.com/Proof-Line/proofline/issues/33))
- **Model**: `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`model_type: deepseek_v41`, official mixed MXFP4 routed experts + FP8 non-expert/Engram checkpoint, ~462–476 GiB total weights)
- **Workload**: `gen_len = 512` output tokens

## Live Measured Reference Points

| Hardware & Stack | Concurrency (`B`) | Measured Aggregate Throughput ↑ | Notes |
| --- | ---: | ---: | --- |
| `2× B300` (SGLang 1.0.1, official MXFP4/FP8) | `1` | `702.9 tok/s` | Native dual-B300 (`576 GiB` VRAM) |
| `2× B300` (SGLang 1.0.1, official MXFP4/FP8) | `4` | `1,088.0 tok/s` | Bounded low-concurrency serving |
| `2× B300` (SGLang 1.0.1, official MXFP4/FP8) | `8` | `1,430.1 tok/s` | Bounded low-concurrency serving |
| `1× GB300` (FLARE TP=1, native MXFP4 + MTP-7) | `1` | `644.0 tok/s` | Single GB300 (`288 GiB` HBM3e + Grace NVLink-C2C) |
| `1× GB300` (FLARE TP=1, native MXFP4 + MTP-7) | `8` | `1,253.7 tok/s` | Bounded low-concurrency serving |
| `1× GB300` (FLARE TP=1, native MXFP4 + MTP-7) | `16` | `2,016.8 tok/s` | Bounded low-concurrency serving |

## Diagnostic Changes Driven by This Report

1. Added `gb300` hardware preset (`extends: b300`, 288 GiB HBM3e, 8 TB/s HBM, 450 GB/s NVLink-C2C host link, 900 GB/s NVLink5).
2. Added `deepseek_v41` parsing in `load_hf_config` for Engram n-gram tables (`engram_num_embeddings × engram_head_dim`), DSpark/MTP drafter weights (`num_nextn_predict_layers`, `dspark_n_routed_experts`), mixed `quantization_config` (`quant_method: fp8`, `expert_dtype: fp4`), and `kv_source_layer_ids` hybrid KV accounting (fixing constant `5.00 MiB` KV clamping and false `fits=True` on `4× RTX PRO 6000`).
3. Propagated `--hourly-usd` into `[Serving Economics Ranking]` for matching primary devices, added `[Nx]DEVICE=USD` per-entry pricing in `--compare-gpus`, and added `--max-concurrency` for bounded-concurrency `$/1M` rankings.
