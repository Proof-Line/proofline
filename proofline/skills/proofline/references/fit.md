# Size an LLM deployment against latency and cost targets

Use `fit` to choose a device count, quantization and serving mode for a
specific prompt/output mix. For fleet queueing at a given arrival rate,
read `proofline skill cluster`.

```bash
proofline fit llama3-8b --gpu h100 --compare-gpus h100,2xh100 \
  --prompt-len 2048 --gen-len 256 --quant bf16 \
  --ttft-slo-ms 500 --tpot-slo-ms 30 --json
```

Lengths are tokens per request. For an exact cached prefix, pass
`--prompt-len T --context-len S`: T is new, S is the full context and
S − T tokens are already cached. For an expected hit rate instead, use
`--prompt-len FULL --prefix-hit RATE`. Set the time to first token (TTFT) and
time per output token (TPOT) in milliseconds. Use a preset or a local
model configuration; a remote Hub lookup requires `--online`.

1. The top-level result and `launch_configs` describe the primary offer
   (`--gpu` or `--constraints`). Identify alternatives in `economics` by
   `device`, `num_gpus`, price and `constraint_revision`.
   Re-run with the winning offer as primary to obtain its launch settings.
2. Require both `fits_vram` and `meets_slo`. For memory pressure, inspect
   `vram_weights_GiB`, `kv_per_seq_MiB` and `max_kv_batch_per_replica`.
   A model can fit yet yield zero throughput under a tight latency target.
3. Rank feasible rows by `best_usd_per_1m_output_tokens` and report
   `best_output_tok_per_s`, `recommended_mode` and `fleet_hourly_usd`.
   For prefill only (`--gen-len 0`), use `best_input_tok_per_s`,
   `best_usd_per_1m_input_tokens` and `best_prefill_ms` instead.

Read `TTFT_ms` and `TPOT_ms` in the selected mode's `colocated_best` or
`pd_disaggregated_best`. Cost per token at full throughput and hourly
cost at low demand can favor different choices. For `launch_configs.vllm`,
substitute the actual model path and match the modeled precision.

## Fit from two reusable images

```sh
proofline source compile --from llm llama3-8b -o build/model.json
proofline constraints --gpu h100 -o build/h100.json
proofline fit llama3-8b --gpu 2xh100 --hourly-usd 2.80 \
  --prompt-len 128 --context-len 512 --gen-len 64 --quant bf16 --json
proofline fit --from ir build/model.json --constraints build/h100.json \
  --num-gpus 2 --hourly-usd 2.80 \
  --prompt-len 128 --context-len 512 --gen-len 64 --quant bf16 --json
```

Both calls price the same two-device offer at $5.60 per hour. Compare
`semantic_revision`, `constraint_revision`, `kv_per_seq_MiB` and
`best_usd_per_1m_output_tokens`. Price and count belong to the offer;
the physical image pins one device. An omitted price on a detached image
means unknown, encoded as zero.

To compare offers add `--compare-gpus h200 --compare-constraints
4xbuild/h100.json=2.40`. Repeat `--compare-constraints [Nx]FILE[=USD]` for
more offers. Use `--model-ref` to point launch commands at deployed weights.

For a program compiled from Python, pass the saved image with `--from ir`
and select the same `--entry`, `--input`, `--member` and `--bind` syntax as
`source link`. A generic tensor graph models one invocation per prompt and
one per generated token. Keep symbolic axes `B` (batch), `T` (new tokens)
and `S` (context length) for the planner to bind. Use `--gen-len 0` for one
forward pass; inspect `best_requests_per_s` and `activation_peak_per_request_MiB`.
A fixed-shape entry runs once per replica. For example, from a checkout:

```sh
proofline source compile examples/physical/model.py -o build/projection.json
proofline fit --from ir build/projection.json --constraints build/h100.json \
  --entry Projection --input x=B,T,1024:fp32 --input weight=1024,64:fp32 \
  --quant fp32 --prompt-len 128 --gen-len 0 --html build/fit.html
```

MCP `proofline_fit` accepts inline Semantic IR as `target` and inline
Constraint IR as `constraints` in place of `gpu`. Use `num_gpus` and
`hourly_usd` for the main offer. Entries in `compare_gpus` may be GPU
selectors or objects containing `constraints` and the same offer fields.
