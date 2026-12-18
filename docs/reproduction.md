# DCQ-SA evaluation guide

[中文](reproduction.zh-CN.md) · [Data preparation](../data/README.md) · [Weight packages](../model/README.md)

## Scope

The Llama commands support local W4 calibration, generation, quality evaluation on four generation benchmarks, and paired timing for arms A–D. The [Qwen environment](../model/README.md#qwen35-4b-inference) supports single-request text generation for arms B and D. The paper also reports multiple-choice and perplexity scores, third-party baselines, operator profiles and CPU offloading measurements. The separate scripts for these experiments are outside the scope of this release.

## Environment and models

| Model | Benchmark limit | Transformers | Runtime |
|---|---:|---|---|
| Llama-3-8B Instruct | 8,192 | 4.51.0 | [Llama setup](../README.md#installation), dynamic RoPE for extended fixed trajectories |
| Llama-2-13B base | 4,096 | 4.51.0 | Native context window |
| Qwen3.5-4B text | 8,192 | 5.3.0 | Triton 3.3.1, FLA 0.3.2 in a separate environment |

The experiments used one NVIDIA A800 80 GB GPU, PyTorch 2.4.1, CUDA 12.1 and FlashAttention 2.6.3. Use the [archive checksums](../model/SHA256SUMS) and [model fingerprints](../data/checkpoint_reference.json) to identify the exports. Qwen maintains KV states for its eight global attention layers. The 24 Gated DeltaNet layers keep their recurrent state.

## Weight search

Use separate WikiText-2 training and validation files. Each window contains 2,048 tokens. The search uses 128 training windows, eight local validation windows and 32 separate windows for the model-level loss. Candidate E is tested before D in a single pass of each family. Group size 128 and two 4-bit indices give 4.03125 nominal bits per quantized weight. The original 8B search used existing C/D/E candidates. Fresh calibration can produce a different export.

[Quantization commands](../README.md#quantization) · [Calibration settings](../data/calibration_reference.json)

Keep the run directory private. It retains source paths for consistency checks. The final export stores portable metadata and relative matrix paths. Share the model directory together with the applicable license and attribution.

## Task quality

The paper uses batch size 1 except for the static batches in Table 4. For Tables 5 and 6 the per-model counts are as follows.

| Benchmark | Llama sample size | Benchmark | Llama sample size |
|---|---:|---|---:|
| ARC | 869 | GLUE/RTE | 277 |
| BoolQ | 2,000 | WikiText-2 | 3,760 source lines |
| MMLU | 12,042 | GSM8K | 1,319 |
| OpenBookQA | 500 | LongBench | 4,250 |
| PIQA | 1,838 | RULER | 800 prompts |
| WinoGrande | 1,267 | CrisisFACTS | [Eligible event days](../data/README.md#crisisfacts) |

The counts describe the paper. The [data guide](../data/README.md) identifies the input fingerprints included with this release. To compare methods, keep the same tokenizer, prompt formatting, IDs and order. Use a distinct output path for each configuration and backend. Completed evaluations are reused only if the metadata matches.

```bash
CUDA_VISIBLE_DEVICES=0 dcqsa-eval --model-name llama2_13b --arm D --legacy-decode \
  --export model/llama2_13b_dcq --dataset ruler \
  --manifest data/local/ruler_llama2_13b/manifest.jsonl \
  --fail-on-truncation --output runs/ruler_13b_d.json

CUDA_VISIBLE_DEVICES=0 dcqsa-eval --model-name llama2_13b --arm D --legacy-decode \
  --export model/llama2_13b_dcq --dataset crisisfacts \
  --manifest data/local/crisisfacts.jsonl \
  --output runs/crisisfacts_13b_d.json
```

- Table 2(a) uses the Table 6 RULER sample. Run `--arm B`, `--arm fp16_k4`, `--arm int8_k8` and `--arm D` on the same manifest. Keep all eight task/window cells equally represented.
- LongBench averages 21 task scores equally. Use `--dataset longbench` and the prepared JSONL file.
- GSM8K uses greedy decoding and exact match at EOS or 256 tokens. Use `--dataset gsm8k`.
- For CrisisFACTS, you can check your manifest size during data preparation with `--expect-count N`. Replace `N` with your expected number of eligible event days. To verify the original input hashes for Llama-2-13B, add `--parity-csv data/manifests/crisisfacts_llama2_13b_parity.csv` to the evaluation command if the CSV covers all selected IDs.
- CrisisFACTS uses greedy decoding to EOS or 96 tokens. ROUGE-L F1 compares the prediction with the concatenated facts. Fact F1 averages token F1 over individual references. For the paired comparison, join FP16 and DCQ-SA predictions by event-day ID and keep pairs with both summaries nonempty. The overall score includes empty predictions.

## KV cache storage

The KV columns in Tables 7(a) and 9 give the mean logical storage per request in MiB. Table B.1 uses the same calculation at fixed lengths. Count the tokens in the cache when each request ends, then average the request totals. A scoring request caches only the prompt. For generation, add the actual number of decoding steps to the prompt length. Prefill already produces the first output token. Unused capacity and temporary workspaces do not count toward logical KV storage.

Dense FP16 or BF16 attention uses `4d` bytes per cached token per KV head in each layer, where `d` is the head dimension. DCQ-SA stores all historical keys and values in INT8, two FP16 scales and an INT4 key proxy. These require `2d + 4 + d/2` bytes per token. Each KV head also has a fixed FP16 buffer for 64 tokens and two sets of page indices for the current and next steps. For a cache of length `L`, the default page budget is `S = ceil(ceil(L / 16)^(2/3))`. The total per head per layer is `L × (2d + 4 + d/2) + 64 × 4d + 8S` bytes. Sum over the KV heads and attention layers and divide by `2^20` for MiB.

For Qwen3.5-4B, count only the eight global attention layers, each with four KV heads of dimension 256. The recurrent states of the 24 Gated DeltaNet layers and the routing workspace appear separately in the allocation breakdown. At 2,048 cached tokens, DCQ-SA uses 42.26 MiB of logical KV storage on this model.

| Output | What it measures |
| --- | --- |
| `kv_bytes`, `kv_mib` | Logical KV by component and in total. A `dcqsa-bench` row covers the whole batch. |
| `overall.kv_mean_mib` | Mean logical KV per request in a Llama `dcqsa-eval` report. For individual Qwen runs, average `kv_mib` over requests. |
| `cache_allocated_bytes`, `cache_allocated_mib`, `overall.cache_allocated_mean_mib` | Allocated cache buffers by component, in total and averaged over requests. Use allocation for Table 2(a). |
| `peak_allocated_gib` | Peak GPU memory allocated during the request or batch. |

Generation, evaluation and benchmark reports identify this convention with `kv_accounting = logical_v1`. Start a new output file when switching from older reports that used `kv_bytes` for allocated buffers.

## Fixed-trajectory timing

Use one visible GPU. The default benchmark rotates the arm order and runs five rounds. Create a UTF-8 JSON file with `id`, `input_ids` and `output`. Each input is a list of token IDs. A static batch uses a rectangular list of lists. For replay, include `reference_ids` with exactly `output` tokens for every request. Omitting it gives fixed-length greedy decoding. The original token trajectories are not bundled. A new trajectory defines a separate measurement.

```bash
CUDA_VISIBLE_DEVICES=0 dcqsa-bench --model-name llama3_8b \
  --model checkpoints/llama3_8b --export model/llama3_8b_dcq \
  --arms ABCD --legacy-decode --manifest data/local/case.json \
  --rounds 5 --output runs/paired.json
python scripts/summarize_timing.py runs/paired.json
```

For a 15,360/1,024 or 1,024/15,360 load, add `--context-limit 16384` and use the matching 8B dynamic RoPE configuration on both paths. The `--legacy-decode` option changes only the decode kernels.

All generation experiments use the same timing window. The wall timer starts immediately before KV cache creation and stops after GPU synchronization following the last output token. Each request or static batch uses a fresh cache. Model loading, input preparation and warmup precede timing.

CUDA events measure prefill and decoding separately. Prefill starts before cache creation and ends after the first output token is selected. Each subsequent token requires one decoding step across the entire batch. Mean step latency (`step_ms`) equals cumulative decoding time divided by the actual number of decoding steps.

Both throughput metrics use the full elapsed wall time (`wall_s`). Total throughput (`total_tok_s`) counts input and output tokens. Output throughput (`output_tok_s`) counts only generated tokens. For a batch, sum token counts across all requests. Each `dcqsa-eval` invocation processes one manifest. Use a separate output file for each trial. Reports record the timing boundaries under `timing_protocol`.

| Table | Protocol |
|---|---|
| 2(b) | Six fixed trajectories, four arms and five paired trials per configuration. Time ratios use medians on common successful rounds. The separate Attn+KV profile samples the first, middle and last 32 steps. |
| 3 | Five timing trials per routing configuration. Routing metrics exclude refresh steps for DCQ. Quest includes all steps. |
| 4 | 1,024 input tokens, 48 output tokens, five attempts per configuration. Retrieval uses 128 prompts. Attn+KV covers all 47 steps. Some paired and batch trials used a shared GPU. OOM has no speedup against the failed baseline. |
| 7(a) | Five timing trials per configuration. Throughput counts input and output tokens. The timing subsets contain 16 RULER prompts and 16 CrisisFACTS event days. |
| 7(b) | Five timing trials per configuration. Each request uses 1,024 input tokens and 1,024 output tokens, with 1,023 decoding steps. Throughput counts only output tokens. |
| 8 | The resident and offload configurations each use six event days per model and five timing trials. |
| 9 | We evaluate Qwen3.5-4B on subsets of RULER and CrisisFACTS. |

A decode-step speedup measures the time per incremental forward pass. The full-request speedup also includes prefill. In the 13B batch-32 row of Table 4 in the paper, the respective ratios are 3.64× and 1.05×.
