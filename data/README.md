# Preparing the generation benchmarks

Run the examples from the repository root after installing the [Llama environment](../README.md#installation). Keep downloaded [datasets](../datasets.txt) in `data/local/`. Use the [W4 packages](../model/README.md) for DCQ inference and a separate local FP16 checkpoint for the baseline.

[Model fingerprints](checkpoint_reference.json) · [Calibration settings](calibration_reference.json) · [Evaluation commands](../docs/reproduction.md)

A generation manifest is a UTF-8 JSONL file. Each row has a unique `id`, `dataset`, `subset`, `prompt` or `token_ids`, `references` and `max_new_tokens`. RULER adds `ruler_task`. LongBench classification tasks use `all_classes`. An optional `input_hash` is SHA-256 over the effective token IDs encoded as little-endian signed 64-bit integers. Use `--expect-count` during preparation to reject a count mismatch before writing.

## RULER

Follow the [NVIDIA RULER setup](https://github.com/NVIDIA/RULER) to obtain the generator, NIAH source text and NLTK data. Use the paths to [prepare.py](https://github.com/NVIDIA/RULER/blob/main/scripts/data/prepare.py) and the tokenizer. Use fresh output directories for new runs.

```bash
bash scripts/generate_ruler.sh /path/to/RULER/scripts/data/prepare.py \
  model/llama3_8b_dcq/configuration llama3_8b data/local/ruler_llama3_8b
bash scripts/generate_ruler.sh /path/to/RULER/scripts/data/prepare.py \
  model/llama2_13b_dcq/configuration llama2_13b data/local/ruler_llama2_13b
```

The script writes `manifest.jsonl` inside each output directory. It generates 100 prompts per task and window, or 800 per model. The four tasks are `niah_single_3`, `niah_multikey_1`, `niah_multivalue` and `vt`. Window pairs are 4,096/8,192 for 8B and 2,048/4,096 for 13B. The generation cap is 32 tokens for VT and 48 for the other tasks.

The script sets seed 43 for new samples. It uses the [upstream template names](https://github.com/NVIDIA/RULER/blob/main/scripts/data/template.py) `meta-llama3` and `base`. Set `RULER_LLAMA_TEMPLATE` for a different checkout or `RULER_PER_CELL` for a smaller test. Keep the generator version, source data and resulting manifest with the run. These commands generate a fresh sample at the specified size. The original 800 input hashes are not included.

## LongBench v1

Extract the [LongBench v1](https://github.com/THUDM/LongBench/tree/main/LongBench) task JSONL files into one directory. The converter uses the bundled task prompts and output limits. It shuffles examples within each task with seed 2909 and visits tasks in round-robin order. The example constructs a new 4,250-record sample. The original selection of 4,250 IDs is not bundled. Omit `--longbench-limit` and `--expect-count` to process all available examples.

```bash
dcqsa-prepare longbench --source data/local/longbench_raw \
  --longbench-limit 4250 --expect-count 4250 --output data/local/longbench.jsonl
```

Use `overall.macro_score_pct` for the mean across tasks. Check `overall.all_21_tasks` before comparing with Table 6. `overall.sample_mean_score_pct` gives the sample-weighted score.

## CrisisFACTS

Use `03-Evaluation/2023/01-mergeAnnotations/final-annotated-facts-results.json` from the [CrisisFACTS utilities](https://github.com/crisisfacts/utilities) and the [TREC data instructions](https://trec.nist.gov/data/crisis2023.html). The converter selects event days with at least three distinct useful facts. The output cap is 96 tokens. The 4,096-token limit on Llama-2-13B leaves 4,000 input tokens.

```bash
dcqsa-prepare crisisfacts --source data/local/final-annotated-facts-results.json \
  --output data/local/crisisfacts.jsonl
```

The command writes all eligible event days in your source file. To check the count before writing, add `--expect-count N` and replace `N` with the number of event days you expect after filtering. This option checks the count without changing the selection.

The input fingerprints for [8B](manifests/crisisfacts_llama3_8b_parity.csv) and [13B](manifests/crisisfacts_llama2_13b_parity.csv) cover the 2022 and 2023 collections. Use `dcqsa-eval --parity-csv` with the matching CSV if it covers all event days in your manifest. These two files contain hashes and lengths, without source reports or generated summaries.

## GSM8K

Use test JSONL with `question` and `answer` fields. The converter takes the final answer after `####` and preserves a supplied `prompt`. Without a prompt, it uses a minimal question/answer format for a new evaluation. Use the same formatted prompts for every method. The [test ID list](manifests/gsm8k_sample_ids.csv) specifies the order and output cap. It does not contain the paper's formatted prompts.

```bash
dcqsa-prepare gsm8k --source data/local/gsm8k/test.jsonl \
  --expect-count 1319 --output data/local/gsm8k.jsonl
```

Decoding stops at EOS or 256 tokens. `--gsm8k-stop-on-question` optionally enables a further stop before a subsequent question.
