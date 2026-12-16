#!/usr/bin/env bash
set -euo pipefail

# Four retrieval tasks at two context lengths, 100 prompts per cell by default.
per_cell=${RULER_PER_CELL:-100}
if [[ ! $per_cell =~ ^[1-9][0-9]*$ ]]; then
  echo "RULER_PER_CELL must be a positive integer" >&2
  exit 2
fi

if [[ $# != 4 ]]; then
  echo "Usage: $0 RULER_PREPARE_PY TOKENIZER_DIR {llama3_8b|llama2_13b} OUTPUT_DIR" >&2
  exit 2
fi

prepare=$(realpath "$1")
tokenizer=$(realpath "$2")
model=$3
mkdir -p "$4"
output=$(realpath "$4")
repo=$(cd "$(dirname "$0")/.." && pwd)
case "$model" in
  llama3_8b) lengths=(4096 8192); template=${RULER_LLAMA_TEMPLATE:-meta-llama3} ;;
  llama2_13b) lengths=(2048 4096); template=base ;;
  *) echo "Unsupported model $model" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
for length in "${lengths[@]}"; do
  for task in niah_single_3 niah_multikey_1 niah_multivalue vt; do
    (
      cd "$(dirname "$prepare")"
      python "$prepare" --save_dir "$output/$length" --task "$task" \
        --tokenizer_path "$tokenizer" --tokenizer_type hf --max_seq_length "$length" \
        --model_template_type "$template" --num_samples "$per_cell" --random_seed 43 --chunk_idx 0 --chunk_amount 1
    )
  done
done
cd "$repo"
python -m dcqsa.evaluation.prepare ruler --model-name "$model" --source "$output" --output "$output/manifest.jsonl" --expect-count "$((8 * per_cell))"
