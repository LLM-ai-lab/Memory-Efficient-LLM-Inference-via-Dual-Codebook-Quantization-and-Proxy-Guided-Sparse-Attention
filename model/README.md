# DCQ-SA weights

[中文](README.zh-CN.md) · [Dataset links](../datasets.txt)

Supply a local DCQ export with `--export /path/to/export`, or extract an external weight archive into the matching directory below. An export contains `manifest.json`, `weights/`, `high_precision.pt`, and `configuration/` with the model config and tokenizer. The [Model Zoo](../README.md#model-zoo) lists Baidu Netdisk downloads. ModelScope hosts the original checkpoints.

Built with Meta Llama 3 · [Model notices](Notice) · [Archive SHA-256](SHA256SUMS)

Save the selected archive under `model/`. From the repository root, verify its checksum before extraction. Look for `OK` beside the filename.

```bash
(cd model && sha256sum --ignore-missing -c SHA256SUMS)
```

| Model | Archive | Size (GiB) | Packed linears | Benchmark context |
|---|---|---:|---:|---:|
| Llama-3-8B | `llama3_8b_dcq.tar` | 5.25 | 224 | 8192 |
| Llama-2-13B | `llama2_13b_dcq.tar` | 6.57 | 280 | 4096 |
| Qwen3.5-4B text decoder | `qwen35_4b_dcq.tar` | 4.07 | 200 | 8192 |

The upstream checkpoints are available on ModelScope. Use the bundled model configuration for W4 inference, including the dynamic RoPE settings for Llama-3-8B. For Qwen chat mode, keep the upstream `chat_template.jinja` in the export’s `configuration/` directory. [Llama-3-8B Instruct](https://www.modelscope.cn/models/LLM-Research/Meta-Llama-3-8B-Instruct) · [Llama-2-13B base](https://www.modelscope.cn/models/modelscope/Llama-2-13b-ms) · [Qwen3.5-4B](https://www.modelscope.cn/models/Qwen/Qwen3.5-4B)

For example, extract an existing external archive with `tar -xf model/llama3_8b_dcq.tar -C model/`, or pass the extracted directory anywhere on disk with `--export`.

## Llama inference

Use the [Llama environment](../README.md#installation). These commands run the complete sparse path (`D`). Set `--arm B` for W4 with dense FlashAttention, or `--arm C` for W4 with dense INT8 KV. `--export` overrides the default checkpoint directory.

```bash
CUDA_VISIBLE_DEVICES=0 dcqsa-generate --model-name llama3_8b --chat \
  --prompt "Summarize the main facts from the report in one sentence." --max-new-tokens 64

CUDA_VISIBLE_DEVICES=0 dcqsa-generate --model-name llama2_13b \
  --prompt "The report describes heavy rain and a road closure. In summary," --max-new-tokens 48
```

## Qwen3.5-4B inference

Use a separate Python 3.10 environment. The experiment used PyTorch 2.4.1 with CUDA 12.1, Transformers 5.3.0, Triton 3.3.1, and FLA 0.3.2. Install the kernel dependencies in the order below.

```bash
python3.10 -m venv .venv-qwen
source .venv-qwen/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-qwen.txt
python -m pip install --no-deps triton==3.3.1 fla-core==0.3.2
python -m pip install flash-attn==2.6.3 --no-build-isolation
python -m pip install --no-deps -e .

CUDA_VISIBLE_DEVICES=0 dcqsa-generate --model-name qwen35_4b --chat \
  --prompt "Summarize the main facts from the report in one sentence." --max-new-tokens 64
```

The Qwen entry point performs text-only inference. Arm D uses sparse routing on the eight full-attention layers and maintains the 24 Gated DeltaNet layers. Arm B preserves dense full attention. Chat mode disables thinking to match the experiment's decoding setup.

The model archives retain the underlying model licenses and available use policies. [Project and third-party notices](../NOTICE.md)
