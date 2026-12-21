<h1 align="center">DCQ-SA</h1>

<p align="center">
  <strong>Memory-Efficient LLM Inference via Dual-Codebook Quantization and Proxy-Guided Sparse Attention</strong>
</p>

<p align="center">
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.4.1" src="https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="CUDA 12.1" src="https://img.shields.io/badge/CUDA-12.1-5B8412?logo=nvidia&amp;logoColor=white">
  <a href="docs/methods.md"><img alt="Method documentation" src="https://img.shields.io/badge/Docs-Method-127C73"></a>
</p>

<p align="center">
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#model-zoo">Model Zoo</a> ·
  <a href="#main-results">Main results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#inference">Inference</a> ·
  <a href="docs/reproduction.md">Reproduction</a>
</p>

<p align="center">
  <img src="figs/fig1.png" width="100%" alt="DCQ-SA reconstructs weights with a joint codebook lookup, ranks KV pages with INT4 key proxies, and attends to selected INT8 states and protected FP16 tokens.">
</p>

**DCQ-SA reduces peak GPU memory by 54.9% to 66.3%** across 12 benchmarks on three models. Each weight has a 4-bit index, and each group of 128 weights shares a 4-bit scale index. During decoding, INT4 key proxies select pages from the INT8 KV cache. Unselected pages remain available to later queries.

## Model Zoo

Built with Meta Llama 3 · [Model notices](model/Notice)

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Context</th>
      <th>Size<br>GiB</th>
      <th>Avg.<br>% ↑</th>
      <th>LongBench<br>Score ↑</th>
      <th>RULER<br>% ↑</th>
      <th>Baidu<br>Netdisk</th>
    </tr>
  </thead>
  <tbody>
    <tr align="center">
      <td align="left"><a href="model/README.md#llama-inference"><strong>Llama-3-8B</strong></a></td>
      <td>8,192</td><td>5.25</td><td>72.79</td><td>41.05</td><td>95.22</td>
      <td><a href="https://pan.baidu.com/s/1r1XoTFftRCEfankrY6BNtA?pwd=wknu">Download</a><br><code>wknu</code></td>
    </tr>
    <tr align="center">
      <td align="left"><a href="model/README.md#llama-inference"><strong>Llama-2-13B</strong></a></td>
      <td>4,096</td><td>6.57</td><td>59.66</td><td>22.17</td><td>93.66</td>
      <td><a href="https://pan.baidu.com/s/1vFjIXYA5642R5YKKMLyAsQ?pwd=qim8">Download</a><br><code>qim8</code></td>
    </tr>
    <tr align="center">
      <td align="left"><a href="model/README.md#qwen35-4b-inference"><strong>Qwen3.5-4B</strong></a></td>
      <td>8,192</td><td>4.07</td><td>78.60</td><td>38.79</td><td>100.00</td>
      <td><a href="https://pan.baidu.com/s/1VGgv6o6gktCbbKBu_e0_1g?pwd=79j4">Download</a><br><code>79j4</code></td>
    </tr>
  </tbody>
</table>

- **Weights.** Each archive contains a DCQ W4 export. Qwen3.5-4B uses the text decoder only. [Archive names and setup](model/README.md)
- **Evaluation.** Context is the benchmark token limit. Avg. is mean accuracy on seven understanding tasks. LongBench averages 21 tasks. Each Llama model uses 800 RULER prompts. We evaluate Qwen3.5-4B on subsets of RULER and CrisisFACTS. See Tables 5, 6 and 9.

## Main results

### LongBench

Each cell shows **baseline → DCQ-SA**. Llama uses FP16 with FlashAttention as its baseline. Qwen uses BF16 with FlashAttention 2 and caches tokens in its eight global attention layers.

| Model | Score ↑ | Peak GPU · GiB ↓ | KV cache · MiB ↓ | Peak saved |
|:---|---:|---:|---:|---:|
| Llama-3-8B | 41.89 → 41.05 | 16.88 → **7.02** | 824.78 → 529.87 | **58.4%** |
| Llama-2-13B | 22.71 → 22.17 | 27.95 → **9.41** | 3,069.08 → 1,992.82 | **66.3%** |
| Qwen3.5-4B | 40.52 → 38.79 | 9.14 → **4.12** | 204.08 → 130.35 | **54.9%** |

Peak is the maximum GPU allocation. KV is mean logical cache storage, including routing data. Scores and memory come from Tables 6, 7(a) and 9.

### End-to-end inference

One NVIDIA A800 80 GB GPU, batch size 1, 1,024 input tokens and 1,024 fixed output tokens. 8B denotes Llama-3-8B and 13B denotes Llama-2-13B. Time includes prefill and decoding. Speedup is relative to FP16 with FlashAttention on the same model.

| Method | 8B · s ↓ | 8B · tok/s ↑ | 8B speedup | 13B · s ↓ | 13B · tok/s ↑ | 13B speedup |
|:---|---:|---:|---:|---:|---:|---:|
| FP16 + FA | 21.66 | 47.27 | 1.00× | 28.57 | 35.84 | 1.00× |
| GPTQ-Marlin | 20.74 | 49.38 | 1.04× | 26.15 | 39.16 | 1.09× |
| AWQ | 54.66 | 18.73 | 0.40× | 63.96 | 16.01 | 0.45× |
| SINQ | 61.28 | 16.71 | 0.35× | 78.01 | 13.13 | 0.37× |
| **DCQ-SA** | **13.81** | **74.17** | **1.57×** | **17.90** | **57.20** | **1.60×** |

For Table 7(b), we timed the same fixed-length request five times per configuration. Throughput counts output tokens. Shorter generations leave less time to recover the cost of prefill. On LongBench, total throughput on Llama-2-13B fell from 727.57 to 712.13 tokens/s despite faster decoding.

## Installation

For Qwen3.5-4B, follow the [separate Qwen setup](model/README.md#qwen35-4b-inference).

The Llama experiments used Linux, Python 3.10, one NVIDIA A800 80 GB PCIe GPU, PyTorch 2.4.1, CUDA 12.1, Transformers 4.51.0 and FlashAttention 2.6.3. Building the extensions requires the CUDA toolkit (`nvcc`), Ninja and a compatible GCC/G++ version of 9 or later. Point `CUDA_HOME` at the toolkit if it is outside the default search path.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.6.3 --no-build-isolation
python -m pip install -e .
```

The first run builds the CUDA extensions under PyTorch's extension cache. `TORCH_EXTENSIONS_DIR` can point to a writable cache on another disk. On A800, set `TORCH_CUDA_ARCH_LIST=8.0` to target its compute capability. `MAX_JOBS=2` limits parallel compiler jobs.

## Inference

Download a [Model Zoo](#model-zoo) archive into `model/`. From the repository root, verify that its checksum is `OK` before extraction. The example uses Llama-3-8B Instruct. Skip extraction if you already have the export directory.

```bash
(cd model && sha256sum --ignore-missing -c SHA256SUMS)
tar -xf model/llama3_8b_dcq.tar -C model/
```

The export includes the configuration and tokenizer. Pass its directory to `--export`. For the FP16 baseline, use `--arm A` and `--model` with a separate FP16 checkpoint. [All model commands](model/README.md) · [Checkpoint fingerprints](data/checkpoint_reference.json)

```bash
CUDA_VISIBLE_DEVICES=0 dcqsa-generate \
  --model-name llama3_8b --arm D --export model/llama3_8b_dcq --chat \
  --prompt "Summarize in one sentence. Heavy rain closed the bridge. It will reopen tomorrow." --max-new-tokens 48
```

| Arm | Weight path | KV storage | Decode attention |
|---|---|---|---|
| A | FP16 | FP16 | Dense FlashAttention |
| B | DCQ W4 | FP16 | Dense FlashAttention |
| C | DCQ W4 | INT8 plus FP16 protection | Dense, all valid pages |
| D | DCQ W4 | INT8 plus FP16 protection | Sparse, INT4 proxy routing |

## Quantization

To build a new DCQ export from a compatible local model, run the original calibration and block-combination search. Use separate train and validation files. Install the `parquet` extra to use parquet text datasets.

```bash
dcqsa-quantize --stage all --group-size 128 \
  --model checkpoints/llama2_13b --train-data data/local/train.txt \
  --validation-data data/local/validation.txt --run-dir runs/llama2_13b_quantization \
  --export-dir model/llama2_13b_dcq
```

## Evaluation

Prepare local LongBench v1, RULER, GSM8K or CrisisFACTS files according to the [data guide](data/README.md), then pass the resulting JSONL manifest to the evaluator. An existing experiment manifest can also be supplied directly.

```bash
CUDA_VISIBLE_DEVICES=0 dcqsa-eval --dataset ruler --arm D --model-name llama3_8b \
  --export model/llama3_8b_dcq --manifest data/local/ruler_llama3_8b/manifest.jsonl \
  --legacy-decode --fail-on-truncation --output runs/ruler_llama3_8b_d.json
```

`dcqsa-bench` times a shared token trajectory with independent model loads and a rotating arm order. Report complete decode-step latency, synchronized wall time and independent attention profiling as distinct measurements. [Timing protocol and commands](docs/reproduction.md#fixed-trajectory-timing)

## Llama decode

Arm D automatically selects the model-specific single-token kernels for the Llama W4 exports at batch size 1. Llama-3-8B fuses grouped-query RoPE, KV and proxy writes, and the SiLU/down-projection path. Llama-2-13B combines grouped W4 projections with its 40-head cache writer. Multi-token prefill uses the original path. Use one serial request per engine.

Against GPTQ-Marlin, the fixed-length speedups in Table 7(b) of the paper are approximately 1.50× on Llama-3-8B and 1.46× on Llama-2-13B.

<details>
<summary>Page budget and routing measurements</summary>

A page contains 16 tokens. With `P` valid pages the default budget is `ceil(P^(2/3))`. DCQ-SA keeps FP16 copies of the first four tokens and the 60 most recent tokens. Table 2(b) reports full request times for Llama-3-8B. With 7,168 input and 1,024 output tokens, the request took 32.95 s with sparse routing and 32.81 s with dense INT8 KV. At 15,360 input tokens, the corresponding times were 33.91 s and 40.25 s.

</details>

## Resources

Run the CPU smoke tests from the repository root with `python -m unittest discover -s tests -v`.

[Method](docs/methods.md) · [Dataset downloads](datasets.txt) · [Data preparation](data/README.md) · [Reproduction](docs/reproduction.md)

<details>
<summary>Repository layout</summary>

```text
dcqsa/       Weight search, packed CUDA linears, cache routing and evaluation
data/        Dataset preparation instructions, sample IDs and hashes
docs/        Method and reproduction notes in English and Chinese
figs/        Architecture diagram (Figure 1)
model/       Archive names, environments and inference commands
scripts/     RULER preparation and timing summary utilities
```

</details>

## Citation and terms

Jinsong Guo, Li Feng, Zhiyuan Li, Yuanlin Li, and Chaofan Ji. *Memory-Efficient LLM Inference via Dual-Codebook Quantization and Proxy-Guided Sparse Attention*.

Original DCQ-SA source code and documentation are available under [MITNC-1.0 (MIT + No Claude)](LICENSE), a source-available license that excludes Anthropic and related parties as defined in Section 2. Third-party code and model weights retain their applicable terms. [Third-party notices](NOTICE.md) · [Model notices](model/Notice)
