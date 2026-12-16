# Third-party notices

- The compressed CUDA linear operators include modified Marlin source. The original copyright and Apache 2.0 notices are retained. The upstream commit is `1f25790bdd49fba53106164a24666dade68d7c90`. The grouped13/mma.cu derivative adds grouped Llama-2-13B projections and split-K partial reductions. The joint kernel uses nibble-packed scale codes and an FP16 shared-memory lookup table to supply MMA fragments. [Marlin](https://github.com/IST-DASLab/marlin) · [Apache 2.0 text](licenses/Marlin-Apache-2.0.txt)
- The LongBench scorer and prompt configurations were taken from the KiVi copy of the LongBench v1 evaluation code. Their applicable notices accompany the files. [LongBench](https://github.com/THUDM/LongBench) · [KiVi](https://github.com/jy-yuan/KIVI) · [LongBench MIT text](licenses/LongBench-MIT.txt) · [KiVi MIT text](licenses/KIVI-MIT.txt)
- FlashAttention, Transformers, and PyTorch are installed as external dependencies. Follow their own distribution terms. [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [Transformers](https://github.com/huggingface/transformers) · [PyTorch](https://github.com/pytorch/pytorch)
- Obtain base checkpoints and benchmark data from their respective providers. [Meta Llama](https://www.llama.com/) · [RULER](https://github.com/NVIDIA/RULER) · [CrisisFACTS](https://crisisfacts.github.io/)

## Model distributions

Built with Meta Llama 3

The [model notices](model/Notice) accompany the [W4 downloads](README.md#model-zoo). These exports contain quantized projections, high-precision tensors, tokenizer files and inference configuration. The Qwen package contains only the text decoder. Keep the applicable license, attribution and use policy with each copy.

- [Llama 3 Community License](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct/blob/main/LICENSE)
- [Llama 2 Community License](https://huggingface.co/meta-llama/Llama-2-13b-hf/blob/main/LICENSE.txt)
- [Qwen3.5-4B Apache License 2.0](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE)
