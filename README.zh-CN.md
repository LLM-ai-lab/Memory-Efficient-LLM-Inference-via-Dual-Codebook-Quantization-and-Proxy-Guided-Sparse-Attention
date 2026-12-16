<h1 align="center">DCQ-SA</h1>

<p align="center">
  <strong>基于双码本量化与代理引导稀疏注意力的低显存大语言模型推理</strong>
</p>

<p align="center">
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.4.1" src="https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="CUDA 12.1" src="https://img.shields.io/badge/CUDA-12.1-5B8412?logo=nvidia&amp;logoColor=white">
  <a href="docs/methods.zh-CN.md"><img alt="方法文档" src="https://img.shields.io/badge/Docs-Method-127C73"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#model-zoo">Model Zoo</a> ·
  <a href="#主要结果">主要结果</a> ·
  <a href="#安装与推理">安装与推理</a> ·
  <a href="docs/reproduction.zh-CN.md">实验复现</a>
</p>

<p align="center">
  <img src="figs/fig1.png" width="100%" alt="DCQ-SA 通过双码本联合查表重建权重，用 INT4 键代理选择 KV 页，再用选中的 INT8 状态和受保护的 FP16 状态计算注意力。">
</p>

在三个模型的十二项基准测试中，**DCQ-SA 将峰值显存降低了 54.9% 至 66.3%**。每个权重使用 4 位索引，每组 128 个权重共享一个 4 位缩放因子索引。解码时，INT4 键代理从 INT8 KV 缓存中选择页面，未选中的页面保留在缓存中，供后续查询访问。

## Model Zoo

Built with Meta Llama 3 · [模型声明](model/Notice) · [权重解压与推理说明](model/README.zh-CN.md)

| 模型 | 评测长度上限 | 权重包 GiB | 七项平均准确率 ↑ | LongBench ↑ | RULER ↑ | 百度网盘 |
|:---|---:|---:|---:|---:|---:|:---:|
| **Llama-3-8B** | 8,192 | 5.25 | 72.79% | 41.05 | 95.22% | [下载](https://pan.baidu.com/s/1r1XoTFftRCEfankrY6BNtA?pwd=wknu) `wknu` |
| **Llama-2-13B** | 4,096 | 6.57 | 59.66% | 22.17 | 93.66% | [下载](https://pan.baidu.com/s/1vFjIXYA5642R5YKKMLyAsQ?pwd=qim8) `qim8` |
| **Qwen3.5-4B** | 8,192 | 4.07 | 78.60% | 38.79 | 100.00% | [下载](https://pan.baidu.com/s/1VGgv6o6gktCbbKBu_e0_1g?pwd=79j4) `79j4` |

表中列出 DCQ W4 权重包的大小。评测长度以 token 为单位。平均准确率覆盖七项通用理解任务，LongBench 采用 21 个任务的宏平均分。Qwen3.5-4B 仅使用文本解码器，RULER 对每款 Llama 评测 800 条提示，对 Qwen 评测 16 条。详见论文表 5、表 6 和表 9。

## 主要结果

### LongBench

各列按**基线 → DCQ-SA** 展示。两款 Llama 的基线采用 FP16 和 FlashAttention。Qwen 的基线采用 BF16 和 FlashAttention 2，只有八个全局注意力层缓存逐 token 的 KV 状态。

| 模型 | 得分 ↑ | 峰值显存 GiB ↓ | KV 缓存 MiB ↓ | 峰值降幅 |
|:---|---:|---:|---:|---:|
| Llama-3-8B | 41.89 → 41.05 | 16.88 → **7.02** | 824.78 → 529.87 | **58.4%** |
| Llama-2-13B | 22.71 → 22.17 | 27.95 → **9.41** | 3,069.08 → 1,992.82 | **66.3%** |
| Qwen3.5-4B | 40.52 → 38.79 | 9.14 → **4.12** | 204.08 → 130.35 | **54.9%** |

峰值显存为 GPU 显存分配量的峰值。KV 缓存为包含路由信息的平均逻辑存储量。数据来自论文表 6、表 7(a) 和表 9。

### 端到端推理

单张 NVIDIA A800 80 GB，批量为 1，输入 1,024 个 token，固定输出 1,024 个 token。总耗时包含预填充与解码。加速比以同一模型的 FP16 + FlashAttention 为基线。

| 方法 | 8B 秒 ↓ | 8B tok/s ↑ | 8B 加速比 | 13B 秒 ↓ | 13B tok/s ↑ | 13B 加速比 |
|:---|---:|---:|---:|---:|---:|---:|
| FP16 + FA | 21.66 | 47.27 | 1.00× | 28.57 | 35.84 | 1.00× |
| GPTQ-Marlin | 20.74 | 49.38 | 1.04× | 26.15 | 39.16 | 1.09× |
| AWQ | 54.66 | 18.73 | 0.40× | 63.96 | 16.01 | 0.45× |
| SINQ | 61.28 | 16.71 | 0.35× | 78.01 | 13.13 | 0.37× |
| **DCQ-SA** | **13.81** | **74.17** | **1.57×** | **17.90** | **57.20** | **1.60×** |

论文表 7(b) 对每种配置各计时一次。吞吐量仅统计输出 token。生成较短时，解码节省的时间可能不足以抵消额外的预填充耗时。在 LongBench 上，Llama-2-13B 的解码速度提高，包含输入和输出的总吞吐量从 727.57 降至 712.13 tokens/s。

[计时数据](results/table7b.csv) · [组件消融](results/table2b.csv) · [批量推理](results/table4.csv) · [全部结果](results/README.md)

## 安装与推理

两款 Llama 的实验使用单张 NVIDIA A800 80 GB PCIe、Python 3.10、PyTorch 2.4.1、CUDA 12.1、Transformers 4.51.0 和 FlashAttention 2.6.3。首次运行会编译 CUDA 扩展。请在仓库根目录按模型选择 [Llama 环境](README.md#installation)或 [Qwen 独立环境](model/README.md#qwen35-4b-inference)。

以下示例使用 Llama-3-8B。将权重包下载至 `model/` 目录，核对哈希后解压。如果已有本地导出目录，可跳过解压步骤，直接用 `--export` 指定路径。

```bash
(cd model && sha256sum --ignore-missing -c SHA256SUMS)
tar -xf model/llama3_8b_dcq.tar -C model/
CUDA_VISIBLE_DEVICES=0 dcqsa-generate \
  --model-name llama3_8b --arm D --export model/llama3_8b_dcq --chat \
  --prompt "Summarize in one sentence. Heavy rain closed the bridge. It will reopen tomorrow." --max-new-tokens 48
```

| 配置 | 权重 | KV | 解码注意力 |
|---|---|---|---|
| A | FP16 | FP16 | 密集 FlashAttention |
| B | DCQ W4 | FP16 | 密集 FlashAttention |
| C | DCQ W4 | INT8，含 FP16 保护区 | 访问全部有效页 |
| D | DCQ W4 | INT8，含 FP16 保护区 | INT4 代理选页 |

## 量化与评测

[权重量化命令](README.md#quantization) · [评测命令](README.md#evaluation) · [数据集下载](datasets.txt) · [数据准备](data/README.md)

双码本搜索入口为 `dcqsa-quantize`，对每个模型独立校准、搜索并导出压缩权重。`dcqsa-eval` 使用实际生成答案计算质量，`dcqsa-bench` 使用固定 token 轨迹做轮间配对计时。表 2(a) 的额外精度配置分别使用 `--arm fp16_k4` 和 `--arm int8_k8`。

## Llama 解码

批量为 1 且使用 DCQ W4 权重时，运行时自动启用对应内核。8B 使用 GQA 融合写入和 SiLU/Down 投影。13B 使用分组 W4 投影与 40 头融合写入。多 token 预填充沿用原路径。每个引擎串行处理请求。

在 A800 上，每种配置计时一轮，输入和固定输出各 1024 token。DCQ-SA 的端到端耗时在 8B 和 13B 上分别为 13.81 和 17.90 秒，相对 GPTQ-Marlin 分别加速约 1.50× 和 1.46×。[实测表和统计口径](docs/reproduction.zh-CN.md)

## 论文表格

[论文结果索引](results/README.md)提供主表及附录的 CSV，数值按论文显示精度保留。[复现说明](docs/reproduction.zh-CN.md)列出各基准样本规模、实验环境、计时规则和运行所需的数据。

## 引用与使用条款

Jinsong Guo, Li Feng, Zhiyuan Li, Yuanlin Li, and Chaofan Ji. *Memory-Efficient LLM Inference via Dual-Codebook Quantization and Proxy-Guided Sparse Attention*.

[源码使用条款](LICENSE) · [第三方声明](NOTICE.md)
