# DCQ-SA 评测与复现

[English](reproduction.md) · [数据准备](../data/README.md) · [模型说明](../model/README.zh-CN.md)

## 运行范围

两款 Llama 支持本地校准、W4 导出、文本生成、四项生成任务的质量评测，以及 A–D 四种配置的配对计时。Qwen3.5-4B 的文本推理支持 B、D 两种配置。选择题和困惑度评测、外部基线对比、算子性能分析及 CPU 卸载实验的结果见论文。仓库未包含这些实验的独立脚本。

实验使用单张 NVIDIA A800 80 GB、PyTorch 2.4.1、CUDA 12.1 和 FlashAttention 2.6.3。两款 Llama 使用 Transformers 4.51.0。Qwen 的独立环境使用 Transformers 5.3.0、Triton 3.3.1 和 FLA 0.3.2，只有 8 层全局注意力使用稀疏 KV 路径，另外 24 层保持原有的 Gated DeltaNet 循环状态。

## 权重与校准

每组 128 个权重，各权重使用 4 bit 索引，每组共享 4 bit 尺度索引，名义开销为每权重 4.03125 bit。WikiText-2 的每个窗口含 2,048 个 token。校准使用 128 个训练窗口，局部验证和全模型搜索分别使用 8 个和 32 个互不重叠的验证窗口。搜索按 E、D 顺序各进行一轮。8B 使用既有的 C/D/E 候选重新搜索，独立校准可能产生不同的导出结果。

本地运行目录保留源文件路径，用于检查重启前后的输入一致性。导出目录使用相对权重路径，并从配置、采样元数据和模型签名中移除本机输入路径。分发时保留底座模型的许可、署名与使用条款。

[权重量化命令](../README.md#quantization) · [校准参数](../data/calibration_reference.json) · [模型指纹](../data/checkpoint_reference.json)

## 任务质量

论文表 5 和表 6 对每款 Llama 使用以下规模。表 4 以外的评测采用单请求。

| 基准 | 样本规模 | 基准 | 样本规模 |
|---|---:|---|---:|
| ARC | 869 | GLUE/RTE | 277 |
| BoolQ | 2,000 | WikiText-2 | 3,760 行源文本 |
| MMLU | 12,042 | GSM8K | 1,319 |
| OpenBookQA | 500 | LongBench | 4,250 |
| PIQA | 1,838 | RULER | 800 条提示 |
| WinoGrande | 1,267 | CrisisFACTS | [符合筛选条件的事件日](../data/README.md#crisisfacts) |

[数据指南](../data/README.md)列出公开的样本 ID 和输入哈希。RULER 与 LongBench 的命令按论文规模构建新样本。原始 800 条 RULER 输入哈希、4,250 条 LongBench ID 以及固定续写轨迹未包含在仓库中。跨方法比较时应复用同一份输入清单。不同内核和配置使用独立的输出文件。

- 表 2(a) 和表 6 在相同的 RULER 集合上评测。每个窗口的四种任务各 100 条。表 2(a) 的配置依次是 `B`、`fp16_k4`、`int8_k8` 和 `D`。
- LongBench 取 21 个任务的等权平均。核对 `overall.all_21_tasks` 后读取 `overall.macro_score_pct`。按样本数加权的结果单列为 `overall.sample_mean_score_pct`。
- GSM8K 采用贪心生成，遇到 EOS 或生成 256 个 token 时停止，按最终答案精确匹配评分。可用 `--gsm8k-stop-on-question` 额外启用下一题停止条件。
- 准备 CrisisFACTS 数据时，可选用 `--expect-count N` 校验记录数。请将 `N` 替换为自己预计筛选后保留的事件日数量。该选项只校验条数。若要核对 Llama-2-13B 的原始输入哈希，请确认 CSV 覆盖所有选用的事件日，再在评测命令中加入 `--parity-csv data/manifests/crisisfacts_llama2_13b_parity.csv`。
- CrisisFACTS 遇到 EOS 或生成 96 个 token 时停止。13B 输入上限为 4,000 个 token。ROUGE-L F1 对照拼接后的参考事实，Fact F1 对各条参考事实的 token F1 求平均。总体成绩包含空输出。配对成绩按事件日 ID 连接两种方法，只统计双方输出均非空的记录。

[评测命令与示例](reproduction.md#task-quality)

## KV 缓存存储量

表 7(a) 和表 9 的 KV 列表示每个请求的平均逻辑 KV 存储量，单位为 MiB。表 B.1 在固定长度下采用相同的计算方法。先按每个请求结束时实际缓存的词元数计算存储量，再对各请求取算术平均。评分任务只缓存输入词元。生成任务的缓存长度等于输入长度加上实际解码步数，首个输出词元已在预填充阶段生成。未使用的预留容量和临时工作区不计入逻辑 KV 存储量。

设 KV 头维度为 `d`。使用密集 FP16 或 BF16 缓存时，每层每个 KV 头为每个词元存储 `4d` 字节。DCQ-SA 保留全部历史键值，每个词元的 INT8 键值、两个 FP16 量化尺度和 INT4 键代理合计占用 `2d + 4 + d/2` 字节。每个 KV 头还包括固定容纳 64 个词元的 FP16 保护缓冲区，以及供当前步和下一步使用的两组页面索引。缓存长度为 `L` 时，默认选页数为 `S = ceil(ceil(L / 16)^(2/3))`。每层每个 KV 头合计占用 `L × (2d + 4 + d/2) + 64 × 4d + 8S` 字节。将各注意力层的所有 KV 头求和后除以 `2^20`，即可换算为 MiB。

Qwen3.5-4B 只统计 8 个全局注意力层，每层有 4 个维度为 256 的 KV 头。24 个 Gated DeltaNet 层的递推状态和路由工作区在实际分配明细中单独列出。缓存长度为 2048 个词元时，该模型的 DCQ-SA 逻辑 KV 存储量为 42.26 MiB。

| 输出字段 | 含义 |
| --- | --- |
| `kv_bytes`、`kv_mib` | 逻辑 KV 各项字节数及总量。`dcqsa-bench` 每条记录统计整个批次。 |
| `overall.kv_mean_mib` | Llama 的 `dcqsa-eval` 报告中每个请求的平均逻辑 KV 存储量。单独运行 Qwen 时，对各请求的 `kv_mib` 取算术平均。 |
| `cache_allocated_bytes`、`cache_allocated_mib`、`overall.cache_allocated_mean_mib` | 缓存实际分配的各项字节数、总量及每个请求的平均分配量。表 2(a) 使用实际分配量。 |
| `peak_allocated_gib` | 单个请求或整个批次运行期间的 GPU 显存分配峰值。 |

生成、评测和计时报告用 `kv_accounting = logical_v1` 标识这一统计方式。旧版报告中的 `kv_bytes` 记录实际分配量，切换到新版后请使用新的输出文件。

## 计时规则

`dcqsa-bench` 读取包含 `id`、`input_ids` 和 `output` 的 JSON 文件。固定续写时提供与输出长度一致的 `reference_ids`。批量输入必须等长。默认轮换执行顺序，计时五轮。8B 的 16,384 token 长轨迹实验需要匹配的 dynamic RoPE 配置和 `--context-limit 16384`。

所有生成实验采用相同的计时范围。整请求或整批计时从创建 KV 缓存前开始，在选出最后一个输出词元并完成 GPU 同步后结束。模型加载、输入准备和预热均在计时前完成。每次正式测量都重新创建缓存。`--legacy-decode` 只切换解码内核。

CUDA 事件分别记录预填充和解码耗时。预填充包括 KV 缓存分配、输入处理和首个输出词元的选择。后续每个词元对应一个解码步。一个批次中的所有请求共同完成一步。平均单步耗时（`step_ms`）等于累计解码耗时除以实际解码步数。

两种吞吐量均使用整请求或整批的墙钟时间（`wall_s`）。总吞吐量（`total_tok_s`）统计输入和输出词元，输出吞吐量（`output_tok_s`）仅统计输出词元。批量推理时，词元数按整批求和。`dcqsa-eval` 每次遍历一份清单。重复评测时，每轮使用独立的输出文件。计时范围记录在 `timing_protocol` 中。

| 论文表格 | 统计范围 |
|---|---|
| 2(b) | 6 组负载、4 种配置，每种配置 5 轮配对计时。Attn+KV 另取开头、中间和末尾各 32 步。 |
| 3 | 每种路由配置重复计时 5 次。DCQ 的路由质量指标排除刷新步，Quest 包含全部步骤。 |
| 4 | 输入 1,024、输出 48 个 token，每组尝试 5 轮，检索另用 128 条提示。独立剖析覆盖 47 个解码步。部分配对与批量试验使用共享 GPU。保留 OOM，基线失败时不计算对应加速比。 |
| 7(a) | 每种配置重复计时 5 次。吞吐量统计输入和输出词元。RULER 和 CrisisFACTS 的计时子集分别包含 16 条提示和 16 个事件日。 |
| 7(b) | 每种配置重复计时 5 次。每个请求输入和输出各 1,024 个词元，共 1,023 个解码步。吞吐量仅统计输出词元。 |
| 8 | 每个模型使用 6 个事件日，GPU 常驻和 CPU 卸载两种配置各重复计时 5 次。 |
| 9 | Qwen3.5-4B 在 RULER 和 CrisisFACTS 的子集上进行评测。 |

表 4 中 13B 在 batch 32 下的解码单步加速为 3.64×，含预填充的整批加速为 1.05×。对比时应使用同一计时范围和相同的有效轮次。[计时命令](reproduction.md#fixed-trajectory-timing)
