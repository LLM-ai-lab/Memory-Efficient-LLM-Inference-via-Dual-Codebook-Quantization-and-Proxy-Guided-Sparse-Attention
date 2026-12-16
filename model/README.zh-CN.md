# DCQ-SA W4 权重

[English](README.md) · [数据集下载链接](../datasets.txt)

使用已有的外部 DCQ 权重，通过 `--export /path/to/export` 指定目录，也可以把已获取的权重解压到下列默认目录。每个导出包含 `manifest.json`、`weights/`、`high_precision.pt` 及含配置和分词器的 `configuration/`。三个权重包的百度网盘下载地址均在[首页 Model Zoo](../README.md#model-zoo)中维护。

Built with Meta Llama 3 · [模型声明](Notice) · [整包 SHA-256](SHA256SUMS)

下载至仓库的 `model/` 目录后，在仓库根目录验证已下载的权重包。确认对应文件显示 `OK` 再解压。

```bash
(cd model && sha256sum --ignore-missing -c SHA256SUMS)
```

| 模型 | 归档文件 | 大小（GiB） | W4 线性层数量 | 评测长度上限 |
|---|---|---:|---:|---:|
| Llama-3-8B | `llama3_8b_dcq.tar` | 5.25 | 224 | 8192 |
| Llama-2-13B | `llama2_13b_dcq.tar` | 6.57 | 280 | 4096 |
| Qwen3.5-4B 文本解码器 | `qwen35_4b_dcq.tar` | 4.07 | 200 | 8192 |

底座模型的魔搭页面为 [Llama-3-8B Instruct](https://www.modelscope.cn/models/LLM-Research/Meta-Llama-3-8B-Instruct)、[Llama-2-13B base](https://www.modelscope.cn/models/modelscope/Llama-2-13b-ms) 和 [Qwen3.5-4B](https://www.modelscope.cn/models/Qwen/Qwen3.5-4B)。W4 推理使用包内的配置和分词器，8B 包含实验使用的 dynamic RoPE 设置。Qwen 聊天模式还需要将底座的 `chat_template.jinja` 放在导出的 `configuration/` 目录中。

例如，将 `qwen35_4b_dcq.tar` 放入 `model/` 后，从仓库根目录运行 `tar -xf model/qwen35_4b_dcq.tar -C model`。解包后的目录与归档文件同名，去掉 `.tar` 即可。

## 推理命令

两款 Llama 安装 [Llama 环境](../README.md#installation)。Qwen 单独安装 [Qwen 环境](README.md#qwen35-4b-inference)。以下命令从 Git 仓库根目录运行。

```bash
CUDA_VISIBLE_DEVICES=0 dcqsa-generate --model-name llama3_8b --chat \
  --prompt 'Summarize the following facts in one sentence. The road is closed due to flooding.' \
  --max-new-tokens 64

CUDA_VISIBLE_DEVICES=0 dcqsa-generate --model-name llama2_13b \
  --prompt 'The report describes heavy rain and a road closure. In summary,' \
  --max-new-tokens 48

CUDA_VISIBLE_DEVICES=0 dcqsa-generate --model-name qwen35_4b --chat \
  --prompt '把下面两条信息合并成一句话：河流水位上涨，附近道路暂时关闭。' \
  --max-new-tokens 64
```

默认 `--arm D` 运行 W4 和稀疏注意力。`--arm B` 切换成 W4 和密集注意力。Qwen 文本推理仅在 8 层全量注意力上选页，24 层 Gated DeltaNet 保持原计算，聊天模式关闭 thinking。用 `--export` 可以指定其他目录。

每个权重包附带底座模型许可证和可用的使用条款。[第三方声明](../NOTICE.md)
