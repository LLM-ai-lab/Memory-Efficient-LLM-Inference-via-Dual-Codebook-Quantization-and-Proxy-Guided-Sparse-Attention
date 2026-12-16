# DCQ-SA paper tables

These CSV files transcribe the displayed values of the tables in *Memory-Efficient LLM Inference via Dual-Codebook Quantization and Proxy-Guided Sparse Attention*. Each row is an aggregate. Empty fields correspond to dashes or inapplicable comparisons. The [evaluation guide](../docs/reproduction.md) gives sample counts and timing protocols.

| Table | Results | Interpretation |
|---|---|---|
| 2(a) | [KV and routing precision](table2a.csv) | All methods use W4 weights. The dense FA step measures FlashAttention alone. |
| 2(b) | [Long inputs and outputs](table2b.csv) | Phase and request medians are computed independently. |
| 3 | [Page budget and reuse](table3.csv) | Quest uses all steps. Other routing metrics exclude page-table refreshes. |
| 4 | [Static batching](table4.csv) | 1,024 input and 48 output tokens per request. The 13B baseline ran out of memory at batch 64. |
| 5 | [Understanding, reasoning and perplexity](table5.csv) | The mean covers ARC through RTE. GSM8K uses exact match. Lower perplexity is better. |
| 6 | [Long-context quality](table6.csv) | LongBench averages 21 tasks. RULER measures retrieval. CrisisFACTS reports ROUGE-L F1. |
| 7(a) | [Scoring](table7a_scoring.csv) · [Generation](table7a_generation.csv) | Total throughput includes input and output tokens. KV is mean logical storage. |
| 7(b) | [Fixed-length generation](table7b.csv) | 1,024 input and 1,024 output tokens. Runtime includes prefill. |
| 8 | [CPU offloading](table8.csv) | GPU KV covers states and quantization scales in a separate offloading experiment. |
| 9 | [Qwen3.5-4B](table9.csv) | The BF16 baseline uses FlashAttention 2. WikiText-2 reports perplexity. Other rows use the task metrics in Tables 5 and 6. |
| A.1–A.2 | [LongBench by task](tables_a1_a2.csv) | One score per method and task, followed by the macro mean. |
| A.3 | [RULER by window](table_a3.csv) | S3, MK1, MV and VT correspond to the four [retrieval tasks](../data/README.md#ruler). |
| A.4 | [CrisisFACTS by year](table_a4.csv) | Paired ROUGE-L includes only event days with nonempty summaries from both FP16 and DCQ-SA. |
| B.1 | [Cache components](table_b1.csv) | Logical storage includes the page tables. |

Speedups are ratios to the matching FP16 baseline. Peak memory is measured in GiB, cache storage in MiB. Scores use the scales in the corresponding paper tables. Differences of 0.01 can arise when aggregating displayed values.

[Model Zoo](../README.md#model-zoo) · [Data preparation](../data/README.md) · [中文复现说明](../docs/reproduction.zh-CN.md)
