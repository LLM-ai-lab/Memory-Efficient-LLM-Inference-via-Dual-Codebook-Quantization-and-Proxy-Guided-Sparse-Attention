"""Prompt preparation and scoring for the DCQ-SA generation tasks."""

from collections import defaultdict
import hashlib
import json
import re
from statistics import mean
import struct

from .scores import crisis_score, ruler_score


DATASETS = ("ruler", "longbench", "crisisfacts", "gsm8k")
NO_CHAT_LONGBENCH = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


def token_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prompt_ids(tokenizer, row, max_input):
    if "token_ids" in row:
        ids = row["token_ids"]
        return ids[:max_input], len(ids)
    text = row["prompt"]
    already = text.startswith("<|begin_of_text|>")
    if already and tokenizer.bos_token != "<|begin_of_text|>":
        text = re.sub(r"<\|start_header_id\|>(.*?)<\|end_header_id\|>", lambda m: m[1].capitalize() + ":\n", text)
        text = text.replace("<|begin_of_text|>", "").replace("<|eot_id|>", "\n\n")
        already = False
    chat = bool(tokenizer.chat_template) and row["dataset"] != "gsm8k" and not already
    if row["dataset"] == "longbench" and row["subset"] in NO_CHAT_LONGBENCH:
        chat = False
    if chat:
        text = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, add_special_tokens=not (chat or already)).input_ids
    if len(ids) <= max_input:
        return ids, len(ids)
    head = min(256, max_input // 8)
    return ids[:head] + ids[-(max_input - head):], len(ids)


def score(row, prediction):
    dataset = row["dataset"]
    refs = row["references"]
    if dataset == "ruler":
        return {"score": ruler_score(row["ruler_task"], prediction, refs)}
    if dataset == "crisisfacts":
        scores = crisis_score(prediction, refs)
        return dict(scores, score=scores["rouge_l_f1"])
    if dataset == "gsm8k":
        numbers = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", prediction) or re.findall(r"-?[\d,]+(?:\.\d+)?", prediction)
        answer = numbers[-1].replace(",", "") if numbers else ""
        return {"score": float(answer == str(refs[0]).replace(",", ""))}
    if dataset == "longbench":
        from .longbench import METRICS

        subset = row["subset"]
        if subset in {"trec", "triviaqa", "samsum", "lsht"}:
            prediction = prediction.lstrip("\n").split("\n", 1)[0]
        return {"score": max(METRICS[subset](prediction, ref, all_classes=row.get("all_classes")) for ref in refs)}
    raise ValueError(f"Unsupported dataset {dataset!r}")


def summarize(rows, dataset=None):
    groups = defaultdict(list)
    for row in rows:
        groups[row["subset"]].append(row)
    overall = group_summary(rows)
    subtasks = {key: group_summary(group) for key, group in sorted(groups.items())}
    if dataset == "longbench":
        overall["sample_mean_score_pct"] = overall["score_pct"]
        overall["task_count"] = len(subtasks)
        overall["macro_score_pct"] = mean(task["score_pct"] for task in subtasks.values())
        overall["score_pct"] = overall["macro_score_pct"]
        overall["all_21_tasks"] = len(subtasks) == 21
    return overall, subtasks


def timing_metrics(input_tokens, output_tokens, wall_s, decode_ms, decode_steps):
    """Token counts include all sequences. One decode step processes the whole batch."""
    return dict(total_tok_s=(input_tokens + output_tokens) / wall_s,
                output_tok_s=output_tokens / wall_s,
                step_ms=decode_ms / decode_steps if decode_steps else None)


def group_summary(rows):
    if any("cache_allocated_bytes" not in row for row in rows):
        raise ValueError("Legacy KV rows report allocation only. Use a new output file for logical KV metrics.")
    total_time = sum(row["wall_s"] for row in rows)
    metrics = timing_metrics(sum(row["input_tokens"] for row in rows),
                             sum(row["output_tokens"] for row in rows), total_time,
                             sum(row["decode_ms"] for row in rows),
                             sum(row["decode_steps"] for row in rows))
    return dict(n=len(rows), score_pct=100 * mean(row["score"] for row in rows),
                n_truncated=sum(row["truncated_tokens"] > 0 for row in rows),
                n_empty=sum(not row["prediction"].strip() for row in rows), wall_s=total_time,
                **metrics,
                peak_allocated_gib=max(row["peak_allocated_gib"] for row in rows),
                kv_mean_mib=mean(sum(row["kv_bytes"].values()) for row in rows) / 2**20,
                cache_allocated_mean_mib=mean(sum(row["cache_allocated_bytes"].values()) for row in rows) / 2**20,
                selected_page_fraction=mean(row["selected_page_fraction"] for row in rows))
