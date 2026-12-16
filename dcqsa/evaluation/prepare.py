"""Convert local LongBench v1, RULER, GSM8K and CrisisFACTS files to JSONL manifests."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .protocol import read_jsonl


RULER_TASKS = ("niah_single_3", "niah_multikey_1", "niah_multivalue", "vt")
RULER_WINDOWS = {"llama3_8b": (4096, 8192), "llama2_13b": (2048, 4096)}
CRISIS_PREFIX = (
    "You are preparing a concise emergency situation report. Read the noisy multi-source "
    "event-day stream below. Return at most ten distinct, operationally useful facts as "
    "short bullet points. Use only information supported by the stream; do not add explanations.\n\nEVENT-DAY STREAM:\n"
)


def ruler(source, model, per_cell=None):
    for window in RULER_WINDOWS[model]:
        for task in RULER_TASKS:
            files = sorted((source / str(window) / task).glob("validation*.jsonl"))
            rows = [row for path in files for row in read_jsonl(path)]
            if per_cell is None:
                per_cell = len(rows)
            if not rows or len(rows) != per_cell:
                raise ValueError(f"Expected {per_cell} nonempty examples in {source / str(window) / task}, got {len(rows)}")
            for i, row in enumerate(rows):
                yield dict(dataset="ruler", subset=f"{window}/{task}", id=f"{model}-{window}-{task}-43-{i}",
                           kind="generate", prompt=row["input"], references=row["outputs"], ruler_task=task,
                           max_new_tokens=32 if task == "vt" else 48, metric="ruler_accuracy")


def crisisfacts(source):
    raw = json.loads(source.read_text(encoding="utf-8"))
    for key, entry in sorted(raw.items()):
        votes, snippets = Counter(), {}
        for span in entry.get("spans", []):
            if span.get("label") == "USEFUL_FACT":
                text = entry["text"][span["start"]:span["end"]].strip()
                for fact_id in span.get("facts") or ():
                    votes[fact_id] += 1
                    if text:
                        snippets[fact_id] = text
        facts = {}
        for fact_id in sorted(snippets, key=lambda i: (-votes[i], i)):
            text = snippets[fact_id]
            facts.setdefault(" ".join(text.lower().split()), text)
        if len(facts) >= 3:
            track = "2022" if int(key.split("-")[1]) <= 8 else "2023"
            yield dict(id="crisis-" + key, dataset="crisisfacts", subset=track, kind="generate",
                       references=list(facts.values())[:10], max_new_tokens=96,
                       prompt=CRISIS_PREFIX + entry["text"] + "\n\nSITUATION FACTS:\n")


def gsm8k(source):
    """Accept official test JSONL. Preserve custom prompts when supplied."""
    for i, row in enumerate(read_jsonl(source)):
        _, marker, answer = str(row["answer"]).rpartition("####")
        if not marker or not answer.strip():
            raise ValueError(f"Missing final answer after #### in GSM8K row {i}")
        yield dict(dataset="gsm8k", subset="test", id=str(row.get("id", i)),
                   prompt=row.get("prompt") or ("Question: " + row["question"] + "\nAnswer:"),
                   references=[answer.strip()], max_new_tokens=256)


def longbench(source, config, limit=None):
    prompts = json.loads((config / "longbench_dataset2prompt.json").read_text(encoding="utf-8"))
    limits = json.loads((config / "longbench_dataset2maxlen.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for path in sorted(source.glob("*.jsonl")):
        task = path.stem
        if task not in prompts:
            continue
        for i, row in enumerate(read_jsonl(path)):
            groups[task].append(dict(dataset="longbench", subset=task, kind="generate", id=row.get("_id", f"{task}-{i}"),
                                     prompt=prompts[task].format(**row), references=row["answers"],
                                     all_classes=row.get("all_classes"), source_length=row.get("length"),
                                     max_new_tokens=limits[task], metric="longbench_official"))
    rng = random.Random(2909)
    for group in groups.values():
        rng.shuffle(group)
    yielded = 0
    for i in range(max(map(len, groups.values()), default=0)):
        for group in groups.values():
            if i < len(group):
                yield group[i]
                yielded += 1
                if limit is not None and yielded >= limit:
                    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("longbench", "ruler", "crisisfacts", "gsm8k"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("data"), help="LongBench prompt and decoding configuration")
    parser.add_argument("--model-name", choices=RULER_WINDOWS, help="RULER tokenization and context windows")
    parser.add_argument("--longbench-limit", type=int, help="Maximum records in a new stratified LongBench sample")
    parser.add_argument("--expect-count", type=int, help="Require this many records before writing")
    args = parser.parse_args()
    if args.longbench_limit is not None and (args.dataset != "longbench" or args.longbench_limit < 1):
        parser.error("--longbench-limit requires LongBench and a positive count")
    if args.dataset == "ruler" and args.model_name is None:
        parser.error("--model-name is required for RULER")
    rows = list({"longbench": lambda: longbench(args.source, args.config_dir, args.longbench_limit),
                 "gsm8k": lambda: gsm8k(args.source),
                 "ruler": lambda: ruler(args.source, args.model_name),
                 "crisisfacts": lambda: crisisfacts(args.source)}[args.dataset]())
    if not rows:
        parser.error("no valid samples found")
    if args.expect_count is not None and len(rows) != args.expect_count:
        parser.error(f"expected {args.expect_count} records, found {len(rows)}")
    if args.dataset == "longbench" and args.expect_count is not None:
        tasks = set(json.loads((args.config_dir / "longbench_dataset2prompt.json").read_text(encoding="utf-8")))
        if {row["subset"] for row in rows} != tasks:
            parser.error("LongBench manifest does not cover all configured tasks")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} samples to {args.output}")


if __name__ == "__main__":
    main()
