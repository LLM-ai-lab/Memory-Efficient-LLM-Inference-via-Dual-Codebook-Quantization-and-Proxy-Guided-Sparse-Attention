"""Evaluate actual generated answers on a local frozen JSONL manifest."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from ..cli import model_args
from ..kv_metrics import KV_ACCOUNTING
from ..runtime import ALL_METHODS, Engine, TIMING_PROTOCOL
from .protocol import DATASETS, prompt_ids, read_jsonl, score, summarize, token_hash, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_args(parser)
    parser.add_argument("--arm", choices=ALL_METHODS, default="D")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--parity-csv", type=Path, help="Verify original token hashes using a released parity manifest")
    parser.add_argument("--fail-on-truncation", action="store_true")
    parser.add_argument("--gsm8k-stop-on-question", action="store_true",
                        help="Optionally stop at a subsequent question in addition to EOS or the token cap")
    args = parser.parse_args()
    if args.gsm8k_stop_on_question and args.dataset != "gsm8k":
        parser.error("--gsm8k-stop-on-question requires --dataset gsm8k")
    records = read_jsonl(args.manifest)[:args.limit]
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not records or any(row["dataset"] != args.dataset for row in records):
        parser.error("the manifest must contain entries for the requested dataset")
    if len({row["id"] for row in records}) != len(records):
        parser.error("manifest sample IDs must be unique")
    expected_hashes = {}
    if args.parity_csv:
        with args.parity_csv.open(newline="", encoding="utf-8") as handle:
            expected_hashes = {row["id"]: row["input_hash"] for row in csv.DictReader(handle)}
        if not all(row["id"] in expected_hashes for row in records):
            parser.error("the parity CSV must cover every selected sample ID")
    def local_id(path):
        return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest() if path else None

    metadata = dict(timing_protocol=TIMING_PROTOCOL, kv_accounting=KV_ACCOUNTING,
                    model=args.model_name, arm=args.arm, dataset=args.dataset, limit=args.limit,
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    checkpoint_id=local_id(args.model), legacy_decode=args.legacy_decode,
                    export_id=local_id(args.export), gsm8k_stop_on_question=args.gsm8k_stop_on_question,
                    context_limit=args.context_limit, fail_on_truncation=args.fail_on_truncation,
                    parity_sha256=hashlib.sha256(args.parity_csv.read_bytes()).hexdigest() if args.parity_csv else None)
    document = json.loads(args.output.read_text()) if args.output.exists() else dict(metadata=metadata, rows=[])
    if document["metadata"] != metadata:
        parser.error("existing output uses another protocol or checkpoint path. Choose a new output file.")
    if document.get("complete") and len(document["rows"]) == len(records):
        print(json.dumps(document["overall"], indent=2))
        return
    engine = Engine(args.model_name, args.arm, args.model, args.export, context_limit=args.context_limit, legacy_decode=args.legacy_decode)
    stop_sequence = engine.tokenizer("\n\nQuestion:", add_special_tokens=False).input_ids if args.gsm8k_stop_on_question else []
    warmed = set()
    if [row["id"] for row in document["rows"]] != [row["id"] for row in records[:len(document["rows"])]]:
        parser.error("existing predictions do not match the sample order")
    for row in records[len(document["rows"]):]:
        count = row["max_new_tokens"]
        cap = min(engine.context_limit - count, row.get("review_input_cap", engine.context_limit))
        if cap < 1:
            raise ValueError(f"No input space remains for {row['id']}")
        ids, original = prompt_ids(engine.tokenizer, row, cap)
        digest = token_hash(ids)
        expected = expected_hashes.get(row["id"], row.get("input_hash"))
        if expected is not None and expected != digest:
            raise ValueError(f"Input hash mismatch for {row['id']}")
        if args.fail_on_truncation and original != len(ids):
            raise ValueError(f"Input was truncated for {row['id']}")
        capacity = None
        if args.arm in ("fp16_k4", "int8_k8") and args.dataset == "ruler":
            capacity = int(row["subset"].split("/", 1)[0]) - len(ids)
        shape = len(ids), count, capacity
        if shape not in warmed:
            engine.generate(ids, min(count, 2), fixed_length=True, cache_output_tokens=capacity or count)
            warmed.add(shape)
        generation = engine.generate(ids, count, cache_output_tokens=capacity, stop_sequence=stop_sequence)
        text_ids = generation.output_ids[0]
        if generation.stop_reason == "gsm8k_next_question":
            text_ids = text_ids[:-len(stop_sequence)]
        prediction = engine.tokenizer.decode(text_ids, skip_special_tokens=True).strip()
        document["rows"].append(dict(asdict(generation), **score(row, prediction), id=row["id"], subset=row["subset"],
                                     prediction=prediction, input_hash=digest, input_tokens=len(ids),
                                     truncated_tokens=original - len(ids), output_tokens=len(generation.output_ids[0]),
                                     max_new_tokens=count))
        write_json(args.output, document)
    document["overall"], document["subtasks"] = summarize(document["rows"], args.dataset)
    document["complete"] = True
    write_json(args.output, document)
    print(json.dumps(document["overall"], indent=2))


if __name__ == "__main__":
    main()
