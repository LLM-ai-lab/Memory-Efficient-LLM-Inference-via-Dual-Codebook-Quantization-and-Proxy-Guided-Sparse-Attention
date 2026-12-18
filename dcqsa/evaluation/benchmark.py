"""Run matched end-to-end timing on pretokenized, fixed-length trajectories."""

import argparse
import hashlib
from dataclasses import asdict
import gc
import json
from pathlib import Path

from ..cli import model_args
from ..kv_metrics import KV_ACCOUNTING
from ..runtime import Engine, TIMING_PROTOCOL
from .protocol import timing_metrics, token_hash, write_json


ORDERS = ("ABCD", "BCDA", "CDAB", "DABC", "DCBA")


def load_case(path, name):
    record = json.loads(path.read_text(encoding="utf-8"))
    case = record[name] if name else record
    if "samples" in case:
        ids = [row["input_ids"] for row in case["samples"]]
    else:
        ids = case["input_ids"]
        if ids and isinstance(ids[0], int):
            ids = [ids]
    if len(ids) != case.get("batch", len(ids)) or not ids or len({len(row) for row in ids}) != 1:
        raise ValueError("Expected a nonempty, rectangular static batch")
    if len(ids[0]) != case.get("input", len(ids[0])):
        raise ValueError("Input token count differs from the manifest")
    digest = token_hash([token for row in ids for token in row])
    if case.get("batch_hash", digest) != digest:
        raise ValueError("Input token hash differs from the manifest")
    reference = case.get("reference_ids")
    reference_hash = None
    if reference is not None:
        if reference and isinstance(reference[0], int):
            reference = [reference]
        if len(reference) != len(ids) or any(len(row) != case["output"] for row in reference):
            raise ValueError("Reference continuation shape differs from the manifest")
        reference_hash = token_hash([token for row in reference for token in row])
        if case.get("reference_hash", reference_hash) != reference_hash:
            raise ValueError("Reference continuation hash differs from the manifest")
    return case, ids, reference, digest, reference_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_args(parser)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--case", help="Workload ID when the manifest contains a mapping of cases")
    parser.add_argument("--arms", default="ABCD", help="Subset of A, B, C and D to time")
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.arms or not set(args.arms) <= set("ABCD"):
        parser.error("--arms must select from A, B, C and D")
    case, ids, reference, digest, reference_hash = load_case(args.manifest, args.case)
    if case.get("model", args.model_name) != args.model_name:
        parser.error("manifest case belongs to another model")
    if not 1 <= case["output"]:
        parser.error("output token count must be positive")
    if args.output.exists():
        parser.error("choose a new output file to preserve the original run")

    import torch
    import transformers

    if torch.cuda.device_count() != 1:
        parser.error("select exactly one GPU with CUDA_VISIBLE_DEVICES")
    device = torch.cuda.get_device_properties(0)
    def local_id(path):
        return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest() if path else None

    report = dict(timing_protocol=TIMING_PROTOCOL, kv_accounting=KV_ACCOUNTING,
                  case=case.get("id", args.case), model=args.model_name,
                  input_tokens=len(ids[0]), output_tokens=case["output"], batch=len(ids), input_hash=digest,
                  continuation_hash=reference_hash, gpu=device.name, gpu_bytes=device.total_memory,
                  torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                  tf32=False, checkpoint_id=local_id(args.model), legacy_decode=args.legacy_decode,
                  export_id=local_id(args.export), rows=[])
    for i, order in enumerate(ORDERS[:args.rounds], 1):
        for arm in order:
            if arm not in args.arms:
                continue
            row = dict(round=i, round_order=order, arm=arm)
            engine = None
            try:
                engine = Engine(args.model_name, arm, args.model, args.export, len(ids), args.context_limit, legacy_decode=args.legacy_decode)
                row["fast_decode"] = engine.fast_decode
                warm = min(case["output"], 3)
                engine.generate(ids, warm, reference_ids=[r[:warm] for r in reference] if reference else None,
                                fixed_length=True, cache_output_tokens=case["output"])
                result = asdict(engine.generate(ids, case["output"], reference_ids=reference, fixed_length=True))
                result["generated_hash"] = token_hash([token for output in result.pop("output_ids") for token in output])
                metrics = timing_metrics(len(ids) * len(ids[0]), len(ids) * case["output"],
                                         result["wall_s"], result["decode_ms"], result["decode_steps"])
                row.update(result, status="ok", **metrics)
            except torch.cuda.OutOfMemoryError as error:
                row.update(status="oom", error=str(error))
            finally:
                del engine
                gc.collect()
                torch.cuda.empty_cache()
            report["rows"].append(row)
            write_json(args.output, report)
            print(f"round {i} arm {arm} {row['status']}", flush=True)


if __name__ == "__main__":
    main()
