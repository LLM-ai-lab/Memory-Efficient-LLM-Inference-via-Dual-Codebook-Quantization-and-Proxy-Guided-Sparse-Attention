"""CPU-only checks for data preparation and release metadata."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dcqsa.evaluation import prepare, protocol
from dcqsa.evaluation.benchmark import load_case
from dcqsa.quantization.export_metadata import copy_configuration, public_metadata


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_ruler_balanced_cells(self):
        for model, windows in prepare.RULER_WINDOWS.items():
            folder = self.root / model
            for length in windows:
                for task in prepare.RULER_TASKS:
                    path = folder / str(length) / task / "validation.jsonl"
                    path.parent.mkdir(parents=True)
                    path.write_text('{"input":"a","outputs":["b"]}\n' * 100, encoding="utf-8")
            rows = list(prepare.ruler(folder, model))
            self.assertEqual(len(rows), 800)
            self.assertEqual(len({row["id"] for row in rows}), 800)
            self.assertEqual({row["max_new_tokens"] for row in rows}, {32, 48})
            path.write_text('{"input":"a","outputs":["b"]}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                list(prepare.ruler(folder, model))

    def test_longbench_size_and_coverage(self):
        config = Path(__file__).resolve().parents[1] / "data"
        names = json.loads((config / "longbench_dataset2prompt.json").read_text(encoding="utf-8"))
        for task in names:
            (self.root / (task + ".jsonl")).write_text(
                '{"input":"prompt","context":"example","answers":["answer"]}\n' * 210, encoding="utf-8"
            )
        output = self.root / "subset.jsonl"
        args = ["dcqsa-prepare", "longbench", "--source", str(self.root), "--config-dir", str(config),
                "--longbench-limit", "4250", "--expect-count", "4250", "--output", str(output)]
        with patch("sys.argv", args):
            prepare.main()
        rows = protocol.read_jsonl(output)
        self.assertEqual(len(rows), 4250)
        self.assertEqual(len({row["subset"] for row in rows}), 21)
        self.assertEqual(len({row["id"] for row in rows}), 4250)

    def test_longbench_equal_task_weighting(self):
        common = dict(truncated_tokens=0, prediction="a", wall_s=1, input_tokens=2,
                      output_tokens=1, decode_steps=0, decode_ms=0,
                      peak_allocated_gib=1, kv_bytes={"codes": 1024}, cache_allocated_bytes={"codes": 2048},
                      selected_page_fraction=0.5)
        rows = [dict(common, subset=task, score=value) for task, value in
                [("qasper", 1), ("qasper", 1), ("trec", 0)]]
        overall, _ = protocol.summarize(rows, "longbench")
        self.assertEqual(overall["score_pct"], 50)
        self.assertAlmostEqual(overall["sample_mean_score_pct"], 200 / 3)
        self.assertFalse(overall["all_21_tasks"])
        self.assertAlmostEqual(protocol.summarize(rows, "crisisfacts")[0]["score_pct"], 200 / 3)

    def test_gsm8k_reference(self):
        source = self.root / "test.jsonl"
        source.write_text(json.dumps({"question": "q", "answer": "calculation\n#### 1,200"}), encoding="utf-8")
        sample = next(prepare.gsm8k(source))
        self.assertEqual(sample["max_new_tokens"], 256)
        self.assertEqual(protocol.score(sample, "#### 1200")["score"], 1.0)

    def test_crisisfacts(self):
        source = self.root / "facts.json"
        spans = [dict(start=i, end=i+1, label="USEFUL_FACT", facts=[i]) for i in range(3)]
        source.write_text(json.dumps({"CrisisFACTS-001-r1": {"text": "abc", "spans": spans}}))
        row = next(prepare.crisisfacts(source))
        self.assertEqual(row["max_new_tokens"], 96)
        self.assertEqual(protocol.score(row, "")["score"], 0.0)

    def test_timing_replay(self):
        source = self.root / "case.json"
        source.write_text(json.dumps(dict(input_ids=[1, 2], output=2, reference_ids=[3, 4])))
        _, ids, ref, _, digest = load_case(source, None)
        self.assertEqual((ids, ref), ([[1, 2]], [[3, 4]]))
        self.assertEqual(digest, protocol.token_hash([3, 4]))

    def test_private_paths_stay_local(self):
        cfg = dict(model=str(self.root), train_data="private", validation_data="private",
                   model_signature={"path": "private", "config_sha256": "stable"},
                   streams=[{"path": "private", "tokens": 2048}], group_size=128)
        clean = public_metadata(cfg)
        self.assertEqual(clean, dict(model_signature={"config_sha256": "stable"},
                                     streams=[{"tokens": 2048}], group_size=128))
        self.assertEqual(cfg["model_signature"]["path"], "private")
        source, target = self.root / "tokenizer_config.json", self.root / "export.json"
        source.write_text(json.dumps({"_name_or_path": "private", "tokenizer_file": str(self.root / "tokenizer.json"),
                                      "chat_template": "template", "nested": {"name_or_path": "private"}}))
        copy_configuration(source, target)
        self.assertEqual(json.loads(target.read_text()), {"chat_template": "template", "nested": {}})


if __name__ == "__main__":
    unittest.main()
