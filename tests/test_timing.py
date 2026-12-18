"""Check the request timing boundaries without a CUDA device or model weights."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from dcqsa import runtime
from dcqsa.evaluation.protocol import group_summary, timing_metrics


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.caches = []
        clock = self.events

        class Event:
            def __init__(self, **kwargs):
                pass

            def record(self):
                self.index = len(clock)
                clock.append("event")

            def synchronize(self):
                clock.append("sync")

            def elapsed_time(self, other):
                return other.index - self.index

        def allocate(*args):
            clock.append("allocate")
            cache = SimpleNamespace(reset=lambda: clock.append("reset"))
            self.caches.append(cache)
            return cache

        def select(*args, **kwargs):
            clock.append("select")
            return SimpleNamespace(item=lambda: 99)

        def wall_time():
            clock.append("wall")
            return len(clock)

        torch = MagicMock()
        torch.inference_mode = nullcontext
        torch.cuda.Event = Event
        torch.as_tensor.return_value.ndim = 2
        torch.as_tensor.return_value.shape = (1, 2)
        torch.as_tensor.return_value.reshape.return_value.shape = (1, 3)
        engine = self.engine = runtime.Engine.__new__(runtime.Engine)
        engine.arm, engine.batch_size, engine.context_limit = "D", 1, 64
        engine.fast_decode = engine._routed_cache = None
        engine.stops = {99}
        engine.model = MagicMock()
        engine.model.return_value.logits.__getitem__.return_value.argmax.side_effect = select
        engine.model.model.layers = [SimpleNamespace(self_attn=SimpleNamespace(forward="original"))]
        engine._originals = ("original",)
        engine._cache_metrics = lambda cache: ({}, {}, 1.0)

        def bind(model, cache, writer):
            model.model.layers[0].self_attn.forward = cache

        modules = {
            "torch": torch,
            "transformers.cache_utils": SimpleNamespace(DynamicCache=allocate),
            "dcqsa.attention.cache": SimpleNamespace(PAGE=16, ROUTES={"dcq_sa": "D", "w4_int8_dense": "C"},
                                                    ReviewCache=allocate),
            "dcqsa.attention.llama": SimpleNamespace(bind_cache=bind),
        }
        for patcher in (patch.dict(sys.modules, modules),
                        patch.object(runtime, "time", SimpleNamespace(perf_counter=wall_time))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_warmup_and_replay_use_separate_caches(self):
        for arm in "ABCD":
            self.engine.arm = arm
            self.engine.generate([1, 2], 1, fixed_length=True, cache_output_tokens=3)
            self.events.clear()
            result = self.engine.generate([1, 2], 3, reference_ids=[3, 4, 5])
            self.assertIsNot(self.caches[-2], self.caches[-1])
            order = ["wall", "event", "allocate"]
            if arm in "CD":
                order.append("reset")
            self.assertEqual(self.events, order + ["select", "event", "select", "select", "event", "sync", "wall"])
            self.assertEqual(result.prefill_ms, len(order))
            self.assertEqual(result.decode_steps, 2)
            self.assertEqual(result.decode_ms, 3)
            self.assertEqual(result.wall_s, len(self.events) - 1)
            self.assertIsNone(self.engine._routed_cache)

    def test_immediate_eos(self):
        result = self.engine.generate([1, 2], 8)
        self.assertEqual(result.stop_reason, "eos")
        self.assertEqual((result.decode_steps, result.decode_ms), (0, 0))
        self.assertIsNone(timing_metrics(2, 1, result.wall_s, 0, 0)["step_ms"])

    def test_failure_releases_cache(self):
        self.engine.model.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.engine.generate([1, 2], 3)
        self.assertIsNone(self.engine._routed_cache)
        self.assertEqual(self.engine.model.model.layers[0].self_attn.forward, "original")

    def test_batch_throughput_and_step_count(self):
        metrics = timing_metrics(16 * 1024, 16 * 48, 2, 940, 47)
        self.assertEqual(metrics, dict(total_tok_s=8576, output_tok_s=384, step_ms=20))

    def test_unequal_output_lengths(self):
        common = dict(score=1, prediction="a", truncated_tokens=0, kv_bytes={}, cache_allocated_bytes={},
                      peak_allocated_gib=1, selected_page_fraction=0.5)
        rows = [dict(common, input_tokens=8, output_tokens=2, wall_s=1, decode_steps=1, decode_ms=20),
                dict(common, input_tokens=10, output_tokens=4, wall_s=2, decode_steps=3, decode_ms=120)]
        result = group_summary(rows)
        self.assertEqual(result["step_ms"], 35)
        self.assertEqual(result["total_tok_s"], 8)
        self.assertEqual(result["output_tok_s"], 2)
