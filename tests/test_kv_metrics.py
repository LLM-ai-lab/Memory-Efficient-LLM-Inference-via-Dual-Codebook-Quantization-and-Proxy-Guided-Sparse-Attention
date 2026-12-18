"""Small tensor stand-ins exercise cache accounting without loading model weights."""

from dataclasses import asdict
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcqsa.evaluation.protocol import group_summary
from dcqsa.kv_metrics import dense_metrics, qwen_metrics
from dcqsa.runtime import Engine, Generation


# Only the GPU-dependent imports are stubbed. Use the real Llama budget and accounting.
with patch.dict(sys.modules, {
    "torch": NS(float16=None),
    "flash_attn": NS(flash_attn_func=None),
    "transformers.cache_utils": NS(Cache=object),
}):
    from dcqsa.attention.cache import ReviewCache, ROUTES
    from dcqsa.attention.precision.cache import AblationCache


MIB = 2**20
QWEN = NS(HEADS=4, DIM=256, HOT=64, PAGE=16)


def tensor(size, *, allocated=None):
    block = NS(nbytes=lambda: size if allocated is None else allocated)
    block.data_ptr = lambda: id(block)
    return NS(numel=lambda: size, element_size=lambda: 1, untyped_storage=lambda: block)


def llama(length, layers, heads, route="dcq_sa"):
    return NS(layers=range(layers), H=heads, route=ROUTES[route], quest=None,
              get_seq_length=lambda: length)


def qwen(length, capacity):
    def layer():
        slots = QWEN.HEADS * capacity
        return NS(length=length, k8=tensor(256 * slots), v8=tensor(256 * slots),
                  ks=tensor(2 * slots), vs=tensor(2 * slots), proxy=tensor(128 * slots),
                  hotk=tensor(131072), hotv=tensor(131072), pages=None)

    return NS(routed={i: layer() for i in range(3, 32, 4)}, workspace=NS(tensors=lambda: [tensor(MIB)]),
              conv_states=[tensor(MIB)], recurrent_states=[tensor(48 * MIB)])


class KVTests(unittest.TestCase):
    def test_table_b1(self):
        cases = [
            (32, 8, [59, 143, 191, 1039, 4111, 7183, 8191],
             [12.67, 19.32, 23.12, 90.22, 333.27, 576.30, 656.05]),
            (40, 40, [59, 143, 191, 1039, 2063, 3087, 4095],
             [79.21, 120.76, 144.50, 563.87, 1070.23, 1576.58, 2075.01]),
        ]
        for layers, heads, lengths, expected in cases:
            for length, value in zip(lengths, expected):
                with self.subTest(layers=layers, length=length):
                    logical = ReviewCache.logical(llama(length, layers, heads))
                    self.assertEqual(round(sum(logical.values()) / MIB, 2), value)

    def test_llama_batch_and_allocation_are_separate(self):
        cache = llama(191, 32, 16)
        cache.stats = []
        cache.logical = lambda: ReviewCache.logical(cache)
        cache.allocation = lambda: {"codes": 500 * MIB, "shared_workspace": MIB}
        engine = Engine.__new__(Engine)
        engine._routed_cache = cache
        live, allocated, _ = engine._cache_metrics(cache)
        self.assertEqual(sum(live.values()), 2 * sum(ReviewCache.logical(llama(191, 32, 8)).values()))
        self.assertEqual(sum(allocated.values()), 501 * MIB)
        self.assertNotIn("shared_workspace", live)
        dense8 = ReviewCache.logical(llama(191, 32, 8, "w4_int8_dense"))
        self.assertEqual(dense8["proxy_or_bounds"] + dense8["page_tables"], 0)

    def test_precision_ablations_exclude_placeholders_and_aliases(self):
        cache = llama(64, 32, 8)
        cache.arm = "fp16_k4"
        fp16 = AblationCache.logical(cache)
        self.assertEqual(fp16["fp16_protected"], 0)
        self.assertEqual(fp16["scales"], 32 * 8 * 64 * 2)
        self.assertEqual(fp16["proxy_or_bounds"], 32 * 8 * 64 * 64)
        cache.arm = "int8_k8"
        int8 = AblationCache.logical(cache)
        self.assertEqual(int8["proxy_or_bounds"], 0)
        self.assertEqual(int8["fp16_protected"], 8 * MIB)

    def test_dense_views_and_shared_backing(self):
        k = tensor(100, allocated=512)
        v = tensor(100)
        v.untyped_storage = k.untyped_storage
        self.assertEqual(dense_metrics([k, v], "fp16_kv"), ({"fp16_kv": 200}, {"fp16_kv": 512}))

    def test_qwen_dense_global_layers_only(self):
        cache = qwen(64, 128)
        cache.transformer_layers = list(cache.routed)
        cache.key_cache = [tensor(4 * 256 * 64 * 2) if i in cache.routed else None for i in range(32)]
        cache.value_cache = [tensor(4 * 256 * 64 * 2) if i in cache.routed else None for i in range(32)]
        logical, allocated = qwen_metrics(cache, "B", QWEN)
        self.assertEqual(logical, {"bf16_kv": 2 * MIB})
        self.assertEqual(allocated["deltanet_state"], 49 * MIB)

    def test_qwen_sparse_live_length_not_capacity(self):
        short = qwen(2048, 2048)
        reserved = qwen(2048, 8192)
        a, alloc_a = qwen_metrics(short, "D", QWEN)
        b, alloc_b = qwen_metrics(reserved, "D", QWEN)
        self.assertEqual(a, b)
        self.assertGreater(sum(alloc_b.values()), sum(alloc_a.values()))
        self.assertEqual(a["page_tables"], 8 * 4 * 26 * 2 * 4)
        self.assertEqual(a["fp16_protected"], 2 * MIB)
        self.assertEqual(sum(a.values()) / MIB, 42.25634765625)
        self.assertNotIn("workspace", a)
        self.assertNotIn("deltanet_state", a)
        self.assertEqual(alloc_a["workspace"], MIB)
        self.assertEqual(alloc_a["deltanet_state"], 49 * MIB)

    def test_summary_averages_requests_and_rejects_legacy_rows(self):
        rows = []
        for count, size in [(1, MIB), (3, 2 * MIB)]:
            result = Generation([[1] * count], "eos", 1, count - 1, 1, count - 1, 7, 8,
                                {"codes": size}, 1.0, {"codes": 5 * MIB, "workspace": MIB})
            rows.append(dict(asdict(result), prediction="ok", score=1, truncated_tokens=0,
                             input_tokens=15, output_tokens=count))
            self.assertEqual(rows[-1]["kv_accounting"], "logical_v1")
            self.assertEqual(result.kv_mib, size / MIB)
            self.assertEqual(result.cache_allocated_mib, 6)
        summary = group_summary(rows)
        self.assertEqual(summary["kv_mean_mib"], 1.5)
        self.assertEqual(summary["cache_allocated_mean_mib"], 6)
        self.assertEqual(summary["peak_allocated_gib"], 7)
        del rows[0]["cache_allocated_bytes"]
        with self.assertRaisesRegex(ValueError, "Legacy KV"):
            group_summary(rows)
