"""Logical KV and backing storage are separate metrics, both in bytes."""

import math


KV_ACCOUNTING = "logical_v1"


def allocated_bytes(tensors):
    """Count each backing allocation once, including unused capacity."""
    storage = {}
    for t in tensors:
        if t is not None and t.numel():
            block = t.untyped_storage()
            storage[block.data_ptr()] = block.nbytes()
    return sum(storage.values())


def dense_metrics(tensors, name):
    """Dynamic caches expose views of the live key and value tensors."""
    tensors = [t for t in tensors if t is not None]
    live = sum(t.numel() * t.element_size() for t in tensors)
    return {name: live}, {name: allocated_bytes(tensors)}


def qwen_metrics(cache, arm, layout):
    """Count only global attention in Table 9. Keep recurrent state in diagnostics."""
    if arm == "B":
        tensors = [t for i in cache.transformer_layers for t in (cache.key_cache[i], cache.value_cache[i])]
        logical, allocated = dense_metrics(tensors, "bf16_kv")
    elif arm == "D":
        layers = list(cache.routed.values())
        h, d = layout.HEADS, layout.DIM
        tokens = h * sum(layer.length for layer in layers)
        # Count the read and write tables at the live page budget, even when
        # the kernel creates a temporary table instead of retaining both.
        indices = sum(math.ceil(math.ceil(layer.length / layout.PAGE) ** (2 / 3)) for layer in layers)
        logical = {
            "int8_kv": tokens * 2 * d,
            "scales": tokens * 4,
            "int4_proxy": tokens * (d // 2),
            "fp16_protected": len(layers) * h * layout.HOT * 2 * d * 2,
            "page_tables": h * indices * 2 * 4,
        }
        allocated = {
            "int8_kv": allocated_bytes(t for layer in layers for t in (layer.k8, layer.v8)),
            "scales": allocated_bytes(t for layer in layers for t in (layer.ks, layer.vs)),
            "int4_proxy": allocated_bytes(layer.proxy for layer in layers),
            "fp16_protected": allocated_bytes(t for layer in layers for t in (layer.hotk, layer.hotv)),
            "page_tables": allocated_bytes(layer.pages for layer in layers),
            "workspace": allocated_bytes(cache.workspace.tensors()),
        }
    else:
        raise ValueError("Expected Qwen arm B or D")
    allocated["deltanet_state"] = allocated_bytes([*cache.conv_states, *cache.recurrent_states])
    return logical, allocated
