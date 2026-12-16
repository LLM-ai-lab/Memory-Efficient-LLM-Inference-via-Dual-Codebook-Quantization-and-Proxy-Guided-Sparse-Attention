"""Standalone text inference for the Qwen3.5-4B DCQ export."""

import json
from pathlib import Path
from statistics import mean

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoTokenizer, __version__ as transformers_version

from .runtime import Engine


def _load_qwen_modules():
    if transformers_version != "5.3.0":
        raise RuntimeError("Use the Qwen environment in requirements-qwen.txt (Transformers 5.3.0)")

    # FLA imports the public placement API. PyTorch 2.4 exposes the same
    # implementation through the legacy namespace used by the original runner.
    from torch.distributed import _tensor, tensor

    for name in ("DTensor", "Placement", "Replicate", "Shard", "distribute_module"):
        if not hasattr(tensor, name):
            setattr(tensor, name, getattr(_tensor, name))

    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from .attention import qwen

    return hf, qwen


def _load_export(folder, cls):
    from .weights.kernel_model import GKernelLinear

    class QwenDCQLinear(GKernelLinear):
        def forward(self, x):
            return super().forward(x.half()).to(x.dtype)

    config = AutoConfig.from_pretrained(folder / "configuration", local_files_only=True).text_config
    shape = config.hidden_size, config.num_attention_heads, config.num_key_value_heads, config.head_dim
    if shape != (2560, 16, 4, 256) or len(config.layer_types) != 32 or config.layer_types.count("full_attention") != 8:
        raise ValueError("Expected the Qwen3.5-4B text decoder with eight full-attention layers")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["weight_bits"], manifest["scale_bits"], manifest["group_size"]) != (4, 4, 128):
        raise ValueError("Expected a packed 4-bit weight and 4-bit scale export with group size 128")
    matrices = [matrix for block in manifest["blocks"] for matrix in block["matrices"]]
    packed = {matrix["weight_key"] for matrix in matrices}
    if len(packed) != manifest["matrices"] or len(matrices) != len(packed):
        raise ValueError("Duplicate or missing packed matrix records")

    config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = cls(config)
    high_precision = torch.load(folder / "high_precision.pt", map_location="cpu", mmap=True, weights_only=True)
    if (set(high_precision) & packed) or set(model.state_dict()) != (set(high_precision) | packed):
        raise ValueError("The packed matrices and high-precision state do not cover the Qwen text decoder")
    model.load_state_dict(high_precision, assign=True, strict=False)
    for matrix in matrices:
        name = matrix["weight_key"].removesuffix(".weight")
        old = model.get_submodule(name)
        artifact = torch.load(folder / matrix["artifact"], map_location="cpu", mmap=True, weights_only=True)
        if artifact["weight_key"] != matrix["weight_key"] or tuple(old.weight.shape) != tuple(artifact["shape"]):
            raise ValueError(f"Packed matrix does not match {name}")
        bias = old.bias.cuda() if old.bias is not None else None
        parent, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, QwenDCQLinear(artifact, "joint", bias=bias))
    model.tie_weights()
    model.cuda().eval()
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError("The export left a parameter on the meta device")
    return model


class QwenEngine(Engine):
    def __init__(self, arm, export_path, context_limit=None):
        if arm not in ("B", "D") or export_path is None:
            raise ValueError("Qwen3.5-4B W4 generation requires a local --export and arm B or D")
        if not torch.cuda.is_available():
            raise RuntimeError("An NVIDIA CUDA GPU is required for Qwen generation")
        hf, qwen = _load_qwen_modules()
        if hf.chunk_gated_delta_rule is None or hf.fused_recurrent_gated_delta_rule is None:
            raise RuntimeError("The Qwen runtime requires the FLA backend from requirements-qwen.txt")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model_name = "qwen35_4b"
        self.arm = arm
        self.batch_size = 1
        self._routed_cache = None
        self._hf, self._qwen = hf, qwen

        folder = Path(export_path)
        self.model = _load_export(folder, hf.Qwen3_5ForCausalLM)
        self.model.config._attn_implementation = "flash_attention_2"
        hf.ALL_ATTENTION_FUNCTIONS.register("flash_attention_2", qwen.flash_attention_contiguous)
        if arm == "D":
            qwen.install_sparse(self.model)
        self.tokenizer = AutoTokenizer.from_pretrained(folder / "configuration", local_files_only=True)
        eos = self.model.generation_config.eos_token_id
        self.stops = set(eos if isinstance(eos, list) else [eos]) | {self.tokenizer.eos_token_id}
        self.stops.discard(None)
        self.context_limit = 8192 if context_limit is None else context_limit
        if not 2 <= self.context_limit <= self.model.config.max_position_embeddings:
            raise ValueError(f"Context limit must be between 2 and {self.model.config.max_position_embeddings}")

    def _cache(self, capacity):
        if self.arm == "B":
            return self._hf.Qwen3_5DynamicCache(self.model.config)
        page = self._qwen.PAGE
        capacity = ((capacity + page - 1) // page) * page
        return self._qwen.HybridCache(self.model.config, capacity, self._qwen.SparseWorkspace(capacity))

    def _cache_metrics(self, cache):
        def nbytes(tensors):
            return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                        for t in tensors if t is not None and t.numel()}.values())

        recurrent = nbytes([*cache.conv_states, *cache.recurrent_states])
        if self.arm == "B":
            return {"bf16_kv": nbytes([*cache.key_cache, *cache.value_cache]), "deltanet_state": recurrent}, 1.0
        layers = cache.routed.values()
        buffers = {
            "int8_kv": [layer.k8 for layer in layers] + [layer.v8 for layer in layers],
            "scales": [layer.ks for layer in layers] + [layer.vs for layer in layers],
            "int4_proxy": [layer.proxy for layer in layers],
            "fp16_protected": [layer.hotk for layer in layers] + [layer.hotv for layer in layers],
            "page_tables": [layer.pages for layer in layers],
            "workspace": cache.workspace.tensors(),
        }
        kv = {name: nbytes(tensors) for name, tensors in buffers.items()}
        kv["deltanet_state"] = recurrent
        return kv, mean(cache.selected_fractions) if cache.selected_fractions else 1.0
