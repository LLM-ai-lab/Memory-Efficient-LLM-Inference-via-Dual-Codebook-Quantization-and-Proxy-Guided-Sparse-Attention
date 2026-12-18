"""DCQ-SA generation and paired timing on one CUDA device."""

from dataclasses import dataclass, field
from pathlib import Path
import time

from .kv_metrics import KV_ACCOUNTING, dense_metrics


MODELS = {"llama3_8b": 8192, "llama2_13b": 4096}
METHODS = {"A": "FP16 + FA", "B": "DCQ-W4", "C": "W4 + dense INT8 KV", "D": "DCQ-SA"}
ROUTE_NAMES = {"C": "w4_int8_dense", "D": "dcq_sa"}
ABLATIONS = {"fp16_k4": "FP16 KV / INT4 routing", "int8_k8": "INT8 KV / INT8 routing"}
ALL_METHODS = METHODS | ABLATIONS
TIMING_PROTOCOL = {
    "wall_start": "before_kv_cache_creation",
    "wall_end": "after_final_token_gpu_synchronization",
    "prefill_end": "after_first_token_selection",
    "decode_steps": "output_tokens_per_sequence_minus_one",
}


@dataclass
class Generation:
    output_ids: list[list[int]]
    stop_reason: str
    prefill_ms: float
    decode_ms: float
    wall_s: float
    decode_steps: int
    peak_allocated_gib: float
    peak_reserved_gib: float
    kv_bytes: dict[str, int]
    selected_page_fraction: float
    cache_allocated_bytes: dict[str, int]
    kv_mib: float = field(init=False)
    cache_allocated_mib: float = field(init=False)
    kv_accounting: str = field(init=False, default=KV_ACCOUNTING)

    def __post_init__(self):
        self.kv_mib = sum(self.kv_bytes.values()) / 2**20
        self.cache_allocated_mib = sum(self.cache_allocated_bytes.values()) / 2**20


class Engine:
    def __init__(self, model_name, arm, model_path=None, export_path=None, batch_size=1, context_limit=None, *, legacy_decode=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_name not in MODELS or arm not in ALL_METHODS or batch_size < 1:
            raise ValueError("Expected a supported model, method, and positive batch size")
        if arm in ABLATIONS and batch_size != 1:
            raise ValueError("The Table 2(a) precision variants require batch size 1")
        if not torch.cuda.is_available():
            raise RuntimeError("An NVIDIA CUDA GPU is required for generation")
        self.arm = arm
        self.batch_size = batch_size
        self.model_name = model_name
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if arm == "A":
            if model_path is None:
                raise ValueError("--model is required for arm A")
            checkpoint = Path(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                checkpoint, local_files_only=True, torch_dtype=torch.float16,
                attn_implementation="flash_attention_2", low_cpu_mem_usage=True,
            ).cuda().eval()
        else:
            from .weights.kernel_model import load_kernel_model

            if export_path is None:
                raise ValueError("--export is required for compressed weight configurations")
            export_path = Path(export_path)
            checkpoint = export_path / "configuration"
            if model_name == "llama3_8b" and batch_size == 1:
                from .weights.optimized_model import load_optimized_model
                from .weights.pair_prefill_model import install_pair_prefill
                from .weights.byte_pair_prefill.install import InstalledBytePairPrefill
                from .weights.prefill_mlp_fused.install import InstalledPrefillMLPFused

                self.model = load_optimized_model(export_path)
                install_pair_prefill(self.model)
                self.model._weight_prefill = InstalledBytePairPrefill(self.model)
                self.model._weight_prefill.activate(True)
                self.model._weight_mlp = InstalledPrefillMLPFused(self.model)
                self.model._weight_mlp.activate(True)
            else:
                self.model = load_kernel_model(export_path, "joint")
            # FlashAttention layers read the configuration on each call.
            self.model.config._attn_implementation = "flash_attention_2"
        config = self.model.config
        config.pretraining_tp = 1
        config.use_cache = True
        expected = (4096, 32, 8) if model_name == "llama3_8b" else (5120, 40, 40)
        if (config.hidden_size, config.num_attention_heads, config.num_key_value_heads) != expected:
            raise ValueError(f"Checkpoint shape does not match {model_name}")
        self.context_limit = context_limit if context_limit is not None else MODELS[model_name]
        if not 2 <= self.context_limit <= config.max_position_embeddings:
            raise ValueError(f"Context limit must be between 2 and {config.max_position_embeddings}")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        eos = self.model.generation_config.eos_token_id
        self.stops = set(eos if isinstance(eos, list) else [eos]) | {self.tokenizer.eos_token_id}
        if model_name == "llama3_8b":
            self.stops.add(128001)
        self.stops.discard(None)
        self.fast_decode = None
        if not legacy_decode and arm in ("B", "C", "D") and batch_size == 1:
            from .weights.decode import install_decode

            self.fast_decode = install_decode(self.model, model_name)
            if self.fast_decode == "llama2_13b" and arm == "B":
                from .attention.llama import bind_dense13

                bind_dense13(self.model)
        self._routed_cache = None
        self._originals = tuple(layer.self_attn.forward for layer in self.model.model.layers)

    def generate(self, input_ids, max_new_tokens, *, reference_ids=None, fixed_length=False,
                 cache_output_tokens=None, stop_sequence=()):
        import torch

        ids = torch.as_tensor(input_ids, dtype=torch.long, device="cuda")
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.shape[0] != self.batch_size or ids.shape[1] < 1:
            raise ValueError("Expected a nonempty, rectangular batch of token IDs")
        capacity = max_new_tokens if cache_output_tokens is None else cache_output_tokens
        if not 1 <= max_new_tokens <= capacity or ids.shape[1] + capacity > self.context_limit:
            raise ValueError("Input and output budget exceed the configured context limit")
        if self.batch_size > 1 and not fixed_length and reference_ids is None:
            raise ValueError("Static batches require fixed-length generation or reference trajectories")
        if stop_sequence and (fixed_length or reference_ids is not None):
            raise ValueError("A stop sequence requires single-request greedy generation")
        reference = None
        if reference_ids is not None:
            reference = torch.as_tensor(reference_ids, dtype=torch.long, device="cuda").reshape(self.batch_size, -1)
            if reference.shape[1] != max_new_tokens:
                raise ValueError("Reference trajectory length must equal the output token count")

        with torch.inference_mode():
            try:
                return self._generate(ids, max_new_tokens, ids.shape[1] + capacity, reference,
                                      fixed_length, tuple(stop_sequence))
            finally:
                # The routed forward methods capture this request's cache. Release
                # it even on failure so warmup cannot supply the next allocation.
                if self._routed_cache is not None:
                    for layer, original in zip(self.model.model.layers, self._originals):
                        layer.self_attn.forward = original
                    self._routed_cache = None

    def _cache(self, capacity):
        from transformers.cache_utils import DynamicCache

        if self.arm not in ROUTE_NAMES and self.arm not in ABLATIONS:
            return DynamicCache()
        from .attention.cache import PAGE, ROUTES, ReviewCache
        from .attention.llama import bind_cache

        capacity = ((capacity + PAGE - 1) // PAGE) * PAGE
        if self.arm in ABLATIONS:
            from .attention.precision.cache import AblationCache

            self._routed_cache = AblationCache(self.model.config, capacity, self.arm)
        else:
            self._routed_cache = ReviewCache(self.model.config, capacity, ROUTES[ROUTE_NAMES[self.arm]], self.batch_size)
        # The fused 13B writer produces INT4 proxies for arm D. Arm C
        # uses its grouped weights with the original dense INT8 cache.
        writer_model = self.fast_decode
        if writer_model == "llama2_13b" and self.arm != "D":
            writer_model = None
        bind_cache(self.model, self._routed_cache, writer_model)
        return self._routed_cache

    def _generate(self, ids, count, capacity, reference, fixed_length, stop_sequence):
        import torch

        length = ids.shape[1]
        positions = torch.arange(length + count, device=ids.device)
        start, first, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        wall_start = time.perf_counter()
        start.record()
        # Both timers include creation of a fresh KV cache for this request.
        cache = self._cache(capacity)
        if cache is self._routed_cache:
            cache.reset()
        output = self.model(ids, past_key_values=cache, cache_position=positions[:length], use_cache=True, logits_to_keep=1)
        token = output.logits[:, -1].argmax(-1, keepdim=True)
        first.record()
        tokens = [token]
        stop = "reference_length" if reference is not None else "max_new_tokens"
        check_eos = reference is None and not fixed_length
        generated = []
        for i in range(1, count + 1):
            if check_eos:
                value = token.item()
                if value in self.stops:
                    stop = "eos"
                    break
                if stop_sequence:
                    generated.append(value)
                    if tuple(generated[-len(stop_sequence):]) == stop_sequence:
                        stop = "gsm8k_next_question"
                        break
            if i == count:
                break
            step_input = token if reference is None else reference[:, i - 1:i]
            output = self.model(step_input, past_key_values=cache, cache_position=positions[length + i - 1:length + i],
                                use_cache=True, logits_to_keep=1)
            token = output.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(token)
        end.record()
        end.synchronize()
        wall = time.perf_counter() - wall_start
        peak = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        if not torch.isfinite(output.logits).all().item():
            raise FloatingPointError("Generation ended with non-finite logits")
        kv, allocated, fraction = self._cache_metrics(cache)
        return Generation(torch.cat(tokens, dim=1).tolist(), stop, start.elapsed_time(first),
                          first.elapsed_time(end) if len(tokens) > 1 else 0.0, wall,
                          len(tokens) - 1, peak, reserved, kv, fraction, allocated)

    def _cache_metrics(self, cache):
        if cache is self._routed_cache:
            fractions = [row["selected"] / ((row["length"] + 15) // 16) for row in cache.stats]
            return cache.logical(), cache.allocation(), sum(fractions) / len(fractions) if fractions else 1.0
        logical, allocated = dense_metrics((t for layer in cache for t in layer), "fp16_kv")
        return logical, allocated, 1.0
