"""256-wide D-CoSA attention for the full-attention layers of Qwen3.5."""

import math
from types import MethodType

import torch
from flash_attn import flash_attn_func
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
import triton
import triton.language as tl

HEADS = 4
GROUP = 4
DIM = 256
PAGE = 16
SINK = 4
RECENT = 60
HOT = SINK + RECENT


def flash_attention_contiguous(module, query, key, value, attention_mask, scaling, **kwargs):
    if attention_mask is not None or query.size(0) != 1:
        raise ValueError("Qwen3.5 DCQ-SA requires a single unpadded text request")
    return flash_attn_func(
        query.transpose(1, 2).contiguous(), key.transpose(1, 2).contiguous(),
        value.transpose(1, 2).contiguous(), softmax_scale=scaling, causal=query.size(2) > 1,
    ), None


@triton.jit
def _append(q, k, v, Q8, QS, K8, KS, V8, VS, Proxy, HotK, HotV,
            Pos, Capacity: tl.constexpr):
    h = tl.program_id(0)
    kind = tl.program_id(1)
    d = tl.arange(0, 256)
    if kind < 4:
        x = tl.load(q + (h * 4 + kind) * 256 + d).to(tl.float32)
    elif kind == 4:
        x = tl.load(k + h * 256 + d).to(tl.float32)
    else:
        x = tl.load(v + h * 256 + d).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1.e-8) / 127.
    c = tl.extra.cuda.libdevice.rint(x / scale).to(tl.int8)
    if kind < 4:
        tl.store(Q8 + (h * 4 + kind) * 256 + d, c)
        tl.store(QS + h * 4 + kind, scale)
    else:
        pos = tl.load(Pos)
        slot = tl.where(pos < 4, pos, 4 + (pos - 4) % 60)
        if kind == 4:
            tl.store(K8 + (h * Capacity + pos) * 256 + d, c)
            tl.store(KS + h * Capacity + pos, scale)
            tl.store(HotK + (h * 64 + slot) * 256 + d, x)
            signed = tl.where(c < 0, -1, 1) * tl.minimum((tl.abs(c.to(tl.int32)) + 9) // 18, 7)
            lo, hi = tl.split(tl.reshape(signed, (128, 2)))
            pair = tl.arange(0, 128)
            tl.store(Proxy + (h * Capacity + pos) * 128 + pair, (lo & 15) | ((hi & 15) << 4))
        else:
            tl.store(V8 + (h * Capacity + pos) * 256 + d, c)
            tl.store(VS + h * Capacity + pos, scale)
            tl.store(HotV + (h * 64 + slot) * 256 + d, x)


@triton.jit
def _score(Q8, QS, K8, KS, Proxy, Scores, Length, Capacity: tl.constexpr,
           Pages, Exact: tl.constexpr):
    h, page = tl.program_id(0), tl.program_id(1)
    toks = page * 16 + tl.arange(0, 16)
    g = tl.arange(0, 16)
    d = tl.arange(0, 256)
    q = tl.load(Q8 + (h * 4 + g[:, None]) * 256 + d[None, :], g[:, None] < 4, 0)
    if Exact:
        k = tl.load(K8 + (h * Capacity + toks[None, :]) * 256 + d[:, None])
    else:
        packed = tl.load(Proxy + (h * Capacity + toks[None, :]) * 128 + d[:, None] // 2).to(tl.int32)
        nibble = (packed >> ((d[:, None] % 2) * 4)) & 15
        k = tl.where(nibble < 8, nibble, nibble - 16).to(tl.int8)
        v = q.to(tl.int32)
        q = (tl.where(v < 0, -1, 1) * tl.minimum((tl.abs(v) + 9) // 18, 7)).to(tl.int8)
    dots = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32)
    qs = tl.load(QS + h * 4 + g, g < 4, 0).to(tl.float32)
    ks = tl.load(KS + h * Capacity + toks, toks < Length, 0).to(tl.float32)
    score = tl.where((g[:, None] < 4) & (toks[None, :] < Length),
                     dots * qs[:, None] * ks[None, :], -float("inf"))
    maximum = tl.max(tl.max(score, 0), 0)
    tl.store(Scores + h * Pages + page,
             tl.where((page == 0) | (page >= tl.maximum(Length - 60, 0) // 16), 1.e20, maximum))


@triton.jit
def _parts(Q, Q8, QS, K8, KS, V8, VS, HotK, HotV, Selected,
           Maxima, Sums, Numerators, Length, Capacity: tl.constexpr, Count):
    h, part = tl.program_id(0), tl.program_id(1)
    page = tl.load(Selected + h * Count + part)
    tokens = page * 16 + tl.arange(0, 16)
    g, d = tl.arange(0, 16), tl.arange(0, 256)
    valid = tokens < Length
    hot = valid & ((tokens < 4) | (tokens >= Length - 60))
    slot = tl.where(tokens < 4, tokens, 4 + (tokens - 4) % 60)
    q8 = tl.load(Q8 + (h * 4 + g[:, None]) * 256 + d[None, :], g[:, None] < 4, 0)
    k8 = tl.load(K8 + (h * Capacity + tokens[None, :]) * 256 + d[:, None], valid[None, :], 0)
    qs = tl.load(QS + h * 4 + g, g < 4, 0).to(tl.float32)
    ks = tl.load(KS + h * Capacity + tokens, valid, 0).to(tl.float32)
    cold_logits = tl.dot(q8, k8, out_dtype=tl.int32).to(tl.float32) * qs[:, None] * ks[None, :]
    q = tl.load(Q + (h * 4 + g[:, None]) * 256 + d[None, :], g[:, None] < 4, 0)
    kh = tl.load(HotK + (h * 64 + slot[None, :]) * 256 + d[:, None], hot[None, :], 0)
    hot_logits = tl.dot(q, kh)
    logits = tl.where(valid[None, :], tl.where(hot[None, :], hot_logits, cold_logits) * 0.0625, -float("inf"))
    maximum = tl.max(logits, 1)
    probs = tl.exp(logits - maximum[:, None])
    v8 = tl.load(V8 + (h * Capacity + tokens[:, None]) * 256 + d[None, :], valid[:, None], 0)
    vs = tl.load(VS + h * Capacity + tokens, valid, 0).to(tl.float32)
    vh = tl.load(HotV + (h * 64 + slot[:, None]) * 256 + d[None, :], hot[:, None], 0)
    value = tl.where(hot[:, None], vh, (v8.to(tl.float32) * vs[:, None]).to(tl.float16))
    numerator = tl.dot(probs.to(tl.float16), value)
    p = (h * Count + part) * 4 + g
    tl.store(Maxima + p, maximum, g < 4)
    tl.store(Sums + p, tl.sum(probs, 1), g < 4)
    tl.store(Numerators + p[:, None] * 256 + d[None, :], numerator, g[:, None] < 4)


@triton.jit
def _merge(Maxima, Sums, Numerators, Out, Count, Blocks: tl.constexpr):
    h, g = tl.program_id(0), tl.program_id(1)
    part, d = tl.arange(0, Blocks), tl.arange(0, 64) + tl.program_id(2) * 64
    p = (h * Count + part) * 4 + g
    maxima = tl.load(Maxima + p, part < Count, -float("inf"))
    factor = tl.exp(maxima - tl.max(maxima, 0))
    sums = tl.load(Sums + p, part < Count, 0)
    num = tl.load(Numerators + p[:, None] * 256 + d[None, :], part[:, None] < Count, 0)
    value = tl.sum(factor[:, None] * num, 0) / tl.sum(factor * sums, 0)
    tl.store(Out + (h * 4 + g) * 256 + d, value)


def quantize(x):
    x = x.float()
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
    return (x / scale).round().to(torch.int8), scale.squeeze(-1).half()


def signed4(code):
    code = code.to(torch.int16)
    return ((code.abs() + 9) // 18).clamp_max(7) * code.sign()


class LayerCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.length = 0
        self.pages = None
        self.page_count = 0
        self.k8 = torch.empty((HEADS, capacity, DIM), device="cuda", dtype=torch.int8)
        self.v8 = torch.empty_like(self.k8)
        self.ks = torch.empty((HEADS, capacity), device="cuda", dtype=torch.float16)
        self.vs = torch.empty_like(self.ks)
        self.proxy = torch.empty((HEADS, capacity, DIM // 2), device="cuda", dtype=torch.uint8)
        self.hotk = torch.empty((HEADS, HOT, DIM), device="cuda", dtype=torch.float16)
        self.hotv = torch.empty_like(self.hotk)

    def prefill(self, key, value):
        length = key.size(1)
        self.length = length
        self.k8[:, :length], self.ks[:, :length] = quantize(key)
        self.v8[:, :length], self.vs[:, :length] = quantize(value)
        codes = signed4(self.k8[:, :length])
        self.proxy[:, :length] = ((codes[..., ::2] & 15) | ((codes[..., 1::2] & 15) << 4))
        selected = torch.arange(length, device=key.device)
        selected = selected[(selected < SINK) | (selected >= length - RECENT)]
        slots = torch.where(selected < SINK, selected, SINK + (selected - SINK) % RECENT)
        self.hotk[:, slots] = key[:, selected].half()
        self.hotv[:, slots] = value[:, selected].half()

    def tensors(self):
        return (self.k8, self.v8, self.ks, self.vs, self.proxy, self.hotk, self.hotv, self.pages)


class SparseWorkspace:
    def __init__(self, capacity):
        count = math.ceil((capacity // PAGE) ** (2 / 3))
        self.q8 = torch.empty((HEADS, GROUP, DIM), device="cuda", dtype=torch.int8)
        self.qs = torch.empty((HEADS, GROUP), device="cuda", dtype=torch.float16)
        self.maximum = torch.empty((HEADS, count, GROUP), device="cuda")
        self.sums = torch.empty_like(self.maximum)
        self.num = torch.empty((HEADS, count, GROUP, DIM), device="cuda")

    def tensors(self):
        return self.q8, self.qs, self.maximum, self.sums, self.num

    def route(self, layer, length, pages, count, exact):
        scores = torch.empty((HEADS, pages), device="cuda")
        _score[(HEADS, pages)](self.q8, self.qs, layer.k8, layer.ks, layer.proxy, scores,
                                length, layer.capacity, pages, exact, num_warps=4)
        return torch.argsort(scores, dim=1, descending=True, stable=True)[:, :count].to(torch.int32).contiguous()

    def decode(self, query, key, value, layer, position):
        q, k, v = (x.half().contiguous() for x in (query, key, value))
        length = layer.length + 1
        pages = math.ceil(length / PAGE)
        count = math.ceil(pages ** (2 / 3))
        _append[(HEADS, 6)](q, k, v, self.q8, self.qs, layer.k8, layer.ks, layer.v8, layer.vs,
                             layer.proxy, layer.hotk, layer.hotv, position, layer.capacity, num_warps=4)
        if layer.page_count != pages:
            current = self.route(layer, length, pages, count, exact=True)
        else:
            current = layer.pages
        _parts[(HEADS, count)](q, self.q8, self.qs, layer.k8, layer.ks, layer.v8, layer.vs,
                               layer.hotk, layer.hotv, current, self.maximum, self.sums, self.num,
                               length, layer.capacity, count, num_warps=4)
        out = torch.empty_like(q)
        _merge[(HEADS, GROUP, 4)](self.maximum, self.sums, self.num, out, count,
                                  triton.next_power_of_2(count), num_warps=4)
        layer.pages = self.route(layer, length, pages, count, exact=False)
        layer.length, layer.page_count = length, pages
        return out, current


class HybridCache(hf.Qwen3_5DynamicCache):
    def __init__(self, config, capacity, workspace):
        super().__init__(config)
        self.routed = {i: LayerCache(capacity) for i in self.transformer_layers}
        self.workspace = workspace
        self.selected_fractions = []

    def get_seq_length(self, layer_idx=0):
        first = self.transformer_layers[0]
        return self.routed.get(layer_idx, self.routed[first]).length


def install_sparse(model):
    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, cache_position=None, **kwargs):
        if not isinstance(past_key_values, HybridCache):
            raise TypeError("Sparse attention requires the Qwen hybrid cache")
        b, n, _ = hidden_states.shape
        if b != 1 or attention_mask is not None:
            raise ValueError("Sparse Qwen evaluation requires a single unpadded request")
        shape = (b, n, -1, self.head_dim)
        q, gate = self.q_proj(hidden_states).view(b, n, -1, self.head_dim * 2).chunk(2, -1)
        q = self.q_norm(q.reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        q, k = hf.apply_rotary_pos_emb(q, k, *position_embeddings)
        layer = past_key_values.routed[self.layer_idx]
        if layer.length == 0:
            layer.prefill(k[0], v[0])
            out, _ = flash_attention_contiguous(self, q, k, v, attention_mask, self.scaling)
        else:
            if n != 1:
                raise ValueError("Sparse Qwen currently supports autoregressive decode")
            out, selected = past_key_values.workspace.decode(q, k, v, layer, cache_position)
            if self.layer_idx == past_key_values.transformer_layers[0]:
                past_key_values.selected_fractions.append(min(1., selected.size(1) * PAGE / layer.length))
            out = out.reshape(1, 1, -1, DIM).to(q.dtype)
        out = out.reshape(b, n, -1) * torch.sigmoid(gate.reshape(b, n, -1))
        return self.o_proj(out), None

    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.forward = MethodType(forward, layer.self_attn)
