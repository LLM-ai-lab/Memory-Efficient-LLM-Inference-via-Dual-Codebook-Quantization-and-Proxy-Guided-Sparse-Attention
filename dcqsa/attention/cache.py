"""KV cache storage and page-table updates for Llama attention."""
import torch
from dataclasses import dataclass
import math
from flash_attn import flash_attn_func
from transformers.cache_utils import Cache
from .kernels import attention, prefill, quest

PAGE = 16
SINK = 4
RECENT = 60

@dataclass(frozen=True)
class Route:
    method: str
    alpha: float = 2 / 3
    lag: int = 1

    def budget(self, length):
        pages = (length + PAGE - 1) // PAGE
        return min(pages, math.ceil(pages ** self.alpha))

ROUTES = {
    "w4_int8_dense": Route("dense"),
    "dcq_sa": Route("v24"),
    "dcq_current": Route("v24", lag=0),
    "dcq_half": Route("v24", alpha=0.5),
    "dcq_three_quarters": Route("v24", alpha=0.75),
    "quest_current": Route("quest", lag=0),
    "quest_half": Route("quest", alpha=0.5, lag=0),
    "quest_three_quarters": Route("quest", alpha=0.75, lag=0),
    "dcq_current_half": Route("v24", alpha=0.5, lag=0),
    "dcq_current_three_quarters": Route("v24", alpha=0.75, lag=0),
}

def buf(*shape, dtype=torch.float16):
    return torch.empty(shape, device="cuda", dtype=dtype)

class State:
    def __init__(self, heads, capacity, route, budget):
        h, n = heads, capacity
        self.k = buf(h, n, 128, dtype=torch.int8)
        self.v = torch.empty_like(self.k)
        self.ks, self.vs = buf(h, n), buf(h, n)
        self.hot = buf(2, h, SINK + RECENT, 128)
        self.proxy = buf(h, n, 64, dtype=torch.uint8) if route == "v24" else buf(h, 0, 64, dtype=torch.uint8)
        self.tables = [buf(h * budget, dtype=torch.int32) for _ in range(2 if route == "v24" else 1)] if budget else []
        self.lower = buf(h, n // PAGE, 128) if route == "quest" else None
        self.upper = torch.empty_like(self.lower) if self.lower is not None else None
        self.reset()

    def reset(self):
        self.length, self.active, self.shape = 0, 0, None

    def page_view(self, index, h, selected):
        return self.tables[index][:h * selected].view(h, selected)

class ReviewCache(Cache):
    def __init__(self, config, capacity, route, batch_size=1):
        super().__init__()
        self.route = route
        self.batch_size = batch_size
        self.kv_heads = config.num_key_value_heads
        self.H = batch_size * self.kv_heads
        self.G = config.num_attention_heads // self.kv_heads
        assert self.G in (1, 4)
        self.capacity = math.ceil(capacity / PAGE) * PAGE
        self.layers = [State(self.H, self.capacity, route.method,
                             0 if route.method == "dense" else route.budget(self.capacity))
                       for _ in range(config.num_hidden_layers)]
        self.ext, self.enc = attention(), prefill()
        self.quest = quest() if route.method == "quest" else None
        h = self.H
        self.qc, self.qs = buf(h, 4, 128, dtype=torch.int8), buf(h, 4)
        self.qp = buf(h, 4, 64, dtype=torch.uint8) if route.method == "v24" else buf(h, 0, 64, dtype=torch.uint8)
        self.joint = buf(h, self.capacity // PAGE if route.method != "dense" else 0, dtype=torch.float32)
        self.counter = torch.zeros(h, device="cuda", dtype=torch.int32)
        support = self.capacity // PAGE if route.method == "dense" else route.budget(self.capacity)
        tiles = math.ceil(support / 2)
        self.pm = buf(h, tiles, 4, dtype=torch.float32)
        self.pd = torch.empty_like(self.pm)
        self.pn = buf(h, tiles, 4, 128, dtype=torch.float32)
        self.trace, self.empty = buf(0, dtype=torch.int64), buf(h, 0, dtype=torch.int32)
        self.reset()

    def get_seq_length(self, layer_idx=0):
        return self.layers[layer_idx].length

    def get_max_cache_shape(self):
        return None

    def get_usable_length(self, new_seq_length, layer_idx=0):
        return self.get_seq_length(layer_idx)

    def reset(self):
        for state in self.layers:
            state.reset()
        self.counter.zero_()
        self._seen_tokens = 0
        self.stats = []

    def call(self, state, q, current, target, length, mode):
        return self.ext.attend_route(
            q, self.qc, self.qs, state.k, state.ks, state.v, state.vs,
            self.counter, state.hot, current, self.pm, self.pd, self.pn,
            state.proxy, state.ks, self.joint, target, length, PAGE, SINK, 32, 1, mode,
            self.trace, self.qp,
        )

    def attend(self, q, k, v, layer_idx):
        assert q.shape[0] == k.shape[0] == v.shape[0] == self.batch_size
        state = self.layers[layer_idx]
        n = k.shape[2]
        # CUDA indexes each KV head independently. Flatten only the request
        # and head axes so keys, hot slots, and page tables stay request-local.
        keys = k.reshape(self.H, n, 128).contiguous()
        values = v.reshape(self.H, n, 128).contiguous()
        if layer_idx == 0:
            self._seen_tokens += n
        if n > 1:
            assert state.length == 0
            self.enc.run(keys, values, state.k, state.ks, state.v, state.vs, state.proxy, state.hot, SINK, 128)
            if self.quest:
                self.quest.update(keys, state.lower, state.upper, 0)
            state.length = n
            shape = (self.batch_size, self.kv_heads, n, 128)
            return flash_attn_func(q.transpose(1, 2), keys.view(shape).transpose(1, 2),
                                   values.view(shape).transpose(1, 2), causal=True)

        length = state.length + 1
        qg = q[:, :, 0].reshape(self.H, self.G, 128)
        if self.G == 1:
            qg = qg.expand(-1, 4, -1)
        qg = qg.contiguous()
        self.ext.run(qg, keys, values, self.qc, self.qs, state.k, state.ks, state.v,
                     state.vs, state.hot, state.proxy, self.qp, length - 1, SINK)
        if self.quest:
            self.quest.update(keys, state.lower, state.upper, length - 1)
        return self.attend_appended(qg, layer_idx)

    def attend_appended(self, qg, layer_idx):
        """Score pages and compute attention after the current KV and query have been encoded."""
        state = self.layers[layer_idx]
        length = state.length + 1
        method = self.route.method
        refresh = False
        if method == "dense":
            current = None
            selected = math.ceil(length / PAGE)
            out = self.call(state, qg, self.empty, self.empty, length, -512)
        else:
            selected = self.route.budget(length)
            shape = (math.ceil(length / PAGE), selected)
            refresh = state.shape != shape
            current = state.page_view(state.active, self.H, selected)
            if method == "quest":
                self.quest.select(qg, state.lower, state.upper, self.joint, current, length)
                out = self.call(state, qg, current, current, length, -256)
            elif self.route.lag == 0:
                if refresh:
                    self.ext.initial_route(self.qc, self.qs, state.k, state.ks, self.joint, current,
                                           self.counter, length, selected, RECENT)
                else:
                    self.call(state, qg, current, current, length, -128)
                out = self.call(state, qg, current, current, length, -256)
            else:
                if refresh:
                    self.ext.initial_route(self.qc, self.qs, state.k, state.ks, self.joint, current,
                                           self.counter, length, selected, RECENT)
                following = state.page_view(1 - state.active, self.H, selected)
                out = self.call(state, qg, current, following, length, 128)
                state.active = 1 - state.active
            state.shape = shape
        state.length = length
        if layer_idx == 0:
            self.stats.append(dict(length=length, selected=selected, page_capacity_fraction=min(selected * PAGE / length, 1),
                                   refresh=refresh, lag=int(method == "v24" and self.route.lag and not refresh)))
        return out[:, :self.G].contiguous().view(self.batch_size, 1, self.kv_heads * self.G, 128)

    def allocation(self):
        def total(items):
            return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                        for t in items if t is not None and t.numel()}.values())
        return {
            "codes": total([t for l in self.layers for t in (l.k, l.v)]),
            "scales": total([t for l in self.layers for t in (l.ks, l.vs)]),
            "proxy_or_bounds": total([t for l in self.layers for t in (l.proxy, l.lower, l.upper)]),
            "fp16_protected": total([l.hot for l in self.layers]),
            "page_tables": total([t for l in self.layers for t in l.tables]),
            "shared_workspace": total((self.qc, self.qs, self.qp, self.joint, self.counter, self.pm, self.pd, self.pn)),
        }

    def logical(self):
        l = self.get_seq_length()
        layers, h = len(self.layers), self.H
        selected = self.route.budget(l) if l else 0
        return {
            "codes": layers*h*l*256,
            "scales": layers*h*l*4,
            "proxy_or_bounds": layers*h*(l*64 if self.route.method == "v24" else math.ceil(l/PAGE)*512 if self.quest else 0),
            "fp16_protected": layers*h*(SINK+RECENT)*512,
            "page_tables": layers*h*selected*4*(2 if self.route.method == "v24" else 1) if self.route.method != "dense" else 0,
        }
