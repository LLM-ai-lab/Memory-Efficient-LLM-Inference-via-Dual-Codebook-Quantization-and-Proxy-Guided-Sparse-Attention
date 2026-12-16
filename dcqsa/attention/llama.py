"""Use the same QKV projections in the dense and routed configurations."""

from types import MethodType

from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def bind_cache(model, cache, fast_model=None):
    writer = None
    if fast_model:
        from .kernels import rotary_writer

        writer = rotary_writer(fast_model)
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.forward = MethodType(_routed_forward(attention.forward, cache, writer), attention)


def _routed_forward(original, cache, writer):
    from .cache import SINK

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_value=None,
                cache_position=None, **kwargs):
        if past_key_value is not cache:
            return original(hidden_states, position_embeddings, attention_mask=attention_mask,
                            past_key_value=past_key_value, cache_position=cache_position, **kwargs)
        if attention_mask is not None:
            raise ValueError("DCQ-SA requires an unpadded batch with a common input length")
        if writer is not None and hidden_states.shape[:2] == (1, 1):
            state = cache.layers[self.layer_idx]
            projected = ((self._dcq_group.forward(hidden_states),) if cache.G == 1
                         else self._g_projection(hidden_states))
            query = writer.append(*projected, *position_embeddings, cache.qc, cache.qs, cache.qp,
                                  state.k, state.ks, state.v, state.vs, state.proxy, state.hot, state.length, SINK)
            if self.layer_idx == 0:
                cache._seen_tokens += 1
            out = cache.attend_appended(query, self.layer_idx)
            return self.o_proj(out.reshape_as(hidden_states)), None
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        projection = getattr(self, "_g_projection", None)
        if projection is None:
            projected = (self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states))
        else:
            projected = projection(hidden_states)
        q, k, v = (value.view(shape).transpose(1, 2) for value in projected)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        output = cache.attend(q, k, v, self.layer_idx).reshape(*hidden_states.shape[:-1], -1)
        return self.o_proj(output), None

    return forward


def bind_dense13(model):
    """Feed grouped QKV into the existing dense FlashAttention backend for one-row decode."""
    from transformers.models.llama.modeling_llama import ALL_ATTENTION_FUNCTIONS

    flash = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def wrap(original):
        def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_value=None,
                    cache_position=None, **kwargs):
            if hidden_states.shape[:2] != (1, 1):
                return original(hidden_states, position_embeddings, attention_mask=attention_mask,
                                past_key_value=past_key_value, cache_position=cache_position, **kwargs)
            shape = (*hidden_states.shape[:-1], -1, self.head_dim)
            q, k, v = (x.view(shape).transpose(1, 2) for x in self._g_projection(hidden_states))
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past_key_value is not None:
                k, v = past_key_value.update(k, v, self.layer_idx, dict(sin=sin, cos=cos, cache_position=cache_position))
            out, weights = flash(self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling, **kwargs)
            return self.o_proj(out.reshape_as(hidden_states).contiguous()), weights
        return forward

    for block in model.model.layers:
        attn = block.self_attn
        attn.forward = MethodType(wrap(attn.forward), attn)
