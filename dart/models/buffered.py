"""CPU replay with request-owned, fixed-capacity KV storage."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.llama.modeling_llama import (
    LlamaRotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)

from dart.models.cpu_graph import CpuGraphTarget, _LayerCache
from dart.models.replay import ReplayCache
from dart.models.target import (
    _DYNAMIC_CACHE_UPDATE,
    _DYNAMIC_LAYER_UPDATE,
    TargetModel,
    TargetState,
)

_BLOCK_ROWS = 16
_PREFILL_ROWS = 192
_MIN_EDGE = 32
_ROTARY_FORWARD = LlamaRotaryEmbedding.forward


def _single_thread_fp32():
    return torch.get_num_threads() == 1 and torch.get_float32_matmul_precision() == "highest"


def _paired_heads(query, keys, values, mask, scale):
    direct = SimpleNamespace(num_key_value_groups=1, training=False)
    even, _ = eager_attention_forward(direct, query[:, ::2], keys, values, mask, scaling=scale)
    odd, _ = eager_attention_forward(direct, query[:, 1::2], keys, values, mask, scaling=scale)
    return torch.stack((even, odd), dim=3)  # Restore head order without expanding KV.


def _prepare_causal_blocks(live, mask, scale):
    keys, values = live[0], live[1]
    query = keys.new_zeros((1, 2 * keys.size(1), mask.size(-2), keys.size(-1)))

    def pair(q, k, v, bias):
        return _paired_heads(q, k, v, bias, scale)

    attend = torch.jit.trace(pair, (query, keys, values, mask), check_trace=False)

    @torch.jit.script
    def blocks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
               width: int = _PREFILL_ROWS, edge: int = _MIN_EDGE):
        n = q.size(2)
        if n < 2 * width:
            return attend(q, k, v, bias)
        prefix = k.size(2) - n
        end = width - prefix % width  # Align the cuts with the cached keys.
        if end < edge:
            end += width
        pieces = []
        start = 0
        while end + edge <= n:
            limit = prefix + end
            mask = bias[:, :, start - end:, -limit:]  # Same triangle at every cut.
            pieces.append(attend(q[:, :, start:end], k[:, :, :limit], v[:, :, :limit], mask))
            start = end
            end += width
        pieces.append(attend(q[:, :, start:], k, v, bias[:, :, start - n:]))
        return torch.cat(pieces, dim=1)

    return blocks


def _attention(attn, hidden, cos, sin, mask, live, share_kv_heads, query_mask=None, blocks=None):
    width = hidden.size(1)
    rows = width if query_mask is None else query_mask.size(-2)
    x = hidden if query_mask is None else hidden[:, -rows:]
    query = attn.q_proj(x).view(1, rows, -1, attn.head_dim).transpose(1, 2)
    key = attn.k_proj(hidden).view(1, width, -1, attn.head_dim).transpose(1, 2)
    keys, values = live[0], live[1]
    projection = attn.v_proj
    dest = values[..., -width:, :].transpose(1, 2).view(width, projection.out_features)
    if projection.bias is None:
        torch.mm(hidden[0], projection.weight.t(), out=dest)
    else:
        torch.addmm(projection.bias, hidden[0], projection.weight.t(), out=dest)
    torch.add(key * cos, rotate_half(key) * sin, out=keys[..., -width:, :])
    if query_mask is not None:  # Keep all keys and values for later tokens.
        cos, sin, mask = cos[..., -rows:, :], sin[..., -rows:, :], query_mask
    query = query * cos + rotate_half(query) * sin
    if blocks is not None:
        output = blocks(query, keys, values, mask)
    elif share_kv_heads and attn.num_key_value_groups == 2:
        output = _paired_heads(query, keys, values, mask, attn.scaling)
    else:
        output, _ = eager_attention_forward(attn, query, keys, values, mask, scaling=attn.scaling)
    return attn.o_proj(output.reshape(1, rows, -1))


def _move_tail(tail, path, aligned):
    width = len(path) - aligned
    first = path[aligned]
    if first >= len(path) and path[-1] - first + 1 == width:
        tail.narrow(-2, aligned, width).copy_(tail.narrow(-2, first, width))
        return

    runs = []
    start = aligned
    while start < len(path):
        if len(runs) == 2:  # Gather before writing if we need more than two copies.
            offsets = torch.tensor(path[aligned:], dtype=torch.long, device="cpu")
            tail.narrow(-2, aligned, width).copy_(tail.index_select(-2, offsets))
            return
        limit = min(path[start], len(path))  # Stop the write before its first source row.
        stop, step = start + 1, 1
        if stop < limit:
            step = path[stop] - path[start]
            stop += 1
            while stop < limit and path[stop] - path[stop - 1] == step:
                stop += 1
        runs.append((start, stop, step))
        start = stop
    for start, stop, step in runs:
        rows = tail[..., path[start]:path[stop - 1] + 1:step, :]
        tail.narrow(-2, start, stop - start).copy_(rows)


class _CpuCache(ReplayCache):
    def __reduce__(self):
        raise TypeError("buffered CPU caches cannot be copied or serialized")

    def bind(self, state, limit=None, *, pinned=0):
        self.tree = None
        self._pinned = pinned
        self._valid_length = self.length
        self._state = weakref.ref(state)
        self._allocation = self._buffer.tensor.data_ptr()
        self._capacity = self._buffer.tensor.size(-2)
        self._limit = self._capacity if limit is None else limit
        self._buffer.exposed = False

    @ReplayCache.storage.getter
    @torch.inference_mode()
    def storage(self):
        if not self._buffer.exposed:
            self._buffer.tensor[..., self._valid_length:, :].zero_()  # Hide unused memory on first access.
        return super().storage

    def publish(self, length):
        self._valid_length = self.length = length
        self.tree = None

    def checked(self, state, owner, shape):
        if self.owner is not owner or self._state() is not state:
            raise ValueError("cache belongs to another request or target")
        tensor = self._buffer.tensor
        if (type(tensor) is not torch.Tensor or not 0 < self._limit <= self._capacity <= shape[-2]
                or tensor.shape != (*shape[:-2], self._capacity, shape[-1]) or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32 or not tensor.transpose(-3, -2).is_contiguous()
                or tensor.data_ptr() != self._allocation or type(self.length) is not int
                or self.length != self._valid_length or not 0 <= self.length <= self._capacity):
            raise ValueError("invalid CPU cache storage")
        return tensor


class BufferedCpuGraphTarget(CpuGraphTarget):
    """Trace one CPU decoder and write into per-request KV buffers.

    Accepts fresh prefills, up to 1024 logical positions and blocks of at
    most 16 rows. Commit or discard a packed tree before appending again.
    The cache belongs to one request and cannot be copied or serialized.
    One-thread FP32 uses a position table for 16- and 64-wide heads.
    Set cache_rope=False to recompute the default rotations each call.
    With two queries per KV head, share_kv_heads=False restores KV expansion.
    Set cache_mask=False to rebuild linear and sibling masks on each call.
    Set compact_prefill=True to run only the last prompt query in the
    final layer when hidden states are not requested.
    Set causal_blocks=True with paired query heads to skip future keys
    when processing 384 or more new prompt tokens, including cached suffixes.
    """

    execution_backend = "buffered_cpu_graph"
    max_block_tokens = _BLOCK_ROWS
    max_tree_nodes = _BLOCK_ROWS - 1  # One row holds the pending token.
    _prepared_limit = 1024

    def __init__(self, target: TargetModel, *, cache_rope: bool = True, share_kv_heads: bool = True,
                 cache_mask: bool = True, compact_prefill: bool = False, causal_blocks: bool = False):
        if type(cache_rope) is not bool:
            raise ValueError("cache_rope must be a boolean")
        if type(share_kv_heads) is not bool:
            raise ValueError("share_kv_heads must be a boolean")
        if type(cache_mask) is not bool:
            raise ValueError("cache_mask must be a boolean")
        if type(compact_prefill) is not bool:
            raise ValueError("compact_prefill must be a boolean")
        if type(causal_blocks) is not bool:
            raise ValueError("causal_blocks must be a boolean")
        self._causal_blocks = causal_blocks
        self._compact_prefill = compact_prefill
        self._share_kv_heads = share_kv_heads
        self._cache_rope = cache_rope
        self._cache_mask = cache_mask
        self._causal = None
        self._fan = None
        self._rope = None
        super().__init__(target)

    def close(self):
        with self._lock:
            self._rope = None
            self._causal = None
            self._fan = None
            super().close()

    def _allocate(self, capacity):
        layers, _, _, heads, _, dim = self._shape
        storage = torch.empty((layers, 2, 1, capacity, heads, dim), device="cpu", dtype=torch.float32)
        return storage.transpose(-3, -2)  # Each token's value projection writes one contiguous row.

    def _prepare(self):
        self._owner = object()
        model = self.model.model
        cfg = self.model.config
        self._prepared_limit = len(self._positions)
        self.capacity = self._prepared_limit + self.max_tree_nodes  # Branches can exceed logical depth.
        self._shape = torch.Size((self._depth, 2, 1, cfg.num_key_value_heads, self.capacity, cfg.head_dim))
        if self._shape.numel() * 4 > 256 * 1024**2:
            raise ValueError("CPU cache exceeds 256 MiB")
        if self._cache_mask:
            self._causal = self._bias(self._positions[None, -_BLOCK_ROWS:], self._prepared_limit)
        share = self._share_kv_heads and cfg.num_key_value_heads > 1  # A single head already broadcasts.
        last = len(model.layers) - 1

        def append(hidden, cos, sin, mask, live, final_mask=None):
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            for index, layer in enumerate(model.layers):
                x = layer.input_layernorm(hidden)
                selected = final_mask if index == last else None
                update = _attention(layer.self_attn, x, cos, sin, mask, live[index], share, selected, blocks)
                if selected is not None:
                    hidden = hidden[:, -selected.size(-2):]
                hidden = hidden + update
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            return model.norm(hidden)

        positions = self._positions[None, 2:4]
        hidden = model.embed_tokens(positions % cfg.vocab_size)
        inputs = (hidden, *model.rotary_emb(hidden, positions), self._bias(positions, 4))
        live = self._allocate(5).zero_()[..., :4, :]
        blocks = None
        if self._causal_blocks:
            scale = model.layers[0].self_attn.scaling
            if not share or any(layer.self_attn.num_key_value_groups != 2 or layer.self_attn.scaling != scale
                                for layer in model.layers):
                raise ValueError("causal_blocks requires shared query pairs with the same scale")
            blocks = _prepare_causal_blocks(live[0], inputs[-1], scale)
        before = tuple(t[..., :2, :].clone() for layer in live for t in layer)
        cache = _LayerCache(before)
        expected, cos, sin, mask = inputs
        rotary = model.rotary_emb
        if (self._cache_rope and _single_thread_fp32() and type(rotary) is LlamaRotaryEmbedding
                and type(rotary).forward is _ROTARY_FORWARD and rotary.rope_type == "default"
                and type(rotary.attention_scaling) in (float, int) and cfg.head_dim in (16, 64)):
            c, s = rotary(hidden, self._positions[None])
            if torch.equal(c[:, 2:4], cos) and torch.equal(s[:, 2:4], sin):
                self._rope = (c, s, rotary.inv_freq.clone(), self._positions.clone())
        for layer in model.layers:
            expected = layer(expected, attention_mask=mask, past_key_values=cache,
                             position_embeddings=(cos, sin), use_cache=True)
        expected = model.norm(expected)
        extra = (mask.clone(),) if self._compact_prefill else ()
        graph = torch.jit.trace(append, (*inputs, live, *extra), check_trace=False)

        def cache_matches():
            rows = (t for layer in live for t in layer)
            return all(torch.equal(a, b) for a, b in zip(rows, cache.updated, strict=True))

        for _ in range(2):
            live[..., 2:, :].fill_(float("nan"))
            actual = graph(*inputs, live, *extra)
            if not torch.equal(expected, actual) or not cache_matches():
                raise RuntimeError("CPU append did not match eager layers")
        if self._compact_prefill:
            live[..., 2:, :].fill_(float("nan"))
            actual = graph(*inputs, live, mask[..., -1:, :])
            if (actual.shape != expected[:, -1:].shape or not cache_matches()
                    or not torch.allclose(actual, expected[:, -1:], atol=1e-5, rtol=1e-4)):
                raise RuntimeError("CPU prefill did not match eager layers")
        return graph

    @property
    def context_limit(self):
        return min(self._prepared_limit, super().context_limit)

    def _check_context_length(self, length):
        limit = self.context_limit
        if length > limit:
            raise ValueError(f"sequence length {length} exceeds buffered context limit {limit}")

    def _check_ready(self):
        super()._check_ready()
        if DynamicCache.update is not _DYNAMIC_CACHE_UPDATE or DynamicLayer.update is not _DYNAMIC_LAYER_UPDATE:
            raise ValueError("CPU append requires native cache updates")

    def _linear_mask(self, positions, end):
        if self._causal is None:
            return self._bias(positions, end)
        width = positions.size(1)
        if width <= _BLOCK_ROWS:
            return self._causal[..., -width:, -end:]  # The last query sees every live key.
        mask = torch.full((1, 1, width, end), torch.finfo(torch.float32).min,
                          dtype=torch.float32, device=positions.device)
        return mask.triu_(end - width + 1)  # Block only future keys.

    def _tree_mask(self, parents, prefix_len):
        width = len(parents)
        if not self._cache_mask or width < 3 or any(parents[1:]):
            return super()._tree_mask(parents, prefix_len)
        base = self._prepared_limit - 2  # The pending token and all siblings use two positions.
        if self._fan is None:
            self._fan = super()._tree_mask([-1] + [0] * (_BLOCK_ROWS - 1), base)
        return self._fan[:width, base - prefix_len:base + width]

    def _rotations(self, hidden, positions, start):
        rotary = self.model.model.rotary_emb
        if self._rope is None or not _single_thread_fp32():
            return rotary(hidden, positions)
        cos, sin, frequencies, offsets = self._rope
        if not torch.equal(rotary.inv_freq, frequencies) or not torch.equal(self._positions, offsets):
            raise ValueError("rotary inputs changed. Prepare a new CPU graph")
        if start is None:  # Packed siblings can share a position.
            return cos.index_select(1, positions[0]), sin.index_select(1, positions[0])
        end = start + hidden.size(1)
        return cos[:, start:end], sin[:, start:end]

    def _cache_bounds(self, prompt_len, max_new_tokens, max_tree_nodes):
        if max_new_tokens is None:
            return self._prepared_limit, self.capacity
        limit = prompt_len + max(0, max_new_tokens - 1)  # The final output stays pending.
        extra = max(0, min(self.max_tree_nodes, max_tree_nodes) - 1) if max_new_tokens >= 3 else 0
        return limit, limit + extra  # One node already fits on the accepted path.

    @torch.inference_mode()
    def prefill(self, prompt_ids, cache=None, *, max_new_tokens=None, max_tree_nodes=0):
        """Reserve the full cache for open-ended calls, or size it once for a known output budget."""
        if cache is not None:
            raise ValueError("buffered CPU prefill requires a fresh cache")
        with self._lock:
            ids = self._ids(prompt_ids)
            self.validate_generation(ids.size(1), 0 if max_new_tokens is None else max_new_tokens)
            if type(max_tree_nodes) is not int or max_tree_nodes < 0:
                raise ValueError("max_tree_nodes must be a nonnegative integer")
            limit, capacity = self._cache_bounds(ids.size(1), max_new_tokens, max_tree_nodes)
            state = TargetState(_CpuCache(self._allocate(capacity), 0, self._owner))
            state.cache.bind(state, limit)
            scores = self._run_model(state, input_ids=ids, last_logits_only=True)
            return state, scores[-1]

    _sized_prefill = prefill  # Custom prefill methods keep their own calling convention.

    def _storage(self, state):
        state._check_usable()
        if type(state.cache) is not _CpuCache:
            raise ValueError("expected a buffered CPU request")
        return state.cache.checked(state, self._owner, self._shape)

    def _replay_fallback(self, state, size, mask, *, last_logits_only=False):
        if state is None or type(state.cache) is not _CpuCache:
            return "cache"
        if size > _BLOCK_ROWS and not last_logits_only:
            return "width"
        if state.seq_len + size > state.cache._capacity:
            return "context"
        if mask is not None and mask.ndim != 4:
            return "mask"
        return None

    @torch.inference_mode()
    def all_logits(self, tokens):
        ids = self._ids(tokens)
        self.validate_generation(ids.size(1), 0)
        return super()._run_model(None, input_ids=ids)

    def _forward(self, state, input_ids, *, last_logits_only=False):
        with self._lock:
            state._check_usable()
            if not input_ids.size(1):
                raise ValueError("token block must contain at least one token")
            self._check_context_length(state.seq_len + input_ids.size(1))
            return self._run_model(state, input_ids=input_ids, last_logits_only=last_logits_only)

    def _run_model(self, state, *, last_logits_only=False, **kwargs):
        if state is None:
            return super()._run_model(state, last_logits_only=last_logits_only, **kwargs)
        with self._lock:
            self._check_ready()
            storage = self._storage(state)
            if state.cache.tree is not None:
                raise ValueError("commit or discard the previous tree first")
            ids = kwargs["input_ids"]
            mask = kwargs.get("attention_mask")
            size = ids.size(1)
            reason = self._replay_fallback(state, size, mask, last_logits_only=last_logits_only)
            if reason is not None:
                raise ValueError(f"unsupported buffered CPU block: {reason}")
            start = state.seq_len
            end = start + size
            positions = kwargs.get("position_ids")
            if self._causal_blocks and size > _BLOCK_ROWS and positions is not None:
                raise ValueError("causal_blocks requires linear prefill")
            if end > state.cache._limit and (positions is None or positions.max().item() >= state.cache._limit):
                raise ValueError("block exceeds the request context limit")
            try:
                linear = positions is None
                if linear:
                    positions = self._positions[None, start:end]
                    queries = positions
                    if self._causal_blocks and size >= 2 * _PREFILL_ROWS and not self.record_hidden:
                        band = _PREFILL_ROWS + _MIN_EDGE - 1  # Largest block after folding a short edge.
                        queries = positions[:, -band:]
                    mask = self._linear_mask(queries, end)
                model = self.model.model
                hidden = model.embed_tokens(ids)
                cos, sin = self._rotations(hidden, positions, start if linear else None)
                extra = ()
                if self._compact_prefill:
                    extra = (mask[..., -1:, :] if last_logits_only and not self.record_hidden else mask,)
                hidden = self._graph(hidden, cos, sin, mask, storage[..., :end, :], *extra)
                rows = hidden[:, -1:] if last_logits_only else hidden
                scores = self.model.lm_head(rows)[0]
                if scores.shape != (1 if last_logits_only else size, self.model.config.vocab_size):
                    raise RuntimeError("unexpected CPU score shape")
                if self.record_hidden:
                    self.last_hidden_block = hidden[0].detach()
                state.cache.publish(end)
                return scores
            except BaseException:
                state._failed = True
                self.last_hidden_block = None
                raise

    def crop(self, state, length):
        with self._lock:
            self._check_ready()
            self._storage(state)
            if type(length) is int and 0 <= length < state.cache._pinned:
                raise ValueError("cannot crop the pinned prefix")
            tree = state.cache.tree
            if tree is not None and type(length) is int and length > tree[0]:
                raise ValueError("select a tree path before keeping draft rows")
            super().crop(state, length)
            state.cache.publish(length)

    def forward_tree(self, state, pending, tree_tokens, parent):
        with self._lock:
            self._storage(state)
            keep = state.seq_len + len(pending)
            if len(pending) + len(tree_tokens) > _BLOCK_ROWS:
                raise ValueError("unsupported buffered CPU block: width")
            parents = tuple(parent)
            scores = super().forward_tree(state, pending, tree_tokens, parents)
            state.cache.tree = (keep, parents)
            return scores

    @torch.inference_mode()
    def gather_tree_tail(self, state, keep_len, path):
        with self._lock:
            self._check_ready()
            storage = self._storage(state)
            tree = state.cache.tree
            if tree is None or type(keep_len) is not int or keep_len != tree[0]:
                raise ValueError("expected the pending prefix of the current tree")
            parents = tree[1]
            if (state.seq_len != keep_len + len(parents) or type(path) not in (list, tuple)
                    or len(path) > len(parents)):
                raise ValueError("invalid tree tail")
            path = tuple(path)
            previous, aligned = -1, 0
            for node in path:
                if type(node) is not int or not 0 <= node < len(parents) or parents[node] != previous:
                    raise ValueError("path must follow tree parents")
                if node == aligned:  # Parents always come before their children.
                    aligned += 1
                previous = node
            end = keep_len + len(path)
            self._check_context_length(end)
            try:
                if aligned < len(path):
                    tail = storage[..., keep_len:state.seq_len, :]
                    _move_tail(tail, path, aligned)
                state.cache.publish(end)
            except BaseException:
                state._failed = True
                self.last_hidden_block = None
                raise
