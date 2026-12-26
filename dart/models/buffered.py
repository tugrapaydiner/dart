"""CPU replay with request-owned, fixed-capacity KV storage."""

from __future__ import annotations

import weakref

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

from dart.models.cpu_graph import CpuGraphTarget, _LayerCache
from dart.models.replay import ReplayCache
from dart.models.target import _DYNAMIC_CACHE_UPDATE, _DYNAMIC_LAYER_UPDATE


class _Append:
    def __init__(self, live):
        self.live = live

    def update(self, keys, values, layer_idx, *args, **kwargs):
        key = self.live[layer_idx, 0]
        value = self.live[layer_idx, 1]
        width = keys.size(-2)
        key[..., -width:, :].copy_(keys)
        value[..., -width:, :].copy_(values)
        return key, value


class _CpuCache(ReplayCache):
    def bind(self, state):
        self.tree = None
        self._valid_length = self.length
        self._state = weakref.ref(state)
        self._allocation = self._buffer.tensor.data_ptr()

    def publish(self, length):
        self._valid_length = self.length = length
        self.tree = None

    def checked(self, state, owner, shape):
        if self.owner is not owner or self._state() is not state:
            raise ValueError("cache belongs to another request or target")
        tensor = self._buffer.tensor
        if (type(tensor) is not torch.Tensor or tensor.shape != shape or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32 or not tensor.is_contiguous()
                or tensor.data_ptr() != self._allocation or type(self.length) is not int
                or self.length != self._valid_length or not 0 <= self.length <= shape[-2]):
            raise ValueError("invalid CPU cache storage")
        return tensor


class BufferedCpuGraphTarget(CpuGraphTarget):
    """Trace one CPU decoder and write into per-request KV buffers.

    Accepts fresh prefills, up to 1024 logical positions and blocks of at
    most 16 rows. Commit or discard a packed tree before appending again.
    """

    execution_backend = "buffered_cpu_graph"
    _prepared_limit = 1024

    def _prepare(self):
        self._owner = object()
        model = self.model.model
        cfg = self.model.config
        self._prepared_limit = len(self._positions)
        self.capacity = self._prepared_limit + 15  # Parallel branches can exceed logical depth.
        self._shape = torch.Size((self._depth, 2, 1, cfg.num_key_value_heads, self.capacity, cfg.head_dim))
        if self._shape.numel() * 4 > 256 * 1024**2:
            raise ValueError("CPU cache exceeds 256 MiB")

        def layers(hidden, cos, sin, mask, cache):
            for layer in model.layers:
                hidden = layer(hidden, attention_mask=mask, past_key_values=cache,
                               position_embeddings=(cos, sin), use_cache=True)
            return model.norm(hidden)

        def append(hidden, cos, sin, mask, live):
            return layers(hidden, cos, sin, mask, _Append(live))

        positions = self._positions[None, 2:4]
        hidden = model.embed_tokens(torch.zeros_like(positions))
        inputs = (hidden, *model.rotary_emb(hidden, positions), self._bias(positions, 4))
        live = hidden.new_zeros((*self._shape[:-2], 5, cfg.head_dim))[..., :4, :]
        before = tuple(t[..., :2, :].clone() for layer in live for t in layer)
        cache = _LayerCache(before)
        expected = layers(*inputs, cache)
        graph = torch.jit.trace(append, (*inputs, live), check_trace=False)
        for _ in range(2):
            live[..., 2:, :].fill_(float("nan"))
            actual = graph(*inputs, live)
            if not torch.equal(expected, actual) or any(
                not torch.equal(a, b) for a, b in zip((t for layer in live for t in layer), cache.updated, strict=True)
            ):
                raise RuntimeError("CPU append did not match eager layers")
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

    @torch.inference_mode()
    def prefill(self, prompt_ids, cache=None):
        if cache is not None:
            raise ValueError("buffered CPU prefill requires a fresh cache")
        with self._lock:
            state, scores = super().prefill(prompt_ids)
            state.cache = _CpuCache.from_dynamic(state.cache, self.capacity, self._owner)
            state.cache.bind(state)
            return state, scores

    def _storage(self, state):
        state._check_usable()
        if type(state.cache) is not _CpuCache:
            raise ValueError("expected a buffered CPU request")
        return state.cache.checked(state, self._owner, self._shape)

    def _replay_fallback(self, state, size, mask, *, last_logits_only=False):
        if last_logits_only:
            return "last_logits_only"
        if state is None or type(state.cache) is not _CpuCache:
            return "cache"
        if size > 16:
            return "width"
        if state.seq_len + size > self.capacity:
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
        if last_logits_only:
            return super()._forward(state, input_ids, last_logits_only=True)
        with self._lock:
            state._check_usable()
            if not input_ids.size(1):
                raise ValueError("token block must contain at least one token")
            self._check_context_length(state.seq_len + input_ids.size(1))
            return self._run_model(state, input_ids=input_ids)

    def _run_model(self, state, *, last_logits_only=False, **kwargs):
        if last_logits_only or state is None:
            return super()._run_model(state, last_logits_only=last_logits_only, **kwargs)
        with self._lock:
            self._check_ready()
            storage = self._storage(state)
            if state.cache.tree is not None:
                raise ValueError("commit or discard the previous tree first")
            ids = kwargs["input_ids"]
            mask = kwargs.get("attention_mask")
            size = ids.size(1)
            reason = self._replay_fallback(state, size, mask)
            if reason is not None:
                raise ValueError(f"unsupported buffered CPU block: {reason}")
            start = state.seq_len
            end = start + size
            try:
                positions = kwargs.get("position_ids")
                if positions is None:
                    positions = self._positions[None, start:end]
                    mask = self._bias(positions, end)
                model = self.model.model
                hidden = model.embed_tokens(ids)
                cos, sin = model.rotary_emb(hidden, positions)
                hidden = self._graph(hidden, cos, sin, mask, storage[..., :end, :])
                scores = self.model.lm_head(hidden)[0]
                if scores.shape != (size, self.model.config.vocab_size):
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
            tree = state.cache.tree
            if tree is not None and type(length) is int and length > tree[0]:
                raise ValueError("select a tree path before keeping draft rows")
            super().crop(state, length)
            state.cache.publish(length)

    def forward_tree(self, state, pending, tree_tokens, parent):
        with self._lock:
            self._storage(state)
            keep = state.seq_len + len(pending)
            if len(pending) + len(tree_tokens) > 16:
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
            if state.seq_len != keep_len + len(parents) or type(path) not in (list, tuple):
                raise ValueError("invalid tree tail")
            previous = -1
            for node in path:
                if type(node) is not int or not 0 <= node < len(parents) or parents[node] != previous:
                    raise ValueError("path must follow tree parents")
                previous = node
            end = keep_len + len(path)
            self._check_context_length(end)
            try:
                if previous != len(path) - 1:  # A contiguous path is already in place.
                    tail = storage[..., keep_len:state.seq_len, :]
                    offsets = torch.tensor(path, dtype=torch.long, device="cpu")
                    tail[..., :len(path), :].copy_(tail.index_select(-2, offsets))
                state.cache.publish(end)
            except BaseException:
                state._failed = True
                self.last_hidden_block = None
                raise
