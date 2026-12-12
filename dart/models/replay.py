"""Bounded CUDA replay for batch-one Llama verification blocks."""

from __future__ import annotations

import threading
import time
import weakref
from contextlib import ExitStack
from importlib.metadata import version
from itertools import pairwise, product

import torch
from packaging.version import Version
from transformers import LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from dart.models.target import (
    TargetModel,
    TargetState,
    _greedy_rollout,
    _use_indexed_max,
)

_LAYER_SETTINGS = frozenset({"variance_epsilon", "normalized_shape", "scaling", "attention_scaling",
                             "attention_dropout", "head_dim", "num_key_value_groups", "rope_type"})


def _prediction_indices(logits):
    if _use_indexed_max(logits):
        return torch.max(logits, dim=-1).indices
    return logits.argmax(dim=-1)


def _setting_value(value):
    if type(value) in (bool, int, float, str, type(None)):
        return type(value), value
    if type(value) in (tuple, list) and all(type(item) is int for item in value):
        return type(value), tuple(value)
    return type(value), id(value)  # Do not compare tensor settings on the device.


def _same_setting(value, saved):
    kind, expected = saved
    if type(value) is not kind:
        return False
    if kind in (bool, int, float, str, type(None)):
        return value == expected
    if kind in (tuple, list):
        return all(type(item) is int for item in value) and tuple(value) == expected
    return id(value) == expected


class _CacheStorage:
    def __init__(self, tensor):
        self.tensor = tensor
        self.exposed = True


def _check_kv_storage(tensor, packed_shape, workspace):
    if (packed_shape != workspace.shape or tensor.dtype != workspace.dtype
            or tensor.device != workspace.device or tensor.layout != workspace.layout):
        raise ValueError("cache storage does not match the prepared replay workspace")


def _overlapping_entries(shape, strides):
    axes = sorted((stride, size) for size, stride in zip(shape, strides) if size > 1)
    span = count = 1
    uncertain = 0
    for i, (stride, size) in enumerate(axes):
        if stride < span:
            uncertain = i + 1
        span += stride * (size - 1)
        count *= size
        if count > span:
            return True  # More entries than distinct storage positions.
    if not uncertain:
        return False

    axes = axes[:uncertain]  # Later axes separate entire copies of this layout.
    stride, size = max(axes, key=lambda axis: axis[1])
    axes.remove((stride, size))
    offsets = (sum(indices) for indices in product(*(range(0, s * n, s) for s, n in axes)))
    # Starts with the same remainder pass through the same storage positions.
    starts = sorted(offsets, key=lambda offset: (offset % stride, offset))
    return any((b - a) % stride == 0 and b - a < size * stride for a, b in pairwise(starts))


class ReplayCache(DynamicCache):
    """A request-owned KV snapshot; only its valid prefix can be read.

    Reading storage keeps later calls on the copying path so mutable views work.
    """

    def __init__(self, storage: torch.Tensor, length: int, owner: object):
        super().__init__()
        self._buffer = _CacheStorage(storage)
        self.length = length
        self.owner = owner

    @property
    def storage(self):
        self._buffer.exposed = True  # A caller may keep and edit this view later.
        return self._buffer.tensor

    @storage.setter
    def storage(self, value):
        self._buffer = _CacheStorage(value)

    @classmethod
    def from_dynamic(cls, cache: DynamicCache, capacity: int, owner: object, *, workspace=None):
        if type(cache) is not DynamicCache or not cache.layers:
            raise ValueError("replay requires an initialized full DynamicCache")
        length = cache.get_seq_length()
        if type(capacity) is not int or not 0 < length <= capacity:
            raise ValueError("cache prefix exceeds replay capacity")
        keys = cache.layers[0].keys
        shape = keys.shape
        if keys.ndim != 4 or shape[0] != 1 or shape[-2] != length:
            raise ValueError("replay requires a batch-one cache")
        packed_shape = (len(cache.layers), 2, *shape[:2], capacity, shape[-1])
        if workspace is not None:
            _check_kv_storage(keys, packed_shape, workspace)
        for layer in cache.layers:
            for tensor in (layer.keys, layer.values):
                if (tensor.shape != shape or tensor.dtype != keys.dtype or tensor.device != keys.device
                        or tensor.layout != keys.layout):
                    raise ValueError(
                        "replay cache layers must have matching shapes, devices and dtypes, with the same layout"
                    )
        storage = keys.new_empty(packed_shape)
        for index, layer in enumerate(cache.layers):
            storage[index, 0, ..., :length, :].copy_(layer.keys)
            storage[index, 1, ..., :length, :].copy_(layer.values)
        result = cls(storage, length, owner)
        result._buffer.exposed = False
        return result

    @property
    def is_compileable(self):
        return False

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.length + query_length, 0

    def crop(self, tokens_to_remove):
        if isinstance(tokens_to_remove, torch.Tensor):
            if tokens_to_remove.ndim != 0 or tokens_to_remove.dtype not in (torch.int32, torch.int64):
                raise ValueError("replay crop requires an integer scalar")
            tokens_to_remove = tokens_to_remove.item()
        if type(tokens_to_remove) is not int or not -self.length <= tokens_to_remove <= 0:
            raise ValueError("replay crop requires a negative removal count within the cache")
        self.length += tokens_to_remove  # Rejected slots stay masked until overwritten.

    def update(self, *args, **kwargs):
        raise ValueError("update replay caches through CudaGraphTarget")


class _Workspace:
    def __init__(self, model, capacity):
        config = model.config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        shape = (config.num_hidden_layers, 2, 1, config.num_key_value_heads, capacity, head_dim)
        if torch.Size(shape).numel() * 4 > 256 * 1024**2:
            raise ValueError("replay KV workspace exceeds 256 MiB")
        parameter = next(model.parameters())
        self.storage = torch.zeros(shape, device=parameter.device, dtype=parameter.dtype)
        self._rows = self.storage
        self.positions = None
        self.columns = torch.arange(capacity, device=parameter.device)
        self.forward_model = model.forward

    def update(self, keys, values, layer_idx, *args, **kwargs):
        a, b = self._rows[layer_idx, 0], self._rows[layer_idx, 1]
        a.index_copy_(2, self.positions, keys)
        b.index_copy_(2, self.positions, values)
        return a, b


class _CaptureStreamPool:
    def __init__(self, device):
        self.device = device
        self.available = []
        self.active = set()
        self.lock = threading.Lock()

    def acquire(self):
        with self.lock:
            stream = self.available.pop() if self.available else torch.cuda.Stream(device=self.device)
            if stream.cuda_stream in self.active:
                raise RuntimeError("capture stream is already in use")
            self.active.add(stream.cuda_stream)
            return stream

    def release(self, stream):
        with self.lock:
            self.active.remove(stream.cuda_stream)
            if len(self.available) < 16:
                self.available.append(stream)


_capture_stream_pools = threading.local()


def _capture_pool(device):
    if not hasattr(_capture_stream_pools, "devices"):
        _capture_stream_pools.devices = {}
    device = torch.device(device)
    if device not in _capture_stream_pools.devices:
        _capture_stream_pools.devices[device] = _CaptureStreamPool(device)
    return _capture_stream_pools.devices[device]


def _causal_logits(forward, workspace, ids, positions, *, end=None):
    workspace.positions = positions
    columns, rows = workspace.columns, workspace.storage
    if end is not None and end < columns.numel():
        rows = rows[..., :end, :]
        columns = columns[:end]
    width = ids.shape[1]
    mask = rows.new_zeros((1, 1, width, columns.numel()))
    if end is None:
        mask.masked_fill_(columns[None, :] > positions[:, None], torch.finfo(mask.dtype).min)
    elif width > 1:
        mask[..., -width:].fill_(torch.finfo(mask.dtype).min).triu_(diagonal=1)  # The prefix is visible to every query.
    previous = getattr(workspace, "_rows", rows)
    if previous is not rows:
        workspace._rows = rows
    try:
        return forward(input_ids=ids, position_ids=positions[None], attention_mask=mask,
                       past_key_values=workspace, use_cache=True, output_hidden_states=False).logits
    finally:
        if previous is not rows:
            workspace._rows = previous


class _ReplayBlock:
    def __init__(self, model, workspace, length, capture, *, capture_predictions=False):
        self._closed = False
        self._capture_stream = self._capture_pool = None
        self._replay_stream = None
        self.graph = None
        self.forward_model = model.forward
        self.workspace = workspace
        device = workspace.storage.device
        self.ids = torch.zeros((1, length), dtype=torch.long, device=device)
        self.start = torch.zeros((), dtype=torch.long, device=device)
        self._host_start = None  # Graph capture keeps the full KV shape.
        self.columns = workspace.columns
        self.steps = self.columns[:length]
        self.output = None
        self.capture_predictions = capture and capture_predictions  # Static callers can select their own rows.
        self.predictions = None
        if capture:
            self._replay_stream = torch.cuda.current_stream(device)
            self._capture_pool = _capture_pool(device)
            self._capture_stream = self._capture_pool.acquire()
            try:
                stream = self._capture_stream
                stream.wait_stream(self._replay_stream)
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.forward()
                torch.cuda.current_stream(device).wait_stream(stream)
                torch.cuda.synchronize(device)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.device(device), torch.cuda.graph(self.graph, stream=stream):
                    self.output = self.forward()
                torch.cuda.synchronize(device)
            except BaseException:
                self.close()
                raise

    def _logits(self, ids, positions, consumed):
        end = None if self._host_start is None else self._host_start + consumed
        return _causal_logits(self.forward_model, self.workspace, ids, positions, end=end)

    def forward(self):
        logits = self._logits(self.ids, self.steps + self.start, self.ids.shape[1])
        if self.capture_predictions:
            self.predictions = logits.argmax(dim=-1)
        return logits

    def run(self):
        if self._closed:
            raise RuntimeError("replay block is closed")
        if self.graph is None:
            return self.forward()
        self.graph.replay()
        return self.output

    def close(self):
        self._closed = True
        if self._replay_stream is not None:
            self._replay_stream.synchronize()
        if self._capture_stream is not None:
            self._capture_stream.synchronize()
        if self.graph is not None:
            self.graph.reset()  # Destroy graph references before reusing its stream.
            self.graph = None
        if self._capture_stream is not None:
            self._capture_pool.release(self._capture_stream)
            self._capture_stream = self._capture_pool = None
        self._replay_stream = None
        self.output = self.predictions = self.workspace = self.forward_model = None
        self.ids = self.start = self.steps = self.columns = None

    def __del__(self):
        try:
            self.close()
        except BaseException:
            pass  # Failed cleanup must not recycle the stream.


class _GreedyBlock(_ReplayBlock):
    def __init__(self, model, workspace, count, capture):
        self.count = count
        super().__init__(model, workspace, 1, capture, capture_predictions=True)

    def forward(self):
        tokens, predictions = self.ids, []
        for step in range(self.count):
            positions = (self.start + step).reshape(1)
            logits = self._logits(tokens, positions, step + 1)
            tokens = logits.argmax(dim=-1)
            predictions.append(tokens)
        return torch.cat(predictions, dim=1)


def _replay_block_sizes(sizes, max_block_tokens):
    if type(max_block_tokens) is not int or not 1 <= max_block_tokens <= 16:
        raise ValueError("max_block_tokens must be an integer from 1 to 16")
    if sizes is None:
        return tuple(range(1, max_block_tokens + 1))
    if (not isinstance(sizes, (tuple, list)) or len(sizes) > max_block_tokens
            or any(type(n) is not int or not 1 <= n <= max_block_tokens for n in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError("replay_block_sizes must contain distinct integers from 1 to max_block_tokens")
    return tuple(sorted(sizes))


def _validate_greedy_chunks(sizes, capture_predictions):
    if (not isinstance(sizes, tuple) or any(type(n) is not int or not 2 <= n <= 8 for n in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError("greedy chunk sizes must be distinct integers from 2 to 8")
    if sizes and not capture_predictions:
        raise ValueError("greedy chunks require capture_predictions=True")


class _ReplayTarget(TargetModel):
    def _bind_model(self):
        self._model_signature = self._signature()
        self._layer_settings = self._settings_signature()
        self._model_tensors = tuple(tensor.detach() for tensor in (*self.model.parameters(), *self.model.buffers()))

    def _signature(self):
        pending, seen = [self.model], set()
        storage, layers, bindings = [], [], []
        while pending:
            module = pending.pop()
            module_id = id(module)
            if module is None or module_id in seen:
                layers.append(module_id)  # Shared and empty slots still count in traversal order.
                continue
            seen.add(module_id)
            children = module._modules
            pending.extend(children.values())
            for kind, registry in (("parameter", module._parameters), ("buffer", module._buffers)):
                for name, tensor in registry.items():
                    if tensor is not None:
                        bindings.append((module_id, kind, name))
                        storage.append((tensor.data_ptr(), tensor.device, tensor.dtype, tensor.shape, tensor.stride()))
            layers.append((module_id, module, type(module), module.training, tuple(children)))
        return tuple(storage), tuple(layers), tuple(bindings)

    def _settings_signature(self):
        return tuple((module.__dict__, name, _setting_value(module.__dict__[name]))
                     for module in self.model.modules() for name in sorted(module.__dict__.keys() & _LAYER_SETTINGS))

    def _check_model(self):
        signature = self._signature()
        if signature[0] != self._model_signature[0]:
            raise ValueError("model tensor storage changed; prepare a new replay target")
        if signature[1] != self._model_signature[1] or any(
            not _same_setting(attributes.get(name), saved) for attributes, name, saved in self._layer_settings
        ):
            raise ValueError("model layer settings changed; prepare a new replay target")
        if signature[2] != self._model_signature[2]:
            raise ValueError("model tensor bindings changed; prepare a new replay target")

    def _release_model(self):
        self._model_tensors = ()
        self._model_signature = ()
        self._layer_settings = ()


class CudaGraphTarget(_ReplayTarget):
    """Opt-in FP32 Llama replay for transformers >= 5.16.1.

    Graph construction includes warmup and capture; prepare with no other CUDA work
    running in the process. Calls use the preparation stream and serialize
    workspace access. Each state and returned logit tensor owns its data.
    ``replay=False`` runs the static-cache path on CPU or CUDA without graph capture.
    ``replay_block_sizes`` defaults to all widths through ``max_block_tokens``. Other valid widths
    run eagerly on the same static cache when a subset is supplied.
    ``capture_predictions=True`` also prepares argmax for entropy-free greedy calls.
    ``greedy_chunk_sizes=(2, 4)`` optionally groups greedy steps before returning IDs.
    Chunks keep the same model work; EOS can leave unused steps in the last chunk.
    """

    uses_replay_cache = True

    @torch.inference_mode()
    def __init__(self, target: TargetModel, *, max_block_tokens=5, capacity=None, replay=True,
                 capture_predictions=False, greedy_chunk_sizes=(), replay_block_sizes=None):
        if type(replay) is not bool:
            raise ValueError("replay must be a boolean")
        if type(capture_predictions) is not bool:
            raise ValueError("capture_predictions must be a boolean")
        _validate_greedy_chunks(greedy_chunk_sizes, capture_predictions)
        device = torch.device(target.device).type
        if replay and (device != "cuda" or target.dtype != torch.float32):
            raise ValueError("CUDA replay requires a float32 CUDA target")
        if device not in {"cpu", "cuda"} or target.dtype != torch.float32:
            raise ValueError("static execution requires a float32 CPU or CUDA target")
        if not isinstance(target.model, LlamaForCausalLM) or Version(version("transformers")) < Version("5.16.1"):
            raise ValueError("static cache execution requires LlamaForCausalLM and transformers >= 5.16.1")
        config = target.model.config
        rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        if target.record_hidden or config._attn_implementation != "eager" or rope.get("rope_type", "default") != "default":
            raise ValueError("static cache execution requires eager attention, default RoPE and no hidden-state recording")
        capacity = config.max_position_embeddings if capacity is None else capacity
        if type(capacity) is not int or not 1 <= capacity <= min(4096, config.max_position_embeddings):
            raise ValueError("replay capacity must be within the model context and at most 4096")
        if type(max_block_tokens) is not int or not 1 <= max_block_tokens <= min(16, capacity):
            raise ValueError("max_block_tokens must be an integer from 1 to min(16, capacity)")
        sizes = _replay_block_sizes(replay_block_sizes, max_block_tokens)
        if max(greedy_chunk_sizes, default=0) > capacity or len(sizes) + len(greedy_chunk_sizes) > 16:
            raise ValueError("greedy chunks exceed capacity or the 16 prepared block limit")
        if len({parameter.device for parameter in target.model.parameters()}) != 1 or any(
            parameter.dtype != torch.float32 or parameter.device.type != device for parameter in target.model.parameters()
        ):
            raise ValueError(f"replay model parameters must all use float32 on one {device.upper()} device")
        super().__init__(target.model, target.tokenizer, device=target.device, dtype=target.dtype)
        self.eos_token_ids = target.eos_token_ids
        self.capacity = capacity
        self.max_block_tokens = max_block_tokens
        self._capture_predictions = capture_predictions
        self._greedy_chunk_sizes = greedy_chunk_sizes
        self._replay_block_sizes = sizes
        self.execution_backend = "cuda_graph" if replay else "static"
        self._owner = object()
        self._lock = threading.RLock()
        self._closed = False
        self._stream = torch.cuda.current_stream(next(self.model.parameters()).device) if device == "cuda" else None
        self._bind_model()
        self._workspace = _Workspace(self.model, capacity)
        self._writable_strides = None  # The workspace fixes the required shape.
        self._workspace_end = max((*sizes, *greedy_chunk_sizes), default=0) if replay else 0
        self._workspace_dirty = False
        self._resident_cache = None
        self._resident_length = 0
        started = time.perf_counter()
        self._blocks, self._greedy_blocks = {}, {}
        try:
            for length in sizes:
                self._blocks[length] = _ReplayBlock(self.model, self._workspace, length, replay,
                                                    capture_predictions=capture_predictions)
            for count in greedy_chunk_sizes:
                self._greedy_blocks[count] = _GreedyBlock(self.model, self._workspace, count, replay)
        except BaseException:
            self.close()
            raise
        self.setup_ms = (time.perf_counter() - started) * 1000

    @property
    def capture_predictions(self):
        return self._capture_predictions

    @property
    def replay_block_sizes(self):
        return self._replay_block_sizes

    @property
    def greedy_chunk_sizes(self):
        return self._greedy_chunk_sizes

    def _check_ready(self):
        if self._closed:
            raise RuntimeError("replay target is closed")
        if self._stream is not None and torch.cuda.current_stream(self._stream.device) != self._stream:
            raise ValueError("use the CUDA stream that prepared the replay target")
        if self.record_hidden or self.model.training or self.model.config._attn_implementation != "eager":
            raise ValueError("replay requires unchanged inference settings")
        self._check_model()

    @property
    def context_limit(self):
        limit = super().context_limit
        return self.capacity if limit is None else min(limit, self.capacity)

    def _check_context_length(self, length):
        super()._check_context_length(length)
        if length > self.capacity:
            raise ValueError(f"sequence length {length} exceeds replay capacity {self.capacity}")

    def _ids(self, tokens):
        short_block = isinstance(tokens, (list, tuple)) and 0 < len(tokens) <= self.max_block_tokens
        if short_block and all(type(token) is int for token in tokens):
            if min(tokens) < 0 or max(tokens) >= self.model.config.vocab_size:
                raise ValueError("token id is outside the model vocabulary")
            return torch.tensor([tokens], dtype=torch.long, device=self.device)
        values = tokens.to(dtype=torch.long) if isinstance(tokens, torch.Tensor) else torch.as_tensor(tokens, dtype=torch.long)
        if values.ndim == 1:
            values = values.unsqueeze(0)
        if values.ndim != 2 or values.shape[0] != 1 or values.shape[1] == 0:
            raise ValueError("replay expects nonempty [T] or [1, T] token ids")
        low, high = torch.aminmax(values)
        if low.item() < 0 or high.item() >= self.model.config.vocab_size:
            raise ValueError("token id is outside the model vocabulary")
        return values.to(device=self.device)

    @torch.inference_mode()
    def prefill(self, prompt_ids, cache=None):
        if cache is not None:
            raise ValueError("replay prefill creates its own request cache")
        return super().prefill(prompt_ids)

    def validate_prompt(self, prompt_ids):
        with self._lock:
            self._check_ready()
            super().validate_prompt(prompt_ids)

    @torch.inference_mode()
    def forward_predictions(self, state, tokens):
        """Return owned next-token IDs from a prepared greedy block."""
        if not self.capture_predictions:
            raise ValueError("prepare the target with capture_predictions=True")
        return self._forward(state, self._ids(tokens), return_predictions=True)

    @torch.inference_mode()
    def _verify_block(self, state, tokens, decide):
        return self._forward(state, self._ids(tokens), decide=decide)

    def _resident_prefix_length(self, cache):
        if (type(cache) is ReplayCache and not cache._buffer.exposed and not self._workspace_dirty
                and self._resident_cache is not None and self._resident_cache() is cache):
            return self._resident_length
        return 0

    def _request_storage(self, cache):
        if cache.owner is not self._owner:
            raise ValueError("cache belongs to a different replay target")
        storage = cache._buffer.tensor if type(cache) is ReplayCache else cache.storage
        _check_kv_storage(storage, storage.shape, self._workspace.storage)
        if not storage.is_contiguous():
            strides = storage.stride()
            if strides != self._writable_strides:
                if _overlapping_entries(storage.shape, strides):
                    raise ValueError("replay cache storage cannot broadcast or overlap writable KV entries")
                self._writable_strides = strides
        if cache.length > self.capacity:
            raise ValueError("cache prefix exceeds replay capacity")
        return storage

    def _restore_prefix(self, cache):
        storage = self._request_storage(cache)
        if self._workspace_dirty:
            self._resident_cache = None
            self._workspace.storage.zero_()  # Failed work may leave NaNs in masked rows.
            self._workspace_end = 0
        shared = self._resident_prefix_length(cache)
        self._resident_cache = None  # Any failed workspace write requires a fresh restore.
        self._workspace_dirty = True
        if shared < cache.length:
            self._workspace.storage[..., shared:cache.length, :].copy_(storage[..., shared:cache.length, :])
        return storage

    @torch.inference_mode()
    def forward_greedy(self, state, pending, count):
        """Run a prepared greedy chunk; return owned IDs through the first EOS."""
        with self._lock:
            self._check_ready()
            state._check_usable()
            if type(count) is not int or (count != 1 and count not in self._greedy_blocks):
                raise ValueError("greedy chunk count was not prepared")
            if type(pending) is not int or pending in self.eos_token_ids:
                raise ValueError("pending token must be a non-EOS integer")
            if state.seq_len <= 0:
                raise ValueError("greedy chunks require a nonempty prefix")
            if count == 1:
                return self.forward_predictions(state, [pending])
            ids = self._ids([pending])
            self._check_context_length(state.seq_len + count)
            cache = state.cache
            if not isinstance(cache, ReplayCache):
                cache = ReplayCache.from_dynamic(cache, self.capacity, self._owner, workspace=self._workspace.storage)
            block = self._greedy_blocks[count]
            storage = self._restore_prefix(cache)
            self._start_block(block, ids, cache.length, count)
            output = block.run()[0].tolist()
            for index, token in enumerate(output):
                if token in self.eos_token_ids:
                    output = output[:index + 1]
                    break
            total = cache.length + len(output)
            try:
                storage[..., cache.length:total, :].copy_(self._workspace.storage[..., cache.length:total, :])
                cache.length = total
                state.cache = cache
            except BaseException:
                state._failed = True
                raise
            self._resident_cache = weakref.ref(cache)
            self._resident_length = total
            self._workspace_dirty = False
            return output

    def _start_block(self, block, ids, start, width):
        end = start + width
        captured = block is not None and block.graph is not None
        if captured:
            first_end = start + ids.shape[1]
            if first_end < self._workspace_end:  # Masked NaNs can still affect attention.
                self._workspace.storage[..., first_end:self._workspace_end, :].zero_()
            self._workspace_end = end
        else:
            self._workspace_end = max(self._workspace_end, end)
        if block is not None:
            block._host_start = None if captured else start
            block.ids.copy_(ids)
            block.start.fill_(start)

    def _run_replay_block(self, block, input_ids, *, start):
        width = input_ids.shape[1]
        self._start_block(block, input_ids, start, width)
        if block is None:
            positions = self._workspace.columns[:width] + start
            return _causal_logits(self._workspace.forward_model, self._workspace, input_ids, positions, end=start + width)
        return block.run()

    def _forward(self, state, input_ids, *, last_logits_only=False, return_predictions=False, decide=None):
        with self._lock:
            self._check_ready()
            state._check_usable()
            total_len = state.seq_len + input_ids.shape[1]
            self._check_context_length(total_len)
            if not isinstance(state.cache, ReplayCache) and state.seq_len == 0:
                if type(state.cache) is not DynamicCache:
                    raise ValueError("replay requires a full DynamicCache")
                logits = super()._forward(state, input_ids, last_logits_only=last_logits_only)
                return _prediction_indices(logits).tolist() if return_predictions else logits
            width = input_ids.shape[1]
            if width > self.max_block_tokens:
                raise ValueError(f"block exceeds prepared replay size {self.max_block_tokens}")
            cache = state.cache
            if not isinstance(cache, ReplayCache):
                cache = ReplayCache.from_dynamic(cache, self.capacity, self._owner, workspace=self._workspace.storage)
            block = self._blocks.get(width)
            storage = self._restore_prefix(cache)
            logits = self._run_replay_block(block, input_ids, start=cache.length)
            predictions = block.predictions if block is not None else None
            if decide is not None:
                ids = predictions[0].tolist() if predictions is not None else None
                kept, output = decide(logits[0], ids)  # Read scores before the workspace is reused.
                total_len = cache.length + kept
            elif return_predictions:
                if predictions is None:
                    predictions = _prediction_indices(logits)
                output = predictions[0].tolist()
            else:
                output = logits[0].float().clone()  # Later replays must not overwrite a caller's logits.
            storage[..., cache.length:total_len, :].copy_(self._workspace.storage[..., cache.length:total_len, :])
            cache.length = total_len
            state.cache = cache
            self._resident_cache = weakref.ref(cache)
            self._resident_length = total_len
            self._workspace_dirty = False
            return output

    def crop(self, state, length):
        with self._lock:
            if self._closed:
                raise RuntimeError("replay target is closed")
            if type(length) is not int:
                raise ValueError("cache length must be an integer")
            if isinstance(state.cache, ReplayCache) and state.cache.owner is not self._owner:
                raise ValueError("cache belongs to a different replay target")
            super().crop(state, length)

    _native_forward = _forward
    _native_block = TargetModel.forward_block
    _native_predictions = forward_predictions
    _native_crop = crop  # Keep the originals when callers replace a class method.

    @torch.inference_mode()
    def gather_tree_tail(self, state, keep_len, path):
        with self._lock:
            self._check_ready()
            if isinstance(state.cache, ReplayCache) and state.cache.owner is not self._owner:
                raise ValueError("cache belongs to a different replay target")
            super().gather_tree_tail(state, keep_len, path)

    def _gather_tree_rows(self, state, keep_len, path):
        length = keep_len + len(path)
        self._check_context_length(length)
        cache = state.cache
        if not isinstance(cache, ReplayCache):
            return super()._gather_tree_rows(state, keep_len, path)
        storage = self._request_storage(cache)
        first = path[0] if type(path) in (list, tuple) and path else -1
        if (first >= len(path) and type(storage) is torch.Tensor and storage.is_contiguous()
                and all(offset == first + i for i, offset in enumerate(path))):
            start = keep_len + first
            rows = storage[..., start:start + len(path), :]  # Disjoint spans can copy directly.
        else:
            offsets = torch.tensor(path, device=storage.device, dtype=torch.long)
            rows = storage[..., keep_len:cache.length, :].index_select(-2, offsets)
        shared = min(keep_len, self._resident_prefix_length(cache))
        self._resident_cache = None
        try:
            storage[..., keep_len:length, :].copy_(rows)
            cache.length = length
        except BaseException:
            state._failed = True
            raise
        if shared:
            self._resident_length = shared  # Only the selected tail needs restoring on the next call.
            self._resident_cache = weakref.ref(cache)

    def forward_tree(self, *args, **kwargs):
        raise ValueError("CUDA replay supports block verification, not tree verification")

    @torch.inference_mode()
    def greedy_generate(self, prompt_ids, max_new_tokens):
        ids = self._ids(prompt_ids)
        self.validate_generation(ids.shape[1], max_new_tokens)
        if max_new_tokens == 0:
            self.validate_prompt(ids)
            return []
        state = TargetState(DynamicCache())
        logits = self._forward(state, ids, last_logits_only=True)[-1]
        return _greedy_rollout(self, state, logits, max_new_tokens)

    def close(self):
        with self._lock:
            if self._closed and self._workspace is None:
                return
            self._closed = True
            if self._stream is not None:
                self._stream.synchronize()
            with ExitStack() as cleanup:
                for block in (*self._blocks.values(), *self._greedy_blocks.values()):
                    cleanup.callback(block.close)
            self._blocks.clear()
            self._greedy_blocks.clear()
            self._workspace = None
            self._workspace_dirty = False
            self._resident_cache = None
            self._resident_length = 0
            self._release_model()


class CapacityBuckets:
    """Prepared replay targets of several capacities sharing one model.

    Each request runs on the smallest capacity that holds its prompt and output
    budget. Up to four buckets and sixteen prepared blocks are allowed in total.
    """

    uses_replay_cache = True
    record_hidden = False

    def __init__(self, target: TargetModel, capacities, *, max_block_tokens=5, replay=True,
                 capture_predictions=False, greedy_chunk_sizes=(), replay_block_sizes=None):
        if (not isinstance(capacities, tuple) or not 1 <= len(capacities) <= 4
                or len(set(capacities)) != len(capacities) or any(type(c) is not int for c in capacities)):
            raise ValueError("capacities must be a tuple of one to four distinct integers")
        _validate_greedy_chunks(greedy_chunk_sizes, capture_predictions)
        sizes = _replay_block_sizes(replay_block_sizes, max_block_tokens)
        if len(capacities) * (len(sizes) + len(greedy_chunk_sizes)) > 16:
            raise ValueError("capacity buckets allow at most 16 prepared blocks in total")
        with ExitStack() as cleanup:
            buckets = []
            for capacity in sorted(capacities):
                bucket = CudaGraphTarget(target, max_block_tokens=max_block_tokens, capacity=capacity,
                                         replay=replay, capture_predictions=capture_predictions,
                                         greedy_chunk_sizes=greedy_chunk_sizes, replay_block_sizes=sizes)
                cleanup.callback(bucket.close)
                buckets.append(bucket)
            cleanup.pop_all()
        self.buckets = tuple(buckets)
        largest = self.buckets[-1]
        self.model, self.tokenizer, self.device, self.dtype = largest.model, largest.tokenizer, largest.device, largest.dtype
        self.eos_token_ids = largest.eos_token_ids
        self.max_block_tokens = max_block_tokens
        self.capture_predictions = capture_predictions
        self.greedy_chunk_sizes = greedy_chunk_sizes
        self.replay_block_sizes = sizes
        self.execution_backend = largest.execution_backend
        self.setup_ms = sum(bucket.setup_ms for bucket in self.buckets)
        self.last_hidden_block = None

    @property
    def capacities(self):
        return tuple(bucket.capacity for bucket in self.buckets)

    @property
    def context_limit(self):
        return self.buckets[-1].context_limit

    def for_request(self, prompt_len, max_new_tokens):
        """Return the smallest bucket that holds the prompt and output budget."""
        largest = self.buckets[-1]
        if largest._closed:
            raise RuntimeError("replay target is closed")
        largest.validate_generation(prompt_len, max_new_tokens)
        return next(bucket for bucket in self.buckets if bucket.capacity >= prompt_len + max_new_tokens)

    def validate_generation(self, prompt_len, max_new_tokens):
        self.for_request(prompt_len, max_new_tokens)

    def validate_prompt(self, prompt_ids):
        self.buckets[-1].validate_prompt(prompt_ids)

    def greedy_generate(self, prompt_ids, max_new_tokens):
        prompt_len = self.buckets[-1]._ids(prompt_ids).shape[1]
        return self.for_request(prompt_len, max_new_tokens).greedy_generate(prompt_ids, max_new_tokens)

    def close(self):
        with ExitStack() as cleanup:
            for bucket in self.buckets:
                cleanup.callback(bucket.close)
