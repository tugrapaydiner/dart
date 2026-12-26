"""Sequential exact decoding with one session-owned CPU prefix."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from threading import Lock

import torch

from dart.drafters.adaptive_lookup import AdaptiveLookupDrafter
from dart.drafters.base import NullDrafter
from dart.drafters.ngram import NGramDrafter
from dart.models.buffered import BufferedCpuGraphTarget, _CpuCache
from dart.models.target import TargetState, prefill_for_generation
from dart.runtime.engine import DartEngine
from dart.runtime.types import DecodeConfig, GenerationOutput


def _tokens(ids):
    if type(ids) is torch.Tensor:
        if ids.device.type != "cpu" or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected CPU integer token IDs")
        if ids.ndim == 2 and ids.size(0) == 1:
            ids = ids[0]
        if ids.ndim != 1:
            raise ValueError("expected one prompt")
        return ids.tolist()
    if type(ids) not in (list, tuple) or any(type(token) is not int for token in ids):
        raise ValueError("expected integer token IDs")
    return list(ids)


class PrefixSession:
    """Reuse one token prefix on a buffered CPU engine.

    Pass the same unique object() as owner on each call. Supply the entire
    prompt, including the prefix. The first match fills the cache. Later
    matches replay its final token and the new suffix. Close after use.

    Set max_cached_tokens to the largest prompt plus output budget to reuse.
    Larger requests run fresh and leave the pinned prefix in place.

    Set reuse_prompt=True to keep the last cached prompt's suffix IDs
    in this session. Reuse extends up to the last shared input token,
    which is replayed. Generated tokens never extend the match.
    """

    def __init__(self, engine: DartEngine, prefix_ids, *, owner, max_cached_tokens: int | None = None,
                 reuse_prompt: bool = False):
        if type(owner) is not object:
            raise ValueError("use a unique object() for the session owner")
        if type(reuse_prompt) is not bool:
            raise ValueError("reuse_prompt must be a boolean")
        if type(engine) is not DartEngine or type(engine.target) is not BufferedCpuGraphTarget:
            raise ValueError("prefix sessions require a buffered CPU engine")
        self._lock = Lock()
        self._engine = engine
        self._target = target = engine.target
        self._owner = owner
        self._prefix = _tokens(prefix_ids)
        self._reuse_prompt = reuse_prompt
        self._suffix = ()
        self._storage = None
        self._reused = 0
        with target._lock:
            target._check_ready()
            target.validate_prompt(self._prefix)
            length = len(self._prefix)
            budget = None
            if max_cached_tokens is not None:
                if type(max_cached_tokens) is not int or not length < max_cached_tokens <= target.context_limit:
                    raise ValueError("max_cached_tokens must exceed the prefix length and fit the context")
                budget = max_cached_tokens - length
            nodes = target.max_tree_nodes if engine.verifier_name == "tree" else 0
            self._limit, self._capacity = target._cache_bounds(length, budget, nodes)
            if any(t.is_inference() for t in target._model_tensors):
                raise ValueError("prefix reuse requires versioned model tensors")
            self._graph, self._model = target._graph, target.model
            self._positions = target._positions.clone()
            self._precision = torch.get_float32_matmul_precision()
            self._threads = torch.get_num_threads()
            self._check_engine()

    def _check_engine(self):
        engine, target = self._engine, self._target
        if (engine.target is not target or target.model is not self._model
                or target._graph is not self._graph or target.record_hidden
                or target.dtype != torch.float32 or torch.device(target.device).type != "cpu"):
            raise ValueError("prefix reuse requires the same frozen CPU graph without hidden states")
        if (torch.get_num_threads() != self._threads or torch.get_float32_matmul_precision() != self._precision
                or target._positions.dtype != self._positions.dtype or not torch.equal(target._positions, self._positions)):
            raise ValueError("prefix reuse requires unchanged positions and CPU arithmetic")
        if engine.scheduler is not None or type(engine.drafter) not in (NullDrafter, NGramDrafter, AdaptiveLookupDrafter):
            raise ValueError("prefix sessions support greedy and prompt lookup decoding")

    @contextmanager
    def _prefill(self, target, prompt, max_new_tokens, tree_nodes):
        if target is not self._target:
            raise ValueError("prefix belongs to a different target")
        keep = len(self._prefix) - 1
        limit, required = target._cache_bounds(len(prompt), max_new_tokens, tree_nodes)
        if (not keep or limit > self._limit or required > self._capacity
                or prompt[:keep + 1] != self._prefix):
            yield prefill_for_generation(target, prompt, max_new_tokens, max_tree_nodes=tree_nodes)
            return

        storage = self._storage
        start = keep if storage is not None else 0
        suffix = tuple(prompt[keep + 1:]) if self._reuse_prompt else ()
        if self._suffix:
            for old, new in zip(self._suffix, suffix):
                if old != new:
                    break
                start += 1  # Replay the last matching token.
        ids = target._ids(prompt[start:] if start else prompt)
        if storage is None:
            storage = target._allocate(self._capacity)
        cache = _CpuCache(storage, start, target._owner)
        state = TargetState(cache)
        cache.bind(state, limit, pinned=keep + len(suffix))
        self._suffix = ()  # A failed append can overwrite the old suffix.
        try:
            scores = target._forward(state, ids, last_logits_only=True)[-1]
            self._storage = storage
            self._reused = start
            yield state, scores
        finally:
            replaced = getattr(state, "cache", None) is not cache
            if (replaced or cache._buffer.exposed
                    or cache._buffer.tensor is not self._storage or state.seq_len < keep):
                self._storage = None  # A caller may still hold a writable view.
            state._failed = True
            cache.storage = None  # Release only the cache this request borrowed.
            del storage  # A saved traceback can outlive the request.
        if replaced:
            raise ValueError("prefix request cache was replaced")
        if self._storage is not None:
            self._suffix = suffix

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("prefix session is busy")
        try:
            yield
        finally:
            self._lock.release()

    @torch.inference_mode()
    def generate(self, prompt_ids, config: DecodeConfig | None = None, *, owner) -> GenerationOutput:
        with self._exclusive():
            if self._target is None:
                raise RuntimeError("prefix session is closed")
            if owner is not self._owner:
                raise ValueError("prefix belongs to a different owner")
            config = config or self._engine.default_decode_config or DecodeConfig()
            if config.mode != "exact":
                raise ValueError("prefix sessions require exact mode")
            prompt = _tokens(prompt_ids)
            with self._target._lock, ExitStack() as cleanup:
                self._check_engine()
                if not config.max_new_tokens:
                    self._target._check_ready()
                self._reused = 0
                result = self._engine._generate(prompt, config, cleanup, prefix=self)
                result.metadata["reused_prefix_tokens"] = self._reused
                result.metadata["prefill_rows"] = len(prompt) - self._reused if config.max_new_tokens else 0
                return result

    def close(self):
        with self._exclusive():
            self._storage = self._model = self._graph = self._positions = None
            self._owner = self._engine = self._target = None
            self._prefix = []
            self._suffix = ()

    def __enter__(self):
        if self._target is None:
            raise RuntimeError("prefix session is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def __reduce__(self):
        raise TypeError("prefix sessions cannot be copied or serialized")
