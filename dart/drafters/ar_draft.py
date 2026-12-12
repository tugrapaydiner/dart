"""Small autoregressive draft model lane (classic speculative decoding).

A cheaper AR model rolls out K tokens; the target verifies.  The draft
model keeps its own incremental KV cache, synchronized to the committed
sequence: committed tokens are append-only, so a cached prefix never
invalidates - after each round we just crop away the speculative tokens.

Two proposal styles:

  * ``propose``            - greedy roll (argmax); used by exact greedy mode.
  * ``propose_with_probs`` - temperature-sampled roll returning the q-row
    each draft token was sampled from; used by exact_sampling mode, where
    acceptance is min(1, p/q).  For exactness the q rows must be the
    distributions actually sampled from - which they are by construction.
    Match ``sample_temperature`` to the engine's DecodeConfig.temperature
    for best acceptance (any mismatch costs speed, never correctness).

The draft model is wrapped in TargetModel purely for its cache plumbing;
"target" in that class name means "the model whose KV this state tracks",
not "the trusted model".
"""

from __future__ import annotations

from copy import copy
from typing import Optional

import torch
from torch import Tensor
from torch.nn.modules import module as nn_module
from transformers.cache_utils import DynamicCache, DynamicLayer

from dart.drafters.ngram import NGramDrafter
from dart.models.target import (
    _TARGET_FORWARD,
    _TARGET_PREFILL,
    TargetModel,
    TargetState,
    _greedy_rollout,
    _greedy_step,
    _greedy_token,
    _native_method,
)
from dart.runtime.types import VerifyResult
from dart.verification.block_verify import verify_block_greedy
from dart.verification.sampling import _softmax_with_temperature


def _validate_ar_options(width: int, retain_draft_cache: bool) -> None:
    if type(width) is not int or width < 0 or width == 1:
        raise ValueError("lookup_tokens must be zero or an integer >= 2")
    if type(retain_draft_cache) is not bool:
        raise ValueError("retain_draft_cache must be a boolean")


class ARDrafter:
    name = "ar_draft"

    def __init__(
        self,
        draft_model: TargetModel,
        sample_temperature: float = 1.0,
        seed: int = 0,
        *,
        owns_model: bool = False,
        lookup_tokens: int = 0,
        retain_draft_cache: bool = False,
    ) -> None:
        """Set lookup_tokens >= 2 to check copied spans in greedy drafts.

        retain_draft_cache reuses accepted input rows on native FP32 CPU models.
        """
        if type(owns_model) is not bool:
            raise ValueError("owns_model must be a boolean")
        _validate_ar_options(lookup_tokens, retain_draft_cache)
        self.lookup_tokens = lookup_tokens
        self.retain_draft_cache = retain_draft_cache
        self._lookup = NGramDrafter(min_ngram=2) if lookup_tokens else None
        self.dm = draft_model
        self._owns_model = owns_model
        self._model_closed = False
        self.sample_temperature = sample_temperature
        self.gen = torch.Generator(device=draft_model.device).manual_seed(seed)
        self._state: Optional[TargetState] = None
        self._processed: list[int] = []
        self._retained: Optional[tuple[TargetState, tuple[int, ...], TargetState]] = None

    def reset(self) -> None:
        self._state = None
        self._processed = []
        self._retained = None

    def finish_request(self) -> None:
        self.reset()
        self.dm.last_hidden_block = None

    def seed_request(self, seed: int) -> None:
        self.gen.manual_seed(seed)

    def close(self) -> None:
        """Close the draft model when this drafter owns it; shared models stay open."""
        self._retained = None
        if self._owns_model and not self._model_closed:
            close = getattr(self.dm, "close", None)
            if close is not None:
                close()
            self._model_closed = True

    def _make_cache(self):
        """Cache for fresh prefills; subclasses substitute compressed caches."""
        return None  # TargetModel.prefill defaults to a full DynamicCache

    def _verified_layers(self, source, length, propose, make_cache):
        target = self.dm
        if (type(target) is not TargetModel or target.record_hidden or target.dtype != torch.float32
                or not target._native_cpu_llama() or type(source) is not TargetState or source._failed
                or type(source.cache) is not DynamicCache or source.cache.offloading):
            return None
        for owner, method, original in (
            (self, self.propose, propose), (self, self._sync, _AR_SYNC),
            (self, self._make_cache, make_cache), (target, target.prefill, _TARGET_PREFILL),
            (target, target.forward_block, _TARGET_BLOCK), (target, target._forward, _TARGET_FORWARD),
            (target, target._run_model, _TARGET_RUN),
        ):
            if not _native_method(getattr(method, "_profiled_method", method), owner, original):
                return None
        if nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks:
            return None
        for module in target.model.modules():
            if (module.training or "forward" in vars(module)
                    or any(not getattr(hook, "_dart_observer", False) for hooks in
                           (module._forward_hooks, module._forward_pre_hooks) for hook in hooks.values())):
                return None

        layers = source.cache.layers
        if len(layers) != target.model.config.num_hidden_layers or any(
            type(layer) is not DynamicLayer or layer.get_seq_length() != length
            or layer.keys.dtype != torch.float32 or layer.values.dtype != torch.float32 for layer in layers
        ):
            return None
        return layers

    @torch.inference_mode()
    def _reuse_verified_prefix(self, source: TargetState, committed: list[int], width: int) -> None:
        length = len(committed) - 1
        if width < 1 or length < 1:
            return
        if self._state is not None and (length <= len(self._processed) or not self._is_extension(committed)):
            return
        layers = self._verified_layers(source, length, _AR_PROPOSE, _AR_CACHE)
        if not layers:
            return
        cache = DynamicCache()
        for layer in layers:
            owned = copy(layer)
            owned.keys = layer.keys.clone()
            owned.values = layer.values.clone()
            cache.layers.append(owned)
        self._state, self._processed = TargetState(cache), committed[:-1]  # The final token stays pending.

    def _is_extension(self, committed: list[int]) -> bool:
        n = len(self._processed)
        return len(committed) >= n and committed[:n] == self._processed

    def _retain_inputs(self, length: int, drafts: list[int]) -> None:
        if len(drafts) < 2:
            return
        state = self._state
        layers = self._verified_layers(state, length + len(drafts) - 1, _AR_PROPOSE, _AR_CACHE)
        if layers:
            cache = copy(state.cache)
            cache.layers = [copy(layer) for layer in layers]  # Cropping rebinds each layer's tensors.
            self._retained = state, tuple(drafts[:-1]), TargetState(cache)

    def _restore_inputs(self, committed: list[int]) -> None:
        retained, self._retained = self._retained, None
        if retained is None:
            return
        owner, tokens, saved = retained
        base = len(self._processed)
        if owner is not self._state or owner._failed or owner.seq_len != base or not self._is_extension(committed):
            return
        end = base
        for token in tokens:
            if end >= len(committed) - 1 or committed[end] != token:
                break
            end += 1
        if end > base and self._verified_layers(saved, base + len(tokens), _AR_PROPOSE, _AR_CACHE):
            self.dm.crop(saved, end)  # Leave the last committed token for its logits.
            self._state, self._processed = saved, committed[:end]

    def _budget(self, committed: list[int], max_tokens: int) -> int:
        """Drafts that fit the draft model; the final draft needs no forward."""
        limit = self.dm.context_limit
        return max_tokens if limit is None else min(max_tokens, limit - len(committed) + 1)

    def _catchup_scores(self, tokens: list[int], last_row: bool) -> Tensor:
        target = self.dm
        if (last_row and len(tokens) > 1 and type(target) is TargetModel and not torch.is_autocast_enabled("cpu")
                and _native_method(target.forward_block, target, _TARGET_BLOCK)
                and self._verified_layers(self._state, self._state.seq_len, _AR_PROPOSE, _AR_CACHE)):
            head = target.model.lm_head
            if (type(head) is torch.nn.Linear and _native_method(head.forward, head, _LINEAR_FORWARD)
                    and target.model._compiled_call_impl is None and head._compiled_call_impl is None):
                return target._forward(self._state, target._ids(tokens), last_logits_only=True)[-1]
        return target.forward_block(self._state, tokens)[-1]

    @torch.inference_mode()
    def _sync(self, committed: list[int], *, last_row: bool = False) -> Tensor:
        """Bring the draft cache up to ``committed``; return next-token logits."""
        delta = committed[len(self._processed):]
        width = getattr(self.dm, "max_block_tokens", len(delta))
        overflow = len(delta) > width
        refill = overflow and (len(delta) > 2 * width or len(delta) > len(self._processed))
        if self._state is None or not self._processed or refill or not self._is_extension(committed):
            self.reset()
            self._state, logits = self.dm.prefill(committed, cache=self._make_cache())
            return logits
        if delta:
            try:
                if overflow:
                    self._catchup_scores(delta[:width], last_row)  # Keep the longer cached prefix.
                    delta = delta[width:]
                return self._catchup_scores(delta, last_row)
            except BaseException:
                self.reset()  # A failed append may have changed the cache.
                raise
        # Engine never calls propose twice without committing, but stay
        # correct if it does: re-derive logits from the last token.
        self.dm.crop(self._state, len(committed) - 1)
        return self.dm.forward_block(self._state, [committed[-1]])[-1]

    def propose(self, committed: list[int], max_tokens: int) -> list[int]:
        drafts, _ = self._rollout(committed, max_tokens, sampling=False)
        return drafts

    def propose_with_probs(
        self, committed: list[int], max_tokens: int
    ) -> tuple[list[int], Optional[Tensor]]:
        return self._rollout(committed, max_tokens, sampling=True)

    def _lookup_rollout(self, committed: list[int], logits: Tensor, limit: int) -> list[int]:
        history = committed + [_greedy_token(logits)]
        end = len(committed) + limit
        width = self.lookup_tokens
        block = getattr(self.dm, "max_block_tokens", None)
        if block is not None:
            width = min(width, block - 1)  # The pending token uses one row.
        while len(history) < end and history[-1] not in self.dm.eos_token_ids:
            remaining = end - len(history)
            take = min(width, remaining - 1)  # Leave room for the correction or bonus.
            span = self._lookup.propose(history, take) if take >= 2 else []
            if len(span) >= 2:
                result = verify_block_greedy(self.dm, self._state, history[-1], span, compute_entropy=False)
                history.extend(result.committed)
            else:
                history.extend(_greedy_step(self.dm, self._state, history[-1], remaining))
        return history[len(committed):]

    @torch.inference_mode()
    def _rollout(
        self, committed: list[int], max_tokens: int, *, sampling: bool
    ) -> tuple[list[int], Optional[Tensor]]:
        max_tokens = self._budget(committed, max_tokens)
        if max_tokens <= 0:
            self._retained = None
            return [], None
        temperature = self.sample_temperature
        rng_state = self.gen.get_state() if sampling else None
        try:
            retain = self.retain_draft_cache and not sampling and _native_method(self.dm.crop, self.dm, _TARGET_CROP)
            if retain:
                self._restore_inputs(committed)
            else:
                self._retained = None
            sync = self._sync
            if not sampling and _native_method(sync, self, _AR_SYNC):
                last_logits = sync(committed, last_row=True)
            else:
                last_logits = sync(committed)
            rows: list[Tensor] = []
            if sampling:
                drafts: list[int] = []
                for _ in range(max_tokens):
                    q = _softmax_with_temperature(last_logits, temperature)
                    tok = int(torch.multinomial(q, 1, generator=self.gen).item())
                    rows.append(q)
                    drafts.append(tok)
                    if tok in self.dm.eos_token_ids or len(drafts) == max_tokens:
                        break
                    last_logits = self.dm.forward_block(self._state, [tok])[-1]
            elif self._lookup is not None and max_tokens >= 4:
                drafts = self._lookup_rollout(committed, last_logits, max_tokens)
            else:
                drafts = _greedy_rollout(self.dm, self._state, last_logits, max_tokens)
            if retain:
                self._retain_inputs(len(committed), drafts)
            self.dm.crop(self._state, len(committed))
            self._processed = list(committed)
            return drafts, torch.stack(rows) if sampling else None
        except BaseException:
            self.reset()  # Rebuild from committed tokens on retry.
            if rng_state is not None:
                self.gen.set_state(rng_state)
            raise

    def observe(self, result: VerifyResult) -> None:
        pass


_TARGET_BLOCK = TargetModel.forward_block
_LINEAR_FORWARD = torch.nn.Linear.forward
_TARGET_CROP = TargetModel.crop
_TARGET_RUN = TargetModel._run_model
_AR_PROPOSE = ARDrafter.propose
_AR_CACHE = ARDrafter._make_cache
_AR_SYNC = ARDrafter._sync
