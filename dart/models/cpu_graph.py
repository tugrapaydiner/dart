"""Opt-in CPU replay for short Llama blocks and packed trees."""

from __future__ import annotations

import threading
import time

import torch
from torch.nn.modules import module as nn_module
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaMLP,
    LlamaModel,
    LlamaRMSNorm,
)

from dart.models.replay import _ReplayTarget
from dart.models.rms_norm import TorchRMSNorm
from dart.models.target import _DYNAMIC_CACHE_UPDATE, _DYNAMIC_LAYER_UPDATE, TargetModel


class _LayerCache:
    def __init__(self, past):
        self.past = past
        self.updated = []

    def update(self, keys, values, layer_idx, *args, **kwargs):
        start = 2 * layer_idx
        key = torch.cat((self.past[start], keys), dim=-2)
        value = torch.cat((self.past[start + 1], values), dim=-2)
        self.updated.extend((key, value))
        return key, value


class CpuGraphTarget(_ReplayTarget):
    """Share a frozen CPU target and trace its decoder layers once.

    Short decode calls use one graph with request-owned cache tensors. Prefill,
    custom caches and blocks over 16 rows use the ordinary model. This backend
    needs torch.jit.trace. Keep the weights frozen and close after use.
    """

    execution_backend = "cpu_graph"

    @torch.inference_mode()
    def __init__(self, target: TargetModel):
        started = time.perf_counter()
        config = target.model.config
        rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        if (type(target) is not TargetModel or not target._native_cpu_llama()
                or type(target.model.model) is not LlamaModel or config._attn_implementation != "eager"
                or type(target.model.lm_head) is not torch.nn.Linear
                or type(target.model.model.embed_tokens) is not torch.nn.Embedding
                or rope.get("rope_type", "default") != "default" or config.max_position_embeddings < 4):
            raise ValueError("CPU graph requires native eager Llama with default RoPE")
        layers = target.model.model.layers
        supported = {torch.nn.ModuleList, torch.nn.Linear, LlamaDecoderLayer, LlamaAttention,
                     LlamaMLP, LlamaRMSNorm, TorchRMSNorm, type(ACT2FN["silu"])}
        if (not layers or len(layers) != config.num_hidden_layers or config.hidden_act != "silu"
                or type(target.model.model.norm) not in (LlamaRMSNorm, TorchRMSNorm)
                or any(type(layer) is not LlamaDecoderLayer for layer in layers)
                or any(type(m) not in supported for m in layers.modules())):
            raise ValueError("CPU graph requires standard Llama decoder layers")
        if target.dtype != torch.float32 or any(
            p.device.type != "cpu" or p.dtype != torch.float32 or p.requires_grad for p in target.model.parameters()
        ):
            raise ValueError("CPU graph requires frozen float32 CPU weights")
        if any(module.training for module in target.model.modules()):
            raise ValueError("CPU graph requires an eval model")
        super().__init__(target.model, target.tokenizer, device=target.device, record_hidden=target.record_hidden)
        self.eos_token_ids = target.eos_token_ids
        self._lock = threading.RLock()
        self._closed = False
        self._modules = tuple(self.model.modules())
        self._forwards = {type(m): type(m).forward for m in self._modules}
        self._depth = len(layers)
        self._bind_model()
        self._versions = tuple(
            (module, registry, name, t, None if t.is_inference() else t._version)
            for module in self._modules
            for registry in ("_parameters", "_buffers")
            for name, t in getattr(module, registry).items() if t is not None
        )
        self._check_ready()
        self._positions = torch.arange(min(1024, self.context_limit), device="cpu")
        self._graph = self._prepare()
        self.setup_ms = (time.perf_counter() - started) * 1000

    def _check_ready(self):
        if self._closed:
            raise RuntimeError("CPU graph target is closed")
        self._check_model()
        if self.model.model.embed_tokens.max_norm is not None:
            raise ValueError("CPU graph requires max_norm=None because lookup can change embedding weights")
        if any(
            getattr(module, registry).get(name) is not t  # Same storage can have a new version counter.
            or (version is not None and t._version != version)
            for module, registry, name, t, version in self._versions
        ):
            raise ValueError("model weights changed; prepare a new CPU graph")
        if (not self._native_cpu_llama() or self.model.config._attn_implementation != "eager"
                or torch.is_autocast_enabled("cpu") or self.model.config.num_hidden_layers != self._depth
                or any(cls.forward is not fn for cls, fn in self._forwards.items())
                or any(layer.self_attn.layer_idx != i for i, layer in enumerate(self.model.model.layers))):
            raise ValueError("CPU graph requires unchanged float32 eager inference")
        if (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks or any(
            m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
            or m._compiled_call_impl is not None for m in self._modules
        )):
            raise ValueError("CPU graph does not support forward hooks or overrides")

    def _bias(self, positions, length):
        blocked = self._positions[:length] > positions.view(-1, 1)
        return torch.zeros_like(blocked, dtype=torch.float32).masked_fill_(
            blocked, torch.finfo(torch.float32).min
        )[None, None]

    def _prepare(self):
        model = self.model.model

        def run(hidden, cos, sin, mask, past):
            cache = _LayerCache(past)
            for layer in model.layers:
                hidden = layer(hidden, attention_mask=mask, past_key_values=cache,
                               position_embeddings=(cos, sin), use_cache=True)
            return model.norm(hidden), tuple(cache.updated)

        positions = self._positions[None, 2:4]
        hidden = model.embed_tokens(torch.zeros_like(positions))
        config = self.model.config
        shape = (1, config.num_key_value_heads, 2, config.head_dim)
        past = tuple(hidden.new_zeros(shape) for _ in range(2 * len(model.layers)))
        inputs = (hidden, *model.rotary_emb(hidden, positions), self._bias(positions, 4), past)
        graph = torch.jit.trace(run, inputs, check_trace=False)
        expected, cache = run(*inputs)
        for _ in range(2):
            actual, updated = graph(*inputs)
            if not torch.equal(actual, expected) or any(
                not torch.equal(a, b) for a, b in zip(updated, cache, strict=True)
            ):
                raise RuntimeError("CPU graph did not match eager layers")
        return graph

    def _replay_fallback(self, state, size, mask, *, last_logits_only=False) -> str | None:
        if last_logits_only:
            return "last_logits_only"
        cache = state.cache if state is not None else None
        if type(cache) is not DynamicCache or cache.offloading:
            return "cache"
        if size > 16:
            return "width"
        if not 0 < state.seq_len <= len(self._positions) - size:
            return "context"
        if mask is not None and mask.ndim != 4:
            return "mask"
        if len(cache.layers) != self._depth:
            return "cache_depth"
        if (DynamicCache.update is not _DYNAMIC_CACHE_UPDATE or "update" in vars(cache)
                or DynamicLayer.update is not _DYNAMIC_LAYER_UPDATE
                or any(type(layer) is not DynamicLayer or "update" in vars(layer) for layer in cache.layers)):
            return "cache_update"
        return None

    def _run_model(self, state, *, last_logits_only=False, **kwargs):
        with self._lock:
            self._check_ready()
            ids = kwargs["input_ids"]
            size = ids.size(1)
            try:
                mask = kwargs.get("attention_mask")
                model = self.model.model
                if self._replay_fallback(state, size, mask, last_logits_only=last_logits_only) is not None:
                    if not self.record_hidden:
                        return super()._run_model(state, last_logits_only=last_logits_only, **kwargs)
                    cache = state.cache if state is not None else None
                    out = model(past_key_values=cache, use_cache=state is not None,
                                output_hidden_states=False, **kwargs)  # Avoid persistent hidden-state hooks.
                    if state is not None:
                        state.cache = out.past_key_values
                    hidden = out.last_hidden_state
                    self.last_hidden_block = hidden[0].detach()
                    return self.model.lm_head(hidden[:, -1:] if last_logits_only else hidden)[0]
                cache = state.cache
                start = state.seq_len
                positions = kwargs.get("position_ids")
                if positions is None:
                    positions = self._positions[None, start:start + size]
                    mask = self._bias(positions, start + size)
                hidden = model.embed_tokens(ids)
                cos, sin = model.rotary_emb(hidden, positions)
                past = tuple(tensor for layer in cache.layers for tensor in (layer.keys, layer.values))
                hidden, updated = self._graph(hidden, cos, sin, mask, past)
                scores = self.model.lm_head(hidden)[0]
                for i, layer in enumerate(cache.layers):
                    layer.keys, layer.values = updated[2 * i:2 * i + 2]
                if self.record_hidden:
                    self.last_hidden_block = hidden[0].detach()
                return scores
            except BaseException:
                if state is not None:
                    state._failed = True
                self.last_hidden_block = None
                raise

    def close(self):
        with self._lock:
            self._closed = True
            self._graph = None
            self._modules = ()
            self._versions = ()
            self.last_hidden_block = None
            self._release_model()
