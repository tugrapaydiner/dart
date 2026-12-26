"""DART decode engine: the draft -> verify -> commit loop.

Modes (docs/design.md §2):

  * ``exact``          - greedy verification. Compare complete outputs with a
                         matching reference to check numerical equivalence.
  * ``exact_sampling`` - speculative sampling; the emitted distribution is
                         exactly the target's sampling distribution (see
                         verification/sampling.py).  Trace-level identity
                         with any particular baseline run is NOT claimed.
  * ``approx``         - greedy commits, but verification may be skipped
                         (``verify_every``); skipped drafts are committed
                         unverified and audited at the next verify round.
                         Metadata reports divergence and risk honestly -
                         modes are never silently mixed (docs/design.md §2.4).

Engine state invariant: ``pending_block`` holds the most recently
committed tokens whose KV entries have not been computed yet.  In exact
modes its length is always 1; approx mode grows it between verify rounds.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterable
from contextlib import ExitStack, closing
from dataclasses import replace
from functools import partial
from inspect import Parameter, getattr_static, signature, unwrap
from itertools import islice
from sys import maxsize
from typing import Callable, Optional

import torch

from dart.drafters.ar_draft import ARDrafter
from dart.drafters.base import Drafter, NullDrafter
from dart.drafters.compressed_kv import CompressedKVDrafter
from dart.kv.prefetch import SyncPrefetcher, ThreadPrefetcher
from dart.kv.residency import ResidencyStats, move_cache
from dart.models.target import (
    TargetModel,
    _greedy_token,
    _native_method,
    prefill_for_generation,
)
from dart.runtime.metrics import (
    DecodeMetrics,
    TraceLogger,
    gpu_memory_gb,
    output_hash,
    reset_gpu_memory_stats,
)
from dart.runtime.time_scheduler import CostTableScheduler, TimeScheduler
from dart.runtime.types import (
    DecodeConfig,
    DecodeState,
    GenerationOutput,
    RoundRecord,
    VerifyResult,
)
from dart.verification.block_verify import verify_block_greedy
from dart.verification.greedy import verify_greedy_reference
from dart.verification.sampling import _softmax_with_temperature, verify_block_sampling
from dart.verification.tree_verify import DraftTree, verify_tree_greedy

VerifyFn = Callable[..., VerifyResult]

_VERIFIERS: dict[str, VerifyFn] = {
    "block": verify_block_greedy,
    "reference": verify_greedy_reference,
    "tree": verify_tree_greedy,
}


def _park_cache(cache, ready):
    if ready is not None:
        ready.synchronize()  # The verifier may use a different stream.
    return move_cache(cache, "cpu", pin=True)


def _tree_keywords(propose) -> tuple[str, ...]:
    try:
        params = signature(propose, follow_wrapped=False).parameters
    except (TypeError, ValueError):
        return ()
    return tuple(name for name in ("max_nodes", "eos_token_ids") if name in params
                 and params[name].kind in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD))


def _draft_prefix(tokens: Iterable[int], budget: int) -> list[int]:
    if type(tokens) is list:
        return tokens[:budget]
    return list(islice(tokens, min(budget, maxsize)))


class DartEngine:
    """Single-sequence DART engine (batch 1).

    Two construction styles:
      * single lane:   DartEngine(target, drafter=some_drafter)
      * scheduled:     DartEngine(target, lanes={...}, scheduler=...)
        where lanes maps lane name -> Drafter and the scheduler picks a
        lane every round (docs/design.md §10).

    ``verifier`` is the default; a scheduler action may name another verifier
    for one round. All verifiers share the pending-token cache contract.
    """

    def __init__(
        self,
        target: TargetModel,
        drafter: Optional[Drafter] = None,
        verifier: str = "block",
        trace_path: Optional[str] = None,
        lanes: Optional[dict[str, Drafter]] = None,
        scheduler=None,
        default_decode_config: Optional[DecodeConfig] = None,
        *,
        owns_target: bool = False,
        owns_drafters: bool = False,
    ) -> None:
        if type(owns_target) is not bool or type(owns_drafters) is not bool:
            raise ValueError("owns_target and owns_drafters must be booleans")
        self.target = target
        self._owns_target = owns_target
        self._owns_drafters = owns_drafters
        self._closed = False
        self._target_closed = False
        # Decode defaults captured from a YAML config (mode, residency, draft
        # sizing, ...) so from_config(...).generate(prompt) honors the file.
        self.default_decode_config = default_decode_config
        if (lanes is None) != (scheduler is None):
            raise ValueError("lanes and scheduler must be provided together")
        if lanes is not None and drafter is not None:
            raise ValueError("pass either a single drafter or lanes+scheduler")
        self.lanes = lanes
        self.scheduler = scheduler
        self._null = NullDrafter()
        self.drafter: Drafter = drafter if drafter is not None else self._null
        if verifier not in _VERIFIERS:
            raise ValueError(f"unknown verifier {verifier!r}; use {list(_VERIFIERS)}")
        self.verify: VerifyFn = _VERIFIERS[verifier]
        self.verifier_name = verifier
        self.trace = TraceLogger(trace_path)

    def close(self) -> None:
        """Close tracing and owned resources; borrowed ones remain usable.

        Every owned resource is closed even if an earlier one fails.
        """
        if self._owns_target or self._owns_drafters:
            self._closed = True
        with ExitStack() as stack:
            if self._owns_drafters:
                for drafter in self._all_drafters():
                    close = getattr(drafter, "close", None)
                    if close is not None:
                        stack.callback(close)
            stack.callback(self._close_target)
            stack.callback(self.trace.close)

    def _close_target(self) -> None:
        if self._owns_target and not self._target_closed:
            close = getattr(self.target, "close", None)
            if close is not None:
                close()
            self._target_closed = True

    def __enter__(self) -> "DartEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, path: str) -> "DartEngine":
        """Build an engine from a YAML config (docs/design.md §11)."""
        from dart.runtime.factory import engine_from_yaml

        return engine_from_yaml(path)

    def _all_drafters(self) -> list[Drafter]:
        if self.lanes is None:
            return [self.drafter]
        return list({id(d): d for d in self.lanes.values()}.values())  # Lane aliases share one lifecycle.

    def _synchronize_round(self) -> None:
        if torch.device(self.target.device).type == "cuda":
            torch.cuda.current_stream(self.target.device).synchronize()  # Includes work joined to this stream.

    @staticmethod
    def _gpu_free_gb(device: str | torch.device | None = None) -> float:
        if device is not None and torch.device(device).type != "cuda":
            return float("inf")
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(device)
            return free / 1e9
        return float("inf")  # CPU hosts: memory is not the binding constraint

    @staticmethod
    def _drafter_kv_gb(drafter: Drafter) -> float:
        """Compressed-KV footprint of a lane in GB, or 0.0 if it has none.

        Drives both the bandit's memory term and the gpu_kv_gb metadata
        field; lanes without a quantized cache (n-gram, diffusion, ...)
        report 0.0.
        """
        if not hasattr(drafter, "kv_stats"):
            return 0.0
        st = drafter.kv_stats()
        return st.get("logical_compressed_bytes", 0) / 1e9 if st else 0.0

    def _chain_only_lanes(self, allowed: set[str]) -> frozenset[str]:
        for method, native in ((self._round_drafts, _ROUND_DRAFTS), (self._resolve_verifier, _RESOLVE_VERIFIER)):
            if not _native_method(getattr(method, "_profiled_method", method), self, native):
                return frozenset()
        if self._propose is not _PROPOSE:
            return frozenset()
        for name, native in (("block", verify_block_greedy), ("tree", verify_tree_greedy)):
            if (self.verify if name == self.verifier_name else _VERIFIERS[name]) is not native:
                return frozenset()

        plain = set()
        for name in allowed:
            drafter = self.lanes[name]
            cls = type(drafter)
            if (cls.__getattribute__ is object.__getattribute__ and not hasattr(cls, "__getattr__")
                    and getattr_static(cls, "propose_tree", None) is None and not hasattr(drafter, "propose_tree")):
                plain.add(name)
        return frozenset(plain)

    def _pick_lane(
        self, config: DecodeConfig, prompt_len: int, generated_len: int,
        entropy_ewma: float = 0.0,
        max_draft_tokens: int | None = None,
    ):
        """Return (drafter, draft budget, verifier, lane key) for this round."""
        allowed = set(config.allowed_lanes) if config.allowed_lanes is not None else None
        if self.scheduler is None:
            d = self.drafter
            # Honor allowed_lanes: a disallowed single drafter -> target-only step.
            if allowed is not None and d.name not in allowed and d.name != "target_only":
                return self._null, 0, self.verifier_name, self._null.name
            n = config.canvas_len if getattr(d, "uses_canvas", False) else config.draft_len
            return d, n, self.verifier_name, d.name
        allowed = set(self.lanes) if allowed is None else allowed.intersection(self.lanes)
        free_gb = float("inf")
        if type(self.scheduler).__dict__.get("requires_free_memory") is not False:  # Subclasses opt out themselves.
            free_gb = self._gpu_free_gb(self.target.device)
        s = DecodeState(
            context_len=prompt_len + generated_len,
            generated_len=generated_len,
            gpu_free_gb=free_gb,
            batch_size=1,
            prompt_kind=config.prompt_kind,
            exact_required=(config.mode == "exact"),
            entropy_ewma=entropy_ewma,
            acceptance_ewma=dict(self.scheduler.acceptance_ewma),
            kv_transfer_ms=0.0,
            target_step_ms=0.0,
            max_draft_tokens=max_draft_tokens,
            max_tree_nodes=config.max_tree_nodes,
            default_verifier=self.verifier_name,
        )
        if isinstance(self.scheduler, CostTableScheduler) and len(self.scheduler.verifiers or ()) == 2:
            s.chain_only_lanes = self._chain_only_lanes(allowed)
        action = self.scheduler.choose_action(s, allowed=allowed)
        d = self.lanes.get(action.lane, self._null)
        n = action.canvas_len if action.canvas_len > 0 else action.draft_len
        lane = action.lane if action.lane in self.lanes else self._null.name  # Report actual fallbacks.
        return d, n, action.verifier or self.verifier_name, lane

    def _check_round_verifier(self, verifier: str, config: DecodeConfig) -> None:
        """Reject a round's verifier before it drafts or touches request state."""
        if verifier not in _VERIFIERS:
            raise ValueError(f"unknown verifier {verifier!r}; use {list(_VERIFIERS)}")
        if verifier == "block" or verifier == self.verifier_name:
            return  # Checked once at admission.
        if config.mode != "exact":
            raise ValueError(f"the {verifier} verifier requires exact mode")
        if getattr(self.target, "uses_replay_cache", False):
            raise ValueError("static and CUDA replay targets support block verification only")

    def _seed_drafters(self, seed: int) -> None:
        """Give each drafter its own stream derived from the request seed."""
        seeds = torch.Generator().manual_seed(seed)
        for drafter in self._all_drafters():
            drafter_seed = int(torch.randint(2**62, (), generator=seeds))  # Drawn for every lane so seeds stay stable.
            seed_request = getattr(drafter, "seed_request", None)
            if seed_request is not None:
                seed_request(drafter_seed)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _propose(drafter: Drafter, committed: list[int], budget: int, sampling: bool):
        """Returns (draft_tokens, draft_probs_or_None).

        q-distributions are only meaningful (and only requested) in
        sampling mode; greedy modes always use the drafter's argmax
        proposals so exact greedy acceptance is not diluted.
        """
        if budget <= 0:
            return [], None
        if sampling and hasattr(drafter, "propose_with_probs"):
            drafts, probs = drafter.propose_with_probs(committed, budget)
        else:
            drafts, probs = drafter.propose(committed, budget), None
        return _draft_prefix(drafts, budget), probs

    def _check_request(self, config: DecodeConfig) -> None:
        """Reject mode, verifier and residency combinations before any execution."""
        replay = getattr(self.target, "uses_replay_cache", False)
        if replay and (config.mode != "exact" or self.verifier_name != "block" or config.full_kv_residency != "gpu"):
            raise ValueError("CUDA replay requires exact mode, block verification and resident GPU KV")
        if replay and any(name != "block" for name in getattr(self.scheduler, "verifiers", None) or ()):
            raise ValueError("static and CUDA replay targets support block verification only")
        if getattr(self.scheduler, "requires_round_timing", False) and (
            config.mode != "exact" or config.full_kv_residency != "gpu"
        ):
            raise ValueError("time scheduling requires exact mode and resident target KV")
        if self.verifier_name == "tree" and config.mode != "exact":
            raise ValueError(
                "the tree verifier supports exact (greedy) mode only; "
                "use verifier='block' for sampling/approx"
            )

    def _resolve_verifier(self, name: str, needs_entropy: bool) -> VerifyFn:
        fn = self.verify if name == self.verifier_name else _VERIFIERS[name]
        if not needs_entropy and unwrap(fn) in (verify_block_greedy, unwrap(verify_tree_greedy)):
            fn = partial(fn, compute_entropy=False)
        return fn

    def _round_drafts(self, drafter, committed, per_round, verifier, sampling, config, tree_limits=None, *,
                      verified_state=None):
        """Return (drafts, draft_probs) for one round, clamped to its budget."""
        if verified_state is not None and (verifier != "tree" or not hasattr(drafter, "propose_tree")):
            width = min(per_round, config.max_tree_nodes) if verifier == "tree" else per_round
            drafter._reuse_verified_prefix(verified_state, committed, width)
        if verifier != "tree":
            return self._propose(drafter, committed, per_round, sampling)
        # Tree-capable drafters propose several candidate branches;
        # plain drafters degrade to a chain, for which tree and
        # block verification coincide decision-for-decision.
        per_round = min(per_round, config.max_tree_nodes)  # No retained path can exceed the node cap.
        if per_round <= 0:
            return DraftTree.chain([]), None
        if hasattr(drafter, "propose_tree"):
            propose = drafter.propose_tree
            method = getattr(propose, "__func__", propose)
            if tree_limits is None:
                tree_limits = {}
            cached = tree_limits.get(id(drafter))
            if cached is None or cached[0] is not method:
                cached = (method, _tree_keywords(propose))
                tree_limits[id(drafter)] = cached
            options = {}
            if "max_nodes" in cached[1]:
                options["max_nodes"] = config.max_tree_nodes
            if "eos_token_ids" in cached[1]:
                options["eos_token_ids"] = frozenset(self.target.eos_token_ids)
            drafts = propose(committed, per_round, **options)
            if type(drafts) is DraftTree:
                return drafts.truncate(per_round, max_nodes=config.max_tree_nodes), None
            if isinstance(drafts, DraftTree):
                return drafts.truncate(per_round).limit(config.max_tree_nodes), None  # Keep subclass hooks.
        else:
            drafts = drafter.propose(committed, per_round)
        return DraftTree.chain(_draft_prefix(drafts, per_round)), None

    def _output(self, config, metrics, run_id, start, target, generated, rounds, *, unverified_tokens=0,
                divergence_total=0, trailing_unverified=0, res_stats=None, kv_gb=0.0) -> GenerationOutput:
        """Build the request's output and metadata; zero-output requests use the defaults."""
        sampling = config.mode == "exact_sampling"
        if config.mode == "exact":
            greedy_verified = True
        elif config.mode == "approx":
            greedy_verified = divergence_total == 0 and trailing_unverified == 0
        else:
            greedy_verified = False
        metrics.tokens_generated = len(generated)
        metrics.wall_time_ms = (time.perf_counter() - start) * 1000.0
        metrics.gpu_peak_gb = gpu_memory_gb(self.target.device)
        text = (
            self.target.tokenizer.decode(generated, skip_special_tokens=False)
            if self.target.tokenizer is not None
            else None
        )
        metadata = metrics.to_metadata(
            run_id=run_id,
            verifier=("sampling" if sampling else self.verifier_name),
            exact_greedy_equivalent=None,  # No reference generation was run.
            greedy_verified=greedy_verified,
            output_hash=output_hash(generated),
            finished_eos=bool(generated and generated[-1] in self.target.eos_token_ids),
            gpu_kv_gb=round(kv_gb, 6),
            full_kv_residency=config.full_kv_residency,
            tokens_verified=max(0, len(generated) - unverified_tokens),
            gpu_memory_scope="process allocations on target device",
            gpu_memory_device=str(self.target.device) if torch.device(self.target.device).type == "cuda" else None,
        )
        if config.full_kv_residency == "cpu_pinned":
            res_stats = res_stats or ResidencyStats()
            metadata["kv_residency_moves"] = res_stats.moved_tensors
            metadata["kv_residency_moved_mb"] = round(res_stats.moved_bytes / 1e6, 3)
        if getattr(target, "uses_replay_cache", False):
            metadata["cache_capacity"] = target.capacity
            sizes = getattr(target, "replay_block_sizes", None)
            if sizes is not None and len(sizes) != target.max_block_tokens:
                metadata["replay_block_sizes"] = list(sizes)
        if sampling:
            metadata["distribution_exact"] = True
            metadata["temperature"] = config.temperature
            metadata["seed"] = config.seed
        if config.mode == "approx":
            metadata["verify_skip_policy"] = {"verify_every": config.verify_every}
            metadata["unverified_tokens"] = unverified_tokens
            metadata["trailing_unverified"] = trailing_unverified
            metadata["pending_divergence"] = divergence_total
            metadata["quality_risk"] = bool(
                unverified_tokens and (divergence_total or trailing_unverified)
            )
        return GenerationOutput(token_ids=generated, text=text, metadata=metadata, rounds=rounds)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor | str,
        config: Optional[DecodeConfig] = None,
    ) -> GenerationOutput:
        with ExitStack() as cleanup:
            return self._generate(prompt_ids, config, cleanup)

    def _generate(self, prompt_ids, config, cleanup: ExitStack, *, prefix=None) -> GenerationOutput:
        if self._closed:
            raise RuntimeError("engine is closed")
        # Accept a text prompt (docs/design.md §11) when a tokenizer exists.
        if isinstance(prompt_ids, str):
            if self.target.tokenizer is None:
                raise ValueError("text prompt requires a tokenizer; pass token ids")
            prompt_ids = self.target.tokenizer.encode(prompt_ids)
        config = config or self.default_decode_config or DecodeConfig()
        config.validate()
        self._check_request(config)
        timed_scheduler = getattr(self.scheduler, "requires_round_timing", False)
        sampling = config.mode == "exact_sampling"
        scheduler_entropy = self.scheduler is not None and bool(getattr(self.scheduler, "requires_entropy", True))
        generator = None
        verify_fns: dict[tuple[str, bool], VerifyFn] = {}
        tree_limits: dict[int, tuple[object, tuple[str, ...]]] = {}
        if sampling:
            generator = torch.Generator(device=self.target.device)
            generator.manual_seed(config.seed if config.seed is not None else 0)
            sampling_fn: VerifyFn = partial(
                verify_block_sampling,
                generator=generator,
                temperature=config.temperature,
            )

        def verifier_fn(name: str, drafter: Drafter) -> VerifyFn:
            if sampling:
                return sampling_fn
            needs_entropy = scheduler_entropy or bool(getattr(drafter, "requires_entropy", True)) or any(
                hasattr(other, "after_verify") and getattr(other, "requires_entropy", True)
                for other in self._all_drafters()
            )
            key = (name, needs_entropy)  # A lane switch can change which feedback is needed.
            if key not in verify_fns:
                verify_fns[key] = self._resolve_verifier(name, needs_entropy)
            return verify_fns[key]

        run_id = uuid.uuid4().hex[:12]
        metrics = DecodeMetrics(
            mode=config.mode,
            target_model=config.target_model
            or getattr(self.target.model.config, "name_or_path", "")
            or type(self.target.model).__name__,
        )
        reset_gpu_memory_stats(self.target.device)  # Reset this device's process peak.
        t_start = time.perf_counter()

        if isinstance(prompt_ids, torch.Tensor):
            if prompt_ids.ndim == 2 and prompt_ids.size(0) == 1:
                prompt_ids = prompt_ids.squeeze(0)
            if prompt_ids.ndim != 1:
                raise ValueError(f"expected [T] or [1, T] token ids, got {tuple(prompt_ids.shape)}")
        else:
            prompt_ids = list(prompt_ids)
        prompt_len = len(prompt_ids)
        for_request = getattr(self.target, "for_request", None)  # Capacity buckets pick a target per request.
        target = self.target if for_request is None else for_request(prompt_len, config.max_new_tokens)
        target.validate_generation(prompt_len, config.max_new_tokens)
        prompt = prompt_ids.long().tolist() if isinstance(prompt_ids, torch.Tensor) else prompt_ids
        if self.scheduler is not None and hasattr(self.scheduler, "reset"):
            self.scheduler.reset()  # Zero-output and failed prefills start a new request too.
        if config.max_new_tokens == 0:
            target.validate_prompt(prompt)
            return self._output(config, metrics, run_id, t_start, target, [], [])
        if isinstance(self.scheduler, TimeScheduler):
            self.scheduler._bind_lane_caches(self.lanes)
        cleanup.callback(setattr, target, "last_hidden_block", None)
        for drafter in self._all_drafters():
            finish = getattr(drafter, "finish_request", None)
            if finish is not None:
                cleanup.callback(finish)
        node_limit = getattr(target, "max_tree_nodes", None)
        if node_limit is not None and config.max_tree_nodes > node_limit:
            config = replace(config, max_tree_nodes=node_limit)  # Keep the caller's settings intact.
        tree_nodes = config.max_tree_nodes if self.verifier_name == "tree" or self.scheduler is not None else 0
        if prefix is None:
            state, logits = prefill_for_generation(target, prompt, config.max_new_tokens, max_tree_nodes=tree_nodes)
        else:
            state, logits = cleanup.enter_context(prefix._prefill(target, prompt, config.max_new_tokens, tree_nodes))
        if config.seed is not None:
            self._seed_drafters(config.seed)
        for d in self._all_drafters():
            if hasattr(d, "after_prefill"):
                d.after_prefill()
        if sampling:
            probs = _softmax_with_temperature(logits, config.temperature)
            first = int(torch.multinomial(probs, 1, generator=generator).item())
        else:
            first = _greedy_token(logits, torch.argmax)

        generated: list[int] = [first]
        pending_block: list[int] = [first]
        finished = first in self.target.eos_token_ids
        rounds: list[RoundRecord] = []
        unverified_tokens = 0
        divergence_total = 0
        round_idx = 0

        # KV residency (docs/design.md §9.2): in cpu_pinned mode the full
        # verifier KV is parked in (pinned) host memory between rounds and
        # staged back to the device per verify pass.  On CPU-only hosts /
        # CPU targets every move is a no-op, so this is correct everywhere
        # and only does real transfers on a GPU target.  Drafters keep their
        # own caches, so parking `state` between rounds is always safe.
        park_kv = config.full_kv_residency == "cpu_pinned"
        # ThreadPrefetcher overlaps the host-offload with the next round's
        # drafting; SyncPrefetcher is the no-overlap reference.
        with closing(ThreadPrefetcher() if park_kv else SyncPrefetcher()) as prefetcher:
            res_stats = ResidencyStats()
            pending_park = None  # in-flight offload of the verifier KV to host
            # Running predictive-entropy EWMA from verify rounds; gates draft
            # length in the scheduler (docs/design.md §10).  Seeded
            # from the prompt's last-token distribution.
            ent_ewma = 0.0
            if not finished and len(generated) < config.max_new_tokens:
                if scheduler_entropy and not sampling:
                    d0 = torch.softmax(logits.float(), dim=-1)
                    ent_ewma = float(-(d0 * d0.clamp_min(1e-12).log()).sum())
                if timed_scheduler:
                    self._synchronize_round()

            while not finished and len(generated) < config.max_new_tokens:
                round_start = time.perf_counter() if timed_scheduler else 0.0
                budget = config.max_new_tokens - len(generated)
                max_draft = budget - 1  # Leave room for the verifier's token.
                max_block = getattr(target, "max_block_tokens", None)
                if max_block is not None:
                    max_draft = min(max_draft, max_block - len(pending_block))
                max_draft = max(0, max_draft)
                committed_seq = prompt + generated
                drafter, draft_len, verifier, lane = self._pick_lane(
                    config, len(prompt), len(generated), entropy_ewma=ent_ewma, max_draft_tokens=max_draft,
                )
                self._check_round_verifier(verifier, config)

                t0 = time.perf_counter()
                per_round = min(draft_len, max_draft)
                build_draft = self._round_drafts
                if ((type(drafter) is ARDrafter or (type(drafter) is CompressedKVDrafter and drafter._state is None))
                        and drafter.dm is target
                        and config.mode == "exact" and pending_park is None and self._propose is _PROPOSE
                        and _native_method(getattr(build_draft, "_profiled_method", build_draft), self, _ROUND_DRAFTS)):
                    build_draft = partial(build_draft, verified_state=state)
                drafts, draft_probs = build_draft(
                    drafter, committed_seq, per_round, verifier, sampling, config, tree_limits,
                )
                t1 = time.perf_counter()

                skip_verify = (
                    config.mode == "approx"
                    and config.verify_every > 1
                    and (round_idx % config.verify_every) != 0
                    and len(drafts) > 0
                )

                if skip_verify:
                    # Commit drafts WITHOUT any target forward.  They join the
                    # pending block and get audited at the next verify round.
                    kept: list[int] = []
                    for tok in drafts:
                        kept.append(int(tok))
                        if tok in self.target.eos_token_ids:
                            finished = True
                            break
                    generated.extend(kept)
                    pending_block.extend(kept)
                    unverified_tokens += len(kept)
                    rec = RoundRecord(
                        round_idx=round_idx, lane=lane,
                        n_draft_proposed=0, n_draft_accepted=0,
                        n_committed=len(kept),
                        draft_ms=(t1 - t0) * 1000.0, verify_ms=0.0, verifier="none",
                    )
                    self.trace.log_round(run_id, rec, kept)
                else:
                    if park_kv:
                        # Wait for the previous round's offload (overlapped with
                        # this round's drafting), then stage the KV back on-device.
                        if pending_park is not None:
                            parked = pending_park.wait()
                            res_stats.moved_tensors += parked.moved_tensors
                            res_stats.moved_bytes += parked.moved_bytes
                            pending_park = None
                        staged = move_cache(state.cache, self.target.device)
                        res_stats.moved_tensors += staged.moved_tensors
                        res_stats.moved_bytes += staged.moved_bytes
                    verify_fn = verifier_fn(verifier, drafter)
                    if sampling:
                        result = verify_fn(
                            target, state, pending_block, drafts,
                            draft_probs=draft_probs,
                        )
                    else:
                        result = verify_fn(target, state, pending_block, drafts)
                    t2 = time.perf_counter()

                    drafter.observe(result)
                    for other in self._all_drafters():
                        if other is not drafter and hasattr(other, "after_verify"):
                            other.after_verify(result)
                    if self.scheduler is not None and not timed_scheduler:
                        self.scheduler.observe(
                            lane, result,
                            draft_ms=(t1 - t0) * 1000.0,
                            verify_ms=(t2 - t1) * 1000.0,
                            kv_gb=self._drafter_kv_gb(drafter),
                        )
                    generated.extend(result.committed)
                    pending_block = [result.committed[-1]]
                    divergence_total += result.pending_divergence
                    ent_ewma = 0.7 * ent_ewma + 0.3 * result.entropy
                    finished = result.finished
                    rec = RoundRecord(
                        round_idx=round_idx, lane=lane,
                        n_draft_proposed=result.n_draft_proposed,
                        n_draft_accepted=result.n_draft_accepted,
                        n_committed=len(result.committed),
                        draft_ms=(t1 - t0) * 1000.0,
                        verify_ms=(t2 - t1) * 1000.0,
                        verifier="sampling" if sampling else verifier,
                    )
                    self.trace.log_round(run_id, rec, result.committed)
                    if park_kv and not finished and len(generated) < config.max_new_tokens:
                        ready = (torch.cuda.current_stream(target.device).record_event()
                                 if torch.device(target.device).type == "cuda" else None)
                        pending_park = prefetcher.prefetch(partial(_park_cache, state.cache, ready))

                rounds.append(rec)
                metrics.record_round(rec)
                round_idx += 1
                if timed_scheduler:
                    kv_gb = self._drafter_kv_gb(drafter)
                    self._synchronize_round()
                    self.scheduler.observe(
                        lane, result,
                        draft_ms=rec.draft_ms, verify_ms=rec.verify_ms, kv_gb=kv_gb,
                        round_ms=(time.perf_counter() - round_start) * 1000.0,
                    )  # Includes loop work; the feedback update itself is outside the timer.

            if pending_park is not None:  # drain the final in-flight offload
                parked = pending_park.wait()
                res_stats.moved_tensors += parked.moved_tensors
                res_stats.moved_bytes += parked.moved_bytes

        generated = generated[: config.max_new_tokens]
        kv_gb = max((self._drafter_kv_gb(d) for d in self._all_drafters()), default=0.0)
        return self._output(
            config, metrics, run_id, t_start, target, generated, rounds,
            unverified_tokens=unverified_tokens, divergence_total=divergence_total,
            trailing_unverified=max(0, len(pending_block) - 1), res_stats=res_stats, kv_gb=kv_gb,
        )


_ROUND_DRAFTS = DartEngine._round_drafts
_RESOLVE_VERIFIER = DartEngine._resolve_verifier
_PROPOSE = DartEngine._propose
