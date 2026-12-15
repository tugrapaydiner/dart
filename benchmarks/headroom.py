from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
from math import inf, isfinite

import numpy as np

from benchmarks.timing import Method, measure_methods
from dart.drafters.adaptive_lookup import AdaptiveLookupDrafter, _History
from dart.models.target import TargetModel
from dart.runtime.engine import DartEngine
from dart.runtime.types import DecodeConfig

BASELINES = ("hf_greedy", "target_greedy", "target_only")


class PrecomputedDrafter:
    """Offline diagnostic only; continuation generation is excluded from timing."""

    name = "perfect_draft"
    requires_entropy = False

    def __init__(self, prompt: list[int], continuation: list[int]):
        self.prompt_len = len(prompt)
        self.sequence = list(prompt) + list(continuation)

    def propose(self, committed: list[int], max_tokens: int) -> list[int]:
        if len(committed) < self.prompt_len or committed != self.sequence[:len(committed)]:
            raise ValueError("precomputed continuation does not match the committed prefix")
        return self.sequence[len(committed):len(committed) + max(0, max_tokens)]

    def observe(self, result) -> None:
        pass


class CopyOnlyDrafter(PrecomputedDrafter):
    """Replay known IDs up to the next first occurrence, in any order."""

    name = "perfect_copy"

    def __init__(self, prompt: list[int], continuation: list[int]):
        super().__init__(prompt, continuation)
        seen = set(map(int, prompt))
        self._firsts = []
        for index, token in enumerate(map(int, continuation), self.prompt_len):
            if token not in seen:
                self._firsts.append(index)
                seen.add(token)
        self._firsts.append(len(self.sequence))

    def propose(self, committed: list[int], max_tokens: int) -> list[int]:
        start = len(committed)
        if start < len(self.sequence):
            stop = self._firsts[bisect_left(self._firsts, start)]
            max_tokens = min(max_tokens, stop - start)
        return super().propose(committed, max_tokens)


def draft_budget(
    samples: list[dict], proposal_rounds: list[int], seed: int = 17, *, copy_rounds: list[int] | None = None,
) -> dict:
    """Pass copy_rounds when perfect_copy is a second offline diagnostic."""
    counts = defaultdict(Counter)
    for row in samples:
        counts[row["method"]][row["repeat"], row.get("prompt_index")] += 1
    expected = counts.get("perfect_draft")
    required = {*BASELINES, "perfect_draft"}
    if copy_rounds is not None:
        required.add("perfect_copy")
    if not expected or not required.issubset(counts) or any(group != expected for group in counts.values()):
        raise ValueError("headroom needs paired samples for every control and diagnostic")
    controls = (*BASELINES, *sorted(counts.keys() - required))
    repeats = sorted({row["repeat"] for row in samples})
    means = {
        name: np.array([
            np.mean([row["latency_ms"] for row in samples if row["method"] == name and row["repeat"] == repeat])
            for repeat in repeats
        ]) for name in counts
    }
    fastest = min(controls, key=lambda name: means[name].mean())
    indices = np.random.default_rng(seed).integers(0, len(repeats), size=(2_000, len(repeats)))
    baseline = np.min([means[name][indices].mean(axis=1) for name in controls], axis=0)

    def budget(name, proposal_counts):
        perfect = means[name][indices].mean(axis=1)
        extra_ms = float(means[fastest].mean() - means[name].mean())
        rounds = float(np.mean(proposal_counts))
        interval = np.quantile(baseline - perfect, [0.025, 0.975])
        return {
            "fastest_baseline": fastest,
            "perfect_speedup": float(means[fastest].mean() / means[name].mean()),
            "ci95_perfect_speedup": np.quantile(baseline / perfect, [0.025, 0.975]).tolist(),
            "extra_draft_ms_per_request": extra_ms,
            "ci95_extra_draft_ms_per_request": interval.tolist(),
            "mean_proposal_rounds": rounds,
            "extra_draft_ms_per_round": extra_ms / rounds if rounds else None,
            "ci95_extra_draft_ms_per_round": (interval / rounds).tolist() if rounds else None,
        }

    result = budget("perfect_draft", proposal_rounds)
    if copy_rounds is not None:
        result["copy_only"] = budget("perfect_copy", copy_rounds)
    return result


def _expected_widths(
    prompt: list[int], continuation: list[int], draft_len: int, max_new_tokens: int, *, copy_only: bool,
) -> tuple[int, ...]:
    if draft_len < 0:
        raise ValueError("draft_len must be nonnegative")
    if len(continuation) > max_new_tokens:
        raise ValueError("reference exceeds max_new_tokens")
    known = set(map(int, prompt)) if copy_only else None
    widths = []
    start = 1  # Prefill produces the first token.
    while start < len(continuation):
        end = min(start + draft_len, len(continuation), max_new_tokens - 1)
        if known is not None:
            known.add(int(continuation[start - 1]))  # Only the verifier can add a new ID.
            for index in range(start, end):
                if int(continuation[index]) not in known:
                    end = index
                    break
        widths.append(end - start)
        start = end + 1
    return tuple(widths)


def _round_bounds(prompt: list[int], continuation: list[int], draft_len: int) -> dict[str, int]:
    """Minimum verification rounds with perfect foresight at the configured draft length."""
    remaining = max(0, len(continuation) - 1)  # Prefill produces the first token.
    capacity = draft_len + 1
    seen = set(map(int, prompt))
    tokens = map(int, continuation)
    if continuation:
        seen.add(next(tokens))
    rounds = slots = 0
    for token in tokens:
        if not slots:
            rounds += 1
            slots = capacity
        slots -= 1
        if token not in seen:
            slots = 0  # Only the verifier can introduce a new ID, ending this round.
            seen.add(token)
    return {"unrestricted": (remaining + draft_len) // capacity, "copy_only": rounds}


def _lookup_offers(drafter, history, output, start, depth, nodes):
    greedy = drafter._block[1]
    yield (greedy, 1), start + 1, greedy, False
    if depth <= 0:
        return
    for name, length, size, paths, price in drafter._priced_shapes(history, depth, nodes, True):
        rank = (history.cost_per_token(name, length, price), size + 1)
        if paths:
            matched = 0
            for path in paths:
                for index, token in enumerate(path, 1):
                    if token != output[start + index - 1]:
                        break
                    matched = max(matched, index)
        else:
            matched = int(output[start] in history.roots[:size])
        cost = price[matched] if isinstance(price, tuple) else price
        yield rank, start + matched + 1, cost, size > length


def lookup_headroom(
    drafter: AdaptiveLookupDrafter, prompt: list[int], continuation: list[int], config: DecodeConfig,
    *, eos_token_ids=None,
) -> dict:
    """Replay priced lookup against a complete reference, outside generation.

    Compare the policy with independent minima for verification cost and calls.
    Both minima use hindsight and exclude prefill and drafting. Costs use the
    supplied table's units. A total outside the float range is reported as null.
    """
    config.validate()
    eos = drafter._eos if eos_token_ids is None else frozenset(map(int, eos_token_ids))
    n = len(continuation)
    complete = n == config.max_new_tokens or (0 < n < config.max_new_tokens and continuation[-1] in eos)
    if not prompt or not complete or eos.intersection(continuation[:-1]) or config.mode != "exact":
        raise ValueError("lookup headroom requires a prompt and a complete exact reference")

    limit = min(15, config.max_tree_nodes)
    if config.allowed_lanes is not None and drafter.name not in config.allowed_lanes:
        limit = 0
    history = _History(eos, drafter._copy_depth, drafter._root_widths, track_pairs=drafter._track_pairs)
    if len(prompt) < drafter._max_history:
        for token in prompt:
            history.append(token)

    first = min(1, n)  # Prefill supplies the first output.
    linear = [(inf, n)] * (n + 1)
    trees = linear.copy()
    linear[first] = trees[first] = (0.0, 0)
    position, total, rounds, proposed = first, 0.0, 0, 0
    for start in range(first, n):
        depth = min(limit, config.draft_len, config.max_new_tokens - start - 1)
        if len(prompt) + start <= drafter._max_history:
            history.append(continuation[start - 1])
        else:
            depth = 0

        # At the same output offset all paths have the same confirmed history.
        offers = list(_lookup_offers(drafter, history, continuation, start, depth, limit))
        for _, end, cost, branched in offers:
            for bounds in (trees,) if branched else (linear, trees):
                price, calls = bounds[start]
                old_price, old_calls = bounds[end]
                bounds[end] = min(old_price, price + cost), min(old_calls, calls + 1)
        if position == start:
            (_, rows), position, charge, _ = min(offers, key=lambda offer: offer[0])
            total += charge
            rounds += 1
            proposed += rows - 1

    def minimum(bounds):
        price, calls = bounds[n]
        return {"min_cost": price if isfinite(price) else None, "min_rounds": calls}

    return {
        "policy": {"cost": total if isfinite(total) else None, "rounds": rounds, "draft_tokens_proposed": proposed},
        "linear": minimum(linear), "with_trees": minimum(trees),
    }


def measure_headroom(
    baselines: dict[str, Method], prompts: list[list[int]], target: TargetModel,
    config: DecodeConfig, warmup: int = 2, repeats: int = 10, seed: int = 17,
    *, include_copy_only: bool = False,
) -> dict:
    diagnostics = [PrecomputedDrafter]
    if include_copy_only:
        diagnostics.append(CopyOnlyDrafter)
    names = [cls.name for cls in diagnostics]
    for name in names:
        if name in baselines:
            raise ValueError(f"{name} is reserved for the headroom diagnostic")
    config.validate()
    if not set(BASELINES).issubset(baselines) or config.mode != "exact" or config.draft_len < 1:
        raise ValueError("headroom needs the three target-only baselines, exact mode, and draft_len >= 1")
    diagnostic_config = replace(config, allowed_lanes=names)
    block = getattr(target, "max_block_tokens", None)
    width = config.draft_len if block is None else min(config.draft_len, max(0, block - 1))
    with ExitStack() as stack:
        engines = {}
        proposals = {}
        bounds = {}

        def prepare(index, continuation):
            prompt = prompts[index]
            bounds[index] = _round_bounds(prompt, continuation, config.draft_len)
            for cls in diagnostics:
                proposals[cls.name, index] = _expected_widths(
                    prompt, continuation, width, config.max_new_tokens, copy_only=cls is CopyOnlyDrafter,
                )
                key = cls.name, tuple(prompt)
                if key not in engines:
                    engines[key] = stack.enter_context(DartEngine(target, cls(prompt, continuation)))

        def check(name, index, output):
            if name not in names:
                return
            if any(row.n_draft_proposed != row.n_draft_accepted for row in output.rounds):
                raise ValueError(f"perfect-draft diagnostic {name} failed complete acceptance")
            widths = tuple(row.n_draft_proposed for row in output.rounds)
            if widths != proposals[name, index]:
                raise ValueError(f"perfect-draft diagnostic {name} has incorrect proposal widths on prompt {index}")

        methods = dict(baselines)
        for name in names:
            methods[name] = lambda prompt, lane=name: engines[lane, tuple(prompt)].generate(prompt, diagnostic_config)
        timing = measure_methods(
            methods, prompts, target.device,
            warmup=warmup, repeats=repeats, seed=seed, on_reference=prepare, check_output=check,
        )

    def budget(samples, indices):
        rounds = {
            name: [sum(size > 0 for size in proposals[name, index]) for index in indices]
            for name in names
        }
        result = draft_budget(samples, rounds["perfect_draft"], seed, copy_rounds=rounds.get("perfect_copy"))
        if include_copy_only:
            for name, row in (("perfect_draft", result), ("perfect_copy", result["copy_only"])):
                row["mean_verification_rounds"] = float(np.mean([len(proposals[name, i]) for i in indices]))
        return result

    return {
        "scope": "offline perfect-draft diagnostic; not deployable performance",
        "excluded_cost": "precomputing correct continuations; replay lookup and verification remain timed",
        "budget_scope": "additional drafting time that could fit before losing to the fastest baseline, assuming perfect acceptance",
        "round_bound_scope": "verification after prefill at draft_len, with copy_only limited to IDs in the prompt or earlier output",
        "draft_len": config.draft_len, "timing": timing,
        "budget": budget(timing["samples"], range(len(prompts))),
        "per_prompt": [
            {"prompt_index": index, "round_lower_bounds": bounds[index],
             **budget([row for row in timing["samples"] if row["prompt_index"] == index], [index])}
            for index in range(len(prompts))
        ],
    }
