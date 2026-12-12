from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace

import numpy as np

from benchmarks.timing import Method, measure_methods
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


def draft_budget(samples: list[dict], proposal_rounds: list[int], seed: int = 17) -> dict:
    counts = defaultdict(Counter)
    for row in samples:
        counts[row["method"]][row["repeat"], row.get("prompt_index")] += 1
    expected = counts.get("perfect_draft")
    if not expected or not set(BASELINES).issubset(counts) or any(group != expected for group in counts.values()):
        raise ValueError("headroom needs paired samples for every control and the perfect draft")
    controls = (*BASELINES, *sorted(counts.keys() - {*BASELINES, "perfect_draft"}))
    repeats = sorted({row["repeat"] for row in samples})
    means = {
        name: np.array([
            np.mean([row["latency_ms"] for row in samples if row["method"] == name and row["repeat"] == repeat])
            for repeat in repeats
        ]) for name in (*controls, "perfect_draft")
    }
    fastest = min(controls, key=lambda name: means[name].mean())
    indices = np.random.default_rng(seed).integers(0, len(repeats), size=(2_000, len(repeats)))
    baseline = np.min([means[name][indices].mean(axis=1) for name in controls], axis=0)
    perfect = means["perfect_draft"][indices].mean(axis=1)
    extra_ms = float(means[fastest].mean() - means["perfect_draft"].mean())
    rounds = float(np.mean(proposal_rounds))
    interval = np.quantile(baseline - perfect, [0.025, 0.975])
    return {
        "fastest_baseline": fastest,
        "perfect_speedup": float(means[fastest].mean() / means["perfect_draft"].mean()),
        "ci95_perfect_speedup": np.quantile(baseline / perfect, [0.025, 0.975]).tolist(),
        "extra_draft_ms_per_request": extra_ms,
        "ci95_extra_draft_ms_per_request": interval.tolist(),
        "mean_proposal_rounds": rounds,
        "extra_draft_ms_per_round": extra_ms / rounds if rounds else None,
        "ci95_extra_draft_ms_per_round": (interval / rounds).tolist() if rounds else None,
    }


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


def measure_headroom(
    baselines: dict[str, Method], prompts: list[list[int]], target: TargetModel,
    config: DecodeConfig, warmup: int = 2, repeats: int = 10, seed: int = 17,
) -> dict:
    if "perfect_draft" in baselines:
        raise ValueError("perfect_draft is reserved for the headroom diagnostic")
    config.validate()
    if not set(BASELINES).issubset(baselines) or config.mode != "exact" or config.draft_len < 1:
        raise ValueError("headroom needs the three target-only baselines, exact mode, and draft_len >= 1")
    diagnostic_config = replace(config, allowed_lanes=[PrecomputedDrafter.name])
    with ExitStack() as stack:
        engines = {}
        proposals = {}
        bounds = {}

        def prepare(index, continuation):
            prompt = prompts[index]
            bounds[index] = _round_bounds(prompt, continuation, config.draft_len)
            key = tuple(prompt)
            if key not in engines:
                drafter = PrecomputedDrafter(prompt, continuation)
                engines[key] = stack.enter_context(DartEngine(target, drafter))

        def perfect(prompt):
            return engines[tuple(prompt)].generate(prompt, diagnostic_config)

        def check(name, index, output):
            if name != "perfect_draft":
                return
            if any(row.n_draft_proposed != row.n_draft_accepted for row in output.rounds):
                raise ValueError("perfect-draft diagnostic failed complete acceptance")
            widths = tuple(row.n_draft_proposed for row in output.rounds)
            if widths != proposals.setdefault(index, widths):
                raise ValueError(f"perfect-draft proposal widths changed on prompt {index}")

        timing = measure_methods(
            {**baselines, "perfect_draft": perfect}, prompts, target.device,
            warmup=warmup, repeats=repeats, seed=seed, on_reference=prepare, check_output=check,
        )
    rounds = [sum(width > 0 for width in proposals[i]) for i in range(len(prompts))]
    return {
        "scope": "offline perfect-draft diagnostic; not deployable performance",
        "excluded_cost": "precomputing correct continuations; replay lookup and verification remain timed",
        "budget_scope": "additional drafting time that could fit before losing to the fastest baseline, assuming perfect acceptance",
        "round_bound_scope": "verification after prefill at draft_len, with copy_only limited to IDs in the prompt or earlier output",
        "draft_len": config.draft_len, "timing": timing,
        "budget": draft_budget(timing["samples"], rounds, seed),
        "per_prompt": [
            {"prompt_index": index, "round_lower_bounds": bounds[index],
             **draft_budget([row for row in timing["samples"] if row["prompt_index"] == index], [count], seed)}
            for index, count in enumerate(rounds)
        ],
    }
