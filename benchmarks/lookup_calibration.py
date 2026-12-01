from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch

from benchmarks.timing import synchronize
from dart.drafters.adaptive_lookup import lookup_cost_tables
from dart.models.target import TargetModel
from dart.verification.tree_verify import DraftTree, verify_tree_greedy


def _validate_options(repeats: int, seed: int) -> None:
    if type(repeats) is not int or not 1 <= repeats <= 100 or type(seed) is not int or seed < 0:
        raise ValueError("use 1 to 100 repeats and a nonnegative seed")


def _calibration_shapes(draft, block_rows, correction, bonus, outcome):
    accepting = outcome != "reject"
    block = [correction, *(t for t in draft if t != bonus)] if accepting else draft
    arms = [("block_costs", DraftTree.chain(block[:n]), int(accepting and n > 0)) for n in range(block_rows)]
    for n in range(2, 16):
        roots = draft[:n - 1] if accepting else draft[:n]
        row = 0
        if accepting:
            row = n if outcome == "accept-last" else 1  # Row zero belongs to the pending token.
            roots.insert(row - 1, correction)
        arms.append(("tree_costs", DraftTree(roots, [-1] * n), row))
    return arms


@torch.inference_mode()
def measure_lookup_costs(target: TargetModel, prompt_ids: Sequence[int], *, repeats: int = 3,
                         seed: int = 17, outcome: str = "reject") -> dict[str, dict[int, float]]:
    """Measure median verifier milliseconds at one prefix. Accept modes match one draft
    on nonempty shapes and place the matching root first or last in a sibling tree.
    """
    _validate_options(repeats, seed)
    if outcome not in ("reject", "accept-first", "accept-last"):
        raise ValueError("outcome must be reject, accept-first or accept-last")
    config = target.model.config
    if getattr(target, "uses_replay_cache", False) or config._attn_implementation != "eager":
        raise ValueError("lookup calibration requires eager attention")
    max_block_rows = 9  # The pending token and eight drafts form the longest path.
    limit = min(1024, config.max_position_embeddings)
    if not isinstance(prompt_ids, Sequence) or not 1 <= len(prompt_ids) <= limit - max_block_rows:
        raise ValueError(f"provide a nonempty prompt with {max_block_rows} free context positions")
    if any(type(token) is not int or not 0 <= token < config.vocab_size for token in prompt_ids):
        raise ValueError("prompt tokens must be integer IDs in the target vocabulary")
    eligible = [token for token in range(config.vocab_size) if token not in target.eos_token_ids]
    if len(eligible) < 15:
        raise ValueError("lookup calibration requires 15 distinct nonterminal draft tokens")

    prefix = len(prompt_ids)
    state, logits = target.prefill(list(prompt_ids))
    pending = int(logits.argmax().item())
    if pending in target.eos_token_ids:
        pending = eligible[0]
    correction = int(target.forward_block(state, [pending])[-1].argmax().item())
    bonus = None
    if outcome != "reject":
        if correction in target.eos_token_ids:
            target.crop(state, prefix)
            raise ValueError("accepted calibration needs a prompt with a nonterminal correction")
        bonus = int(target.forward_block(state, [correction])[-1].argmax().item())
    target.crop(state, prefix)
    candidates = [token for token in eligible if token != correction]
    if outcome == "reject" and len(candidates) < 15:
        raise ValueError("lookup calibration needs 15 draft tokens distinct from the correction")

    rng = Random(seed)
    draft = rng.sample(candidates, min(15, len(candidates)))  # Keep the same shape order across outcomes.
    arms = _calibration_shapes(draft, max_block_rows, correction, bonus, outcome)
    samples = {"block_costs": {}, "tree_costs": {}}
    for sweep in range(repeats + 1):
        rng.shuffle(arms)
        for kind, tree, row in arms:
            rows = 1 + len(tree)
            synchronize(target.device)
            start = perf_counter()
            result = verify_tree_greedy(target, state, pending, tree, compute_entropy=False)
            synchronize(target.device)
            elapsed = (perf_counter() - start) * 1000
            expected = [correction, bonus] if row else [correction]
            if (result.committed != expected or result.n_draft_accepted != int(row > 0) or result.hidden_index != row
                    or result.finished != (expected[-1] in target.eos_token_ids) or state.seq_len != prefix + len(expected)):
                raise ValueError(f"{kind} at {rows} rows disagreed with the single-token reference")
            target.crop(state, prefix)
            if sweep:  # The first pass warms every shape.
                samples[kind].setdefault(rows, []).append(elapsed)
    return lookup_cost_tables({k: {n: median(v) for n, v in sorted(curve.items())} for k, curve in samples.items()})


def run(args) -> int:
    from dart.presets import supra_config
    from dart.runtime.factory import build_engine

    _validate_options(args.repeats, args.seed)
    output = Path(args.out)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    text = Path(args.prompt_file).read_bytes().decode("utf-8-sig")
    config = supra_config(args.model, args.device, native_rms_norm=args.native_rms_norm)
    config["target"]["attn_implementation"] = "eager"  # Match the priced lookup preset.
    with build_engine(config) as engine:
        prompt_ids = engine.target.tokenizer.encode(text, add_special_tokens=True, truncation=False)
        start = perf_counter()
        costs = measure_lookup_costs(engine.target, prompt_ids, repeats=args.repeats, seed=args.seed, outcome=args.outcome)
        seconds = perf_counter() - start
    payload = json.dumps(costs, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(f"Measured 23 shapes ({args.outcome}) at {len(prompt_ids)} prompt tokens in {seconds:.2f}s. Wrote {output}")
    return 0
