from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter

import torch

from benchmarks.timing import synchronize
from dart.drafters.adaptive_lookup import lookup_cost_tables, lookup_tree_template
from dart.models.target import TargetModel
from dart.verification.tree_verify import DraftTree, verify_tree_greedy


def _validate_options(repeats: int, seed: int, block_accepts: int | None) -> None:
    if type(repeats) is not int or not 1 <= repeats <= 100 or type(seed) is not int or seed < 0:
        raise ValueError("use 1 to 100 repeats and a nonnegative seed")
    if block_accepts is not None and (type(block_accepts) is not int or not 0 <= block_accepts <= 8):
        raise ValueError("block_accepts must be an integer from 0 to 8")


def _calibration_shapes(draft, block_rows, reference, block_accepts, outcome):
    accepting = outcome != "reject"
    block = reference[:block_accepts] + [t for t in draft if t != reference[block_accepts]]
    arms = []
    for n in range(block_rows):
        hits = min(n, block_accepts)
        arms.append(("block_costs", DraftTree.chain(block[:n]), hits, reference[:hits + 1]))
    for n in range(2, 16):
        roots = draft[:n - 1] if accepting else draft[:n]
        row = 0
        if accepting:
            row = n if outcome == "accept-last" else 1  # Row zero belongs to the pending token.
            roots.insert(row - 1, reference[0])
        arms.append(("tree_costs", DraftTree(roots, [-1] * n), row, reference[:1 + int(accepting)]))
    return arms


def _prepare_prefix(target, prompt_ids, matches, *, minimum_tokens, max_block_rows, packed_rows=0):
    config = target.model.config
    if getattr(target, "uses_replay_cache", False) or config._attn_implementation != "eager":
        raise ValueError("lookup calibration requires eager attention")
    limit = min(1024, config.max_position_embeddings)
    if getattr(target, "execution_backend", None) == "cpu_graph":
        max_block_rows = max(max_block_rows, packed_rows)  # Avoid timing an eager fallback for wide trees.
    if not isinstance(prompt_ids, Sequence) or not 1 <= len(prompt_ids) <= limit - max_block_rows:
        unit = "position" if max_block_rows == 1 else "positions"
        raise ValueError(f"provide a nonempty prompt with {max_block_rows} free context {unit}")
    if any(type(token) is not int or not 0 <= token < config.vocab_size for token in prompt_ids):
        raise ValueError("prompt tokens must be integer IDs in the target vocabulary")
    eligible = [token for token in range(config.vocab_size) if token not in target.eos_token_ids]
    if len(eligible) < minimum_tokens:
        raise ValueError(f"lookup calibration requires {minimum_tokens} distinct nonterminal draft tokens")

    prefix = len(prompt_ids)
    state, logits = target.prefill(list(prompt_ids))
    pending = int(logits.argmax().item())
    if pending in target.eos_token_ids:
        pending = eligible[0]
    correction = int(target.forward_block(state, [pending])[-1].argmax().item())
    reference = [correction]
    try:
        for _ in range(matches):
            if reference[-1] in target.eos_token_ids:
                raise ValueError("accepted calibration needs a nonterminal token at each requested match")
            reference.append(int(target.forward_block(state, [reference[-1]])[-1].argmax().item()))
    finally:
        target.crop(state, prefix)
    return state, pending, reference, eligible


def _measure(target, state, pending, arms, repeats, rng, *, paired=False):
    prefix = state.seq_len
    samples = {}
    for sweep in range(repeats + 1):
        if paired and sweep and sweep % 2 == 0:
            arms.reverse()  # Reverse the preceding timed pass.
        else:
            rng.shuffle(arms)
        for kind, tree, row, expected in arms:
            rows = 1 + len(tree)
            synchronize(target.device)
            start = perf_counter()
            result = verify_tree_greedy(target, state, pending, tree, compute_entropy=False)
            synchronize(target.device)
            elapsed = (perf_counter() - start) * 1000
            if (result.committed != expected or result.n_draft_accepted != len(expected) - 1 or result.hidden_index != row
                    or result.finished != (expected[-1] in target.eos_token_ids) or state.seq_len != prefix + len(expected)):
                raise ValueError(f"{kind} at {rows} rows disagreed with the single-token reference")
            target.crop(state, prefix)
            if sweep:  # The first pass warms every shape.
                samples.setdefault((kind, rows, row), []).append(elapsed)
    return {key: median(times) for key, times in sorted(samples.items())}


def _lookup_table(samples):
    costs = {"block_costs": {}, "tree_costs": {}}
    for (kind, rows, _), ms in samples.items():
        costs[kind][rows] = ms
    return lookup_cost_tables(costs)


@torch.inference_mode()
def measure_lookup_costs(target: TargetModel, prompt_ids: Sequence[int], *, repeats: int = 3, seed: int = 17,
                         outcome: str = "reject", block_accepts: int | None = None) -> dict[str, dict[int, float]]:
    """Measure median verifier milliseconds at one prefix. The outcome sets the matching
    sibling slot. Blocks match up to block_accepts tokens, defaulting to zero for reject
    and one for either accepting outcome.
    """
    _validate_options(repeats, seed, block_accepts)
    if outcome not in ("reject", "accept-first", "accept-last"):
        raise ValueError("outcome must be reject, accept-first or accept-last")
    accepting = int(outcome != "reject")
    if block_accepts is None:
        block_accepts = accepting
    state, pending, reference, eligible = _prepare_prefix(target, prompt_ids, max(block_accepts, accepting),
                                                           minimum_tokens=15, max_block_rows=9, packed_rows=16)
    candidates = [token for token in eligible if token != reference[0]]
    if outcome == "reject" and len(candidates) < 15:
        raise ValueError("lookup calibration needs 15 draft tokens distinct from the correction")
    rng = Random(seed)
    draft = rng.sample(candidates, min(15, len(candidates)))  # Keep the same shape order across outcomes.
    arms = _calibration_shapes(draft, 9, reference, block_accepts, outcome)
    return _lookup_table(_measure(target, state, pending, arms, repeats, rng))


def _tree_layout(parents, row):
    tree = lookup_tree_template(parents)
    if type(row) is not int or not 0 <= row <= len(tree):
        raise ValueError("the retained row must be zero or a packed node row")
    path = []
    while row:
        path.append(row - 1)
        row = tree.parent[row - 1] + 1
    return tree, path[::-1]


def _selected_trees(layouts, retained_row):
    if not isinstance(layouts, Sequence) or isinstance(layouts, (str, bytes)) or not layouts:
        raise ValueError("provide at least one packed tree layout")
    trees = {}
    for parents in layouts:
        tree, path = _tree_layout(parents, 0 if retained_row is None else retained_row)
        trees.setdefault(tuple(tree.parent), (tree, path))
    return trees


def _tree_arms(parents, tree, path, retained_row, reference, pool):
    children = {}
    for node, parent in enumerate(parents):
        children.setdefault(parent, []).append(node)
    stops = [(tree, path)]
    if retained_row is None:
        stops.extend(_tree_layout(parents, row) for row in range(1, len(tree) + 1))
    for candidate, path in stops:
        expected = reference[:len(path) + 1]
        following = dict(zip([-1, *path], expected, strict=True))
        for parent, siblings in children.items():
            correct = following.get(parent)
            others = (t for t in pool if t != correct)
            for node in siblings:
                token = correct if node in path else next(others, None)
                if token is None:
                    raise ValueError("too few distinct nonterminal tokens for the requested sibling outcome")
                candidate.tokens[node] = token
        row = path[-1] + 1 if path else 0
        yield parents, candidate, row, expected


def _block_arms(lengths, reference, eligible, rng, kind):
    longest = lengths[-1]
    distractors = rng.sample(eligible, 2) if longest else ()
    for hits in range(longest + 1):
        path = reference[:hits]
        if hits < longest:
            first, second = distractors
            wrong = second if first == reference[hits] else first
            path.extend([wrong] * (longest - hits))
        for depth in lengths:
            if depth >= hits:
                yield kind, DraftTree.chain(path[:depth]), hits, reference[:hits + 1]


@torch.inference_mode()
def measure_tree_layouts(target: TargetModel, prompt_ids: Sequence[int], layouts: Sequence[Sequence[int]], *,
                         retained_row: int | None = 0, repeats: int = 3, seed: int = 17,
                         draft_lengths: Sequence[int] | None = None) -> dict:
    """Measure exact packed layouts in one sweep with a shared prompt and greedy control.

    Row zero rejects every root. With retained_row=None, measure every stopping row
    and return the mean of the row medians at each accepted depth for each layout.
    Supply draft_lengths to also measure every accepted depth of those linear blocks.
    """
    _validate_options(repeats, seed, None)
    trees = _selected_trees(layouts, retained_row)
    lengths = (0,) if draft_lengths is None else _block_lengths(None, draft_lengths)
    longest = lengths[-1]
    max_depth = max(max(tree.depths) + 1 for tree, _ in trees.values())
    matches = max_depth if retained_row is None else max(len(path) for _, path in trees.values())
    width = max(max(Counter(parents).values()) for parents in trees)
    state, pending, reference, eligible = _prepare_prefix(
        target, prompt_ids, max(matches, longest), minimum_tokens=width, max_block_rows=max(max_depth, longest) + 1,
        packed_rows=max(map(len, trees)) + 1,
    )
    rng = Random(seed)
    pool = rng.sample(eligible, min(len(eligible), width + 1))
    arms = list(_block_arms(lengths, reference, eligible, rng, ()))  # Empty parents key the block prices.
    for parents, (tree, path) in trees.items():
        arms.extend(_tree_arms(parents, tree, path, retained_row, reference, pool))
    samples = _measure(target, state, pending, arms, repeats, rng, paired=True)

    prices = []
    for parents, (tree, _) in trees.items():
        rows = len(tree) + 1
        if retained_row is None:
            by_depth = {}
            for row, depth in enumerate([0, *(d + 1 for d in tree.depths)]):
                by_depth.setdefault(depth, []).append(samples[parents, rows, row])
            prices.append({"parents": tree.parent, "outcomes": {d: mean(v) for d, v in by_depth.items()}})
        else:
            prices.append({"parents": tree.parent, "cost": samples[parents, rows, retained_row]})
    table = {"block_costs": {1: samples[(), 1, 0]}, "tree_layouts": prices}
    if draft_lengths is not None:
        table["block_outcomes"] = {n + 1: {hits: samples[(), n + 1, hits] for hits in range(n + 1)} for n in lengths}
    return lookup_cost_tables(table)


@torch.inference_mode()
def measure_tree_costs(target: TargetModel, prompt_ids: Sequence[int], parents: Sequence[int], *,
                       retained_row: int | None = 0, repeats: int = 3, seed: int = 17, layout_only: bool = False,
                       draft_lengths: Sequence[int] | None = None) -> dict:
    """Measure a single tree. A selected row gives a row-count price unless layout_only is set.

    With retained_row=None, return accepted-depth prices for the exact packed parents.
    """
    if type(layout_only) is not bool:
        raise ValueError("layout_only must be a boolean")
    costs = measure_tree_layouts(target, prompt_ids, [parents], retained_row=retained_row, repeats=repeats, seed=seed,
                                 draft_lengths=draft_lengths)
    if retained_row is not None and not layout_only:
        layout, = costs.pop("tree_layouts")
        costs["tree_costs"][len(layout["parents"]) + 1] = layout["cost"]
    return costs


def _block_lengths(max_drafts: int | None, draft_lengths: Sequence[int] | None) -> Sequence[int]:
    if draft_lengths is None:
        limit = 8 if max_drafts is None else max_drafts
        if type(limit) is not int or not 0 <= limit <= 15:
            raise ValueError("max_drafts must be an integer from 0 to 15")
        return range(limit + 1)
    if max_drafts is not None:
        raise ValueError("choose either max_drafts or draft_lengths")
    if (not isinstance(draft_lengths, Sequence) or isinstance(draft_lengths, (str, bytes, bytearray))
            or not draft_lengths or any(type(n) is not int or not 0 <= n <= 15 for n in draft_lengths)):
        raise ValueError("draft_lengths must be a nonempty sequence of integers from 0 to 15")
    return sorted({0, *draft_lengths})  # Lookup always needs a greedy price.


@torch.inference_mode()
def measure_block_outcomes(
    target: TargetModel, prompt_ids: Sequence[int], *, repeats: int = 3, seed: int = 17,
    max_drafts: int | None = None, draft_lengths: Sequence[int] | None = None,
) -> dict[int, dict[int, float]]:
    """Measure every accepted depth for each selected draft length, including greedy.

    The default sweep covers zero through eight drafts. Supply max_drafts to change
    that range or draft_lengths to choose individual lengths from zero to fifteen.
    """
    _validate_options(repeats, seed, None)
    lengths = _block_lengths(max_drafts, draft_lengths)
    longest = lengths[-1]
    state, pending, reference, eligible = _prepare_prefix(
        target, prompt_ids, longest, minimum_tokens=2 if longest else 1, max_block_rows=longest + 1,
    )
    rng = Random(seed)
    arms = list(_block_arms(lengths, reference, eligible, rng, "block_outcomes"))
    costs = {}
    for (_, rows, hits), ms in _measure(target, state, pending, arms, repeats, rng, paired=True).items():
        costs.setdefault(rows, {})[hits] = ms
    return costs


def run(args) -> int:
    from dart.presets import supra_config
    from dart.runtime.factory import build_engine

    _validate_options(args.repeats, args.seed, args.block_accepts)
    block_outcomes = getattr(args, "block_outcomes", False)
    layouts = getattr(args, "tree_parents", None)
    row = getattr(args, "tree_row", None)
    tree_outcomes = getattr(args, "tree_outcomes", False)
    layout_only = getattr(args, "tree_layout_only", False)
    if layout_only and layouts is None:
        raise ValueError("--tree-layout-only requires --tree-parents")
    if row is not None and layouts is None:
        raise ValueError("--tree-row requires --tree-parents")
    if tree_outcomes and layouts is None:
        raise ValueError("--tree-outcomes requires --tree-parents")
    if layouts is not None:
        if args.outcome != "reject" or args.block_accepts is not None:
            raise ValueError("--tree-parents takes --tree-row or --tree-outcomes to select its outcomes")
        if tree_outcomes and row is not None:
            raise ValueError("choose either --tree-row or --tree-outcomes")
        if row is None and not tree_outcomes:
            row = 0
        if layouts and isinstance(layouts[0], int):
            layouts = [layouts]  # Older argument namespaces contain one flat list.
        layouts = list(_selected_trees(layouts, row))
    max_drafts = getattr(args, "max_block_drafts", None)
    draft_lengths = getattr(args, "block_draft_lengths", None)
    if draft_lengths is not None and not block_outcomes:
        raise ValueError("--block-draft-lengths requires --block-outcomes")
    if max_drafts is not None and not block_outcomes:
        raise ValueError("--max-block-drafts requires --block-outcomes")
    if block_outcomes and (args.outcome != "reject" or args.block_accepts is not None):
        raise ValueError("--block-outcomes measures every block depth. Leave --outcome at reject and omit --block-accepts.")
    lengths = _block_lengths(max_drafts, draft_lengths) if block_outcomes and layouts is not None else None
    output = Path(args.out)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    text = Path(args.prompt_file).read_bytes().decode("utf-8-sig")
    config = supra_config(args.model, args.device, native_rms_norm=args.native_rms_norm)
    config["target"]["attn_implementation"] = "eager"  # Match the priced lookup preset.
    execution = getattr(args, "execution", "eager")
    if execution != "eager":
        config["target"]["execution"] = execution
    with build_engine(config) as engine:
        if execution == "cpu_graph":
            print(f"Prepared cpu_graph in {engine.target.setup_ms:.2f} ms.")
        prompt_ids = engine.target.tokenizer.encode(text, add_special_tokens=True, truncation=False)
        start = perf_counter()
        if layouts is not None:
            outcome = "at every stopping row" if tree_outcomes else f"at row {row}"
            if len(layouts) == 1:
                costs = measure_tree_costs(engine.target, prompt_ids, layouts[0], retained_row=row,
                                           repeats=args.repeats, seed=args.seed, layout_only=layout_only,
                                           draft_lengths=lengths)
                description = f"greedy and a {len(layouts[0])}-node tree {outcome}"
            else:
                costs = measure_tree_layouts(engine.target, prompt_ids, layouts, retained_row=row,
                                             repeats=args.repeats, seed=args.seed, draft_lengths=lengths)
                description = f"greedy and {len(layouts)} packed tree layouts {outcome}"
            if lengths is not None:
                description += f", with {sum(n + 1 for n in lengths)} block outcomes"
        elif block_outcomes:
            surface = measure_block_outcomes(engine.target, prompt_ids, repeats=args.repeats, seed=args.seed,
                                             max_drafts=max_drafts, draft_lengths=draft_lengths)
            costs = {"block_outcomes": surface}
            count = sum(map(len, surface.values()))
            description = "1 block outcome" if count == 1 else f"{count} block outcomes"
        else:
            costs = measure_lookup_costs(engine.target, prompt_ids, repeats=args.repeats, seed=args.seed,
                                         outcome=args.outcome, block_accepts=args.block_accepts)
            label = args.outcome if args.block_accepts is None else f"{args.outcome}, block accepts up to {args.block_accepts}"
            description = f"23 shapes ({label})"
        seconds = perf_counter() - start
    payload = json.dumps(costs, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(f"Measured {description} at {len(prompt_ids)} prompt tokens in {seconds:.2f}s. Wrote {output}")
    return 0
