from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from dart.drafters.adaptive_lookup import (
    AdaptiveLookupDrafter,
    _History,
    lookup_cost_tables,
)
from dart.runtime.engine import DartEngine
from dart.runtime.factory import build_engine
from dart.runtime.types import DecodeConfig
from dart.verification.tree_verify import DraftTree


@pytest.mark.parametrize("blocks, trees", [
    ({}, {}), ({1: 0}, {}), ({True: 1}, {}), ({1: float("nan")}, {}),
    ({1: 1, 2: float("inf")}, {}), ({1: 1}, {2: 1}), ({1: 1}, {17: 1}),
    ({1: 1}, {3: False}), ([], {}),
])
def test_rejects_invalid_costs(blocks, trees):
    with pytest.raises(ValueError):
        AdaptiveLookupDrafter(blocks, trees)


@pytest.mark.parametrize("blocks, trees, verifier, depth, nodes", [
    ({1: 2}, {}, "block", 8, 15),
    ({1: 2}, {}, "tree", 8, 15),
    ({1: 2}, {3: 1}, "block", 8, 15),
    ({1: 2, 5: 1}, {}, "block", 3, 15),
    ({1: 2, 5: 1}, {4: 1}, "tree", 8, 2),
    ({1: 2, 16: 1}, {}, "tree", 15, 15),
])
def test_unpriced_lookup_skips_history(monkeypatch, blocks, trees, verifier, depth, nodes):
    drafter = AdaptiveLookupDrafter(blocks, trees)
    tokens = [1, 2, 3, 1]

    def unexpected_append(self, token):
        pytest.fail("indexed a token with no usable draft price")

    monkeypatch.setattr(_History, "append", unexpected_append)
    if verifier == "block":
        assert drafter.propose(tokens, depth) == []
    else:
        assert drafter.propose_tree(tokens, depth, max_nodes=nodes) == DraftTree.chain([])


@pytest.mark.parametrize("width", range(9, 16))
@pytest.mark.parametrize("with_outcomes", [False, True])
def test_long_measured_copy_honors_prices_and_budgets(width, with_outcomes):
    rows = width + 1
    curve = {str(n): 0.2 + 0.01 * n for n in range(rows)}
    drafter = (AdaptiveLookupDrafter({"1": 2}, block_outcomes={str(rows): curve}) if with_outcomes
               else AdaptiveLookupDrafter({"1": 2, str(rows): 0.25}))
    path = list(range(10, 25))
    history = [1, *path, 3, 1]
    drafter.after_prefill()
    try:
        assert drafter.propose(history, width - 1) == []
        assert drafter.propose_tree(history, 15, max_nodes=width - 1) == DraftTree.chain([])
        assert drafter.propose(history, 15) == path[:width]
        assert drafter.propose_tree(history, width, max_nodes=15) == DraftTree.chain(path[:width])
    finally:
        drafter.finish_request()


def test_one_confirmed_token_still_supplies_a_priced_root():
    drafter = AdaptiveLookupDrafter({1: 2, 2: 0.2, 16: 0.02})
    assert drafter.propose([5], 15) == [5]


@pytest.mark.parametrize("layouts, branches", [
    ([], [[6, 10]]),
    ([{"parents": [-1, 0, -1, 2], "cost": 0.01}], [[6, 10], [8, 11]]),
])
def test_lookup_skips_unpriced_root_ranking(monkeypatch, layouts, branches):
    def unexpected_rank(self, token, count):
        pytest.fail("ranked roots with no usable price")

    monkeypatch.setattr(_History, "_rank_root", unexpected_rank)
    drafter = AdaptiveLookupDrafter({1: 2, 3: 0.25}, tree_layouts=layouts)
    tokens = [2, 8, 11, 2, 6, 10, 2]
    assert drafter.propose(tokens, 2) == [6, 10]
    assert drafter.propose_tree(tokens, 2) == DraftTree.from_branches(branches)


def test_long_measured_copy_stops_before_eos():
    path = list(range(10, 25))
    drafter = AdaptiveLookupDrafter({1: 2, 11: 0.2, 16: 0.02}, eos_token_ids={20})
    history = [1, *path, 3, 1]
    assert drafter.propose(history, 15) == path[:10]
    assert drafter.propose_tree(history, 15, eos_token_ids=()) == DraftTree.chain(path)


def test_long_measured_copy_keeps_recent_distinct_branches():
    window = 15
    history = _History(frozenset(), window)
    head = list(range(10, 18))
    stream = ([3, *head, 41, 42, 43, 44, 45, 46, 47, 3, 21, 22, 23, 3, *head, 50, 51, 52, 53] * 22
              + [3, *head, 71, 72, 3, *head, 81, 82, 83, 3])
    for size, token in enumerate(stream, 1):
        history.append(token)
        if token != 3 and size % 17:
            continue
        for n in range(min(4, size - 1), 0, -1):
            suffix = stream[size - n:size]
            distinct = {}
            for end in range(size - 1, n - 1, -1):
                if stream[end - n:end] == suffix:
                    path = tuple(stream[end:min(size, end + window)])
                    distinct.setdefault(path[:8], path)
            if distinct:
                assert history._continuations() == (n, list(distinct.values())[:2])
                break
        else:
            assert history._continuations() == (0, [])
    assert history._indexed


@pytest.mark.parametrize("width", [9, 12, 15])
def test_long_measured_copy_preset_uses_the_calibrated_depth(tmp_path, width):
    from dart.presets import supra_config

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    table = {"block_costs": {"1": 2}, "block_outcomes": {str(width + 1): dict.fromkeys(range(width + 1), 1)}}
    preset = supra_config(tmp_path, policy="adaptive_lookup", lookup_costs=table)
    assert preset["decode"]["draft_len"] == width
    assert preset["decode"]["max_tree_nodes"] == 15


def test_unpriced_lookup_resumes_from_confirmed_tokens():
    drafter = AdaptiveLookupDrafter(block_outcomes={1: {0: 2}, 4: dict.fromkeys(range(4), 1)})
    tokens = [3, 5, 6, 7, 3]
    drafter.after_prefill()
    try:
        assert drafter.propose(tokens, 2) == []
        assert drafter.propose(tokens, 3) == [5, 6, 7]
        assert drafter.propose_tree(tokens + [5, 6], 3, max_nodes=2) == DraftTree.chain([])
        assert drafter._request.history.tokens == tokens
        extended = tokens + [5, 6, 7, 3]
        assert drafter.propose_tree(extended, 3, max_nodes=3) == DraftTree.chain([5, 6, 7])
        assert drafter._request.history.tokens == extended
    finally:
        drafter.finish_request()


def test_frequent_roots_respect_prices_and_node_budget():
    costs = {3: 0.5, 4: 0.4}
    drafter = AdaptiveLookupDrafter({1: 2}, costs)
    costs.clear()
    tokens = [3, 7, 2]
    assert drafter.propose_tree(tokens, 1) == DraftTree([2, 7, 3], [-1, -1, -1])
    assert drafter.propose_tree(tokens, 1, max_nodes=2) == DraftTree([2, 7], [-1, -1])
    assert drafter.propose_tree(tokens, 1, max_nodes=1) == DraftTree([], [])
    assert drafter.propose(tokens, 2) == []


@pytest.mark.parametrize("width", range(2, 16))
def test_scalar_root_price_competes_with_other_widths(width):
    prices = {rows: 2 for rows in range(3, 17)}
    prices[width + 1] = 1  # One row holds the pending token.
    drafter = AdaptiveLookupDrafter({1: 4}, prices)
    tokens = list(range(20))
    ranked = tokens[::-1]
    assert drafter.propose_tree(tokens, 1) == DraftTree(ranked[:width], [-1] * width)
    fallback = 2 if width > 2 else 0
    assert drafter.propose_tree(tokens, 1, max_nodes=width - 1) == DraftTree(ranked[:fallback], [-1] * fallback)


@pytest.mark.parametrize("width", range(2, 16))
def test_measured_root_layout_fits_with_more_tokens_available(width):
    tokens = list(range(20))
    layout = {"parents": [-1] * width, "cost": 1}
    drafter = AdaptiveLookupDrafter({1: 4}, tree_layouts=[layout], eos_token_ids={18})
    ranked = [19, *range(17, -1, -1)]
    assert drafter.propose_tree(tokens, 1) == DraftTree(ranked[:width], [-1] * width)
    assert drafter.propose_tree(tokens, 1, max_nodes=width - 1) == DraftTree.chain([])
    assert drafter.propose(tokens, 1) == []


@pytest.mark.parametrize("cap, width, scored", [(8, 4, ["roots4"]), (12, 11, ["roots4", "roots11"])])
def test_root_price_bound_skips_losing_widths(monkeypatch, cap, width, scored):
    seen = []
    score = _History.cost_per_token

    def record(history, name, depth, cost):
        seen.append(name)
        return score(history, name, depth, cost)

    monkeypatch.setattr(_History, "cost_per_token", record)
    layouts = [{"parents": [-1] * 11, "outcomes": {0: 0.72, 1: 0.7}}]
    prices = {16: 0.1, 8: 0.8, 5: 0.8, 3: 1.1}  # Four roots win the tie with seven.
    drafter = AdaptiveLookupDrafter({1: 1}, prices, tree_layouts=layouts)
    tokens = list(range(20))
    tree = drafter.propose_tree(tokens, 1, max_nodes=cap)
    assert tree == DraftTree(tokens[-width:][::-1], [-1] * width)
    assert seen == scored


def test_root_price_bound_keeps_wider_hits():
    tokens = [1, 2, 3, 4, 5, 6, 1, 7, 2, 8, 3, 9]
    drafter = AdaptiveLookupDrafter({1: 1}, {16: 0.1, 9: 1.15, 3: 1})
    tree = drafter.propose_tree(tokens, 1, max_nodes=8)
    assert tree == DraftTree([3, 2, 1, 9, 8, 7, 6, 5], [-1] * 8)


def test_measured_root_layout_competes_with_other_shapes():
    tokens = list(range(12))
    ranked = tokens[::-1]
    layouts = [{"parents": [-1] * 7, "cost": 1}, {"parents": [-1] * 5, "cost": 8},
               {"parents": [-1, -1, 1], "cost": 0.25}]
    drafter = AdaptiveLookupDrafter({1: 4}, {5: 2, 6: 0.5}, tree_layouts=layouts)
    assert drafter.propose_tree(tokens, 1) == DraftTree(ranked[:7], [-1] * 7)
    assert drafter.propose_tree(tokens, 1, max_nodes=6) == DraftTree(ranked[:4], [-1] * 4)
    assert drafter.propose_tree(tokens[:3], 1) == DraftTree.chain([])


@pytest.mark.parametrize("width", [2, 4, 8, 15])
def test_frequent_roots_follow_promotions_and_recency_ties(width):
    drafter = AdaptiveLookupDrafter({1: 2}, {width + 1: 1}, eos_token_ids={99})
    tokens = [99] * 30 + list(range(20))
    drafter.after_prefill()
    try:
        for added in ([], [0, 21], [1, 1, 1, 22], list(range(18, 3, -1)) + [23], [0, 1, 2, 0, 24]):
            tokens.extend(added)  # A new final token requests frequent roots.
            counts = Counter(tokens)
            latest = {token: i for i, token in enumerate(tokens) if token != 99}
            expected = sorted(latest, key=lambda token: (counts[token], latest[token]), reverse=True)[:width]
            assert drafter.propose_tree(tokens, 1) == DraftTree(expected, [-1] * width)
    finally:
        drafter.finish_request()


def test_fan_feedback_matches_explicit_offers_at_each_width():
    def ranked(prefix):
        counts = Counter(prefix)
        latest = {t: i for i, t in enumerate(prefix) if t != 0}
        return sorted(latest, key=lambda t: (counts[t], latest[t]), reverse=True)

    tokens = [0, 0, *range(1, 22)]
    for rank in range(16):
        tokens.append(100 + rank)
        tokens.append(ranked(tokens)[rank])
    tokens += [210, 0, 211]
    history = _History(frozenset({0}))
    hits = {2: 0, 4: 0, 8: 0, 15: 0}
    trials = 0
    for i, token in enumerate(tokens):
        earlier = tokens[:i]
        roots = ranked(earlier)
        if roots and earlier[-1] not in earlier[:-1]:
            trials += 1
            for width in hits:
                hits[width] += token in roots[:width]
        history.append(token)
        if token not in earlier and ranked(tokens[:i + 1]):
            for width, count in hits.items():
                prior = (count + 0.5) / (trials + 1)
                assert history.expected_advance(f"roots{width}", 1) == 1 + (count + prior) / (trials + 1)
    assert list(hits.values()) == [2, 4, 8, 15]


@pytest.mark.parametrize("prices", [
    {"tree_costs": {3: 1.7}},
    {"tree_layouts": [{"parents": [-1, -1], "outcomes": {0: 1.8, 1: 1.6}}]},
])
def test_new_token_run_reprices_roots_after_a_separator(prices):
    drafter = AdaptiveLookupDrafter({1: 1}, **prices)
    prefix = [1, 1, 2, 1, 3, 1, 4, 1, 5, 1, 6]
    drafter.after_prefill()
    try:
        assert drafter.propose_tree(prefix, 1) == DraftTree([1, 6], [-1, -1])
        assert drafter.propose_tree(prefix + [7], 1) == DraftTree.chain([])
        learned = prefix + [7, 1, 8, 9]  # The last run returned to a ranked root.
        assert drafter.propose_tree(learned, 1) == DraftTree([1, 9], [-1, -1])
        assert drafter.propose_tree(prefix + [7], 1) == DraftTree.chain([])
    finally:
        drafter.finish_request()


def test_new_token_run_counts_a_filtered_stop_as_a_miss():
    history = _History(frozenset({0}))
    for token in [0, 0, 1, 1, 2, 1, 3, 1, 4, 1, 5, 6, 0, 7, 8]:
        history.append(token)
    assert history.expected_advance("roots2", 1) == 1.25


def test_new_root_search_skips_unseen_tokens_but_counts_misses():
    searches = []

    class Roots(list):
        def index(self, token):
            searches.append(token)
            return super().index(token)

        def __contains__(self, token):
            searches.append(token)
            return super().__contains__(token)

    history = _History(frozenset({0}))
    for token in [5, 5, 4, 4, 0, 0, 2, 3]:
        history.append(token)
    history.roots = Roots(history.roots)
    trials, runs = history.root_trials, history._run_trials
    hits = history.root_hits.copy()
    history.append(7)
    assert not searches
    assert history.roots == [4, 5, 7, 3, 2]
    assert history.root_trials == trials + 1 and history._run_trials == runs + 1
    assert history.root_hits == hits
    history.append(2)
    assert history.root_hits[4] == hits[4] + 1
    assert history.roots == [2, 4, 5, 7, 3]


def test_first_occurrence_skips_suffix_search_after_feedback(monkeypatch):
    searches = []
    scan = _History._continuations

    def record(history):
        searches.append(len(history.tokens))
        return scan(history)

    monkeypatch.setattr(_History, "_continuations", record)
    drafter = AdaptiveLookupDrafter({1: 2, 2: 0.5}, {3: 0.25})
    drafter.after_prefill()
    try:
        assert drafter.propose([5, 7, 5], 1) == [7]
        assert drafter.propose_tree([5, 7, 5, 9], 1) == DraftTree([5, 9], [-1, -1])
        history = drafter._request.history
        assert history.survival[None, "copy", 1] == [0, 1]
        assert not history.pending
        assert drafter.propose([5, 7, 5, 9, 5], 1) == [9]
        assert searches == [3, 5]
    finally:
        drafter.finish_request()


def test_cold_prompt_avoids_pending_fan_paths():
    drafter = AdaptiveLookupDrafter({1: 4}, {16: 1})
    drafter.after_prefill()
    try:
        tokens = list(range(40))
        tree = drafter.propose_tree(tokens, 1)
        assert tree == DraftTree(tokens[-15:][::-1], [-1] * 15)
        assert drafter._request.history.pending == []
    finally:
        drafter.finish_request()


@pytest.mark.parametrize("prices, cap, selected", [
    ({16: 0.25}, 8, 0), ({3: 0.1, 16: 0.25}, 15, 2), ({16: 0.25}, 15, 15),
])
def test_prices_fan_before_reading_root_tokens(prices, cap, selected):
    tokens = list(range(20))
    roots = tokens[-15:][::-1]
    reads = []

    class CountingRoots:
        def __len__(self):
            return len(roots)

        def __getitem__(self, key):
            value = roots[key]
            reads.extend(value if isinstance(key, slice) else [value])
            return value

    drafter = AdaptiveLookupDrafter({1: 4}, prices)
    drafter.after_prefill()
    try:
        drafter.propose_tree(tokens, 1)
        drafter._request.history.roots = CountingRoots()
        expected = roots[:selected]
        assert drafter.propose_tree(tokens, 1, max_nodes=cap) == DraftTree(expected, [-1] * selected)
        assert reads == expected
    finally:
        drafter.finish_request()


@pytest.mark.parametrize("generic, pair_price, fan_price, use_pair, use_fan", [
    ({}, 0.25, None, True, False),
    ({}, None, 0.25, False, True),
    ({}, 0.25, 40.0, True, False),
    ({5: 0.25}, 40.0, None, False, True),
    ({5: 40.0}, None, 0.25, False, True),
])
def test_layout_price_applies_to_the_packed_parents(generic, pair_price, fan_price, use_pair, use_fan):
    pair = DraftTree.from_branches([[6, 10], [8, 11]])
    fan = DraftTree.from_branches([[4], [3], [2], [1]])
    layouts = [{"parents": tree.parent.copy(), "cost": price}
               for tree, price in ((pair, pair_price), (fan, fan_price)) if price is not None]
    drafter = AdaptiveLookupDrafter({1: 4}, generic, tree_layouts=layouts)
    layouts[0]["parents"].clear()
    none = DraftTree.chain([])
    history = [2, 8, 11, 2, 6, 10, 2]
    assert drafter.propose_tree(history, 2) == (pair if use_pair else none)
    assert drafter.propose_tree([1, 2, 3, 4], 1) == (fan if use_fan else none)
    assert drafter.propose_tree(history, 2, max_nodes=3) == none
    assert drafter.propose_tree(history, 1) == none
    assert drafter.propose(history, 2) == []


@pytest.mark.parametrize("layouts", [
    {}, "bad", [{"parents": [-1, -1]}], [{"parents": [-1, -1], "cost": 1, "x": 1}],
    [{"parents": [-1, -1], "cost": 0}], [{"parents": [-1, -1], "cost": float("nan")}],
    [{"parents": [-1, False, -1], "cost": 1}], [{"parents": [-1, 1, -1], "cost": 1}],
    [{"parents": [-1, 0, 1], "cost": 1}], [{"parents": [-1] * 16, "cost": 1}],
    [{"parents": [-1, -1], "cost": 1}, {"parents": (-1, -1), "cost": 2}],
])
def test_layout_price_rejects_invalid_entries(layouts):
    with pytest.raises(ValueError):
        AdaptiveLookupDrafter({1: 1}, tree_layouts=layouts)


@pytest.mark.parametrize("limit", [2, 3, 4, 8])
def test_measured_fork_depth_fits_a_larger_token_budget(limit):
    fork = DraftTree.from_branches([[6, 10], [8, 11]])
    costs = [{"parents": fork.parent, "cost": 0.25}]
    drafter = AdaptiveLookupDrafter({1: 4, 3: 1}, tree_layouts=costs)
    history = [2, 8, 11, 12, 13, 2, 6, 10, 14, 15, 2]
    assert drafter.propose_tree(history, limit) == fork
    assert drafter.propose_tree(history, limit, max_nodes=4) == fork
    assert drafter.propose_tree(history, limit, max_nodes=3) == DraftTree.chain([6, 10])
    assert drafter.propose_tree(history, 1) == DraftTree.chain([])
    assert drafter.propose(history, limit) == [6, 10]


@pytest.mark.parametrize("tail, shorter", [(0.5, True), (100, False)])
def test_measured_fork_depth_competes_with_the_longer_tree(tail, shorter):
    history = [2, 8, 11, 12, 13, 2, 6, 10, 14, 15, 2]
    fork = DraftTree.from_branches([[6, 10], [8, 11]])
    full = DraftTree.from_branches([[6, 10, 14, 15], [8, 11, 12, 13]])
    layout = {"parents": fork.parent, "outcomes": {0: 0.5, 1: 0.5, 2: tail}}
    drafter = AdaptiveLookupDrafter({1: 4}, {5: 0.01, 9: 2}, tree_layouts=[layout])
    assert drafter.propose_tree(history, 4) == (fork if shorter else full)


def test_measured_fork_depth_counts_shared_nodes_and_clips_at_eos():
    history = [2, 6, 11, 12, 13, 2, 6, 10, 14, 15, 2]
    fork = DraftTree.from_branches([[6, 10], [6, 11]])
    drafter = AdaptiveLookupDrafter({1: 2}, tree_layouts=[{"parents": fork.parent, "cost": 0.5}])
    assert drafter.propose_tree(history, 4, max_nodes=3) == fork
    assert drafter.propose_tree(history, 4, eos_token_ids={11}) == DraftTree.chain([])


@pytest.mark.parametrize("cap, depth", [(3, 2), (5, 3), (6, 4)])
def test_lookup_packs_only_the_chosen_tree(monkeypatch, cap, depth):
    history = [2, 6, 11, 12, 13, 2, 6, 10, 14, 15, 2]
    forks = [DraftTree.from_branches([[6, 10, 14, 15][:i], [6, 11, 12][:i]]) for i in (2, 3, 4)]
    layouts = [{"parents": tree.parent, "cost": 1 / len(tree)} for tree in forks]
    drafter = AdaptiveLookupDrafter({1: 2}, tree_layouts=layouts, eos_token_ids={13})
    packed = []
    validate = DraftTree.__post_init__

    def record(tree):
        validate(tree)
        packed.append(tree)

    monkeypatch.setattr(DraftTree, "__post_init__", record)
    choice = drafter.propose_tree(history, 4, max_nodes=cap)
    assert choice == forks[depth - 2]
    assert packed == [choice]


def test_measured_fork_depth_requires_an_exact_price():
    history = [2, 8, 11, 12, 13, 2, 6, 10, 14, 15, 2]
    fan = {"parents": [-1] * 4, "cost": 0.1}
    drafter = AdaptiveLookupDrafter({1: 2}, {5: 0.1}, tree_layouts=[fan])
    assert drafter.propose_tree(history, 4) == DraftTree.chain([])
    assert drafter.propose_tree(history, 2) == DraftTree.from_branches([[6, 10], [8, 11]])


def test_layout_price_uses_the_tree_left_after_eos_clipping():
    parents = [-1, -1, 1]
    drafter = AdaptiveLookupDrafter({1: 4}, tree_layouts=[{"parents": parents, "cost": 0.25}])
    history = [2, 8, 11, 2, 6, 10, 2]
    assert drafter.propose_tree(history, 2, eos_token_ids={10}) == DraftTree([6, 8, 11], parents)
    assert drafter.propose_tree(history, 2, eos_token_ids={11}) == DraftTree.chain([])


@pytest.mark.parametrize("miss, hit, take", [(1, 32, False), (3, 0.25, True), (2, 2, True)])
def test_tree_depth_cost_weights_root_hits_and_misses(miss, hit, take):
    tree = DraftTree([2, 1], [-1, -1])
    curve = {"0": miss, "1": hit}
    drafter = AdaptiveLookupDrafter({1: 2.5}, tree_layouts=[{"parents": tree.parent, "outcomes": curve}])
    curve.clear()
    assert drafter.propose_tree([1, 2], 1) == (tree if take else DraftTree.chain([]))
    assert drafter.propose([1, 2], 1) == []


@pytest.mark.parametrize("tail, take", [(1, True), (10000, False)])
def test_tree_depth_cost_matches_the_clipped_fork(tail, take):
    history = [2, 8, 11, 2, 6, 10, 2]
    tree = DraftTree.from_branches([[6], [8, 11]])
    layout = {"parents": tree.parent, "outcomes": {0: 1, 1: 1, 2: tail}}
    drafter = AdaptiveLookupDrafter({1: 4}, {4: 0.25}, tree_layouts=[layout])
    assert drafter.propose_tree(history, 2, eos_token_ids={10}) == (tree if take else DraftTree.chain([]))
    assert drafter.propose_tree(history, 2, eos_token_ids={11}) == DraftTree.from_branches([[6, 10], [8]])
    assert drafter.propose_tree(history, 2, max_nodes=2, eos_token_ids={10}) == DraftTree.chain([])


@pytest.mark.parametrize("curve", [{0: 1}, {0: 1, 2: 1}, {0: 1, 1: 2, 2: 3}, {0: 1, "0": 2, 1: 3},
                                    {0: float("nan"), 1: 3}, {0: 1, 1: -1}, {False: 1, 1: 2}])
def test_tree_depth_cost_requires_each_possible_depth(curve):
    with pytest.raises(ValueError):
        AdaptiveLookupDrafter({1: 1}, tree_layouts=[{"parents": [-1, -1], "outcomes": curve}])


def test_tree_depth_cost_table_round_trips():
    parents = [-1, 0, 0]
    entry = {"parents": parents, "outcomes": {"2": 5, "0": 7, "1": 2}}
    tables = lookup_cost_tables({"block_costs": {"1": 3}, "tree_layouts": [entry]})
    parents.clear()
    entry["outcomes"].clear()
    assert tables["tree_layouts"] == [{"parents": [-1, 0, 0], "outcomes": {0: 7, 1: 2, 2: 5}}]
    assert lookup_cost_tables(tables) == tables
    with pytest.raises(ValueError):
        lookup_cost_tables({**tables, "tree_layouts": [{**tables["tree_layouts"][0], "cost": 4}]})
    with pytest.raises(ValueError, match="duplicate tree layout"):
        lookup_cost_tables({**tables, "tree_layouts": [*tables["tree_layouts"], {"parents": [-1, 0, 0], "cost": 4}]})


def test_uses_recent_branches_and_prices_the_clipped_shape():
    drafter = AdaptiveLookupDrafter({1: 4, 3: 1}, {3: 0.5, 5: 0.1})
    tokens = [1, 8, 4, 1, 7, 3, 1]
    assert drafter.propose_tree(tokens, 2) == DraftTree.from_branches([[7, 3], [8, 4]])
    assert drafter.propose_tree(tokens, 1) == DraftTree.from_branches([[7], [8]])
    assert drafter.propose_tree(tokens, 2, max_nodes=3) == DraftTree.chain([7, 3])
    assert drafter.propose(tokens, 2) == [7, 3]


@pytest.mark.parametrize("depth", [0, 2, 4, 8])
def test_copy_feedback_stops_at_priced_depth(depth):
    blocks = {1: 2}
    if depth:
        blocks[depth + 1] = 1
    drafter = AdaptiveLookupDrafter(blocks, {9: 0.01})
    left, right = list(range(2, 10)), list(range(12, 20))
    tokens = [31, 1, *left, 32, 1, *left, 33, 1, *right, 34, 1]
    drafter.after_prefill()
    expected = DraftTree.from_branches([right[:4], left[:4]])
    assert drafter.propose_tree(tokens, 8) == expected
    history = drafter._request.history
    steps = {step for _, name, step in history.survival if name == "copy"}
    assert steps == set(range(1, depth + 1))
    assert all(len(path) <= depth for _, name, _, paths in history.pending if name == "copy" for path in paths)
    if depth:
        assert drafter.propose(tokens, depth) == right[:depth]


@pytest.mark.parametrize("depth, tree_rows, track", [
    (8, None, False), (5, 10, False), (4, None, True), (8, 9, True),
])
def test_pair_feedback_requires_a_reachable_price(depth, tree_rows, track):
    trees = {tree_rows: 0.01} if tree_rows else {}
    drafter = AdaptiveLookupDrafter({1: 2, depth + 1: 1}, trees)
    left, right = list(range(2, 10)), list(range(12, 20))
    tokens = [31, 1, *left, 32, 1, *right, 33, 1, *left, 34, 1]
    drafter.after_prefill()
    tree = drafter.propose_tree(tokens, 8)
    expected = DraftTree.from_branches([left[:4], right[:4]]) if tree_rows == 9 else DraftTree.chain(left[:depth])
    assert tree == expected
    history = drafter._request.history
    assert history.context == (1, True)
    assert ("pair" in history.copies) == track
    assert any(name == "pair" for _, name, _, _ in history.pending) == track
    assert any(name == "pair" for _, name, _ in history.survival) == track


@pytest.mark.parametrize("width", [3, 8, 15])
def test_root_only_prices_skip_suffix_search(monkeypatch, width):
    def unexpected_search(self):
        pytest.fail("searched for an unpriced continuation")

    monkeypatch.setattr(_History, "_continuations", unexpected_search)
    prices = ({"tree_costs": {16: 0.1}} if width == 15 else
              {"tree_layouts": [{"parents": [-1] * width, "cost": 0.1}]})
    drafter = AdaptiveLookupDrafter({1: 1}, **prices)
    drafter.after_prefill()
    tokens = [*range(1, 17), 2, 3, 2, 3, 2, 3]
    assert not drafter.propose_tree(tokens, 8).tokens
    roots = [3, 2, *range(17, 4, -1)]
    assert drafter.propose_tree([*tokens, 17], 8) == DraftTree(roots[:width], [-1] * width)
    assert not drafter.propose_tree([*tokens, 17, 2], 8).tokens
    history = drafter._request.history
    assert history.root_trials == 17
    assert history.root_hits[1] == 1
    assert not history.pending


@pytest.mark.parametrize("parents, track", [
    ([-1, -1], True), ([-1, 0, 1, 2, 2], True), ([-1, 0, 1, 0, 3, 4], True),
    ([-1, -1, -1], False), ([-1, -1, 0, 1], False),
    ([-1, 0, 1, 2, 3, -1], False), ([-1, 0, 0, 2, 3, 4], False),
])
def test_fork_layout_feedback_requires_two_packable_paths(parents, track):
    layout = {"parents": parents, "cost": 0.1}
    drafter = AdaptiveLookupDrafter({1: 1, 9: 0.5}, tree_layouts=[layout])
    drafter.after_prefill()
    drafter.propose_tree([1, 2, 3, 4, 5, 1, 6, 7, 8, 9, 1], 8)
    history = drafter._request.history
    assert ("pair" in history.copies) == track
    assert "copy" in history.copies


def test_unpriced_pair_keeps_the_first_usable_copy():
    drafter = AdaptiveLookupDrafter({1: 2, 9: 1}, eos_token_ids={0})
    path = list(range(2, 10))
    tokens = [31, 1, *path, 32, 1, 0, 33, 1]
    assert drafter.propose(tokens, 8) == path


def test_copy_feedback_starts_one_record_for_the_first_branch():
    history = _History(frozenset())
    counts = set()
    for token in [1, 8, 4, 1, 7, 3, 1, 8, 4, 1, 7, 3] * 3:
        history.append(token)
        if history.context[0]:
            names = {name for name, *_ in history.offer_shapes(8, range(1, 9))}
            expected = int("copy" in names) + int("pair" in names)
            assert sum(depth == 1 for _, _, depth, _ in history.pending) == expected
            counts.add(expected)
    assert counts == {1, 2}


@pytest.mark.parametrize("paths, tokens, hits", [
    ([(3, 4, 5)], [3, 4, 9], [1, 1, 0]),
    ([(3, 4), (3, 4, 5, 6)], [3, 4, 5, 6], [1, 1, 1, 1]),
    ([(3, 4, 5), (3, 8, 9)], [3, 8, 5], [1, 1, 0]),
])
def test_feedback_reads_paths_in_place(paths, tokens, hits):
    slices = []

    class TrackedPath(tuple):
        def __getitem__(self, index):
            if isinstance(index, slice):
                slices.append(index)
            return super().__getitem__(index)

    history = _History(frozenset())
    context = (2, len(paths) == 2)
    name = "pair" if len(paths) == 2 else "copy"
    history.pending = [(context, name, 1, tuple(TrackedPath(path) for path in paths))]
    for depth, (token, hit) in enumerate(zip(tokens, hits, strict=True), 1):
        history.append(token)
        for key in (context, None):
            assert history.survival[key, name, depth] == [hit, 1]
    assert not history.pending
    assert not slices


def test_copy_feedback_matches_the_observed_paths():
    history = _History(frozenset({0}))
    tokens = [1, 8, 4, 0, 1, 7, 3, 1, 8, 4, 1, 7, 3] * 4
    offered = []
    hits, trials = Counter(), Counter()
    checked = set()
    for end, token in enumerate(tokens, 1):
        for start, context, name, paths in offered:
            observed = tuple(tokens[start:end])
            depth = len(observed)
            live = [p for p in paths if len(p) >= depth and p[:depth - 1] == observed[:-1]]
            if live:
                for key in ((context, name, depth), (None, name, depth)):
                    trials[key] += 1
                    hits[key] += any(p[:depth] == observed for p in live)
        history.append(token)
        if history.context[0]:
            for name, depth, _, _ in history.offer_shapes(8, range(1, 9)):
                survival = gain = 1.0
                for step in range(1, depth + 1):
                    total, here = (None, name, step), (history.context, name, step)
                    prior = (hits[total] + 0.5) / (trials[total] + 1)
                    survival *= (hits[here] + prior) / (trials[here] + 1)
                    gain += survival
                assert history.expected_advance(name, depth) == gain
                checked.add(name)
            offered.extend((end, history.context, name, paths) for name, paths in history.copies.items())
    assert checked == {"copy", "pair"}


def test_measured_copy_lengths_stop_at_the_first_eos():
    history = [3, 5, 6, 7, 0, 8, 3]
    drafter = AdaptiveLookupDrafter({1: 2, 4: 0.5, 6: 0.1}, eos_token_ids={0})
    assert drafter.propose(history, 8) == [5, 6, 7]
    assert drafter.propose(history, 2) == []


@pytest.mark.parametrize("window", [8, 15])
def test_one_suffix_pass_keeps_the_newest_longest_matches(window):
    class Positions(list):
        def __getitem__(self, index):
            if isinstance(index, int) and index >= 0:
                reads.append(index)
            return super().__getitem__(index)

    history = _History(frozenset(), window)
    tokens = [2, 3, 4, 5, 2, 3, 4, 6, 8, 4, 7, 9, 4, 8, 2, 3, 4]
    for token in tokens:
        history.append(token)
    reads = []
    history.positions[4] = Positions(history.positions[4])
    assert history._continuations() == (3, [tuple(tokens[7:7 + window]), tuple(tokens[3:3 + window])])
    assert len(reads) == len(set(reads))  # A longer match can replace both shorter paths.


def test_distinct_lookup_windows_keep_recent_paths_and_partial_tails():
    history = _History(frozenset({0}))
    cycle = [3, 1, 4, 0, 5, 9, 2, 6]
    stream = cycle * 37 + [8, 1, 4, 0] + cycle * 5 + [9] * 11 + cycle * 2
    for size, token in enumerate(stream, 1):
        history.append(token)
        best = (0, [])
        for width in range(1, min(4, size - 1) + 1):
            suffix = stream[size - width:size]
            paths = dict.fromkeys(
                tuple(stream[end:min(end + 8, size)])
                for end in range(size - 1, width - 1, -1) if stream[end - width:end] == suffix
            )
            if paths:
                best = (width, list(paths)[:2])
        assert history._continuations() == best


def test_distinct_lookup_windows_bound_repeated_tail_reads():
    class Tokens(list):
        reads = 0

        def __getitem__(self, key):
            if isinstance(key, slice) and key.start is not None and key.stop is not None and key.stop - key.start == 8:
                self.reads += 1
            return super().__getitem__(key)

    history = _History(frozenset())
    history.tokens = Tokens()
    for token in list(range(8)) * 80:
        history.append(token)
    history.tokens.reads = 0
    assert history._continuations() == (4, [tuple(range(8))])
    assert history.tokens.reads <= 8


def test_distinct_lookup_windows_match_scalar_prefixes():
    history = _History(frozenset())
    for _ in range(31):
        for token in (torch.tensor(1), 2, 3, 4, 5, 6, 7, 8):
            history.append(token)
    history.append(torch.tensor(1))
    history.append(2)
    assert history._continuations() == (4, [(3, 4, 5, 6, 7, 8, 1, 2)])


@pytest.mark.parametrize("dtype", [torch.int16, torch.int64])
def test_integer_scalar_history_matches_repeated_tokens(dtype):
    tokens = list(torch.tensor([1, 2, 3, 1, 2, 3, 1, 2], dtype=dtype))
    drafter = AdaptiveLookupDrafter({1: 10, 3: 0.1})

    assert drafter.propose(tokens, 2) == [3, 1]


def test_integer_scalar_history_uses_the_measured_fork():
    expected = DraftTree.from_branches([[6, 10], [8, 11]])
    drafter = AdaptiveLookupDrafter({1: 4}, tree_layouts=[{"parents": expected.parent, "cost": 0.25}])
    tokens = [torch.tensor(2), 8, 11, torch.tensor(2), 6, 10, torch.tensor(2)]

    assert drafter.propose_tree(tokens, 2) == expected


def test_integer_scalar_history_matches_stop_ids_by_value():
    tokens = [1, 2, 3, 9, 8, 1, 2]
    drafter = AdaptiveLookupDrafter({1: 8, 2: 1, 3: 0.3, 4: 0.1}, eos_token_ids=[torch.tensor(9)])

    assert drafter.propose(tokens, 3) == [3]
    assert drafter.propose_tree(tokens, 3, eos_token_ids=[torch.tensor(3)]) == DraftTree([], [])


def test_integer_scalar_history_keeps_confirmed_values():
    token = torch.tensor(1)
    history = _History(frozenset())
    history.append(token)
    token.fill_(2)
    history.append(token)

    assert history.tokens == [1, 2]
    assert dict(history.positions) == {1: [0], 2: [1]}


def test_integer_scalar_history_updates_frequent_roots():
    history = _History(frozenset())
    for token in [2, 1, 2, 3, 1, 2, 4]:
        history.append(torch.tensor(token))

    assert history.roots == [2, 1, 4, 3]
    assert history.positions[2] == [0, 2, 5]


def test_past_matches_change_whether_a_linear_draft_is_worth_its_cost():
    drafter = AdaptiveLookupDrafter({1: 1, 2: 1.55}, {})
    assert drafter.propose([1, 2] * 13 + [1], 1) == [2]
    assert drafter.propose([1, 3, 1, 4, 1, 5, 1, 6, 1, 2, 1], 1) == []


def test_eos_ends_offers_and_a_later_call_can_change_stop_ids():
    drafter = AdaptiveLookupDrafter({1: 8, 2: 1, 3: 0.3, 4: 0.1}, {}, eos_token_ids={9})
    sequence = [1, 2, 3, 9, 8, 1, 2]
    drafter.after_prefill()
    try:
        assert drafter.propose(sequence, 3) == [3]
        assert drafter.propose_tree(sequence, 3, eos_token_ids=()) == DraftTree.chain([3, 9, 8])
        assert drafter.propose_tree(sequence, 3, eos_token_ids={3}) == DraftTree([], [])
    finally:
        drafter.finish_request()


def test_incremental_history_agrees_with_rebuilding_after_prefix_changes():
    blocks = {i: 1 + i / 10 for i in range(1, 10)}
    trees = {i: 1 + i / 20 for i in range(3, 17)}
    drafter = AdaptiveLookupDrafter(blocks, trees, max_history=24)
    independent = AdaptiveLookupDrafter(blocks, trees, max_history=24)
    prompt = [3, 4, 3, 5, 4, 3, 5, 7, 4, 3, 8, 4, 3, 5]
    drafter.after_prefill()
    try:
        for prefix in [prompt[:i] for i in range(1, len(prompt) + 1)] + [prompt[:4], [7, 5, 7], prompt * 2]:
            assert drafter.propose_tree(prefix, 5, max_nodes=8) == independent.propose_tree(prefix, 5, max_nodes=8)
        assert drafter.propose_tree(prompt * 2, 8) == DraftTree([], [])
        assert drafter._request.history is None
    finally:
        drafter.finish_request()
    assert not hasattr(drafter._request, "history")


def test_request_cleanup_is_independent_across_threads():
    drafter = AdaptiveLookupDrafter({1: 4, 2: 1}, {3: 1})
    barrier = Barrier(2)

    def request(token):
        drafter.after_prefill()
        try:
            drafter.propose([token] * 4, 1)
            barrier.wait(timeout=5)
            return list(drafter._request.history.tokens), drafter.propose([token] * 5, 1)
        finally:
            drafter.finish_request()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(request, [3, 7])) == [([3] * 4, [3]), ([7] * 4, [7])]


@pytest.mark.parametrize("verifier", ["block", "tree"])
def test_engine_uses_the_policy_and_matches_complete_greedy(tiny_target, verifier):
    drafter = AdaptiveLookupDrafter({1: 5, **{i: 1 for i in range(2, 10)}}, {i: 1 for i in range(3, 17)})
    with DartEngine(tiny_target, drafter, verifier=verifier) as engine:
        for prompt in ([3, 5, 7, 3, 5], [7, 8, 9, 7, 8]):
            result = engine.generate(prompt, DecodeConfig(max_new_tokens=6, draft_len=4, max_tree_nodes=5))
            assert result.token_ids == tiny_target.greedy_generate(prompt, 6)
            assert result.metadata["finished_eos"] == (result.token_ids[-1] in tiny_target.eos_token_ids)
            assert all(r.n_draft_proposed <= 5 for r in result.rounds)
            assert not hasattr(drafter._request, "history")


@pytest.mark.parametrize("limit", [0, True, 1025])
def test_rejects_invalid_history_limit(limit):
    with pytest.raises(ValueError, match="max_history"):
        AdaptiveLookupDrafter({1: 1}, {}, max_history=limit)


def test_config_builds_a_priced_lane_for_the_target():
    config = {"target": {"model": "tiny:1234", "device": "cpu"}, "verifier": "tree",
              "lanes": {"adaptive_lookup": {"block_costs": {1: 2, 2: 1}, "tree_costs": {3: 1}}}}
    with build_engine(config) as engine:
        assert isinstance(engine.drafter, AdaptiveLookupDrafter)
        prompt = [5, 7, 9, 7]
        assert engine.generate(prompt, DecodeConfig(max_new_tokens=4)).token_ids == engine.target.greedy_generate(prompt, 4)
    config["lanes"]["adaptive_lookup"] = {}
    with pytest.raises(ValueError, match="one row"):
        build_engine(config)


@pytest.mark.parametrize("costs, expected", [
    ([1, 11, 1], []),
    ([1, 10.5, 1], [7, 3]),
    ([6, 0.5, 0.5], [7, 3]),
])
def test_block_outcome_prices_weigh_each_accepted_depth(costs, expected):
    table = {"1": {"0": 2}, "3": {str(i): c for i, c in enumerate(costs)}}
    drafter = AdaptiveLookupDrafter({3: 100}, {}, block_outcomes=table)
    tokens = [1, 7, 3, 1]  # Zero, one and two hits have probabilities 1/2, 1/4 and 1/4.
    assert drafter.propose(tokens, 2) == expected
    assert drafter.propose_tree(tokens, 2) == DraftTree.chain(expected)


def test_block_outcome_prices_learn_from_history_and_keep_sibling_costs():
    table = {1: {0: 2}, 3: {0: 8, 1: 8, 2: 0.125}}
    drafter = AdaptiveLookupDrafter({}, {3: 0.1}, block_outcomes=table)
    table[3][2] = 1000
    assert drafter.propose([1, 7, 3, 1], 2) == []
    assert drafter.propose([1, 7, 3] * 12 + [1], 2) == [7, 3]
    assert drafter.propose_tree([4, 9], 1) == DraftTree.from_branches([[9], [4]])
    assert drafter.propose_tree([4, 9], 1, max_nodes=1) == DraftTree.chain([])


@pytest.mark.parametrize("surface", [
    [], {"01": {0: 1}}, {10: {}}, {2: {1: 1}},
    {2: {0: 1, 2: 2}}, {2: {0: 2, "0": 1}}, {2: {False: 3, 1: 2}},
    {2: {0: 1, 1: float("inf")}}, {"2": {0: 1, 1: 1}, 2: {0: 1, 1: 2}},
])
def test_block_outcome_prices_reject_incomplete_or_invalid_shapes(surface):
    with pytest.raises(ValueError):
        AdaptiveLookupDrafter({1: 2}, {}, block_outcomes=surface)


def test_uniform_block_outcome_prices_match_scalar_choices_at_each_budget():
    costs = {1: 2.0, 2: 2.5, 3: 2.75, 5: 3.0, 9: 3.75}
    grid = {rows: {hits: cost for hits in range(rows)} for rows, cost in costs.items()}
    scalar = AdaptiveLookupDrafter(costs)
    measured = AdaptiveLookupDrafter(block_outcomes=grid)
    tokens = [4, 7, 4, 8, 4, 9, 4, 7, 4, 8] * 2
    for end in range(1, len(tokens) + 1):
        for budget in (1, 2, 4, 8):
            assert measured.propose(tokens[:end], budget) == scalar.propose(tokens[:end], budget)


@pytest.mark.parametrize("width", [1, 3, 5, 6, 7])
@pytest.mark.parametrize("outcomes", [False, True])
def test_prices_intermediate_copy_lengths(width, outcomes):
    rows = width + 1  # One row is the pending token.
    if outcomes:
        grid = {rows: {hits: 0.5 + hits / 16 for hits in range(rows)}}
        drafter = AdaptiveLookupDrafter({1: 2}, block_outcomes=grid)
    else:
        drafter = AdaptiveLookupDrafter({1: 2, rows: 0.5})
    path = list(range(10, 18))
    history = [3, *path, 3]
    assert drafter.propose(history, 8) == path[:width]
    assert drafter.propose_tree(history, 8) == DraftTree.chain(path[:width])
    assert drafter.propose(history, width - 1) == []
    assert drafter.propose_tree(history, 8, max_nodes=width - 1) == DraftTree.chain([])


@pytest.mark.parametrize("outcomes", [False, True])
def test_copy_survival_reads_each_priced_step_once(outcomes):
    costs = {1: 8, 3: 4, 6: 2, 9: 1}
    grid = {rows: {hits: cost + hits / 64 for hits in range(rows)} for rows, cost in costs.items()}
    drafter = AdaptiveLookupDrafter(block_outcomes=grid) if outcomes else AdaptiveLookupDrafter(costs)
    path = list(range(10, 18))
    tokens = [3, *path, 3]
    reads = []

    class Feedback(defaultdict):
        def get(self, key, default=None):
            if key[:2] == (None, "copy"):
                reads.append(key[2])
            return super().get(key, default)

    drafter.after_prefill()
    drafter.propose(tokens[:2], 2)
    history = drafter._request.history
    history.survival = Feedback(history.survival.default_factory, history.survival)
    assert drafter.propose_tree(tokens, 8, max_nodes=5) == DraftTree.chain(path[:5])
    assert reads == list(range(1, 6))
    assert drafter.propose(tokens, 8) == path
    assert reads == list(range(1, 9))

    reads.clear()
    assert drafter.propose([*tokens, path[0]], 5) == path[1:6]
    assert reads == list(range(1, 6))  # The newly confirmed token changes the estimates.
    drafter.finish_request()
