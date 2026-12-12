"""Choose greedy, linear or branched lookup from measured verification costs."""

from __future__ import annotations

import operator
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from itertools import pairwise
from math import fsum
from numbers import Real
from sys import float_info
from threading import local

from dart.runtime.types import DraftTree

_MAX_ROOTS = 15
_PAIR_DEPTH = 4
_ROOT_WIDTHS = {f"roots{n}": n for n in (2, 4, 8, _MAX_ROOTS)}
_ROW_KEYS = {str(rows): rows for rows in range(17)}


def _token_key(token):
    try:
        return operator.index(token)  # Integer tensors can hash by identity.
    except TypeError:
        return token


def _row_count(key, minimum: int, maximum: int) -> int:
    rows = _ROW_KEYS.get(key, key)  # JSON object keys are strings.
    if type(rows) is not int or not minimum <= rows <= maximum:
        raise ValueError(f"verification costs require integer row counts from {minimum} to {maximum}")
    return rows


def _elapsed(cost) -> float:
    if isinstance(cost, bool) or not isinstance(cost, Real) or not 0 < cost <= float_info.max or float(cost) == 0:
        raise ValueError("verification costs must be positive and finite")
    return float(cost)


def _costs(values: Mapping, minimum_rows: int, maximum_rows: int = 16) -> dict[int, float]:
    if not isinstance(values, Mapping):
        raise ValueError("verification costs must map row counts to elapsed times")
    result = {}
    for key, cost in values.items():
        rows = _row_count(key, minimum_rows, maximum_rows)
        if rows in result:
            raise ValueError(f"duplicate verification cost for {rows} rows")
        result[rows] = _elapsed(cost)
    return result


def _depth_costs(values, depth, label):
    curve = _costs(values, 0, depth)
    if len(curve) != depth + 1:
        raise ValueError(f"{label} require every accepted depth from 0 to {depth}")
    return curve


def _outcome_price(curve):
    if all(value == curve[0] for value in curve.values()):
        return curve[0]
    return tuple(curve[i] for i in range(len(curve)))


def lookup_tree_template(parents: Sequence[int]) -> DraftTree:
    """Build a bounded branching template from packed parent indices."""
    if (not isinstance(parents, Sequence) or isinstance(parents, (str, bytes, bytearray))
            or not 2 <= len(parents) <= 15):
        raise ValueError("tree parents must describe 2 to 15 nodes")
    tree = DraftTree(list(range(len(parents))), list(parents))
    if len(set(tree.parent)) == len(tree):
        raise ValueError("the selected tree must have a branch")
    return tree


def _pair_layout(parents):
    starts = [i for i, parent in enumerate(parents) if parent != i - 1]
    if len(starts) != 1:
        return False
    first = starts[0]  # The second path starts after the first is packed.
    shared = parents[first] + 1
    return first <= _PAIR_DEPTH and shared + len(parents) - first <= _PAIR_DEPTH


def _layout_prices(entries):
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes, bytearray)):
        raise ValueError("tree_layouts must be a sequence of layout prices")
    prices = {}
    for entry in entries:
        if not isinstance(entry, Mapping) or entry.keys() not in ({"parents", "cost"}, {"parents", "outcomes"}):
            raise ValueError("each tree layout needs parents and either a cost or outcomes")
        tree = lookup_tree_template(entry["parents"])
        parents = tuple(tree.parent)
        if parents in prices:
            raise ValueError("duplicate tree layout price")
        if "outcomes" in entry:
            curve = _depth_costs(entry["outcomes"], max(tree.depths) + 1, "tree outcomes")
            prices[parents] = {"parents": tree.parent, "outcomes": curve}
        else:
            prices[parents] = {"parents": tree.parent, "cost": _elapsed(entry["cost"])}
    return list(prices.values())


def lookup_cost_tables(tables: Mapping | None) -> dict:
    """Validate measured costs and normalize row keys from Python or JSON."""
    if not isinstance(tables, Mapping) or tables.keys() - {"block_costs", "tree_costs", "block_outcomes", "tree_layouts"}:
        raise ValueError("lookup costs require block_costs or block_outcomes and optional tree_costs or tree_layouts")
    block = _costs(tables.get("block_costs", {}), 1)
    result = {"block_costs": block, "tree_costs": _costs(tables.get("tree_costs", {}), 3)}
    if "tree_layouts" in tables:
        result["tree_layouts"] = _layout_prices(tables["tree_layouts"])
    if "block_outcomes" in tables:
        supplied = tables["block_outcomes"]
        if not isinstance(supplied, Mapping):
            raise ValueError("block_outcomes must map row counts to accepted-depth costs")
        outcomes = {}
        for key, entries in supplied.items():
            rows = _row_count(key, 1, 16)
            if rows in outcomes:
                raise ValueError(f"duplicate block outcomes for {rows} rows")
            curve = _depth_costs(entries, rows - 1, f"block outcomes for {rows} rows")
            outcomes[rows] = curve
            block[rows] = curve[0]  # The measured curve replaces the scalar at this width.
        result["block_outcomes"] = outcomes
    if 1 not in block:
        raise ValueError("lookup block costs must include one row for greedy decoding")
    return result


class _History:
    def __init__(self, eos: frozenset[int], copy_depth: int = 8, root_widths=_ROOT_WIDTHS, *,
                 track_pairs: bool = True) -> None:
        self.eos = eos
        self.track_pairs = track_pairs
        self.copy_depth = copy_depth
        self.copy_window = max(8, copy_depth)  # Compare eight tokens to distinguish branches.
        self.root_widths = root_widths
        self.tokens: list[int] = []
        self.positions: dict[int, list[int]] = defaultdict(list)
        self._indexed: dict[int, int] = {}
        self._tails: dict[tuple[int, ...], tuple[tuple[int, ...], ...]] = {}
        self._indexable = True
        self.roots: list[int] = []
        self._repeated_roots = 0
        self.root_hits = [0] * _MAX_ROOTS
        self.root_trials = 0
        self._new_run = 0
        self._run_hits = 0
        self._run_trials = 0
        self.survival = defaultdict(lambda: [0, 0])
        self._copy_survival: list[float] = []
        self.pending = []
        self.context = (0, False)
        self.copies = {}

    def _rank_root(self, token: int, count: int) -> None:
        roots = self.roots
        if token in self.eos or (len(roots) == _MAX_ROOTS and count < len(self.positions[roots[-1]])):
            return
        if count == 1:
            index = self._repeated_roots  # New tokens lead the singletons.
        else:
            if count == 2:
                self._repeated_roots = min(_MAX_ROOTS, self._repeated_roots + 1)
            if token in roots:
                roots.remove(token)
            index = 0
            while index < len(roots) and len(self.positions[roots[index]]) > count:
                index += 1
        roots.insert(index, token)  # The most recent token wins a frequency tie.
        if len(roots) > _MAX_ROOTS:
            roots.pop()

    def _index_complete_tails(self, positions):
        tokens = self.tokens
        token = tokens[-1]
        scanned = self._indexed.get(token, 0)
        while positions[scanned] + self.copy_window < len(tokens):
            end = positions[scanned]
            tail = tuple(tokens[end + 1:end + 1 + self.copy_window])
            for width in range(1, min(4, end + 1) + 1):
                suffix = tuple(tokens[end + 1 - width:end + 1])
                previous = self._tails.get(suffix, ())
                if not previous or previous[0] != tail:
                    keep = previous[:1]
                    if self.copy_window > 8 and keep and keep[0][:8] == tail[:8]:
                        keep = previous[1:]  # The same branch has a newer continuation.
                    self._tails[suffix] = (tail, *keep)
            scanned += 1
        self._indexed[token] = scanned
        return positions[scanned:]

    def _continuations(self):
        tokens = self.tokens
        positions = self.positions[tokens[-1]]
        indexed = len(positions) >= 32 and positions[-1] - positions[-3] >= self.copy_window and self._indexable
        if indexed:
            positions = self._index_complete_tails(positions)
        best = 0
        branches = []
        prefix = head = None
        for index in range(len(positions) - 2, -1, -1):
            end = positions[index]
            if end + 1 < best:
                break
            if best == 4:  # Only a distinct path for the same suffix can still help.
                if tokens[end - 3:end] == prefix and tokens[end + 1:end + 9] != head:
                    branches.append(tuple(tokens[end + 1:end + 1 + self.copy_window]))
                    return best, branches
                continue
            length = 1  # The position list already matches the last token.
            while length < 4 and length <= end and tokens[end - length] == tokens[-1 - length]:
                length += 1
            if length > best:
                best = length
                branches.clear()
                if best == 4:
                    prefix = tokens[-4:-1]
                    head = tokens[end + 1:end + 9]
            if length < best or len(branches) == 2:
                continue
            path = tuple(tokens[end + 1:end + 1 + self.copy_window])
            if not branches or path[:8] != branches[0][:8]:
                branches.append(path)
        if indexed:
            for length in range(4, 0, -1):
                if length < best:
                    break
                older = self._tails.get(tuple(tokens[-length:]), ())
                if not older:
                    continue
                if length > best:
                    return length, list(older)
                if branches[0][:8] == older[0][:8]:
                    older = older[1:]
                branches.extend(older[:2 - len(branches)])
                break
        return best, branches

    def _copy_offers(self):
        if not self.copy_depth and not self.track_pairs:
            return (1, False), {}  # A repeat rules out root offers.
        length, branches = self._continuations()
        context = (min(length, 2), len(branches) == 2)
        if not branches:
            return context, {}
        paths = []
        for branch in branches:
            stop = next((i for i, token in enumerate(branch) if token in self.eos), len(branch))
            if stop:
                paths.append(branch[:stop])  # A matching EOS already ends the target step.
                if not self.track_pairs:
                    break
        offers = {"copy": (paths[0][:self.copy_depth],)} if paths and self.copy_depth else {}
        if len(paths) == 2:
            left, right = paths[0][:_PAIR_DEPTH], paths[1][:_PAIR_DEPTH]
            if left != right:
                offers["pair"] = (left, right)
        return context, offers

    def offer_shapes(self, max_tokens, copy_widths):
        if self.context[0]:
            for name, branches in self.copies.items():
                if name == "copy":
                    path = branches[0]
                    limit = min(len(path), max_tokens)
                    for width in copy_widths:
                        if width > limit:
                            break
                        yield name, width, width, (path[:width],)
                    continue
                paths = tuple(dict.fromkeys(path[:max_tokens] for path in branches))
                depth = max(map(len, paths))
                nodes = len({path[:i] for path in paths for i in range(1, len(path) + 1)})
                yield name, depth, nodes, paths
        elif self.roots:
            available = len(self.roots)
            for name, width in self.root_widths.items():
                yield name, 1, min(width, available), ()  # Each root is one node.
                if width >= available:
                    break

    def append(self, token: int) -> None:
        self._copy_survival.clear()  # The new observation changes the copy odds.
        if type(token) is not int:
            token = _token_key(token)
            if type(token) is not int:
                self._indexable = False
        positions = self.positions[token]
        if not self.context[0] and self.roots:
            self.root_trials += 1
            try:
                rank = self.roots.index(token) if positions else -1
            except ValueError:
                rank = -1
            if rank >= 0:
                self.root_hits[rank] += 1
            if self._new_run >= 2:
                self._run_trials += 1
                self._run_hits += rank >= 0
        pending = []
        for context, name, depth, paths in self.pending:
            hit = False
            remaining = []
            for path in paths:
                if path[depth - 1] == token:
                    hit = True
                    if depth < len(path):
                        remaining.append(path)
            for key in (context, None):
                count = self.survival[key, name, depth]
                count[0] += hit
                count[1] += 1
            if remaining:
                pending.append((context, name, depth + 1, remaining))
        positions.append(len(self.tokens))
        if self.root_widths:
            self._rank_root(token, len(positions))
        self.tokens.append(token)
        if len(positions) == 1:  # No earlier suffix ends in this token.
            self._new_run += 1
            self.context, self.copies = (0, False), {}
        else:
            self._new_run = 0
            self.context, self.copies = self._copy_offers()
            pending.extend((self.context, name, 1, paths) for name, paths in self.copies.items())
        self.pending = pending

    def _path_survival(self, name, depth):
        if not self.context[0]:
            hits = sum(self.root_hits[:self.root_widths[name]])
            trials = self.root_trials + 1
            prior = (hits + 0.5) / trials
            chance = (hits + prior) / trials
            if self._new_run >= 2:
                limit = (self._run_hits + 0.5) / (self._run_trials + 1)  # A hit on any ranked root.
                chance = min(chance, limit)
            return (chance,)
        curve = self._copy_survival if name == "copy" else []
        survival = curve[-1] if curve else 1.0
        for step in range(len(curve) + 1, depth + 1):
            hits, seen = self.survival.get((None, name, step), (0, 0))
            prior = (hits + 0.5) / (seen + 1)
            hits, seen = self.survival.get((self.context, name, step), (0, 0))
            survival *= (hits + prior) / (seen + 1)
            curve.append(survival)
        return curve[:depth]

    def expected_advance(self, name, depth):
        advance = 1.0
        for survival in self._path_survival(name, depth):
            advance += survival
        return advance

    def cost_per_token(self, name, depth, cost):
        if not isinstance(cost, tuple):
            return cost / self.expected_advance(name, depth)
        reach = (1.0, *self._path_survival(name, depth), 0.0)
        advance = sum(reach)
        return fsum(elapsed * ((before - after) / advance)  # Exactly this many drafts survive.
                    for elapsed, (before, after) in zip(cost, pairwise(reach), strict=True))


class AdaptiveLookupDrafter:
    """Price recent continuations and frequent roots using confirmed tokens.

    Costs are elapsed times in any common unit, keyed by forward row count
    including the pending token. Optional block_outcomes maps each measured
    width to costs at every accepted depth. It overrides scalar block prices
    at those widths. A tree_layouts entry supplies parents and either a scalar
    cost or outcomes keyed by accepted depth, from zero through the longest path.
    It overrides tree_costs for that exact packing. Supply block row 1 for greedy fallback.
    Missing shapes are skipped. With the tree verifier the drafter can choose
    several branches, including shorter forks with an exact layout price.
    The block verifier uses linear candidates. A measured copy can use up to
    fifteen draft positions. Requests longer than max_history use greedy fallback.
    """

    name = "adaptive_lookup"
    requires_entropy = False

    def __init__(self, block_costs: Mapping[int | str, float] | None = None,
                 tree_costs: Mapping[int | str, float] | None = None, *,
                 block_outcomes: Mapping | None = None, tree_layouts: Sequence[Mapping] | None = None,
                 max_history: int = 1024, eos_token_ids: Collection[int] = ()) -> None:
        raw = {"block_costs": {} if block_costs is None else block_costs,
               "tree_costs": {} if tree_costs is None else tree_costs}
        if block_outcomes is not None:
            raw["block_outcomes"] = block_outcomes
        if tree_layouts is not None:
            raw["tree_layouts"] = tree_layouts
        tables = lookup_cost_tables(raw)
        self._block = tables["block_costs"]
        self._copy_widths = tuple(rows - 1 for rows in sorted(self._block) if rows > 1)
        self._copy_depth = max(self._block) - 1
        for rows, curve in tables.get("block_outcomes", {}).items():
            self._block[rows] = _outcome_price(curve)
        self._tree = tables["tree_costs"]
        self._layouts = {}
        root_widths = {rows - 1 for rows in self._tree}
        if 2 in self._block:
            root_widths.add(2)  # With just one root available, use the two-row block price.
        for entry in tables.get("tree_layouts", ()):
            parents = tuple(entry["parents"])
            cost = _outcome_price(entry["outcomes"]) if "outcomes" in entry else entry["cost"]
            self._layouts.setdefault(len(parents) + 1, {})[parents] = cost
            if all(parent == -1 for parent in parents):
                root_widths.add(len(parents))
        self._root_widths = {f"roots{width}": width for width in sorted(root_widths)}
        self._min_tree_rows = min(self._tree.keys() | self._layouts.keys(), default=17)
        collapsed = any(width <= _PAIR_DEPTH for width in self._copy_widths)  # A pair can share a single path.
        self._track_pairs = (
            collapsed or any(rows <= 1 + 2 * _PAIR_DEPTH for rows in self._tree)
            or any(_pair_layout(parents) for layouts in self._layouts.values() for parents in layouts)
        )
        if type(max_history) is not int or not 1 <= max_history <= 1024:
            raise ValueError("max_history must be an integer from 1 to 1024")
        self._max_history = max_history
        self._eos = frozenset(map(_token_key, eos_token_ids))
        self._request = local()

    def after_prefill(self) -> None:
        self._request.history = None

    def finish_request(self) -> None:
        if hasattr(self._request, "history"):
            del self._request.history

    def observe(self, result) -> None:
        pass  # The next committed prefix supplies all feedback.

    def _fork_cost(self, nodes, first, shared, fallback=None):
        layouts = self._layouts.get(nodes + 1)
        if layouts is None:
            return fallback
        # Pack the first path, then attach the second at the last shared node.
        parents = (*range(-1, first - 1), shared - 1, *range(first, nodes - 1))
        return layouts.get(parents, fallback)

    def _priced_shapes(self, history, max_tokens, max_nodes, allow_tree):
        for name, depth, nodes, paths in history.offer_shapes(max_tokens, self._copy_widths):
            if nodes == depth:
                cost = self._block.get(nodes + 1)
            elif not allow_tree:
                continue
            elif name == "pair" and self._layouts:
                left, right = map(len, paths)
                shared = left + right - nodes
                for limit in range(shared + 1, depth):
                    first = min(left, limit)
                    size = first + min(right, limit) - shared
                    if size > max_nodes:
                        break  # Deeper prefixes can only add nodes.
                    cost = self._fork_cost(size, first, shared)
                    if cost is not None:
                        yield name, limit, size, tuple(path[:limit] for path in paths), cost
                cost = self._fork_cost(nodes, left, shared, self._tree.get(nodes + 1))
            else:
                cost = self._tree.get(nodes + 1)
                if not paths and nodes + 1 in self._layouts:
                    cost = self._layouts[nodes + 1].get((-1,) * nodes, cost)
            if nodes <= max_nodes and cost is not None:
                yield name, depth, nodes, paths, cost

    def _choose(self, committed, max_tokens, max_nodes, eos, allow_tree):
        if len(committed) > self._max_history:
            if hasattr(self._request, "history"):
                self._request.history = None
            return ()
        if not committed or max_tokens <= 0 or max_nodes == 0:
            return ()
        copy_fits = self._copy_widths and self._copy_widths[0] <= min(max_tokens, max_nodes, len(committed))
        if not copy_fits and (not allow_tree or self._min_tree_rows > max_nodes + 1):
            return ()  # A later round can index the confirmed prefix if its budget grows.
        history = getattr(self._request, "history", None)
        if history is None or history.eos != eos or committed[:len(history.tokens)] != history.tokens:
            history = _History(eos, self._copy_depth, self._root_widths, track_pairs=self._track_pairs)
        for token in committed[len(history.tokens):]:
            history.append(token)
        if hasattr(self._request, "history"):
            self._request.history = history

        best = (self._block[1], 1)
        choice = ()
        root_bound = None
        if not history.context[0] and allow_tree and len(self._root_widths) > 1:
            widest = next(reversed(self._root_widths))
            root_bound = history.expected_advance(widest, 1)  # Wider fans include every narrower hit.
        for name, depth, nodes, paths, cost in self._priced_shapes(history, max_tokens, max_nodes, allow_tree):
            if root_bound is not None and not isinstance(cost, tuple) and cost / root_bound >= best[0]:
                continue  # Root widths grow in order, so ties cannot win.
            rank = (history.cost_per_token(name, depth, cost), nodes + 1)
            if rank < best:
                best, choice = rank, paths
        if not history.context[0] and best[1] > 1:
            return tuple((token,) for token in history.roots[:best[1] - 1])  # One row is pending.
        return choice

    def propose(self, committed: list[int], max_tokens: int) -> list[int]:
        paths = self._choose(committed, max_tokens, 15, self._eos, False)
        return list(max(paths, key=len)) if paths else []

    def propose_tree(self, committed: list[int], max_tokens: int, *, max_nodes: int | None = None,
                     eos_token_ids: Collection[int] | None = None) -> DraftTree:
        if max_nodes is not None and (type(max_nodes) is not int or max_nodes < 0):
            raise ValueError("max_nodes must be a nonnegative integer or None")
        limit = 15 if max_nodes is None else min(15, max_nodes)
        eos = self._eos if eos_token_ids is None else frozenset(map(_token_key, eos_token_ids))
        paths = self._choose(committed, min(max_tokens, limit), limit, eos, True)
        return DraftTree.from_branches(paths)
