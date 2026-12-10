"""N-gram / prompt-lookup drafter.

Zero-model speculative decoding: find the most recent earlier occurrence of
the current suffix n-gram in the sequence and propose the tokens that
followed it.  Surprisingly strong on code, RAG, and editing workloads,
where output repeats spans of the context - and completely free, which
makes it the canonical "cheap lane" for the scheduler.

With the tree verifier (verification/tree_verify.py), ``propose_tree``
returns *several* historical continuations of the suffix as candidate
branches - when the context contains more than one way the span continued,
the single verify pass can accept whichever one the target picks.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from numbers import Integral

from dart.runtime.types import VerifyResult
from dart.verification.tree_verify import DraftTree

_RECENT_WINDOW = 32


def _shared_prefix(history, start, branches, limit):
    longest = 0
    for branch in branches:
        end = min(len(branch), limit)
        if end <= longest:
            continue
        i = 0
        while i < end and int(history[start + i]) == int(branch[i]):
            i += 1
        if i == limit:
            return i
        longest = max(longest, i)
    return longest


def _recent_first_index(committed: list[int], start: int, end: int) -> Callable[[int, int, int], int]:
    split = end - _RECENT_WINDOW
    recent = committed[end - 1:split - 1:-1]
    older = None

    def index(token: int, lower: int, upper: int) -> int:
        nonlocal older
        if lower < _RECENT_WINDOW:
            try:
                return recent.index(token, lower, upper)
            except ValueError:
                if upper <= _RECENT_WINDOW:
                    raise
        if older is None:
            before = start - 1 if start else None
            older = committed[split - 1:before:-1]  # Load older tokens on a miss.
        offset = older.index(token, max(0, lower - _RECENT_WINDOW), upper - _RECENT_WINDOW)
        return _RECENT_WINDOW + offset

    return index


def _wide_suffix_lengths(committed: list[int], start: int, minimum: int, maximum: int) -> Iterator[int]:
    yield maximum
    # Prefix lengths in the reversed window are suffix matches in the original history.
    borders = [0] * (maximum - 1)
    matched = best = 0
    for offset in range(1, len(committed) - start):
        token = committed[-1 - offset]
        while matched and token != committed[-1 - matched]:
            matched = borders[matched - 1]
        if token == committed[-1 - matched]:
            matched += 1
            if matched == maximum - 1:
                yield matched
                return
            best = max(best, matched)
        if offset < len(borders):
            borders[offset] = matched
    if best >= minimum:
        yield best


class NGramDrafter:
    name = "ngram"
    requires_entropy = False

    def __init__(
        self,
        max_ngram: int = 4,
        min_ngram: int = 1,
        tree_width: int = 3,
        max_scan: int | None = None,
    ) -> None:
        """``max_scan`` bounds how far back (in tokens) the suffix search
        looks.  The scan is O(context x n) per round - linear-in-context
        drafting is fine at chat lengths but becomes the round bottleneck
        in the long-context regime DART targets, so cap it there (recency
        also correlates with match quality on code/edit workloads).  None
        scans the full context (v0.1 behavior)."""
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError("require 1 <= min_ngram <= max_ngram")
        if isinstance(tree_width, bool) or not isinstance(tree_width, Integral) or tree_width < 1:
            raise ValueError("tree_width must be an integer >= 1")
        if max_scan is not None and max_scan < 1:
            raise ValueError("max_scan must be >= 1 (or None for unbounded)")
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram
        self.tree_width = int(tree_width)
        self.max_scan = max_scan

    def _continuations(
        self, committed: list[int], max_tokens: int, limit: int, eos_token_ids: Collection[int] = (),
        max_nodes: int | None = None,
    ) -> Iterator[list[int]]:
        """Distinct continuations of the longest matching suffix, most recent first."""
        if max_tokens <= 0:
            return
        seq_len = len(committed)
        scan_from = 0 if self.max_scan is None else max(0, seq_len - self.max_scan)
        stop = seq_len - scan_from - self.min_ngram
        if stop <= 0:
            return
        window_size = seq_len - 1 - scan_from
        if window_size > 256:
            index = _recent_first_index(committed, scan_from, seq_len - 1)
        else:
            candidates = committed[scan_from:seq_len - 1]
            candidates.reverse()
            index = candidates.index
        last = committed[-1]
        try:
            first = index(last, 0, stop)  # Every suffix ends in this token.
        except ValueError:
            return
        found: list[list[int]] = []
        room = max_nodes if max_nodes is not None and max_nodes < limit * max_tokens else None
        longest = min(self.max_ngram, window_size - first)
        if longest - self.min_ngram >= 32:
            lengths = _wide_suffix_lengths(committed, scan_from, self.min_ngram, longest)
        else:
            lengths = iter(range(longest, self.min_ngram - 1, -1))
        for n in lengths:
            pattern = committed[seq_len - n :]
            offset, stop = first, window_size - n + 1
            while True:
                start = seq_len - n - 1 - offset
                if committed[start : start + n] == pattern:
                    begin = start + n
                    size = max_tokens
                    if room is not None and size > room:
                        extra = min(size, seq_len - begin) - room
                        if extra > 0:
                            size = room + _shared_prefix(committed, begin, found, extra)  # Shared nodes already fit.
                    path = committed[begin:begin + size]
                    duplicate = path in found
                    if not duplicate and eos_token_ids:
                        for i, token in enumerate(path):
                            if int(token) in eos_token_ids:
                                if i + 1 < len(path):
                                    path = path[:i + 1]
                                    duplicate = path in found
                                break
                    if not duplicate:
                        yield path
                        if len(found) + 1 == limit:
                            return
                        if room is not None:
                            room -= len(path)
                            if found:
                                room += _shared_prefix(path, 0, found, len(path))
                        found.append(path)
                if offset + 1 >= stop:
                    break
                try:
                    offset = index(last, offset + 1, stop)
                except ValueError:
                    break
            if found:
                break  # branches from one n keep the recency semantics clean

    def propose(self, committed: list[int], max_tokens: int) -> list[int]:
        return next(self._continuations(committed, max_tokens, limit=1), [])

    def propose_tree(
        self, committed: list[int], max_tokens: int, *, max_nodes: int | None = None,
        eos_token_ids: Collection[int] = (),
    ) -> DraftTree:
        branches = self._continuations(committed, max_tokens, self.tree_width, eos_token_ids, max_nodes)
        return DraftTree.from_branches(branches, max_nodes=max_nodes)

    def observe(self, result: VerifyResult) -> None:
        pass
