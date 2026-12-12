"""Core datatypes shared across DART.

Decode-loop invariant (used by the engine and all verifiers)
------------------------------------------------------------
At the start of every round:

  * ``committed`` is the full token sequence so far (prompt + generated).
  * The target KV cache covers everything except the pending block.
  * ``pending_block`` holds the most recently committed tokens whose KV
    entries have not been computed yet (length 1 in exact modes; approx
    mode grows it between verify rounds).

A verify round feeds ``[pending block, d_1 .. d_K]`` through the target in
one pass.  The logits after consuming position ``i`` give the target's
prediction for the *next* token, so one forward pass simultaneously
(a) computes the missing KV entries, (b) checks every draft token against
the target argmax, and (c) yields the correction/bonus token.  Each round
therefore commits between 1 and K+1 tokens, and plain greedy decoding is
exactly the K=0 case of the same code path.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, Optional

Lane = Literal[
    "target_only",
    "mtp",
    "ngram",
    "ar_draft",
    "diffusion",
    "compressed_kv",
    "sparse_kv",
    "block_sparse_kv",
]

# exact          - greedy verification; numerical equality needs a reference check
# exact_sampling - speculative sampling; target *distribution* preserved
# approx         - greedy commits with verification skipped some rounds
Mode = Literal["exact", "exact_sampling", "approx"]


@dataclass
class DecodeConfig:
    """User-facing decoding configuration (docs/design.md §11)."""

    mode: Mode = "exact"
    max_new_tokens: int = 256
    # Optional label for the trusted target (docs/design.md §11); when
    # set it is reported in metadata["target_model"] instead of the autodetected
    # class name. Purely informational - the engine's actual target is fixed.
    target_model: Optional[str] = None
    # Restrict which lanes DART may draft with (docs/design.md §11).
    # None = no restriction; target_only is always permitted as the fallback.
    allowed_lanes: Optional[list[str]] = None
    # Draft sizing knobs (lane-specific code may override per round).
    draft_len: int = 4
    canvas_len: int = 32
    # Sampling mode (exact_sampling).
    temperature: float = 1.0
    # Approx mode: verify every Nth round, commit drafts unverified between.
    verify_every: int = 1
    # Scheduler hint (exactness is derived from ``mode``, not set here).
    prompt_kind: Literal["code", "json", "chat", "math", "rag", "agent"] = "chat"
    seed: Optional[int] = None
    # Where the full-precision verifier KV lives (reported in metadata, docs/design.md §2.4).
    full_kv_residency: Literal["gpu", "cpu_pinned"] = "gpu"
    # Tree verification packs at most this many draft nodes per round, besides the pending token.
    max_tree_nodes: int = 15

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.mode not in ("exact", "exact_sampling", "approx"):
            raise ValueError(f"unknown mode {self.mode!r}")
        for name, minimum in (
            ("max_new_tokens", 0), ("draft_len", 0), ("canvas_len", 0), ("verify_every", 1), ("max_tree_nodes", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be finite and >= 0")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError("seed must be an integer or None")
        if self.full_kv_residency not in ("gpu", "cpu_pinned"):
            raise ValueError("full_kv_residency must be 'gpu' or 'cpu_pinned'")
        if self.allowed_lanes is not None and (
            not isinstance(self.allowed_lanes, list)
            or any(not isinstance(lane, str) for lane in self.allowed_lanes)
        ):
            raise ValueError("allowed_lanes must be a list of names or None")


def _check_parent(index: int, parent: int) -> None:
    if type(parent) is not int or not -1 <= parent < index:
        raise ValueError(f"node {index}: parent {parent} must be -1 or a preceding index")


@dataclass
class DraftTree:
    """Packed draft tree.  ``parent[i]`` is the index of node i's parent
    (-1 = child of the committed prefix).  Parents must precede children
    in the packing (topological order)."""

    tokens: list[int]
    parent: list[int]

    def __post_init__(self) -> None:
        self._check_size()
        for index, parent in enumerate(self.parent):
            _check_parent(index, parent)

    def _check_size(self) -> None:
        if len(self.tokens) != len(self.parent):
            raise ValueError("tokens and parent must have equal length")

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def depths(self) -> list[int]:
        self._check_size()
        depths: list[int] = []
        for index, parent in enumerate(self.parent):
            _check_parent(index, parent)
            depths.append(0 if parent < 0 else depths[parent] + 1)
        return depths

    def truncate(self, max_tokens: int, *, max_nodes: int | None = None) -> "DraftTree":
        """Keep nodes within the depth budget, in packing order, up to the node limit."""
        self._check_size()
        if max_nodes is not None and (type(max_nodes) is not int or max_nodes < 0):
            raise ValueError("max_nodes must be a nonnegative integer")
        count = len(self) if max_nodes is None else min(len(self), max_nodes)
        if max_tokens >= count:
            if count == len(self):
                for index, parent in enumerate(self.parent):
                    _check_parent(index, parent)
            return self.limit(count)  # A path cannot be longer than the number of kept nodes.
        if max_tokens <= 0:
            return DraftTree([], []) if self.tokens else self

        slots = {-1: (-1, 0)}  # Packed parent and depth of its children.
        parents = []
        for index, parent in enumerate(self.parent):
            _check_parent(index, parent)
            kept_parent = slots.get(parent)
            if kept_parent is None or not kept_parent[1] < max_tokens:
                continue
            new_parent, depth = kept_parent
            slots[index] = (len(parents), depth + 1)
            parents.append(new_parent)
            if len(parents) == count:
                break
        if len(parents) == len(self):
            return self
        return DraftTree([self.tokens[i] for i in slots if i != -1], parents)

    def limit(self, max_nodes: int) -> "DraftTree":
        """Keep the first ``max_nodes`` packed nodes; parents precede children."""
        if len(self.tokens) <= max_nodes:
            return self
        return DraftTree(self.tokens[:max_nodes], self.parent[:max_nodes])

    @classmethod
    def chain(cls, tokens: list[int]) -> "DraftTree":
        """A linear block as a degenerate tree (parent = previous node)."""
        return cls(list(tokens), [i - 1 for i in range(len(tokens))])

    @classmethod
    def from_branches(cls, branches: Iterable[Iterable[int]], *, max_nodes: int | None = None) -> "DraftTree":
        """Pack independent candidate continuations, sharing common prefixes.

        Branches that start with the same tokens share nodes (a trie), so
        proposing [[a, b], [a, c]] costs three packed nodes, not four.
        With a node limit, stop reading branches as soon as the tree is full.
        """
        if max_nodes is not None:
            if type(max_nodes) is not int or max_nodes < 0:
                raise ValueError("max_nodes must be a nonnegative integer")
            if max_nodes == 0:
                return cls([], [])
        tokens: list[int] = []
        parent: list[int] = []
        # trie: (parent_idx, token) -> node_idx
        seen: dict[tuple[int, int], int] = {}
        for branch in branches:
            p = -1
            for tok in branch:
                token = int(tok)
                key = (p, token)
                idx = seen.get(key)
                if idx is None:
                    tokens.append(token)
                    parent.append(p)
                    if len(tokens) == max_nodes:
                        return cls(tokens, parent)
                    idx = len(tokens) - 1
                    seen[key] = idx
                p = idx
        return cls(tokens, parent)


@dataclass
class VerifyResult:
    """Outcome of one verify round.

    ``committed`` always holds at least one token: the accepted draft
    prefix plus the target's correction token (on mismatch) or bonus token
    (on full acceptance).  In both cases the final element came from the
    target's own computation, so it becomes the next round's pending token.
    """

    committed: list[int]
    n_draft_proposed: int
    n_draft_accepted: int
    all_accepted: bool
    finished: bool  # an EOS token was committed (committed is truncated at it)
    # Approx mode: how many previously-committed unverified tokens turned
    # out NOT to be the target argmax (0 in exact mode by construction).
    pending_divergence: int = 0
    # Predictive entropy (nats) of the target at the last on-trajectory
    # position this round - a scheduler difficulty signal, NOT part of the
    # verification contract, so it is excluded from equality (the block and
    # reference verifiers may differ here by fp rounding).
    entropy: float = field(default=0.0, compare=False)
    hidden_index: int = field(default=-1, compare=False)  # Row that predicted the new pending token.

    def __post_init__(self) -> None:
        if not self.committed:
            raise ValueError("a verify round must commit at least one token")
        if self.n_draft_accepted > self.n_draft_proposed:
            raise ValueError("accepted drafts cannot exceed proposed drafts")


@dataclass
class RoundRecord:
    """Per-round trace entry for metrics/debugging."""

    round_idx: int
    lane: str
    n_draft_proposed: int
    n_draft_accepted: int
    n_committed: int
    draft_ms: float
    verify_ms: float
    verifier: str = "block"  # "none" for approx rounds that skip verification


@dataclass
class GenerationOutput:
    """Result of ``DartEngine.generate``.

    Metadata separates ``greedy_verified`` from ``exact_greedy_equivalent``.
    The latter is None because the engine does not run a reference comparison.
    Floating-point results can depend on block shape, precision and backend.
    """

    token_ids: list[int]  # generated tokens only (no prompt)
    text: Optional[str]
    metadata: dict
    rounds: list[RoundRecord] = field(default_factory=list)


@dataclass
class DecodeState:
    """Scheduler input state (docs/design.md §10)."""

    context_len: int
    generated_len: int
    gpu_free_gb: float
    batch_size: int
    prompt_kind: Literal["code", "json", "chat", "math", "rag", "agent"]
    exact_required: bool
    entropy_ewma: float
    acceptance_ewma: dict[str, float]
    kv_transfer_ms: float
    target_step_ms: float
    max_draft_tokens: Optional[int] = None  # Output/replay cap on drafts; None means unspecified.
    max_tree_nodes: Optional[int] = None
    default_verifier: str = "block"  # Used by actions without an explicit verifier.
    chain_only_lanes: frozenset[str] = frozenset()  # Native tree and block execute the same chain.


@dataclass
class DecodeAction:
    """Scheduler output action (docs/design.md §10)."""

    lane: Lane
    draft_len: int
    canvas_len: int
    kv_bits: int
    verify_every: int
    denoise_steps: int
    exact_mode: bool
    verifier: Optional[str] = None  # None keeps the engine's verifier
