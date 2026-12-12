"""Compare full and cached HF scores for blocks and greedy generations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from dart.models.target import _accepts_logits_to_keep
from dart.verification.differential import (
    CheckFailure,
    GenerationCase,
    InvalidCheckCase,
    _eos_index,
    _tokens,
)
from dart.verification.state_checks import (
    _cache_pairs,
    _check_reference_storage,
    _finite_matches,
    _reference_forward,
    _score_failure,
    _validate_tolerances,
)


@dataclass(frozen=True)
class ForwardComparison:
    failures: tuple[CheckFailure, ...]
    logits_bitwise: bool = False
    cache_bitwise: bool = False

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class PredictionComparison:
    failures: tuple[CheckFailure, ...]
    cache_bitwise: bool = False

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class ForwardCheck:
    candidate_full: ForwardComparison
    candidate_incremental: ForwardComparison
    incremental_full: ForwardComparison
    predictions_full: PredictionComparison | None = None
    predictions_incremental: PredictionComparison | None = None
    reference_prefill_length: int | None = None

    @property
    def passed(self) -> bool:
        return all(check is None or check.passed for check in (
            self.candidate_full, self.candidate_incremental, self.incremental_full,
            self.predictions_full, self.predictions_incremental,
        ))


@dataclass
class _Snapshot:
    logits: torch.Tensor
    cache: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    length: int
    prefill_logits: torch.Tensor
    hidden: tuple[torch.Tensor | None, torch.Tensor | None] | None


def _cache_views(cache):
    pairs = _cache_pairs(cache, read_only=True)
    if not pairs:
        raise ValueError("forward checks require a populated KV cache")
    return tuple(pairs)


def _copy_cache(cache):
    return tuple(tuple(tensor.detach().clone() for tensor in pair) for pair in _cache_views(cache))


def _snapshot(logits, cache, length, prefill_logits, hidden):
    return _Snapshot(logits.detach().clone(), _copy_cache(cache), length, prefill_logits, hidden)


def _check_reference_output(output, rows, length, vocab):
    if output.logits.shape != (1, rows, vocab):
        raise ValueError("reference returned an invalid logit shape")
    cache = output.past_key_values
    if hasattr(cache, "get_seq_length") and int(cache.get_seq_length()) != length:
        raise ValueError("reference returned an invalid cache length")
    pairs = _cache_pairs(cache)
    if not pairs or any(t.ndim != 4 or t.shape[-2] != length for pair in pairs for t in pair):
        raise ValueError("reference returned invalid cache shapes")


def _store_reference_hidden(output, start, end, length, stored=None):
    states = getattr(output, "hidden_states", None)
    rows = states[-1] if isinstance(states, (tuple, list)) and states else None
    if (not isinstance(rows, torch.Tensor) or rows.ndim != 3
            or rows.shape[:2] != (1, end - start) or not rows.shape[-1]):
        raise ValueError("reference returned an invalid hidden state shape")
    if stored is None:
        stored = rows.new_empty((length, rows.shape[-1]))
    elif (rows.shape[-1], rows.dtype, rows.device) != (stored.shape[-1], stored.dtype, stored.device):
        raise ValueError("reference changed hidden state width, dtype or device")
    stored[start:end].copy_(rows[0])  # Later calls can reuse the reference buffer.
    return stored


def _hidden_parts(rows, prefix_length):
    return (rows[:prefix_length], rows[prefix_length:]) if rows is not None else None


def _cached_reference(model, prefix, tokens, prefill_length, hidden_options, *, last_only=False):
    start = len(prefix) if prefill_length is None else prefill_length
    stride = len(tokens) if prefill_length is None else 1
    ids = torch.tensor([prefix + tokens], dtype=torch.long, device=model.device)
    mask = torch.ones_like(ids)
    vocab = model.config.vocab_size
    options = {"logits_to_keep": 1} if last_only and _accepts_logits_to_keep(model.forward) else {}
    output = model(input_ids=ids[:, :start], attention_mask=mask[:, :start], use_cache=True, **options, **hidden_options)
    _check_reference_output(output, 1 if options else start, start, vocab)
    if not tokens:  # The prompt alone decided the entire output.
        return _snapshot(output.logits[0, :0], output.past_key_values, start, output.logits[0, -1].clone(), None)
    hidden = _store_reference_hidden(output, 0, start, ids.shape[1]) if hidden_options else None
    score_format = output.logits.dtype, output.logits.device
    for pos in range(start, ids.shape[1], stride):
        if pos == len(prefix):
            prefill_logits = output.logits[0, -1].detach().clone()
        cache = output.past_key_values
        del output
        end = pos + stride
        output = model(input_ids=ids[:, pos:end], attention_mask=mask[:, :end], past_key_values=cache,
                       use_cache=True, **hidden_options)
        _check_reference_output(output, stride, end, vocab)
        if hidden is not None:
            _store_reference_hidden(output, pos, end, ids.shape[1], hidden)
        if prefill_length is not None and (output.logits.dtype, output.logits.device) != score_format:
            raise ValueError("reference changed logit dtype or device during tokenwise decoding")
        if pos == len(prefix):
            logits = output.logits.new_empty((len(tokens), vocab))
        if pos >= len(prefix):
            logits[pos - len(prefix):end - len(prefix)].copy_(output.logits[0])
    return _Snapshot(logits, _copy_cache(output.past_key_values), ids.shape[1], prefill_logits,
                     _hidden_parts(hidden, len(prefix)))


def _same_bits(actual, expected):
    return torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _equal(actual, expected, *, atol, rtol):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, False
    actual = actual.to(expected.device)
    bitwise = _same_bits(actual, expected)
    close = bool(_finite_matches(actual, expected, atol=atol, rtol=rtol).all())
    return close, bitwise


def _compare_cache(pairs, length, expected, *, atol, rtol):
    failures = []
    if length != expected.length:
        failures.append(CheckFailure("cache_length", detail="cache lengths differ"))
    cache_bitwise = len(pairs) == len(expected.cache)
    if not cache_bitwise:
        failures.append(CheckFailure("cache_layers", detail="cache layer counts differ"))
    for index, (a, e) in enumerate(zip(pairs, expected.cache)):
        for name, got, wanted in zip(("keys", "values"), a, e):
            close, bitwise = _equal(got, wanted, atol=atol, rtol=rtol)
            cache_bitwise = cache_bitwise and bitwise
            if not close:
                failures.append(CheckFailure("cache_values", index, f"{name} shape, dtype or values differ"))
    return failures, cache_bitwise


def _compare_logits(actual, expected, *, atol, rtol, prefix=""):
    if actual.shape != expected.shape:
        return [CheckFailure(prefix + "logits_shape", detail="logit shapes differ")], False
    actual = actual.to(expected.device)
    failures = []
    if actual.argmax(-1).tolist() != expected.argmax(-1).tolist():
        failures.append(CheckFailure(prefix + "tokens", detail="next-token IDs differ"))
    failure = _score_failure(actual, expected, prefix + "logits", atol=atol, rtol=rtol)
    if failure is not None:
        failures.append(failure)
    return failures, actual.dtype == expected.dtype and _same_bits(actual, expected)


def _compare_hidden(actual, expected, *, atol, rtol):
    if expected is None:
        return []
    failures = []
    for kind, rows, wanted in zip(("prefill_hidden", "block_hidden"), actual, expected, strict=True):
        if not isinstance(rows, torch.Tensor) or rows.shape != wanted.shape or rows.dtype != wanted.dtype:
            failures.append(CheckFailure(kind, detail="hidden state shape or dtype differs"))
            continue
        matches = _finite_matches(rows.to(wanted.device), wanted, atol=atol, rtol=rtol)
        if not matches.all():
            index = int((~matches).flatten().byte().argmax())
            row, component = divmod(index, wanted.shape[1])
            failures.append(CheckFailure(kind, row, f"hidden component {component} differs"))
    return failures


def _compare(actual, expected, *, atol, rtol):
    failures, logits_bitwise = _compare_logits(actual.logits, expected.logits, atol=atol, rtol=rtol)
    prompt, _ = _compare_logits(actual.prefill_logits, expected.prefill_logits, atol=atol, rtol=rtol, prefix="prefill_")
    cache_failures, cache_bitwise = _compare_cache(actual.cache, actual.length, expected, atol=atol, rtol=rtol)
    hidden = _compare_hidden(actual.hidden, expected.hidden, atol=atol, rtol=rtol)
    return ForwardComparison((*prompt, *failures, *cache_failures, *hidden), logits_bitwise, cache_bitwise)


def _compare_predictions(ids, prefill_logits, pairs, length, hidden, expected, *, atol, rtol):
    prompt, _ = _compare_logits(prefill_logits, expected.prefill_logits, atol=atol, rtol=rtol, prefix="prefill_")
    failures, cache_bitwise = _compare_cache(pairs, length, expected, atol=atol, rtol=rtol)
    wanted = tuple(expected.logits.argmax(-1).tolist())
    if ids != wanted:
        first = next((i for i, (a, b) in enumerate(zip(ids, wanted)) if a != b), min(len(ids), len(wanted)))
        failures.append(CheckFailure("tokens", first, "compact next-token IDs differ"))
    failures.extend(_compare_hidden(hidden, expected.hidden, atol=atol, rtol=rtol))
    return PredictionComparison((*prompt, *failures), cache_bitwise)


def _candidate_prefill(target, prefix, recording):
    state, logits = target.prefill(list(prefix))
    hidden = getattr(target, "last_hidden_block", None) if recording else None
    return state, logits.detach().clone(), hidden.detach().clone() if isinstance(hidden, torch.Tensor) else None


def _check_block(target, prefix, tokens, references, *, recording, atol, rtol):
    state, prefill_logits, prefill_hidden = _candidate_prefill(target, prefix, recording)
    logits = target.forward_block(state, list(tokens))
    hidden = (prefill_hidden, getattr(target, "last_hidden_block", None)) if recording else None
    block = _Snapshot(logits, _cache_views(state.cache), state.seq_len, prefill_logits, hidden)
    return tuple(_compare(block, ref, atol=atol, rtol=rtol) for ref in references)


def _validate(target, reference, prefix, tokens):
    for values in (prefix, tokens):
        if (not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values
                or any(type(token) is not int or token < 0 for token in values)):
            raise InvalidCheckCase("provide nonempty sequences of nonnegative integer token IDs")
    if len(tokens) > 16:
        raise InvalidCheckCase("forward checks support at most 16 block tokens")
    if target.model is reference or target.model.training or reference.training:
        raise ValueError("use separate eval-mode target and reference models")
    _check_reference_storage(target.model, reference)
    context = min(target.model.config.max_position_embeddings, reference.config.max_position_embeddings)
    if len(prefix) + len(tokens) > context:
        raise InvalidCheckCase("prefix and block exceed the model context limit")
    vocab = min(target.model.config.vocab_size, reference.config.vocab_size)
    if max((*prefix, *tokens)) >= vocab:
        raise InvalidCheckCase("token ID is outside the model vocabulary")


@torch.inference_mode()
def check_forward_paths(target, reference_model, prefix: Sequence[int], tokens: Sequence[int], *,
                        atol: float = 2e-6, rtol: float = 2e-5,
                        reference_prefill_length: int | None = None) -> ForwardCheck:
    """Check one block of 1..16 tokens with three independent cache paths.

    Supply idle, separate eval-mode models with matching weights and settings.
    The reference computes the full sequence and a separate cached forward.
    By default it prefills the supplied prefix and appends the block in one call.
    Set reference_prefill_length to the original prompt length to advance through
    the remaining prefix and block one token at a time. The target uses its own
    prefill and block methods in both modes. Each pair checks the next-token logits
    and winning ID at the end of the supplied prefix and on every block row.
    Targets recording hidden states also check every prompt and block hidden row.
    The logits_bitwise flag describes the block rows. Every comparison must pass.
    Targets with compact predictions enabled also check their IDs and KV from
    a fresh prefill against the same two references. Logit and cache dtypes
    are preserved and must match within each pair.
    Reference errors propagate; candidate errors remain failed comparisons.
    Results retain no tensors and write no files. This is a local forward check,
    not a generation, EOS, tree, performance or all-input correctness check.
    """
    _validate_tolerances(atol, rtol)
    _validate(target, reference_model, prefix, tokens)
    prefix, tokens = tuple(prefix), tuple(tokens)
    if reference_prefill_length is not None and (type(reference_prefill_length) is not int
                                                or not 1 <= reference_prefill_length <= len(prefix)):
        raise InvalidCheckCase("reference_prefill_length must be an integer from 1 through the prefix length")
    length, width = len(prefix) + len(tokens), len(tokens)
    recording = getattr(target, "record_hidden", False)
    hidden_options = {"output_hidden_states": True} if recording else {}
    output = _reference_forward(reference_model, (*prefix, *tokens), **hidden_options)
    _check_reference_output(output, length, length, reference_model.config.vocab_size)
    hidden = _store_reference_hidden(output, 0, length, length) if recording else None
    full = _snapshot(output.logits[0, -width:], output.past_key_values, length,
                     output.logits[0, -width - 1].detach().clone(), _hidden_parts(hidden, len(prefix)))
    del output
    incremental = _cached_reference(reference_model, prefix, tokens, reference_prefill_length, hidden_options)
    reference_check = _compare(incremental, full, atol=atol, rtol=rtol)
    try:
        against_full, against_incremental = _check_block(
            target, prefix, tokens, (full, incremental), recording=recording, atol=atol, rtol=rtol,
        )
    except Exception as error:
        failure = ForwardComparison((CheckFailure("exception", detail=f"{type(error).__name__}: {error}"),))
        against_full = against_incremental = failure
    predictions_full = predictions_incremental = None
    if getattr(target, "capture_predictions", False):
        try:
            state, prefill_logits, prefill_hidden = _candidate_prefill(target, prefix, recording)
            ids = _tokens(target.forward_predictions(state, list(tokens)))
            pairs = _cache_pairs(state.cache, read_only=True)
            hidden = (prefill_hidden, getattr(target, "last_hidden_block", None)) if recording else None
            predictions_full = _compare_predictions(ids, prefill_logits, pairs, state.seq_len, hidden, full,
                                                   atol=atol, rtol=rtol)
            predictions_incremental = _compare_predictions(ids, prefill_logits, pairs, state.seq_len, hidden, incremental,
                                                          atol=atol, rtol=rtol)
        except Exception as error:
            failure = PredictionComparison((CheckFailure("exception", detail=f"{type(error).__name__}: {error}"),))
            predictions_full = predictions_incremental = failure
    return ForwardCheck(against_full, against_incremental, reference_check, predictions_full, predictions_incremental,
                        reference_prefill_length)


@torch.inference_mode()
def check_greedy_reference(model, case: GenerationCase, token_ids: Sequence[int], *,
                           eos_token_ids: Sequence[int] | None = None,
                           atol: float = 2e-6, rtol: float = 2e-5) -> ForwardComparison:
    """Check a saved greedy output against full and tokenwise HF forwards.

    Supply an idle eval model and the generated IDs without the prompt. The
    output must end at EOS or the budget. Check each winner, every score and
    the final cache before the last token. Score indices start at the first
    generated token. Pass the stop IDs used for generation if they differ
    from the model defaults. No candidate runs and no model outputs are retained.
    """
    _validate_tolerances(atol, rtol)
    if model.training:
        raise ValueError("use an eval-mode reference model")
    if len(case.prompt) + case.max_new_tokens > min(1024, model.config.max_position_embeddings):
        raise InvalidCheckCase("case exceeds the reference check context limit")
    tokens = _tokens(token_ids)
    vocab = model.config.vocab_size
    if not tokens or len(tokens) > case.max_new_tokens or max((*case.prompt, *tokens)) >= vocab:
        raise InvalidCheckCase("supply a nonempty output within budget and vocabulary")
    if eos_token_ids is None:
        eos = getattr(model.generation_config, "eos_token_id", None)
        if eos is None:
            eos = model.config.eos_token_id
        eos_token_ids = (eos,) if isinstance(eos, int) else eos or ()
    stop = _eos_index(tokens, frozenset(_tokens(eos_token_ids)))
    if len(tokens) != (case.max_new_tokens if stop is None else stop + 1):
        raise InvalidCheckCase("output must stop at the first EOS or the token budget")

    inputs = case.prompt + tokens[:-1]
    output = _reference_forward(model, inputs)
    _check_reference_output(output, len(inputs), len(inputs), vocab)
    scores = output.logits[0, len(case.prompt) - 1:].clone()
    full = _Snapshot(scores[1:], _copy_cache(output.past_key_values), len(inputs), scores[0], None)
    del output
    cached = _cached_reference(model, case.prompt, tokens[:-1], len(case.prompt), {}, last_only=True)
    actual = torch.cat((cached.prefill_logits[None], cached.logits))
    failures = []
    step_ids, full_ids = actual.argmax(-1).tolist(), scores.argmax(-1).tolist()
    for i, (token, step, whole) in enumerate(zip(tokens, step_ids, full_ids, strict=True)):
        if token != step or token != whole:
            failures.append(CheckFailure("tokens", i, f"cached {step}, full {whole}, expected {token}"))
            break
    diff = _score_failure(actual, scores, "logits", atol=atol, rtol=rtol)
    if diff:
        failures.append(diff)
    cache, exact = _compare_cache(cached.cache, cached.length, full, atol=atol, rtol=rtol)
    same = actual.dtype == scores.dtype and _same_bits(actual, scores)
    return ForwardComparison((*failures, *cache), same, exact)
