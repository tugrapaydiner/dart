from __future__ import annotations

import copy
import gc
import json
import weakref
from contextlib import closing
from dataclasses import asdict
from functools import wraps
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from dart.models.replay import CudaGraphTarget
from dart.models.target import TargetModel
from dart.verification import forward_checks
from dart.verification.differential import GenerationCase, InvalidCheckCase, hf_decoder
from dart.verification.forward_checks import check_forward_paths
from dart.verification.state_checks import (
    RoundCase,
    check_verifier_state,
    compare_verifier_states,
)
from dart.verification.state_sequences import StateOperation, check_state_sequence


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    def forbidden(*args, **kwargs):
        pytest.fail("CPU forward check touched CUDA")
    for name in ("init", "Stream", "CUDAGraph", "current_stream", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    yield
    torch.set_num_threads(threads)


def models(kv=1):
    torch.manual_seed(61)
    config = LlamaConfig(vocab_size=67, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=kv, max_position_embeddings=64,
                         bos_token_id=1, eos_token_id=None, pad_token_id=0, attn_implementation="eager")
    model = LlamaForCausalLM(config).eval()
    return TargetModel(model), copy.deepcopy(model).eval()


def shift_cached(model, monkeypatch, *, full_value=None, cached_value=None):
    forward = model.forward
    def shifted(*args, **kwargs):
        cache = kwargs.get("past_key_values")
        cached = cache is not None and cache.get_seq_length() > 0
        output = forward(*args, **kwargs)
        if full_value is not None:
            output.logits = torch.full_like(output.logits, cached_value if cached else full_value)
        elif cached:
            output.logits = output.logits + 0.125
        return output
    monkeypatch.setattr(model, "forward", shifted)


@pytest.mark.parametrize("kv", [1, 2])
@pytest.mark.parametrize("width", [1, 4, 16])
def test_full_and_cached_paths_agree_at_context_boundary(kv, width):
    target, reference = models(kv)
    report = check_forward_paths(target, reference, [5] * (64 - width), [7] * width)
    assert report.passed, report
    assert report.candidate_incremental.logits_bitwise and report.candidate_incremental.cache_bitwise
    json.dumps(asdict(report), allow_nan=False)


def test_reference_control_distinguishes_otherwise_identical_failures(monkeypatch):
    old_reports, reports = [], []
    for reference_shift in (False, True):
        target, reference = models()
        with monkeypatch.context() as scope:
            shift_cached(target.model, scope)
            if reference_shift:
                shift_cached(reference, scope)
            old_reports.append(check_state_sequence(target, reference, [StateOperation("a", "prefill", (5, 6, 7)),
                                                                         StateOperation("a", "forward", (11, 13))]))
            reports.append(check_forward_paths(target, reference, (5, 6, 7), (11, 13)))
    assert old_reports[0] == old_reports[1] and not old_reports[0].passed
    assert all(not report.passed and not report.candidate_full.passed for report in reports)
    assert not reports[0].candidate_incremental.passed and reports[0].incremental_full.passed
    assert reports[1].candidate_incremental.passed and not reports[1].incremental_full.passed
    assert reports[1].candidate_incremental.logits_bitwise


def test_closeness_to_both_references_does_not_waive_reference_disagreement(monkeypatch):
    target, reference = models()
    shift_cached(target.model, monkeypatch, full_value=0.00015, cached_value=0.00015)
    shift_cached(reference, monkeypatch, full_value=0.0003, cached_value=0.0)
    report = check_forward_paths(target, reference, (5, 6, 7), (11,), atol=0.0002, rtol=0)
    assert report.candidate_full.passed and report.candidate_incremental.passed
    assert not report.incremental_full.passed and not report.passed


@pytest.mark.parametrize("fault", ["nan", "inf", "argmax", "shape", "cache_values", "cache_dtype", "cache_length", "cache_layers", "exception"])
def test_candidate_faults_remain_failed_with_valid_reference_controls(monkeypatch, fault):
    target, reference = models()
    forward = target.forward_block
    def broken(state, tokens):
        logits = forward(state, tokens)
        if fault in ("nan", "inf"):
            logits[0, 0] = float(fault)
        elif fault == "argmax":
            logits[0, (int(logits[0].argmax()) + 1) % logits.shape[-1]] = 100
        elif fault == "shape":
            logits = logits[:-1]
        elif fault == "cache_values":
            state.cache.layers[0].keys.add_(0.125)
        elif fault == "cache_dtype":
            state.cache.layers[0].keys = state.cache.layers[0].keys.half()
        elif fault == "cache_length":
            state.cache.crop(1)
        elif fault == "cache_layers":
            state.cache.layers.append(state.cache.layers[0])
        else:
            raise RuntimeError("candidate failed")
        return logits
    monkeypatch.setattr(target, "forward_block", broken)
    report = check_forward_paths(target, reference, (5, 6, 7), (11, 13))
    assert report.incremental_full.passed
    assert not report.passed and not report.candidate_full.passed and not report.candidate_incremental.passed


def test_equal_nonfinite_logits_still_fail(monkeypatch):
    target, reference = models()
    for model in (target.model, reference):
        shift_cached(model, monkeypatch, full_value=float("inf"), cached_value=float("inf"))
    report = check_forward_paths(target, reference, (5, 6), (11,))
    assert all(not check.passed and check.logits_bitwise for check in (
        report.candidate_full, report.candidate_incremental, report.incremental_full,
    ))


def test_logit_dtype_difference_is_not_hidden_by_conversion(monkeypatch):
    target, reference = models()
    forward = target.forward_block
    monkeypatch.setattr(target, "forward_block", lambda state, tokens: forward(state, tokens).double())
    report = check_forward_paths(target, reference, (5, 6), (11,))
    assert report.incremental_full.passed and not report.passed
    assert not report.candidate_full.passed and not report.candidate_incremental.logits_bitwise


@pytest.mark.parametrize("stage, kind", [("prefill", "prefill_hidden"), ("block", "block_hidden"),
                                         ("compact", "block_hidden")])
@pytest.mark.parametrize("fault", ["value", "dtype", "missing", "nonfinite"])
def test_recorded_hidden_rows_detect_candidate_faults(monkeypatch, stage, kind, fault):
    target, reference = models()
    target.record_hidden = True
    original_prefill, original_block = target.prefill, target.forward_block

    def damage():
        rows = target.last_hidden_block
        if fault == "value":
            rows[1, 3] += 1
        elif fault == "nonfinite":
            rows[1, 3] = float("inf")
        else:
            target.last_hidden_block = rows.half() if fault == "dtype" else None

    def prefill(*args):
        result = original_prefill(*args)
        if stage == "prefill":
            damage()
        return result

    def block(*args):
        rows = original_block(*args)
        if stage == "block":
            damage()
        return rows

    def compact(*args):
        ids = original_block(*args).argmax(-1).tolist()
        if stage == "compact":
            damage()
        return ids

    monkeypatch.setattr(target, "prefill", prefill)
    monkeypatch.setattr(target, "forward_block", block)
    monkeypatch.setattr(target, "capture_predictions", True, raising=False)
    monkeypatch.setattr(target, "forward_predictions", compact, raising=False)
    result = check_forward_paths(target, reference, [2, 3, 5, 7], [11, 13, 17], reference_prefill_length=2)
    assert result.incremental_full.passed
    for check, affected in ((result.candidate_full, stage != "compact"),
                            (result.candidate_incremental, stage != "compact"),
                            (result.predictions_full, stage != "block"),
                            (result.predictions_incremental, stage != "block")):
        if affected:
            failure, = check.failures
            assert failure.kind == kind
            if fault in ("value", "nonfinite"):
                assert failure.index == 1 and "component 3" in failure.detail
        else:
            assert check.passed


@pytest.mark.parametrize("prefill_length", [None, 1, 3])
def test_recorded_hidden_rows_survive_reused_storage(monkeypatch, prefill_length):
    target, reference = models()
    target.record_hidden = True
    forward = reference.forward
    scratch = torch.empty(1, 6, 16)
    calls = []

    def reuse(*args, **kwargs):
        output = forward(*args, **kwargs)
        if kwargs.get("output_hidden_states"):
            rows = output.hidden_states[-1]
            scratch.fill_(float("nan"))
            shared = scratch[:, :rows.shape[1]]
            shared.copy_(rows)
            output.hidden_states = (shared,)
            calls.append(rows.shape[1])
        return output

    monkeypatch.setattr(reference, "forward", reuse)
    result = check_forward_paths(target, reference, [2, 3, 5], [7, 11, 13], reference_prefill_length=prefill_length)
    assert result.passed
    assert calls == ([6, 3, 3] if prefill_length is None else [6, prefill_length] + [1] * (6 - prefill_length))


def test_recorded_hidden_rows_reveal_incremental_reference_error(monkeypatch):
    target, reference = models()
    target.record_hidden = True
    forward = reference.forward

    def wrong(*args, **kwargs):
        output = forward(*args, **kwargs)
        if kwargs.get("output_hidden_states") and kwargs["input_ids"].tolist() == [[3]]:
            output.hidden_states[-1][0, 0, 4] += 1
        return output

    monkeypatch.setattr(reference, "forward", wrong)
    result = check_forward_paths(target, reference, [2, 3, 5], [7, 11], reference_prefill_length=1)
    assert result.candidate_full.passed
    for check in (result.incremental_full, result.candidate_incremental):
        failure, = check.failures
        assert (failure.kind, failure.index) == ("prefill_hidden", 1)


@pytest.mark.parametrize("fault", ["shape", "width", "dtype"])
def test_recorded_hidden_reference_format_errors_propagate(monkeypatch, fault):
    target, reference = models()
    target.record_hidden = True
    forward = reference.forward

    def malformed(*args, **kwargs):
        output = forward(*args, **kwargs)
        if kwargs.get("output_hidden_states") and kwargs.get("past_key_values") is not None:
            rows = output.hidden_states[-1]
            if fault == "shape":
                rows = rows[0]
            else:
                rows = rows[..., :-1] if fault == "width" else rows.double()
            output.hidden_states = (rows,)
        return output

    monkeypatch.setattr(reference, "forward", malformed)
    monkeypatch.setattr(target, "prefill", lambda *args: pytest.fail("candidate ran"))
    with pytest.raises(ValueError, match="reference.*hidden state"):
        check_forward_paths(target, reference, [2, 3, 5], [7, 11], reference_prefill_length=1)


def test_recorded_hidden_prefill_survives_candidate_block_buffer_reuse(monkeypatch):
    target, reference = models()
    target.record_hidden = True
    block = target.forward_block

    def reuse(state, tokens):
        saved = target.last_hidden_block
        output = block(state, tokens)
        saved.copy_(target.last_hidden_block)
        target.last_hidden_block = saved
        return output

    monkeypatch.setattr(target, "forward_block", reuse)
    assert check_forward_paths(target, reference, [2, 3, 5], [7, 11, 13]).passed


@pytest.mark.parametrize(("fault", "kind"), [
    ("winner", "prefill_tokens"), ("value", "prefill_logits"), ("dtype", "prefill_logits"),
    ("nonfinite", "prefill_logits"), ("shape", "prefill_logits_shape"),
])
def test_prefill_forward_check_detects_fault_with_clean_block(monkeypatch, fault, kind):
    target, reference = models()
    original = target.prefill

    def damaged(prompt):
        state, scores = original(prompt)
        if fault == "winner":
            scores = scores.roll(1)
        elif fault == "value":
            scores = scores + 0.25
        elif fault == "dtype":
            scores = scores.double()
        elif fault == "nonfinite":
            scores[0] = float("nan")
        else:
            scores = scores.unsqueeze(0)
        return state, scores

    monkeypatch.setattr(target, "prefill", damaged)
    report = check_forward_paths(target, reference, (3, 5, 7), (11, 13))
    assert report.incremental_full.passed and not report.passed
    for check in (report.candidate_full, report.candidate_incremental):
        assert kind in {f.kind for f in check.failures}
        assert all(f.kind.startswith("prefill_") for f in check.failures)


@pytest.mark.parametrize("damage_full", [False, True])
def test_prefill_forward_check_distinguishes_reference_paths(monkeypatch, damage_full):
    target, reference = models()
    original = reference.forward
    widths = []

    def changed(*args, **kwargs):
        width = kwargs["input_ids"].shape[-1]
        widths.append(width)
        output = original(*args, **kwargs)
        if width == (5 if damage_full else 3):
            output.logits[:, 2].add_(1)
        return output

    monkeypatch.setattr(reference, "forward", changed)
    report = check_forward_paths(target, reference, (3, 5, 7), (11, 13))
    assert widths == [5, 3, 2] and not report.incremental_full.passed
    assert report.candidate_full.passed is not damage_full
    assert report.candidate_incremental.passed is damage_full


def test_prefill_forward_check_detects_fault_in_second_prefill(monkeypatch):
    base, reference = models()
    with closing(CudaGraphTarget(base, capacity=16, max_block_tokens=4, capture_predictions=True, replay=False)) as target:
        original = target.prefill
        calls = []

        def damaged(prompt):
            state, scores = original(prompt)
            calls.append(state.seq_len)
            return state, scores.roll(1) if len(calls) == 2 else scores

        monkeypatch.setattr(target, "prefill", damaged)
        report = check_forward_paths(target, reference, (3, 5, 7), (11, 13))
        assert calls == [3, 3] and report.candidate_full.passed and report.candidate_incremental.passed
        assert report.incremental_full.passed and not report.passed
        for check in (report.predictions_full, report.predictions_incremental):
            assert "prefill_tokens" in {f.kind for f in check.failures}


def test_prefill_forward_check_owns_borrowed_score_rows(monkeypatch):
    target, reference = models()
    prefill, block, native = target.prefill, target.forward_block, reference.forward
    borrowed = {}

    def candidate(prompt):
        state, scores = prefill(prompt)
        borrowed["candidate"] = scores
        return state, scores

    def forward_block(state, tokens):
        borrowed.pop("candidate").fill_(50)
        return block(state, tokens)

    def reference_forward(*args, **kwargs):
        if "reference" in borrowed:
            borrowed.pop("reference").fill_(70)
        out = native(*args, **kwargs)
        if kwargs["input_ids"].shape[1] == 3:
            borrowed["reference"] = out.logits
        return out

    monkeypatch.setattr(target, "prefill", candidate)
    monkeypatch.setattr(target, "forward_block", forward_block)
    monkeypatch.setattr(reference, "forward", reference_forward)
    assert check_forward_paths(target, reference, (3, 5, 7), (11, 13)).passed and not borrowed


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("damage", [False, True])
def test_candidate_cache_views_during_forward_checks(monkeypatch, replay, damage):
    import dart.verification.forward_checks as checks
    from dart.verification.state_checks import _cache_pairs

    base, reference = models()
    target = CudaGraphTarget(base, capacity=16, max_block_tokens=4, replay=False) if replay else base
    live, comparisons = {}, []
    forward, compare = target.forward_block, checks._compare

    def candidate(state, tokens):
        scores = forward(state, tokens)
        pairs = _cache_pairs(state.cache, read_only=True)
        if damage:
            pairs[-1][1][0, 0, -1, 0] = torch.inf
        live.update(cache=state.cache, pairs=pairs, scores=scores)
        return scores

    def inspect(actual, expected, **kwargs):
        if live:
            shares_cache = all(a.data_ptr() == b.data_ptr()
                               for row, original in zip(actual.cache, live["pairs"], strict=True)
                               for a, b in zip(row, original, strict=True))
            comparisons.append((shares_cache, actual.logits.data_ptr() == live["scores"].data_ptr()))
        return compare(actual, expected, **kwargs)

    try:
        monkeypatch.setattr(target, "forward_block", candidate)
        monkeypatch.setattr(checks, "_compare", inspect)
        report = check_forward_paths(target, reference, (3, 5, 7), (11, 13))
        assert report.incremental_full.passed
        for check in (report.candidate_full, report.candidate_incremental):
            assert [f.kind for f in check.failures] == (["cache_values"] if damage else [])
        assert comparisons == [(True, True), (True, True)]
        if replay:
            assert not live["cache"]._buffer.exposed
    finally:
        if replay:
            target.close()


def test_snapshot_ownership_survives_reference_output_reuse(monkeypatch):
    target, reference = models()
    original, previous = reference.forward, []
    def reusing(*args, **kwargs):
        if previous:
            previous[0].logits.fill_(10)
            for layer in previous[0].past_key_values.layers:
                layer.keys.fill_(10)
                layer.values.fill_(10)
        output = original(*args, **kwargs)
        if kwargs.get("past_key_values") is None and kwargs["input_ids"].shape[-1] == 5:
            previous[:] = [output]
        return output
    monkeypatch.setattr(reference, "forward", reusing)
    assert check_forward_paths(target, reference, (5, 6, 7), (11, 13)).passed


@pytest.mark.parametrize("fault", ["exception", "logits_shape", "cache_shape", "cache_length"])
def test_reference_errors_abort_before_candidate(monkeypatch, fault):
    target, reference = models()
    original = reference.forward
    def broken(*args, **kwargs):
        if fault == "exception":
            raise RuntimeError("reference failed")
        output = original(*args, **kwargs)
        if fault == "logits_shape":
            output.logits = output.logits[:, -1:]
        elif fault == "cache_shape":
            output.past_key_values.layers[0].keys = output.past_key_values.layers[0].keys[:, :, :-1]
        else:
            output.past_key_values.get_seq_length = lambda: 100
        return output
    monkeypatch.setattr(reference, "forward", broken)
    monkeypatch.setattr(target, "prefill", lambda *args: pytest.fail("candidate ran after invalid reference"))
    with pytest.raises((RuntimeError, ValueError), match="reference"):
        check_forward_paths(target, reference, (5, 6, 7), (11, 13))


@pytest.mark.parametrize("prompt_len", [1, 3, 5])
def test_tokenwise_reference_starts_at_original_prompt(monkeypatch, prompt_len):
    target, reference = models()
    prefix, block = [5, 6, 7, 8, 9], [11, 13, 17]
    seq = prefix + block
    forward = reference.forward
    calls = []
    last_cache = None

    def observe(*args, **kwargs):
        nonlocal last_cache
        ids, mask = kwargs["input_ids"], kwargs["attention_mask"]
        cache = kwargs.get("past_key_values")
        start = cache.get_seq_length() if cache is not None else 0
        assert mask.tolist() == [[1] * (start + ids.shape[1])]
        if cache is not None:
            assert cache is last_cache
        calls.append(ids[0].tolist())
        out = forward(*args, **kwargs)
        last_cache = copy.deepcopy(out.past_key_values)
        out.past_key_values = last_cache
        return out

    monkeypatch.setattr(reference, "forward", observe)
    result = check_forward_paths(target, reference, prefix, block, reference_prefill_length=prompt_len)
    assert calls == [seq, seq[:prompt_len], *([token] for token in seq[prompt_len:])]
    assert result.passed and result.reference_prefill_length == prompt_len


@pytest.mark.parametrize("length,kind,row", [(5, "prefill_logits", None), (7, "logits", 1)])
def test_tokenwise_reference_finds_cached_only_score(monkeypatch, length, kind, row):
    target, reference = models()
    prefix, block = [5, 6, 7, 8, 9], [11, 13, 17]
    forward = reference.forward

    def damaged(*args, **kwargs):
        out = forward(*args, **kwargs)
        if kwargs["input_ids"].shape[1] == 1 and out.past_key_values.get_seq_length() == length:
            out.logits[0, -1, 42] += 0.5
        return out

    monkeypatch.setattr(reference, "forward", damaged)
    assert check_forward_paths(target, reference, prefix, block).passed
    result = check_forward_paths(target, reference, prefix, block, reference_prefill_length=3)
    assert result.candidate_full.passed and not result.passed
    for comparison in (result.candidate_incremental, result.incremental_full):
        failure = next(f for f in comparison.failures if f.kind == kind)
        assert "vocabulary index 42" in failure.detail
        if row is not None:
            assert failure.index == row


def test_tokenwise_reference_preserves_borrowed_logits_with_compact_predictions(monkeypatch):
    base, reference = models()
    forward = reference.forward
    borrowed = torch.empty(1, 1, reference.config.vocab_size)

    def reuse(*args, **kwargs):
        out = forward(*args, **kwargs)
        if kwargs["input_ids"].shape[1] == 1:
            out.logits = borrowed.copy_(out.logits)
        return out

    monkeypatch.setattr(reference, "forward", reuse)
    with closing(CudaGraphTarget(base, capacity=16, max_block_tokens=4, capture_predictions=True, replay=False)) as target:
        result = check_forward_paths(target, reference, [3, 5, 7], [11, 13, 17], reference_prefill_length=1)
    assert result.passed and result.predictions_full.passed and result.predictions_incremental.passed


@pytest.mark.parametrize("length", [True, 0, -1, 1.5, 4])
def test_tokenwise_reference_rejects_invalid_boundary_before_execution(monkeypatch, length):
    target, reference = models()
    monkeypatch.setattr(reference, "forward", lambda *a, **kw: pytest.fail("reference ran"))
    with pytest.raises(ValueError, match="reference_prefill_length"):
        check_forward_paths(target, reference, [3, 5, 7], [11], reference_prefill_length=length)


@pytest.mark.parametrize("fault", ["cache_length", "cache_shape", "scores_shape", "scores_dtype"])
def test_tokenwise_reference_rejects_bad_intermediate_result(monkeypatch, fault):
    target, reference = models()
    forward = reference.forward

    def damaged(*args, **kwargs):
        out = forward(*args, **kwargs)
        if kwargs["input_ids"].shape[1] == 1 and out.past_key_values.get_seq_length() == 5:
            if fault == "cache_length":
                out.past_key_values.get_seq_length = lambda: 99
            elif fault == "cache_shape":
                layer = out.past_key_values.layers[0]
                layer.values = layer.values[..., :-1, :]
            elif fault == "scores_shape":
                out.logits = out.logits[..., :-1]
            else:
                out.logits = out.logits.double()
        return out

    monkeypatch.setattr(reference, "forward", damaged)
    monkeypatch.setattr(target, "prefill", lambda *a, **kw: pytest.fail("candidate ran"))
    with pytest.raises(ValueError, match="reference"):
        check_forward_paths(target, reference, [3, 5, 7], [11, 13, 17], reference_prefill_length=2)


def test_candidate_cancellation_propagates(monkeypatch):
    target, reference = models()
    def interrupted(*args):
        raise KeyboardInterrupt("cancelled")
    monkeypatch.setattr(target, "forward_block", interrupted)
    with pytest.raises(KeyboardInterrupt):
        check_forward_paths(target, reference, (5, 6, 7), (11,))


@pytest.mark.parametrize("prefix,tokens", [([], [1]), ([1], []), ([True], [1]), ([1], [-1]), ([67], [1]),
                                         ([1] * 64, [1]), ([1], [2] * 17), ("123", [1]), ([1], iter([2]))])
def test_invalid_inputs_reject_before_execution(monkeypatch, prefix, tokens):
    target, reference = models()
    monkeypatch.setattr(reference, "forward", lambda *args, **kwargs: pytest.fail("invalid case executed"))
    with pytest.raises(ValueError):
        check_forward_paths(target, reference, prefix, tokens)


@pytest.mark.parametrize("field,value", [("atol", -1), ("atol", True), ("rtol", float("nan")), ("rtol", float("inf"))])
def test_invalid_tolerances_reject_before_execution(monkeypatch, field, value):
    target, reference = models()
    monkeypatch.setattr(reference, "forward", lambda *args, **kwargs: pytest.fail("invalid tolerance executed"))
    with pytest.raises(ValueError):
        check_forward_paths(target, reference, (5,), (7,), **{field: value})


@pytest.mark.parametrize("fault", ["same", "storage", "target_train", "reference_train"])
def test_reference_independence_and_eval_mode_are_required(fault):
    target, reference = models()
    if fault == "same":
        reference = target.model
    elif fault == "storage":
        reference.model.embed_tokens.weight = target.model.model.embed_tokens.weight
    elif fault == "target_train":
        target.model.train()
    else:
        reference.train()
    with pytest.raises(ValueError):
        check_forward_paths(target, reference, (5,), (7,))


@pytest.mark.parametrize("entry", ["block", "tree", "comparison", "sequence", "forward"])
@pytest.mark.parametrize("alias", ["parameter", "buffer_view", "external_overlap"])
def test_state_reference_storage_is_checked_before_inference(entry, alias):
    target, reference = models()
    independent = copy.deepcopy(target)
    if alias == "parameter":
        weight = target.model.lm_head.weight
        reference.lm_head.weight = torch.nn.Parameter(weight.detach(), requires_grad=False)
        with torch.no_grad():
            weight.zero_()  # This changes the reference too.
    elif alias == "buffer_view":
        backing = torch.arange(4)
        target.model.register_buffer("probe", backing[:3])
        reference.register_buffer("probe", backing[1:])
        assert target.model.probe.data_ptr() != reference.probe.data_ptr()
    else:
        backing = bytearray(16)
        left = torch.frombuffer(backing, dtype=torch.float32, count=3)
        right = torch.frombuffer(backing, dtype=torch.float32, offset=8)
        target.model.register_buffer("probe", left)
        reference.register_parameter("probe", torch.nn.Parameter(right))
        assert left.untyped_storage().data_ptr() != right.untyped_storage().data_ptr()

    calls = []
    case = RoundCase("round", (5, 7), 11, (13,), (-1,))
    with reference.register_forward_pre_hook(lambda model, args: calls.append(1)):
        with pytest.raises(ValueError, match="share tensor storage"):
            if entry == "comparison":
                compare_verifier_states({"first": independent, "second": target}, reference, case)
            elif entry == "sequence":
                check_state_sequence(target, reference, (StateOperation("a", "prefill", case.prefix),))
            elif entry == "forward":
                check_forward_paths(target, reference, case.prefix, (case.pending,))
            else:
                check_verifier_state(target, reference, case, verifier=entry, inspect_tree=entry == "tree")
    assert not calls


@pytest.mark.parametrize("reverse", [False, True])
def test_adjacent_external_storage_can_be_checked(reverse):
    target, reference = models()
    backing = bytearray(16)
    a = torch.frombuffer(backing, dtype=torch.int16, count=4)
    b = torch.frombuffer(backing, dtype=torch.uint8, offset=8)
    if reverse:
        a, b = b, a
    target.model.register_buffer("probe", a)
    target.model.register_buffer("probe_alias", a[1:])
    reference.register_buffer("probe", b)
    assert check_forward_paths(target, reference, (5, 7), (11,)).passed


def test_state_reference_storage_is_rechecked_between_candidates(monkeypatch):
    first, reference = models()
    second = copy.deepcopy(first)
    prefill = first.prefill

    def share_weight(prompt):
        second.model.lm_head.weight = reference.lm_head.weight
        return prefill(prompt)

    monkeypatch.setattr(first, "prefill", share_weight)
    monkeypatch.setattr(second, "prefill", lambda prompt: pytest.fail("aliased candidate ran"))
    with pytest.raises(ValueError, match="share tensor storage"):
        compare_verifier_states({"first": first, "second": second}, reference,
                                RoundCase("round", (5, 7), 11, (), ()))


@pytest.mark.parametrize("static", [False, True])
def test_live_caches_defaults_and_rng_are_preserved_without_retaining_outputs(monkeypatch, tmp_path, static):
    base, reference = models()
    target = CudaGraphTarget(base, capacity=8, max_block_tokens=3, replay=False) if static else base
    try:
        state, _ = target.prefill([2, 3])
        target.forward_block(state, [17])
        if static:
            live = state.cache.storage.clone()
        else:
            live = state.cache.layers[0].keys.clone()
        prefill, refs = target.prefill, []
        def remember(tokens):
            owned, logits = prefill(tokens)
            refs.append(weakref.ref(owned))
            return owned, logits
        monkeypatch.setattr(target, "prefill", remember)
        monkeypatch.chdir(tmp_path)
        rng = torch.random.get_rng_state().clone()
        defaults = copy.deepcopy(reference.generation_config.to_dict())
        first = check_forward_paths(target, reference, (5, 6, 7), (11, 13))
        second = check_forward_paths(target, reference, (5, 6, 7), (11, 13))
        assert first == second and first.passed
        gc.collect()
        assert all(ref() is None for ref in refs) and not list(tmp_path.iterdir())
        assert reference.generation_config.to_dict() == defaults and torch.equal(rng, torch.random.get_rng_state())
        assert torch.equal(state.cache.storage if static else state.cache.layers[0].keys, live)
    finally:
        if static:
            target.close()


def legacy_cache(cache, extra):
    keys = [layer.keys for layer in cache.layers]
    values = [layer.values for layer in cache.layers]
    if extra == "key":
        keys.append(keys[-1])
    if extra == "value":
        values.append(values[-1])
    return SimpleNamespace(key_cache=keys, value_cache=values, get_seq_length=cache.get_seq_length)


@pytest.mark.parametrize("extra", [None, "key", "value"])
def test_candidate_legacy_key_value_layers(monkeypatch, extra):
    target, reference = models()
    forward = target.forward_block

    def as_legacy(state, tokens):
        logits = forward(state, tokens)
        state.cache = legacy_cache(state.cache, extra)
        return logits

    monkeypatch.setattr(target, "forward_block", as_legacy)
    report = check_forward_paths(target, reference, (5, 6, 7), (11, 13))
    assert report.incremental_full.passed
    for check in (report.candidate_full, report.candidate_incremental):
        assert check.passed == (extra is None)
        if extra:
            failure, = check.failures
            assert failure.kind == "exception" and "legacy cache" in failure.detail


@pytest.mark.parametrize("path", ["full", "incremental"])
@pytest.mark.parametrize("extra", [None, "key", "value"])
def test_reference_legacy_key_value_layers(monkeypatch, path, extra):
    target, reference = models()
    forward = reference.forward

    def as_legacy(*args, **kwargs):
        output = forward(*args, **kwargs)
        full = kwargs["input_ids"].shape[1] == 5
        incremental = kwargs.get("past_key_values") is not None
        if (path == "full" and full) or (path == "incremental" and incremental):
            output.past_key_values = legacy_cache(output.past_key_values, extra)
        return output

    monkeypatch.setattr(reference, "forward", as_legacy)
    if extra is None:
        assert check_forward_paths(target, reference, (5, 6, 7), (11, 13)).passed
    else:
        monkeypatch.setattr(target, "prefill", lambda *args: pytest.fail("candidate ran with an invalid reference"))
        with pytest.raises(ValueError, match="legacy cache"):
            check_forward_paths(target, reference, (5, 6, 7), (11, 13))


@pytest.mark.parametrize(("fault", "kind"), [
    ("wrong_id", "tokens"), ("missing_id", "tokens"), ("boolean_id", "exception"),
    ("short_cache", "cache_length"), ("wrong_value", "cache_values"), ("exception", "exception"),
])
def test_compact_forward_check_detects_prediction_only_faults(monkeypatch, fault, kind):
    base, reference = models()
    target = CudaGraphTarget(base, capacity=16, max_block_tokens=4, capture_predictions=True, replay=False)
    try:
        original = target.forward_predictions

        def damaged(state, tokens):
            ids = original(state, tokens)
            if fault == "wrong_id":
                ids[1] = (ids[1] + 1) % reference.config.vocab_size
            elif fault == "missing_id":
                ids.pop()
            elif fault == "boolean_id":
                ids[0] = True
            elif fault == "short_cache":
                target.crop(state, state.seq_len - 1)
            elif fault == "wrong_value":
                state.cache.storage[0, 1, ..., 0, :].add_(1)
            else:
                raise RuntimeError("prediction failed")
            return ids

        monkeypatch.setattr(target, "forward_predictions", damaged)
        report = check_forward_paths(target, reference, (3, 5, 7), (11, 13, 17, 19))
        assert not report.passed
        assert report.candidate_full.passed and report.candidate_incremental.passed and report.incremental_full.passed
        for check in (report.predictions_full, report.predictions_incremental):
            assert kind in {f.kind for f in check.failures}
    finally:
        target.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_compact_forward_check_uses_fresh_state_and_reuses_reference(monkeypatch, enabled):
    base, reference = models()
    target = CudaGraphTarget(base, capacity=16, max_block_tokens=4, capture_predictions=enabled, replay=False)
    try:
        prefix_lengths, reference_widths = [], []
        prediction, forward = target.forward_predictions, reference.forward

        def observe(state, tokens):
            prefix_lengths.append(state.seq_len)
            return prediction(state, tokens)

        def counted(*args, **kwargs):
            reference_widths.append(kwargs["input_ids"].shape[-1])
            return forward(*args, **kwargs)

        monkeypatch.setattr(target, "forward_predictions", observe)
        monkeypatch.setattr(reference, "forward", counted)
        report = check_forward_paths(target, reference, (3, 5, 7), (11, 13))
        assert report.passed, report
        assert prefix_lengths == ([3] if enabled else [])
        assert reference_widths == [5, 3, 2]
        for check in (report.predictions_full, report.predictions_incremental):
            assert check.passed if enabled else check is None
        json.dumps(asdict(report), allow_nan=False)
    finally:
        target.close()


def test_compact_forward_check_propagates_cancellation(monkeypatch):
    base, reference = models()
    target = CudaGraphTarget(base, capacity=16, max_block_tokens=4, capture_predictions=True, replay=False)
    try:
        def cancel(*args):
            raise KeyboardInterrupt("cancelled")

        monkeypatch.setattr(target, "forward_predictions", cancel)
        with pytest.raises(KeyboardInterrupt, match="cancelled"):
            check_forward_paths(target, reference, (3, 5, 7), (11, 13))
    finally:
        target.close()


@pytest.mark.parametrize("prefill", [False, True])
def test_forward_check_locates_first_bad_score(monkeypatch, prefill):
    target, reference = models()
    if prefill:
        original = target.prefill

        def prefill_scores(*args, **kwargs):
            state, logits = original(*args, **kwargs)
            logits = logits.clone()
            logits[11] = -5000
            return state, logits

        monkeypatch.setattr(target, "prefill", prefill_scores)
    else:
        original = target.forward_block

        def block_scores(*args, **kwargs):
            logits = original(*args, **kwargs).clone()
            logits[1, 11] = logits[2, 3] = -5000
            return logits

        monkeypatch.setattr(target, "forward_block", block_scores)

    report = check_forward_paths(target, reference, (5, 6), (7, 8, 9))
    assert report.incremental_full.passed
    kind = "prefill_logits" if prefill else "logits"
    for check in (report.candidate_full, report.candidate_incremental):
        failure, = (f for f in check.failures if f.kind == kind)
        assert failure.index == (0 if prefill else 1)
        assert "vocabulary index 11" in failure.detail and "-5000" in failure.detail


@pytest.mark.parametrize("count", [1, 20])
def test_greedy_reference_checks_the_whole_output(monkeypatch, count):
    _, model = models()
    case = GenerationCase("sample", (2, 3, 5), count)
    tokens = hf_decoder(model)(case)
    calls = []
    forward = model.forward

    @wraps(forward)
    def record(*args, **kwargs):
        out = forward(*args, **kwargs)
        calls.append((kwargs["input_ids"].size(1), out.logits.size(1)))
        return out

    monkeypatch.setattr(model, "forward", record)
    result = forward_checks.check_greedy_reference(model, case, tokens)
    assert result.passed
    assert calls == [(count + 2, count + 2), (3, 1)] + [(1, 1)] * (count - 1)
    json.dumps(asdict(result))


def test_greedy_reference_checks_the_supplied_ids_even_if_both_paths_agree():
    _, model = models()
    case = GenerationCase("sample", (2, 3), 3)
    tokens = hf_decoder(model)(case)
    tokens[-1] = (tokens[-1] + 1) % model.config.vocab_size
    report = forward_checks.check_greedy_reference(model, case, tokens)
    assert not report.passed
    assert any(f.kind == "tokens" and f.index == 2 for f in report.failures)


@pytest.mark.parametrize("index", [0, 1, 18])
def test_greedy_reference_finds_the_score_in_a_reused_buffer(monkeypatch, index):
    _, model = models()
    case = GenerationCase("sample", (2, 3), 19)
    tokens = hf_decoder(model)(case)
    forward = model.forward
    buffer = torch.empty(1, 20, model.config.vocab_size)

    @wraps(forward)
    def damage(*args, **kwargs):
        out = forward(*args, **kwargs)
        out.logits = buffer[:, :out.logits.size(1)].copy_(out.logits)
        if out.logits.size(1) == 1 and out.past_key_values.get_seq_length() == index + 2:
            out.logits[0, 0, 4] -= 1
        return out

    monkeypatch.setattr(model, "forward", damage)
    result = forward_checks.check_greedy_reference(model, case, tokens)
    assert not result.passed and not result.logits_bitwise
    failure, = (f for f in result.failures if f.kind == "logits")
    assert failure.index == index and "vocabulary index 4" in failure.detail


def test_greedy_reference_checks_final_cache_even_on_early_eos(monkeypatch):
    _, model = models()
    case = GenerationCase("sample", (2, 3), 6)
    first = hf_decoder(model)(case)[0]
    model.generation_config.eos_token_id = [first, (first + 1) % model.config.vocab_size]
    assert forward_checks.check_greedy_reference(model, case, [first]).passed
    forward = model.forward

    @wraps(forward)
    def corrupt(*args, **kwargs):
        out = forward(*args, **kwargs)
        if out.logits.size(1) == 1:
            out.past_key_values.layers[0].values.add_(1)
        return out

    monkeypatch.setattr(model, "forward", corrupt)
    result = forward_checks.check_greedy_reference(model, case, [first])
    assert not result.passed and not result.cache_bitwise
    assert any(f.kind == "cache_values" for f in result.failures)


@pytest.mark.parametrize(("budget", "tokens"), [
    (0, []), (1, [1, 2]), (2, [1]), (2, [0, 1]), (1, [67]), (63, [0]), (1023, [0]),
])
def test_greedy_reference_rejects_invalid_paths_before_forward(monkeypatch, budget, tokens):
    _, model = models()
    model.config.eos_token_id = 0
    if budget == 1023:
        model.config.max_position_embeddings = 2048
    case = GenerationCase("sample", (2, 3), budget)
    monkeypatch.setattr(model, "forward", lambda **kw: pytest.fail("unexpected call"))
    with pytest.raises(InvalidCheckCase):
        forward_checks.check_greedy_reference(model, case, tokens)
