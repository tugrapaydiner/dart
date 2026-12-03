from __future__ import annotations

from contextlib import closing, contextmanager
from unittest.mock import patch

import pytest
import torch

from dart.drafters.ar_draft import ARDrafter
from dart.drafters.block_sparse_kv import BlockSparseKVDrafter
from dart.drafters.compressed_kv import CompressedKVDrafter
from dart.kv.cache import QuantSpec
from dart.models.replay import CudaGraphTarget
from dart.runtime import factory
from dart.runtime.engine import DartEngine
from dart.runtime.types import DecodeConfig
from dart.verification.block_verify import verify_block_greedy
from dart.verification.differential import GenerationCase, hf_decoder
from dart.verification.synthetic import _synthetic_models


@pytest.fixture
def models():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    target, reference = _synthetic_models(17)
    target.eos_token_ids = frozenset()
    reference.generation_config.eos_token_id = None
    reference.config.eos_token_id = None
    yield target, reference
    torch.set_num_threads(previous)


@torch.inference_mode()
def reference_proposals(model, prompt, budget, sampling, generator):
    tokens, rows = [], []
    if not budget:
        return tokens, rows
    result = model(input_ids=torch.tensor([prompt]), use_cache=True)
    for index in range(budget):
        logits = result.logits[0, -1]
        if sampling:
            row = torch.softmax(logits.float() / 0.7, -1)
            token = int(torch.multinomial(row, 1, generator=generator).item())
            rows.append(row)
        else:
            token = int(logits.argmax().item())
        tokens.append(token)
        if index + 1 < budget:
            result = model(input_ids=torch.tensor([[token]]), past_key_values=result.past_key_values,
                           use_cache=True)
    return tokens, rows


def propose(drafter, prompt, budget, sampling):
    if sampling:
        return drafter.propose_with_probs(prompt, budget)
    return drafter.propose(prompt, budget), None


@contextmanager
def count_forwards(target, *, passive=False):
    calls = []

    def record(module, args, kwargs):
        calls.append(kwargs['input_ids'].shape[-1])

    record._dart_observer = passive
    with target.model.register_forward_pre_hook(record, with_kwargs=True):
        yield calls


@pytest.mark.parametrize('sampling', [False, True])
@pytest.mark.parametrize('budget', [0, 1, 4])
def test_drafting_skips_the_unused_final_forward(models, sampling, budget):
    target, reference = models
    prompt = [5, 6, 7]
    generator = torch.Generator().manual_seed(23)
    expected, rows = reference_proposals(reference, prompt, budget, sampling, generator)
    drafter = ARDrafter(target, sample_temperature=0.7, seed=23)
    with count_forwards(target) as calls:
        actual, probabilities = propose(drafter, prompt, budget, sampling)
    assert actual == expected
    assert calls == ([len(prompt)] + [1] * (budget - 1) if budget else [])
    assert torch.equal(drafter.gen.get_state(), generator.get_state())
    if sampling and budget:
        torch.testing.assert_close(probabilities, torch.stack(rows), atol=2e-6, rtol=2e-5)
    else:
        assert probabilities is None
    if budget:
        assert drafter._state.seq_len == len(prompt) and drafter._processed == prompt
        with torch.inference_mode():
            cache = reference(input_ids=torch.tensor([prompt]), use_cache=True).past_key_values
        for actual_layer, expected_layer in zip(drafter._state.cache.layers, cache.layers, strict=True):
            torch.testing.assert_close(actual_layer.keys, expected_layer.keys, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(actual_layer.values, expected_layer.values, atol=2e-6, rtol=2e-5)
    else:
        assert drafter._state is None and drafter._processed == []


@pytest.mark.parametrize('sampling', [False, True])
@pytest.mark.parametrize('eos_offset', [1, 2, 3, 4])
def test_draft_eos_never_runs_an_extra_forward(models, sampling, eos_offset):
    target, _ = models
    prompt = [5, 6, 7]
    drafter = ARDrafter(target, sample_temperature=0.7, seed=23)
    tokens, probabilities = propose(drafter, prompt, 4, sampling)
    eos = tokens[eos_offset - 1]
    first_eos = tokens.index(eos) + 1
    assert first_eos == eos_offset
    drafter.reset()
    drafter.gen.manual_seed(23)
    target.eos_token_ids = frozenset({eos})
    head_rows = []
    with count_forwards(target) as calls, target.model.get_output_embeddings().register_forward_pre_hook(
        lambda module, args: head_rows.append(args[0].shape[1])
    ):
        actual, rows = propose(drafter, prompt, 4, sampling)
    assert actual == tokens[:first_eos]
    assert calls == [len(prompt)] + [1] * (first_eos - 1)
    assert head_rows == [1] * first_eos
    assert drafter._state.seq_len == len(prompt)
    if sampling:
        torch.testing.assert_close(rows, probabilities[:first_eos], atol=0, rtol=0)


@pytest.mark.parametrize('sampling', [False, True])
def test_repeat_extension_and_rejected_drafts_keep_reference_proposals(models, sampling):
    target, reference = models
    drafter = ARDrafter(target, sample_temperature=0.7, seed=23)
    generator = torch.Generator().manual_seed(23)
    prompt = [5, 6, 7]
    for context in [prompt, prompt, prompt + [13], prompt + [13, 17, 19], [29, 31, 37]]:
        expected, rows = reference_proposals(reference, context, 3, sampling, generator)
        actual, probabilities = propose(drafter, context, 3, sampling)
        assert actual == expected
        assert drafter._state.seq_len == len(context) and drafter._processed == context
        if sampling:
            torch.testing.assert_close(probabilities, torch.stack(rows), atol=2e-6, rtol=2e-5)
    assert torch.equal(drafter.gen.get_state(), generator.get_state())


@pytest.mark.parametrize("sizes,budget,capacity,chunks,reads", [
    ((), 5, 32, [], 4),
    ((2, 4), 8, 32, [4, 2, 1], 1),
    ((4,), 4, 32, [1, 1, 1], 3),
    ((2, 4), 8, 7, [4], 0),
])
def test_prepared_ar_greedy_steps(models, sizes, budget, capacity, chunks, reads):
    base, reference = models
    prompt = [5, 6, 7]
    width = min(budget, capacity - len(prompt) + 1)
    expected, _ = reference_proposals(reference, prompt, width, False, None)
    with closing(CudaGraphTarget(base, capacity=capacity, replay=False, capture_predictions=True,
                                 greedy_chunk_sizes=sizes)) as target:
        target.eos_token_ids = frozenset()
        drafter = ARDrafter(target)
        with patch.object(target, "forward_greedy", wraps=target.forward_greedy) as grouped, patch.object(
            target, "forward_predictions", wraps=target.forward_predictions
        ) as predictions, patch.object(target, "forward_block", wraps=target.forward_block) as scores:
            assert drafter.propose(prompt, budget) == expected
        assert [call.args[2] for call in grouped.call_args_list] == chunks
        assert predictions.call_count == reads
        scores.assert_not_called()
        assert drafter._processed == prompt and drafter._state.seq_len == len(prompt)


def test_prepared_ar_greedy_stops_inside_a_chunk_and_retries(models):
    base, reference = models
    prompt = [5, 6, 7]
    expected, _ = reference_proposals(reference, prompt, 6, False, None)
    with closing(CudaGraphTarget(base, capacity=32, replay=False, capture_predictions=True,
                                 greedy_chunk_sizes=(4,))) as target:
        target.eos_token_ids = frozenset({expected[2]})
        assert expected[2] not in expected[:2]
        drafter = ARDrafter(target)
        forward = target.forward_greedy

        def interrupt(*args):
            forward(*args)
            raise RuntimeError("interrupted after chunk")

        with patch.object(target, "forward_greedy", interrupt), pytest.raises(RuntimeError, match="after chunk"):
            drafter.propose(prompt, 6)
        assert drafter._state is None and drafter._processed == []
        with patch.object(target, "forward_greedy", wraps=forward) as grouped:
            assert drafter.propose(prompt, 6) == expected[:3]
        assert [call.args[2] for call in grouped.call_args_list] == [4]
        assert drafter._state.seq_len == len(prompt)


def test_prepared_ar_sampling_keeps_probability_rows(models):
    base, reference = models
    prompt = [5, 6, 7]
    generator = torch.Generator().manual_seed(23)
    expected, rows = reference_proposals(reference, prompt, 5, True, generator)
    with closing(CudaGraphTarget(base, capacity=32, replay=False, capture_predictions=True,
                                 greedy_chunk_sizes=(4,))) as target:
        target.eos_token_ids = frozenset()
        drafter = ARDrafter(target, sample_temperature=0.7, seed=23)
        with patch.object(target, "forward_greedy", wraps=target.forward_greedy) as grouped:
            actual, probabilities = drafter.propose_with_probs(prompt, 5)
        grouped.assert_not_called()
        assert actual == expected and torch.equal(drafter.gen.get_state(), generator.get_state())
        torch.testing.assert_close(probabilities, torch.stack(rows), atol=2e-6, rtol=2e-5)


@pytest.fixture
def counting_tokens(models):
    target, reference = models
    with torch.no_grad():
        for model in (target.model, reference):
            for layer in model.model.layers:
                layer.self_attn.o_proj.weight.zero_()
                layer.mlp.down_proj.weight.zero_()
            model.model.embed_tokens.weight.zero_()
            model.lm_head.weight.zero_()
            for token in range(3, 13):
                model.model.embed_tokens.weight[token, token] = 1
                model.lm_head.weight[token + 1, token] = 1
    return target, reference


@pytest.mark.parametrize("tail,kept", [([7, 8, 9, 10], 4), ([7, 8, 4, 3], 2), ([4, 8, 9, 10], 0)])
def test_ar_lookup_checks_a_copy_before_continuing(counting_tokens, tail, kept):
    target, reference = counting_tokens
    prompt = [5, 6, *tail, 3, 5]
    expected, _ = reference_proposals(reference, prompt, 6, False, None)
    lane = ARDrafter(target, lookup_tokens=4)
    with patch.object(target, "forward_block", wraps=target.forward_block) as blocks, patch.object(
        target, "crop", wraps=target.crop
    ) as crops:
        assert lane.propose(prompt, 6) == expected
    assert blocks.call_args_list[0].args[1] == [6, *tail]
    assert crops.call_args_list[0].args[1] == len(prompt) + kept + 1
    assert lane._state.seq_len == len(prompt) and lane._processed == prompt
    for context in (prompt, prompt + [6, 7], [4, 5]):
        expected, _ = reference_proposals(reference, context, 6, False, None)
        assert lane.propose(context, 6) == expected


@pytest.mark.parametrize("budget,block,eos,widths", [
    (0, 3, None, []), (1, 3, None, []), (8, 1, None, []),
    (8, 3, None, [2]), (6, 5, 8, [4]), (6, 5, 6, []),
])
def test_ar_lookup_respects_prepared_limits_and_eos(counting_tokens, budget, block, eos, widths):
    base, reference = counting_tokens
    prompt = [5, 6, 7, 8, 9, 10, 3, 5]
    capacity = len(prompt) + 5
    expected, _ = reference_proposals(reference, prompt, min(budget, 6), False, None)
    if eos in expected:
        expected = expected[:expected.index(eos) + 1]
    with closing(CudaGraphTarget(base, capacity=capacity, max_block_tokens=block, replay=False,
                                 capture_predictions=True)) as target:
        target.eos_token_ids = frozenset({eos}) if eos is not None else frozenset()
        lane = ARDrafter(target, lookup_tokens=6)
        with patch("dart.drafters.ar_draft.verify_block_greedy", wraps=verify_block_greedy) as check:
            assert lane.propose(prompt, budget) == expected
        assert [len(call.args[3]) for call in check.call_args_list] == widths
        assert lane._state.seq_len == len(prompt) if budget else lane._state is None


def test_ar_lookup_failure_discards_partial_draft(counting_tokens):
    target, reference = counting_tokens
    lane = ARDrafter(target, lookup_tokens=4)
    prompt = [5, 6, 7, 8, 9, 10, 3, 5]
    original = target.forward_block

    def interrupt(state, tokens):
        original(state, tokens)
        assert len(tokens) > 1
        raise RuntimeError("interrupted copy")

    with patch.object(target, "forward_block", interrupt), pytest.raises(RuntimeError, match="interrupted copy"):
        lane.propose(prompt, 6)
    assert lane._state is None and lane._processed == []
    expected, _ = reference_proposals(reference, prompt, 6, False, None)
    assert lane.propose(prompt, 6) == expected


def test_ar_lookup_config_and_sampling(counting_tokens, monkeypatch):
    target, _ = counting_tokens
    monkeypatch.setattr(factory, "build_target", lambda spec: target)
    lane = factory.build_lane("ar_draft", {"lookup_tokens": 4}, target)
    plain = ARDrafter(target)
    prompt = [5, 6, 7, 8, 9, 10, 3, 5]
    with count_forwards(target) as calls:
        assert lane.propose(prompt, 6) == [6, 7, 8, 9, 10, 11]
    assert calls == [len(prompt), 5]
    lane.reset()
    with patch("dart.drafters.ar_draft.verify_block_greedy", side_effect=AssertionError):
        actual, rows = lane.propose_with_probs(prompt, 6)
        expected, probabilities = plain.propose_with_probs(prompt, 6)
    assert actual == expected and torch.equal(rows, probabilities)
    assert torch.equal(lane.gen.get_state(), plain.gen.get_state())


@pytest.mark.parametrize("width", [True, -3, 1, 2.5])
def test_ar_lookup_rejects_invalid_width_before_loading(models, width):
    target, _ = models
    with pytest.raises(ValueError, match="lookup_tokens"):
        ARDrafter(target, lookup_tokens=width)
    with patch.object(factory, "build_target", side_effect=AssertionError), pytest.raises(ValueError, match="lookup_tokens"):
        factory.build_lane("ar_draft", {"lookup_tokens": width}, target)


@pytest.mark.parametrize('budget', [1, 4])
def test_compressed_drafting_also_skips_the_unused_forward(models, budget):
    target, _ = models
    drafter = CompressedKVDrafter(target, QuantSpec(bits=4, sink_len=1, window_len=2))
    prompt = [5, 6, 7, 8, 9, 10]
    with count_forwards(target) as calls:
        assert len(drafter.propose(prompt, budget)) == budget
    assert calls == [len(prompt)] + [1] * (budget - 1)
    assert drafter._state.seq_len == len(prompt)


@pytest.mark.parametrize("tail,reads", [
    ([8, 9, 10, 11, 12, 13, 14], 2), ([8, 9, 4, 11], 2), ([4, 9, 10], 3),
    ([8, 9], 1), ([8], 1), ([], 1),
])
@torch.inference_mode()
def test_ar_retained_reads_only_new_inputs(counting_tokens, tail, reads):
    target, reference = counting_tokens
    prompt = [5, 6, 7]
    lane = ARDrafter(target, retain_draft_cache=True)
    assert lane.propose(prompt, 6) == [8, 9, 10, 11, 12, 13]
    assert lane._processed == prompt and lane._state.seq_len == len(prompt)
    context = prompt + tail
    expected = reference(input_ids=torch.tensor([context]), use_cache=True)
    with count_forwards(target, passive=True) as calls:
        assert lane.propose(context, 1) == [int(expected.logits[0, -1].argmax())]
    assert calls == [reads] and lane._processed == context
    for live, fresh in zip(lane._state.cache.layers, expected.past_key_values.layers, strict=True):
        torch.testing.assert_close(live.keys, fresh.keys, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(live.values, fresh.values, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("change,reads", [
    ("reset", 7), ("finish_request", 7), ("new_prompt", 7), ("hook", 4), ("disabled", 4),
])
def test_ar_retained_falls_back_after_request_or_model_changes(counting_tokens, change, reads):
    target, reference = counting_tokens
    prompt, tail = [5, 6, 7], [8, 9, 10, 11]
    lane = ARDrafter(target, retain_draft_cache=change != "disabled")
    lane.propose(prompt, 6)
    if change in ("reset", "finish_request"):
        getattr(lane, change)()
    if change == "new_prompt":
        prompt = [4, 6, 7]
    context = prompt + tail
    expected, _ = reference_proposals(reference, context, 1, False, None)
    with count_forwards(target, passive=change != "hook") as calls:
        assert lane.propose(context, 1) == expected
    assert calls == [reads]


def test_ar_retained_sampling_preserves_draws_and_probabilities(models):
    target, _ = models
    lane = ARDrafter(target, retain_draft_cache=True, seed=17)
    plain = ARDrafter(target, seed=17)
    prompt = [5, 6, 7]
    drafts = lane.propose(prompt, 5)
    assert plain.propose(prompt, 5) == drafts
    context = prompt + drafts
    with count_forwards(target, passive=True) as calls:
        sampled, rows = lane.propose_with_probs(context, 3)
    expected, probabilities = plain.propose_with_probs(context, 3)
    assert calls == [5, 1, 1] and sampled == expected and torch.equal(rows, probabilities)
    assert torch.equal(lane.gen.get_state(), plain.gen.get_state())
    with count_forwards(target, passive=True) as calls:
        assert lane.propose(context + sampled, 1) == plain.propose(context + sampled, 1)
    assert calls == [3, 3]


def test_ar_retained_retry_after_a_failed_append(models):
    target, reference = models
    lane = ARDrafter(target, retain_draft_cache=True)
    prompt = [5, 6, 7]
    context = prompt + lane.propose(prompt, 6)

    def fail(module, args, output):
        raise RuntimeError("failed after append")

    fail._dart_observer = True
    with target.model.register_forward_hook(fail), pytest.raises(RuntimeError, match="after append"):
        lane.propose(context, 1)
    assert lane._state is None and lane._processed == []
    expected, _ = reference_proposals(reference, context, 1, False, None)
    with count_forwards(target, passive=True) as calls:
        assert lane.propose(context, 1) == expected
    assert calls == [len(context)]


def test_ar_retained_config_checks_before_loading(counting_tokens, monkeypatch):
    target, _ = counting_tokens
    with patch.object(factory, "build_target", side_effect=AssertionError):
        for value in (0, 1, None, "true"):
            with pytest.raises(ValueError, match="retain_draft_cache"):
                factory.build_lane("ar_draft", {"retain_draft_cache": value}, target)
            with pytest.raises(ValueError, match="retain_draft_cache"):
                ARDrafter(target, retain_draft_cache=value)
    monkeypatch.setattr(factory, "build_target", lambda spec: target)
    lane = factory.build_lane("ar_draft", {"retain_draft_cache": True, "lookup_tokens": 4}, target)
    prompt = [5, 6, 7, 8, 9, 10, 3, 5]
    drafts = lane.propose(prompt, 6)
    assert drafts == [6, 7, 8, 9, 10, 11]
    with count_forwards(target, passive=True) as calls:
        assert lane.propose(prompt + drafts, 1) == [12]
    assert calls == [1]


@pytest.mark.parametrize('compressed', [False, True])
def test_generation_after_shortened_drafting_matches_independent_hf(models, compressed):
    target, reference = models
    drafter = (CompressedKVDrafter(target, QuantSpec(bits=4, sink_len=1, window_len=2))
               if compressed else ARDrafter(target))
    with DartEngine(target, drafter) as engine:
        for prompt in ([5, 6, 7, 8], [13, 17, 19], [5, 6, 7, 8]):
            expected = hf_decoder(reference)(GenerationCase('draft', tuple(prompt), 9))
            assert engine.generate(prompt, DecodeConfig(max_new_tokens=9, draft_len=3)).token_ids == expected


@pytest.mark.parametrize("added", [[], [22], [22, 23]])
@torch.inference_mode()
def test_block_sparse_reuses_matching_compacted_prefix(models, added):
    target, reference = models
    lane = BlockSparseKVDrafter(target, block_size=4, top_k=0, sink_blocks=1, recent_blocks=1)
    prompt = list(range(5, 22))
    lane.propose(prompt, 3)
    compacted = prompt[:4] + prompt[16:] + added
    expected = reference(input_ids=torch.tensor([compacted]), use_cache=True)
    with count_forwards(target) as calls:
        assert lane.propose(prompt + added, 1) == [int(expected.logits[0, -1].argmax())]
    assert calls == [max(1, len(added))]
    assert lane._state.seq_len == len(compacted)
    for cached, fresh in zip(lane._state.cache.layers, expected.past_key_values.layers, strict=True):
        torch.testing.assert_close(cached.keys, fresh.keys, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(cached.values, fresh.values, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("added,kept,appends", [
    ([22, 23], [21, 22, 23], [[22], [23]]),
    ([22, 23, 24], [21, 22, 23, 24], []),
    ([22, 23, 24, 25], [25], []),
])
def test_block_sparse_syncs_a_wide_delta_or_changed_selection(models, added, kept, appends):
    base, reference = models
    with closing(CudaGraphTarget(base, capacity=32, max_block_tokens=1, replay=False)) as target:
        lane = BlockSparseKVDrafter(target, block_size=4, top_k=0, sink_blocks=1, recent_blocks=1)
        prompt = list(range(5, 22))
        lane.propose(prompt, 1)
        compacted = prompt[:4] + kept
        expected, _ = reference_proposals(reference, compacted, 1, False, None)
        with patch.object(target, "prefill", wraps=target.prefill) as prefill, patch.object(
            target, "forward_block", wraps=target.forward_block
        ) as block:
            assert lane.propose(prompt + added, 1) == expected
        assert [call.args[1] for call in block.call_args_list] == appends
        assert [call.args[0] for call in prefill.call_args_list] == ([] if appends else [compacted])


def test_block_sparse_retries_with_fresh_cache_after_failed_append(models, monkeypatch):
    target, reference = models
    lane = BlockSparseKVDrafter(target, block_size=4, top_k=0, sink_blocks=1, recent_blocks=1)
    prompt = list(range(5, 22))
    lane.propose(prompt, 1)
    forward = target.forward_block

    def fail_after_append(state, tokens):
        forward(state, tokens)
        raise RuntimeError("failed after cache update")

    with monkeypatch.context() as patch:
        patch.setattr(target, "forward_block", fail_after_append)
        with pytest.raises(RuntimeError, match="failed after cache update"):
            lane.propose(prompt + [22], 2)
    expected, _ = reference_proposals(reference, prompt[:4] + [21, 22], 2, False, None)
    assert lane.propose(prompt + [22], 2) == expected
    assert lane._state.seq_len == 6


@contextmanager
def draft_head_widths(target):
    widths = []
    linear = torch.nn.functional.linear

    def record(inputs, weight, bias=None):
        if weight is target.model.lm_head.weight:
            widths.append(inputs.shape[-2])
        return linear(inputs, weight, bias)

    with patch.object(torch.nn.functional, "linear", record):
        yield widths


@pytest.mark.parametrize("block,expected", [(None, [1]), (2, [1, 1])])
def test_catchup_scores_project_one_row_per_append(models, monkeypatch, block, expected):
    target, reference = models
    lane = ARDrafter(target)
    prompt = [2, 5, 7, 9, 11, 13]
    committed = prompt + [3, 4, 6, 8]
    lane.propose(prompt, 1)
    if block is not None:
        monkeypatch.setattr(target, "max_block_tokens", block, raising=False)
    with draft_head_widths(target) as widths:
        tokens = lane.propose(committed, 1)

    with torch.inference_mode():
        native = reference(input_ids=torch.tensor([committed]), use_cache=True)
    assert tokens == [int(native.logits[0, -1].argmax())]
    assert widths == expected
    assert lane._state.seq_len == len(committed)
    for actual, other in zip(lane._state.cache.layers, native.past_key_values.layers, strict=True):
        torch.testing.assert_close(actual.keys, other.keys)
        torch.testing.assert_close(actual.values, other.values)


def test_catchup_scores_sampling_keeps_whole_append(models):
    target, reference = models
    lane = ARDrafter(target, seed=57)
    prompt = [2, 5, 7]
    committed = prompt + [8, 11, 3]
    lane.propose_with_probs(prompt, 1)
    with draft_head_widths(target) as widths:
        _, rows = lane.propose_with_probs(committed, 1)
    with torch.inference_mode():
        scores = reference(input_ids=torch.tensor([committed]), use_cache=True).logits[0, -1]
    torch.testing.assert_close(rows[0], scores.softmax(-1), rtol=2e-5, atol=2e-6)
    assert widths == [3]


@pytest.mark.parametrize("override", ["head_hook", "model_hook", "head_class", "block", "sync"])
def test_catchup_scores_preserve_custom_forwards(models, monkeypatch, override):
    target, _ = models
    lane = ARDrafter(target)
    prompt = [2, 5, 7]
    lane.propose(prompt, 1)
    head = target.model.lm_head
    if override in ("head_hook", "model_hook"):
        module = head if override == "head_hook" else target.model
        with module.register_forward_hook(lambda *_: None), draft_head_widths(target) as widths:
            lane.propose(prompt + [3, 4, 6], 1)
    else:
        if override == "head_class":
            forward = type(head).forward
            monkeypatch.setattr(type(head), "forward", lambda self, x: forward(self, x))
        elif override == "block":
            forward = target.forward_block
            monkeypatch.setattr(target, "forward_block", lambda state, ids: forward(state, ids))
        else:
            sync = lane._sync
            monkeypatch.setattr(lane, "_sync", lambda history: sync(history))
        with draft_head_widths(target) as widths:
            lane.propose(prompt + [3, 4, 6], 1)
    assert widths == [3]


def test_catchup_scores_rebuild_after_a_failed_projection(models, monkeypatch):
    target, reference = models
    lane = ARDrafter(target)
    prompt = [2, 5, 7]
    committed = prompt + [3, 4, 6]
    lane.propose(prompt, 1)
    linear = torch.nn.functional.linear

    def fail(inputs, weight, bias=None):
        if weight is target.model.lm_head.weight and inputs.shape[-2] == 1:
            raise RuntimeError("failed final row")
        return linear(inputs, weight, bias)

    with monkeypatch.context() as m:
        m.setattr(torch.nn.functional, "linear", fail)
        with pytest.raises(RuntimeError, match="failed final row"):
            lane.propose(committed, 1)
    assert lane._state is None
    tokens, _ = reference_proposals(reference, committed, 1, False, None)
    assert lane.propose(committed, 1) == tokens
