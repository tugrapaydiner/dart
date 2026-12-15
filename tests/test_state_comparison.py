from __future__ import annotations

import copy
import json
import weakref
from dataclasses import asdict, replace
from functools import wraps

import pytest
import torch

from dart.models.replay import CudaGraphTarget
from dart.verification import state_checks
from dart.verification.differential import GenerationCase, hf_decoder
from dart.verification.state_checks import (
    RoundCase,
    check_verifier_state,
    compare_verifier_states,
)
from dart.verification.synthetic import _synthetic_models
from dart.verification.tree_verify import DraftTree


@pytest.fixture
def models():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    target, reference = _synthetic_models(17)
    target.eos_token_ids = frozenset()
    reference.config.eos_token_id = reference.generation_config.eos_token_id = None
    yield target, reference
    torch.set_num_threads(previous)


def make_case(reference, shape="chain", rejection=None):
    prefix = (5, 6, 7)
    oracle = hf_decoder(reference)(GenerationCase("oracle", prefix, 5))
    drafts = oracle[1:4]
    if rejection is not None:
        drafts[rejection] = (drafts[rejection] + 1) % reference.config.vocab_size
    branches = [] if shape == "empty" else [drafts]
    if shape == "branch":
        branches.append([(oracle[1] + 1) % reference.config.vocab_size, 13, 17])
    tree = DraftTree.from_branches(branches)
    return RoundCase("compare", prefix, oracle[0], tuple(tree.tokens), tuple(tree.parent))


@pytest.mark.parametrize("inspect", [False, True])
@pytest.mark.parametrize("shape,rejection", [("empty", None), ("chain", None), ("chain", 0),
                                            ("chain", 2), ("branch", None), ("branch", 1)])
def test_comparison_matches_separate_checks_with_fewer_native_calls(models, monkeypatch, shape, rejection, inspect):
    target, reference = models
    case = make_case(reference, shape, rejection)
    candidates = {"first": target, "second": copy.deepcopy(target)}
    generation, forwards = [], []
    generate, forward = reference.generate, state_checks._reference_forward
    config = reference.generation_config

    @wraps(generate)
    def count_generation(*args, **kwargs):
        generation.append(args[0].tolist())
        return generate(*args, **kwargs)

    def count_forward(model, tokens):
        forwards.append(tuple(tokens))
        return forward(model, tokens)

    monkeypatch.setattr(reference, "generate", count_generation)
    monkeypatch.setattr(state_checks, "_reference_forward", count_forward)
    separate = {name: check_verifier_state(candidate, reference, case, inspect_tree=inspect)
                for name, candidate in candidates.items()}
    old_forwards, old_generation = list(forwards), list(generation)
    forwards.clear()
    generation.clear()
    together = compare_verifier_states(candidates, reference, case, inspect_tree=inspect)
    assert together == separate and all(result.passed for result in together.values())
    assert list(together) == list(candidates)
    assert len(generation) == 1 and old_generation == generation * 2
    assert forwards * 2 == old_forwards
    assert len(forwards) == len(set(forwards)) == 2 + (len(case.drafts) if inspect else 0)
    assert reference.generation_config is config
    json.dumps({name: asdict(result) for name, result in together.items()})


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("verifier", ["tree", "block"])
def test_eos_and_static_cache_match_native_checks(models, position, verifier):
    target, reference = models
    case = make_case(reference)
    eos = case.drafts[position]
    target.eos_token_ids = frozenset([eos])
    reference.generation_config.eos_token_id = eos
    static = CudaGraphTarget(target, capacity=64, max_block_tokens=4, replay=False)
    try:
        results = compare_verifier_states({"eager": target, "static": static}, reference, case, verifier=verifier)
        assert results["eager"] == results["static"]
        assert results["eager"].passed, results
        first_eos = case.drafts.index(eos)
        assert results["eager"].actual == case.drafts[:first_eos + 1]
        assert results["eager"].cache_length == len(case.prefix) + first_eos + 1
    finally:
        static.close()


@pytest.mark.parametrize("fault", ["exception", "cache", "followup", "branch"])
def test_one_fault_does_not_hide_the_next_candidate(models, monkeypatch, fault):
    target, reference = models
    good = copy.deepcopy(target)
    case = make_case(reference, "branch")
    if fault == "exception":
        def fail(*args):
            raise RuntimeError("injected")
        monkeypatch.setattr(target, "prefill", fail)
        kind = "exception"
    elif fault == "cache":
        gather = target.gather_tree_tail
        monkeypatch.setattr(target, "gather_tree_tail", lambda state, keep, path: gather(state, keep, [0] * len(path)))
        kind = "cache_values"
    elif fault == "followup":
        forward = target.forward_block
        monkeypatch.setattr(target, "forward_block", lambda *args: forward(*args) + 1)
        kind = "followup_logits"
    else:
        forward = target.forward_tree

        def wrong_branch(*args):
            logits = forward(*args).clone()
            logits[4] += 1
            return logits

        monkeypatch.setattr(target, "forward_tree", wrong_branch)
        kind = "tree_logits"
    results = compare_verifier_states({"faulty": target, "good": good}, reference, case, inspect_tree=True)
    assert kind in {failure.kind for failure in results["faulty"].failures}
    assert results["good"].passed, results["good"].failures


@pytest.mark.parametrize("fault,kind", [
    ("id", "tree_prediction"), ("key", "tree_cache_values"), ("value", "tree_cache_values"),
])
def test_compact_sibling_fault_is_checked_before_gather(models, monkeypatch, fault, kind):
    target, reference = models
    case = make_case(reference, "branch")
    good = copy.deepcopy(target)
    target.capture_predictions = True
    calls = []
    forward = state_checks._reference_forward

    def count(model, tokens):
        calls.append(tuple(tokens))
        return forward(model, tokens)

    def predict(state, pending, tokens, parents):
        logits = target.forward_tree(state, pending, tokens, parents)
        ids = logits.argmax(-1).tolist()
        if fault == "id":
            ids[-1] = (ids[-1] + 1) % logits.size(-1)
        else:
            keys, values = state_checks._cache_pairs(state.cache)[0]
            row = keys if fault == "key" else values
            row[..., -1, 0] += 1
        return ids

    target.forward_tree_predictions = predict
    monkeypatch.setattr(state_checks, "_reference_forward", count)
    reports = compare_verifier_states({"bad": target, "good": good}, reference, case,
                                      inspect_tree=True, compute_entropy=False)
    bad = reports["bad"]
    assert reports["good"].passed and bad.actual == bad.expected == reports["good"].actual
    assert [(f.kind, f.index) for f in bad.failures] == [(kind, len(case.drafts))]
    assert bad.tree_rows_checked == len(case.drafts) + 1
    assert len(calls) == len(set(calls)) == len(case.drafts) + 2


@pytest.mark.parametrize("inspect,entropy,capture", [(False, False, True), (True, True, True), (True, False, False)])
def test_compact_sibling_checks_are_opt_in(models, inspect, entropy, capture):
    target, reference = models
    case = make_case(reference, "branch")
    target.capture_predictions = capture
    calls = []

    def predict(*args):
        calls.append(True)
        return target.forward_tree(*args).argmax(-1).tolist()

    target.forward_tree_predictions = predict
    report = check_verifier_state(target, reference, case, inspect_tree=inspect, compute_entropy=entropy)
    assert report.passed
    assert len(calls) == int(capture and not entropy)


def test_compact_sibling_inspection_skips_incomplete_reference_rows(models, monkeypatch):
    target, reference = models
    case = make_case(reference, "branch")
    target.capture_predictions = True
    forward = target.forward_tree
    calls = []

    def predict(*args):
        calls.append(True)
        return forward(*args).argmax(-1).tolist()

    target.forward_tree_predictions = predict
    monkeypatch.setattr(target, "forward_tree", lambda *args: forward(*args)[:-1])
    report = check_verifier_state(target, reference, case, inspect_tree=True, compute_entropy=False)
    assert [f.kind for f in report.failures] == ["tree_logits_shape"]
    assert report.tree_rows_checked == 0 and report.actual == report.expected
    assert len(calls) == 1  # Only the real round.


@pytest.mark.parametrize("invalid", ["shared", "training", "reference_training", "eos", "context", "vocab"])
def test_all_candidates_are_validated_before_any_forward(models, monkeypatch, invalid):
    target, reference = models
    case = make_case(reference)
    bad = copy.deepcopy(target)
    if invalid == "shared":
        bad.model = reference
    elif invalid == "training":
        bad.model.train()
    elif invalid == "reference_training":
        reference.train()
    elif invalid == "eos":
        bad.eos_token_ids = frozenset([2])
    elif invalid == "context":
        bad.model.config.max_position_embeddings = 4
    else:
        bad.model.config.vocab_size = 1
    for model in (target.model, bad.model, reference):
        monkeypatch.setattr(model, "forward", lambda *a, **k: pytest.fail("invalid comparison ran a model"))
    with pytest.raises(ValueError):
        compare_verifier_states({"first": target, "invalid": bad}, reference, case)


@pytest.mark.parametrize("candidates", [{}, {"": None}, {1: None}, [], [("a", None)]])
def test_invalid_candidate_names_are_rejected(models, candidates):
    with pytest.raises(ValueError, match="candidate"):
        compare_verifier_states(candidates, models[1], make_case(models[1]))


@pytest.mark.parametrize("options", [{"verifier": "other"}, {"atol": -1}, {"rtol": float("nan")},
                                   {"inspect_tree": 1}, {"inspect_tree": True, "verifier": "block"}])
def test_invalid_options_fail_before_reference_generation(models, monkeypatch, options):
    target, reference = models
    case = make_case(reference)
    monkeypatch.setattr(reference, "generate", lambda *a, **k: pytest.fail("invalid options ran reference"))
    with pytest.raises(ValueError):
        compare_verifier_states({"a": target}, reference, case, **options)


@pytest.mark.parametrize("stage", ["generation", "cache", "followup", "tree"])
def test_reference_errors_abort_instead_of_becoming_candidate_failures(models, monkeypatch, stage):
    target, reference = models
    case = make_case(reference, "branch")
    forward = state_checks._reference_forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == {"generation": 1, "cache": 1, "followup": 2, "tree": 3}[stage]:
            raise RuntimeError("reference failed")
        return forward(*args, **kwargs)

    monkeypatch.setattr(reference if stage == "generation" else state_checks,
                        "generate" if stage == "generation" else "_reference_forward", fail)
    with pytest.raises(RuntimeError, match="reference failed"):
        compare_verifier_states({"a": target, "b": target}, reference, case, inspect_tree=True)


@pytest.mark.parametrize("inspect", [False, True])
def test_reused_target_has_fresh_states_and_reference_work_per_call(models, monkeypatch, inspect):
    target, reference = models
    first = make_case(reference)
    second = replace(first, name="changed", prefix=(11, 13))
    forward = state_checks._reference_forward
    tokens, retained = [], []

    def observe(model, prefix):
        output = forward(model, prefix)
        tokens.append(tuple(prefix))
        retained.extend((weakref.ref(output.logits), weakref.ref(output.past_key_values)))
        return output

    monkeypatch.setattr(state_checks, "_reference_forward", observe)
    one = compare_verifier_states({"a": target, "b": target}, reference, first, inspect_tree=inspect)
    first_count = len(tokens)
    two = compare_verifier_states({"a": target, "b": target}, reference, second, inspect_tree=inspect)
    assert one["a"] == one["b"] and two["a"] == two["b"]
    assert one["a"].passed and two["a"].passed
    assert len(tokens) == 2 * first_count and tokens[0] != tokens[first_count]
    assert all(item() is None for item in retained)


def test_later_candidate_is_revalidated_after_an_earlier_one(models, monkeypatch):
    target, reference = models
    later = copy.deepcopy(target)
    case = make_case(reference)
    prefill = target.prefill

    def change(*args):
        later.model.train()
        return prefill(*args)

    monkeypatch.setattr(target, "prefill", change)
    monkeypatch.setattr(later, "prefill", lambda *a: pytest.fail("changed candidate executed"))
    with pytest.raises(ValueError, match="eval"):
        compare_verifier_states({"first": target, "later": later}, reference, case)


def test_cancellation_propagates(models, monkeypatch):
    target, reference = models
    case = make_case(reference)

    def cancel(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(target, "prefill", cancel)
    with pytest.raises(KeyboardInterrupt):
        compare_verifier_states({"a": target}, reference, case)


@pytest.mark.parametrize("first_fails", [False, True])
def test_shared_tree_row_references_are_lazy_per_call(models, monkeypatch, first_fails):
    first, reference = models
    good = copy.deepcopy(first)
    case = make_case(reference, "branch")
    reference_forward = state_checks._reference_forward
    native_inputs = []

    def record(model, tokens, **kwargs):
        native_inputs.append(tuple(tokens))
        return reference_forward(model, tokens, **kwargs)

    def fail(*args):
        raise RuntimeError("prefill failed")

    monkeypatch.setattr(state_checks, "_reference_forward", record)
    if first_fails:
        monkeypatch.setattr(first, "prefill", fail)
        failed = compare_verifier_states({"a": first, "b": first}, reference, case, inspect_tree=True)
        assert all(not report.passed for report in failed.values())
        assert len(native_inputs) == 2
        native_inputs.clear()
    candidates = {"first": first, "next": good, "again": good}
    result = compare_verifier_states(candidates, reference, case, inspect_tree=True)
    assert result["first"].passed == (not first_fails)
    assert result["next"] == result["again"] and result["next"].passed
    assert len(native_inputs) == len(set(native_inputs)) == 2 + len(case.drafts)
    inputs = list(native_inputs)
    native_inputs.clear()
    assert compare_verifier_states(candidates, reference, case, inspect_tree=True) == result
    assert native_inputs == inputs


def test_shared_tree_row_checks_both_copies_of_a_branch(models, monkeypatch):
    first, reference = models
    good = copy.deepcopy(first)
    case = make_case(reference, "branch")
    case = replace(case, drafts=(*case.drafts, case.drafts[0]), parents=(*case.parents, -1))
    forward, tree = state_checks._reference_forward, first.forward_tree
    native_inputs = []

    def record(model, tokens):
        native_inputs.append(tuple(tokens))
        return forward(model, tokens)

    def wrong_copy(state, pending, tokens, parents):
        logits = tree(state, pending, tokens, parents)
        if len(tokens) == len(case.drafts):
            logits = logits.clone()
            logits[-1, logits[-1].argmin()] -= 1
        return logits

    monkeypatch.setattr(state_checks, "_reference_forward", record)
    monkeypatch.setattr(first, "forward_tree", wrong_copy)
    result = compare_verifier_states({"first": first, "good": good}, reference, case, inspect_tree=True)
    assert result["good"].passed
    assert [(e.kind, e.index) for e in result["first"].failures] == [("tree_logits", len(case.drafts))]
    assert all(report.tree_rows_checked == len(case.drafts) + 1 for report in result.values())
    assert len(native_inputs) == len(set(native_inputs)) == 1 + len(case.drafts)


@pytest.mark.parametrize("record_hidden", [False, True])
@pytest.mark.parametrize("damaged_row", [0, 1])
def test_inspected_round_reuses_matching_rows_through_eos(models, monkeypatch, record_hidden, damaged_row):
    target, reference = models
    case = make_case(reference)
    eos = case.drafts[0]
    case = replace(case, drafts=(eos, eos), parents=(-1, -1))
    target.record_hidden = record_hidden
    target.eos_token_ids = frozenset([eos])
    reference.generation_config.eos_token_id = eos
    forward, tree = state_checks._reference_forward, target.forward_tree
    calls = []

    def record(model, tokens, **kwargs):
        calls.append((tuple(tokens), kwargs.get("output_hidden_states", False)))
        return forward(model, tokens, **kwargs)

    def damage(*args):
        logits = tree(*args).clone()
        logits[damaged_row, logits[damaged_row].argmin()] -= 1
        return logits

    monkeypatch.setattr(state_checks, "_reference_forward", record)
    monkeypatch.setattr(target, "forward_tree", damage)
    report = check_verifier_state(target, reference, case, inspect_tree=True)
    assert report.actual == (eos,) and report.tree_rows_checked == 3
    assert [(f.kind, f.index) for f in report.failures] == [("tree_logits", damaged_row)]
    prefix = (*case.prefix, case.pending)
    expected = [(prefix, record_hidden), ((*prefix, eos), False)]
    if record_hidden:
        expected.append((prefix, False))  # The tree reference runs without hidden states.
    assert calls == expected


@pytest.mark.parametrize("inspect_tree", [False, True])
def test_shared_tree_row_reference_owns_compact_values(models, monkeypatch, inspect_tree):
    first, reference = models
    later = copy.deepcopy(first)
    case = make_case(reference, "branch")
    expected = check_verifier_state(first, reference, case, inspect_tree=inspect_tree)
    assert expected.passed
    forward, inspect, compare = state_checks._reference_forward, state_checks._inspect_tree_rows, state_checks._finite_matches
    scratch = {}
    stored = []
    checking_later = False

    def reuse_output(key, tensor):
        shape = list(tensor.shape)
        shape[-2] = len(case.prefix) + len(case.drafts) + 1
        if key not in scratch:
            scratch[key] = tensor.new_empty(shape)
        return scratch[key][..., -tensor.size(-2):, :].copy_(tensor)

    def reuse(model, tokens, **kwargs):
        outcome = forward(model, tokens, **kwargs)
        outcome.logits = reuse_output("scores", outcome.logits)
        for j, layer in enumerate(outcome.past_key_values.layers):
            layer.keys = reuse_output((j, "k"), layer.keys)
            layer.values = reuse_output((j, "v"), layer.values)
        return outcome

    def inspect_candidate(target, *args, **kwargs):
        nonlocal checking_later
        checking_later = target is later
        try:
            return inspect(target, *args, **kwargs)
        finally:
            checking_later = False

    def check_storage(actual, wanted, **kwargs):
        if checking_later:
            stored.append((wanted.untyped_storage().nbytes(), wanted.numel() * wanted.element_size()))
        return compare(actual, wanted, **kwargs)

    monkeypatch.setattr(state_checks, "_reference_forward", reuse)
    monkeypatch.setattr(state_checks, "_inspect_tree_rows", inspect_candidate)
    monkeypatch.setattr(state_checks, "_finite_matches", check_storage)
    result = compare_verifier_states({"a": first, "b": later}, reference, case, inspect_tree=inspect_tree)
    assert result == {"a": expected, "b": expected}
    assert bool(stored) == inspect_tree
    assert all(size == used for size, used in stored)
