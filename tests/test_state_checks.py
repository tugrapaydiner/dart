from __future__ import annotations

import copy
from dataclasses import replace
from functools import wraps

import pytest
import torch

from dart.verification import state_checks, state_sequences
from dart.verification.differential import GenerationCase, hf_decoder
from dart.verification.state_checks import RoundCase, check_verifier_state
from dart.verification.tree_verify import DraftTree
from tests.conftest import build_tiny_target


@pytest.fixture
def models():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    target = build_tiny_target(seed=37)
    target.eos_token_ids = frozenset()
    target.model.config.eos_token_id = None
    target.model.generation_config.eos_token_id = None
    reference = copy.deepcopy(target.model)
    yield target, reference
    torch.set_num_threads(previous)


def sample(models, rejection=None):
    _, reference = models
    prefix = (5, 6, 7, 8)
    pending = hf_decoder(reference)(GenerationCase("pending", prefix, 1))[0]
    oracle = hf_decoder(reference)(GenerationCase("draft", (*prefix, pending), 5))
    drafts = oracle[:4]
    if rejection is not None:
        drafts[rejection] = (drafts[rejection] + 1) % reference.config.vocab_size
    return RoundCase("chain", prefix, pending, tuple(drafts), (-1, 0, 1, 2))


@pytest.mark.parametrize("fault, kind", [
    ("sibling", "hidden_state"), ("negative", "hidden_index"), ("past_end", "hidden_index"),
    ("missing", "hidden_state"), ("dtype", "hidden_state"), ("nonfinite", "hidden_state"),
])
def test_round_checks_detect_bad_hidden_feedback(models, monkeypatch, fault, kind):
    target, reference = models
    case = sample(models)
    hit = case.drafts[0]
    case = replace(case, drafts=((hit + 1) % reference.config.vocab_size, hit), parents=(-1, -1))
    plain = copy.deepcopy(target)
    target.record_hidden = True
    verify = state_checks.verify_tree_greedy

    def corrupt(candidate, *args, **kwargs):
        result = verify(candidate, *args, **kwargs)
        if candidate is target:
            block = candidate.last_hidden_block
            assert result.hidden_index == 2  # The second sibling supplied the bonus.
            if fault == "sibling":
                result.hidden_index = 1
            elif fault == "negative":
                result.hidden_index = -1
            elif fault == "past_end":
                result.hidden_index = len(block)
            elif fault == "missing":
                candidate.last_hidden_block = None
            elif fault == "dtype":
                candidate.last_hidden_block = block.double()
            else:
                block[result.hidden_index].fill_(float("nan"))
        return result

    monkeypatch.setattr(state_checks, "verify_tree_greedy", corrupt)
    checks = state_checks.compare_verifier_states({"plain": plain, "recording": target}, reference, case)
    assert checks["plain"].passed
    assert checks["recording"].actual == checks["plain"].actual
    assert [failure.kind for failure in checks["recording"].failures] == [kind]


@pytest.mark.parametrize("verifier", ["block", "tree"])
def test_interleaved_checks_detect_bad_hidden_feedback(models, monkeypatch, verifier):
    target, reference = models
    target.record_hidden = True
    case = sample(models, rejection=0)
    ops = [state_sequences.StateOperation("a", "prefill", case.prefix),
           state_sequences.StateOperation("b", "prefill", (12, 13)),
           state_sequences.StateOperation("a", verifier, (case.pending, *case.drafts),
                                         parents=case.parents if verifier == "tree" else ()),
           state_sequences.StateOperation("b", "forward", (14,))]
    name = f"verify_{verifier}_greedy"
    verify = getattr(state_sequences, name)

    def corrupt(*args, **kwargs):
        result = verify(*args, **kwargs)
        result.hidden_index = 1  # This rejected draft is outside the retained prefix.
        return result

    monkeypatch.setattr(state_sequences, name, corrupt)
    report = state_sequences.check_state_sequence(target, reference, ops)
    assert [(i, f.request, f.failure.kind) for i, step in enumerate(report.steps) for f in step.failures] == [
        (2, "a", "hidden_state")
    ]


@pytest.mark.parametrize("stop", ["correction", "bonus", "accepted_eos"])
def test_round_checks_match_hidden_feedback_after_rollback(models, stop):
    target, reference = models
    target.record_hidden = True
    case = sample(models, rejection=1 if stop == "correction" else None)
    if stop == "accepted_eos":
        eos = case.drafts[1]
        target.eos_token_ids = frozenset({eos})
        reference.generation_config.eos_token_id = eos
    for verifier in ("block", "tree"):
        check = check_verifier_state(target, reference, case, verifier=verifier)
        assert check.passed, check.failures


@pytest.mark.parametrize("rejection", [0, 1, 2, 3, None])
def test_chain_and_tree_match_reference_at_every_rejection(models, rejection):
    case = sample(models, rejection)
    block = check_verifier_state(*models, case, verifier="block")
    tree = check_verifier_state(*models, case)
    assert block.passed and tree.passed, (block.failures, tree.failures)
    assert block.actual == tree.actual
    assert block.cache_length == tree.cache_length == len(case.prefix) + len(block.actual)
    assert len(block.actual) == (5 if rejection is None else rejection + 1)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_prefix_and_sibling_order_preserve_state(models, reverse):
    case = sample(models)
    a, b, c, _ = case.drafts
    branches = [[a, (b + 1) % 211], [a, b, c], [(a + 1) % 211, 9]]
    if reverse:
        branches.reverse()
    tree = DraftTree.from_branches(branches)
    case = replace(case, drafts=tuple(tree.tokens), parents=tuple(tree.parent))
    result = check_verifier_state(*models, case)
    assert result.passed, result.failures
    assert result.actual[:3] == (a, b, c)
    assert len(tree.tokens) < sum(map(len, branches))


@pytest.mark.parametrize("shared_root", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("stop", [False, True])
def test_overlapping_packed_branches_keep_the_longest_match(models, monkeypatch, shared_root, reverse, stop):
    target, reference = models
    case = sample(models)
    a, b, c, bonus = case.drafts
    wrong = next(token for token in range(reference.config.vocab_size) if token not in case.drafts)
    if stop:
        assert c not in (a, b)
        target.eos_token_ids = frozenset({c})
        reference.generation_config.eos_token_id = c

    tokens, parents = ([a], [-1]) if shared_root else ([], [])
    branches = [[b, wrong], [b, c]] if shared_root else [[a, wrong], [a, b, c]]
    for branch in reversed(branches) if reverse else branches:
        parent = 0 if shared_root else -1
        for token in branch:
            parents.append(parent)
            parent = len(tokens)
            tokens.append(token)

    calls = []
    tree_forward, block_forward = target.forward_tree, target.forward_block

    def record_tree(state, pending, tree_tokens, tree_parents):
        calls.append(("tree", len(pending) + len(tree_tokens)))
        return tree_forward(state, pending, tree_tokens, tree_parents)

    def record_block(state, tokens):
        calls.append(("block", len(tokens)))
        return block_forward(state, tokens)

    monkeypatch.setattr(target, "forward_tree", record_tree)
    monkeypatch.setattr(target, "forward_block", record_block)
    case = replace(case, drafts=tuple(tokens), parents=tuple(parents))
    result = check_verifier_state(target, reference, case, inspect_tree=True)
    expected = (a, b, c) if stop else (a, b, c, bonus)
    assert result.expected == result.actual == expected
    assert result.passed, result.failures
    assert result.tree_rows_checked == len(tokens) + 1
    verifier = "block" if shared_root and stop else "tree"
    assert calls == [("tree", len(tokens) + 1), (verifier, len(tokens) - int(stop)), ("block", 1)]


@pytest.mark.parametrize("position", [0, 1, 2, 3])
@pytest.mark.parametrize("verifier", ["block", "tree"])
def test_eos_removes_last_accepted_token_from_cache(models, position, verifier):
    target, reference = models
    case = sample(models)
    eos = case.drafts[position]
    assert eos not in case.drafts[:position]
    target.eos_token_ids = frozenset([eos])
    reference.generation_config.eos_token_id = eos
    result = check_verifier_state(target, reference, case, verifier=verifier)
    assert result.passed, result.failures
    assert result.actual == case.drafts[:position + 1]
    assert result.cache_length == len(case.prefix) + position + 1


def test_empty_tree_checks_plain_greedy_state(models):
    case = replace(sample(models), drafts=(), parents=())
    result = check_verifier_state(*models, case)
    assert result.passed and len(result.actual) == 1


def test_missing_rollback_is_detected_in_real_block_path(models, monkeypatch):
    case = sample(models, rejection=0)
    monkeypatch.setattr(models[0], "crop", lambda *args: None)
    result = check_verifier_state(*models, case, verifier="block")
    assert not result.passed
    assert result.actual == result.expected
    assert "cache_length" in {failure.kind for failure in result.failures}


def test_wrong_gather_with_correct_length_and_output_is_detected(models, monkeypatch):
    target, _ = models
    case = sample(models)
    tree = DraftTree.from_branches([[(case.drafts[0] + 1) % 211, 9], list(case.drafts)])
    case = replace(case, drafts=tuple(tree.tokens), parents=tuple(tree.parent))
    gather = target.gather_tree_tail
    monkeypatch.setattr(target, "gather_tree_tail", lambda state, keep, path: gather(state, keep, [0] * len(path)))
    result = check_verifier_state(*models, case)
    assert not result.passed and result.actual == result.expected
    assert result.cache_length == result.expected_cache_length
    assert "cache_values" in {failure.kind for failure in result.failures}


def test_sibling_attention_fault_is_detected(models, monkeypatch):
    target, _ = models
    case = sample(models)
    tree = DraftTree.from_branches([list(case.drafts), [11, 12, 13, 14]])
    case = replace(case, drafts=tuple(tree.tokens), parents=tuple(tree.parent))
    forward = target.model.forward
    injected = []

    @wraps(forward)
    def wrong_mask(*args, **kwargs):
        mask = kwargs.get("attention_mask")
        if mask is not None and mask.ndim == 4:
            kwargs["attention_mask"] = torch.zeros_like(mask)
            injected.append(True)
        return forward(*args, **kwargs)

    monkeypatch.setattr(target.model, "forward", wrong_mask)
    result = check_verifier_state(*models, case)
    assert injected and not result.passed
    assert any(failure.kind in {"committed", "cache_values", "cache_length"} for failure in result.failures)


@pytest.mark.parametrize("branching", [False, True])
def test_execution_failure_is_reported_without_mutating_reference(models, monkeypatch, branching):
    case = sample(models)
    if branching:
        tree = DraftTree.from_branches([list(case.drafts), [(case.drafts[0] + 1) % 211]])
        case = replace(case, drafts=tuple(tree.tokens), parents=tuple(tree.parent))

    def fail(*args):
        raise RuntimeError("injected")

    monkeypatch.setattr(models[0], "forward_tree" if branching else "forward_block", fail)
    result = check_verifier_state(*models, case)
    assert not result.passed and result.actual is None
    assert result.failures[0].kind == "exception"
    assert result.failures[0].detail == "RuntimeError: injected"


@pytest.mark.parametrize("branching", [False, True])
def test_followup_fault_is_detected_after_a_correct_round(models, monkeypatch, branching):
    target, _ = models
    case = sample(models)
    if branching:
        tree = DraftTree.from_branches([list(case.drafts), [(case.drafts[0] + 1) % 211]])
        case = replace(case, drafts=tuple(tree.tokens), parents=tuple(tree.parent))
    forward = target.forward_block
    injected = []

    def wrong_next(state, tokens):
        logits = forward(state, tokens)
        if len(tokens) != 1:
            return logits  # Leave the verification block intact.
        injected.append(True)
        logits = logits.clone()
        index = (int(logits[-1].argmax()) + 1) % logits.shape[-1]
        logits[-1, index] = logits.max() + 1
        return logits

    monkeypatch.setattr(target, "forward_block", wrong_next)
    result = check_verifier_state(*models, case)
    assert injected == [True]
    assert result.actual == result.expected and result.cache_length == result.expected_cache_length
    assert "followup_token" in {failure.kind for failure in result.failures}


def test_boolean_tokens_cannot_pass_as_integer_ids(models, monkeypatch):
    for model in (models[0].model, models[1]):
        with torch.no_grad():
            model.lm_head.weight.zero_()
    case = sample(models)
    verify = state_checks.verify_tree_greedy

    def bool_tokens(*args, **kwargs):
        result = verify(*args, **kwargs)
        result.committed = [False] * len(result.committed)
        return result

    monkeypatch.setattr(state_checks, "verify_tree_greedy", bool_tokens)
    result = check_verifier_state(*models, case)
    assert "committed" in {failure.kind for failure in result.failures}


@pytest.mark.parametrize("change,match", [
    ({"verifier": "unknown"}, "verifier"),
    ({"atol": float("inf")}, "tolerances"),
    ({"rtol": -1}, "tolerances"),
])
def test_invalid_options_fail_before_model_execution(models, change, match):
    case = sample(models)
    with pytest.raises(ValueError, match=match):
        check_verifier_state(*models, case, **change)


def test_shared_reference_and_mismatched_eos_are_rejected(models):
    case = sample(models)
    with pytest.raises(ValueError, match="separate"):
        check_verifier_state(models[0], models[0].model, case)
    models[1].generation_config.eos_token_id = 2
    with pytest.raises(ValueError, match="EOS"):
        check_verifier_state(*models, case)


def test_context_and_branch_validation(models):
    case = sample(models)
    with pytest.raises(ValueError, match="context"):
        check_verifier_state(*models, replace(case, prefix=(5,) * 1020))
    with pytest.raises(ValueError, match="vocabulary"):
        check_verifier_state(*models, replace(case, pending=211))
    branch = replace(case, parents=(-1, -1, 0, 1))
    with pytest.raises(ValueError, match="chain"):
        check_verifier_state(*models, branch, verifier="block")
    with pytest.raises(ValueError, match="preceding"):
        replace(case, parents=(1, -1, 0, 1))


@pytest.mark.parametrize("value", [float("inf"), -float("inf")])
def test_shared_nonfinite_tree_scores_are_rejected(models, value):
    target, reference = models
    case = sample(models)

    def poison(module, args, output):
        output = output.clone()
        output[..., 5] = value
        return output

    with target.model.lm_head.register_forward_hook(poison), reference.lm_head.register_forward_hook(poison):
        report = check_verifier_state(target, reference, case, verifier="tree", inspect_tree=True)
    failures = [f for f in report.failures if f.kind == "tree_logits"]
    assert [f.index for f in failures] == list(range(1 + len(case.drafts)))
    assert all("vocabulary index 5" in f.detail for f in failures)


@pytest.mark.parametrize("value", [float("inf"), -float("inf")])
def test_nonfinite_state_logits_in_round_and_sequence(models, value):
    target, reference = models
    case = sample(models)

    def damage(module, args, output):
        scores = output.clone()
        scores[..., 5] = value
        return scores

    operations = [state_sequences.StateOperation("a", "prefill", (5, 6, 7)),
                  state_sequences.StateOperation("a", "forward", (11, 13))]
    with target.model.lm_head.register_forward_hook(damage), reference.lm_head.register_forward_hook(damage):
        result = check_verifier_state(target, reference, case, verifier="block")
        sequence = state_sequences.check_state_sequence(target, reference, operations)
    assert result.actual == result.expected
    assert any(f.kind == "followup_logits" for f in result.failures)
    assert all(any(f.request == "a" and f.failure.kind == "logits" for f in step.failures)
               for step in sequence.steps)


@pytest.mark.parametrize("name,value", [("keys", float("inf")), ("values", -float("inf"))])
def test_nonfinite_state_kept_cache(models, name, value):
    target, reference = models

    def damage(module, args, output):
        getattr(output.past_key_values.layers[0], name)[0, 0, -1, 0] = value

    with target.model.register_forward_hook(damage), reference.register_forward_hook(damage):
        report = state_sequences.check_state_sequence(
            target, reference, [state_sequences.StateOperation("a", "prefill", (5, 6, 7))]
        )
    failure, = report.steps[0].failures
    assert failure.request == "a" and failure.failure.kind == "cache_values"
    assert failure.failure.index == 0 and name in failure.failure.detail


@pytest.mark.parametrize("name,value", [("keys", -float("inf")), ("values", float("inf"))])
def test_nonfinite_state_rejected_sibling_cache(models, name, value):
    target, reference = models
    case = sample(models)
    wrong = next(t for t in range(reference.config.vocab_size) if t not in (*case.prefix, case.pending, *case.drafts))
    case = replace(case, drafts=(wrong, case.drafts[0]), parents=(-1, -1))

    def damage(module, args, kwargs, output):
        tokens = kwargs["input_ids"][0]
        cache = output.past_key_values
        start = cache.get_seq_length() - len(tokens)
        for row in (tokens == wrong).nonzero().flatten().tolist():
            getattr(cache.layers[0], name)[0, 0, start + row, 0] = value

    with (target.model.register_forward_hook(damage, with_kwargs=True),
          reference.register_forward_hook(damage, with_kwargs=True)):
        report = check_verifier_state(target, reference, case, inspect_tree=True)
    assert report.actual == report.expected and report.tree_rows_checked == 3
    failure, = report.failures
    assert failure.kind == "tree_cache_values" and failure.index == 1 and name in failure.detail
