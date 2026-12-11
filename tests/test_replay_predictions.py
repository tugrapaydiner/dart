from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from types import SimpleNamespace

import pytest
import torch
from packaging.version import Version
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from dart.drafters.ngram import NGramDrafter
from dart.models.replay import CudaGraphTarget, _prediction_indices
from dart.models.target import TargetModel, TargetState
from dart.runtime.engine import DartEngine
from dart.runtime.factory import build_target
from dart.runtime.types import DecodeConfig
from dart.verification.block_verify import verify_block_greedy


@pytest.fixture(params=["cpu_static", "cuda_graph"])
def execution(request):
    if Version(version("transformers")) < Version("5.16.1"):
        pytest.skip("static replay requires transformers >= 5.16.1")
    device = "cuda" if request.param == "cuda_graph" else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA capture needs a GPU")
    torch.set_num_threads(1)
    torch.manual_seed(481)
    config = LlamaConfig(vocab_size=37, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                         eos_token_id=None, pad_token_id=0, attention_dropout=0.0)
    config._attn_implementation = "eager"
    base = TargetModel(LlamaForCausalLM(config), device=device)
    target = CudaGraphTarget(base, capacity=64, max_block_tokens=5, capture_predictions=True,
                             replay=device == "cuda")
    yield base, target
    target.close()


def hf_ids(base, prompt, budget):
    ids = torch.tensor([prompt], device=base.device)
    with torch.inference_mode():
        return base.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                   max_new_tokens=budget, use_cache=True)[0, len(prompt):].tolist()


@pytest.mark.parametrize("budget", [1, 9, 19])
def test_complete_outputs(execution, budget):
    base, target = execution
    prompt = [5, 6, 7] * 3
    expected = hf_ids(base, prompt, budget)
    with DartEngine(target, NGramDrafter(min_ngram=1, max_ngram=4)) as engine:
        actual = engine.generate(prompt, DecodeConfig(max_new_tokens=budget, draft_len=4)).token_ids
    assert actual == expected
    assert target.greedy_generate(prompt, budget) == expected


@pytest.mark.parametrize("rejection", [None, 0, 1, 2, 3, "empty"])
def test_rejection_and_followup(execution, rejection):
    base, target = execution
    prompt = [5, 7, 9]
    expected = hf_ids(base, prompt, 5)
    pending, drafts = expected[0], expected[1:]
    if rejection == "empty":
        drafts = []
    elif rejection is not None:
        drafts[rejection] = (drafts[rejection] + 1) % base.model.config.vocab_size
    a, _ = base.prefill(prompt)
    b, _ = target.prefill(prompt)
    wanted = verify_block_greedy(base, a, pending, drafts, compute_entropy=False)
    actual = verify_block_greedy(target, b, pending, drafts, compute_entropy=False)
    assert asdict(actual) == asdict(wanted)
    assert b.seq_len == a.seq_len == len(prompt) + len(actual.committed)
    for index, layer in enumerate(a.cache.layers):
        torch.testing.assert_close(b.cache.storage[index, 0, ..., :b.seq_len, :], layer.keys, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(b.cache.storage[index, 1, ..., :b.seq_len, :], layer.values, atol=2e-6, rtol=2e-5)
    next_ids = [actual.committed[-1]]
    assert target.forward_predictions(b, next_ids) == base.forward_block(a, next_ids).argmax(-1).tolist()


@pytest.mark.parametrize("entropy", [False, True])
def test_accepted_eos(execution, entropy):
    base, target = execution
    prompt = [5, 7, 9]
    expected = hf_ids(base, prompt, 5)
    base.eos_token_ids = target.eos_token_ids = frozenset([expected[2]])
    a, _ = base.prefill(prompt)
    b, _ = target.prefill(prompt)
    wanted = verify_block_greedy(base, a, expected[0], expected[1:], compute_entropy=entropy)
    actual = verify_block_greedy(target, b, expected[0], expected[1:], compute_entropy=entropy)
    assert asdict(actual) == asdict(wanted)
    assert actual.finished and actual.committed[-1] in target.eos_token_ids
    assert a.seq_len == b.seq_len
    target.eos_token_ids = frozenset([expected[0]])
    assert target.greedy_generate(prompt, 5) == expected[:1]
    with DartEngine(target, NGramDrafter()) as engine:
        assert engine.generate(prompt, DecodeConfig(max_new_tokens=5)).token_ids == expected[:1]


def test_interleaving_and_output_ownership(execution):
    base, target = execution
    a, _ = target.prefill([5, 7, 9])
    b, _ = target.prefill([3, 2, 8, 6])
    ar, _ = base.prefill([5, 7, 9])
    br, _ = base.prefill([3, 2, 8, 6])
    first = target.forward_block(a, [4, 5])
    first_saved = first.clone()
    torch.testing.assert_close(first, base.forward_block(ar, [4, 5]), atol=2e-6, rtol=2e-5)
    predictions = target.forward_predictions(b, [6, 7])
    saved = list(predictions)
    assert predictions == base.forward_block(br, [6, 7]).argmax(-1).tolist()
    assert target.forward_predictions(a, [3]) == base.forward_block(ar, [3]).argmax(-1).tolist()
    assert predictions == saved
    torch.testing.assert_close(first, first_saved, atol=0, rtol=0)


def test_guards_and_context(execution):
    _, target = execution
    with pytest.raises(AttributeError):
        target.capture_predictions = False
    state, _ = target.prefill([4, 5, 6])
    target.forward_predictions(state, [7])
    length = state.seq_len
    with pytest.raises(ValueError, match="prepared replay size"):
        target.forward_predictions(state, [2] * 6)
    assert state.seq_len == length
    owner = state.cache.owner
    state.cache.owner = object()
    with pytest.raises(ValueError, match="different replay target"):
        target.forward_predictions(state, [2])
    state.cache.owner = owner
    with pytest.raises(ValueError, match="context limit"):
        target.forward_predictions(state, [2] * 64)
    assert state.seq_len == length
    target.close()
    with pytest.raises(RuntimeError, match="closed"):
        target.forward_predictions(state, [2])


@pytest.mark.parametrize("cold,width", [(True, 1), (False, 1), (False, 3)])
def test_static_indexed_max(tiny_target, monkeypatch, cold, width):
    scores = torch.zeros(width, 32_000)
    scores[0, [7, 11]] = torch.inf
    if width > 1:
        scores[1, [9, 13]] = torch.nan
        scores[2].fill_(-torch.inf)
    expected = scores.argmax(dim=-1).tolist()
    seen = []
    maximum = torch.max

    def record(rows, *args, **kwargs):
        if rows.data_ptr() == scores.data_ptr():
            seen.append(rows.numel())
        return maximum(rows, *args, **kwargs)

    with closing(CudaGraphTarget(tiny_target, capacity=32, replay=False, capture_predictions=True)) as target:
        if cold:
            state = TargetState(DynamicCache())
            monkeypatch.setattr(TargetModel, "_forward", lambda *a, **kw: scores)
        else:
            state, _ = target.prefill([5, 7])
            monkeypatch.setattr(target, "_run_replay_block", lambda *a, **kw: scores.unsqueeze(0))
        monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
        monkeypatch.setattr(torch, "max", record)
        assert target.forward_predictions(state, [3] * width) == expected
        assert seen == [scores.numel()]


@pytest.mark.parametrize("layout", ["small", "strided", "float64", "threads"])
def test_static_prediction_fallback(monkeypatch, layout):
    scores = torch.arange(32_000, dtype=torch.float32).reshape(1, 1, -1)
    if layout == "small":
        scores = scores[..., :-1]
    elif layout == "strided":
        scores = scores.repeat_interleave(2, dim=-1)[..., ::2]
    elif layout == "float64":
        scores = scores.double()
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2 if layout == "threads" else 1)
    monkeypatch.setattr(torch, "max", lambda *a, **kw: pytest.fail("unexpected indexed reduction"))
    assert torch.equal(_prediction_indices(scores), scores.argmax(dim=-1))


def test_prediction_route_avoids_unused_logits(tiny_target, monkeypatch):
    state, logits = tiny_target.prefill([5, 7, 9])
    forward = tiny_target.forward_block
    calls = []

    def predictions(state, tokens):
        calls.append(list(tokens))
        return forward(state, tokens).argmax(-1).tolist()

    def unused(*args, **kwargs):
        raise AssertionError("unused full logits requested")

    monkeypatch.setattr(tiny_target, "capture_predictions", True, raising=False)
    monkeypatch.setattr(tiny_target, "forward_predictions", predictions, raising=False)
    monkeypatch.setattr(tiny_target, "forward_block", unused)
    pending = int(logits.argmax())
    result = verify_block_greedy(tiny_target, state, pending, [], compute_entropy=False)
    assert calls == [[pending]] and result.entropy == 0.0


def test_entropy_keeps_full_logits(tiny_target, monkeypatch):
    def unused(*args, **kwargs):
        raise AssertionError("entropy needs the full logits")

    monkeypatch.setattr(tiny_target, "capture_predictions", True, raising=False)
    monkeypatch.setattr(tiny_target, "forward_predictions", unused, raising=False)
    state, logits = tiny_target.prefill([5, 7, 9])
    result = verify_block_greedy(tiny_target, state, int(logits.argmax()), [], compute_entropy=True)
    assert result.entropy > 0


@pytest.mark.parametrize("value", [1, None, "true"])
def test_prediction_option_requires_boolean(value):
    with pytest.raises(ValueError, match="capture_predictions must be a boolean"):
        CudaGraphTarget(SimpleNamespace(), capture_predictions=value)
    with pytest.raises(ValueError, match="capture_predictions must be a boolean"):
        build_target({"model": "invalid", "capture_predictions": value})


def test_eager_rejects_prediction_option_before_loading_model():
    with pytest.raises(ValueError, match="require static or cuda_graph execution"):
        build_target({"model": "invalid", "capture_predictions": True})


@pytest.mark.parametrize("width,pending_len,rejection", [(5, 1, 0), (4, 1, 1), (5, 2, 2), (4, 2, 0)])
def test_retained_replay_rows_skip_rejected(tiny_target, width, pending_len, rejection, monkeypatch):
    prompt = [5, 7, 9]
    expected = hf_ids(tiny_target, prompt, width + 1)
    pending, drafts = expected[:pending_len], expected[pending_len:width]
    drafts[rejection] = (drafts[rejection] + 1) % tiny_target.model.config.vocab_size
    with closing(CudaGraphTarget(tiny_target, capacity=32, max_block_tokens=5, replay=False,
                                 capture_predictions=True, replay_block_sizes=(1, 5))) as target:
        state, _ = target.prefill(prompt)
        native, _ = tiny_target.prefill(prompt)
        wanted = verify_block_greedy(tiny_target, native, pending, drafts, compute_entropy=False)
        workspace = target._workspace.storage.untyped_storage().data_ptr()
        widths = []
        copy = torch.Tensor.copy_

        def observe(dest, source, *args, **kwargs):
            if source.ndim == 6 and source.untyped_storage().data_ptr() == workspace:
                widths.append(source.size(-2))
            return copy(dest, source, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "copy_", observe)
            result = verify_block_greedy(target, state, pending, drafts, compute_entropy=False)
        assert asdict(result) == asdict(wanted) and result.n_draft_accepted == rejection
        assert widths == [pending_len + rejection]
        assert state.seq_len == native.seq_len == len(prompt) + widths[0]
        for i, layer in enumerate(native.cache.layers):
            torch.testing.assert_close(state.cache.storage[i, 0, ..., :state.seq_len, :], layer.keys)
            torch.testing.assert_close(state.cache.storage[i, 1, ..., :state.seq_len, :], layer.values)
        next_token = [result.committed[-1]]
        assert target.forward_predictions(state, next_token) == tiny_target.forward_block(native, next_token).argmax(-1).tolist()


@pytest.mark.parametrize("entropy", [False, True])
def test_replay_decision_failure_keeps_request_prefix(execution, monkeypatch, entropy):
    base, target = execution
    prompt = [3, 5, 7]
    expected = hf_ids(base, prompt, 6)
    state, _ = target.prefill(prompt)
    target.forward_predictions(state, expected[:1])
    cache, length = state.cache, state.seq_len

    def fail(*args, **kwargs):
        target._workspace.storage.fill_(float("nan"))
        raise RuntimeError("interrupted decision")

    with monkeypatch.context() as patch:
        patch.setattr("dart.verification.block_verify._block_result", fail)
        with pytest.raises(RuntimeError, match="interrupted decision"):
            verify_block_greedy(target, state, expected[1], expected[2:5], compute_entropy=entropy)
    assert state.cache is cache and state.seq_len == length
    other, _ = target.prefill([11, 9, 7])
    target.forward_predictions(other, [4])
    recovered = verify_block_greedy(target, state, expected[1], expected[2:5], compute_entropy=entropy)
    native, _ = base.prefill(prompt + expected[:1])
    wanted = verify_block_greedy(base, native, expected[1], expected[2:5], compute_entropy=entropy)
    assert asdict(recovered) == dict(asdict(wanted), entropy=pytest.approx(wanted.entropy, abs=2e-6))
    for i, layer in enumerate(native.cache.layers):
        torch.testing.assert_close(state.cache.storage[i, 0, ..., :state.seq_len, :], layer.keys, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(state.cache.storage[i, 1, ..., :state.seq_len, :], layer.values, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("override", ["instance_override", "class_override"])
@pytest.mark.parametrize("entropy", [False, True])
def test_custom_crop_sees_the_full_forward(execution, monkeypatch, override, entropy):
    base, target = execution
    prompt = [5, 7, 9]
    pending, truth, *rest = hf_ids(base, prompt, 5)
    drafts = [(truth + 1) % base.model.config.vocab_size, *rest]
    state, _ = target.prefill(prompt)
    before = []
    crop = target.crop

    def observe(state, length):
        before.append(state.seq_len)
        crop(state, length)

    if override == "class_override":
        monkeypatch.setattr(CudaGraphTarget, "crop", lambda self, state, length: observe(state, length))
    else:
        monkeypatch.setattr(target, "crop", observe)
    result = verify_block_greedy(target, state, pending, drafts, compute_entropy=entropy)
    assert before == [len(prompt) + 1 + len(drafts)]
    assert result.committed == [truth] and state.seq_len == len(prompt) + 1


@pytest.mark.parametrize("capture,entropy,width,rejection", [
    (True, True, 5, 0), (True, True, 4, 1), (False, True, 5, 2),
    (False, False, 4, 0), (False, True, 1, None),
])
def test_block_consumes_logits_in_place(tiny_target, monkeypatch, capture, entropy, width, rejection):
    prompt = [5, 7, 9]
    expected = hf_ids(tiny_target, prompt, width + 1)
    pending = expected[:1] if width == 1 else expected[:2]
    drafts = expected[len(pending):width]
    vocab = tiny_target.model.config.vocab_size
    if rejection is not None:
        drafts[rejection] = (drafts[rejection] + 1) % vocab

    with closing(CudaGraphTarget(tiny_target, capacity=32, max_block_tokens=5, replay=False,
                                 capture_predictions=capture, replay_block_sizes=(1, 5))) as target:
        state, _ = target.prefill(prompt)
        native, _ = tiny_target.prefill(prompt)
        wanted = verify_block_greedy(tiny_target, native, pending, drafts, compute_entropy=entropy)
        clones, writes, reductions = [], [], []
        workspace = target._workspace.storage.untyped_storage().data_ptr()
        clone, copy, argmax = torch.Tensor.clone, torch.Tensor.copy_, torch.argmax

        def observe_clone(tensor, *args, **kwargs):
            if tensor.shape == (width, vocab):
                clones.append(tensor.numel())
            return clone(tensor, *args, **kwargs)

        def observe_copy(dest, source, *args, **kwargs):
            if source.ndim == 6 and source.untyped_storage().data_ptr() == workspace:
                writes.append(source.size(-2))
            return copy(dest, source, *args, **kwargs)

        def observe_argmax(tensor, *args, **kwargs):
            if tensor.ndim == 2 and tensor.shape[-1] == vocab:
                reductions.append(tensor.shape[0])
            return argmax(tensor, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "clone", observe_clone)
            patch.setattr(torch.Tensor, "copy_", observe_copy)
            patch.setattr(torch, "argmax", observe_argmax)
            result = verify_block_greedy(target, state, pending, drafts, compute_entropy=entropy)

        assert asdict(result) == dict(asdict(wanted), entropy=pytest.approx(wanted.entropy, abs=2e-6))
        assert not clones
        assert reductions == [width]
        assert writes == [native.seq_len - len(prompt)]
        assert state.seq_len == native.seq_len
        for i, layer in enumerate(native.cache.layers):
            torch.testing.assert_close(state.cache.storage[i, 0, ..., :state.seq_len, :], layer.keys)
            torch.testing.assert_close(state.cache.storage[i, 1, ..., :state.seq_len, :], layer.values)


@pytest.mark.parametrize("use,entropy,rows", [
    ("scores", False, []), ("ids", False, [5]), ("reject", False, [2]),
    ("reject", True, [2]), ("accept", True, [2, 3]),
])
def test_replay_skips_unused_static_predictions(use, entropy, rows, monkeypatch):
    torch.manual_seed(413)
    config = LlamaConfig(vocab_size=32_000, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
                         eos_token_id=None, pad_token_id=0, attention_dropout=0.0)
    config._attn_implementation = "eager"
    base = TargetModel(LlamaForCausalLM(config))
    prompt = [5, 7, 9]
    ids = hf_ids(base, prompt, 6)
    pending, drafts = ids[:2], ids[2:5]
    if use == "reject":
        drafts[0] = (drafts[0] + 1) % config.vocab_size

    with closing(CudaGraphTarget(base, capacity=32, max_block_tokens=5, replay=False,
                                 capture_predictions=True)) as target:
        state, _ = target.prefill(prompt)
        native, _ = base.prefill(prompt)
        if use in ("scores", "ids"):
            expected = base.forward_block(native, pending + drafts)
        else:
            expected = verify_block_greedy(base, native, pending, drafts, compute_entropy=entropy)
        seen = []
        with monkeypatch.context() as patch:
            patch.setattr(torch, "get_num_threads", lambda: 1)
            for owner, name in ((torch, "argmax"), (torch.Tensor, "argmax"), (torch, "max")):
                operation = getattr(owner, name)
                def count(tensor, *args, reduction=operation, **kwargs):
                    if tensor.ndim and tensor.shape[-1] == config.vocab_size:
                        seen.append(tensor.numel() // config.vocab_size)
                    return reduction(tensor, *args, **kwargs)
                patch.setattr(owner, name, count)
            if use == "scores":
                actual = target.forward_block(state, pending + drafts)
            elif use == "ids":
                actual = target.forward_predictions(state, pending + drafts)
            else:
                actual = verify_block_greedy(target, state, pending, drafts, compute_entropy=entropy)
        if use == "scores":
            torch.testing.assert_close(actual, expected)
        elif use == "ids":
            assert actual == expected.argmax(-1).tolist()
        else:
            assert asdict(actual) == dict(asdict(expected), entropy=pytest.approx(expected.entropy, abs=2e-6))
        assert seen == rows
        assert state.seq_len == native.seq_len
        for i, layer in enumerate(native.cache.layers):
            torch.testing.assert_close(state.cache.storage[i, 0, ..., :state.seq_len, :], layer.keys)
            torch.testing.assert_close(state.cache.storage[i, 1, ..., :state.seq_len, :], layer.values)


@pytest.mark.parametrize("where", ["instance", "class", "parent"])
def test_entropy_uses_custom_block_forward(execution, monkeypatch, where):
    base, target = execution
    prompt = [5, 7, 9]
    pending, truth, *rest = hf_ids(base, prompt, 5)
    drafts = [(truth + 1) % base.model.config.vocab_size, *rest]
    state, _ = target.prefill(prompt)
    widths = []
    forward = target.forward_block

    def observe(state, tokens):
        widths.append(len(tokens))
        return forward(state, tokens)

    if where == "instance":
        monkeypatch.setattr(target, "forward_block", observe)
    else:
        cls = CudaGraphTarget if where == "class" else TargetModel
        monkeypatch.setattr(cls, "forward_block", lambda self, state, tokens: observe(state, tokens))
    result = verify_block_greedy(target, state, pending, drafts)
    assert widths == [1 + len(drafts)] and result.committed == [truth]
    assert result.entropy > 0 and state.seq_len == len(prompt) + 1


@pytest.mark.parametrize("method", ["forward_block", "forward_predictions", "crop"])
def test_verifier_respects_foreign_bound_method(tiny_target, monkeypatch, method):
    options = dict(capacity=32, max_block_tokens=5, replay=False, capture_predictions=True)
    with closing(CudaGraphTarget(tiny_target, **options)) as target, closing(CudaGraphTarget(tiny_target, **options)) as other:
        state, _ = target.prefill([1, 2, 3])
        target.forward_predictions(state, [4])
        monkeypatch.setattr(target, method, getattr(other, method))
        with pytest.raises(ValueError, match="different replay target"):
            verify_block_greedy(target, state, 5, [6, 7], compute_entropy=method != "forward_predictions")
