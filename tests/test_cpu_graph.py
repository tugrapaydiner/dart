import copy
import json
from contextlib import ExitStack, closing

import pytest
import torch
import yaml

from dart import cli
from dart.models.cpu_graph import CpuGraphTarget
from dart.models.target import TargetModel
from dart.runtime import factory
from dart.runtime.engine import DartEngine
from dart.verification import synthetic
from dart.verification.state_checks import RoundCase, _cache_pairs, check_verifier_state
from dart.verification.synthetic_replay import load_state_replay
from tests.conftest import build_tiny_target


def check_cache(actual, expected):
    assert actual.seq_len == expected.seq_len
    for pair, wanted in zip(_cache_pairs(actual.cache), _cache_pairs(expected.cache), strict=True):
        for tensor, reference in zip(pair, wanted):
            torch.testing.assert_close(tensor, reference, atol=2e-6, rtol=2e-5)


def test_cpu_graph_reuses_one_trace_for_interleaved_trees_and_blocks(monkeypatch):
    base = build_tiny_target()
    base.record_hidden = True
    reference = TargetModel(copy.deepcopy(base.model), record_hidden=True)
    with closing(CpuGraphTarget(base)) as target:
        assert target.model is base.model and target.setup_ms >= 0
        monkeypatch.setattr(torch.jit, "trace", lambda *a, **kw: pytest.fail("unexpected trace"))
        calls, graph = [], target._graph

        def observe(x, cos, sin, bias, past):
            calls.append((x.size(1), past[0].size(-2)))
            return graph(x, cos, sin, bias, past)

        monkeypatch.setattr(target, "_graph", observe)
        first, _ = target.prefill([5, 6, 7])
        second, _ = target.prefill([12, 13])
        first_ref, _ = reference.prefill([5, 6, 7])
        second_ref, _ = reference.prefill([12, 13])
        tree = ([8, 9], [21, 22, 11, 12], [-1, 0, -1, 2])
        scores = target.forward_tree(first, *tree)
        saved = scores.clone()
        torch.testing.assert_close(scores, reference.forward_tree(first_ref, *tree))
        torch.testing.assert_close(target.last_hidden_block, reference.last_hidden_block)
        check_cache(first, first_ref)
        target.gather_tree_tail(first, 5, [2, 3])
        reference.gather_tree_tail(first_ref, 5, [2, 3])
        for state, expected, tokens in ((second, second_ref, [7] * 16), (first, first_ref, [8]),
                                        (second, second_ref, [10, 11])):
            torch.testing.assert_close(target.forward_block(state, tokens), reference.forward_block(expected, tokens))
            check_cache(state, expected)
        assert calls == [(6, 3), (16, 2), (1, 7), (2, 18)]
        assert torch.equal(scores, saved)
        check_cache(first, first_ref)


@pytest.mark.parametrize("parents,tokens", [
    ([-1, -1, 1, 1, 3], [12, 8, 9, 11, 13]),
    ([-1, 0, -1, 0], [12, 14, 15, 2]),
    ([-1, -1, 1], [2, 3, 4]),
])
def test_cpu_graph_checks_rejected_rows_and_followup(parents, tokens):
    base = build_tiny_target()
    reference = copy.deepcopy(base.model)
    with closing(CpuGraphTarget(base)) as target:
        case = RoundCase("branch", [5, 6], 7, tokens, parents)
        report = check_verifier_state(target, reference, case, inspect_tree=True, compute_entropy=False)
        assert report.passed and report.tree_rows_checked == len(tokens) + 1


def test_cpu_graph_context_and_physical_width(monkeypatch):
    base = build_tiny_target()
    base.model.config.max_position_embeddings = 8
    with closing(CpuGraphTarget(base)) as target:
        state, _ = target.prefill([5] * 6)
        graph, calls = target._graph, []

        def count(*args):
            calls.append(True)
            return graph(*args)

        monkeypatch.setattr(target, "_graph", count)
        target.forward_block(state, [7, 8])
        assert len(calls) == 1 and state.seq_len == 8
        target.crop(state, 6)
        with pytest.raises(ValueError, match="context"):
            target.forward_tree(state, [6], [8, 9], [-1, 0])
        assert state.seq_len == 6 and not state._failed
        scores = target.forward_tree(state, [6], [8, 9], [-1, -1])
        assert len(calls) == 1  # Logical depth fits, packed storage needs a wider forward.
        ref, _ = base.prefill([5] * 6)
        torch.testing.assert_close(scores, base.forward_tree(ref, [6], [8, 9], [-1, -1]))
        check_cache(state, ref)


def test_cpu_graph_replay_guard_reasons(monkeypatch):
    with closing(CpuGraphTarget(build_tiny_target())) as target:
        state, _ = target.prefill([5, 6])
        assert target._replay_fallback(state, 16, None) is None
        assert target._replay_fallback(state, 17, None) == "width"
        assert target._replay_fallback(state, 1, torch.ones(1, 3)) == "mask"
        assert target._replay_fallback(None, 1, None) == "cache"
        assert target._replay_fallback(state, 1, None, last_logits_only=True) == "last_logits_only"
        monkeypatch.setattr(state.cache.layers[0], "update", state.cache.layers[0].update)
        assert target._replay_fallback(state, 1, None) == "cache_update"


def test_cpu_graph_wide_blocks_and_custom_updates_use_eager(monkeypatch):
    base = build_tiny_target()
    with closing(CpuGraphTarget(base)) as target:
        monkeypatch.setattr(target, "_graph", lambda *args: pytest.fail("unexpected replay"))
        state, _ = target.prefill([5, 6])
        ref, _ = base.prefill([5, 6])
        torch.testing.assert_close(target.forward_block(state, [7] * 17), base.forward_block(ref, [7] * 17))
        calls, update = [], state.cache.update

        def observe(*args, **kwargs):
            calls.append(True)
            return update(*args, **kwargs)

        monkeypatch.setattr(state.cache, "update", observe)
        torch.testing.assert_close(target.forward_block(state, [8]), base.forward_block(ref, [8]))
        assert len(calls) == len(base.model.model.layers)
        check_cache(state, ref)


@pytest.mark.parametrize("level", ["cache", "layer"])
@pytest.mark.parametrize("tree", [False, True])
def test_cpu_graph_custom_update_class_matches_eager(monkeypatch, level, tree):
    base = build_tiny_target()
    base.record_hidden = tree
    reference = TargetModel(copy.deepcopy(base.model), record_hidden=tree)
    with closing(CpuGraphTarget(base)) as target:
        state, _ = target.prefill([5, 6])
        ref, _ = reference.prefill([5, 6])
        cls = type(state.cache if level == "cache" else state.cache.layers[0])
        update = cls.update

        def change_values(self, key_states, value_states, *args, **kwargs):
            return update(self, key_states, -value_states, *args, **kwargs)

        with monkeypatch.context() as changes:
            changes.setattr(cls, "update", change_values)
            if tree:
                branch = ([7], [8, 9, 10], [-1, -1, 1])
                actual = target.forward_tree(state, *branch)
                expected = reference.forward_tree(ref, *branch)
                torch.testing.assert_close(target.last_hidden_block, reference.last_hidden_block)
                target.gather_tree_tail(state, 3, [1, 2])
                reference.gather_tree_tail(ref, 3, [1, 2])
            else:
                actual = target.forward_block(state, [7, 9, 10])
                expected = reference.forward_block(ref, [7, 9, 10])
            torch.testing.assert_close(actual, expected)
            check_cache(state, ref)

        assert target._replay_fallback(state, 1, None) is None
        torch.testing.assert_close(target.forward_block(state, [11]), reference.forward_block(ref, [11]))
        check_cache(state, ref)


def test_cpu_graph_custom_update_class_failure_stays_local(monkeypatch):
    base = build_tiny_target()
    base.record_hidden = True
    with closing(CpuGraphTarget(base)) as target:
        state, _ = target.prefill([5, 6])
        idle, _ = target.prefill([8])
        cls = type(state.cache.layers[0])
        update = cls.update

        def interrupt(self, *args, **kwargs):
            update(self, *args, **kwargs)
            raise RuntimeError("interrupted cache update")

        with monkeypatch.context() as changes:
            changes.setattr(cls, "update", interrupt)
            with pytest.raises(RuntimeError, match="interrupted cache update"):
                target.forward_block(state, [7])
        assert target.last_hidden_block is None
        with pytest.raises(RuntimeError, match="invalid"):
            target.forward_block(state, [7])
        target.forward_block(idle, [9])
        assert idle.seq_len == 2


@pytest.mark.parametrize("setting", ["training", "weight", "layer", "hook", "scaling", "autocast"])
def test_cpu_graph_rejects_changes_before_cache_write(setting, monkeypatch):
    base = build_tiny_target()
    with closing(CpuGraphTarget(base)) as target:
        state, _ = target.prefill([5, 6])
        layer = base.model.model.layers[0]
        with ExitStack() as stack:
            if setting == "training":
                layer.train()
            elif setting == "weight":
                with torch.no_grad():
                    layer.self_attn.q_proj.weight.add_(1)
            elif setting == "layer":
                layer.mlp.up_proj = copy.deepcopy(layer.mlp.up_proj)
            elif setting == "hook":
                stack.enter_context(layer.register_forward_hook(lambda *args: pytest.fail("hook ran")))
            elif setting == "scaling":
                monkeypatch.setattr(layer.self_attn, "scaling", 10.0)
            else:
                stack.enter_context(torch.autocast("cpu"))
            with pytest.raises(ValueError):
                target.forward_block(state, [7])
        assert state.seq_len == 2 and not state._failed


def test_cpu_graph_failure_is_request_local_and_close_is_final(monkeypatch):
    target = CpuGraphTarget(build_tiny_target())
    state, _ = target.prefill([5, 6])
    other, _ = target.prefill([8])

    def fail(*args):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as changes:
        changes.setattr(target, "_graph", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            target.forward_tree(state, [7], [8, 9], [-1, -1])
    with pytest.raises(RuntimeError, match="invalid"):
        target.forward_block(state, [7])
    target.forward_block(other, [9])
    target.close()
    target.close()
    with pytest.raises(RuntimeError, match="closed"):
        target.prefill([5])
    with pytest.raises(RuntimeError, match="closed"):
        target.forward_block(other, [8])
    assert other.seq_len == 2


def test_cpu_graph_requires_eager_attention():
    base = build_tiny_target()
    base.model.config._attn_implementation = "sdpa"
    with pytest.raises(ValueError, match="eager"):
        CpuGraphTarget(base)


def test_cpu_graph_config_builds_owned_engine(tmp_path):
    config = {
        "target": {"model": "tiny:17", "execution": "cpu_graph", "record_hidden": True},
        "verifier": "tree",
        "lanes": {"adaptive_lookup": {"block_costs": {1: 1, 5: 2}, "tree_costs": {5: 1}}},
        "decode": {"draft_len": 4, "max_new_tokens": 6},
    }
    path = tmp_path / "engine.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with DartEngine.from_config(str(path)) as engine:
        target = engine.target
        assert isinstance(target, CpuGraphTarget) and target.record_hidden
        assert target.execution_backend == "cpu_graph"
        reference = factory.build_target({"model": "tiny:17"})
        for prompt in ([5, 7, 5, 6, 5], [10, 11]):
            assert engine.generate(prompt).token_ids == reference.greedy_generate(prompt, 6)
    with pytest.raises(RuntimeError, match="closed"):
        target.prefill([5])


@pytest.mark.parametrize("option,value", [
    ("device", "cuda"), ("precision", "fp16"), ("attn_implementation", "sdpa"),
    ("cache_capacity", 64), ("cache_capacity", [16, 32]), ("max_block_tokens", 4),
    ("capture_predictions", True), ("replay_block_sizes", [1]), ("greedy_chunk_sizes", [2]),
])
def test_cpu_graph_config_rejects_incompatible_options_before_loading(monkeypatch, option, value):
    monkeypatch.setattr(factory, "_build_target", lambda spec: pytest.fail("model loaded"))
    with pytest.raises(ValueError, match="CPU graph|require static or cuda_graph"):
        factory.build_target({"model": "tiny:17", "execution": "cpu_graph", option: value})


@pytest.mark.parametrize("flags", [[], ["--state"], ["--state", "--no-entropy"]])
def test_cpu_graph_synthetic_checks_and_replay(tmp_path, monkeypatch, capsys, flags):
    path = tmp_path / "check.json"
    targets, widths = [], []
    prepare = CpuGraphTarget._prepare

    def observe(target):
        graph = prepare(target)
        targets.append(target)

        def run(x, *args):
            widths.append(x.size(1))
            return graph(x, *args)

        return run

    monkeypatch.setattr(CpuGraphTarget, "_prepare", observe)
    monkeypatch.setattr(synthetic.LlamaForCausalLM, "from_pretrained", lambda *a, **kw: pytest.fail("loaded weights"))
    rng = torch.random.get_rng_state()
    assert cli.main(["check", "--synthetic", "--execution", "cpu_graph", *flags, "--out", str(path)]) == 0
    assert "cpu_graph" in capsys.readouterr().out
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["execution"]["backend"] == "cpu_graph" and "cpu_graph" in data["reproduce"]
    assert max(widths) > 1 and len(targets) == 1
    if flags:
        saved = load_state_replay(path)
        assert saved.execution == "cpu_graph" and saved.compute_entropy == ("--no-entropy" not in flags)
        assert saved.operations == synthetic.synthetic_state_operations()
        widths.clear()
        assert cli.main(["check", "--synthetic", "--state", "--replay", str(path)]) == 0
        assert max(widths) > 1 and len(targets) == 2
    else:
        assert data["summary"]["passed"] == 24
        assert {row["backend"] for row in data["results"]} == {"greedy", "block", "tree", "adaptive"}
    assert all(t._closed and t._graph is None for t in targets)
    assert torch.equal(rng, torch.random.get_rng_state())
