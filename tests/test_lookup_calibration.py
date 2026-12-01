import json
from collections import Counter
from dataclasses import replace

import pytest

from dart import cli
from dart.models.target import TargetModel
from dart.presets import supra_config
from dart.runtime import factory
from tests.conftest import build_tiny_target
from tests.test_cli_check import Tokenizer


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("test the local table", encoding="utf-8")
    output = tmp_path / "prices.json"
    loaded = []

    def load(spec):
        loaded.append(spec)
        tiny = build_tiny_target().model
        tiny.set_attn_implementation(spec["attn_implementation"])
        return TargetModel(tiny, tokenizer=Tokenizer(), device="cpu")

    monkeypatch.setattr(factory, "_build_target", load)
    return ["calibrate", "--model", str(model), "--prompt-file", str(prompt), "--out", str(output)], output, loaded


def test_calibration_command_produces_a_lookup_preset(inputs):
    args, out, loaded = inputs
    assert cli.main([*args, "--repeats", "1"]) == 0
    costs = json.loads(out.read_text())
    assert set(costs) == {"block_costs", "tree_costs"}
    assert set(costs["block_costs"]) == {str(i) for i in range(1, 10)}
    assert set(costs["tree_costs"]) == {str(i) for i in range(3, 17)}
    assert all(v > 0 for curve in costs.values() for v in curve.values())
    preset = supra_config(args[2], policy="adaptive_lookup", lookup_costs=costs)
    assert loaded == [preset["target"]]


def test_calibration_counts_real_shapes_and_discards_warmup(monkeypatch):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    verifier = calib.verify_tree_greedy
    observed = []

    def check(target, state, pending, tree, **kwargs):
        assert state.seq_len == 3 and kwargs["compute_entropy"] is False
        result = verifier(target, state, pending, tree, **kwargs)
        assert not result.n_draft_accepted and state.seq_len == 4
        kind = "tree_costs" if tree.parent.count(-1) > 1 else "block_costs"
        observed.append((kind, 1 + len(tree)))
        return result

    ticks = iter(t for interval in (80, 5, 9, 1) for _ in range(23) for t in (0, interval / 1000))
    monkeypatch.setattr(calib, "verify_tree_greedy", check)
    monkeypatch.setattr(calib, "perf_counter", lambda: next(ticks))
    prices = calib.measure_lookup_costs(target, [3, 4, 5], repeats=3)
    assert len(observed) == 92 and len(set(observed)) == 23
    assert set(Counter(observed).values()) == {4}
    assert all(v == pytest.approx(5) for curve in prices.values() for v in curve.values())


def test_calibration_uses_logical_branch_depth():
    from benchmarks.lookup_calibration import measure_lookup_costs

    target = build_tiny_target()
    target.model.config.max_position_embeddings = 24
    prompt = [3] * 15
    lengths = []

    def observe(module, args, kwargs):
        prefix = kwargs["past_key_values"].get_seq_length()
        physical = prefix + kwargs["input_ids"].size(1)
        positions = kwargs.get("position_ids")
        logical = physical if positions is None else int(positions.max()) + 1
        lengths.append((physical, logical))

    with target.model.register_forward_pre_hook(observe, with_kwargs=True):
        costs = measure_lookup_costs(target, prompt, repeats=1)
    assert set(costs["block_costs"]) == set(range(1, 10))
    assert set(costs["tree_costs"]) == set(range(3, 17))
    assert max(logical for _, logical in lengths) == 24
    assert (31, 17) in lengths  # The 15 siblings share one position.


@pytest.mark.parametrize("model_limit, prompt_len", [(24, 16), (2048, 1016)])
def test_calibration_rejects_first_oversized_chain(monkeypatch, model_limit, prompt_len):
    from benchmarks.lookup_calibration import measure_lookup_costs

    target = build_tiny_target()
    target.model.config.max_position_embeddings = model_limit
    monkeypatch.setattr(target, "prefill", lambda *args: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError):
        measure_lookup_costs(target, [3] * prompt_len, repeats=1)


@pytest.mark.parametrize("prompt,repeats,seed", [
    ([], 1, 0), ([1] * 1024, 1, 0), ([-1], 1, 0), ([True], 1, 0), ([3], 0, 0), ([3], 1, -1),
])
def test_invalid_calibration_fails_before_prefill(monkeypatch, prompt, repeats, seed):
    from benchmarks.lookup_calibration import measure_lookup_costs

    target = build_tiny_target()
    monkeypatch.setattr(target, "prefill", lambda *a: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError):
        measure_lookup_costs(target, prompt, repeats=repeats, seed=seed)


def test_failed_shape_leaves_no_cost_file(inputs, monkeypatch):
    from benchmarks import lookup_calibration as calib

    args, out, _ = inputs
    verify = calib.verify_tree_greedy

    def wrong(*args, **kwargs):
        result = verify(*args, **kwargs)
        return replace(result, committed=[])

    monkeypatch.setattr(calib, "verify_tree_greedy", wrong)
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--repeats", "1"])
    assert error.value.code == 2 and not out.exists()


def test_existing_calibration_file_is_preserved(inputs):
    args, out, loaded = inputs
    out.write_text("existing", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2 and out.read_text() == "existing" and not loaded
