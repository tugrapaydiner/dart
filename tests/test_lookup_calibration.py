import json
from collections import Counter
from contextlib import closing
from dataclasses import replace

import pytest

from dart import cli
from dart.models.cpu_graph import CpuGraphTarget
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


@pytest.mark.parametrize("extra", [[], ["--outcome", "accept-last"], ["--block-accepts", "4"]])
def test_calibration_command_produces_a_lookup_preset(inputs, extra):
    args, out, loaded = inputs
    assert cli.main([*args, "--repeats", "1", *extra]) == 0
    costs = json.loads(out.read_text())
    assert set(costs) == {"block_costs", "tree_costs"}
    assert set(costs["block_costs"]) == {str(i) for i in range(1, 10)}
    assert set(costs["tree_costs"]) == {str(i) for i in range(3, 17)}
    assert all(v > 0 for curve in costs.values() for v in curve.values())
    preset = supra_config(args[2], policy="adaptive_lookup", lookup_costs=costs)
    assert loaded == [preset["target"]]


@pytest.mark.parametrize("outcome", ["accept-first", "accept-last"])
def test_accepted_calibration_uses_selected_slot(monkeypatch, outcome):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()  # Both the accepted token and its bonus are 0.
    target.eos_token_ids = frozenset(range(15, target.model.config.vocab_size))
    verifier = calib.verify_tree_greedy
    seen = Counter()

    def check(target, state, pending, tree, **kwargs):
        assert state.seq_len == 3
        result = verifier(target, state, pending, tree, **kwargs)
        fan = tree.parent.count(-1) > 1
        if tree.tokens:
            slot = len(tree) - 1 if fan and outcome == "accept-last" else 0
            assert tree.tokens[slot] == 0 and tree.tokens.count(0) == 1
            assert result.hidden_index == slot + 1 and result.committed == [0, 0]
            assert result.n_draft_accepted == 1 and state.seq_len == 5
        else:
            assert result.committed == [0] and result.n_draft_accepted == 0 and state.seq_len == 4
        seen[fan, len(tree)] += 1
        return result

    monkeypatch.setattr(calib, "verify_tree_greedy", check)
    calib.measure_lookup_costs(target, [3, 4, 5], repeats=1, outcome=outcome)
    assert len(seen) == 23 and set(seen.values()) == {2}


@pytest.mark.parametrize("row, path", [(0, []), (2, [1]), (3, [1, 2]), (4, [0, 3]), (6, [1, 2, 5])])
def test_selected_tree_measures_the_requested_path(monkeypatch, row, path):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    target.model.config.max_position_embeddings = 7  # Three prompt tokens, pending, and three levels.
    target.eos_token_ids = frozenset()
    parents = [-1, -1, 1, 0, 2, 2]
    verify = calib.verify_tree_greedy
    seen = Counter()

    def record(target, state, pending, tree, **kwargs):
        assert state.seq_len == 3
        result = verify(target, state, pending, tree, **kwargs)
        if len(tree):
            assert tree.parent == parents
            assert len(set(zip(parents, tree.tokens))) == len(tree)
            assert [tree.tokens[i] for i in path] == [0] * len(path)
            assert result.hidden_index == row and result.n_draft_accepted == len(path)
            assert result.committed == [0] * (1 + len(path))
        seen[len(tree)] += 1
        return result

    monkeypatch.setattr(calib, "verify_tree_greedy", record)
    costs = calib.measure_tree_costs(target, [5, 4, 6], parents, retained_row=row, repeats=1)
    assert seen == {0: 2, 6: 2}
    assert set(costs["block_costs"]) == {1} and set(costs["tree_costs"]) == {7}
    with pytest.raises(ValueError, match="4 free context positions"):
        calib.measure_tree_costs(target, [3, 4, 5, 6], parents, retained_row=row)


@pytest.mark.parametrize("parents, row", [
    ([], 0), ([-1] * 16, 0), ([-1, 0, 1], 1), ([-1, True, -1], 0),
    ([-1, 1, -1], 0), ([-1, -1], -1), ([-1, -1], 3), ([-1, -1], True),
])
def test_selected_tree_rejects_invalid_layout_before_model_access(parents, row):
    from benchmarks.lookup_calibration import measure_tree_costs

    with pytest.raises(ValueError):
        measure_tree_costs(None, [1], parents, retained_row=row)


def test_selected_tree_handles_limited_siblings_and_eos():
    from benchmarks.lookup_calibration import measure_tree_costs

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    vocab = range(target.model.config.vocab_size)
    target.eos_token_ids = frozenset(t for t in vocab if t not in (1, 2))
    assert 3 in measure_tree_costs(target, [1], [-1, -1], repeats=1)["tree_costs"]
    with pytest.raises(ValueError, match="nonterminal"):
        measure_tree_costs(target, [1], [-1, -1], retained_row=1)
    target.eos_token_ids = frozenset(t for t in vocab if t not in (0, 1))
    with pytest.raises(ValueError, match="distinct"):
        measure_tree_costs(target, [1], [-1, -1])
    assert 3 in measure_tree_costs(target, [1], [-1, -1], retained_row=2, repeats=1)["tree_costs"]


def test_selected_tree_cli_can_keep_a_layout_price(inputs):
    args, out, _ = inputs
    flags = ["--tree-parents", "-1", "0", "-1", "2", "--tree-row", "2", "--tree-layout-only", "--repeats", "1"]
    assert cli.main([*args, *flags]) == 0
    costs = json.loads(out.read_text())
    layout, = costs["tree_layouts"]
    assert costs["tree_costs"] == {} and layout["parents"] == [-1, 0, -1, 2] and layout["cost"] > 0
    costs["block_costs"]["1"] = 100 * layout["cost"]
    preset = supra_config(args[2], policy="adaptive_lookup", lookup_costs=costs)
    with factory.build_engine(preset) as engine:
        assert engine.drafter.propose_tree([4, 8, 9, 4, 6, 7, 4], 2).parent == layout["parents"]
        assert engine.drafter.propose_tree([3, 4, 5, 6], 1).parent == []


def test_layout_price_flag_requires_tree_parents(inputs, capsys):
    args, out, loaded = inputs
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--tree-layout-only"])
    assert error.value.code == 2 and not loaded and not out.exists()
    assert "--tree-layout-only requires --tree-parents" in capsys.readouterr().err


def test_selected_tree_cli_writes_a_lookup_table(inputs, capsys):
    args, out, loaded = inputs
    assert cli.main([*args, "--tree-parents", "-1", "0", "0", "--tree-row", "3", "--repeats", "1"]) == 0
    costs = json.loads(out.read_text())
    assert set(costs["block_costs"]) == {"1"} and set(costs["tree_costs"]) == {"4"}
    preset = supra_config(args[2], policy="adaptive_lookup", lookup_costs=costs)
    assert loaded == [preset["target"]] and "row 3" in capsys.readouterr().out


def test_tree_outcome_sweep_visits_each_row_once_per_pass(monkeypatch):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    target.eos_token_ids = frozenset()
    parents = [-1, 0, 0, -1, 3, 4]
    depths = [0, 1, 2, 2, 1, 2, 3]
    seen = Counter()
    prefill, verify, measure = target.prefill, calib.verify_tree_greedy, calib._measure

    def fill(ids):
        seen["prefill"] += 1
        return prefill(ids)

    def check(model, state, pending, tree, **kwargs):
        assert state.seq_len == 3
        result = verify(model, state, pending, tree, **kwargs)
        if len(tree):
            row = result.hidden_index
            assert tree.parent == parents and len(set(zip(parents, tree.tokens))) == len(tree)
            assert result.committed == [0] * (depths[row] + 1)
            seen[row] += 1
        else:
            seen["greedy"] += 1
        return result

    def prices(*args, **kwargs):
        return {key: 10 + key[2] for key in measure(*args, **kwargs)}

    monkeypatch.setattr(target, "prefill", fill)
    monkeypatch.setattr(calib, "verify_tree_greedy", check)
    monkeypatch.setattr(calib, "_measure", prices)
    table = calib.measure_tree_costs(target, [5, 4, 6], parents, retained_row=None, repeats=1)
    assert seen == {"prefill": 1, "greedy": 2, **dict.fromkeys(range(7), 2)}
    assert table == {"block_costs": {1: 10}, "tree_costs": {},
                     "tree_layouts": [{"parents": parents, "outcomes": {0: 10, 1: 12.5, 2: 40 / 3, 3: 16}}]}


@pytest.mark.parametrize("row", [1, None])
@pytest.mark.parametrize("lengths", [None, [1, 3]], ids=["trees", "combined_block_tree"])
def test_joint_tree_layouts_keep_prices_and_share_prefill(monkeypatch, row, lengths):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    target.eos_token_ids = frozenset()
    layouts = [[-1, -1, -1], [-1, 0, 0]]
    fills, visits, clock = [], [], [0]
    prefill, verify = target.prefill, calib.verify_tree_greedy

    def fill(ids):
        fills.append(list(ids))
        return prefill(ids)

    def check(model, state, pending, tree, **kwargs):
        assert state.seq_len == 3
        result = verify(model, state, pending, tree, **kwargs)
        slot = result.hidden_index
        base = 10 * (1 + layouts.index(tree.parent)) if tree.parent in layouts else 1 + 2 * len(tree)
        clock[0] += base + slot
        visits.append((tuple(tree.parent), slot))
        return result

    monkeypatch.setattr(target, "prefill", fill)
    monkeypatch.setattr(calib, "verify_tree_greedy", check)
    monkeypatch.setattr(calib, "perf_counter", lambda: clock[0] / 1000)
    table = calib.measure_tree_layouts(target, [5, 4, 6], [*layouts, layouts[0]],
                                       retained_row=row, repeats=2, seed=3, draft_lengths=lengths)
    rows = range(4) if row is None else [row]
    wanted = [(tuple(parents), slot) for parents in layouts for slot in rows]
    wanted.append(((), 0))  # One greedy control per pass.
    for length in lengths or ():
        wanted.extend((tuple(range(-1, length - 1)), slot) for slot in range(length + 1))
    n = len(wanted)
    assert fills == [[5, 4, 6]] and Counter(visits) == Counter(wanted * 3)
    assert visits[n:2 * n] == visits[2 * n:][::-1]
    assert not table["tree_costs"]
    if lengths:
        assert table["block_costs"] == pytest.approx({1: 1, 2: 3, 4: 7})
        assert set(table["block_outcomes"]) == {1, 2, 4}
        for length in [0, *lengths]:
            assert table["block_outcomes"][length + 1] == pytest.approx(
                {slot: 1 + 2 * length + slot for slot in range(length + 1)}
            )
    else:
        assert table["block_costs"] == pytest.approx({1: 1}) and "block_outcomes" not in table
    first, second = table["tree_layouts"]
    assert [first["parents"], second["parents"]] == layouts
    if row is None:
        assert first["outcomes"] == pytest.approx({0: 10, 1: 12})
        assert second["outcomes"] == pytest.approx({0: 20, 1: 21, 2: 22.5})
    else:
        assert [first["cost"], second["cost"]] == pytest.approx([11, 21])


@pytest.mark.parametrize("flag,price", [(["--tree-outcomes"], "outcomes"), (["--tree-row", "1"], "cost")])
def test_joint_tree_layouts_cli_preserves_same_width_geometries(inputs, flag, price):
    args, out, loaded = inputs
    layouts = [[-1, -1, -1], [-1, 0, 0]]
    for parents in layouts:
        args.extend(["--tree-parents", *map(str, parents)])
    assert cli.main([*args, *flag, "--repeats", "1"]) == 0
    table = json.loads(out.read_text())
    assert table["tree_costs"] == {} and [e["parents"] for e in table["tree_layouts"]] == layouts
    assert all(price in e for e in table["tree_layouts"])
    assert loaded == [supra_config(args[2], policy="adaptive_lookup", lookup_costs=table)["target"]]


@pytest.mark.parametrize("bad", [["-1", "0"], ["-1", "2", "0"]])
def test_joint_tree_layouts_cli_checks_earlier_flags(inputs, bad):
    args, out, loaded = inputs
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--tree-parents", *bad, "--tree-parents", "-1", "-1", "--repeats", "1"])
    assert error.value.code == 2 and not loaded and not out.exists()


def test_tree_outcome_sweep_cli_writes_usable_depth_prices(inputs):
    args, out, loaded = inputs
    assert cli.main([*args, "--tree-parents", "-1", "0", "0", "--tree-outcomes", "--repeats", "1"]) == 0
    table = json.loads(out.read_text())
    layout, = table["tree_layouts"]
    assert layout["parents"] == [-1, 0, 0] and set(layout["outcomes"]) == {"0", "1", "2"}
    assert all(price > 0 for price in layout["outcomes"].values())
    preset = supra_config(args[2], policy="adaptive_lookup", lookup_costs=table)
    assert loaded == [preset["target"]] and not table["tree_costs"]


def test_tree_outcome_sweep_cli_requires_tree_parents(inputs, capsys):
    args, out, loaded = inputs
    with pytest.raises(SystemExit):
        cli.main([*args, "--tree-outcomes"])
    assert "--tree-outcomes requires --tree-parents" in capsys.readouterr().err
    assert not loaded and not out.exists()


@pytest.mark.parametrize("flags,key", [
    ([], "tree_costs"), (["--tree-layout-only"], "cost"), (["--tree-outcomes"], "outcomes"),
])
def test_combined_block_tree_command(inputs, monkeypatch, flags, key):
    args, out, loaded = inputs
    monkeypatch.setattr(TargetModel, "_collect_eos_ids", lambda self: frozenset())
    assert cli.main([*args, "--block-outcomes", "--block-draft-lengths", "2",
                     "--tree-parents", "-1", "-1", *flags, "--repeats", "1"]) == 0
    table = json.loads(out.read_text())
    assert set(table["block_outcomes"]) == {"1", "3"} and set(table["block_outcomes"]["3"]) == {"0", "1", "2"}
    if key == "tree_costs":
        assert set(table[key]) == {"3"} and "tree_layouts" not in table
    else:
        layout, = table["tree_layouts"]
        assert layout["parents"] == [-1, -1] and key in layout and not table["tree_costs"]
    assert loaded == [supra_config(args[2], policy="adaptive_lookup", lookup_costs=table)["target"]]


@pytest.mark.parametrize("lengths,parents", [([3], [-1, -1]), ([1], [-1, 0, 1, -1])])
def test_combined_block_tree_checks_longest_context(monkeypatch, lengths, parents):
    from benchmarks.lookup_calibration import measure_tree_layouts

    target = build_tiny_target()
    target.model.config.max_position_embeddings = 5
    monkeypatch.setattr(target, "prefill", lambda *_: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError, match="4 free context positions"):
        measure_tree_layouts(target, [1, 2], [parents], retained_row=None, draft_lengths=lengths)


@pytest.mark.parametrize("flags", [
    ["--tree-row", "1"], ["--tree-parents", "-1", "0"], ["--tree-parents", "-1", "-1", "--tree-row", "3"],
    ["--tree-parents", "-1", "-1", "--block-accepts", "1"],
    ["--tree-parents", "-1", "-1", "--outcome", "accept-first"],
    ["--tree-parents", "-1", "-1", "--tree-outcomes", "--tree-row", "1"],
])
def test_selected_tree_cli_checks_options_before_loading(inputs, flags):
    args, out, loaded = inputs
    with pytest.raises(SystemExit) as error:
        cli.main([*args, *flags])
    assert error.value.code == 2 and not loaded and not out.exists()


def test_accepted_calibration_refuses_terminal_correction(monkeypatch):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    target.eos_token_ids = frozenset({0})
    monkeypatch.setattr(calib, "verify_tree_greedy", lambda *a, **kw: pytest.fail("unexpected sweep"))
    with pytest.raises(ValueError, match="nonterminal"):
        calib.measure_lookup_costs(target, [3], outcome="accept-first")


@pytest.mark.parametrize("outcome,depth", [("reject", 3), ("accept-last", 8), ("accept-first", 0)])
def test_block_accepts_separates_chains_and_siblings(monkeypatch, outcome, depth):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    target.model.config.max_position_embeddings = 24
    prompt = [3] * 15  # Exactly nine positions remain for the longest chain.
    verifier = calib.verify_tree_greedy
    seen = Counter()

    def check(target, state, pending, tree, **kwargs):
        assert state.seq_len == len(prompt)
        fan = tree.parent.count(-1) > 1
        if fan:
            hits = int(outcome != "reject")
            row = len(tree) if outcome == "accept-last" else hits
            assert [i for i, token in enumerate(tree.tokens, 1) if token == 0] == ([row] if hits else [])
        else:
            hits = row = min(depth, len(tree))
            assert tree.tokens[:hits] == [0] * hits and 0 not in tree.tokens[hits:]
        result = verifier(target, state, pending, tree, **kwargs)
        assert result.committed == [0] * (hits + 1) and result.n_draft_accepted == hits
        assert result.hidden_index == row and state.seq_len == len(prompt) + hits + 1
        seen[fan, len(tree)] += 1
        return result

    monkeypatch.setattr(calib, "verify_tree_greedy", check)
    calib.measure_lookup_costs(target, prompt, repeats=1, outcome=outcome, block_accepts=depth)
    assert len(seen) == 23 and set(seen.values()) == {2}


def test_block_accepts_can_end_before_eos(monkeypatch):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.eos_token_ids = frozenset({7})

    def predict_next(model, args, kwargs, output):
        tokens = kwargs["input_ids"][:, -output.logits.size(1):]
        ids = (tokens + 1) % output.logits.size(-1)
        output.logits.zero_().scatter_(-1, ids.unsqueeze(-1), 1)

    with target.model.register_forward_hook(predict_next, with_kwargs=True):
        calib.measure_lookup_costs(target, [3], repeats=1, block_accepts=2)  # Accept 5, 6 and return EOS.
        monkeypatch.setattr(calib, "verify_tree_greedy", lambda *a, **kw: pytest.fail("unexpected sweep"))
        with pytest.raises(ValueError, match="nonterminal"):
            calib.measure_lookup_costs(target, [3], repeats=1, block_accepts=3)


@pytest.mark.parametrize("depth", [-1, 9, True, 1.5])
def test_block_accepts_requires_a_supported_depth(monkeypatch, depth):
    from benchmarks.lookup_calibration import measure_lookup_costs

    target = build_tiny_target()
    monkeypatch.setattr(target, "prefill", lambda *args: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError, match="block_accepts"):
        measure_lookup_costs(target, [3], block_accepts=depth)


def test_accepted_calibration_preserves_seeded_shape_order(monkeypatch):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    verifier = calib.verify_tree_greedy
    order = []

    def record(target, state, pending, tree, **kwargs):
        order.append((len(tree), tree.parent.count(-1)))
        return verifier(target, state, pending, tree, **kwargs)

    monkeypatch.setattr(calib, "verify_tree_greedy", record)
    calib.measure_lookup_costs(target, [3, 4], repeats=1)
    expected = order.copy()
    for outcome, depth in (("accept-first", None), ("accept-last", None), ("reject", 4), ("accept-last", 8)):
        order.clear()
        calib.measure_lookup_costs(target, [3, 4], repeats=1, outcome=outcome, block_accepts=depth)
        assert order == expected


def test_accepted_calibration_checks_the_verified_slot(inputs, monkeypatch, capsys):
    from benchmarks import lookup_calibration as calib

    args, out, _ = inputs
    verifier = calib.verify_tree_greedy

    def wrong(target, state, pending, tree, **kwargs):
        result = verifier(target, state, pending, tree, **kwargs)
        return replace(result, hidden_index=1) if tree.parent.count(-1) > 1 else result

    monkeypatch.setattr(calib, "verify_tree_greedy", wrong)
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--repeats", "1", "--outcome", "accept-last"])
    assert error.value.code == 2 and not out.exists()
    assert "disagreed" in capsys.readouterr().err


def test_accepted_calibration_rejects_an_unknown_outcome(monkeypatch):
    from benchmarks.lookup_calibration import measure_lookup_costs

    target = build_tiny_target()
    monkeypatch.setattr(target, "prefill", lambda *args: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError, match="outcome"):
        measure_lookup_costs(target, [3], outcome="unknown")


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


def test_block_outcomes_measure_each_depth_from_one_prefix(monkeypatch):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.eos_token_ids = frozenset({12})
    prompt = [1, 2]
    starts = []
    order = []
    prefill = target.prefill
    verify = calib.verify_tree_greedy

    def start(tokens):
        starts.append(list(tokens))
        return prefill(tokens)

    def next_id(module, args, kwargs, output):
        ids = (kwargs["input_ids"][:, -output.logits.size(1):] + 1) % output.logits.size(-1)
        output.logits.zero_().scatter_(-1, ids.unsqueeze(-1), 1)

    def check(model, state, pending, tree, **kwargs):
        assert state.seq_len == len(prompt) and pending == 3 and kwargs["compute_entropy"] is False
        assert tree.parent == list(range(-1, len(tree) - 1))
        result = verify(model, state, pending, tree, **kwargs)
        hits = result.n_draft_accepted
        assert result.committed == list(range(4, 5 + hits)) and result.finished == (hits == 8)
        assert state.seq_len == len(prompt) + hits + 1
        order.append((1 + len(tree), hits))
        return result

    ticks = iter(t for ms in (90, 3, 7) for _ in range(45) for t in (0, ms / 1000))
    monkeypatch.setattr(calib, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(target, "prefill", start)
    monkeypatch.setattr(calib, "verify_tree_greedy", check)
    with target.model.register_forward_hook(next_id, with_kwargs=True):
        costs = calib.measure_block_outcomes(target, prompt, repeats=2)
    cells = {(n, k) for n in range(1, 10) for k in range(n)}
    assert starts == [prompt] and Counter(order) == {key: 3 for key in cells}
    assert order[90:] == order[45:90][::-1]
    assert {(n, k) for n, row in costs.items() for k in row} == cells
    assert all(v == pytest.approx(5) for row in costs.values() for v in row.values())


def test_block_outcomes_command_writes_one_table(inputs, monkeypatch):
    args, out, loaded = inputs
    monkeypatch.setattr(TargetModel, "_collect_eos_ids", lambda self: frozenset())
    assert cli.main([*args, "--block-outcomes", "--repeats", "1"]) == 0
    payload = json.loads(out.read_text())
    assert len(loaded) == 1 and set(payload) == {"block_outcomes"}
    for rows in range(1, 10):
        curve = payload["block_outcomes"][str(rows)]
        assert set(curve) == {str(k) for k in range(rows)} and min(curve.values()) > 0


@pytest.mark.parametrize("extra", [["--block-accepts", "0"], ["--outcome", "accept-first"]])
def test_block_outcomes_reject_conflicting_options_before_loading(inputs, extra, capsys):
    args, out, loaded = inputs
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--block-outcomes", *extra])
    assert error.value.code == 2 and not loaded and not out.exists()
    assert "block-outcomes measures every block depth" in capsys.readouterr().err


def test_block_outcomes_need_only_two_nonterminal_draft_ids():
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    target.eos_token_ids = frozenset(range(2, target.model.config.vocab_size))
    assert len(calib.measure_block_outcomes(target, [0], repeats=1)[9]) == 9


def test_block_outcomes_check_the_last_accepted_row(inputs, monkeypatch, capsys):
    from benchmarks import lookup_calibration as calib

    args, out, _ = inputs
    monkeypatch.setattr(TargetModel, "_collect_eos_ids", lambda self: frozenset())
    verify = calib.verify_tree_greedy

    def wrong(*args, **kwargs):
        result = verify(*args, **kwargs)
        return replace(result, hidden_index=0) if result.n_draft_accepted == 7 else result

    monkeypatch.setattr(calib, "verify_tree_greedy", wrong)
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--block-outcomes", "--repeats", "1"])
    assert error.value.code == 2 and not out.exists() and "disagreed" in capsys.readouterr().err


@pytest.mark.parametrize("depth,expected", [(0, "1 block outcome"), (3, "10 block outcomes"), (15, "136 block outcomes")])
def test_block_calibration_depth_command(inputs, monkeypatch, capsys, depth, expected):
    args, out, _ = inputs
    monkeypatch.setattr(TargetModel, "_collect_eos_ids", lambda self: frozenset())
    assert cli.main([*args, "--block-outcomes", "--max-block-drafts", str(depth), "--repeats", "1"]) == 0
    payload = json.loads(out.read_text())
    costs = supra_config(args[2], policy="adaptive_lookup", lookup_costs=payload)["lanes"]["adaptive_lookup"]
    assert set(costs["block_outcomes"]) == set(range(1, depth + 2))
    for rows, curve in costs["block_outcomes"].items():
        assert set(curve) == set(range(rows)) and all(value > 0 for value in curve.values())
    assert f"Measured {expected} at" in capsys.readouterr().out


def test_block_calibration_depth_uses_remaining_context(monkeypatch):
    from benchmarks.lookup_calibration import measure_block_outcomes

    target = build_tiny_target()
    target.model.config.max_position_embeddings = 12
    target.eos_token_ids = frozenset(range(1, target.model.config.vocab_size))
    target.model.lm_head.weight.detach().zero_()
    assert set(measure_block_outcomes(target, [0] * 11, max_drafts=0, repeats=1)) == {1}
    monkeypatch.setattr(target, "prefill", lambda *a: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError, match="2 free context positions"):
        measure_block_outcomes(target, [0] * 11, max_drafts=1)


@pytest.mark.parametrize("depth", [-1, 16, True, 3.5])
def test_block_calibration_depth_rejects_invalid_limits(monkeypatch, depth):
    from benchmarks.lookup_calibration import measure_block_outcomes

    target = build_tiny_target()
    monkeypatch.setattr(target, "prefill", lambda *a: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError, match="max_drafts"):
        measure_block_outcomes(target, [0], max_drafts=depth)


def test_block_calibration_depth_requires_outcome_sweep(inputs, capsys):
    args, out, loaded = inputs
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--max-block-drafts", "4"])
    assert error.value.code == 2 and not loaded and not out.exists()
    assert "requires --block-outcomes" in capsys.readouterr().err


def test_selected_block_lengths_measure_only_requested_shapes(monkeypatch):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    target.eos_token_ids = frozenset({2})
    order = []
    starts = []
    prefill = target.prefill
    verify = calib.verify_tree_greedy

    def start(prompt):
        starts.append(prompt)
        return prefill(prompt)

    def observe(target, state, pending, tree, **kwargs):
        assert state.seq_len == 2
        result = verify(target, state, pending, tree, **kwargs)
        order.append((len(tree), result.n_draft_accepted))
        return result

    monkeypatch.setattr(target, "prefill", start)
    monkeypatch.setattr(calib, "verify_tree_greedy", observe)
    costs = calib.measure_block_outcomes(target, [1, 3], draft_lengths=(5, 2, 5), repeats=2)
    cells = {(width, hits) for width in (0, 2, 5) for hits in range(width + 1)}
    assert starts == [[1, 3]] and Counter(order) == {cell: 3 for cell in cells}
    assert order[-len(cells):] == order[len(cells):2 * len(cells)][::-1]
    assert {(rows - 1, hits) for rows, row in costs.items() for hits in row} == cells


def test_selected_block_lengths_preserve_full_sweep_order(monkeypatch):
    from benchmarks import lookup_calibration as calib

    target = build_tiny_target()
    target.model.lm_head.weight.detach().zero_()
    target.eos_token_ids = frozenset()
    verify = calib.verify_tree_greedy
    seen = []

    def observe(target, state, pending, tree, **kwargs):
        seen.append(tuple(tree.tokens))
        return verify(target, state, pending, tree, **kwargs)

    monkeypatch.setattr(calib, "verify_tree_greedy", observe)
    calib.measure_block_outcomes(target, [1], max_drafts=3, repeats=1, seed=23)
    expected = seen.copy()
    seen.clear()
    calib.measure_block_outcomes(target, [1], draft_lengths=[2, 1, 0, 3, 1], repeats=1, seed=23)
    assert seen == expected


def test_selected_block_lengths_use_the_requested_context(monkeypatch):
    from benchmarks.lookup_calibration import measure_block_outcomes

    target = build_tiny_target()
    target.model.config.max_position_embeddings = 4
    target.model.lm_head.weight.detach().zero_()
    target.eos_token_ids = frozenset(range(1, target.model.config.vocab_size))
    assert set(measure_block_outcomes(target, [0] * 3, draft_lengths=[0], repeats=1)) == {1}
    monkeypatch.setattr(target, "prefill", lambda *args: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError, match="3 free context positions"):
        measure_block_outcomes(target, [0] * 2, draft_lengths=[2])


@pytest.mark.parametrize("lengths", [[], 2, "12", bytes([1, 2]), [True], [2.5], [-1], [2, 16]])
def test_selected_block_lengths_validate_before_prefill(monkeypatch, lengths):
    from benchmarks.lookup_calibration import measure_block_outcomes

    target = build_tiny_target()
    monkeypatch.setattr(target, "prefill", lambda *args: pytest.fail("unexpected prefill"))
    with pytest.raises(ValueError, match="draft_lengths"):
        measure_block_outcomes(target, [0], draft_lengths=lengths)


def test_selected_block_lengths_reject_two_depth_options():
    from benchmarks.lookup_calibration import measure_block_outcomes

    with pytest.raises(ValueError, match="max_drafts"):
        measure_block_outcomes(build_tiny_target(), [0], max_drafts=3, draft_lengths=[2])


def test_selected_block_lengths_command_writes_usable_prices(inputs, monkeypatch, capsys):
    args, output, loaded = inputs
    monkeypatch.setattr(TargetModel, "_collect_eos_ids", lambda self: frozenset())
    assert cli.main([*args, "--block-outcomes", "--block-draft-lengths", "15", "4", "8", "15", "--repeats", "1"]) == 0
    preset = supra_config(args[2], policy="adaptive_lookup", lookup_costs=json.loads(output.read_text()))
    curves = preset["lanes"]["adaptive_lookup"]["block_outcomes"]
    assert len(loaded) == 1 and preset["decode"]["draft_len"] == 15
    assert set(curves) == {1, 5, 9, 16}
    assert all(set(curve) == set(range(rows)) and min(curve.values()) > 0 for rows, curve in curves.items())
    assert "Measured 31 block outcomes" in capsys.readouterr().out


def test_selected_block_lengths_command_requires_outcomes(inputs, capsys):
    args, output, loaded = inputs
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--block-draft-lengths", "2", "4"])
    assert error.value.code == 2 and not loaded and not output.exists()
    assert "requires --block-outcomes" in capsys.readouterr().err


@pytest.mark.parametrize("options,expected", [
    ([], Counter([*range(1, 10), *range(3, 17)])),
    (["--tree-parents", "-1", "0", "0", "--tree-outcomes", "--block-outcomes",
      "--block-draft-lengths", "2"], Counter({1: 1, 3: 3, 4: 4})),
])
def test_cpu_graph_calibration_replays_every_shape(inputs, monkeypatch, capsys, options, expected):
    args, output, loaded = inputs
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
    assert cli.main([*args, "--execution", "cpu_graph", "--repeats", "1", *options]) == 0
    assert "Prepared cpu_graph in " in capsys.readouterr().out
    assert len(loaded) == len(targets) == 1 and targets[0]._graph is None
    count = expected.total()
    assert Counter(widths[-2 * count:-count]) == Counter(widths[-count:]) == expected
    preset = supra_config(args[2], policy="adaptive_lookup", lookup_costs=json.loads(output.read_text()))
    assert loaded[0] == {**preset["target"], "execution": "cpu_graph"}


def test_cpu_graph_calibration_requires_room_for_packed_rows():
    from benchmarks.lookup_calibration import measure_tree_costs

    base = build_tiny_target()
    base.model.config.max_position_embeddings = 7
    parents = [-1, -1, 1, 0]
    with closing(CpuGraphTarget(base)) as target:
        with pytest.raises(ValueError, match="5 free context positions"):
            measure_tree_costs(target, [3, 4, 5], parents, repeats=1)
        assert measure_tree_costs(target, [3, 4], parents, repeats=1)["tree_costs"][5] > 0


def test_cpu_graph_calibration_rejects_cuda_before_loading(inputs, capsys):
    args, output, loaded = inputs
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--execution", "cpu_graph", "--device", "cuda"])
    assert error.value.code == 2 and not loaded and not output.exists()
    assert "device=cpu" in capsys.readouterr().err


def test_cpu_graph_calibration_closes_on_failure(inputs, monkeypatch, capsys):
    args, output, _ = inputs
    seen = []

    def fail(target, *args, **kwargs):
        seen.append(target)
        raise ValueError("bad shape")

    monkeypatch.setattr("benchmarks.lookup_calibration.verify_tree_greedy", fail)
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--execution", "cpu_graph"])
    assert error.value.code == 2 and "bad shape" in capsys.readouterr().err
    assert len(seen) == 1 and seen[0]._graph is None and not output.exists()
