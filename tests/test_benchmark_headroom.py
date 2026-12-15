from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch

from benchmarks import headroom, run_bench
from benchmarks.headroom import PrecomputedDrafter, draft_budget, measure_headroom
from dart.drafters.adaptive_lookup import AdaptiveLookupDrafter
from dart.models.target import TargetModel
from dart.runtime.engine import DartEngine
from dart.runtime.types import DecodeConfig
from tests.conftest import build_tiny_target
from tests.test_sampling_devices import DEVICES


def test_precomputed_drafter_checks_prefix_and_owns_its_tokens():
    prompt, continuation = [7, 8], [9, 10, 11]
    drafter = PrecomputedDrafter(prompt, continuation)
    continuation[1] = 99
    assert drafter.propose([7, 8, 9], 1) == [10]
    assert drafter.propose([7, 8, 9, 10, 11], 8) == []
    with pytest.raises(ValueError, match="committed prefix"):
        drafter.propose([7, 8, 6], 4)


@pytest.mark.parametrize("output, unrestricted, copy_only", [
    ([], 0, 0),
    ([2], 0, 0),
    ([2, 2, 1, 2], 1, 1),
    ([2, 3, 4, 5], 1, 3),
    ([2, 1, 3, 4, 4, 1, 2], 2, 3),
    ([1, 1, 1, 1, 2, 2, 3, 3], 3, 4),
])
def test_round_bounds_after_prefill(output, unrestricted, copy_only):
    assert headroom._round_bounds([1], output, 2) == {
        "unrestricted": unrestricted, "copy_only": copy_only,
    }


@pytest.mark.parametrize("price, minimum", [(8, 8), (10, 10), (12, 10)])
def test_lookup_headroom_separates_rounds_and_cost(price, minimum):
    drafter = AdaptiveLookupDrafter({1: 5}, {5: price})
    config = DecodeConfig(max_new_tokens=3, draft_len=1)
    result = headroom.lookup_headroom(drafter, [1, 2, 3], [4, 1, 9], config)
    assert result["policy"] == {"cost": 10, "rounds": 2, "draft_tokens_proposed": 0}
    assert result["linear"] == {"min_cost": 10, "min_rounds": 2}
    assert result["with_trees"] == {"min_cost": minimum, "min_rounds": 1}


def test_lookup_headroom_prices_the_whole_path_at_actual_depth():
    drafter = AdaptiveLookupDrafter({1: 5, 2: 4}, block_outcomes={3: {0: 20, 1: 15, 2: 8}})
    config = DecodeConfig(max_new_tokens=4, draft_len=2)
    result = headroom.lookup_headroom(drafter, [1, 2, 3], [1, 2, 3, 4], config)
    assert result["policy"] == {"cost": 9, "rounds": 2, "draft_tokens_proposed": 1}
    assert result["linear"] == result["with_trees"] == {"min_cost": 8, "min_rounds": 1}


def test_lookup_headroom_prices_shared_paths_and_keeps_request_history():
    layout = {"parents": [-1, 0, 0], "outcomes": {0: 6, 1: 3, 2: 1}}
    drafter = AdaptiveLookupDrafter({1: 5}, {4: 0.1}, tree_layouts=[layout])
    prompt = [2, 6, 11, 12, 13, 2, 6, 10, 14, 15]
    config = DecodeConfig(max_new_tokens=8, draft_len=4, max_tree_nodes=3)
    drafter.after_prefill()
    try:
        drafter.propose_tree([7, 8], 1)
        history = drafter._request.history
        result = headroom.lookup_headroom(drafter, prompt, [2, 6, 11, 0], config, eos_token_ids={0})
        assert result["with_trees"] == {"min_cost": 1, "min_rounds": 1}
        assert result["linear"] == {"min_cost": 15, "min_rounds": 3}
        assert drafter._request.history is history and history.tokens == [7, 8]
    finally:
        drafter.finish_request()


@pytest.mark.parametrize("restriction", ["nodes", "depth", "lane", "history", "eos"])
def test_lookup_headroom_honors_runtime_limits(restriction):
    drafter = AdaptiveLookupDrafter({1: 5}, {5: 1}, max_history=3 if restriction == "history" else 1024)
    config = DecodeConfig(max_new_tokens=3, draft_len=0 if restriction == "depth" else 1,
                          max_tree_nodes=3 if restriction == "nodes" else 4,
                          allowed_lanes=[] if restriction == "lane" else None)
    eos = {1} if restriction == "eos" else set()
    output = [4, 1] if eos else [4, 1, 9]
    result = headroom.lookup_headroom(drafter, [1, 2, 3], output, config, eos_token_ids=eos)
    calls = len(output) - 1
    assert result["policy"] == {"cost": 5 * calls, "rounds": calls, "draft_tokens_proposed": 0}
    assert result["linear"] == result["with_trees"] == {"min_cost": 5 * calls, "min_rounds": calls}


@pytest.mark.parametrize("tokens", [[], [0]])
def test_lookup_headroom_excludes_prefill(tokens):
    config = DecodeConfig(max_new_tokens=6 if tokens else 0)
    result = headroom.lookup_headroom(AdaptiveLookupDrafter({1: 1}), [1], tokens, config, eos_token_ids={0})
    assert result["policy"] == {"cost": 0, "rounds": 0, "draft_tokens_proposed": 0}
    assert result["linear"] == result["with_trees"] == {"min_cost": 0, "min_rounds": 0}


def test_lookup_headroom_keeps_rounds_when_the_total_overflows():
    drafter = AdaptiveLookupDrafter({1: sys.float_info.max})
    result = headroom.lookup_headroom(drafter, [1], [2, 3, 4], DecodeConfig(max_new_tokens=3))
    assert result["policy"]["cost"] is None
    assert result["with_trees"] == {"min_cost": None, "min_rounds": 2}
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("tokens", [[5], [5, 0, 6], [5, 6, 7, 8]])
def test_lookup_headroom_requires_a_complete_reference(tokens):
    with pytest.raises(ValueError, match="reference"):
        headroom.lookup_headroom(AdaptiveLookupDrafter({1: 1}), [1], tokens, DecodeConfig(max_new_tokens=3),
                                 eos_token_ids={0})


@pytest.mark.parametrize("perfect_ms", [4, 12])
def test_draft_budget_uses_fastest_baseline_and_preserves_negative_room(perfect_ms):
    samples = [
        {"method": name, "repeat": repeat, "latency_ms": latency * noise}
        for repeat, noise in enumerate([1, 1.1, 0.9])
        for name, latency in {"hf_greedy": 15, "target_only": 12, "target_greedy": 10, "perfect_draft": perfect_ms}.items()
    ]
    result = draft_budget(samples, [2, 2])
    assert result["fastest_baseline"] == "target_greedy"
    assert result["extra_draft_ms_per_request"] == pytest.approx(10 - perfect_ms)
    assert result["extra_draft_ms_per_round"] == pytest.approx((10 - perfect_ms) / 2)
    assert result["ci95_perfect_speedup"] == pytest.approx([10 / perfect_ms] * 2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("early_eos", [False, True])
def test_headroom_replays_full_matches_including_eos(device, early_eos, monkeypatch):
    target = TargetModel(build_tiny_target().model, device=device)
    prompts = [[7, 8, 9], [9, 8, 7]]
    if early_eos:
        target.eos_token_ids = frozenset(target.greedy_generate(p, 1)[0] for p in prompts)
    softmax = torch.softmax
    entropy_rows = 0

    def count_softmax(scores, *args, **kwargs):
        nonlocal entropy_rows
        if scores.shape == (target.model.config.vocab_size,):
            entropy_rows += 1
        return softmax(scores, *args, **kwargs)

    monkeypatch.setattr(torch, "softmax", count_softmax)
    cfg = DecodeConfig(max_new_tokens=8, draft_len=4)
    with DartEngine(target) as engine:
        report = measure_headroom({
            "hf_greedy": run_bench.build_hf_method(target, 8),
            "target_greedy": run_bench.build_target_method(target, 8),
            "target_only": lambda p: engine.generate(p, cfg),
        }, prompts, target, cfg, warmup=1, repeats=2)
    assert entropy_rows == 0
    assert "not deployable" in report["scope"]
    assert len(report["timing"]["samples"]) == 16
    for index in range(2):
        assert len({r["output_hash"] for r in report["timing"]["samples"] if r["prompt_index"] == index}) == 1
    if early_eos:
        assert report["budget"]["mean_proposal_rounds"] == 0
        assert report["budget"]["extra_draft_ms_per_round"] is None
        assert all(row["round_lower_bounds"] == {"unrestricted": 0, "copy_only": 0}
                   for row in report["per_prompt"])
    else:
        assert report["budget"]["mean_proposal_rounds"] > 0


@pytest.mark.parametrize("both", [False, True], ids=["default", "copy_headroom"])
def test_headroom_preflight_reuses_each_reference_and_perfect_run(monkeypatch, both):
    target = build_tiny_target()
    target.eos_token_ids = frozenset()
    prompts = [[7, 8, 9], [7, 8, 9]]
    config = DecodeConfig(max_new_tokens=8, draft_len=4)
    continuation = target.greedy_generate(prompts[0], 8)
    calls = {"reference": 0, "perfect_draft": 0, "perfect_copy": 0}
    generate = DartEngine.generate

    def reference(prompt):
        calls["reference"] += 1
        return continuation

    def observe(engine, *args, **kwargs):
        calls[engine.drafter.name] += 1
        return generate(engine, *args, **kwargs)

    monkeypatch.setattr(DartEngine, "generate", observe)
    methods = dict.fromkeys(headroom.BASELINES, lambda _: continuation)
    methods["hf_greedy"] = reference
    report = measure_headroom(methods, prompts, target, config, warmup=1, repeats=2, include_copy_only=both)
    assert calls == {"reference": 10, "perfect_draft": 8, "perfect_copy": 8 if both else 0}
    assert len(report["timing"]["samples"]) == (20 if both else 16)
    assert [row["mean_proposal_rounds"] for row in report["per_prompt"]] == [2, 2]
    expected = headroom._round_bounds(prompts[0], continuation, config.draft_len)
    assert [row["round_lower_bounds"] for row in report["per_prompt"]] == [expected, expected]
    if both:
        assert report["budget"]["copy_only"]["mean_verification_rounds"] == expected["copy_only"]


@pytest.mark.parametrize("fault", ["rejected", "missing"])
@pytest.mark.parametrize("call", [2, 4])
def test_headroom_preflight_checks_later_proposals(monkeypatch, fault, call):
    target = build_tiny_target()
    target.eos_token_ids = frozenset()
    prompt = [5, 7, 9]
    continuation = target.greedy_generate(prompt, 8)
    methods = dict.fromkeys(headroom.BASELINES, lambda _: continuation)
    generate = DartEngine.generate
    calls = 0

    def change_round(engine, *args, **kwargs):
        nonlocal calls
        output = generate(engine, *args, **kwargs)
        calls += 1
        if calls == call:
            row = output.rounds[0]
            row.n_draft_accepted = 0
            if fault == "missing":
                row.n_draft_proposed = 0
        return output

    monkeypatch.setattr(DartEngine, "generate", change_round)
    with pytest.raises(ValueError, match="perfect-draft"):
        measure_headroom(methods, [prompt], target, DecodeConfig(max_new_tokens=8, draft_len=4), warmup=1, repeats=2)
    assert calls == call


def test_copy_headroom_stops_before_each_new_token():
    drafter = headroom.CopyOnlyDrafter([3, 4], [5, 4, 5, 6, 7, 6, 3])
    assert drafter.propose([3, 4, 5], 8) == [4, 5]
    assert drafter.propose([3, 4, 5, 4, 5], 8) == []
    assert drafter.propose([3, 4, 5, 4, 5, 6], 8) == []
    assert drafter.propose([3, 4, 5, 4, 5, 6, 7], 1) == [6]
    assert drafter.propose(drafter.sequence, 8) == []
    assert drafter.propose([3, 4, 5], 8) == [4, 5]
    with pytest.raises(ValueError, match="committed prefix"):
        drafter.propose(drafter.sequence + [5], 1)


def test_copy_headroom_budgets_exclude_both_perfect_methods():
    times = {"hf_greedy": 9, "target_greedy": 8, "target_only": 7, "ngram": 6,
             "perfect_draft": 2, "perfect_copy": 3}
    samples = [{"method": name, "repeat": i, "latency_ms": ms}
               for i in range(2) for name, ms in times.items()]
    budget = draft_budget(samples, [2], copy_rounds=[0])
    assert budget["fastest_baseline"] == budget["copy_only"]["fastest_baseline"] == "ngram"
    assert budget["ci95_perfect_speedup"] == [3, 3]
    assert budget["copy_only"]["ci95_perfect_speedup"] == [2, 2]
    assert budget["copy_only"]["extra_draft_ms_per_round"] is None
    with pytest.raises(ValueError, match="paired"):
        draft_budget([row for row in samples if row["method"] != "perfect_copy"], [2], copy_rounds=[0])


@pytest.mark.parametrize("early_eos", [False, True])
def test_copy_headroom_counts_verification_without_proposals(monkeypatch, early_eos):
    target = build_tiny_target()
    monkeypatch.setattr(target, "max_block_tokens", 1, raising=False)
    prompt = [7, 8, 9]
    target.eos_token_ids = frozenset()
    continuation = target.greedy_generate(prompt, 8)
    if early_eos:
        target.eos_token_ids = frozenset(continuation[:1])
        continuation = continuation[:1]
    config = DecodeConfig(max_new_tokens=8, draft_len=4, allowed_lanes=[])
    methods = dict.fromkeys(headroom.BASELINES, lambda _: continuation)
    report = measure_headroom(methods, [prompt], target, config, warmup=1, repeats=2, include_copy_only=True)
    assert config.allowed_lanes == []
    for row in (report["budget"], report["budget"]["copy_only"]):
        assert row["mean_proposal_rounds"] == 0
        assert row["mean_verification_rounds"] == len(continuation) - 1


@pytest.mark.parametrize("call", [1, 3])
def test_copy_headroom_rejects_wrong_width(monkeypatch, call):
    target = build_tiny_target()
    target.eos_token_ids = frozenset()
    prompt = [7, 8, 9]
    continuation = target.greedy_generate(prompt, 8)
    methods = dict.fromkeys(headroom.BASELINES, lambda _: continuation)
    generate = DartEngine.generate
    calls = 0

    def change_round(engine, *args, **kwargs):
        nonlocal calls
        output = generate(engine, *args, **kwargs)
        if engine.drafter.name == "perfect_copy":
            calls += 1
            if calls >= call:
                output.rounds[0].n_draft_proposed += 1
                output.rounds[0].n_draft_accepted += 1
        return output

    monkeypatch.setattr(DartEngine, "generate", change_round)
    with pytest.raises(ValueError, match="perfect_copy.*width"):
        measure_headroom(methods, [prompt], target, DecodeConfig(max_new_tokens=8),
                         warmup=1, repeats=2, include_copy_only=True)
    assert calls == call


def test_copy_headroom_rejects_reserved_name_before_generation():
    methods = dict.fromkeys([*headroom.BASELINES, "perfect_copy"], lambda _: pytest.fail("unexpected call"))
    with pytest.raises(ValueError, match="perfect_copy"):
        measure_headroom(methods, [[1]], None, DecodeConfig(), include_copy_only=True)


@pytest.mark.parametrize("both", [False, True], ids=["default", "copy_headroom"])
def test_paired_control_command_times_each_lane_once(monkeypatch, tmp_path, both):
    batches = []
    measure = run_bench.measure_methods

    def counted(methods, *args, **kwargs):
        batches.append(set(methods))
        return measure(methods, *args, **kwargs)

    monkeypatch.setattr(run_bench, "measure_methods", counted)
    monkeypatch.setattr(headroom, "measure_methods", counted)
    monkeypatch.setattr(sys, "argv", [
        "run_bench", "--prompts", "1", "--max-new", "8", "--warmup", "1",
        "--repeats", "2", "--headroom", *(["both"] if both else []), "--out", str(tmp_path), "--tag", "room",
    ])
    run_bench.main()
    report = json.loads((tmp_path / "room.json").read_text())
    controls = {"hf_greedy", "target_greedy", "target_only", "ngram"}
    combined = report["headroom"]["timing"]
    diagnostics = {"perfect_draft", "perfect_copy"} if both else {"perfect_draft"}
    assert batches == [controls | diagnostics]
    assert set(report["timing"]["summary"]) == controls
    assert report["timing"]["samples"] == [row for row in combined["samples"] if row["method"] in controls]
    assert len(combined["samples"]) == 2 * (len(controls) + len(diagnostics))
    fastest = min(controls, key=lambda name: combined["summary"][name]["mean_ms"])
    assert report["headroom"]["budget"]["fastest_baseline"] == fastest
    assert report["headroom"]["per_prompt"][0]["fastest_baseline"] == fastest
    for row in (report["headroom"]["budget"], report["headroom"]["per_prompt"][0]):
        assert ("copy_only" in row) == both
        if both:
            assert row["copy_only"]["fastest_baseline"] == fastest
    assert "perfect_copy" not in report["lanes"]
    bounds = report["headroom"]["per_prompt"][0]["round_lower_bounds"]
    assert 0 <= bounds["unrestricted"] <= bounds["copy_only"] <= 7
    assert "perfect_draft" not in report["timing"]["summary"]
    assert "perfect_draft" not in report["lanes"]
    assert "perfect_draft" in report["headroom"]["timing"]["summary"]


def test_paired_control_budget_includes_crossing_draft_lanes():
    latencies = {"hf_greedy": [16, 16], "target_only": [15, 15], "target_greedy": [12, 12],
                 "copy": [3, 13], "other": [13, 5], "perfect_draft": [8, 10]}
    samples = [{"method": name, "repeat": i, "latency_ms": value}
               for name, values in latencies.items() for i, value in enumerate(values)]
    budget = draft_budget(samples, [2], seed=3)
    assert budget["fastest_baseline"] == "copy"
    assert budget["extra_draft_ms_per_round"] == pytest.approx(-0.5)
    draws = np.random.default_rng(3).integers(0, 2, size=(2000, 2))
    room = []
    for a, b in draws:
        best = min((v[a] + v[b]) / 2 for name, v in latencies.items() if name != "perfect_draft")
        ideal = latencies["perfect_draft"]
        room.append(best - (ideal[a] + ideal[b]) / 2)
    assert budget["ci95_extra_draft_ms_per_request"] == pytest.approx(np.quantile(room, [0.025, 0.975]))


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_prompt"])
def test_paired_control_budget_requires_matching_samples(change):
    samples = [{"method": name, "repeat": repeat, "prompt_index": prompt, "latency_ms": 3.0}
               for name in [*headroom.BASELINES, "perfect_draft", "copy"]
               for repeat in range(2) for prompt in range(2)]
    if change == "missing":
        samples.pop()
    elif change == "duplicate":
        samples.append(samples[-1])
    else:
        samples[-1]["prompt_index"] = 0
    with pytest.raises(ValueError, match="paired"):
        draft_budget(samples, [1, 1])


def test_paired_control_rejects_reserved_name_before_generation():
    methods = dict.fromkeys([*headroom.BASELINES, "perfect_draft"], lambda _: pytest.fail("unexpected call"))
    with pytest.raises(ValueError, match="perfect_draft"):
        measure_headroom(methods, [[1]], None, DecodeConfig(draft_len=2))


@pytest.mark.parametrize("allowed", [[], ["ngram"]])
def test_headroom_restricted_lanes_only_apply_to_controls(allowed):
    target = build_tiny_target()
    target.eos_token_ids = frozenset()
    prompt = [7, 8, 9]
    config = DecodeConfig(max_new_tokens=8, draft_len=4, allowed_lanes=allowed.copy())
    continuation = target.greedy_generate(prompt, 8)
    with DartEngine(target, PrecomputedDrafter(prompt, continuation)) as control:
        def restricted(tokens):
            result = control.generate(tokens, config)
            assert all(r.n_draft_proposed == 0 for r in result.rounds)
            return result

        report = measure_headroom({
            "hf_greedy": run_bench.build_hf_method(target, 8),
            "target_greedy": run_bench.build_target_method(target, 8),
            "target_only": restricted,
        }, [prompt], target, config, warmup=1, repeats=2)

    assert config.allowed_lanes == allowed
    assert report["budget"]["mean_proposal_rounds"] == 2
    assert report["per_prompt"][0]["extra_draft_ms_per_round"] is not None


def test_headroom_restricted_lanes_validate_before_precomputing():
    config = DecodeConfig(draft_len=2)
    config.allowed_lanes = "ngram"
    methods = dict.fromkeys(headroom.BASELINES, lambda _: pytest.fail("unexpected generation"))
    with pytest.raises(ValueError, match="allowed_lanes"):
        measure_headroom(methods, [[1]], None, config)
