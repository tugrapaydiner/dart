from __future__ import annotations

import json
from contextlib import closing
from functools import wraps

import pytest
import torch

from benchmarks import profiling, run_bench
from dart import cli
from dart.drafters.ngram import NGramDrafter
from dart.models.cpu_graph import CpuGraphTarget
from dart.models.replay import CapacityBuckets, CudaGraphTarget
from dart.runtime import engine as runtime
from dart.runtime.engine import DartEngine
from dart.runtime.types import DecodeConfig
from dart.verification.tree_verify import DraftTree
from tests.conftest import build_tiny_target
from tests.test_cli_policy import policy_model as policy_model
from tests.test_corpus_eval import records
from tests.test_round_actions import ScriptedScheduler


def target_and_prompt():
    target = build_tiny_target()
    with torch.no_grad():
        target.model.lm_head.weight.zero_()
    return target, [5, 6, 7, 0, 3, 5, 6, 7, 0, 4, 5, 6, 7]


def test_proposal_hash_distinguishes_rejected_tokens_and_edges(monkeypatch):
    target, prompt = target_and_prompt()
    drafter = NGramDrafter()
    config = DecodeConfig(max_new_tokens=4, draft_len=2)
    methods = {"hf_greedy": run_bench.build_hf_method(target, 4)}
    with DartEngine(target, drafter, verifier="tree") as engine:
        def method(token, parent):
            def generate(ids):
                tree = DraftTree([1, 3, token], [-1, -1, parent])
                monkeypatch.setattr(drafter, "propose_tree", lambda history, count: tree)
                return engine.generate(ids, config)
            return generate

        methods.update(first=method(4, 0), same=method(4, 0), token=method(5, 0), edge=method(4, 1))
        engines = dict.fromkeys(("first", "same", "token", "edge"), engine)
        report = profiling.profile_methods(methods, [prompt], target, engines, repeats=2)
    rows = report["samples"]
    assert len({row["output_hash"] for row in rows}) == 1
    assert {row["verify_input_positions"] for row in rows if row["method"] in engines} == {8}
    hashes = {row["method"]: row["proposal_hash"] for row in rows}
    assert all(row["proposal_hash"] == hashes[row["method"]] for row in rows)
    assert hashes["hf_greedy"] is None and hashes["first"] == hashes["same"]
    assert len({hashes["first"], hashes["token"], hashes["edge"]}) == 3
    assert all(len(bytes.fromhex(hashes[name])) == 32 for name in engines)


def test_proposal_hash_keeps_round_boundaries_and_verifier(monkeypatch):
    target, prompt = target_and_prompt()

    def profile(verifier, rounds, budget=5):
        drafter = NGramDrafter()
        monkeypatch.setattr(drafter, "propose", lambda ids, count: rounds[len(ids) - len(prompt) - 1])
        with DartEngine(target, drafter, verifier=verifier) as engine:
            methods = {"dart": lambda ids: engine.generate(ids, DecodeConfig(max_new_tokens=budget, draft_len=2))}
            report = profiling.profile_methods(methods, [prompt], target, {"dart": engine}, reference="dart", repeats=1)
        return report["samples"][0]["proposal_hash"]

    rounds = [[1, 3], [4], []]
    first = profile("block", rounds)
    assert first != profile("block", [[1], [3, 4], []])
    assert first != profile("reference", rounds)
    assert profile("block", [], budget=2) is not None  # A greedy round still submits an empty draft.
    assert profile("block", [], budget=1) is None


def test_proposal_hash_snapshots_inputs_without_reading_device_tokens():
    tree = DraftTree([1, 2], [-1, 0])
    saved = profiling._proposal("tree", tree)
    tree.tokens[1] = 3
    tree.parent[1] = -1
    assert saved == ("tree", (1, 2), (-1, 0))
    unavailable = profiling._proposal("block", [torch.empty((), dtype=torch.long, device="meta")])
    assert profiling._proposal_hash([saved, unavailable]) is None


@pytest.mark.parametrize("verifier,widths", [("block", [4, 2]), ("reference", [1] * 6), ("tree", [5, 3])])
def test_verifier_work_matches_model_inputs(monkeypatch, verifier, widths):
    target, prompt = target_and_prompt()
    drafter = NGramDrafter()
    monkeypatch.setattr(drafter, "propose", lambda history, count: [0] * count)
    monkeypatch.setattr(drafter, "propose_tree", lambda history, count: DraftTree.from_branches(
        [[0] * count, [1], [2, 8][:count]]))
    target.eos_token_ids = frozenset({2})
    config = DecodeConfig(max_new_tokens=7, draft_len=3)
    observed = []

    def record(module, args, kwargs):
        observed.append(kwargs["input_ids"].numel())

    with DartEngine(target, drafter, verifier=verifier) as engine:
        with target.model.register_forward_pre_hook(record, with_kwargs=True):
            assert engine.generate(prompt, config).token_ids == [0] * 7
        assert observed == [len(prompt), *widths]
        draft = engine._round_drafts

        def draft_with_forward(*args, **kwargs):
            target.prefill([7, 8])
            return draft(*args, **kwargs)

        monkeypatch.setattr(engine, "_round_drafts", draft_with_forward)
        report = profiling.profile_methods({"hf_greedy": run_bench.build_hf_method(target, 7),
                                            "dart": lambda ids: engine.generate(ids, config)},
                                           [prompt], target, {"dart": engine}, repeats=2)
    for name, expected in (("dart", (len(widths), sum(widths))), ("hf_greedy", (None, None))):
        rows = [row for row in report["samples"] if row["method"] == name]
        for row in [*rows, report["summary"][name]]:
            assert (row["verify_target_calls"], row["verify_input_positions"]) == expected
            assert row["verify_cpu_graph_calls"] is None and row["verify_cpu_graph_positions"] is None
        assert all(row["verify_cpu_fallbacks"] is None for row in rows)
    assert "_run_model" not in vars(target)


@pytest.mark.parametrize("verifier,budget", [("tree", 7), ("block", 7), ("tree", 1)])
def test_cpu_graph_profile_counts_only_verified_rows(monkeypatch, verifier, budget):
    base, prompt = target_and_prompt()
    drafter = NGramDrafter()
    monkeypatch.setattr(drafter, "propose_tree", lambda history, count: DraftTree.from_branches([[0] * count, [1]]))
    config = DecodeConfig(max_new_tokens=budget, draft_len=3)
    with closing(CpuGraphTarget(base)) as target, DartEngine(target, drafter, verifier=verifier) as engine:
        widths, graph = [], target._graph

        def observe(x, *args):
            widths.append(x.size(1))
            return graph(x, *args)

        monkeypatch.setattr(target, "_graph", observe)

        def generate(ids):
            widths.clear()  # Exclude the direct greedy control.
            return engine.generate(ids, config)

        assert generate(prompt).token_ids == [0] * budget
        expected = widths.copy()
        assert bool(expected) == (budget > 1)
        if verifier == "tree" and expected:
            assert expected[0] == 5
        methods = {"hf_greedy": run_bench.build_hf_method(target, budget),
                   "direct": run_bench.build_target_method(target, budget), "dart": generate}
        report = profiling.profile_methods(methods, [prompt], target, {"dart": engine}, repeats=1)
        assert widths == expected
        for row in report["samples"]:
            assert row["prefill_ms"] > 0
            work = (len(expected), sum(expected)) if row["method"] == "dart" else (None, None)
            assert (row["verify_target_calls"], row["verify_input_positions"]) == work
            assert (row["verify_cpu_graph_calls"], row["verify_cpu_graph_positions"]) == work
            assert row["verify_cpu_fallbacks"] == ({} if row["method"] == "dart" else None)
        assert "_run_model" not in vars(target)
        assert not target.model._forward_hooks and not target.model._forward_pre_hooks


def test_profile_reports_cpu_fallbacks(monkeypatch):
    base, prompt = target_and_prompt()
    base.model.config.max_position_embeddings = len(prompt) + 3
    drafter = NGramDrafter()
    tree = DraftTree.from_branches([[7], [8], [9]])
    monkeypatch.setattr(drafter, "propose_tree", lambda history, count: tree)
    config = DecodeConfig(max_new_tokens=3, draft_len=1)
    with closing(CpuGraphTarget(base)) as target, DartEngine(target, drafter, verifier="tree") as engine:
        widths, graph = [], target._graph

        def observe(x, *args):
            widths.append(x.size(1))
            return graph(x, *args)

        monkeypatch.setattr(target, "_graph", observe)
        methods = {"hf_greedy": run_bench.build_hf_method(target, 3), "tree": lambda ids: engine.generate(ids, config)}
        report = profiling.profile_methods(methods, [prompt, prompt[:-1]], target, {"tree": engine}, repeats=2)
        assert widths == [1, 4, 1] * 2  # Only the shorter prompt fits the packed tree.
        rows = [row for row in report["samples"] if row["method"] == "tree"]
        assert len(rows) == 4
        for row in rows:
            fits = row["prompt_index"] == 1
            assert (row["verify_target_calls"], row["verify_input_positions"]) == (2, 5)
            work = (row["verify_cpu_graph_calls"], row["verify_cpu_graph_positions"])
            assert work == ((2, 5) if fits else (1, 1))
            assert row["verify_cpu_fallbacks"] == ({} if fits else {"context": 1})
        summary = report["summary"]["tree"]
        assert (summary["verify_cpu_graph_calls"], summary["verify_cpu_graph_positions"]) == (1.5, 3)
        assert "_replay_fallback" not in vars(target)


def test_cpu_graph_profiler_preserves_user_hooks():
    base, prompt = target_and_prompt()
    with closing(CpuGraphTarget(base)) as target, DartEngine(target) as engine:
        methods = {"hf_greedy": run_bench.build_hf_method(target, 2),
                   "dart": lambda ids: engine.generate(ids, DecodeConfig(max_new_tokens=2))}
        with target.model.register_forward_hook(lambda *args: None) as hook:
            with pytest.raises(ValueError, match="forward hooks"):
                profiling.profile_methods(methods, [prompt], target, {"dart": engine}, repeats=1)
            assert list(target.model._forward_hooks) == [hook.id]
            assert not target.model._forward_pre_hooks and "_run_model" not in vars(target)
            assert "_replay_fallback" not in vars(target)
        assert methods["dart"](prompt).token_ids == [0, 0]


def test_verifier_work_counts_selected_replay_bucket(monkeypatch):
    pytest.importorskip("transformers", minversion="5.16.1")
    target, _ = target_and_prompt()
    prompts = [[0] * 3, [0] * 17]
    drafter = NGramDrafter()
    monkeypatch.setattr(drafter, "propose", lambda history, count: [0] * count)
    with closing(CapacityBuckets(target, (16, 32), max_block_tokens=3, capture_predictions=True,
                                 replay=False)) as prepared:
        with DartEngine(prepared, drafter) as engine:
            methods = {"fixed": lambda ids: engine.generate(ids, DecodeConfig(max_new_tokens=6, draft_len=2)),
                       "one": lambda ids: engine.generate(ids, DecodeConfig(max_new_tokens=1))}
            for name, expected in (("fixed", (2, 5)), ("one", (0, 0))):
                report = profiling.profile_methods({name: methods[name]}, prompts, prepared, {name: engine},
                                                   reference=name, repeats=1)
                for row in report["samples"]:
                    assert (row["verify_target_calls"], row["verify_input_positions"]) == expected
        assert all("_forward" not in vars(bucket) for bucket in prepared.buckets)


@pytest.mark.parametrize("capture,entropy", [(True, False), (True, True), (False, False), (False, True)])
def test_profiling_preserves_replay_writes(monkeypatch, capture, entropy):
    pytest.importorskip("transformers", minversion="5.16.1")
    base, prompt = target_and_prompt()
    drafter = NGramDrafter()
    drafter.requires_entropy = entropy
    monkeypatch.setattr(drafter, "propose", lambda history, count: [1] * count)
    writes = []
    with closing(CudaGraphTarget(base, capacity=32, max_block_tokens=3, replay=False,
                                 capture_predictions=capture, replay_block_sizes=(1, 3))) as target:
        workspace = target._workspace.storage.untyped_storage().data_ptr()
        copy = torch.Tensor.copy_

        def observe(dest, source, *args, **kwargs):
            if source.ndim == 6 and source.untyped_storage().data_ptr() == workspace:
                writes[-1].append(source.size(-2))
            return copy(dest, source, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "copy_", observe)
        with DartEngine(target, drafter) as engine:
            def generate(ids):
                writes.append([])
                return engine.generate(ids, DecodeConfig(max_new_tokens=6, draft_len=2))

            report = profiling.profile_methods({"block": generate}, [prompt], target, {"block": engine},
                                               reference="block", repeats=1)
        assert writes == [[1] * 5, [1] * 5]  # Reference and profiled request.
        row, = report["samples"]
        assert (row["verify_target_calls"], row["verify_input_positions"]) == (5, 12)


@pytest.mark.parametrize("default", ["block", "tree", "reference"])
def test_every_rounds_drafting_and_verification_time_is_counted(monkeypatch, default):
    target, prompt = target_and_prompt()
    drafter = NGramDrafter()
    clock, draft_costs, verify_costs, entropy = [0.0], [], [], []
    monkeypatch.setattr(profiling.time, "perf_counter", lambda: clock[0])

    def charge(call, cost, costs, verifier=None):
        @wraps(call)
        def measured(*args, **kwargs):
            output = call(*args, **kwargs)
            clock[0] += cost
            costs.append(cost)
            if verifier in ("block", "tree"):
                entropy.append(kwargs.get("compute_entropy"))
            return output
        return measured

    monkeypatch.setattr(drafter, "propose", charge(drafter.propose, 0.03, draft_costs))
    monkeypatch.setattr(drafter, "propose_tree", charge(drafter.propose_tree, 0.07, draft_costs))
    for name, cost in (("block", 0.02), ("tree", 0.04), ("reference", 0.06)):
        monkeypatch.setitem(runtime._VERIFIERS, name, charge(runtime._VERIFIERS[name], cost, verify_costs, name))
    verifiers = dict(runtime._VERIFIERS)
    scheduler = ScriptedScheduler([(2, "block"), (2, "tree"), (2, "reference")], lane="ngram")
    outputs = []
    with DartEngine(target, lanes={"ngram": drafter}, scheduler=scheduler, verifier=default) as engine:
        verify = engine.verify

        def generate(ids):
            output = engine.generate(ids, DecodeConfig(max_new_tokens=12))
            outputs.append(output)
            return output

        report = profiling.profile_methods({"hf_greedy": run_bench.build_hf_method(target, 12), "dart": generate},
                                            [prompt], target, {"dart": engine}, repeats=1)
        assert engine.verify is verify and runtime._VERIFIERS == verifiers
        assert "_round_drafts" not in vars(engine) and "_resolve_verifier" not in vars(engine)
    row = report["summary"]["dart"]
    assert {round.verifier for round in outputs[0].rounds} == {"block", "tree", "reference"}
    assert 0.03 in draft_costs and 0.07 in draft_costs
    assert set(verify_costs) == {0.02, 0.04, 0.06}
    assert (row["draft_ms"], row["verify_ms"]) == pytest.approx((sum(draft_costs) * 1000, sum(verify_costs) * 1000))
    assert row["draft_ms"] + row["verify_ms"] == pytest.approx(row["decode_ms"])
    assert entropy and all(value is False for value in entropy)
    assert len({sample["output_hash"] for sample in report["samples"]}) == 1
    assert not target.model._forward_hooks and not target.model._forward_pre_hooks


@pytest.mark.parametrize("stage", ["draft", "verify"])
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_tree_profile_failure_restores_hooks_and_allows_reuse(monkeypatch, stage, error):
    target, prompt = target_and_prompt()
    drafter = NGramDrafter()
    with DartEngine(target, drafter, verifier="tree") as engine:
        verify = engine.verify
        methods = {"hf_greedy": run_bench.build_hf_method(target, 5),
                   "dart": lambda ids: engine.generate(ids, DecodeConfig(max_new_tokens=5))}

        def fail(*args, **kwargs):
            raise error("interrupted phase")

        with monkeypatch.context() as patch:
            if stage == "draft":
                patch.setattr(drafter, "propose_tree", fail)
            else:
                patch.setattr(engine, "verify", fail)
            with pytest.raises(error, match="interrupted phase"):
                profiling.profile_methods(methods, [prompt], target, {"dart": engine}, repeats=1)
        assert engine.verify is verify
        assert "_round_drafts" not in vars(engine) and "_resolve_verifier" not in vars(engine)
        assert not target.model._forward_hooks and not target.model._forward_pre_hooks
        assert methods["dart"](prompt).token_ids == methods["hf_greedy"](prompt).token_ids


@pytest.mark.parametrize("compare", [False, True])
def test_cli_profiles_adaptive_and_fixed_tree_methods(policy_model, monkeypatch, tmp_path, compare):
    directory, _, _ = policy_model
    monkeypatch.setattr("dart.data.pilot.build_pilot", lambda seed: records())
    output = tmp_path / "profiled.json"
    assert cli.main(["bench", "--model", str(directory), "--policy", "cost_table",
                     *(["--compare-policies"] if compare else []),
                     "--warmup", "1", "--repeats", "2", "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    partial = json.loads(output.with_suffix(".timing.json").read_text())
    assert report["profiling_requested"] and partial["profiling_requested"]
    count = 48 if compare else 20
    assert len(report["timing"]["samples"]) == len(report["profile"]["samples"]) == count
    for sample in report["profile"]["samples"]:
        expected = report["correctness"]["outputs"][sample["prompt_index"]]
        assert sample["output_hash"] == expected["output_hash"]
        if sample["method"] in {"dart", "target_only", *report["policy_controls"]}:
            assert sample["draft_ms"] >= 0 and sample["verify_ms"] > 0
            assert 0 < sample["verify_target_calls"] <= sample["verify_input_positions"]
            assert sample["proposal_hash"]
        else:
            assert sample["draft_ms"] is None and sample["verify_ms"] is None
            assert sample["verify_target_calls"] is None and sample["verify_input_positions"] is None
            assert sample["proposal_hash"] is None
    assert all("proposal_hash" not in sample for sample in report["timing"]["samples"])
    assert partial["timing"] == report["timing"] and "profile" not in partial
    assert "adaptive" in report["profile"]["policy_scope"]
