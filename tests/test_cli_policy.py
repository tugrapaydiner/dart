from __future__ import annotations

import json
from dataclasses import replace

import pytest

from dart import cli
from dart.models.target import TargetModel
from dart.presets import supra_config
from dart.runtime import factory
from dart.runtime.time_scheduler import CostTableScheduler, TimeScheduler
from tests.conftest import build_tiny_target
from tests.test_cli_check import Tokenizer
from tests.test_corpus_eval import records


@pytest.mark.parametrize("policy", ["fixed", "time", "cost_table"])
def test_preset_policy_is_explicit_and_does_not_change_the_default(tmp_path, policy):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    config = supra_config(tmp_path, policy=policy)
    if policy == "fixed":
        assert "scheduler" not in config
    else:
        assert config["scheduler"]["type"] == policy
    if policy == "cost_table":
        assert config["scheduler"]["draft_lengths"] == [2, 4, 8]
        assert config["scheduler"]["verifiers"] == ["block", "tree"]
        config["scheduler"]["draft_lengths"].append(16)
        assert supra_config(tmp_path, policy=policy)["scheduler"]["draft_lengths"] == [2, 4, 8]
    assert "scheduler" not in supra_config(tmp_path)
    assert config["target"]["local_files_only"] is True
    assert config["target"]["attn_implementation"] == "sdpa"


@pytest.mark.parametrize("policy", [None, False, "adaptive", []])
def test_invalid_policy_is_rejected_before_model_path_lookup(tmp_path, policy):
    with pytest.raises(ValueError, match="policy"):
        supra_config(tmp_path, policy=policy)


@pytest.fixture
def policy_model(tmp_path, monkeypatch):
    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "config.json").write_text("{}", encoding="utf-8")
    built, outputs = [], []
    original_build = factory.build_engine

    def load(spec):
        assert spec["local_files_only"] and not spec["trust_remote_code"]
        model = build_tiny_target().model
        model.config.eos_token_id = model.generation_config.eos_token_id = None
        model.set_attn_implementation(spec["attn_implementation"])
        return TargetModel(model, tokenizer=Tokenizer(), device="cpu", native_rms_norm=spec.get("native_rms_norm", False))

    def build(config):
        engine = original_build(config)
        generate = engine.generate

        def record(*args, **kwargs):
            output = generate(*args, **kwargs)
            outputs.append(output)
            return output

        monkeypatch.setattr(engine, "generate", record)
        built.append(engine)
        return engine

    monkeypatch.setattr(factory, "_build_target", load)
    monkeypatch.setattr(factory, "build_engine", build)
    rows = [replace(row, text=row.text * 4, max_new_tokens=24) for row in records()]
    monkeypatch.setattr("dart.data.pilot.build_pilot", lambda seed: rows)
    return directory, built, outputs


@pytest.mark.parametrize("command", ["check", "bench"])
def test_model_execution_runs_cpu_graph_on_packed_trees(policy_model, tmp_path, monkeypatch, command):
    from dart.models.cpu_graph import CpuGraphTarget

    directory, built, outputs = policy_model
    costs, out = tmp_path / "costs.json", tmp_path / "result.json"
    costs.write_text(json.dumps({"block_costs": {"1": 5}, "tree_costs": {"4": 1}}))
    prepare = CpuGraphTarget._prepare
    widths = []

    def observe(target):
        graph = prepare(target)

        def run(x, *args):
            widths.append(x.size(1))
            return graph(x, *args)

        return run

    monkeypatch.setattr(CpuGraphTarget, "_prepare", observe)
    flags = ["--reference-scores"] if command == "check" else ["--compare-policies", "--warmup", "1", "--repeats", "2"]
    assert cli.main([command, "--model", str(directory), "--execution", "cpu_graph", "--lookup-costs", str(costs),
                     "--out", str(out), *flags]) == 0
    report = json.loads(out.read_text())
    engine, = built
    assert engine.target._graph is None and engine._closed
    assert report["preset"]["target"]["execution"] == "cpu_graph"
    assert report["cpu_graph"]["setup_ms"] == engine.target.setup_ms > 0
    assert 4 in widths and max(widths) <= 16
    assert all(len(output.token_ids) == 24 for output in outputs)
    if command == "check":
        assert report["summary"]["reference_scores"]["prompts"] == len(outputs) == 2
    else:
        partial = json.loads(out.with_suffix(".timing.json").read_text())
        assert partial["cpu_graph"] == report["cpu_graph"]
        assert partial["timing"] == report["timing"]
        assert {"fixed8", "tree8", "time4"} <= set(report["baseline_methods"])
        work = report["profile"]["summary"]["dart"]
        assert work["verify_input_positions"] > work["verify_target_calls"] > 0


@pytest.mark.parametrize("execution", ["eager", "cpu_graph"])
def test_model_execution_matches_attention_for_norm_control(policy_model, tmp_path, execution):
    directory, built, _ = policy_model
    out = tmp_path / "norm.json"
    assert cli.main(["check", "--model", str(directory), "--execution", execution, "--native-rms-norm",
                     "--norm-control", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    primary, control = built
    assert report["target"]["attention"] == report["norm_control_target"]["attention"] == "eager"
    assert primary._closed and control._closed and report["summary"]["exact_match_rate"] == 1
    if execution == "cpu_graph":
        assert report["cpu_graph"] == {"setup_ms": primary.target.setup_ms, "norm_control_setup_ms": control.target.setup_ms}
        assert primary.target._graph is control.target._graph is None
    else:
        assert "cpu_graph" not in report


@pytest.mark.parametrize("command", ["check", "bench"])
def test_model_execution_rejects_cuda_before_loading(policy_model, capsys, command):
    directory, built, _ = policy_model
    with pytest.raises(SystemExit) as error:
        cli.main([command, "--model", str(directory), "--execution", "cpu_graph", "--device", "cuda"])
    assert error.value.code == 2 and "device=cpu" in capsys.readouterr().err and not built


def test_model_execution_rejects_unknown_preset_before_path_lookup(tmp_path):
    with pytest.raises(ValueError, match="execution"):
        supra_config(tmp_path, execution="other")


def test_block_outcome_prices_feed_the_check_command(policy_model, tmp_path):
    directory, built, outputs = policy_model
    table = {str(rows): {str(hits): 0.2 + 0.01 * hits for hits in range(rows)} for rows in range(2, 10)}
    table["1"] = {"0": 4}
    path, out = tmp_path / "costs.json", tmp_path / "check.json"
    path.write_text(json.dumps({"block_outcomes": table}), encoding="utf-8")
    assert cli.main(["check", "--model", str(directory), "--lookup-costs", str(path), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["summary"]["exact_match_rate"] == 1
    assert report["preset"]["lanes"]["adaptive_lookup"]["block_outcomes"] == table
    assert len(built) == 1 and built[0]._closed
    assert any(r.n_draft_proposed for output in outputs for r in output.rounds)


@pytest.mark.parametrize("command", ["check", "bench"])
def test_lookup_costs_drive_checked_tree_requests(policy_model, tmp_path, monkeypatch, command):
    from dart.drafters.adaptive_lookup import AdaptiveLookupDrafter

    directory, built, outputs = policy_model
    tables = {"block_costs": {"1": 2}, "tree_costs": {str(i): 1 for i in range(3, 17)}}
    costs, out = tmp_path / "costs.json", tmp_path / "report.json"
    costs.write_text(json.dumps(tables), encoding="utf-8")
    trees = []
    propose = AdaptiveLookupDrafter.propose_tree

    def capture(self, committed, max_tokens, **kwargs):
        tree = propose(self, committed, max_tokens, **kwargs)
        trees.append(tree)
        return tree

    monkeypatch.setattr(AdaptiveLookupDrafter, "propose_tree", capture)
    extra = ["--policy", "adaptive_lookup"] if command == "check" else ["--compare-policies", "--warmup", "1", "--repeats", "2"]
    assert cli.main([command, "--model", str(directory), "--lookup-costs", str(costs), "--out", str(out), *extra]) == 0
    report = json.loads(out.read_text())
    assert len(built) == 1 and built[0]._closed and isinstance(built[0].drafter, AdaptiveLookupDrafter)
    assert report["preset"]["lanes"] == {"adaptive_lookup": tables}
    assert report["preset"]["verifier"] == "tree" and report["preset"]["target"]["attn_implementation"] == "eager"
    assert report["preset"]["decode"]["max_tree_nodes"] == 15
    assert any(t.parent.count(-1) > 1 for t in trees)
    assert all(len(t) <= 15 for t in trees)
    checks = report if command == "check" else report["correctness"]
    assert checks["summary"]["exact_match_rate"] == 1 and all(len(z.token_ids) == 24 for z in outputs)
    if command == "bench":
        assert {"fixed8", "tree8", "time4"} <= set(report["baseline_methods"])
        assert report["profile"]["summary"]["dart"]["verify_input_positions"] > 0
        estimates = report["lookup_headroom"]["per_prompt"]
        assert len(estimates) == len(checks["outputs"])
        for estimate, row in zip(estimates, checks["outputs"], strict=True):
            assert estimate["id"] == row["id"] and estimate["policy"]["rounds"] == row["rounds"]
            assert estimate["policy"]["draft_tokens_proposed"] == row["draft_tokens_proposed"]
            assert estimate["with_trees"]["min_rounds"] <= estimate["linear"]["min_rounds"]
            assert estimate["with_trees"]["min_cost"] <= estimate["policy"]["cost"]
        partial = json.loads(out.with_suffix(".timing.json").read_text())
        assert "lookup_headroom" not in partial
        assert partial["preset"] == report["preset"]
        assert all(s["output_hash"] == checks["outputs"][s["prompt_index"]]["output_hash"] for s in report["timing"]["samples"])


@pytest.mark.parametrize("content, policy, message", [
    (None, "adaptive_lookup", "lookup-costs"), ('{"block_costs":{"1":1}}', "time", "adaptive_lookup"),
    ('{"block_costs":{"01":1}}', None, "row counts"), ('{"block_costs":{"1":0}}', None, "positive"),
    ('{"block_costs":{"2":1}}', None, "one row"), ('{"block_costs":{"1":1,"1":2}}', None, "duplicate"),
    ('{"block_costs":{"1":1},"other":{}}', None, "block_costs"),
    (json.dumps({"block_costs": {"1": 10**400}}), None, "positive"),
])
def test_invalid_lookup_costs_fail_before_loading(policy_model, tmp_path, capsys, content, policy, message):
    directory, built, _ = policy_model
    args = ["check", "--model", str(directory)]
    if policy:
        args.extend(["--policy", policy])
    if content is not None:
        path = tmp_path / "bad.json"
        path.write_text(content, encoding="utf-8")
        args.extend(["--lookup-costs", str(path)])
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2 and message in capsys.readouterr().err and not built


@pytest.mark.parametrize("policy, scheduler", [("time", TimeScheduler), ("cost_table", CostTableScheduler)])
def test_check_runs_the_selected_policy_against_hf(policy_model, tmp_path, policy, scheduler):
    directory, built, outputs = policy_model
    path = tmp_path / "check.json"
    assert cli.main(["check", "--model", str(directory), "--policy", policy, "--out", str(path)]) == 0
    report = json.loads(path.read_text())
    assert report["preset"]["scheduler"]["type"] == policy
    assert report["summary"]["exact_match_rate"] == 1 and len(built) == 1
    assert type(built[0].scheduler) is scheduler and built[0]._closed
    assert len(outputs) == 2 and all(len(out.token_ids) == 24 for out in outputs)
    if policy == "cost_table":
        assert all({step.verifier for step in out.rounds} == {"block", "tree"} for out in outputs)
        assert {"ngram:8:block", "ngram:8:tree"} <= set(built[0].scheduler.counts)


def test_benchmark_records_adaptive_policy_and_matching_controls(policy_model, tmp_path):
    directory, built, outputs = policy_model
    path = tmp_path / "bench.json"
    assert cli.main(["bench", "--model", str(directory), "--policy", "cost_table", "--skip-profile",
                     "--warmup", "1", "--repeats", "2", "--out", str(path)]) == 0
    report = json.loads(path.read_text())
    partial = json.loads(path.with_suffix(".timing.json").read_text())
    assert report["preset"] == partial["preset"]
    assert report["preset"]["scheduler"]["verifiers"] == ["block", "tree"]
    assert report["profile"] is None and not report["profiling_requested"]
    assert report["correctness"]["summary"]["exact_match_rate"] == 1
    samples = report["timing"]["samples"]
    assert len(samples) == 20
    assert {row["method"] for row in samples} == {
        "hf_greedy", "hf_prompt_lookup", "target_greedy", "target_only", "dart",
    }
    for sample in samples:
        assert sample["output_hash"] == report["correctness"]["outputs"][sample["prompt_index"]]["output_hash"]
    assert len(built) == 1 and built[0]._closed
    assert all({step.verifier for step in out.rounds} == {"block", "tree"} for out in outputs)


@pytest.mark.parametrize("args, message", [
    (["check", "--synthetic", "--policy", "time"], "--policy requires --model"),
    (["bench", "--model", "unused", "--policy", "time", "--native-rms-norm", "--norm-control", "--skip-profile"],
     "norm-control benchmarks require the fixed policy"),
])
def test_unsupported_policy_options_fail_before_loading(monkeypatch, capsys, args, message):
    monkeypatch.setattr(factory, "build_engine", lambda *a, **k: pytest.fail("unexpected model load"))
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2 and message in capsys.readouterr().err
