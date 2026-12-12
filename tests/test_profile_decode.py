from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pytest
import torch

from benchmarks.profile_decode import main, trace_decode
from dart.drafters.ngram import NGramDrafter
from dart.models.target import TargetModel
from dart.runtime.engine import DartEngine
from dart.runtime.types import DecodeConfig
from dart.verification.tree_verify import DraftTree
from tests.conftest import build_tiny_target
from tests.test_cli_check import Tokenizer
from tests.test_cli_check import local_model as local_model
from tests.test_corpus_eval import records
from tests.test_round_actions import ScriptedScheduler


def test_trace_records_real_operators_and_preserves_output_and_hooks(tmp_path):
    target = build_tiny_target()
    with torch.no_grad():
        target.model.lm_head.weight.zero_()
    path = tmp_path / "decode.trace.json"
    prompt, config = [7, 8, 7, 8], DecodeConfig(max_new_tokens=5, draft_len=2)
    with DartEngine(target, NGramDrafter()) as engine:
        original = (engine.verify, engine._propose, target.prefill)
        report = trace_decode(engine, prompt, config, path)
        assert (engine.verify, engine._propose, target.prefill) == original
        assert engine.generate(prompt, config).token_ids == [0] * 5
    assert report["generated_tokens"] == 5 and report["rounds"] > 0
    assert {row["output_hash"] for row in report["phases"]["samples"]} == {report["output_hash"]}
    names = {row["name"] for row in report["operations"]}
    assert {"dart.request", "dart.prefill", "dart.draft", "dart.verify", "aten::argmax"} <= names
    assert report["gpu_events"] == 0 and not report["gpu_timeline_available"]
    assert report["trace_bytes"] == path.stat().st_size > 0
    assert any("tolist" in row["name"] for row in report["python_calls"])
    shapes = report["proposal_shapes"]
    assert shapes["tree"]["rounds"] == 0
    assert sum(row["committed_tokens"] for row in shapes.values()) == report["generated_tokens"] - 1
    assert all("/" not in row["file"] and "\\" not in row["file"] for row in report["python_calls"])
    assert json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    assert not target.model._forward_hooks and not target.model._forward_pre_hooks


@pytest.mark.parametrize("mixed", [False, True])
def test_trace_selected_verifiers(tmp_path, mixed):
    target = build_tiny_target()
    with torch.no_grad():
        target.model.lm_head.weight.zero_()
    lane = NGramDrafter()
    if mixed:
        scheduler = ScriptedScheduler([(1, "block"), (2, "tree")], lane="ngram")
        engine = DartEngine(target, lanes={"ngram": lane}, scheduler=scheduler)
    else:
        engine = DartEngine(target, lane, verifier="tree")
    prompt = [7, 8, 7, 8]
    config = DecodeConfig(max_new_tokens=6, draft_len=2)
    with engine:
        expected = engine.generate(prompt, config)
        counts = Counter(r.verifier for r in expected.rounds)
        assert set(counts) == ({"block", "tree"} if mixed else {"tree"})
        report = trace_decode(engine, prompt, config, tmp_path / "rounds.json")
        assert "_round_drafts" not in vars(engine) and "_resolve_verifier" not in vars(engine)
    calls = {op["name"]: op["calls"] for op in report["operations"]}
    assert calls["dart.draft"] == calls["dart.verify"] == len(expected.rounds)
    for name, count in counts.items():
        assert calls[f"dart.verify.{name}"] == count


@pytest.mark.parametrize("node_cap, totals", [
    (2, [(1, 0, 0, 1), (1, 2, 1, 2), (1, 2, 1, 2)]),
    (1, [(2, 0, 0, 2), (2, 2, 1, 3), (0, 0, 0, 0)]),
])
def test_trace_submitted_shapes(tmp_path, node_cap, totals):
    class Drafter(NGramDrafter):
        def propose_tree(self, history, max_tokens):
            if len(history) == 3:
                return DraftTree.chain([])
            if len(history) == 4:
                return DraftTree.chain([0, 13])
            return DraftTree([12, 0], [-1, -1])

    target = build_tiny_target()
    with torch.no_grad():
        target.model.lm_head.weight.zero_()
    config = DecodeConfig(max_new_tokens=6, draft_len=2, max_tree_nodes=node_cap)
    with DartEngine(target, Drafter(), verifier="tree") as engine:
        report = trace_decode(engine, [7, 8], config, tmp_path / "shapes.json")
    fields = ("rounds", "proposed_nodes", "accepted_tokens", "committed_tokens")
    expected = {name: dict(zip(fields, values)) for name, values in zip(("greedy", "linear", "tree"), totals)}
    assert report["proposal_shapes"] == expected
    calls = {op["name"]: op["calls"] for op in report["operations"]}
    assert calls["dart.verify.tree"] == report["rounds"] == sum(row["rounds"] for row in expected.values())


def test_one_token_trace_keeps_cacheless_prefill(tmp_path, monkeypatch):
    target = build_tiny_target()
    forward = target._run_model
    cacheless = []

    def observed(state, **kwargs):
        cacheless.append(state is None)
        return forward(state, **kwargs)

    monkeypatch.setattr(target, "_run_model", observed)
    with DartEngine(target) as engine:
        report = trace_decode(engine, [7, 8], DecodeConfig(max_new_tokens=1), tmp_path / "one.json")
    assert cacheless == [True] * 4
    assert report["rounds"] == 0
    assert set(report["proposal_shapes"]) == {"greedy", "linear", "tree"}
    assert all(value == 0 for row in report["proposal_shapes"].values() for value in row.values())
    assert any(op["name"] == "dart.prefill" and op["calls"] == 1 for op in report["operations"])


@pytest.mark.parametrize("config", [
    DecodeConfig(max_new_tokens=0), DecodeConfig(max_new_tokens=33), DecodeConfig(mode="exact_sampling"),
])
def test_invalid_trace_config_fails_before_generation(tmp_path, monkeypatch, config):
    with DartEngine(build_tiny_target()) as engine:
        monkeypatch.setattr(engine, "generate", lambda *a: pytest.fail("unexpected generation"))
        with pytest.raises(ValueError):
            trace_decode(engine, [7], config, tmp_path / "trace.json")


def test_existing_trace_is_not_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "trace.json"
    path.write_text("keep", encoding="utf-8")
    with DartEngine(build_tiny_target()) as engine:
        monkeypatch.setattr(engine, "generate", lambda *a: pytest.fail("unexpected generation"))
        with pytest.raises(FileExistsError):
            trace_decode(engine, [7], DecodeConfig(max_new_tokens=2), path)
    assert path.read_text() == "keep"


def test_mismatched_trace_output_is_rejected_and_wrappers_restored(tmp_path, monkeypatch):
    with DartEngine(build_tiny_target()) as engine:
        original = engine.generate
        calls = 0

        def changed(*args, **kwargs):
            nonlocal calls
            calls += 1
            output = original(*args, **kwargs)
            return replace(output, token_ids=[-1]) if calls == 3 else output

        monkeypatch.setattr(engine, "generate", changed)
        verify = engine.verify
        path = tmp_path / "failed.json"
        with pytest.raises(ValueError, match="mismatch during operator tracing"):
            trace_decode(engine, [7, 8], DecodeConfig(max_new_tokens=2), path)
        assert engine.verify == verify and "_propose" not in vars(engine)
        assert "prefill" not in vars(engine.target)
        assert not engine.target.model._forward_hooks
        assert not path.exists()


@pytest.mark.parametrize("option", [["--max-new", "33"], ["--max-new", "0"]])
def test_command_rejects_invalid_work_before_model_loading(monkeypatch, option):
    monkeypatch.setattr("benchmarks.profile_decode.build_engine", lambda *a: pytest.fail("unexpected load"))
    with pytest.raises(SystemExit) as error:
        main(["--model", "missing", "--out", "report.json", *option])
    assert error.value.code == 2


def test_command_preserves_existing_report_before_loading(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    output.write_text("keep", encoding="utf-8")
    monkeypatch.setattr("benchmarks.profile_decode.build_engine", lambda *a: pytest.fail("unexpected load"))
    with pytest.raises(SystemExit) as error:
        main(["--model", "missing", "--out", str(output)])
    assert error.value.code == 2 and output.read_text() == "keep"


def test_command_profiles_the_selected_native_norm_backend(local_model, tmp_path, monkeypatch):
    from benchmarks import profile_decode
    from dart.runtime import factory

    directory, built = local_model

    def build(config):
        engine = factory.build_engine(config)
        engine.default_decode_config = DecodeConfig(**config["decode"])
        return engine

    monkeypatch.setattr(profile_decode, "build_engine", build)
    monkeypatch.setattr(profile_decode, "load_frozen", lambda *args: records())
    output = tmp_path / "native-profile.json"
    main(["--model", str(directory), "--native-rms-norm", "--case", "a", "--max-new", "3", "--out", str(output)])
    report = json.loads(output.read_text())
    assert report["target"]["native_rms_norms"] == 5 and len(built) == 1
    assert any("rms_norm" in row["name"] for row in report["operations"])


def test_trace_priced_lookup(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    target = TargetModel(build_tiny_target().model, tokenizer=Tokenizer())
    with torch.no_grad():
        target.model.lm_head.weight.zero_()
    monkeypatch.setattr("dart.runtime.factory.build_target", lambda spec: target)
    monkeypatch.setattr("benchmarks.profile_decode.load_frozen", lambda *args: records())
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps({"block_costs": {"1": 1, "2": 1}}), encoding="utf-8")
    output = tmp_path / "priced.json"
    main(["--model", str(tmp_path), "--lookup-costs", str(costs), "--case", "a", "--max-new", "3",
          "--out", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["policy"] == "adaptive_lookup"
    assert any(op["name"] == "dart.verify.tree" for op in report["operations"])
