from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from dart import cli
from dart.drafters.ngram import NGramDrafter
from dart.models.target import TargetModel
from dart.runtime.engine import DartEngine
from dart.runtime.types import GenerationOutput
from dart.verification import forward_checks
from tests.conftest import build_tiny_target
from tests.test_corpus_eval import Tokenizer as DecodeTokenizer
from tests.test_corpus_eval import records
from tests.test_corpus_storage import Tokenizer as StoredTokenizer
from tests.test_sampling_devices import DEVICES


class Tokenizer(DecodeTokenizer, StoredTokenizer):
    pass


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "config.json").write_text("{}", encoding="utf-8")
    built = []

    def build(config):
        model = build_tiny_target().model
        model.set_attn_implementation(config["target"]["attn_implementation"])
        target = TargetModel(model, tokenizer=Tokenizer(), device=config["target"]["device"],
                             native_rms_norm=config["target"].get("native_rms_norm", False))
        engine = DartEngine(target, NGramDrafter())
        built.append((config, engine))
        return engine

    monkeypatch.setattr("dart.runtime.factory.build_engine", build)
    return directory, built


def test_check_command_can_enable_and_record_native_norm(local_model, tmp_path, monkeypatch):
    directory, built = local_model
    monkeypatch.setattr("dart.data.pilot.build_pilot", lambda seed: records())
    output = tmp_path / "native.json"
    assert cli.main(["check", "--model", str(directory), "--native-rms-norm", "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["target"]["native_rms_norms"] == 5
    assert report["preset"]["target"]["native_rms_norm"] is True
    assert report["summary"]["exact_match_rate"] == 1 and len(built) == 1


@pytest.mark.parametrize("device", DEVICES)
def test_check_command_defaults_to_validation_and_records_complete_matches(local_model, tmp_path, monkeypatch, device):
    directory, built = local_model
    seen = []
    rows = records()
    held_out = replace(rows[0], id="held-out", source="held-out", family="held-out", split="test", text="zzz")

    def pilot(seed):
        seen.append(seed)
        return [held_out, *reversed(rows)]

    monkeypatch.setattr("dart.data.pilot.build_pilot", pilot)
    output = tmp_path / "report.json"
    device = "cuda" if device.startswith("cuda") else device
    assert cli.main(["check", "--model", str(directory), "--device", device, "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["split"] == "validation" and report["summary"]["prompts"] == 2
    assert report["summary"]["exact_match_rate"] == 1
    assert set(report["by_budget"]) == {"3", "7"}
    assert [row["id"] for row in report["outputs"]] == ["a", "b"]
    assert report["target"]["device"] == device
    assert report["target"]["attention"] == ("sdpa" if device == "cpu" else "eager")
    assert len(report["target"]["weights_sha256"]) == 64
    assert report["preset"]["target"]["local_files_only"] is True
    assert report["environment"]["dart"]
    assert "reference_scores" not in report["summary"]
    assert seen == [17] and len(built) == 1


def test_reference_scores_reuse_the_original_norm_control(local_model, tmp_path, monkeypatch):
    directory, built = local_model
    monkeypatch.setattr("dart.data.pilot.build_pilot", lambda seed: records())
    check = forward_checks.check_greedy_reference
    calls = []

    def record(model, case, tokens, **kwargs):
        assert model is built[1][1].target.model
        calls.append((case.name, case.max_new_tokens, tokens))
        return check(model, case, tokens, **kwargs)

    monkeypatch.setattr(forward_checks, "check_greedy_reference", record)
    output = tmp_path / "scores.json"
    assert cli.main(["check", "--model", str(directory), "--reference-scores", "--native-rms-norm",
                     "--norm-control", "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert calls == [(row["id"], row["max_new_tokens"], row["token_ids"]) for row in report["outputs"]]
    assert report["summary"]["reference_scores"] == {"prompts": 2, "atol": 1e-5, "rtol": 1e-4}


def test_reference_scores_use_tokenizer_eos_and_write_only_on_request(local_model, tmp_path, monkeypatch, capsys):
    directory, _ = local_model
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dart.data.pilot.build_pilot", lambda seed: records()[:1])
    monkeypatch.setattr(Tokenizer, "eos_token_id", 0)
    original = build_tiny_target

    def zero_head():
        target = original()
        target.model.lm_head.weight.zero_()  # Token zero wins every tie.
        return target

    monkeypatch.setattr(sys.modules[__name__], "build_tiny_target", zero_head)
    assert cli.main(["check", "--model", str(directory), "--reference-scores"]) == 0
    out = capsys.readouterr().out
    assert '"early_eos_count": 1' in out and '"reference_scores"' in out
    assert not (tmp_path / "runs").exists()


def test_reference_scores_stop_before_candidate_on_score_drift(local_model, tmp_path, monkeypatch, capsys):
    directory, _ = local_model
    monkeypatch.setattr("dart.data.pilot.build_pilot", lambda seed: records()[:1])
    build = build_tiny_target

    def damaged():
        target = build()

        def shift(module, inputs, result):
            if result.logits.size(1) > 3:  # Only the full reference includes the continuation.
                result.logits[0, -1].add_(0.125)

        target.model.register_forward_hook(shift)
        return target

    monkeypatch.setattr(sys.modules[__name__], "build_tiny_target", damaged)
    monkeypatch.setattr(DartEngine, "generate", lambda *a, **kw: pytest.fail("ran candidate"))
    output = tmp_path / "bad.json"
    with pytest.raises(SystemExit) as error:
        cli.main(["check", "--model", str(directory), "--reference-scores", "--out", str(output)])
    assert error.value.code == 2 and not output.exists()
    message = capsys.readouterr().err
    assert "a: HF reference logits" in message and "vocabulary index" in message


def test_reference_scores_require_a_model(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["check", "--reference-scores", "--synthetic"])
    assert error.value.code == 2
    assert "--reference-scores requires --model" in capsys.readouterr().err


def test_check_command_reads_an_explicit_versioned_split(local_model, tmp_path, monkeypatch):
    directory, _ = local_model
    seen = []
    selected = [replace(row, split="test") for row in records()]

    def read(path, split, tokenizer):
        seen.append((path, split))
        return selected, {"version": "fixture", "corpus_hash": "a" * 64}

    monkeypatch.setattr("dart.data.storage.read_split", read)
    monkeypatch.setattr("dart.data.pilot.build_pilot", lambda seed: pytest.fail("built-in data replaced the supplied corpus"))
    output = tmp_path / "test-report.json"
    assert cli.main(["check", "--model", str(directory), "--corpus", "fixture-corpus", "--split", "test", "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert seen == [("fixture-corpus", "test")]
    assert report["split"] == "test" and report["corpus"]["version"] == "fixture"


def test_check_command_rejects_mismatches_without_writing_a_success_report(local_model, tmp_path, monkeypatch, capsys):
    directory, _ = local_model
    monkeypatch.setattr("dart.data.pilot.build_pilot", lambda seed: records())
    monkeypatch.setattr(DartEngine, "generate", lambda *args, **kwargs: GenerationOutput([], None, {}))
    output = tmp_path / "bad.json"
    with pytest.raises(SystemExit) as error:
        cli.main(["check", "--model", str(directory), "--out", str(output)])
    assert error.value.code == 2
    assert "complete token mismatch" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("case", ["missing_model", "existing_output"])
def test_invalid_paths_fail_before_loading_and_preserve_existing_files(local_model, tmp_path, case):
    directory, built = local_model
    output = tmp_path / "report.json"
    if case == "missing_model":
        directory = tmp_path / "missing"
    else:
        output.write_text("keep this", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli.main(["check", "--model", str(directory), "--out", str(output)])
    assert error.value.code == 2 and not built
    if case == "existing_output":
        assert output.read_text() == "keep this"


@pytest.mark.parametrize("command", ["check", "bench", "demo", "corpus", "collect", "train"])
def test_module_help_works_without_third_party_packages(command):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-S", "-m", "dart", command, "--help"],
                            cwd=root, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "--model" in result.stdout
    option = {"demo": "--port", "corpus": "--train-per-family", "train": "--steps"}.get(command, "--split")
    assert option in result.stdout
