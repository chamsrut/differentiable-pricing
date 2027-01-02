"""The record of task 10C in Git: what it says about its gates, and how a report gets into it."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest
from differentiable_pricing.ml.american_network_record import AlreadyRecordedError, read_record

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / "docs/american-dividend-attempts.jsonl"
MODELS = ROOT / "cpp/fast/models/american-dividend-network-v1-attempts"


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("check_american_dividend_labels")


def test_a_report_is_recorded_once_and_with_its_verdict(tmp_path, checks) -> None:
    report = tmp_path / "report.json"
    path = tmp_path / "record.jsonl"
    names = ("one", "two")
    found = {"gate": 1, "commit": "abc", "checks": {name: {"passed": True} for name in names}}
    report.write_text(json.dumps(found), encoding="utf-8")
    checks.record(report, 1, names, path)
    with pytest.raises(AlreadyRecordedError):
        checks.record(report, 1, names, path)
    found["checks"]["two"]["passed"] = False
    # The verdict comes from the checks, whatever else a report says.
    found["passed"] = True
    report.write_text(json.dumps(found), encoding="utf-8")
    checks.record(report, 1, names, path)
    first, second = read_record(path)
    assert (first["event"], first["gate"], first["commit"]) == ("gate", 1, "abc")
    assert (first["passed"], second["passed"]) == (True, False)
    assert second["report_sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()


def test_only_a_finished_report_of_the_same_gate_is_recorded(tmp_path, checks) -> None:
    report = tmp_path / "report.json"
    path = tmp_path / "record.jsonl"
    passed = {"passed": True}
    for wrong in (
        {"gate": 1, "checks": {"one": passed, "two": passed}},
        {"checks": {"one": passed, "two": passed}},
        {"gate": 2, "checks": {}},
        {"gate": 2, "checks": {"one": passed}},
        {"gate": 2, "checks": {"one": passed, "two": passed, "three": passed}},
    ):
        report.write_text(json.dumps(wrong), encoding="utf-8")
        with pytest.raises(ValueError, match="not a finished report of gate 2"):
            checks.record(report, 2, ("one", "two"), path)
    assert not path.exists()


@pytest.mark.parametrize(
    ("gate", "script"),
    [(1, "check_american_dividend_labels"), (2, "check_american_dividend_formula")],
)
def test_the_record_in_git_says_that_a_gate_passed(gate, script, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    last = [entry for entry in read_record(RECORD) if entry.get("gate") == gate][-1]
    assert last["passed"] is True
    assert set(last["checks"]) == importlib.import_module(script).CHECKS


def test_the_models_in_git_are_those_of_the_record() -> None:
    finished = [entry for entry in read_record(RECORD) if entry["event"] == "attempt_finished"]
    digests = {f"attempt-{entry['attempt']:02d}": entry["model_sha256"] for entry in finished}
    assert {folder.name for folder in MODELS.iterdir()} == set(digests)
    for name, expected in digests.items():
        manifest = (MODELS / name / "model/manifest.txt").read_bytes()
        assert hashlib.sha256(manifest).hexdigest() == expected
        lines = dict(line.split(" ", 1) for line in manifest.decode().splitlines())
        for part, file in (("weights", "weights.bin"), ("test_vectors", "test_vectors.csv")):
            content = (MODELS / name / "model" / file).read_bytes()
            assert hashlib.sha256(content).hexdigest() == lines[f"{part}_sha256"]


def test_every_attempt_used_the_dataset_and_the_settings_in_git(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    train = importlib.import_module("train_american_dividend_network")
    config = importlib.import_module("american_dividend_config").load_networks()
    dataset = train.dataset_digest(config, ROOT / config["dataset_manifest"])
    started = [entry for entry in read_record(RECORD) if entry["event"] == "attempt_started"]
    assert started
    for entry in started:
        assert entry["dataset_sha256"] == dataset
        assert entry["config_sha256"] == config["sha256"]
