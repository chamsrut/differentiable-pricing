"""The record of task 10C in Git: what it says about its gates, and how a report gets into it."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest
from differentiable_pricing.ml.american_network_record import AlreadyRecordedError, read_record

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / "docs/american-dividend-attempts.jsonl"


def test_a_report_is_recorded_once_and_with_its_verdict(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    checks = importlib.import_module("check_american_dividend_labels")
    report = tmp_path / "report.json"
    path = tmp_path / "record.jsonl"
    found = {"commit": "abc", "checks": {"one": {"passed": True}, "two": {"passed": True}}}
    report.write_text(json.dumps(found), encoding="utf-8")
    checks.record(report, path)
    with pytest.raises(AlreadyRecordedError):
        checks.record(report, path)
    found["checks"]["two"]["passed"] = False
    report.write_text(json.dumps(found), encoding="utf-8")
    checks.record(report, path)
    checks.record(report, path, gate=2)
    first, second, other = read_record(path)
    assert (first["event"], first["gate"], first["commit"]) == ("gate", 1, "abc")
    assert (first["passed"], second["passed"]) == (True, False)
    assert (other["gate"], other["report_sha256"]) == (2, second["report_sha256"])
    assert second["report_sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()


def test_the_record_in_git_says_that_gate_1_passed() -> None:
    gates = [entry for entry in read_record(RECORD) if entry["event"] == "gate"]
    assert [entry["passed"] for entry in gates if entry["gate"] == 1][-1] is True
