"""The script that measures the baselines: restarts, and results that belong together.

A stand-in replaces both C++ programs, so these tests need no build.
"""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def baselines(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    path = SCRIPTS / "run_american_baselines.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    program = tmp_path / "program"
    program.write_text(
        f"#!/bin/sh\necho x >> {tmp_path}/calls\necho '{{\"argument\": \"'$2'\"}}'\n"
    )
    program.chmod(0o755)
    monkeypatch.setattr(module, "build", lambda name: program)
    monkeypatch.setattr(module, "git", lambda name, *_: "abc" if name == "rev-parse" else "")
    monkeypatch.setattr(module, "ARTIFACTS", tmp_path / "artifacts")
    return module


def calls(tmp_path) -> int:
    return len((tmp_path / "calls").read_text().split())


def test_restart_makes_only_what_is_missing(baselines, tmp_path):
    baselines.main()
    (path,) = (tmp_path / "artifacts").glob("*/report.json")
    before = path.read_bytes()
    report = json.loads(before)
    assert calls(tmp_path) == 10
    assert report["times"].keys() == {"random", "chain"}
    assert report["errors"]["stress"] == [{"argument": "--errors"}]
    assert report["labels"]["chain"] == [{"argument": "16"}]

    (path.parent / "labels-chain.jsonl").unlink()
    baselines.main()
    assert calls(tmp_path) == 11
    assert path.read_bytes() == before


def test_another_machine_or_build_starts_afresh(baselines, tmp_path, monkeypatch):
    baselines.main()
    monkeypatch.setattr(baselines, "cpu_model", lambda: "another")
    baselines.main()
    with (tmp_path / "program").open("a") as stream:
        stream.write("# another build")
    baselines.main()
    assert calls(tmp_path) == 30
    assert len(list((tmp_path / "artifacts").glob("*/report.json"))) == 3


def test_a_change_during_the_run_is_noticed(baselines, tmp_path, monkeypatch):
    status = iter(["", " M file"])
    monkeypatch.setattr(
        baselines, "git", lambda name, *_: "abc" if name == "rev-parse" else next(status)
    )
    with pytest.raises(SystemExit, match="changed during the run"):
        baselines.main()
    assert not list((tmp_path / "artifacts").glob("*/report.json"))
