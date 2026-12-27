"""Tests of the last steps of task 10B: the choice, the second holdout, and the final evaluation.

They use a dataset, a network, and a copy of GitHub that exist only in the folder of the test.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import american_network_models as models
import numpy as np
import pytest
from differentiable_pricing.ml.american_network import network_greeks
from differentiable_pricing.ml.american_network_data import PartitionError
from differentiable_pricing.ml.american_network_record import add_entry, find_entries, read_record
from test_american_network import labelled

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import evaluate_american_network as evaluation
import measure_american_network as measure
from benchmark_american_network import Pricer

FORM = "corrects_first_guess"


def passed_gates(
    record: Path, attempt: int, ns: float, rmse: float, comparison: str = "one", **failed: bool
) -> str:
    """The entries of a finished attempt, and the digest of its made-up model."""
    model = f"model {attempt}"
    add_entry(record, "attempt_finished", {"attempt": attempt, "model_sha256": model})
    checks = {
        2: {},
        3: {"all": {"price_rmse": {"value": rmse}}},
        4: {"random: ns for one price": {"value": ns}},
        5: {},
    }
    for gate, found in checks.items():
        entry = {"gate": gate, "attempt": attempt, "model_sha256": model, "checks": found}
        entry |= {"passed": not failed.get(f"gate_{gate}", False), "config_sha256": "abc"}
        add_entry(record, "gate", entry | {"comparison_sha256": comparison})
    return model


@pytest.fixture
def config(tmp_path: Path) -> dict:
    return {"record": str(tmp_path / "record.jsonl"), "sha256": "abc"}


# --- The choice -----------------------------------------------------------------------------------


def test_the_fastest_network_wins_unless_a_close_one_is_more_accurate(
    config: dict, tmp_path: Path
) -> None:
    record = tmp_path / "record.jsonl"
    passed_gates(record, 1, ns=600.0, rmse=5e-7)
    assert measure.choose_network(config)[0]["attempt"] == 1
    passed_gates(record, 2, ns=661.0, rmse=2e-7)  # too slow
    assert measure.choose_network(config)[0]["attempt"] == 1
    passed_gates(record, 3, ns=659.0, rmse=4e-7)
    passed_gates(record, 4, ns=620.0, rmse=4.5e-7)
    chosen, good = measure.choose_network(config)
    assert chosen["attempt"] == 3
    assert [network["attempt"] for network in good] == [1, 2, 3, 4]
    # Faster, but it fails a gate.
    for attempt, gate in ((5, "gate_3"), (6, "gate_4"), (7, "gate_5")):
        passed_gates(record, attempt, ns=300.0, rmse=1e-7, **{gate: True})
        assert measure.choose_network(config)[0]["attempt"] == 3


def test_a_choice_needs_complete_results(config: dict, tmp_path: Path) -> None:
    record = tmp_path / "record.jsonl"
    passed_gates(record, 1, ns=600.0, rmse=5e-6, gate_3=True)
    with pytest.raises(ValueError, match="the answer is no"):
        measure.choose_network(config)
    passed_gates(record, 2, ns=600.0, rmse=5e-7)
    passed_gates(record, 3, ns=600.0, rmse=5e-7, comparison="another")
    with pytest.raises(ValueError, match="several runs"):
        measure.choose_network(config)
    add_entry(record, "attempt_finished", {"attempt": 4, "model_sha256": "model 4"})
    with pytest.raises(ValueError, match="accuracy of attempt 4"):
        measure.choose_network(config)
    entry = {"gate": 3, "model_sha256": "model 4", "passed": True, "config_sha256": "abc"}
    add_entry(record, "gate", entry)
    with pytest.raises(ValueError, match="speed and the shape of attempt 4"):
        measure.choose_network(config)


# --- A study that is ready for its last steps -----------------------------------------------------


class PretendPrograms:
    """Stands in for the C++ programs. Every method is right except for a small, known error."""

    def __init__(self, folder: Path | None = None, error: float = 1e-6) -> None:
        self.digests = {"dp_price": "abc"}
        self.error = error
        self.priced: list[tuple[str, int, bool]] = []

    def path(self, name: str) -> None:
        return None

    def move_near_boundary(self, rows: np.ndarray, config: dict) -> np.ndarray:
        return rows[: len(rows) // 2]

    def price(
        self, method: str, setting: object, rows: np.ndarray, *, greeks: bool = True
    ) -> np.ndarray:
        self.priced.append((method, len(rows), greeks))
        results = measure.labels_of(rows)
        if method == "Network":
            results += self.error * measure.units(rows)
        if not greeks:
            results[:, 1:] = np.nan
        results = np.concatenate((results, np.ones((len(rows), 1))), axis=1)
        if method == "Vectorized tree":
            results[::2] = [np.nan, np.nan, np.nan, 0.0]
        return results


def run_git(folder: Path, *arguments: str) -> str:
    command = ["git", "-C", str(folder), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A clone with a chosen network that has passed gates 1 to 5, and its GitHub."""
    github, clone = tmp_path / "github", tmp_path / "clone"
    subprocess.run(["git", "init", "--quiet", "--bare", str(github)], check=True)
    subprocess.run(["git", "clone", "--quiet", str(github), str(clone)], check=True)
    for name, value in (("user.name", "Test"), ("user.email", "test@example.com")):
        run_git(clone, "config", name, value)
    run_git(clone, "config", "core.hooksPath", "none")

    teacher = models.random_network(FORM, seed=3)
    dataset, frozen = clone / "data/set", clone / "docs/manifest.json"
    files = {}
    for number, name in enumerate(("validation", "holdout_1", "holdout_2", "final")):
        rows = models.random_contracts(6, seed=40 + number)
        rows = labelled(rows, network_greeks(teacher, rows))
        for part, some in enumerate(np.array_split(rows, 2)):
            buffer = io.BytesIO()
            np.save(buffer, some)
            path = dataset / name / f"{part}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(buffer.getvalue())
            digest = hashlib.sha256(buffer.getvalue()).hexdigest()
            files[f"{name}/{part}.npy"] = {"rows": len(some), "sha256": digest}
    (clone / "docs").mkdir()
    for path in (frozen, dataset / "manifest.json"):
        path.write_text(json.dumps({"files": files}))
    (clone / ".gitignore").write_text("/data/\n/artifacts/\n")

    config = {
        **measure.load_config(),
        "record": "docs/record.jsonl",
        "output": "artifacts/study",
        "dataset_folder": "data/set",
        "dataset_manifest": "docs/manifest.json",
    }
    for module in (measure, evaluation):
        monkeypatch.setattr(module, "ROOT", clone)
        monkeypatch.setattr(module, "CHOSEN", clone / "models/chosen")
        monkeypatch.setattr(module, "load_config", lambda: config)
        agree = {"passed": True, "checks": {}}
        monkeypatch.setattr(module, "measure_model_file", lambda *arguments, found=agree: found)
    monkeypatch.setattr(evaluation, "REPORT", clone / "docs/final.json")

    models.write_test_model(FORM, clone / "artifacts/study/attempt-02/model")
    record = clone / config["record"]
    model = measure.about_network(config, 2)["model_sha256"]
    add_entry(record, "attempt_finished", {"attempt": 2, "model_sha256": model})
    add_entry(record, "gate", {"gate": 1, "passed": True, "config_sha256": config["sha256"]})
    checks = {
        3: {"all": {"price_rmse": {"value": 1e-6}}},
        4: {"random: ns for one price": {"value": 600.0}},
    }
    for gate in (2, 3, 4, 5):
        entry = {"gate": gate, "attempt": 2, "model_sha256": model, "passed": True}
        entry |= {"config_sha256": config["sha256"], "comparison_sha256": "one"}
        add_entry(record, "gate", entry | {"checks": checks.get(gate, {})})
    commit_all(clone, "first")
    run_git(clone, "push", "--quiet", "--set-upstream", "origin", "HEAD")
    return config


def commit_all(clone: Path, message: str) -> None:
    run_git(clone, "add", "--all")
    run_git(clone, "commit", "--quiet", "--message", message)


def record_of(study: dict) -> Path:
    return evaluation.ROOT / study["record"]


def on_github(study: dict, event: str) -> bool:
    """Whether the record on GitHub has such an entry."""
    run_git(evaluation.ROOT, "fetch", "--quiet")
    content = run_git(evaluation.ROOT, "show", "@{upstream}:" + study["record"])
    return any(json.loads(line)["event"] == event for line in content.splitlines())


def choose_and_use_holdout(study: dict, programs: PretendPrograms) -> bool:
    measure.choose(study, "a commit")
    return measure.use_holdout(study, programs, "a commit", "holdout_2", None)


# --- The second holdout ---------------------------------------------------------------------------


def test_the_second_holdout_is_for_the_chosen_network_and_only_once(study: dict) -> None:
    programs = PretendPrograms()
    with pytest.raises(ValueError, match="first choose"):
        measure.use_holdout(study, programs, "a commit", "holdout_2", None)
    assert choose_and_use_holdout(study, programs)
    with pytest.raises(ValueError, match="already made"):
        measure.choose(study, "a commit")
    choice = find_entries(record_of(study), "choice")[0]
    result = measure.last_result(study, 6, choice["model_sha256"])
    assert result is not None and result["passed"]
    assert result["checks"]["all"]["price_rmse"]["value"] == pytest.approx(1e-6)
    with pytest.raises(PartitionError, match="already used"):
        measure.use_holdout(study, programs, "a commit", "holdout_2", None)


def test_nothing_opens_the_second_holdout_for_another_model(study: dict) -> None:
    measure.choose(study, "a commit")
    models.write_test_model("whole_boundary", measure.CHOSEN)
    with pytest.raises(ValueError, match="not the chosen one"):
        measure.use_holdout(study, PretendPrograms(), "a commit", "holdout_2", None)
    assert not find_entries(record_of(study), "holdout")


def test_the_first_holdout_is_logged_and_can_be_used_again(study: dict) -> None:
    assert not measure.use_holdout(study, PretendPrograms(error=4e-6), "x", "holdout_1", 2)
    assert measure.use_holdout(study, PretendPrograms(), "x", "holdout_1", 2)
    events = [entry["event"] for entry in read_record(record_of(study))[-4:]]
    assert events == ["holdout", "holdout_result"] * 2


# --- The final evaluation -------------------------------------------------------------------------


@pytest.fixture
def ready(study: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The same study after gate 6, with an owner at the terminal who types FINAL."""
    assert choose_and_use_holdout(study, PretendPrograms())
    commit_all(evaluation.ROOT, "gate 6")
    run_git(evaluation.ROOT, "push", "--quiet")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda text: "FINAL")
    monkeypatch.setattr(evaluation, "REHEARSAL_CONTRACTS", 24)
    return study


@pytest.fixture
def opened(ready: dict, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether the start was on GitHub each time that the final set was opened."""
    found: list[bool] = []
    read = evaluation.read_final

    def watched(dataset: Path, manifest: Path) -> np.ndarray:
        found.append(on_github(ready, "final_started"))
        return read(dataset, manifest)

    monkeypatch.setattr(evaluation, "read_final", watched)
    return found


def test_the_final_evaluation_from_start_to_end(ready: dict, opened: list[bool]) -> None:
    programs = PretendPrograms()
    assert evaluation.final(ready, programs, evaluation.CHOSEN)
    assert opened == [True]
    record = record_of(ready)
    events = [entry["event"] for entry in read_record(record)[-3:]]
    assert events == ["final_started", "gate", "final_finished"]
    assert on_github(ready, "final_finished")
    assert not run_git(evaluation.ROOT, "status", "--porcelain")

    content = evaluation.REPORT.read_bytes()
    end = read_record(record)[-1]
    assert end["report_sha256"] == hashlib.sha256(content).hexdigest()
    report = json.loads(content)
    count = report["contracts"]
    assert count == sum(
        files["rows"]
        for name, files in json.loads((evaluation.ROOT / "docs/manifest.json").read_text())[
            "files"
        ].items()
        if name.startswith("final")
    )
    assert set(report["all"]) >= {
        "network against reference",
        "network against labels",
        "labels against reference",
    }
    assert report["checks"]["price_rmse"]["value"] == pytest.approx(1e-6)
    assert report["near_boundary"]["network against reference"]["all"]["contracts"] == count // 2
    rivals = {Pricer(line["method"], line["setting"]): line for line in report["rivals"]}
    assert set(rivals) == set(evaluation.other_pricers())
    assert len(rivals) == 40 + 4 + 4
    assert set(rivals[Pricer("Existing PDE", "200x100")]["errors"]) == {"price"}
    assert rivals[Pricer("Vectorized tree", "64")]["contracts"] == count // 2
    assert rivals[Pricer("ALO", "5/2/8/16")]["network_price_rmse"] == pytest.approx(1e-6)

    with pytest.raises(ValueError, match="already started"):
        evaluation.final(ready, programs, evaluation.CHOSEN)
    assert opened == [True]


def test_a_network_that_is_not_accurate_enough_fails(ready: dict, opened: list[bool]) -> None:
    class Worse(PretendPrograms):
        def price(self, method: str, setting: object, rows: np.ndarray, **more: bool) -> np.ndarray:
            self.error = 4e-6 if on_github(ready, "final_started") else 1e-6
            return super().price(method, setting, rows, **more)

    assert not evaluation.final(ready, Worse(), evaluation.CHOSEN)
    gate = find_entries(record_of(ready), "gate", gate=7)[0]
    assert not gate["passed"]
    assert not gate["checks"]["price_rmse"]["passed"]
    assert on_github(ready, "final_finished")


def refused(study: dict, opened: list[bool], match: str) -> None:
    """The evaluation stops before it opens the final set or records anything."""
    before = record_of(study).read_bytes()
    with pytest.raises((ValueError, evaluation.GitError), match=match):
        evaluation.final(study, PretendPrograms(), evaluation.CHOSEN)
    assert record_of(study).read_bytes() == before
    assert opened == []


def test_the_final_set_stays_closed_without_a_person(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
        refused(ready, opened, "only a person")
    monkeypatch.setattr("builtins.input", lambda text: "yes")
    refused(ready, opened, "stays closed")


def test_the_final_set_stays_closed_if_the_start_cannot_be_pushed(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    push = evaluation.Repository._push

    def fail(repository: evaluation.Repository, *options: str) -> None:
        if "--dry-run" not in options:
            raise evaluation.GitError("no network")
        push(repository, *options)

    with monkeypatch.context() as patch:
        patch.setattr(evaluation.Repository, "_push", fail)
        refused(ready, opened, "no network")
    assert not run_git(evaluation.ROOT, "status", "--porcelain")
    # So it can still be started later.
    assert evaluation.final(ready, PretendPrograms(), evaluation.CHOSEN)
    assert opened == [True]


@pytest.mark.parametrize("gate", [1, 2, 3, 4, 5, 6])
def test_the_final_set_stays_closed_if_a_gate_failed_later(
    gate: int, ready: dict, opened: list[bool]
) -> None:
    choice = find_entries(record_of(ready), "choice")[0]
    entry = {"gate": gate, "passed": False, "config_sha256": ready["sha256"]}
    if gate > 1:
        entry["model_sha256"] = choice["model_sha256"]
    add_entry(record_of(ready), "gate", entry)
    commit_all(evaluation.ROOT, "a new result")
    run_git(evaluation.ROOT, "push", "--quiet")
    refused(ready, opened, f"gate {gate} has not passed")


def test_the_final_set_stays_closed_for_a_changed_clone(ready: dict, opened: list[bool]) -> None:
    clone = evaluation.ROOT
    (clone / "docs/note.txt").write_text("new")
    refused(ready, opened, "commit or undo")
    commit_all(clone, "a local commit")
    refused(ready, opened, "differ")
    run_git(clone, "push", "--quiet")
    models.write_test_model("whole_boundary", evaluation.CHOSEN)
    commit_all(clone, "another model")
    run_git(clone, "push", "--quiet")
    refused(ready, opened, "not the chosen one")


def test_the_final_set_stays_closed_for_another_dataset(ready: dict, opened: list[bool]) -> None:
    path = evaluation.ROOT / ready["dataset_folder"] / "manifest.json"
    content = json.loads(path.read_text())
    content["files"]["final/0.npy"]["sha256"] = "0" * 64
    path.write_text(json.dumps(content))
    refused(ready, opened, "does not hold the frozen dataset")


def test_a_final_file_that_changed_is_noticed(ready: dict) -> None:
    dataset = evaluation.ROOT / ready["dataset_folder"]
    path = dataset / "final/1.npy"
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(ValueError, match="not the frozen file"):
        evaluation.read_final(dataset, evaluation.ROOT / ready["dataset_manifest"])


def test_results_survive_a_failed_push(
    ready: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    push: Callable[..., None] = evaluation.Repository._push

    def fail(repository: evaluation.Repository, *options: str) -> None:
        if find_entries(record_of(ready), "gate", gate=7):
            raise evaluation.GitError("no network")
        push(repository, *options)

    monkeypatch.setattr(evaluation.Repository, "_push", fail)
    assert evaluation.final(ready, PretendPrograms(), evaluation.CHOSEN)
    assert "git add docs/record.jsonl docs/final.json" in capsys.readouterr().out
    assert read_record(record_of(ready))[-1]["event"] == "final_finished"
    assert on_github(ready, "final_started")
    assert not on_github(ready, "gate") or not on_github(ready, "final_finished")
    changed = run_git(evaluation.ROOT, "status", "--porcelain").splitlines()
    assert len(changed) == 2


def test_slow_pricers_report_their_progress(capsys: pytest.CaptureFixture[str]) -> None:
    rows = models.random_contracts(10, seed=50)
    rows = labelled(rows, network_greeks(models.random_network(FORM, seed=3), rows))
    programs, labels = PretendPrograms(), measure.labels_of(rows)
    network = np.concatenate((labels, np.ones((len(rows), 1))), axis=1)
    ns = 3 * 240e9 / len(rows)  # three minutes on four cores
    pricer = Pricer("Existing PDE", "200x100")
    line = evaluation.evaluate_rival(programs, pricer, ns, rows, network, network)
    assert [greeks for _, _, greeks in programs.priced] == [False] * 3
    assert "Existing PDE 200x100: 3 of 3" in capsys.readouterr().out
    assert line["contracts"] == len(rows)
    assert line["errors"]["price"]["largest"] == 0.0


def test_a_rebuilt_dataset_is_compared(study: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = evaluation.ROOT / study["dataset_folder"]
    evaluation.prepare_dataset(study)
    (folder / "manifest.json").unlink()
    asked = []

    def pretend(command: list[str], cwd: Path) -> subprocess.CompletedProcess:
        asked.append(command[1:])
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(evaluation.subprocess, "run", pretend)
    with pytest.raises(ValueError, match="could not be rebuilt"):
        evaluation.prepare_dataset(study)
    assert asked[0][1:] == [
        "--output",
        str(folder),
        "--expect",
        str(evaluation.ROOT / study["dataset_manifest"]),
    ]
