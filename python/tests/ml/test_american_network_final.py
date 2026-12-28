"""Tests of the last steps of task 10B: the choice, the second holdout, and the final evaluation.

They use a dataset, a network, and a copy of GitHub that exist only in the folder of the test.
"""

from __future__ import annotations

import hashlib
import io
import json
import signal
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
    record: Path,
    attempt: int,
    ns: float,
    rmse: float,
    comparison: str = "one",
    old_gate: int | None = None,
    **failed: bool,
) -> str:
    """The entries of a finished attempt, and the digest of its made-up model.

    ``old_gate`` was measured before the pricer changed.
    """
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
        entry["commit"] = "old" if gate == old_gate else "today"
        add_entry(record, "gate", entry | {"comparison_sha256": comparison})
    return model


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    changed = {"old": ["cpp/fast/src/network.cpp"], "today": []}
    monkeypatch.setattr(measure, "changed_since", changed.__getitem__)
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


@pytest.mark.parametrize("gate", [3, 4, 5])
def test_a_choice_needs_results_about_todays_pricer(
    gate: int, config: dict, tmp_path: Path
) -> None:
    record = tmp_path / "record.jsonl"
    passed_gates(record, 1, ns=600.0, rmse=5e-7)
    passed_gates(record, 2, ns=900.0, rmse=5e-7, old_gate=gate)
    with pytest.raises(ValueError, match=rf"network\.cpp changed since gate {gate} of attempt 2"):
        measure.choose_network(config)


# --- A study that is ready for its last steps -----------------------------------------------------


class PretendPrograms:
    """Stands in for the C++ programs. Every method is right except for a small, known error."""

    def __init__(self, error: float = 1e-6, broken: str = "") -> None:
        self.digests = {"dp_price": "abc"}
        self.error = error
        self.broken = broken
        self.priced: list[tuple[str, int, bool]] = []

    def path(self, name: str) -> None:
        return None

    def move_near_boundary(self, rows: np.ndarray, config: dict) -> np.ndarray:
        return rows[: len(rows) // 2]

    def price(
        self, method: str, setting: object, rows: np.ndarray, *, greeks: bool = True
    ) -> np.ndarray:
        self.priced.append((method, len(rows), greeks))
        if method == self.broken:
            raise subprocess.CalledProcessError(1, "dp_price")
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
    (clone / "cpp/fast/src").mkdir(parents=True)
    (clone / "cpp/fast/src/network.cpp").write_text("// the pricer\n")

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

    commit_all(clone, "the pricer")
    models.write_test_model(FORM, clone / "artifacts/study/attempt-02/model")
    record = clone / config["record"]
    model = measure.about_network(config, 2)["model_sha256"]
    add_entry(record, "attempt_finished", {"attempt": 2, "model_sha256": model})
    made = {"passed": True, "config_sha256": config["sha256"], "commit": head(clone)}
    add_entry(record, "gate", {"gate": 1, **made})
    checks = {
        3: {"all": {"price_rmse": {"value": 1e-6}}},
        4: {"random: ns for one price": {"value": 600.0}},
    }
    comparison = clone / "artifacts/study/speed.json"
    comparison.write_text('{"networks": []}\n')
    speed = {"comparison": comparison.name}
    speed["comparison_sha256"] = measure.digest(comparison.read_bytes())
    for gate in (2, 3, 4, 5):
        entry = {"gate": gate, "attempt": 2, "model_sha256": model, **speed}
        add_entry(record, "gate", {**entry, **made, "checks": checks.get(gate, {})})
    commit_all(clone, "gates 1 to 5")
    run_git(clone, "push", "--quiet", "--set-upstream", "origin", "HEAD")
    return config


def head(clone: Path) -> str:
    return run_git(clone, "rev-parse", "HEAD")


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


def use_second_holdout(study: dict, programs: PretendPrograms) -> bool:
    return measure.use_holdout(study, programs, head(measure.ROOT), "holdout_2", None)


def add_gate(study: dict, gate: int, *, passed: bool) -> None:
    """A later result of a gate for the chosen model."""
    choice = find_entries(record_of(study), "choice")[0]
    entry = {"gate": gate, "passed": passed, "config_sha256": study["sha256"]}
    if gate > 1:
        entry["model_sha256"] = choice["model_sha256"]
    add_entry(record_of(study), "gate", {**entry, "commit": head(measure.ROOT)})


# --- The second holdout ---------------------------------------------------------------------------


def test_the_second_holdout_is_for_the_chosen_network_and_only_once(study: dict) -> None:
    programs = PretendPrograms()
    with pytest.raises(ValueError, match="first choose"):
        use_second_holdout(study, programs)
    measure.choose(study, "a commit")
    assert use_second_holdout(study, programs)
    with pytest.raises(ValueError, match="already made"):
        measure.choose(study, "a commit")
    choice = find_entries(record_of(study), "choice")[0]
    result = measure.last_result(study, 6, choice["model_sha256"])
    assert result is not None and result["passed"]
    assert result["checks"]["all"]["price_rmse"]["value"] == pytest.approx(1e-6)
    with pytest.raises(PartitionError, match="already used"):
        use_second_holdout(study, programs)


def test_the_closest_rivals_in_gate_4_are_in_the_final_evaluation(study: dict) -> None:
    before = evaluation.other_pricers()
    assert Pricer("Improved ALO", "6/3/8/15") not in before
    rivals = {
        "random: price": {"ALO": {"method": "Improved ALO", "setting": "6/3/8/15"}},
        "near_boundary: price": {"ALO": {"method": "ALO", "setting": "7/4/8/16"}},
        "random: price, delta, and vega": {"ALO": None},
    }
    path = measure.ROOT / measure.SPEED
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"networks": [{"attempt": 2, "rivals": rivals}]}))
    after = evaluation.other_pricers()
    assert set(after) - set(before) == {Pricer("Improved ALO", "6/3/8/15")}


def test_the_choice_keeps_the_speed_comparison_behind_it(study: dict) -> None:
    comparison = measure.ROOT / "artifacts/study/speed.json"
    before = comparison.read_bytes()
    comparison.write_text("other times\n")
    with pytest.raises(ValueError, match="not the recorded one"):
        measure.choose(study, "a commit")
    assert not find_entries(record_of(study), "choice") and not measure.CHOSEN.exists()
    comparison.write_bytes(before)
    measure.choose(study, "a commit")
    assert (measure.ROOT / measure.SPEED).read_bytes() == before
    assert (measure.CHOSEN / "manifest.txt").exists()


def test_nothing_opens_the_second_holdout_too_early(
    study: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    measure.choose(study, "a commit")

    def refused(match: str, programs: PretendPrograms | None = None) -> None:
        with pytest.raises((ValueError, subprocess.CalledProcessError), match=match):
            use_second_holdout(study, programs or PretendPrograms())
        assert not find_entries(record_of(study), "holdout")

    refused("returned non-zero", PretendPrograms(broken="Network"))
    add_gate(study, 4, passed=False)
    refused("gate 4 has not passed")
    add_gate(study, 4, passed=True)
    source = measure.ROOT / "cpp/fast/src/network.cpp"
    source.write_text("// another pricer\n")
    refused(r"network\.cpp changed since gate 1")
    source.write_text("// the pricer\n")
    manifest = measure.ROOT / study["dataset_folder"] / "manifest.json"
    content = manifest.read_text()
    manifest.write_text('{"files": {}}')
    refused("does not hold the frozen dataset")
    manifest.unlink()
    refused("the dataset is not in")
    manifest.write_text(content)
    models.write_test_model("whole_boundary", measure.CHOSEN)
    refused("not the chosen one")


def test_a_gate_belongs_to_a_commit_that_can_be_compared(study: dict) -> None:
    first = head(measure.ROOT)
    assert measure.changed_since(first) == []
    (measure.ROOT / "cpp/fast/src/network.cpp").write_text("// another pricer\n")
    assert measure.changed_since(first) == ["cpp/fast/src/network.cpp"]
    with pytest.raises(ValueError, match="is not here"):
        measure.changed_since("0" * 40)


def test_the_first_holdout_is_logged_and_can_be_used_again(study: dict) -> None:
    assert not measure.use_holdout(study, PretendPrograms(error=4e-6), "x", "holdout_1", 2)
    assert measure.use_holdout(study, PretendPrograms(), "x", "holdout_1", 2)
    events = [entry["event"] for entry in read_record(record_of(study))[-4:]]
    assert events == ["holdout", "holdout_result"] * 2


# --- The final evaluation -------------------------------------------------------------------------


@pytest.fixture
def ready(study: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The same study after gate 6, with an owner at the terminal who types FINAL."""
    measure.choose(study, "a commit")
    assert use_second_holdout(study, PretendPrograms())
    commit_all(evaluation.ROOT, "gate 6")
    run_git(evaluation.ROOT, "push", "--quiet")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda text: "FINAL")
    monkeypatch.setattr(evaluation, "REHEARSAL_CONTRACTS", 24)
    monkeypatch.setattr(evaluation, "WAITS", (0.0,))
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


def evaluate(study: dict, programs: PretendPrograms | None = None) -> bool:
    return evaluation.final(study, programs or PretendPrograms(), evaluation.CHOSEN)


def test_the_final_evaluation_from_start_to_end(ready: dict, opened: list[bool]) -> None:
    assert evaluate(ready)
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
    files = json.loads((evaluation.ROOT / ready["dataset_manifest"]).read_text())["files"]
    count = sum(file["rows"] for name, file in files.items() if name.startswith("final"))
    assert report["contracts"] == count
    assert report["changed_since_the_start"] == []
    assert set(report["all"]) >= {
        "network against reference",
        "network against labels",
        "labels against reference",
    }
    assert report["checks"]["price_rmse"]["value"] == pytest.approx(1e-6)
    assert report["near_boundary"]["network against reference"]["all"]["contracts"] == count // 2
    rivals = {Pricer(line["method"], line["setting"]): line for line in report["rivals"]}
    assert set(rivals) == set(evaluation.other_pricers())
    assert len(rivals) == 40 + 12 + 4  # the baselines, the tables, and settings of ALO
    assert set(rivals[Pricer("Existing PDE", "200x100")]["errors"]) == {"price"}
    assert rivals[Pricer("Vectorized tree", "64")]["contracts"] == count // 2
    assert rivals[Pricer("ALO", "5/2/8/16")]["network_price_rmse"] == pytest.approx(1e-6)

    # The same command shows the same result. It opens, prices, and records nothing.
    programs, before = PretendPrograms(), record.read_bytes()
    assert evaluate(ready, programs)
    assert opened == [True]
    assert programs.priced == []
    assert record.read_bytes() == before
    assert evaluation.REPORT.read_bytes() == content


def test_a_network_that_is_not_accurate_enough_fails(ready: dict) -> None:
    class Worse(PretendPrograms):
        def price(self, method: str, setting: object, rows: np.ndarray, **more: bool) -> np.ndarray:
            self.error = 4e-6 if on_github(ready, "final_started") else 1e-6
            return super().price(method, setting, rows, **more)

    assert not evaluate(ready, Worse())
    gate = find_entries(record_of(ready), "gate", gate=7)[0]
    assert not gate["passed"]
    assert not gate["checks"]["price_rmse"]["passed"]
    assert on_github(ready, "final_finished")


def refused(study: dict, opened: list[bool], match: str) -> None:
    """The evaluation stops before it opens the final set or records anything."""
    before = record_of(study).read_bytes()
    with pytest.raises((ValueError, evaluation.GitError), match=match):
        evaluate(study)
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


@pytest.mark.parametrize("gate", [1, 2, 3, 4, 5, 6])
def test_the_final_set_stays_closed_if_a_gate_failed_later(
    gate: int, ready: dict, opened: list[bool]
) -> None:
    add_gate(ready, gate, passed=False)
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
    (clone / "cpp/fast/src/network.cpp").write_text("// another pricer\n")
    commit_all(clone, "another pricer")
    run_git(clone, "push", "--quiet")
    refused(ready, opened, "changed since gate 1")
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


def test_nobody_can_start_again_in_another_clone_or_branch(
    ready: dict, opened: list[bool], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clone = evaluation.ROOT
    run_git(clone, "push", "--quiet", "origin", "HEAD:refs/heads/other")
    assert evaluate(ready)
    del opened[:]
    # Another machine has the start in its record but not the files that the evaluation left behind.
    state = clone / ready["output"] / "final/run/start.json"
    state.rename(tmp_path / "start.json")
    refused(ready, opened, "works only once")
    # The other branch does not have it at all.
    run_git(clone, "fetch", "--quiet")
    run_git(clone, "checkout", "--quiet", "-b", "other", "--track", "origin/other")
    assert not find_entries(record_of(ready), "final_started")
    refused(ready, opened, "works only once")


def fail_to_push(monkeypatch: pytest.MonkeyPatch, *, arrives: bool, after: int = 0) -> list[int]:
    """From push number ``after`` on, pushing reports an error, although the commit may arrive."""
    push: Callable[..., None] = evaluation.Repository._push
    count = [0]

    def fail(repository: evaluation.Repository, *options: str) -> None:
        if "--dry-run" in options:
            return
        count[0] += 1
        if count[0] <= after:
            push(repository, *options)
            return
        if arrives:
            push(repository, *options)
        raise evaluation.GitError("no connection")

    monkeypatch.setattr(evaluation.Repository, "_push", fail)
    return count


def test_a_start_that_does_not_reach_github_opens_nothing(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        fail_to_push(patch, arrives=False)
        with pytest.raises(evaluation.GitError, match="no connection"):
            evaluate(ready)
    assert opened == []
    assert not on_github(ready, "final_started")
    # The same command goes on from there. Nobody has to answer again.
    monkeypatch.setattr("builtins.input", lambda text: 1 / 0)
    assert evaluate(ready)
    assert opened == [True]
    assert len(find_entries(record_of(ready), "final_started")) == 1
    assert on_github(ready, "final_finished")


def test_an_error_after_a_push_that_arrived_changes_nothing(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    count = fail_to_push(monkeypatch, arrives=True)
    assert evaluate(ready)
    assert count == [3]
    assert opened == [True]
    assert on_github(ready, "final_finished")


def test_results_survive_when_github_cannot_be_reached(
    ready: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with monkeypatch.context() as patch:
        fail_to_push(patch, arrives=False, after=1)
        with pytest.raises(evaluation.GitError, match="no connection"):
            evaluate(ready)
    assert "The verdict is only on this machine so far" in capsys.readouterr().out
    assert read_record(record_of(ready))[-1]["event"] == "final_finished"
    assert not on_github(ready, "final_finished")
    # Somebody else pushes before the second try.
    other = evaluation.ROOT.parent / "other"
    run_git(evaluation.ROOT.parent, "clone", "--quiet", "github", str(other))
    for name, value in (("user.name", "Test"), ("user.email", "test@example.com")):
        run_git(other, "config", name, value)
    (other / "docs/note.txt").write_text("new")
    commit_all(other, "a note")
    run_git(other, "push", "--quiet")
    with pytest.raises(evaluation.GitError, match="push failed"):
        evaluate(ready)
    run_git(evaluation.ROOT, "pull", "--quiet", "--no-rebase", "--no-edit")
    programs = PretendPrograms()
    assert evaluate(ready, programs)
    assert programs.priced == []
    assert on_github(ready, "final_finished")


def test_an_evaluation_that_stops_goes_on_later(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Stops(PretendPrograms):
        """Somebody presses Ctrl-C while the tenth pricer after the start is at work."""

        def price(self, method: str, setting: object, rows: np.ndarray, **more: bool) -> np.ndarray:
            if len([line for line in self.priced if line[1] != 24 and line[1] != 12]) == 10:
                raise KeyboardInterrupt
            return super().price(method, setting, rows, **more)

    with pytest.raises(KeyboardInterrupt):
        evaluate(ready, Stops())
    assert on_github(ready, "gate")
    assert not find_entries(record_of(ready), "final_finished")
    programs = PretendPrograms()
    assert evaluate(ready, programs)
    assert opened == [True]
    assert "Network" not in {method for method, _, _ in programs.priced}
    report = json.loads(evaluation.REPORT.read_bytes())
    assert 0 < len(programs.priced) < len(report["rivals"]) == 56


def test_a_missing_final_file_can_be_replaced(ready: dict, opened: list[bool]) -> None:
    path = evaluation.ROOT / ready["dataset_folder"] / "final/1.npy"
    content = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        evaluate(ready)
    path.write_bytes(content[:-1] + b"x")
    with pytest.raises(ValueError, match="not the frozen file"):
        evaluate(ready)
    assert not find_entries(record_of(ready), "gate", gate=7)
    path.write_bytes(content)
    assert evaluate(ready)
    assert opened == [True, True, True]


def test_a_changed_model_cannot_go_on(ready: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patch:
        fail_to_push(patch, arrives=False)
        with pytest.raises(evaluation.GitError):
            evaluate(ready)
    models.write_test_model("whole_boundary", evaluation.CHOSEN)
    with pytest.raises(ValueError, match="the model has changed"):
        evaluate(ready)


def stop_before_opening(study: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Starts the evaluation without a connection, so the start is only on this machine."""
    with monkeypatch.context() as patch:
        fail_to_push(patch, arrives=False)
        with pytest.raises(evaluation.GitError, match="no connection"):
            evaluate(study)


def test_changed_code_cannot_go_on(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = evaluation.ROOT / "cpp/fast/src"
    (source / "table.cpp").write_text("// a table that stays the same\n")
    commit_all(evaluation.ROOT, "a table")
    run_git(evaluation.ROOT, "push", "--quiet")
    monkeypatch.setattr(measure, "changed_since", lambda commit: [])
    stop_before_opening(ready, monkeypatch)
    (source / "network.cpp").write_text("another pricer")
    (source / "new.cpp").write_text("more of it")
    (source / "table.cpp").rename(source / "renamed.cpp")
    commit_all(evaluation.ROOT, "a change")
    with pytest.raises(ValueError, match="changed since the final evaluation") as error:
        evaluate(ready)
    for name in ("network.cpp", "new.cpp", "renamed.cpp", "table.cpp"):
        assert f"cpp/fast/src/{name}" in str(error.value)
    assert opened == []
    advice = str(error.value).split("back: git ")[1].split()
    run_git(evaluation.ROOT, *advice)
    assert {path.name for path in source.iterdir()} == {"network.cpp", "table.cpp"}
    assert evaluate(ready)
    assert opened == [True]


def test_a_repair_after_a_stop_is_in_the_report(
    ready: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop_before_opening(ready, monkeypatch)
    script = evaluation.ROOT / "scripts/evaluate.py"
    script.parent.mkdir()
    script.write_text("# a repair\n")
    commit_all(evaluation.ROOT, "a repair")
    assert evaluate(ready)
    report = json.loads(evaluation.REPORT.read_bytes())
    assert report["changed_since_the_start"] == ["scripts/evaluate.py"]


def test_a_start_elsewhere_in_the_meantime_keeps_the_final_set_closed(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    stop_before_opening(ready, monkeypatch)
    monkeypatch.setattr(evaluation, "Programs", lambda folder: PretendPrograms())
    other = evaluation.ROOT.parent / "other"
    run_git(evaluation.ROOT.parent, "clone", "--quiet", "github", str(other))
    for name, value in (("user.name", "Test"), ("user.email", "test@example.com")):
        run_git(other, "config", name, value)
    run_git(other, "checkout", "--quiet", "-b", "elsewhere")
    record = other / record_of(ready).relative_to(evaluation.ROOT)
    add_entry(record, "final_started", {"attempt": 1})
    commit_all(other, "a start on another branch")
    run_git(other, "push", "--quiet", "origin", "elsewhere")
    with pytest.raises(SystemExit) as end:
        evaluation.main(["--final"])
    assert "works only once" in str(end.value)
    assert evaluation.GO_ON not in str(end.value)
    assert opened == []


def test_a_second_start_waits_for_nothing_and_changes_nothing(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    stop_before_opening(ready, monkeypatch)
    monkeypatch.setattr(evaluation, "Programs", lambda folder: PretendPrograms())
    before = record_of(ready).read_bytes()
    with (
        evaluation.only_one(evaluation.ROOT / ready["output"] / "final/run"),
        pytest.raises(SystemExit) as end,
    ):
        evaluation.main(["--final"])
    assert "still running on this machine" in str(end.value)
    assert evaluation.GO_ON not in str(end.value)
    assert record_of(ready).read_bytes() == before
    assert opened == []
    assert evaluate(ready)


@pytest.mark.parametrize("code", [-signal.SIGKILL, -signal.SIGINT])
def test_a_pricer_that_is_stopped_gets_another_try(
    ready: dict, opened: list[bool], code: int
) -> None:
    class Stopped(PretendPrograms):
        def price(self, method: str, setting: object, rows: np.ndarray, **more: bool) -> np.ndarray:
            if method == "Existing PDE" and on_github(ready, "final_started"):
                raise subprocess.CalledProcessError(code, "dp_price")
            return super().price(method, setting, rows, **more)

    with pytest.raises(subprocess.CalledProcessError):
        evaluate(ready, Stopped())
    assert not find_entries(record_of(ready), "final_finished")
    assert evaluate(ready)
    assert opened == [True]
    assert not [
        line for line in json.loads(evaluation.REPORT.read_bytes())["rivals"] if "failed" in line
    ]


def test_a_pricer_that_breaks_is_listed(ready: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    class Breaks(PretendPrograms):
        def price(self, method: str, setting: object, rows: np.ndarray, **more: bool) -> np.ndarray:
            self.broken = "Existing PDE" if on_github(ready, "final_started") else ""
            return super().price(method, setting, rows, **more)

    with pytest.raises(ValueError, match="not every pricer works"):
        evaluation.rehearse(ready, PretendPrograms(broken="QD+"), evaluation.CHOSEN, 24)
    assert evaluate(ready, Breaks())
    lines = json.loads(evaluation.REPORT.read_bytes())["rivals"]
    assert len(lines) == 56
    failed = {line["method"] for line in lines if "failed" in line}
    assert failed == {"Existing PDE"}


def test_the_command_says_what_to_do_after_an_error(
    ready: dict, opened: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation, "Programs", lambda folder: PretendPrograms())
    with monkeypatch.context() as patch:
        patch.setattr("builtins.input", lambda text: "no")
        with pytest.raises(SystemExit) as end:
            evaluation.main(["--final"])
    assert "stays closed" in str(end.value)
    assert evaluation.GO_ON not in str(end.value)
    with monkeypatch.context() as patch:
        fail_to_push(patch, arrives=False)
        with pytest.raises(SystemExit) as end:
            evaluation.main(["--final"])
    assert evaluation.GO_ON in str(end.value)
    evaluation.main(["--final"])
    evaluation.main(["--rehearse"])
    assert opened == [True]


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
    assert (line["contracts"], line["gave_no_number"]) == (len(rows), 0)
    assert line["errors"]["price"]["largest"] == 0.0


def test_a_missing_number_is_counted() -> None:
    rows = models.random_contracts(10, seed=50)
    rows = labelled(rows, network_greeks(models.random_network(FORM, seed=3), rows))

    class Incomplete(PretendPrograms):
        def price(self, method: str, setting: object, rows: np.ndarray, **more: bool) -> np.ndarray:
            results = super().price(method, setting, rows, **more)
            results[3, 0] = np.nan
            return results

    exact = np.concatenate((measure.labels_of(rows), np.ones((len(rows), 1))), axis=1)
    pricer = Pricer("Existing PDE", "50x25")
    line = evaluation.evaluate_rival(Incomplete(), pricer, 1e3, rows, exact, exact)
    assert (line["contracts"], line["gave_no_number"]) == (len(rows) - 1, 1)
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
