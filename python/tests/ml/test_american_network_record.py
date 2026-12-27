"""Tests of what guards task 10B: its record, its data, its configuration, and its scripts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from differentiable_pricing.ml import american_network_data as data_module
from differentiable_pricing.ml import american_network_record as record_module
from differentiable_pricing.ml.american_network import FORMS, weight_count
from differentiable_pricing.ml.american_network_data import (
    CONTRACT,
    LABELS,
    PartitionError,
    read_partition,
)
from differentiable_pricing.ml.american_network_file import read_network
from differentiable_pricing.ml.american_network_record import (
    AlreadyRecordedError,
    RecordError,
    add_entry,
    find_entries,
    locked,
    read_record,
)
from differentiable_pricing.ml.american_network_training import Settings, State

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_american_dataset as dataset_script  # noqa: E402
import measure_american_network as measure  # noqa: E402
import train_american_network as training  # noqa: E402

SPECIFICATION = ROOT / "docs/tasks/active/task-10b-network-inside-the-formula.md"


# --- The record -----------------------------------------------------------------------------------


def test_the_record_keeps_every_entry_in_order(tmp_path: Path) -> None:
    path = tmp_path / "record.jsonl"
    assert read_record(path) == []
    for number in range(3):
        add_entry(path, "attempt_started", {"attempt": number})
    add_entry(path, "attempt_finished", {"attempt": 1, "rmse": 1e-6})
    entries = read_record(path)
    assert [entry["event"] for entry in entries] == ["attempt_started"] * 3 + ["attempt_finished"]
    assert find_entries(path, "attempt_started", attempt=1) == [entries[1]]
    assert find_entries(path, "attempt_finished", attempt=0) == []


@pytest.mark.parametrize("change", ["edit", "remove", "swap", "cut"])
def test_a_changed_record_is_noticed(change: str, tmp_path: Path) -> None:
    path = tmp_path / "record.jsonl"
    for number in range(3):
        add_entry(path, "attempt_started", {"attempt": number})
    lines = path.read_bytes().splitlines(keepends=True)
    if change == "edit":
        lines[1] = lines[1].replace(b'"attempt": 1', b'"attempt": 7')
    elif change == "remove":
        del lines[0]
    elif change == "swap":
        lines[0], lines[1] = lines[1], lines[0]
    else:
        lines[2] = lines[2][:-5]
    path.write_bytes(b"".join(lines))
    with pytest.raises(RecordError):
        read_record(path)
    with pytest.raises(RecordError):
        add_entry(path, "attempt_started", {"attempt": 3})


def test_two_processes_can_add_entries_at_the_same_time(tmp_path: Path) -> None:
    path = tmp_path / "record.jsonl"
    code = (
        "import sys; from pathlib import Path;"
        "from differentiable_pricing.ml.american_network_record import add_entry;"
        "[add_entry(Path(sys.argv[1]), sys.argv[2], {'number': i}) for i in range(30)]"
    )
    writers = [subprocess.Popen([sys.executable, "-c", code, str(path), who]) for who in "ab"]
    assert [writer.wait(timeout=60) for writer in writers] == [0, 0]
    assert len(read_record(path)) == 60
    for who in "ab":
        assert [entry["number"] for entry in find_entries(path, who)] == list(range(30))


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_a_crash_while_writing_leaves_the_record_as_it_was(step, tmp_path, monkeypatch) -> None:
    path = tmp_path / "record.jsonl"
    add_entry(path, "attempt_started", {"attempt": 1})
    before = path.read_bytes()

    def crash(*arguments: object) -> None:
        raise OSError("no space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(record_module.os if step == "fsync" else Path, step, crash)
        with pytest.raises(OSError, match="no space"):
            add_entry(path, "attempt_finished", {"attempt": 1})
    assert path.read_bytes() == before
    add_entry(path, "attempt_finished", {"attempt": 1})
    assert len(read_record(path)) == 2


def test_some_things_are_recorded_only_once(tmp_path: Path) -> None:
    path = tmp_path / "record.jsonl"
    add_entry(path, "holdout", {"partition": "a"}, once={"partition": "a"})
    add_entry(path, "holdout", {"partition": "b"}, once={"partition": "b"})
    with pytest.raises(AlreadyRecordedError):
        add_entry(path, "holdout", {"partition": "a", "reason": "again"}, once={"partition": "a"})
    assert len(read_record(path)) == 2


def test_a_second_process_cannot_work_on_the_same_attempt(tmp_path: Path) -> None:
    with (
        locked(tmp_path, wait=False),
        pytest.raises(RuntimeError, match="another process"),
        locked(tmp_path, wait=False),
    ):
        pass
    with locked(tmp_path, wait=False):  # free again
        pass


def test_the_record_in_the_repository_is_intact() -> None:
    path = ROOT / measure.load_config()["record"]
    entries = read_record(path)
    started = [entry["attempt"] for entry in entries if entry["event"] == "attempt_started"]
    assert len(started) == len(set(started)) <= 12
    second_holdout = [entry for entry in entries if entry.get("partition") == "holdout_2"]
    assert len(second_holdout) <= 1


def test_the_committed_models_are_those_of_the_record() -> None:
    finished = find_entries(ROOT / measure.load_config()["record"], "attempt_finished")
    digests = {entry["attempt"]: entry["model_sha256"] for entry in finished}
    folders = list((ROOT / "cpp/fast/models/american-network-v1-attempts").iterdir())
    assert folders
    for folder in folders:
        manifest = (folder / "model/manifest.txt").read_bytes()
        assert hashlib.sha256(manifest).hexdigest() == digests[int(folder.name[-2:])]
        read_network(folder / "model")  # refuses weights that do not belong to the manifest


# --- The data -------------------------------------------------------------------------------------


@pytest.fixture
def small_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Every partition with three rows, and the manifest that belongs to it."""
    rows = np.zeros(3, dtype=[(name, "<f8") for name in (*CONTRACT, *LABELS)])
    files = {}
    for number, name in enumerate(("train", "validation", "holdout_1", "holdout_2", "final")):
        rows["spot"] = 100.0 + number
        path = tmp_path / "data" / name / "part-0000.npy"
        path.parent.mkdir(parents=True)
        np.save(path, rows)
        files[f"{name}/part-0000.npy"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": files}))
    return tmp_path / "data", manifest


def test_the_final_set_is_never_touched(small_dataset, monkeypatch) -> None:
    folder, manifest = small_dataset

    def refuse(*arguments: object, **options: object) -> None:
        raise AssertionError("a file was opened")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    monkeypatch.setattr(Path, "open", refuse)
    monkeypatch.setattr(Path, "stat", refuse)
    for name in ("final", "final/", "interpolation_test", "train/../final", "*", ""):
        with pytest.raises(PartitionError, match="not open"):
            read_partition(folder, manifest, name)


TOUCHED: list[str] | None = None


def _note_every_file(event: str, arguments: tuple) -> None:
    if TOUCHED is not None and event in ("open", "os.listdir", "os.scandir", "glob.glob"):
        TOUCHED.append(str(arguments[0]))


def test_reading_another_partition_does_not_touch_the_final_set(
    small_dataset, tmp_path, monkeypatch
) -> None:
    """Python reports every file that it opens and every folder that it lists to an audit hook."""
    global TOUCHED
    folder, manifest = small_dataset
    # An audit hook stays for the life of the process, so there is only one.
    if not getattr(sys, "_task_10b_audit_hook", False):
        sys.addaudithook(_note_every_file)
        sys._task_10b_audit_hook = True  # type: ignore[attr-defined]
    seen: list[str] = []
    real_stat = os.stat

    def stat(path: object, *arguments: object, **options: object) -> os.stat_result:
        seen.append(str(path))
        return real_stat(path, *arguments, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "stat", stat)
    try:
        TOUCHED = seen
        read_partition(folder, manifest, "train")
        read_partition(folder, manifest, "validation")
        for name in ("holdout_1", "holdout_2"):
            read_partition(folder, manifest, name, record=tmp_path / "record", reason="a test")
    finally:
        TOUCHED = None
    inside = {Path(name).relative_to(folder).parts[0] for name in seen if str(folder) in name}
    assert inside == {"train", "validation", "holdout_1", "holdout_2"}
    # The whole folder may not be listed either.
    assert str(folder) not in seen


def test_holdouts_are_recorded_before_they_are_read(small_dataset, tmp_path, monkeypatch) -> None:
    folder, manifest = small_dataset
    record = tmp_path / "record.jsonl"
    with pytest.raises(PartitionError, match="must be recorded"):
        read_partition(folder, manifest, "holdout_1", record=record)
    with pytest.raises(PartitionError, match="must be recorded"):
        read_partition(folder, manifest, "holdout_2", reason="gate 6")
    assert read_record(record) == []

    for _ in range(2):
        rows = read_partition(folder, manifest, "holdout_1", record=record, reason="a check")
        assert rows["spot"][0] == 102.0
    assert len(find_entries(record, "holdout", partition="holdout_1")) == 2

    # A crash while reading still uses up the second holdout.
    with monkeypatch.context() as patch:
        patch.setattr(data_module.np, "load", lambda *arguments, **options: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            read_partition(folder, manifest, "holdout_2", record=record, reason="gate 6")
    with pytest.raises(PartitionError, match="already used"):
        read_partition(folder, manifest, "holdout_2", record=record, reason="gate 6")


def test_a_file_that_is_not_the_frozen_one_is_refused(small_dataset) -> None:
    folder, manifest = small_dataset
    assert read_partition(folder, manifest, "train")["spot"][0] == 100.0
    path = folder / "train/part-0000.npy"
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises(PartitionError, match="not the frozen file"):
        read_partition(folder, manifest, "train")


# --- The configuration ----------------------------------------------------------------------------


def test_the_limits_are_those_of_the_specification() -> None:
    config, text = measure.load_config(), SPECIFICATION.read_text()
    table = {
        "Price, RMSE": "price_rmse",
        "Price, 99th percentile": "price_p99",
        "Price, single worst": "price_largest",
        "Delta, RMSE": "delta_rmse",
        "Vega, RMSE": "vega_rmse",
    }
    for title, name in table.items():
        line = re.search(rf"^\| {title} \|(.*)\|(.*)\|$", text, re.MULTILINE)
        assert line is not None
        limits = [float(part.split(",")[0]) for part in line.groups()]
        assert limits == [config["limits"][area][name] for area in ("all", "near_boundary")]
    assert set(config["limits"]["all"]) == set(config["limits"]["near_boundary"])
    assert set(config["limits"]["all"]) == set(table.values())
    assert config["limits"]["formula"] == {
        "price_rmse": 3e-7,
        "price_rmse_near_boundary": 1e-6,
    }
    assert config["limits"]["model_file"] == {"price": 5e-7, "delta": 1e-5, "vega": 1e-4}
    assert config["early_stop"]["price_rmse"] == 1e-5
    assert config["near_boundary"]["contracts"] == 20_000
    assert config["near_boundary"]["most_deviations"] == 0.5


def test_the_checks_are_those_of_the_specification() -> None:
    config = measure.load_config()
    text = " ".join(SPECIFICATION.read_text().split())
    speed, shape = config["speed"], config["shape"]
    assert f"At most {speed['most_nanoseconds'] / 1000:.0f} µs" in text
    assert f"At least {speed['least_speedup']} times as fast as the fastest ALO setting" in text
    assert f"prices at least {speed['contracts']:,} different contracts" in text
    assert f"batches of {speed['batch']} random contracts" in text
    assert speed["rounds"] >= 5
    assert (
        f"{shape['spot_lines']:,} lines in the spot, each with {shape['spot_points']} points "
        f"across the declared moneyness and {shape['points_near_boundary']} more within "
        f"{shape['near_boundary_deviations']} standard deviations of the boundary"
    ) in text
    low, high = shape["volatility"]
    assert (
        f"{shape['volatility_lines']:,} lines in the volatility, each with "
        f"{shape['volatility_points']} points from {low:.0%} to {high:.0%}"
    ) in text
    assert shape["largest_violation"] == 1e-6
    assert f"vega is above {shape['vega_that_must_show']} at both ends" in text
    assert f"scored on {config['weight_edits']['test_contracts']:,} fresh contracts" in text
    seeds = [config[name]["seed"] for name in ("near_boundary", "weight_edits", "speed", "shape")]
    seeds += [config["training"]["seed"] + attempt for attempt in range(13)]
    seeds += [config["dataset_settings"][name]["seed"] for name in ("full", "small")]
    assert len(set(seeds)) == len(seeds)


def test_the_attempts_are_those_of_the_specification() -> None:
    config, text = measure.load_config(), SPECIFICATION.read_text()
    assert [attempt["number"] for attempt in config["attempts"]] == [1, 2, 3, 4]
    for attempt in config["attempts"]:
        assert attempt["form"] in FORMS
        outputs = 1 if attempt["form"] == "premium" else 7
        weights = weight_count((4, *attempt["hidden"], outputs))
        layers, width = len(attempt["hidden"]), attempt["hidden"][0]
        assert re.search(
            rf"^\| {attempt['number']} \| .*{layers} layers of {width} \| {weights:,} \|",
            text,
            re.MULTILINE,
        )


def test_the_training_settings_are_complete() -> None:
    config = measure.load_config()
    settings = training.training_settings(config["training"])
    assert settings.seconds <= 3 * 3600
    names = {field.name for field in fields(Settings)} | {"seed", "hours"}
    assert set(config["training"]) == names - {"seconds"}
    assert training.error_limits(config) == {
        "price": 3e-6,
        "delta": 1e-4,
        "vega": 2e-4,
        "boundary_price": 1e-5,
        "boundary_delta": 3e-4,
    }


# --- The scripts ----------------------------------------------------------------------------------


def options(attempt: int, **given: object) -> argparse.Namespace:
    return argparse.Namespace(
        **{"attempt": attempt, "form": None, "hidden": None, "reason": None, **given}
    )


def test_only_planned_or_described_attempts_can_start() -> None:
    config = measure.load_config()
    first = training.find_attempt(config, options(1))
    assert (first.form, first.hidden) == ("corrects_first_guess", (32, 32))
    described = {"form": "premium", "hidden": [48, 48], "reason": "a reason"}
    assert training.find_attempt(config, options(7, **described)).hidden == (48, 48)
    with pytest.raises(ValueError, match="already describes"):
        training.find_attempt(config, options(2, hidden=[16, 16]))
    with pytest.raises(ValueError, match="needs"):
        training.find_attempt(config, options(7, form="premium", hidden=[48, 48]))
    for number in (0, 9, 13):
        with pytest.raises(ValueError, match="numbers 1 to 8"):
            training.find_attempt(config, options(number, **described))


def test_no_attempt_starts_before_its_turn(tmp_path: Path) -> None:
    config = {"sha256": "abc", "early_stop": {"price_rmse": 1e-5}}
    record = tmp_path / "record.jsonl"
    first, second, third = (
        training.Attempt(number, "premium", (8, 8), "a test") for number in (1, 2, 3)
    )

    def measured(attempt: int, price_rmse: float | str) -> None:
        checks = {"all": {"price_rmse": {"value": price_rmse}}}
        add_entry(record, "gate", {"gate": 3, "attempt": attempt, "checks": checks})

    with pytest.raises(ValueError, match="gate 1"):
        training.check_order(record, first, config)
    add_entry(record, "gate", {"gate": 1, "passed": False, "config_sha256": "abc"})
    add_entry(record, "gate", {"gate": 1, "passed": True, "config_sha256": "another"})
    with pytest.raises(ValueError, match="gate 1"):
        training.check_order(record, first, config)
    add_entry(record, "gate", {"gate": 1, "passed": True, "config_sha256": "abc"})
    training.check_order(record, first, config)
    training.check_order(record, second, config)

    measured(1, 1.1e-5)
    with pytest.raises(ValueError, match="accuracy of attempt 2"):
        training.check_order(record, third, config)
    measured(2, "nan")
    with pytest.raises(ValueError, match="stops here"):
        training.check_order(record, third, config)
    measured(2, 1e-5)
    training.check_order(record, third, config)


def test_an_attempt_can_continue_but_not_change_or_start_twice(tmp_path: Path) -> None:
    record = tmp_path / "record.jsonl"
    attempt = training.Attempt(1, "premium", (8, 8), "a test")
    facts = {
        "attempt": 1,
        "form": "premium",
        "hidden": [8, 8],
        "seed": 5,
        "config_sha256": "abc",
        "code_sha256": "def",
        "training_rows": 10,
    }
    with pytest.raises(ValueError, match="no start"):
        training.start_or_continue(record, attempt, facts, has_state=True)
    training.start_or_continue(record, attempt, facts, has_state=False)
    training.start_or_continue(record, attempt, facts, has_state=True)
    training.start_or_continue(record, attempt, facts, has_state=False)
    for name in ("seed", "code_sha256"):
        with pytest.raises(ValueError, match=f"another {name}"):
            training.start_or_continue(record, attempt, {**facts, name: "new"}, has_state=True)
    add_entry(record, "attempt_finished", {"attempt": 1})
    with pytest.raises(ValueError, match="already finished"):
        training.start_or_continue(record, attempt, facts, has_state=True)
    events = [entry["event"] for entry in read_record(record)]
    assert events == ["attempt_started", *["attempt_continued"] * 2, "attempt_finished"]


def test_a_state_survives_the_disk(tmp_path: Path) -> None:
    import torch

    state = State(torch.arange(3.0), torch.zeros(2, dtype=torch.uint8), 0.5, *torch.ones(2, 3))
    state.history.append({"step": "adam 10", "seconds": 1.5})
    state.best_parameters = torch.ones(3)
    training.save_state(tmp_path / "state.pt", state)
    loaded = training.load_state(tmp_path / "state.pt")
    assert loaded.history == state.history
    assert loaded.damping == state.damping
    assert torch.equal(loaded.best_parameters, state.best_parameters)
    assert [path.name for path in tmp_path.iterdir()] == ["state.pt"]


def test_only_the_record_may_differ_from_the_commit(tmp_path: Path, monkeypatch) -> None:
    def git(*arguments: str) -> None:
        who = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        subprocess.run(["git", *who, *arguments], cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.setattr(measure, "ROOT", tmp_path)
    monkeypatch.setattr(dataset_script, "ROOT", tmp_path)
    config = {"record": "docs/record.jsonl"}
    (tmp_path / "docs").mkdir()
    record, other = tmp_path / "docs/record.jsonl", tmp_path / "code.py"
    git("init")
    other.write_text("1")
    git("add", ".")
    git("commit", "-m", "first")
    commit = measure.require_clean_tree(config)
    assert re.fullmatch("[0-9a-f]{40}", commit)
    for text in ("a", "b"):
        record.write_text(text)
        if text == "b":  # untracked before, and changed now
            assert measure.require_clean_tree(config) == commit
        git("add", ".")
        git("commit", "-m", text)
        commit = measure.require_clean_tree(config)
    record.write_text("c")
    assert measure.require_clean_tree(config) == commit
    other.write_text("2")
    with pytest.raises(SystemExit, match="commit your changes"):
        measure.require_clean_tree(config)


def test_a_boundary_counts_only_where_the_dataset_has_contracts() -> None:
    config = measure.load_config()
    rows = np.zeros(4, dtype=[(name, "<f8") for name in CONTRACT])
    rows["type"] = [0.0, 1.0, 0.0, 0.0]
    rows["spot"], rows["maturity"], rows["volatility"] = 100.0, 1.0, [0.2, 0.2, 0.01, 0.5]
    moved = np.zeros((4, 10))
    moved[:, 0], moved[:, 1] = rows["type"], 100.0
    # The strikes that put the contracts at their boundaries.
    moved[:, 2] = 100.0 / np.exp([-0.6, 0.6, -0.06, -0.71])

    class Canned(measure.Programs):
        def path(self, name: str) -> Path:
            return Path(name)

        def in_parallel(self, work, contracts: np.ndarray) -> np.ndarray:
            return moved

    found = Canned(Path()).boundaries(rows, config)
    np.testing.assert_allclose(found[:2], np.exp(-0.6))  # as unit puts, both are the same
    assert np.isnan(found[2:]).all()  # beyond five deviations, and beyond 0.7


def test_contracts_that_alo_prices_say_nothing_about_a_network() -> None:
    config = measure.load_config()
    rows = np.zeros(6, dtype=[(name, "<f8") for name in (*CONTRACT, *LABELS)])
    rows["spot"], rows["strike"], rows["maturity"], rows["volatility"] = 100.0, 100.0, 1.0, 0.2
    rows["rate"] = 0.05

    class Canned:
        def __init__(self, covered: list[float]) -> None:
            self.covered = iter(covered)

        def move_near_boundary(self, contracts: np.ndarray, config: object) -> np.ndarray:
            return contracts[:4]

        def price(self, method: str, setting: object, contracts: np.ndarray) -> np.ndarray:
            results = np.zeros((len(contracts), 4))
            results[0, 0] = 1.0  # a large error in the first contract
            results[:, 3] = 1.0
            results[0, 3] = next(self.covered)
            return results

    found = measure.measure_accuracy(config, Canned([1.0, 0.0]), Path(), rows)
    assert found["left_to_alo"] == {"all": 0, "near_boundary": 1}
    assert found["near_boundary"]["all"]["contracts"] == 3
    assert found["near_boundary"]["all"]["price"]["largest"] == 0.0
    assert found["all"]["all"]["price"]["largest"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="does not cover"):
        measure.measure_accuracy(config, Canned([0.0, 1.0]), Path(), rows)


def test_errors_are_on_the_scale_of_the_task() -> None:
    rows = np.zeros(4, dtype=[(name, "<f8") for name in (*CONTRACT, *LABELS)])
    rows["spot"], rows["strike"], rows["maturity"] = 50.0, 100.0, 2.0
    rows["dividend_yield"], rows["volatility"] = 0.05, 0.2
    unit = 50.0 * np.exp(-0.1)
    results = np.zeros((4, 4))
    results[:, 0] = np.array([1.0, -1.0, 3.0, 1.0]) * 1e-6 * unit
    results[:, 1] = 1e-4 * np.exp(-0.1)
    results[:, 2] = -2e-4 * unit
    found = measure.summary(measure.errors(rows, results))
    assert found["contracts"] == 4
    assert found["price"]["rmse"] == pytest.approx(np.sqrt(3.0) * 1e-6)
    assert found["price"]["mean_absolute"] == pytest.approx(1.5e-6)
    assert found["price"]["largest"] == pytest.approx(3e-6)
    assert found["price"]["bias"] == pytest.approx(1e-6)
    assert found["delta"]["rmse"] == pytest.approx(1e-4)
    assert found["vega"]["bias"] == pytest.approx(-2e-4)
    checks = measure.compare_with_limits(found, {"price_rmse": 1.7e-6, "price_largest": 3.1e-6})
    assert [check["passed"] for check in checks.values()] == [False, True]


def test_a_missing_result_is_never_a_pass() -> None:
    rows = np.zeros(2, dtype=[(name, "<f8") for name in (*CONTRACT, *LABELS)])
    rows["spot"] = 1.0
    results = np.array([[0.0, 0.0, 0.0, 1.0], [np.nan, np.nan, np.nan, 0.0]])
    found = measure.summary(measure.errors(rows, results))
    checks = measure.compare_with_limits(found, {"price_rmse": 1.0, "delta_rmse": 1.0})
    assert not any(check["passed"] for check in checks.values())
    # It can still be written down.
    text = json.dumps(measure.writable({"checks": [checks]}), allow_nan=False)
    assert json.loads(text)["checks"][0]["price_rmse"]["value"] == "nan"


def test_every_contract_is_in_one_group_of_each_kind() -> None:
    generator = np.random.default_rng(1)
    rows = np.zeros(500, dtype=[(name, "<f8") for name in (*CONTRACT, *LABELS)])
    rows["type"] = generator.integers(0, 2, 500)
    rows["spot"], rows["strike"] = 100.0, 100.0 * np.exp(generator.uniform(-0.3, 0.3, 500))
    rows["maturity"] = np.exp(generator.uniform(np.log(0.003), np.log(3.0), 500))
    rows["rate"] = generator.uniform(-0.01, 0.08, 500)
    rows["volatility"] = generator.uniform(0.05, 0.8, 500)
    rows["price"] = np.maximum(
        np.where(rows["type"] == 1.0, 1.0, -1.0) * (100.0 - rows["strike"]), 0
    )
    for parts in measure.groups(rows).values():
        assert (np.sum(list(parts.values()), axis=0) == 1).all()
        assert all(chosen.any() for chosen in parts.values())
