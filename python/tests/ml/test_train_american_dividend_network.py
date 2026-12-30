"""Tests of the script that trains the networks for cash dividends, and of its configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import fields, replace
from pathlib import Path

import american_dividend_models as models
import numpy as np
import pytest
import torch
from differentiable_pricing.ml import american_dividend_network as correction
from differentiable_pricing.ml import american_dividend_plain as plain
from differentiable_pricing.ml.american_dividend_training import Settings, State
from differentiable_pricing.ml.american_network_record import add_entry, find_entries, read_record

import american_dividend_config as settings  # isort: skip  # its folder comes from the models
import train_american_dividend_network as training  # isort: skip

SPECIFICATION = models.ROOT / "docs/tasks/active/task-10c-cash-dividends.md"
CONFIG = settings.load_networks()


# --- The configuration ----------------------------------------------------------------------------


def test_the_limits_are_those_of_the_specification() -> None:
    text = SPECIFICATION.read_text()
    table = {
        "Price, RMSE": "price_rmse",
        "Price, 99th percentile": "price_p99",
        "Price, largest in the sample": "price_largest",
        "Delta, RMSE": "delta_rmse",
        "Gamma, as the change of delta for a move of 1%, RMSE": "gamma_rmse",
        "Vega, RMSE": "vega_rmse",
        "Theta, per day, RMSE": "theta_rmse",
        "Rho, per percentage point, RMSE": "rho_rmse",
    }
    everywhere, near = CONFIG["limits"]["all"], CONFIG["limits"]["near_boundary"]
    assert set(everywhere) == set(table.values())
    for title, name in table.items():
        line = re.search(rf"^\| {re.escape(title)} \|(.*)\|(.*)\|$", text, re.MULTILINE)
        assert line is not None
        first, second = (part.split(",")[0].strip() for part in line.groups())
        assert float(first) == everywhere[name]
        assert (second == "reported") if name not in near else (float(second) == near[name])
    assert set(near) < set(everywhere)

    # Gate 3 has the tolerances of step 2 for the first three, and a tenth of the limit for others.
    tolerances = {"price": 5e-7, "delta": 1e-5, "vega": 1e-4}
    tolerances |= {name: 0.1 * everywhere[f"{name}_rmse"] for name in ("gamma", "theta", "rho")}
    assert CONFIG["limits"]["model_file"] == pytest.approx(tolerances)
    percent = re.search(r"They may disagree for at\s+most ([\d.]+)% of the puts", text)
    assert percent, "the specification does not say how many puts may be left out for gamma"
    assert CONFIG["limits"]["exercise"] == {"most_disagree": float(percent[1]) / 100}
    assert CONFIG["greeks"]["share_of_limit"] == 0.1
    assert f"On {CONFIG['greeks']['puts']:,} random" in " ".join(text.split())
    assert f"a price RMSE of {CONFIG['early_stop']['price_rmse']:.0e}".replace("e-0", "e-") in text


def test_the_attempts_are_those_of_the_specification() -> None:
    text = SPECIFICATION.read_text()
    assert [attempt["number"] for attempt in CONFIG["attempts"]] == [1, 2, 3, 4]
    for planned in CONFIG["attempts"]:
        attempt = training.find_attempt(CONFIG, options(planned["number"]))
        design = training.design_of(attempt, models.pricer(), models.labelled(40, seed=3), 0.1)
        assert re.search(rf"^\| {attempt.number} \| .* \| {design.weights:,} \|", text, re.M)
        weights = design.first_weights(torch.Generator().manual_seed(1))
        assert weights.shape == design.to_file(weights).shape == (design.weights,)
        # Only a network with a boundary can have a boundary that ripples.
        assert design.penalty.shape == weights.shape
        assert bool(design.penalty.any()) == (attempt.form == correction.FORM)


def test_the_training_settings_are_complete() -> None:
    goal, found = training.goal_and_settings(CONFIG)
    assert (goal.price, goal.delta) == (3e-6, 1e-4)
    assert found.seconds < 2 * 3600
    names = {field.name for field in fields(Settings)} | {"seed", "hours", "outlier", "smoothness"}
    assert set(CONFIG["training"]) == names - {"seconds"}


def test_every_seed_is_used_once() -> None:
    seeds = [CONFIG["greeks"]["seed"], CONFIG["problems_settings"]["label_check"]["seed"]]
    seeds += [CONFIG["dataset_config_settings"][name]["seed"] for name in ("full", "small")]
    seeds += [CONFIG["training"]["seed"] + number for number in range(1, training.ATTEMPTS + 1)]
    assert len(set(seeds)) == len(seeds)


# --- What guards a run ----------------------------------------------------------------------------


def options(attempt: int, **given: object) -> argparse.Namespace:
    return argparse.Namespace(
        **{"attempt": attempt, "form": None, "widths": None, "reason": None, **given}
    )


def test_only_planned_or_described_attempts_can_start() -> None:
    first = training.find_attempt(CONFIG, options(1))
    assert (first.form, first.widths) == (correction.FORM, (32,))
    described = {"form": correction.FORM, "widths": [48], "reason": "a reason"}
    assert training.find_attempt(CONFIG, options(5, **described)).widths == (48,)
    with pytest.raises(ValueError, match="already describes"):
        training.find_attempt(CONFIG, options(2, widths=[96]))
    with pytest.raises(ValueError, match="needs"):
        training.find_attempt(CONFIG, options(7, form=correction.FORM, widths=[48]))
    for number in (0, 11):
        with pytest.raises(ValueError, match="numbers 1 to 10"):
            training.find_attempt(CONFIG, options(number, **described))
    # The C++ pricer has only some widths.
    for form, widths in (
        *((correction.FORM, widths) for widths in ([40], [48, 48], [0])),
        *((plain.FORM, widths) for widths in ([32], [32, 0], [32, 38, 1])),
        ("another form", [48]),
    ):
        with pytest.raises(ValueError, match="there is no"):
            training.find_attempt(CONFIG, options(5, form=form, widths=widths, reason="a reason"))


def test_no_attempt_starts_before_its_turn(tmp_path: Path) -> None:
    record = tmp_path / "record.jsonl"
    config = {**CONFIG, "problems_sha256": "abc"}
    first, fifth = (training.Attempt(number, correction.FORM, (32,), "a test") for number in (1, 5))
    add_entry(record, "gate", {"gate": 1, "passed": True, "config_sha256": "abc"})
    add_entry(record, "gate", {"gate": 2, "passed": False, "config_sha256": "abc"})
    add_entry(record, "gate", {"gate": 2, "passed": True, "config_sha256": "another"})
    with pytest.raises(ValueError, match="gate 2"):
        training.check_order(record, first, config)
    add_entry(record, "gate", {"gate": 2, "passed": True, "config_sha256": "abc"})
    training.check_order(record, first, config)

    def finish(attempt: int, price_rmse: float) -> None:
        entry = {"attempt": attempt, "validation_price_rmse": price_rmse}
        add_entry(record, "attempt_finished", entry)

    for number in (1, 2, 4):
        finish(number, 6.1e-6)
    with pytest.raises(ValueError, match="first finish attempt 3"):
        training.check_order(record, fifth, config)
    finish(3, 6.1e-6)
    with pytest.raises(ValueError, match="stops here"):
        training.check_order(record, fifth, config)
    # The gates of the committed record have passed.
    training.check_order(models.ROOT / CONFIG["record"], first, CONFIG)


def test_one_accurate_attempt_is_enough_to_go_on(tmp_path: Path) -> None:
    record = tmp_path / "record.jsonl"
    for gate in (1, 2):
        about = {"gate": gate, "passed": True, "config_sha256": CONFIG["problems_sha256"]}
        add_entry(record, "gate", about)
    for number, price_rmse in enumerate((1e-3, 6e-6, 1e-3, 1e-3), 1):
        entry = {"attempt": number, "validation_price_rmse": price_rmse}
        add_entry(record, "attempt_finished", entry)
    fifth = training.Attempt(5, correction.FORM, (48,), "a test")
    training.check_order(record, fifth, CONFIG)


FACTS = {
    "attempt": 1,
    "form": correction.FORM,
    "widths": [32],
    "seed": 5,
    "config_sha256": "abc",
    "code_sha256": "def",
    "dataset_sha256": "ghi",
    "training_rows": 10,
}


def test_an_attempt_can_continue_but_not_change_or_start_twice(tmp_path: Path) -> None:
    record, facts = tmp_path / "record.jsonl", FACTS
    attempt = training.Attempt(1, correction.FORM, (32,), "a test")
    with pytest.raises(ValueError, match="no start"):
        training.start_or_continue(record, attempt, facts, saved_step=3)
    training.start_or_continue(record, attempt, facts, saved_step=None)
    training.start_or_continue(record, attempt, facts, saved_step=3)
    training.start_or_continue(record, attempt, facts, saved_step=None)
    for name in ("seed", "config_sha256", "training_rows"):
        changed = {**facts, name: "new"}
        with pytest.raises(ValueError, match=f"another {name}"):
            training.start_or_continue(record, attempt, changed, saved_step=3, corrected="this")
    # All attempts have the same dataset.
    second = training.Attempt(2, correction.FORM, (48,), "a test")
    other = {**facts, "attempt": 2, "dataset_sha256": "new"}
    with pytest.raises(ValueError, match="attempt 1 had another dataset"):
        training.start_or_continue(record, second, other, saved_step=None)
    add_entry(record, "attempt_finished", {"attempt": 1})
    with pytest.raises(ValueError, match="already finished"):
        training.start_or_continue(record, attempt, facts, saved_step=3)
    events = [entry["event"] for entry in read_record(record)]
    assert events == ["attempt_started", *["attempt_continued"] * 2, "attempt_finished"]


def test_the_record_shows_what_was_corrected_in_the_code_of_an_attempt(tmp_path: Path) -> None:
    record = tmp_path / "record.jsonl"
    attempt = training.Attempt(1, correction.FORM, (32,), "a test")

    def go_on(code: str, corrected: str | None, saved_step: int | None = 12) -> None:
        facts = {**FACTS, "code_sha256": code}
        training.start_or_continue(
            record, attempt, facts, saved_step=saved_step, corrected=corrected
        )

    go_on("first", None, None)
    with pytest.raises(ValueError, match="attempt 1 had other code"):
        go_on("second", None)
    go_on("second", "it divided by zero", None)
    go_on("second", "it divided by zero")  # another machine goes on with the same version
    with pytest.raises(ValueError, match="attempt 1 had other code"):
        go_on("first", None)  # an older version
    go_on("third", "it needed too much memory")
    found = [(each.get("how"), each.get("corrected")) for each in read_record(record)]
    assert found == [
        (None, None),
        ("from the beginning, because there was no saved state", "it divided by zero"),
        ("from its saved state after step 12", None),
        ("from its saved state after step 12", "it needed too much memory"),
    ]


def test_the_dataset_must_come_from_the_committed_configurations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(training, "ROOT", tmp_path)
    beside, committed = (
        tmp_path / CONFIG["dataset_folder"] / "manifest.json",
        tmp_path / CONFIG["dataset_manifest"],
    )
    assert training.dataset_manifest(CONFIG) == beside
    files = {"train/part-0000.npy": {"rows": 1, "sha256": "abc"}}
    made_by = {
        "config_sha256": CONFIG["dataset_config_sha256"],
        "problems_sha256": CONFIG["problems_sha256"],
        "commit": "of the generator",
    }

    def write(path: Path, **changes: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        about = {"name": CONFIG["dataset"], "files": files, "made_by": made_by}
        path.write_text(json.dumps({**about, **changes}))

    write(beside)
    found = training.dataset_digest(CONFIG, beside)
    # The same files give the same digest, wherever they were made.
    write(committed, made_by={**made_by, "commit": "another"})
    assert training.dataset_manifest(CONFIG) == committed
    assert training.dataset_digest(CONFIG, committed) == found
    write(committed, files={"train/part-0000.npy": {"rows": 1, "sha256": "abd"}})
    assert training.dataset_digest(CONFIG, committed) != found
    for changes in (
        {"name": CONFIG["dataset"] + "-small"},
        {"made_by": {**made_by, "config_sha256": "another"}},
        {"made_by": {**made_by, "problems_sha256": "another"}},
    ):
        write(committed, **changes)
        with pytest.raises(ValueError, match="another dataset"):
            training.dataset_digest(CONFIG, committed)


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")
def test_the_list_of_training_code_is_complete() -> None:
    """All own files behind the C++ library and behind the Python modules of the training."""
    folders = [f"-I{models.ROOT / name}" for name in ("cpp/fast/include", "cpp/include")]
    source = models.ROOT / "cpp/fast/apps/dividend_training.cpp"
    made = subprocess.run(
        ["c++", "-std=c++20", *folders, "-MM", source], capture_output=True, text=True, check=True
    )
    used = {Path(name).resolve() for name in made.stdout.replace("\\\n", " ").split()[1:]}
    used |= {models.ROOT / "cpp/fast/src/math.cpp", models.ROOT / "cpp/fast/CMakeLists.txt"}
    listed = {models.ROOT / name for name in training.TRAINING_CODE}
    assert {path for path in listed if "cpp" in path.parts} == used

    package = models.ROOT / "python/src/differentiable_pricing/ml"
    waiting = ["american_dividend_training", "american_dividend_plain", "american_network_data"]
    modules: set[str] = set()
    while waiting:
        name = waiting.pop()
        if name not in modules:
            modules.add(name)
            text = (package / f"{name}.py").read_text()
            waiting += re.findall(r"^from \.(\w+) import", text, re.MULTILINE)
    modules -= {"american_network_record"}  # decides nothing
    assert {path for path in listed if path.parent == package} == {
        package / f"{name}.py" for name in modules
    }


# --- A run ----------------------------------------------------------------------------------------


def test_a_state_survives_the_disk(tmp_path: Path) -> None:
    state = State(torch.arange(3.0), 0.5, 7, 1.5, 1e-3, 6, torch.ones(3), code="this", since=4)
    state.history.append({"step": 7, "seconds": 1.5})
    training.save_state(tmp_path / "state.pt", state)
    loaded = training.load_state(tmp_path / "state.pt")
    assert torch.equal(loaded.weights, state.weights)
    assert torch.equal(loaded.best_weights, state.best_weights)
    for name in (
        *("damping", "step", "seconds", "best_rmse", "best_step", "history", "code", "since"),
    ):
        assert getattr(loaded, name) == getattr(state, name)
    assert [path.name for path in tmp_path.iterdir()] == ["state.pt"]


@pytest.mark.parametrize(
    ("form", "widths"), [(correction.FORM, (32,)), (plain.FORM, (4, 6))], ids=["corrects", "plain"]
)
def test_a_run_leaves_a_model_and_an_entry(
    form: str, widths: tuple[int, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(training, "NETWORKS", tmp_path / "configs/networks.toml")
    record = tmp_path / CONFIG["record"]
    record.parent.mkdir()
    examples, validation = models.labelled(60, seed=21), models.labelled(20, seed=22)
    attempt = training.Attempt(1, form, widths, "a test")
    config = {**CONFIG, "training": {**CONFIG["training"], "hours": 1e-6}}  # enough for one step
    folder = tmp_path / "attempt-01"
    monkeypatch.setattr(training, "code_digest", lambda: "the first version")
    training.run(attempt, config, folder, examples, validation, "a commit")

    (entry,) = find_entries(record, "attempt_finished", attempt=1)
    assert entry["ended_because"] == "the time was over"
    manifest = (folder / "model/manifest.txt").read_bytes()
    assert entry["model_sha256"] == hashlib.sha256(manifest).hexdigest()
    assert entry["selected_step"] == entry["last_step"] == 1
    history = json.loads((folder / "history.json").read_bytes())["steps"]
    assert [line["step"] for line in history] == [1]
    assert entry["validation_price_rmse"] == history[0]["validation_price_rmse"] < 1e-2
    lines = dict(line.split(" ", 1) for line in manifest.decode().splitlines())
    assert (lines["form"], lines["widths"]) == (form, " ".join(map(str, widths)))
    limits = CONFIG["ranges"]["promised"]
    assert lines["promised"].startswith("{} {} ".format(*limits["volatility"]))
    assert lines["promised"].endswith("{} {} 1.0".format(*limits["spot"]))
    assert len((folder / "model/weights.bin").read_bytes()) == 4 * entry["weights"]
    vectors = (folder / "model/test_vectors.csv").read_text().splitlines()
    assert len(vectors) == 1 + len(examples)
    assert float(vectors[2].split(",")[0]) == examples.spots[1, 1]

    # If it was stopped right before the end, it only writes the model.
    shutil.rmtree(folder / "model")
    training.run(attempt, config, folder, examples, validation, "a commit")
    assert (folder / "model/manifest.txt").read_bytes() == manifest
    assert len(find_entries(record, "attempt_finished")) == 2

    # If the code had an error, the corrected one measures the saved weights again.
    state = training.load_state(folder / "state.pt")
    assert state.code == "the first version"
    training.save_state(folder / "state.pt", replace(state, best_rmse=1e-12))
    monkeypatch.setattr(training, "code_digest", lambda: "the second version")
    training.run(attempt, config, folder, examples, validation, "a commit")
    *_, last = find_entries(record, "attempt_finished")
    assert last["validation_price_rmse"] == pytest.approx(entry["validation_price_rmse"], rel=1e-9)


def test_the_final_set_is_not_read(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def read(dataset: Path, manifest: Path, partition: str) -> np.ndarray:
        asked.append(partition)
        return np.empty(0)

    monkeypatch.setattr(training, "read_partition", read)
    monkeypatch.setattr(training, "examples_of", lambda rows: rows)
    for name in ("check_order", "dataset_digest", "start_or_continue"):
        monkeypatch.setattr(training, name, lambda *arguments, **options: None)
    monkeypatch.setattr(training, "require_clean_tree", lambda config: "a commit")
    attempt = training.Attempt(1, correction.FORM, (32,), "a test")
    training.begin(attempt, CONFIG, Path("nowhere"))
    assert asked == ["train", "validation"]
