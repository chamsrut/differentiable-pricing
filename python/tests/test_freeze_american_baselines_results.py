"""The freeze script of task 10A: every gate can fail, and --check notices any change."""

import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def freeze(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    path = SCRIPTS / "freeze_american_baselines_results.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LIMITS = {
    "price_rmse": 1e-6,
    "delta_rmse": 1e-4,
    "vega_rmse": 1e-4,
    "delta_largest": 1e-3,
    "vega_largest": 1e-3,
}


def comparison(name: str, price: float, greeks: float = 1e-6) -> dict:
    errors = {"price_error": price, "delta_error": greeks, "vega_error": greeks}
    return {
        "compared": name,
        "contracts": 3 if "grid" in name else 10,
        **{key: {"rmse": value, "p99": value, "largest": value} for key, value in errors.items()},
    }


def report(freeze) -> dict:
    """Measurements that meet every gate."""
    time = {"median": 2e3, "lowest": 1e3, "highest": 3e3, "p95": 4e3}
    machine = {"contracts": 10, "cpu": "CPU", "compiler": "GCC", "flags": "-O3"}
    errors, times = [machine], [machine]
    for method in freeze.LABELS:
        for setting in ("-",) if method in ("European floor", "QD+") else ("1", "2", "3", "4"):
            key = {"method": method, "setting": setting}
            errors.append({**key, "priced": 10, **comparison("", 1e-5)})
            names = ("one_price", "one_with_greeks", "batch_price", "batch_with_greeks")
            times.append({**key, **{f"{name}_ns": time for name in names}})
    labels = []
    for place in ("", " at the boundary"):
        labels += [
            comparison(f"finer ALO with reference{place}", 1e-10),
            comparison(f"labels with reference{place}", 1e-8, 2e-5),
            comparison(f"tree 131072 with reference{place}", 5e-8),
            comparison(f"labels with tree 131072{place}", 6e-8),
            comparison(f"grid 1600x533 with reference{place}", 3e-7),
            comparison(f"grid 3200x1066 with reference{place}", 2e-7),
            comparison(f"grid 6400x2133 with reference{place}", 1e-8),
            comparison(f"labels with grid 6400x2133{place}", 1e-8, 5e-5),
        ]
    labels.append(comparison("labels with theory at the boundary", 1e-8, 1e-5))
    measured = {
        "commit": "0" * 40,
        "config_sha256": freeze.digest(freeze.CONFIG.read_bytes()),
        "errors": dict.fromkeys(freeze.LISTS, errors),
        "times": dict.fromkeys(freeze.TIMED_LISTS, times),
        "labels": dict.fromkeys(freeze.LISTS, labels),
    }
    return json.loads(json.dumps(measured))  # so that no two lists share a row


def test_good_measurements_meet_every_gate(freeze):
    assert freeze.failed_gates(report(freeze), LIMITS) == []


@pytest.mark.parametrize(
    ("compared", "quantity", "kind", "value", "gate"),
    [
        ("finer ALO with reference", "price", "rmse", 2e-7, "3"),
        ("finer ALO with reference at the boundary", "price", "rmse", 2e-7, "3"),
        ("tree 131072 with reference", "price", "rmse", 2e-7, "3"),
        ("grid 1600x533 with reference", "price", "rmse", 2e-7, "3"),
        ("grid 3200x1066 with reference", "price", "rmse", 4e-7, "3"),
        ("grid 6400x2133 with reference", "price", "rmse", 2e-7, "3"),
        ("labels with reference", "price", "rmse", 2e-6, "5"),
        ("labels with tree 131072", "price", "rmse", 2e-6, "5"),
        ("labels with reference at the boundary", "price", "rmse", 2e-6, "5"),
        ("labels with tree 131072 at the boundary", "price", "rmse", 2e-6, "5"),
        ("labels with theory at the boundary", "price", "rmse", 2e-6, "5"),
        ("labels with theory at the boundary", "delta", "largest", 2e-3, "6"),
        ("labels with theory at the boundary", "vega", "rmse", 2e-4, "6"),
        ("labels with reference", "vega", "largest", 2e-3, "6"),
        ("labels with grid 6400x2133", "delta", "rmse", 2e-4, "6"),
        ("labels with grid 6400x2133", "vega", "largest", 2e-3, "6"),
        ("labels with reference at the boundary", "delta", "rmse", 2e-4, "6"),
        ("labels with reference at the boundary", "vega", "largest", 2e-3, "6"),
        ("labels with grid 6400x2133 at the boundary", "vega", "rmse", 2e-4, "6"),
        ("labels with grid 6400x2133 at the boundary", "delta", "largest", 2e-3, "6"),
    ],
)
def test_each_label_gate_can_fail(freeze, compared, quantity, kind, value, gate):
    measured = report(freeze)
    for row in measured["labels"]["near_boundary"]:
        if row["compared"] == compared:
            row[f"{quantity}_error"][kind] = value
    (failure,) = freeze.failed_gates(measured, LIMITS)
    assert failure.startswith(f"{gate}: ") and failure.endswith("(near_boundary)")


@pytest.mark.parametrize(
    "compared", ["labels with reference", "labels with grid 6400x2133 at the boundary"]
)
def test_missing_contracts_are_noticed(freeze, compared):
    measured = report(freeze)
    for row in measured["labels"]["random"]:
        if row["compared"] == compared:
            row["contracts"] -= 1
    (failure,) = freeze.failed_gates(measured, LIMITS)
    assert failure == f"3 to 6: contracts are missing in '{compared}' (random)"


def test_most_contracts_must_be_checked_at_the_boundary(freeze):
    measured = report(freeze)
    for row in measured["labels"]["stress"]:
        if row["compared"].endswith("at the boundary"):
            row["contracts"] = 2 if "grid" in row["compared"] else 7
    failures = freeze.failed_gates(measured, LIMITS)
    assert failures == ["3 to 6: too few contracts at the boundary (stress)"]


def test_grid_noise_far_below_the_limit_does_not_matter(freeze):
    measured = report(freeze)
    for row in measured["labels"]["chain"]:
        if row["compared"].startswith("grid"):
            row["price_error"]["rmse"] = 1e-10
    assert freeze.failed_gates(measured, LIMITS) == []


def test_benchmark_gate_can_fail(freeze):
    measured = report(freeze)
    measured["times"]["chain"].pop()
    measured["errors"]["random"][1]["priced"] = 9
    measured["times"]["random"][2]["batch_price_ns"] = None
    failures = freeze.failed_gates(measured, LIMITS)
    assert len(failures) == 3 and all(failure.startswith("4: ") for failure in failures)

    slow = report(freeze)
    row = slow["times"]["random"][2]
    row["one_price_ns"]["median"] = 1e6
    row["batch_price_ns"] = None
    assert freeze.failed_gates(slow, LIMITS) == []

    measured = report(freeze)
    measured["errors"]["stress"] = [
        row for row in measured["errors"]["stress"] if row.get("setting") != "4"
    ]
    assert "4: ALO has fewer than four settings (stress)" in freeze.failed_gates(measured, LIMITS)

    measured = report(freeze)
    for lists in (measured["errors"], measured["times"]):
        for name, rows in lists.items():
            lists[name] = [row for row in rows if row.get("method") != "ALO"]
    failures = freeze.failed_gates(measured, LIMITS)
    assert failures == [f"4: a method is missing ({name})" for name in freeze.LISTS]


def manifest_of(freeze, measured: dict) -> dict:
    size = tomllib.loads(freeze.CONFIG.read_text(encoding="utf-8"))["full"]
    parts = freeze.split(size["rows"], size["rows_per_part"])
    return {
        "files": {f"{part.name}.npy": {"rows": part.rows, "sha256": "0" * 64} for part in parts},
        "made_by": {name: measured[name] for name in ("commit", "config_sha256")},
    }


def other_configuration(measured, manifest):
    measured["config_sha256"] = "1" * 64


def other_commit(measured, manifest):
    manifest["made_by"]["commit"] = "1" * 40


def missing_part(measured, manifest):
    del manifest["files"]["train/part-0003.npy"]


def small_dataset(measured, manifest):
    manifest["files"] = {"train/part-0000.npy": {"rows": 1000, "sha256": "0" * 64}}


def other_machine(measured, manifest):
    measured["times"]["chain"][0]["cpu"] = "another"


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (other_configuration, "another configuration"),
        (other_commit, "different commits"),
        (missing_part, "full dataset"),
        (small_dataset, "full dataset"),
        (other_machine, "different machines"),
    ],
)
def test_files_from_different_runs_are_refused(freeze, change, problem):
    measured = report(freeze)
    manifest = manifest_of(freeze, measured)
    config = freeze.CONFIG.read_bytes()
    assert freeze.mix_ups(measured, manifest, config) == []
    change(measured, manifest)
    (found,) = freeze.mix_ups(measured, manifest, config)
    assert problem in found


@pytest.fixture
def run(freeze, tmp_path, monkeypatch):
    """Freeze good measurements in a temporary directory, and return a way to run --check."""
    for name in ("RESULTS", "MANIFEST", "CHART"):
        monkeypatch.setattr(freeze, name, tmp_path / name)

    def call(*arguments: str) -> None:
        monkeypatch.setattr(sys, "argv", ["freeze", *arguments])
        freeze.main()

    measured = report(freeze)
    inputs = {"report": measured, "manifest": manifest_of(freeze, measured)}
    for name, content in inputs.items():
        (tmp_path / f"{name}.json").write_bytes(freeze.as_json(content))
    options = (f"--{name}={tmp_path / name}.json" for name in inputs)
    call(*options)
    return call


def test_frozen_files_hold_what_was_measured(freeze, run, tmp_path):
    run("--check")
    frozen = json.loads((tmp_path / "RESULTS").read_text())
    for name in ("report", "manifest"):
        content = (tmp_path / f"{name}.json").read_bytes()
        assert frozen.pop(f"{name}_sha256") == freeze.digest(content)
    assert frozen == report(freeze)
    assert (tmp_path / "MANIFEST").read_bytes() == (tmp_path / "manifest.json").read_bytes()
    assert (tmp_path / "CHART").read_text().startswith("<svg")


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("RESULTS", '"commit": "0', '"commit": "1'),
        ("RESULTS", '"highest": 3000.0', '"highest": 3001.0'),
        ("RESULTS", '"p99": 1e-08', '"p99": 2e-08'),
        ("MANIFEST", '"sha256": "0', '"sha256": "1'),
        ("CHART", "1 ms", "2 ms"),
    ],
)
def test_any_change_to_a_frozen_file_is_noticed(run, tmp_path, name, old, new):
    path = tmp_path / name
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(SystemExit, match=r"is not what this script writes|different commits"):
        run("--check")
