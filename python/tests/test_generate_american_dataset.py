"""The dataset driver: parts, completion records, restarts, and the final partition.

A stand-in replaces the C++ program, so these tests need no build. The fast-pricer job in CI runs
the real one and compares its files with committed digests.
"""

import builtins
import fcntl
import hashlib
import importlib.util
import io
import itertools
import json
import os
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "generate_american_dataset.py"
SPEC = importlib.util.spec_from_file_location("generate_american_dataset", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
driver = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = driver
SPEC.loader.exec_module(driver)

CONFIG = """
name = "test"
[full]
seed = 5
rows_per_part = 4
[full.rows]
train = 10
validation = 4
final = 6
stress = 3
[small]
seed = 6
rows_per_part = 4
[small.rows]
train = 5
[alo]
nodes = 1
iterations = 1
boundary_points = 8
price_points = 8
[sampling]
largest_deviation = 5.0
[[strata]]
weight = 1.0
type = "both"
spot = [50.0, 150.0]
log_moneyness = [-0.35, 0.35]
maturity = [0.25, 2.0]
rate = [-0.01, 0.08]
dividend_yield = [0.0, 0.05]
volatility = [0.15, 0.5]
[[stress_strata]]
weight = 1.0
type = "put"
spot = [1.0, 2.0]
log_moneyness = [0.0, 0.1]
maturity = [1.0, 2.0]
rate = [0.1, 0.2]
dividend_yield = [0.0, 0.0]
volatility = [0.8, 1.5]
"""

# Every value in a row is 100 * partition + row. Each call is logged. While a file named "fail"
# exists, validation fails, and while one named "short" exists, its output lacks the last number.
# While one named "rebuild" exists, a call replaces the original program by one that always fails.
STAND_IN = f"""#!{sys.executable}
import array, pathlib, sys
here = pathlib.Path("HERE")
if (here / "rebuild").exists():
    (here / "program").write_text("#!/bin/false")
if sys.argv[1:] == ["--build"]:
    sys.exit(print("stand-in"))
settings = dict(line.split(" ", 1) for line in sys.stdin.read().splitlines())
partition, first, rows = (int(settings[name]) for name in ("partition", "first_row", "rows"))
with (here / "calls").open("a") as stream:
    stream.write(f"{{partition}}:{{first}}\\n")
if partition == 1 and (here / "fail").exists():
    sys.exit(1)
values = [float(100 * partition + row) for row in range(first, first + rows) for _ in range(11)]
if partition == 1 and (here / "short").exists():
    values.pop()
sys.stdout.buffer.write(array.array("d", values).tobytes())
"""


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text(CONFIG)
    program = tmp_path / "program"
    program.write_text(STAND_IN.replace("HERE", str(tmp_path)))
    program.chmod(0o755)
    monkeypatch.setattr(driver, "git", lambda *arguments: "")

    def call(*arguments: str) -> list[str]:
        """Run the driver, and return the parts it asked the program for."""
        calls = tmp_path / "calls"
        calls.write_text("")
        config = ["--config", str(tmp_path / "config.toml"), "--program", str(program)]
        try:
            driver.main(["--output", str(tmp_path / "data"), *config, *arguments])
        finally:
            made = sorted(calls.read_text().split())
        return made

    return call


def test_every_part_is_written_and_described(run, tmp_path):
    assert run() == ["0:0", "0:4", "0:8", "1:0", "4:0", "4:4", "5:0"]
    manifest = json.loads((tmp_path / "data/manifest.json").read_text())
    rows = {name: entry["rows"] for name, entry in manifest["files"].items()}
    assert rows == {
        "train/part-0000.npy": 4,
        "train/part-0001.npy": 4,
        "train/part-0002.npy": 2,
        "validation/part-0000.npy": 4,
        "final/part-0000.npy": 4,
        "final/part-0001.npy": 2,
        "stress/part-0000.npy": 3,
    }
    part = tmp_path / "data/train/part-0002.npy"
    assert manifest["files"]["train/part-0002.npy"]["sha256"] == (
        hashlib.sha256(part.read_bytes()).hexdigest()
    )
    table = np.load(part)
    assert table.dtype.names == driver.COLUMNS
    assert all((table[name] == [8.0, 9.0]).all() for name in driver.COLUMNS)


def test_restart_makes_only_what_is_missing(run, tmp_path):
    run()
    before = json.loads((tmp_path / "data/manifest.json").read_text())
    (tmp_path / "data/records/train/part-0001.json").unlink()
    assert run() == ["0:4"]
    assert json.loads((tmp_path / "data/manifest.json").read_text()) == before
    assert run() == []


def test_restart_never_looks_for_the_final_file(run, tmp_path):
    run()
    before = json.loads((tmp_path / "data/manifest.json").read_text())
    for name in ("part-0000.npy", "part-0001.npy"):
        (tmp_path / "data/final" / name).unlink()
    (tmp_path / "data/final").rmdir()
    assert run() == []
    assert not (tmp_path / "data/final").exists()
    assert json.loads((tmp_path / "data/manifest.json").read_text()) == before


def test_restart_never_opens_a_final_file(run, tmp_path, monkeypatch):
    run()

    def guard(module, name):
        original = getattr(module, name)

        def guarded(path, *arguments, **keywords):
            looked_at = Path(str(path))
            assert (looked_at.parent.name, looked_at.suffix) != ("final", ".npy")
            return original(path, *arguments, **keywords)

        monkeypatch.setattr(module, name, guarded)

    for module, name in ((os, "stat"), (os, "open"), (io, "open"), (builtins, "open")):
        guard(module, name)
    for look in (Path.exists, Path.read_bytes, open, os.path.getsize):
        with pytest.raises(AssertionError):
            look(tmp_path / "data/final/part-0000.npy")
    assert run() == []


@pytest.mark.parametrize("damage", [Path.unlink, lambda path: path.write_bytes(b"half a file")])
def test_restart_makes_a_lost_or_damaged_file_again(run, tmp_path, damage):
    run()
    before = json.loads((tmp_path / "data/manifest.json").read_text())
    damage(tmp_path / "data/train/part-0001.npy")
    assert run() == ["0:4"]
    assert json.loads((tmp_path / "data/manifest.json").read_text()) == before
    assert np.load(tmp_path / "data/train/part-0001.npy")["price"].tolist() == [4, 5, 6, 7]


def test_a_build_during_the_run_changes_nothing(run, tmp_path):
    (tmp_path / "rebuild").touch()
    assert len(run("--jobs", "1")) == 7


def test_two_runs_never_share_a_directory(run, tmp_path):
    (tmp_path / "data").mkdir()
    with (tmp_path / "data/lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="another run is writing"):
            run()
    assert len(run()) == 7


def test_every_machine_is_recorded(run, tmp_path, monkeypatch):
    (tmp_path / "fail").touch()
    monkeypatch.setattr(driver, "cpu_model", lambda: "first")
    with pytest.raises(SystemExit):
        run("--jobs", "1")
    (tmp_path / "fail").unlink()
    monkeypatch.setattr(driver, "cpu_model", lambda: "second")
    run()
    made_by = json.loads((tmp_path / "data/manifest.json").read_text())["made_by"]
    assert made_by["cpus"] == ["first", "second"]


@pytest.mark.parametrize("fault", ["fail", "short"])
def test_failed_part_can_be_continued(run, tmp_path, fault):
    (tmp_path / fault).touch()
    with pytest.raises(SystemExit, match="could not generate validation/part-0000"):
        run("--jobs", "1")
    assert not (tmp_path / "data/manifest.json").exists()
    assert not (tmp_path / "data/records/validation/part-0000.json").exists()
    (tmp_path / fault).unlink()
    assert "1:0" in run()
    assert (tmp_path / "data/manifest.json").exists()


def change_config(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text(CONFIG + "# a comment")


def change_program(tmp_path, monkeypatch):
    with (tmp_path / "program").open("a") as stream:
        stream.write("# a comment")


def change_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "git", lambda name, *_: "abc" if name == "rev-parse" else "")


@pytest.mark.parametrize("change", [change_config, change_program, change_commit])
def test_parts_of_another_version_are_refused(run, tmp_path, monkeypatch, change):
    run()
    change(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="holds parts of another version"):
        run()


@pytest.mark.parametrize("first, second", [([], ["--small"]), (["--small"], [])])
def test_small_and_full_parts_never_mix(run, first, second):
    run(*first)
    with pytest.raises(SystemExit, match="holds parts of another version"):
        run(*second)


def test_result_is_compared_with_a_manifest(run, tmp_path):
    run("--small")
    expected = tmp_path / "expected.json"
    expected.write_bytes((tmp_path / "data/manifest.json").read_bytes())
    run("--small", "--expect", str(expected))
    changed = json.loads(expected.read_text())
    changed["files"]["train/part-0001.npy"]["sha256"] = "0" * 64
    expected.write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match=r"differ from .*: train/part-0001\.npy$"):
        run("--small", "--expect", str(expected))


def test_full_dataset_needs_a_commit(run, monkeypatch):
    monkeypatch.setattr(driver, "git", lambda *arguments: " M file")
    with pytest.raises(SystemExit, match="commit your changes first"):
        run()


def test_small_dataset_has_no_final_partition(run, tmp_path):
    (tmp_path / "config.toml").write_text(CONFIG.replace("train = 5", "final = 5"))
    with pytest.raises(SystemExit, match="must not have a final partition"):
        run("--small")


def test_committed_configuration():
    config = tomllib.loads(driver.CONFIG.read_text(encoding="utf-8"))
    assert config["full"]["seed"] != config["small"]["seed"]
    assert set(config["full"]["rows"]) == set(driver.PARTITIONS)
    assert "final" not in config["small"]["rows"]
    for name in ("strata", "stress_strata"):
        assert sum(stratum["weight"] for stratum in config[name]) == pytest.approx(1.0)
        for stratum in config[name]:
            assert stratum["type"] in ("put", "call", "both")
            assert all(low <= high for low, high in (stratum[name] for name in driver.RANGES))


def test_strata_leave_no_gaps():
    """The ranges that the head of the configuration promises are covered everywhere."""
    config = tomllib.loads(driver.CONFIG.read_text(encoding="utf-8"))
    largest = config["sampling"]["largest_deviation"]
    points = itertools.product(
        np.geomspace(1 / 365, 3, 40),
        np.linspace(0.05, 0.8, 40),
        np.linspace(-0.35, 0.35, 15),
        (-0.01, 0.04, 0.08),
        (0.0, 0.025, 0.05),
    )
    for maturity, volatility, log_moneyness, rate, dividend_yield in points:
        if abs(log_moneyness) > largest * volatility * maturity**0.5:
            continue  # no contract is drawn this far out, whatever the strata
        point = {
            "maturity": maturity,
            "volatility": volatility,
            "log_moneyness": log_moneyness,
            "rate": rate,
            "dividend_yield": dividend_yield,
        }
        assert any(
            stratum["type"] == "both"
            and all(
                stratum[name][0] - 1e-12 <= value <= stratum[name][1] + 1e-12
                for name, value in point.items()
            )
            for stratum in config["strata"]
        ), point


def test_stress_set_lies_outside_the_other_strata():
    config = tomllib.loads(driver.CONFIG.read_text(encoding="utf-8"))
    for stress, stratum in itertools.product(config["stress_strata"], config["strata"]):
        assert any(
            stress[name][0] >= stratum[name][1] or stress[name][1] <= stratum[name][0]
            for name in driver.RANGES
        ), (stress["name"], stratum["name"])
