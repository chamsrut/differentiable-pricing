"""The dataset driver of task 10C: parts, completion records, restarts, and the final partition.

A stand-in replaces the C++ program, so these tests need no build. The fast-pricer job in CI runs
the real one and compares its files with committed digests.
"""

import builtins
import fcntl
import hashlib
import importlib
import io
import json
import os
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBLEMS = ROOT / "configs/american_dividend_v1.toml"
SPOTS = 2

SIZES = """
name = "test"
problems = "configs/american_dividend_v1.toml"
spots = 2
call_grid = 100
[full]
seed = 5
rows_per_part = 4
[full.rows]
train = 6
validation = 4
final = 6
stress = 3
[small]
seed = 6
rows_per_part = 4
[small.rows]
train = 5
validation = 1
[range]
less_borrow_cost = true
"""

# Every value in a row is 100 * partition + row. Each request is logged. While a file named "fail"
# exists, validation fails, and while one named "short" exists, its output lacks the last number.
# While one named "rebuild" exists, a call replaces the original program by one that always fails.
STAND_IN = f"""#!{sys.executable}
import array, pathlib, sys
here = pathlib.Path("HERE")
if (here / "rebuild").exists():
    (here / "program").write_text("#!/bin/false")
if sys.argv[1:] == ["--build"]:
    sys.exit(print("stand-in"))
request = sys.stdin.read()
settings = dict(line.split(" ", 1) for line in request.splitlines())
partition, first, rows = (int(settings[name]) for name in ("partition", "first_row", "rows"))
(here / "requests" / f"{{partition}}:{{first}}").write_text(request)
if partition == 1 and (here / "fail").exists():
    sys.exit(1)
numbers = 5 + 14 + 14 + 2 + 3 * {SPOTS} + int(settings["everything"]) * (4 * {SPOTS} + 7 + 6)
values = [float(100 * partition + row) for row in range(first, first + rows)]
output = array.array("d", (value for value in values for _ in range(numbers)))
if partition == 1 and (here / "short").exists():
    output.pop()
sys.stdout.buffer.write(output.tobytes())
"""


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = importlib.import_module("generate_american_dividend_dataset")
    monkeypatch.setattr(module, "git", lambda *arguments: "")
    return module


@pytest.fixture
def run(driver, tmp_path):
    committed = driver.CONFIG.read_text(encoding="utf-8")
    strata = committed[committed.index("[[train_strata]]") :]
    (tmp_path / "config.toml").write_text(SIZES + strata)
    program = tmp_path / "program"
    program.write_text(STAND_IN.replace("HERE", str(tmp_path)))
    program.chmod(0o755)
    requests = tmp_path / "requests"
    requests.mkdir()

    def call(*arguments: str) -> list[str]:
        """Runs the driver, and returns the parts that it asked the program for."""
        for request in requests.iterdir():
            request.unlink()
        config = ["--config", str(tmp_path / "config.toml"), "--program", str(program)]
        driver.main(["--output", str(tmp_path / "data"), *config, *arguments])
        return sorted(request.name for request in requests.iterdir())

    return call


def manifest(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "data/manifest.json").read_text())


def test_every_part_is_written_and_described(driver, run, tmp_path) -> None:
    assert run() == ["0:0", "0:4", "1:0", "4:0", "4:4", "5:0"]
    files = manifest(tmp_path)["files"]
    assert {name: entry["rows"] for name, entry in files.items()} == {
        "train/part-0000.npy": 4,
        "train/part-0001.npy": 2,
        "validation/part-0000.npy": 4,
        "final/part-0000.npy": 4,
        "final/part-0001.npy": 2,
        "stress/part-0000.npy": 3,
    }
    part = tmp_path / "data/train/part-0001.npy"
    assert files["train/part-0001.npy"]["sha256"] == hashlib.sha256(part.read_bytes()).hexdigest()
    table = np.load(part)
    assert table.shape == (2,)
    assert all((table[name][0] == 4.0).all() for name in table.dtype.names)
    assert table["date"].shape == (2, 14)
    assert table["price"].shape == (2, SPOTS)
    assert "gamma" not in table.dtype.names
    table = np.load(tmp_path / "data/stress/part-0000.npy")
    assert [name for name, _ in driver.columns("stress", SPOTS)] == list(table.dtype.names)
    assert table["rho"].shape == (3, SPOTS)
    assert (table["near_boundary"].shape, table["call"].shape) == ((3, 7), (3, 6))


def test_every_partition_asks_for_its_own_problems(driver, run, tmp_path) -> None:
    run()
    config = tomllib.loads((tmp_path / "config.toml").read_text())
    problems = driver.load(PROBLEMS)
    asked = {
        partition: (tmp_path / "requests" / f"{number}:0").read_text().splitlines()
        for number, partition in ((0, "train"), (1, "validation"), (4, "final"), (5, "stress"))
    }

    def numbers_of(partition: str, name: str) -> list[list[float]]:
        """The numbers in every line of a request that starts with `name`."""
        lines = [line.split() for line in asked[partition] if line.startswith(f"{name} ")]
        return [[float(number) for number in line[1:]] for line in lines]

    promised, trained = (
        {**problems["range"][name], "less_borrow_cost": True} for name in ("promised", "trained")
    )
    limits = {"train": trained, "stress": config["stress_range"]}
    strata = {"train": config["train_strata"], "stress": config["stress_strata"]}
    for partition in asked:
        expected = driver.flat(limits.get(partition, promised), driver.RANGE)
        assert numbers_of(partition, "range") == [[float(number) for number in expected]]
        of_partition = strata.get(partition, problems["strata"])
        assert [line[0] for line in numbers_of(partition, "stratum")] == [
            stratum["weight"] for stratum in of_partition
        ]
        assert numbers_of(partition, "everything") == [[float(partition != "train")]]
        assert numbers_of(partition, "corners") == [[0.0]]
        assert bool(numbers_of(partition, "outside")) == (partition == "stress")
    assert numbers_of("stress", "outside") == numbers_of("validation", "range")
    # Two partitions of the promised range differ in the partition only.
    differ = [
        pair for pair in zip(asked["validation"], asked["final"], strict=True) if len({*pair}) > 1
    ]
    assert differ == [("partition 1", "partition 4")]


def test_restart_makes_only_what_is_missing(run, tmp_path) -> None:
    run()
    before = manifest(tmp_path)
    (tmp_path / "data/records/train/part-0001.json").unlink()
    assert run() == ["0:4"]
    assert manifest(tmp_path) == before
    assert run() == []


def test_restart_never_looks_for_the_final_file(run, tmp_path) -> None:
    run()
    before = manifest(tmp_path)
    for name in ("part-0000.npy", "part-0001.npy"):
        (tmp_path / "data/final" / name).unlink()
    (tmp_path / "data/final").rmdir()
    assert run() == []
    assert not (tmp_path / "data/final").exists()
    assert manifest(tmp_path) == before


def test_restart_never_opens_a_final_file(run, tmp_path, monkeypatch) -> None:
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
def test_restart_makes_a_lost_or_damaged_file_again(run, tmp_path, damage) -> None:
    run()
    before = manifest(tmp_path)
    damage(tmp_path / "data/train/part-0001.npy")
    assert run() == ["0:4"]
    assert manifest(tmp_path) == before


def test_a_build_during_the_run_changes_nothing(run, tmp_path) -> None:
    (tmp_path / "rebuild").touch()
    assert len(run()) == 6


def test_two_runs_never_share_a_directory(run, tmp_path) -> None:
    (tmp_path / "data").mkdir()
    with (tmp_path / "data/lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="another run is writing"):
            run()
    assert len(run()) == 6


@pytest.mark.parametrize("fault", ["fail", "short"])
def test_a_failed_part_can_be_continued_on_another_machine(
    driver, run, tmp_path, monkeypatch, fault
) -> None:
    (tmp_path / fault).touch()
    monkeypatch.setattr(driver, "cpu_model", lambda: "first")
    with pytest.raises(SystemExit, match="could not generate validation/part-0000"):
        run()
    assert not (tmp_path / "data/manifest.json").exists()
    assert not (tmp_path / "data/records/validation/part-0000.json").exists()
    (tmp_path / fault).unlink()
    monkeypatch.setattr(driver, "cpu_model", lambda: "second")
    assert run() == ["1:0", "4:0", "4:4", "5:0"]
    assert manifest(tmp_path)["made_by"]["cpus"] == ["first", "second"]


def change_config(driver, tmp_path, monkeypatch) -> None:
    with (tmp_path / "config.toml").open("a") as stream:
        stream.write("# a comment")


def change_problems(driver, tmp_path, monkeypatch) -> None:
    changed = tmp_path / "problems.toml"
    changed.write_text(PROBLEMS.read_text(encoding="utf-8") + "# a comment")
    config = tmp_path / "config.toml"
    config.write_text(config.read_text().replace("configs/american_dividend_v1.toml", str(changed)))
    # Only the digest of the problems may differ, so the other one stays as it was.
    digests = {config.read_bytes(): "same"}
    original = driver.digest
    monkeypatch.setattr(driver, "digest", lambda data: digests.get(data) or original(data))


def change_program(driver, tmp_path, monkeypatch) -> None:
    with (tmp_path / "program").open("a") as stream:
        stream.write("# a comment")


def change_commit(driver, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(driver, "git", lambda name, *_: "abc" if name == "rev-parse" else "")


@pytest.mark.parametrize("change", [change_config, change_problems, change_program, change_commit])
def test_parts_of_another_version_are_refused(driver, run, tmp_path, monkeypatch, change) -> None:
    run()
    change(driver, tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="holds parts of another version"):
        run()


@pytest.mark.parametrize("first, second", [([], ["--small"]), (["--small"], [])])
def test_small_and_full_parts_never_mix(run, first, second) -> None:
    run(*first)
    with pytest.raises(SystemExit, match="holds parts of another version"):
        run(*second)


def test_the_result_is_compared_with_a_manifest(run, tmp_path) -> None:
    run("--small")
    expected = tmp_path / "expected.json"
    expected.write_bytes((tmp_path / "data/manifest.json").read_bytes())
    run("--small", "--expect", str(expected))
    run("--small", "--expect", str(expected), "--partitions", "train")
    good = json.loads(expected.read_text())
    changed = json.loads(expected.read_text())
    changed["files"]["train/part-0001.npy"]["sha256"] = "0" * 64
    expected.write_text(json.dumps(changed))
    run("--small", "--expect", str(expected), "--partitions", "validation")
    for wanted in ([], ["--partitions", "train"]):
        with pytest.raises(SystemExit, match="the files differ from"):
            run("--small", "--expect", str(expected), *wanted)
    # A part that the manifest has, and this run did not make.
    good["files"]["train/part-0002.npy"] = good["files"]["train/part-0001.npy"]
    expected.write_text(json.dumps(good))
    with pytest.raises(SystemExit, match="the files differ from"):
        run("--small", "--expect", str(expected), "--partitions", "train")


def test_only_the_whole_dataset_has_a_manifest(run, tmp_path) -> None:
    assert run("--partitions", "train", "validation") == ["0:0", "0:4", "1:0"]
    assert not (tmp_path / "data/manifest.json").exists()
    assert not (tmp_path / "data/final").exists()
    assert run() == ["4:0", "4:4", "5:0"]
    assert (tmp_path / "data/manifest.json").exists()


def test_the_full_dataset_needs_a_commit(driver, run, monkeypatch) -> None:
    monkeypatch.setattr(driver, "git", lambda *arguments: " M file")
    with pytest.raises(SystemExit, match="commit your changes first"):
        run()


def test_the_small_dataset_has_no_final_partition(run, tmp_path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(config.read_text().replace("train = 5", "final = 5"))
    with pytest.raises(SystemExit, match="must not have a final partition"):
        run("--small")


def test_a_partition_that_does_not_exist_is_refused(run) -> None:
    with pytest.raises(SystemExit, match="no partition holdout_1"):
        run("--partitions", "holdout_1")


def test_the_committed_configuration(driver) -> None:
    """The row counts and shares that the project owner approved (DEC-063)."""
    config = tomllib.loads(driver.CONFIG.read_text(encoding="utf-8"))
    assert config["spots"] == 8
    others = {name: 10_000 for name in ("validation", "holdout_1", "holdout_2", "final")}
    assert config["full"]["rows"] == {"train": 200_000, **others, "stress": 2_000}
    assert config["full"]["seed"] != config["small"]["seed"]
    # Gate 1 compares this grid with a finer one.
    assert config["call_grid"] == driver.load(PROBLEMS)["label_check"]["call_grids"][0]
    # The one change in the ranges (DEC-069).
    assert config["range"] == {"less_borrow_cost": True}


def test_the_training_strata_are_the_others_with_their_ends_moved(driver) -> None:
    config = tomllib.loads(driver.CONFIG.read_text(encoding="utf-8"))
    problems = driver.load(PROBLEMS)
    promised, trained = (problems["range"][name] for name in ("promised", "trained"))

    def moved(name: str, ends: list[float]) -> list[float]:
        """An end that the promised range shares goes on to the end of the trained range."""
        pairs = zip(ends, promised[name], trained[name], strict=True)
        return [there if end == here else end for end, here, there in pairs]

    expected = []
    for stratum in problems["strata"]:
        changed = {name: moved(name, stratum[name]) for name in ("rate", "volatility", "maturity")}
        changed["borrow_cost"] = moved("borrow_cost", stratum["borrow_cost"])
        if stratum["dividend"][1] == promised["small"]:
            changed["dividend"] = [stratum["dividend"][0], trained["small"]]
        expected.append({**stratum, **changed})
    assert config["train_strata"] == expected


def test_the_stress_set_surrounds_the_promised_range(driver) -> None:
    config = tomllib.loads(driver.CONFIG.read_text(encoding="utf-8"))
    trained = driver.load(PROBLEMS)["range"]["trained"]
    gap = {"small": 1e9, "large": 0.0}  # dividends of any size relative to the interest
    assert config["stress_range"] == {**trained, **gap}
    assert sum(stratum["weight"] for stratum in config["stress_strata"]) == pytest.approx(1.0)
