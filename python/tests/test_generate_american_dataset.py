"""The dataset driver: parts, completion records, restarts, and the final partition.

A stand-in replaces the C++ program, so these tests need no build. The fast-pricer job in CI runs
the real one and compares its files with committed digests.
"""

import hashlib
import importlib.util
import json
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

# Every value in a row is 100 * partition + row. Each call is logged. Validation fails while a file
# named "fail" exists.
STAND_IN = f"""#!{sys.executable}
import array, pathlib, sys
here = pathlib.Path(__file__).parent
if sys.argv[1:] == ["--build"]:
    sys.exit(print("stand-in"))
settings = dict(line.split(" ", 1) for line in sys.stdin.read().splitlines())
partition, first, rows = (int(settings[name]) for name in ("partition", "first_row", "rows"))
with (here / "calls").open("a") as stream:
    stream.write(f"{{partition}}:{{first}}\\n")
if partition == 1 and (here / "fail").exists():
    sys.exit(1)
values = [float(100 * partition + row) for row in range(first, first + rows) for _ in range(11)]
sys.stdout.buffer.write(array.array("d", values).tobytes())
"""


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text(CONFIG)
    program = tmp_path / "program"
    program.write_text(STAND_IN)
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


def test_failed_part_can_be_continued(run, tmp_path):
    (tmp_path / "fail").touch()
    with pytest.raises(SystemExit, match="could not generate validation/part-0000"):
        run("--jobs", "1")
    assert not (tmp_path / "data/manifest.json").exists()
    assert not (tmp_path / "data/records/validation/part-0000.json").exists()
    (tmp_path / "fail").unlink()
    assert "1:0" in run()
    assert (tmp_path / "data/manifest.json").exists()


def test_parts_of_another_version_are_refused(run, tmp_path):
    run()
    (tmp_path / "config.toml").write_text(CONFIG.replace("seed = 5", "seed = 7"))
    with pytest.raises(SystemExit, match="made by another version"):
        run()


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
