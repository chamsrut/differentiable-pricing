#!/usr/bin/env python3
"""Generate the American option dataset (task 10A).

    cmake -S cpp/fast -B build/fast && cmake --build build/fast
    python3 scripts/generate_american_dataset.py --output data/american-option-v2

configs/american_dataset_v2.toml holds every choice. The dataset is written in parts, one per core
at a time, as NumPy files with named columns. Each finished part gets a completion record. When a
stopped run is started again, a part with a record counts as done, and its file is not looked at.

The final partition is written like the others, and nothing here reads it back. Its digest is
computed in memory, and nothing about its rows is printed.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import tomllib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/american_dataset_v2.toml"
PROGRAM = ROOT / "build/fast/dp_generate"

# The position of a partition selects its random numbers, so never reorder this list.
PARTITIONS = ("train", "validation", "holdout_1", "holdout_2", "final", "stress")
ALO = ("nodes", "iterations", "boundary_points", "price_points")
RANGES = ("spot", "log_moneyness", "maturity", "rate", "dividend_yield", "volatility")
COLUMNS = (
    *("type", "spot", "strike", "maturity", "rate", "dividend_yield", "volatility"),
    *("price", "delta", "vega", "stratum"),
)


@dataclass(frozen=True)
class Part:
    partition: str
    number: int
    first_row: int
    rows: int

    @property
    def name(self) -> str:
        return f"{self.partition}/part-{self.number:04d}"


def split(rows: dict[str, int], rows_per_part: int) -> Iterator[Part]:
    for partition, count in rows.items():
        for number, first_row in enumerate(range(0, count, rows_per_part)):
            yield Part(partition, number, first_row, min(rows_per_part, count - first_row))


def request(config: dict, seed: int, part: Part) -> bytes:
    """The settings that the C++ program reads from its standard input."""
    lines = [
        ("seed", seed),
        ("partition", PARTITIONS.index(part.partition)),
        ("first_row", part.first_row),
        ("rows", part.rows),
        ("largest_deviation", config["sampling"]["largest_deviation"]),
        ("alo", *(config["alo"][name] for name in ALO)),
    ]
    for stratum in config["stress_strata" if part.partition == "stress" else "strata"]:
        bounds = (bound for name in RANGES for bound in stratum[name])
        lines.append(("stratum", stratum["weight"], stratum["type"], *bounds))
    return "\n".join(" ".join(map(str, line)) for line in lines).encode()


def numpy_file(rows: int, data: bytes) -> bytes:
    """A NumPy file (format 1.0) that holds one record of doubles per row."""
    columns = [(name, "<f8") for name in COLUMNS]
    header = repr({"descr": columns, "fortran_order": False, "shape": (rows,)})
    header += " " * (-(len(header) + 11) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode() + data


def write(path: Path, content: bytes) -> None:
    """Write a file completely or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(path)


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def as_json(value: dict) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def git(*arguments: str) -> str:
    command = ["git", "-C", str(ROOT), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="directory to write")
    parser.add_argument("--small", action="store_true", help="the small dataset that CI checks")
    parser.add_argument("--expect", type=Path, help="manifest that the result must match")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--program", type=Path, default=PROGRAM)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    options = parser.parse_args(arguments)

    config = tomllib.loads(options.config.read_text(encoding="utf-8"))
    size = config["small" if options.small else "full"]
    if options.small and "final" in size["rows"]:
        sys.exit("the small dataset must not have a final partition")
    if not options.small and git("status", "--porcelain"):
        sys.exit("commit your changes first, so that the dataset belongs to a commit")
    parts = list(split(size["rows"], size["rows_per_part"]))
    program = options.program.resolve()
    made_by = {
        "config_sha256": digest(options.config.read_bytes()),
        "program_sha256": digest(program.read_bytes()),
    }
    records = {part: options.output / "records" / f"{part.name}.json" for part in parts}
    done = {part: json.loads(path.read_bytes()) for part, path in records.items() if path.exists()}
    if any({name: record[name] for name in made_by} != made_by for record in done.values()):
        sys.exit(f"{options.output} holds parts made by another version; use an empty directory")

    def generate(part: Part) -> dict:
        settings = request(config, size["seed"], part)
        result = subprocess.run([program], input=settings, stdout=subprocess.PIPE)
        if result.returncode != 0 or len(result.stdout) != part.rows * len(COLUMNS) * 8:
            sys.exit(f"could not generate {part.name}")
        content = numpy_file(part.rows, result.stdout)
        write(options.output / f"{part.name}.npy", content)
        record = {"rows": part.rows, "sha256": digest(content), **made_by}
        write(records[part], as_json(record))
        return record

    start = time.monotonic()
    missing = [part for part in parts if part not in done]
    print(f"{len(parts)} parts, {len(done)} already done", flush=True)
    with ThreadPoolExecutor(options.jobs) as pool:
        tasks = {pool.submit(generate, part): part for part in missing}
        try:
            for count, task in enumerate(as_completed(tasks), 1):
                done[tasks[task]] = task.result()
                seconds = time.monotonic() - start
                name = tasks[task].name
                print(f"{count}/{len(missing)} after {seconds:.0f} s: {name}", flush=True)
        finally:
            pool.shutdown(cancel_futures=True)

    files = {
        f"{part.name}.npy": {"rows": done[part]["rows"], "sha256": done[part]["sha256"]}
        for part in parts
    }
    build = subprocess.run([program, "--build"], capture_output=True, text=True, check=True)
    manifest = {
        "name": config["name"] + ("-small" if options.small else ""),
        "columns": COLUMNS,
        "files": files,
        "config": config,
        "made_by": {
            **made_by,
            "commit": git("rev-parse", "HEAD"),
            "build": build.stdout.strip(),
            "command": " ".join(["python3", "scripts/generate_american_dataset.py", *sys.argv[1:]]),
            "cpu": cpu_model(),
            "cores": options.jobs,
        },
    }
    write(options.output / "manifest.json", as_json(manifest))
    print(f"wrote {options.output / 'manifest.json'}")

    if options.expect:
        expected = json.loads(options.expect.read_bytes())["files"]
        if expected != files:
            changed = [name for name in files if files[name] != expected.get(name)]
            sys.exit(f"these files differ from {options.expect}: {', '.join(changed)}")
        print(f"every file matches {options.expect}")


if __name__ == "__main__":
    main()
