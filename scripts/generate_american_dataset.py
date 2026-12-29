#!/usr/bin/env python3
"""Generate the American option dataset (task 10A).

    python3 scripts/generate_american_dataset.py --output data/american-option-v2

configs/american_dataset_v2.toml holds every choice. The C++ program is built first, so it always
matches the source, and the run uses its own copy of it, so a later build changes nothing. The
dataset is written in parts, one per core at a time, as NumPy files with named columns. Each
finished part gets a completion record. When a stopped run is started again, only parts that are
missing or damaged are made. Parts of another version are refused.

The final partition is written like the others, and nothing here looks at it again, not even to see
whether the file is still there. Its digest is computed in memory, and nothing about its rows is
printed.
"""

import argparse
import fcntl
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
BUILD = ROOT / "build/fast"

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


def write(path: Path, content: bytes, mode: int = 0o644) -> None:
    """Write a file completely or not at all. It survives a crash of the machine from here on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as stream:
        os.fchmod(stream.fileno(), mode)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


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


def build(program: str) -> Path:
    """One of the C++ programs, compiled from the source as it is now."""
    configure = ["cmake", "-S", str(ROOT / "cpp/fast"), "-B", str(BUILD)]
    configure.append("-DCMAKE_BUILD_TYPE=Release")
    compile_it = ["cmake", "--build", str(BUILD), "--target", program, "--parallel"]
    BUILD.mkdir(parents=True, exist_ok=True)
    with (BUILD / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one build at a time
        for command in (configure, compile_it):
            subprocess.run(command, stdout=subprocess.DEVNULL, check=True)
    return BUILD / program


def own_copy(program: Path, directory: Path) -> tuple[Path, str]:
    """A copy of a program that no later build can change, and its digest."""
    content = program.read_bytes()
    copy = directory / f"{program.name}-{digest(content)[:12]}"
    write(copy, content, mode=0o755)
    return copy.resolve(), digest(content)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="directory to write")
    parser.add_argument("--small", action="store_true", help="the small dataset that CI checks")
    parser.add_argument("--expect", type=Path, help="manifest that the result must match")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--program", type=Path, help="use this program instead of building it")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    options = parser.parse_args(arguments)

    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"another run is writing to {options.output}")
        make_dataset(options)


def make_dataset(options: argparse.Namespace) -> None:
    config = tomllib.loads(options.config.read_text(encoding="utf-8"))
    size = config["small" if options.small else "full"]
    if options.small and "final" in size["rows"]:
        sys.exit("the small dataset must not have a final partition")
    if not options.small and git("status", "--porcelain"):
        sys.exit("commit your changes first, so that the dataset belongs to a commit")
    program, program_sha256 = own_copy(options.program or build("dp_generate"), options.output)
    made_by = {
        "commit": git("rev-parse", "HEAD"),
        "config_sha256": digest(options.config.read_bytes()),
        "program_sha256": program_sha256,
    }
    cpu = cpu_model()
    parts = list(split(size["rows"], size["rows_per_part"]))
    requests = {part: request(config, size["seed"], part) for part in parts}
    records = {part: options.output / "records" / f"{part.name}.json" for part in parts}
    files = {part: options.output / f"{part.name}.npy" for part in parts}

    def is_done(part: Part, record: dict) -> bool:
        if part.partition == "final":
            return True  # never look at the file
        return files[part].exists() and digest(files[part].read_bytes()) == record["sha256"]

    done = {}
    for part, path in records.items():
        if path.exists():
            record = json.loads(path.read_bytes())
            version = {**made_by, "request_sha256": digest(requests[part])}
            if {name: record.get(name) for name in version} != version:
                sys.exit(f"{options.output} holds parts of another version; use an empty directory")
            if is_done(part, record):
                done[part] = record

    def generate(part: Part) -> dict:
        result = subprocess.run([program], input=requests[part], stdout=subprocess.PIPE)
        if result.returncode != 0 or len(result.stdout) != part.rows * len(COLUMNS) * 8:
            sys.exit(f"could not generate {part.name}")
        content = numpy_file(part.rows, result.stdout)
        write(files[part], content)
        record = {
            "rows": part.rows,
            "sha256": digest(content),
            "request_sha256": digest(requests[part]),
            "cpu": cpu,
            **made_by,
        }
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

    listed = {
        f"{part.name}.npy": {"rows": done[part]["rows"], "sha256": done[part]["sha256"]}
        for part in parts
    }
    compiled = subprocess.run([program, "--build"], capture_output=True, text=True, check=True)
    manifest = {
        "name": config["name"] + ("-small" if options.small else ""),
        "columns": COLUMNS,
        "files": listed,
        "config": config,
        "made_by": {
            **made_by,
            "build": compiled.stdout.strip(),
            "command": " ".join(["python3", "scripts/generate_american_dataset.py", *sys.argv[1:]]),
            "cpus": sorted({record["cpu"] for record in done.values()}),
        },
    }
    write(options.output / "manifest.json", as_json(manifest))
    print(f"wrote {options.output / 'manifest.json'}")

    if options.expect:
        expected = json.loads(options.expect.read_bytes())["files"]
        if expected != listed:
            changed = [name for name in listed if listed[name] != expected.get(name)]
            sys.exit(f"these files differ from {options.expect}: {', '.join(changed)}")
        print(f"every file matches {options.expect}")


if __name__ == "__main__":
    main()
