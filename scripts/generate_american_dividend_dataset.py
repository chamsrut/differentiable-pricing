#!/usr/bin/env python3
"""Generate the dataset for American options on stocks that pay cash dividends (task 10C).

    python3 scripts/generate_american_dividend_dataset.py
    python3 scripts/generate_american_dividend_dataset.py --partitions train validation

configs/american_dividend_dataset_v1.toml holds every choice. The C++ program is built first, so it
always matches the source, and the run uses its own copy of it. It uses every core. The dataset is
written in parts, as NumPy files with named columns. Each finished part gets a completion record.
When a stopped run is started again, only parts that are missing or damaged are made. Parts of
another version are refused.

A machine that needs only some partitions builds just those, and --expect compares them with the
manifest of the whole dataset.

The final partition is written like the others, and nothing here looks at it again, not even to see
whether the file is still there. Its digest is computed in memory, and nothing about its rows is
printed.
"""

import argparse
import fcntl
import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from american_dividend_config import RANGE, flat, load, ranges, request
from generate_american_dataset import (
    PARTITIONS,
    ROOT,
    Part,
    as_json,
    build,
    cpu_model,
    digest,
    git,
    own_copy,
    split,
    write,
)

CONFIG = ROOT / "configs/american_dividend_dataset_v1.toml"
OUTPUT = ROOT / "data/american-dividend-v1"
DIVIDENDS = 14  # the arrays have room for so many

Column = tuple[str, int]  # its name, and how many numbers a row has in it


def columns(partition: str, spots: int) -> list[Column]:
    """What the C++ program writes for each problem, in its order.

    All amounts are in units of the strike. Vega and rho are per unit of the volatility and the
    rate, and theta is per year. `near_boundary` holds a spot and its six values, or NaN if nobody
    may exercise today. `call` holds the six values of a call at the first spot. The six values are
    price, delta, gamma, vega, theta, and rho.
    """
    problem = [
        *((name, 1) for name in ("rate", "yield", "volatility", "maturity", "dividends")),
        *(("date", DIVIDENDS), ("amount", DIVIDENDS), ("stratum", 1), ("replaced", 1)),
        *((name, spots) for name in ("spot", "price", "delta")),
    ]
    if partition == "train":
        return problem
    others = [(name, spots) for name in ("gamma", "vega", "theta", "rho")]
    return [*problem, *others, ("near_boundary", 7), ("call", 6)]


def row_bytes(table: list[Column]) -> int:
    return 8 * sum(count for _, count in table)


def fields(table: list[Column]) -> list[tuple]:
    """The same columns as NumPy describes them."""
    return [(name, "<f8") if count == 1 else (name, "<f8", (count,)) for name, count in table]


def numpy_file(table: list[Column], rows: int, data: bytes) -> bytes:
    """A NumPy file (format 1.0) that holds one record per row."""
    header = repr({"descr": fields(table), "fortran_order": False, "shape": (rows,)})
    header += " " * (-(len(header) + 11) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode() + data


def part_request(config: dict, problems: dict, seed: int, part: Part) -> bytes:
    """The settings that the C++ program reads from its standard input."""
    promised, trained = (ranges(problems, config)[name] for name in ("promised", "trained"))
    settings: list[tuple[object, ...]] = [
        ("seed", seed),
        ("partition", PARTITIONS.index(part.partition)),
        ("first_row", part.first_row),
        ("rows", part.rows),
        ("corners", 0),
        ("spots", config["spots"]),
        ("everything", int(part.partition != "train")),
        ("call_grid", config["call_grid"]),
    ]
    if part.partition == "train":
        return request(trained, config["train_strata"], settings)
    if part.partition == "stress":
        settings.append(("outside", *flat(promised, RANGE)))
        return request(config["stress_range"], config["stress_strata"], settings)
    return request(promised, problems["strata"], settings)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT, help="directory to write")
    parser.add_argument("--partitions", nargs="+", choices=PARTITIONS, help="only these")
    parser.add_argument("--small", action="store_true", help="the small dataset that CI checks")
    parser.add_argument("--expect", type=Path, help="manifest that the result must match")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--program", type=Path, help="use this program instead of building it")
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
    problems_file = ROOT / config["problems"]
    problems = load(problems_file)
    size = config["small" if options.small else "full"]
    if options.small and "final" in size["rows"]:
        sys.exit("the small dataset must not have a final partition")
    wanted = options.partitions or list(size["rows"])
    if unknown := set(wanted) - set(size["rows"]):
        sys.exit(f"this dataset has no partition {', '.join(sorted(unknown))}")
    if not options.small and git("status", "--porcelain"):
        sys.exit("commit your changes first, so that the dataset belongs to a commit")

    program = options.program or build("dp_generate_dividends")
    program, program_sha256 = own_copy(program, options.output)
    made_by = {
        "commit": git("rev-parse", "HEAD"),
        "config_sha256": digest(options.config.read_bytes()),
        "problems_sha256": digest(problems_file.read_bytes()),
        "program_sha256": program_sha256,
    }
    cpu = cpu_model()
    done: dict[str, dict] = {}
    start = time.monotonic()

    def finished(part: Part, record_file: Path, asked: bytes) -> dict | None:
        """The record of a part that is complete already."""
        if not record_file.exists():
            return None
        record = json.loads(record_file.read_bytes())
        version = {**made_by, "request_sha256": digest(asked)}
        if {name: record.get(name) for name in version} != version:
            sys.exit(f"{options.output} holds parts of another version; use an empty directory")
        if part.partition == "final":
            return record  # never look at the file
        path = options.output / f"{part.name}.npy"
        intact = path.exists() and digest(path.read_bytes()) == record["sha256"]
        return record if intact else None

    def generate(part: Part, record_file: Path, asked: bytes) -> dict:
        table = columns(part.partition, config["spots"])
        result = subprocess.run([program], input=asked, stdout=subprocess.PIPE)
        if result.returncode != 0 or len(result.stdout) != part.rows * row_bytes(table):
            sys.exit(f"could not generate {part.name}")
        content = numpy_file(table, part.rows, result.stdout)
        write(options.output / f"{part.name}.npy", content)
        record = {
            "rows": part.rows,
            "sha256": digest(content),
            "request_sha256": digest(asked),
            "cpu": cpu,
            **made_by,
        }
        write(record_file, as_json(record))
        return record

    parts = [
        part for part in split(size["rows"], size["rows_per_part"]) if part.partition in wanted
    ]
    for count, part in enumerate(parts, 1):
        asked = part_request(config, problems, size["seed"], part)
        record_file = options.output / "records" / f"{part.name}.json"
        record = finished(part, record_file, asked)
        done[part.name] = record or generate(part, record_file, asked)
        seconds = time.monotonic() - start
        found = "was there already" if record else "is ready"
        print(f"{count}/{len(parts)} after {seconds:.0f} s: {part.name} {found}", flush=True)

    listed = {
        f"{name}.npy": {"rows": record["rows"], "sha256": record["sha256"]}
        for name, record in done.items()
    }
    if options.expect:
        expected = json.loads(options.expect.read_bytes())["files"]
        same = {name: expected.get(name) for name in listed}
        complete = set(listed) == {name for name in expected if name.split("/")[0] in set(wanted)}
        if same != listed or not complete:
            sys.exit(f"the files differ from {options.expect}")
        print(f"every file matches {options.expect}")
    if options.partitions:
        return  # only the whole dataset has a manifest

    compiled = subprocess.run([program, "--build"], capture_output=True, text=True, check=True)
    manifest = {
        "name": config["name"] + ("-small" if options.small else ""),
        "columns": {name: columns(name, config["spots"]) for name in ("train", "validation")},
        "files": listed,
        "config": config,
        "made_by": {
            **made_by,
            "build": compiled.stdout.strip(),
            "command": " ".join(["python3", f"scripts/{Path(__file__).name}", *sys.argv[1:]]),
            "cpus": sorted({record["cpu"] for record in done.values()}),
        },
    }
    write(options.output / "manifest.json", as_json(manifest))
    print(f"wrote {options.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
