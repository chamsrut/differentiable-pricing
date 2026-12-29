#!/usr/bin/env python3
"""Check the training labels for options on stocks with cash dividends (gate 1 of task 10C).

    python3 scripts/check_american_dividend_labels.py
    python3 scripts/check_american_dividend_labels.py --record artifacts/.../report.json

It prices random problems that belong to no partition with the solver of the labels, with the same
solver at its finest setting, and with the PDE. It uses every core. The problems are split into
pieces of about a minute. Each piece writes one file, and a piece whose file exists is skipped, so a
stopped run can be continued. The files of another commit or machine are in another directory, so
they never mix. At the end, report.json holds every error, and the script fails if one is too large.
With --record, it only adds a finished report to the record of task 10C in Git.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Iterable
from pathlib import Path

from american_dividend_config import CONFIG, load, request
from generate_american_dataset import ROOT, as_json, build, cpu_model, digest, git, own_copy, write

ARTIFACTS = ROOT / "artifacts/american-dividend-labels-v1"
RECORD = ROOT / "docs/american-dividend-attempts.jsonl"
PIECE = 32  # problems

GREEKS = ("price", "delta", "gamma", "vega", "theta", "rho")
# From the units of the programs to those of the limits. Prices, vega, theta, and rho are also
# divided by the spot.
SCALES = {"price": 1.0, "delta": 1.0, "gamma": 1.0, "vega": 1.0, "theta": 1 / 365, "rho": 0.01}
PER_SPOT = {"price", "vega", "theta", "rho"}

PRICES = (
    "puts: labels with PDE",
    "puts: PDE with the grid before",
    "calls: PDE with the grid before",
)
CHANGES = ("puts: changes of labels with PDE", "calls: changes of PDE with the grid before")
CHECKS = {
    "labels with reference, price",
    *(f"{pair}, {error}" for pair in PRICES for error in ("price", "largest")),
    *(f"{pair}, {greek}" for pair in CHANGES for greek in GREEKS[1:]),
}

Row = dict
Values = Callable[[Row], list[float]]


def summary(errors: Iterable[float]) -> dict[str, float]:
    """The root of the mean square, and the largest."""
    found = list(errors)
    if not found or not all(map(math.isfinite, found)):
        raise ValueError("an error is missing or not finite")
    return {
        "count": len(found),
        "rmse": math.sqrt(sum(error * error for error in found) / len(found)),
        "largest": max(map(abs, found)),
    }


def errors(rows: list[Row], left: Values, right: Values) -> dict[str, dict[str, float]]:
    """How far two methods are apart, in the units of the limits."""
    result = {}
    for index, name in enumerate(GREEKS[: len(left(rows[0]))]):
        result[name] = summary(
            SCALES[name]
            * (left(row)[index] - right(row)[index])
            / (row["spot"][0] if name in PER_SPOT else 1.0)
            for row in rows
        )
    return result


def greeks(row: Row, name: str) -> list[float]:
    """The Greeks of the labels or the reference, with gamma for a move of 1%."""
    price, delta, gamma, vega, theta, rho = row[name]
    return [price, delta, 0.01 * row["spot"][0] * gamma, vega, theta, rho]


def get(name: str) -> Values:
    return lambda row: row[name]


def price(name: str, grid: int) -> Values:
    return lambda row: [row[name][grid]]


def compare(rows: list[Row], check: dict) -> dict[str, dict[str, dict[str, float]]]:
    """Every comparison of gate 1, by its name."""
    before, finest = (f"call_changes_{grid}" for grid in check["call_grids"])
    (put_grid,) = check["put_grids"]
    return {
        "labels with reference": errors(
            rows, lambda row: greeks(row, "labels"), lambda row: greeks(row, "reference")
        ),
        "puts: labels with PDE": errors(
            rows, lambda row: row["labels"][:1], price("put_prices", -1)
        ),
        "puts: PDE with the grid before": errors(
            rows, price("put_prices", -1), price("put_prices", -2)
        ),
        "calls: PDE with the grid before": errors(
            rows, price("call_prices", -1), price("call_prices", -2)
        ),
        "puts: changes of labels with PDE": errors(
            rows, get("label_changes"), get(f"put_changes_{put_grid}")
        ),
        "calls: changes of PDE with the grid before": errors(rows, get(finest), get(before)),
    }


def judge(found: dict[str, dict[str, dict[str, float]]], limits: dict) -> dict[str, dict]:
    """The checks of gate 1, their limits, and whether they passed."""
    checks = {
        "labels with reference, price": (
            found["labels with reference"]["price"]["rmse"],
            limits["reference_price"],
        )
    }
    for name in PRICES:
        error = found[name]["price"]
        checks[f"{name}, price"] = (error["rmse"], limits["pde_price"])
        checks[f"{name}, largest"] = (error["largest"], limits["pde_price_largest"])
    for name in GREEKS[1:]:
        for pair in CHANGES:
            checks[f"{pair}, {name}"] = (found[pair][name]["rmse"], limits[name])
    return {
        name: {"error": error, "limit": limit, "passed": error <= limit}
        for name, (error, limit) in checks.items()
    }


def record(report: Path, gate: int, checks: Collection[str], path: Path = RECORD) -> None:
    """Adds a finished report of a gate with these checks to the record, once."""
    from differentiable_pricing.ml.american_network_record import add_entry

    content = report.read_bytes()
    found = json.loads(content)
    if found.get("gate") != gate or set(found["checks"]) != set(checks):
        raise ValueError(f"{report} is not a finished report of gate {gate}")
    passed = all(check["passed"] is True for check in found["checks"].values())
    key = {"gate": gate, "report_sha256": digest(content)}
    entry = {"gate": gate, "passed": passed, **key}
    add_entry(path, "gate", {**entry, **found, **entry}, once=key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", type=Path, metavar="REPORT")
    report_to_record = parser.parse_args().record
    if report_to_record is not None:
        record(report_to_record, 1, CHECKS)
        return
    if git("status", "--porcelain"):
        sys.exit("commit your changes first, so that the results belong to a commit")
    config = load()
    check = config["label_check"]
    program, program_sha256 = own_copy(build("dp_compare_dividend_labels"), ARTIFACTS / "programs")
    made_by = {
        "commit": git("rev-parse", "HEAD"),
        "command": "python3 scripts/check_american_dividend_labels.py",
        "config_sha256": digest(CONFIG.read_bytes()),
        "program_sha256": program_sha256,
        "cpu": cpu_model(),
    }
    output = ARTIFACTS / digest(as_json(made_by))[:12]
    rows = []
    start = time.monotonic()
    for first in range(0, check["rows"], PIECE):
        path = output / f"rows-{first:05d}.jsonl"
        if not path.exists():
            count = min(PIECE, check["rows"] - first)
            settings = [
                ("seed", check["seed"]),
                ("partition", 0),
                ("first_row", first),
                ("rows", count),
                ("corners", check["corners"]),
                *(
                    (name, len(check[name]), *check[name])
                    for name in ("price_grids", "put_grids", "call_grids")
                ),
            ]
            asked = request(config["range"]["promised"], config["strata"], settings)
            result = subprocess.run([program], input=asked, stdout=subprocess.PIPE, check=True)
            write(path, result.stdout)
            done = f"{first + count} of {check['rows']} problems"
            print(f"{done} after {time.monotonic() - start:.0f} s", flush=True)
        rows += [json.loads(line) for line in path.read_text().splitlines()]
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != made_by["commit"]:
        sys.exit(f"the repository changed during the run; go back to {made_by['commit']}")

    found = compare(rows, check)
    checks = judge(found, config["label_limits"])
    corners = [row for row in rows if row["stratum"] == "corner"]
    report = {
        "gate": 1,
        **made_by,
        "prices": len(rows),
        "checks": checks,
        "errors": found,
        "errors_at_corners": compare(corners, check),
        "prices_with_mixed_steps": sum(any(row["put_mixed_steps"]) for row in rows),
    }
    write(output / "report.json", as_json(report))
    for name, result in checks.items():
        verdict = "passed" if result["passed"] else "FAILED"
        print(f"{verdict}: {name}: {result['error']:.2e}, limit {result['limit']:.1e}")
    print(f"wrote {output / 'report.json'}")
    if not all(result["passed"] for result in checks.values()):
        sys.exit("gate 1 failed, which stops task 10C")


if __name__ == "__main__":
    main()
