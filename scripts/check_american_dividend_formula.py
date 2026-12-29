#!/usr/bin/env python3
"""Check the pricing formula for puts on stocks with cash dividends (gate 2 of task 10C).

    python3 scripts/check_american_dividend_formula.py
    python3 scripts/check_american_dividend_formula.py --record artifacts/.../report.json

The pricer gets the exercise boundary from a network, and the price from a formula. This check gives
the formula the exact boundary, from the solver of the labels at its finest setting. So it shows how
far the formula itself is off, before any training. It takes the random problems of gate 1, which
belong to no partition. Every put that may be exercised today is also priced near its boundary.

The pricer has other code for processors without AVX-512, so two builds are checked, and the machine
has to have AVX-512. With four cores, this takes less than a minute. The script fails if an error is
too large. With --record, it only adds a finished report to the record of task 10C in Git.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from american_dividend_config import CONFIG, load, request
from check_american_dividend_labels import Row, record, summary
from generate_american_dataset import ROOT, as_json, build, cpu_model, digest, git, own_copy, write

ARTIFACTS = ROOT / "artifacts/american-dividend-formula-v1"
PROGRAMS = {
    "native": "dp_check_dividend_formula",
    "portable": "dp_check_dividend_formula_portable",
}
# The RMSE of the price, in units of the spot, from the specification.
LIMITS = {"all": 1e-6, "near the boundary": 2e-6}
CHECKS = {f"{build_name}, {part}" for build_name in PROGRAMS for part in LIMITS}


def read(output: bytes, build_name: str, problems: int) -> list[Row]:
    """The rows of one build: both spots of every problem, and some near the boundary."""
    about, *rows = map(json.loads, output.splitlines())
    if about["avx512"] is not (build_name == "native"):
        raise ValueError(f"the {build_name} build does not use the code that it should check")
    spots = Counter(row["row"] for row in rows if not row["near_boundary"])
    if spots != dict.fromkeys(range(problems), 2):
        raise ValueError("a problem or one of its spots is missing")
    return rows


def error(row: Row) -> float:
    reference, formula = row["reference_and_formula"]
    return (formula - reference) / row["spot"][0]


def errors(rows: list[Row]) -> dict[str, dict]:
    """The errors of one build. The corners of the range are also a part of all prices."""
    held = [row for row in rows if len(row["reference_and_formula"]) == 2]
    spots = [row for row in held if not row["near_boundary"]]
    parts = {
        "all": spots,
        "near the boundary": [row for row in held if row["near_boundary"]],
        "corners": [row for row in spots if row["stratum"] == "corner"],
    }
    return {
        name: {
            **summary(map(error, part)),
            "row_of_largest": max(part, key=lambda row: abs(error(row)))["row"],
        }
        for name, part in parts.items()
    }


def judge(found: dict[str, dict[str, dict]]) -> dict[str, dict]:
    """The checks of gate 2 for each build, their limits, and whether they passed."""
    return {
        f"{build_name}, {part}": {
            "error": parts[part]["rmse"],
            "limit": limit,
            "passed": parts[part]["rmse"] <= limit,
        }
        for build_name, parts in found.items()
        for part, limit in LIMITS.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", type=Path, metavar="REPORT")
    report_to_record = parser.parse_args().record
    if report_to_record is not None:
        record(report_to_record, 2, CHECKS)
        return
    if git("status", "--porcelain"):
        sys.exit("commit your changes first, so that the results belong to a commit")
    config = load()
    check = config["label_check"]
    settings = [
        ("seed", check["seed"]),
        ("partition", 0),
        ("first_row", 0),
        ("rows", check["rows"]),
        ("corners", check["corners"]),
    ]
    asked = request(config["range"]["promised"], config["strata"], settings)
    programs = {
        name: own_copy(build(target), ARTIFACTS / "programs") for name, target in PROGRAMS.items()
    }
    made_by = {
        "commit": git("rev-parse", "HEAD"),
        "command": "python3 scripts/check_american_dividend_formula.py",
        "config_sha256": digest(CONFIG.read_bytes()),
        "program_sha256": {name: sha256 for name, (_, sha256) in programs.items()},
        "cpu": cpu_model(),
    }
    output = ARTIFACTS / digest(as_json(made_by))[:12]
    rows = {}
    for name, (program, _) in programs.items():
        print(f"pricing {check['rows']} problems with the {name} build", flush=True)
        result = subprocess.run([program], input=asked, stdout=subprocess.PIPE, check=True)
        write(output / f"{name}.jsonl", result.stdout)
        rows[name] = read(result.stdout, name, check["rows"])
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != made_by["commit"]:
        sys.exit(f"the repository changed during the run; go back to {made_by['commit']}")

    found = {name: errors(lines) for name, lines in rows.items()}
    checks = judge(found)
    corners = [row for row in rows["native"] if row["stratum"] == "corner"]
    report = {
        "gate": 2,
        **made_by,
        "problems": check["rows"],
        # Some corners come up more than once.
        "distinct_corners": len(
            {(*row["rate_yield_volatility_maturity"], *row["dividends"]) for row in corners}
        ),
        "exercised_today": {
            name: sum(len(row["reference_and_formula"]) == 1 for row in lines)
            for name, lines in rows.items()
        },
        "checks": checks,
        "errors": found,
    }
    write(output / "report.json", as_json(report))
    for name, verdict in checks.items():
        word = "passed" if verdict["passed"] else "FAILED"
        print(f"{word}: {name}: RMSE {verdict['error']:.2e}, limit {verdict['limit']:.0e}")
    print(f"wrote {output / 'report.json'}")
    if not all(verdict["passed"] for verdict in checks.values()):
        sys.exit("gate 2 failed, which stops task 10C")


if __name__ == "__main__":
    main()
