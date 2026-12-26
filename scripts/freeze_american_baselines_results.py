#!/usr/bin/env python3
"""Freeze the reviewed measurements of task 10A, or check the frozen copy.

    python3 scripts/freeze_american_baselines_results.py --report R --manifest M
    python3 scripts/freeze_american_baselines_results.py --check

R is the report.json of scripts/run_american_baselines.py, and M is the manifest.json of the full
dataset, both made at the same commit. Freeze them only after a human has reviewed them. The frozen
results hold the digests of both files. --check reads committed files only: it computes the digests
again, applies the acceptance gates again, and draws the chart again.
"""

import argparse
import json
import math
import sys
import tomllib
from itertools import pairwise, product
from pathlib import Path

from generate_american_dataset import CONFIG, ROOT, as_json, digest, split, write

RESULTS = ROOT / "docs/results/american_baselines_results_v1.json"
MANIFEST = ROOT / "docs/results/american_dataset_v2_manifest.json"
CHART = ROOT / "docs/figures/american_baselines_error_time.svg"

# Task 10A, gate 3: how closely the reference must agree with a finer setting and with a tree.
REFERENCE_LIMIT = 1e-7
TREE = "tree 131072"
GRIDS = ("grid 1600x533", "grid 3200x1066", "grid 6400x2133")
BOUNDARY = " at the boundary"  # ends the name of a comparison made there
# Gate 4: a method that takes longer than this per price, in nanoseconds, may lack a batch time.
BATCHED_BELOW = 50_000
LISTS = ("random", "near_boundary", "chain", "stress")
TIMED_LISTS = ("random", "chain")


def mix_ups(report: dict, manifest: dict, config: bytes) -> list[str]:
    """Signs that the report and the manifest are not from one final run of this configuration."""
    found = []
    made_by = manifest["made_by"]
    if {report["config_sha256"], made_by["config_sha256"]} != {digest(config)}:
        found.append("they were made with another configuration")
    if report["commit"] != made_by["commit"]:
        found.append("they were made at different commits")
    size = tomllib.loads(config.decode())["full"]
    full = {f"{part.name}.npy": part.rows for part in split(size["rows"], size["rows_per_part"])}
    if {name: entry["rows"] for name, entry in manifest["files"].items()} != full:
        found.append("the manifest does not describe the full dataset")
    machines = [
        {name: value for name, value in rows[0].items() if name != "contracts"}
        for kind in ("errors", "times")
        for rows in report[kind].values()
    ]
    if any(machine != machines[0] for machine in machines):
        found.append("the measurements come from different machines or builds")
    return found


def failed_gates(report: dict, limits: dict[str, float]) -> list[str]:
    """The acceptance gates of task 10A that the measured numbers do not meet."""
    failures = []
    for name in LISTS:
        failures += [f"{problem} ({name})" for problem in label_problems(report, name, limits)]
        failures += [f"{problem} ({name})" for problem in benchmark_problems(report, name)]
    return failures


def label_problems(report: dict, name: str, limits: dict[str, float]) -> list[str]:
    rows = {row["compared"]: row for row in report["labels"][name]}

    def error(compared: str, quantity: str = "price", kind: str = "rmse") -> float:
        return rows[compared][f"{quantity}_error"][kind]

    problems = []
    # Options without an exercise boundary cannot be moved to it. No other contract may be missing.
    listed = report["errors"][name][0]["contracts"]
    moved = rows[f"labels with reference{BOUNDARY}"]["contracts"]
    if moved < 0.75 * listed:
        problems.append("3 to 6: too few contracts at the boundary")
    for compared, row in rows.items():
        expected = moved if compared.endswith(BOUNDARY) else listed
        if "grid" in compared:
            expected = math.ceil(expected / 4)
        if row["contracts"] != expected:
            problems.append(f"3 to 6: contracts are missing in '{compared}'")

    if error(f"{TREE} with reference") > REFERENCE_LIMIT:
        problems.append("3: the tree does not agree with the reference")
    grids = [error(f"{grid} with reference") for grid in GRIDS]
    if any(fine >= coarse and fine > REFERENCE_LIMIT for coarse, fine in pairwise(grids)):
        problems.append("3: a finer grid does not move towards the reference")
    for place in ("", BOUNDARY):
        theory = ("theory",) if place else ()
        if error(f"finer ALO with reference{place}") > REFERENCE_LIMIT:
            problems.append(f"3: a finer setting changes the reference{place}")
        for other in ("reference", TREE, *theory):
            if error(f"labels with {other}{place}") > limits["price_rmse"]:
                problems.append(f"5: label prices against the {other}{place}")
        for other, quantity in product(("reference", GRIDS[-1], *theory), ("delta", "vega")):
            if any(
                error(f"labels with {other}{place}", quantity, kind) > limits[f"{quantity}_{kind}"]
                for kind in ("rmse", "largest")
            ):
                problems.append(f"6: label {quantity} against the {other}{place}")
    return problems


def benchmark_problems(report: dict, name: str) -> list[str]:
    machine, *measured = report["errors"][name]
    settings: dict[str, set[str]] = {}
    for row in measured:
        settings.setdefault(row["method"], set()).add(row["setting"])
    problems = [
        f"4: {method} has fewer than four settings"
        for method, values in settings.items()
        if values != {"-"} and len(values) < 4
    ]
    if settings.keys() != LABELS.keys():
        problems.append("4: a method is missing")
    if name in TIMED_LISTS:
        timed = report["times"][name][1:]
        if [(row["method"], row["setting"]) for row in timed] != [
            (row["method"], row["setting"]) for row in measured
        ]:
            problems.append("4: not every method is timed")
        for row in measured:
            if row["priced"] != machine["contracts"]:
                problems.append(f"4: {row['method']} did not price every contract")
        for row, quantity in product(timed, ("price", "with_greeks")):
            fast = row[f"one_{quantity}_ns"]["median"] < BATCHED_BELOW
            if fast and row[f"batch_{quantity}_ns"] is None:
                problems.append(f"4: {row['method']} has no batch time")
    return problems


def frozen_text(report: dict, manifest: bytes) -> str:
    """The report as JSON with one measurement per line, after the digests of both files."""
    digests = {"report_sha256": digest(as_json(report)), "manifest_sha256": digest(manifest)}
    lines = []
    for name, value in {**digests, **report}.items():
        if isinstance(value, dict):
            groups = []
            for contracts, rows in value.items():
                body = ",\n".join("      " + json.dumps(row) for row in rows)
                groups.append(f"    {json.dumps(contracts)}: [\n{body}\n    ]")
            lines.append(f"  {json.dumps(name)}: {{\n" + ",\n".join(groups) + "\n  }")
        else:
            lines.append(f"  {json.dumps(name)}: {json.dumps(value)}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


# --- Chart ----------------------------------------------------------------------------------------

INK, MUTED, GRID, SURFACE = "#172033", "#536078", "#dce2ea", "#ffffff"
OWN, CLASSICAL = "#f47230", "#257de0"
WIDTH, HEIGHT = 1000, 640
LEFT, RIGHT, TOP, BOTTOM = 92, 960, 118, 560
FASTEST, SLOWEST = 0.05, 1e6  # microseconds
SMALLEST, LARGEST = 1e-9, 2e-2

# Where each method is named: the index of a setting, and the offset of the text from it.
LABELS = {
    "Existing tree": (-1, 12, 5, "start", "Project's tree"),
    "Existing PDE": (-1, 12, 5, "start", "Project's PDE"),
    "Vectorized tree": (-1, 12, 5, "start", "Same tree, vectorized"),
    "Extrapolated tree": (-1, 4, 21, "end", "Tree with extrapolation"),
    "Direct-solve PDE": (-1, 12, 5, "start", "PDE, direct solve"),
    "ALO": (-1, 12, 5, "start", "ALO"),
    "Interpolation table": (-1, -6, 22, "middle", "Table"),
    "European floor": (0, 12, 5, "start", "European price"),
    "Bjerksund-Stensland": (0, 12, 2, "start", "Bjerksund-Stensland"),
    "QD+": (0, 12, 8, "start", "QD+"),
}


def across(microseconds: float) -> float:
    share = math.log(microseconds / FASTEST) / math.log(SLOWEST / FASTEST)
    return LEFT + share * (RIGHT - LEFT)


def down(error: float) -> float:
    share = math.log(LARGEST / error) / math.log(LARGEST / SMALLEST)
    return TOP + share * (BOTTOM - TOP)


def text(x: float, y: float, value: str, size: int, anchor: str = "start", fill: str = INK) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{fill}">{value}</text>'
    )


def line(x1: float, y1: float, x2: float, y2: float, stroke: str) -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}"/>'


def chart(report: dict) -> str:
    """Error against time per price on random contracts, one price at a time."""
    machine, *errors = report["errors"]["random"]
    times = {(row["method"], row["setting"]): row for row in report["times"]["random"][1:]}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">',
        "<title>Error and time per price of every American pricer</title>",
        "<style>text { font-family: Inter, ui-sans-serif, system-ui, sans-serif; }</style>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="18" fill="{SURFACE}"/>',
        f'<text x="36" y="42" font-size="23" font-weight="700" fill="{INK}">'
        "Error and time per price, one American option at a time</text>",
        text(
            36,
            68,
            f"{machine['contracts']:,} random contracts, one core of an "
            f"{machine['cpu']}. Lower left is better.",
            14,
            fill=MUTED,
        ),
    ]
    legend = ((36, OWN, "The project's own engines"), (252, CLASSICAL, "New baselines"))
    for x, color, name in legend:
        parts.append(f'<circle cx="{x + 5}" cy="91" r="5" fill="{color}"/>')
        parts.append(text(x + 17, 96, name, 13, fill=MUTED))

    ticks = (
        (0.1, "0.1 µs"),
        (1, "1 µs"),
        (10, "10 µs"),
        (100, "100 µs"),
        (1e3, "1 ms"),
        (1e4, "10 ms"),
        (1e5, "0.1 s"),
        (1e6, "1 s"),
    )
    for microseconds, name in ticks:
        parts.append(line(across(microseconds), TOP, across(microseconds), BOTTOM, GRID))
        parts.append(text(across(microseconds), BOTTOM + 22, name, 12, "middle", MUTED))
    for exponent in range(-9, -1):
        y = down(10.0**exponent)
        parts.append(line(LEFT, y, RIGHT, y, GRID))
        parts.append(
            f'<text x="{LEFT - 10}" y="{y + 4:.1f}" font-size="12" text-anchor="end" '
            f'fill="{MUTED}">10<tspan dy="-5" font-size="9">{exponent}</tspan></text>'
        )
    middle = (LEFT + RIGHT) / 2
    parts.append(text(middle, BOTTOM + 50, "Median time per price", 13, "middle", MUTED))
    parts.append(
        f'<text transform="translate(28 {(TOP + BOTTOM) / 2:.0f}) rotate(-90)" font-size="13" '
        f'text-anchor="middle" fill="{MUTED}">RMSE as a fraction of the discounted spot</text>'
    )

    names = []
    for method, (index, dx, dy, anchor, name) in LABELS.items():
        color = OWN if method.startswith("Existing") else CLASSICAL
        points = [
            (
                across(times[method, row["setting"]]["one_price_ns"]["median"] / 1e3),
                down(row["price_error"]["rmse"]),
            )
            for row in errors
            if row["method"] == method
        ]
        if len(points) > 1:
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            parts.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
                'stroke-linejoin="round" stroke-linecap="round"/>'
            )
        for x, y in points:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="{SURFACE}" '
                'stroke-width="2"/>'
            )
        x, y = points[index]
        names.append(text(x + dx, y + dy, name, 13, anchor))
    return "\n".join([*parts, *names, "</svg>"]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    if options.check == bool(options.report and options.manifest):
        parser.error("give either --check, or both --report and --manifest")

    report = json.loads((RESULTS if options.check else options.report).read_bytes())
    if options.check:
        # Without them this is the report again. They are computed anew below.
        del report["report_sha256"], report["manifest_sha256"]
    manifest = (MANIFEST if options.check else options.manifest).read_bytes()
    config = CONFIG.read_bytes()
    if found := mix_ups(report, json.loads(manifest), config):
        sys.exit("wrong files:\n  " + "\n  ".join(found))
    failures = failed_gates(report, tomllib.loads(config.decode())["label_limits"])
    if failures:
        sys.exit("gates not met:\n  " + "\n  ".join(failures))
    files = {
        RESULTS: frozen_text(report, manifest).encode(),
        MANIFEST: manifest,
        CHART: chart(report).encode(),
    }
    for path, content in files.items():
        if not options.check:
            write(path, content)
        elif path.read_bytes() != content:
            sys.exit(f"{path} is not what this script writes")
    print("frozen results ok" if options.check else "frozen; now run --check")


if __name__ == "__main__":
    main()
