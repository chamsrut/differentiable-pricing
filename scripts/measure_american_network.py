#!/usr/bin/env python3
"""Measure the errors of the C++ pricer that uses a small network (task 10B).

    python3 scripts/measure_american_network.py formula
    python3 scripts/measure_american_network.py accuracy ATTEMPT
    python3 scripts/measure_american_network.py shape ATTEMPT

``formula`` is gate 1: the price formula with the boundary of the label method in place of a
network. ``accuracy`` is gates 2 and 3 for a trained network: whether C++ and Python agree, and the
errors on the validation set. ``shape`` is gate 5: whether its prices move with the spot and the
volatility as they must. Each takes a minute or two on four cores and adds its result to the record
of task 10B.

All prices come from the C++ programs, so the errors include their rounding. The other scripts of
task 10B use the functions below.
"""

from __future__ import annotations

import argparse
import math
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final

import numpy as np
from differentiable_pricing.ml.american_network_data import (
    CONTRACT,
    LABELS,
    can_exercise_early,
    read_partition,
)
from differentiable_pricing.ml.american_network_record import add_entry
from differentiable_pricing.ml.american_network_shape import (
    exercise_values,
    exercised,
    flat_steps,
    rules,
    slopes,
    spot_lines,
    switches,
    volatility_lines,
)
from generate_american_dataset import (
    ALO,
    COLUMNS,
    ROOT,
    Part,
    as_json,
    build,
    cpu_model,
    digest,
    git,
    own_copy,
    request,
)
from generate_american_dataset import write as write_file

CONFIG: Final = ROOT / "configs/american_network_v1.toml"
PROCESSES: Final = 4
EXACT: Final = "Exact boundary"
REFERENCE: Final = ("ALO", "24/24/32/256")


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    """The settings of task 10B, with those of its dataset beside them."""
    config = tomllib.loads(path.read_text())
    config["sha256"] = digest(path.read_bytes())
    config["dataset_settings"] = tomllib.loads((ROOT / config["dataset_config"]).read_text())
    return config


def label_setting(config: Mapping[str, Any]) -> list[int]:
    return [config["dataset_settings"]["alo"][name] for name in ALO]


def farthest_spot(rows: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    """The largest log-moneyness, up or down, that the dataset has for contracts like these."""
    deviation = rows["volatility"] * np.sqrt(rows["maturity"])
    return np.minimum(
        config["near_boundary"]["largest_log_moneyness"],
        config["dataset_settings"]["sampling"]["largest_deviation"] * deviation,
    )


def require_clean_tree(config: Mapping[str, Any]) -> str:
    """The commit that a result belongs to. Only the record may have changed since."""
    changes = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True
    ).stdout.splitlines()
    if any(line[3:] != config["record"] for line in changes):
        sys.exit("commit your changes first, so that the results belong to a commit")
    return git("rev-parse", "HEAD")


# --- The C++ programs -----------------------------------------------------------------------------


class Programs:
    """Copies of the C++ programs, so that no later build can change them during a run."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.digests: dict[str, str] = {}
        self._paths: dict[str, Path] = {}

    def path(self, name: str) -> Path:
        if name not in self._paths:
            self._paths[name], self.digests[name] = own_copy(build(name), self.folder)
        return self._paths[name]

    def run(self, name: str, arguments: list[object], rows: np.ndarray, columns: int) -> np.ndarray:
        """Sends the contracts to one process, and reads this many numbers per line of output."""
        contracts = np.stack([rows[column] for column in CONTRACT], axis=1).astype("<f8")
        command = [str(self.path(name)), *map(str, arguments)]
        output = subprocess.run(
            command, input=contracts.tobytes(), stdout=subprocess.PIPE, check=True
        ).stdout
        return np.frombuffer(output, "<f8").reshape(-1, columns)

    def in_parallel(self, work: Callable[[np.ndarray], np.ndarray], rows: np.ndarray) -> np.ndarray:
        """Splits the contracts between four processes."""
        with ThreadPoolExecutor(PROCESSES) as pool:
            return np.concatenate(list(pool.map(work, np.array_split(rows, PROCESSES))))

    def draw(self, count: int, seed: int, config: Mapping[str, Any]) -> np.ndarray:
        """New contracts from the strata of the training data, with labels.

        A seed that the dataset does not use gives contracts that are not in it.
        """
        program = str(self.path("dp_generate"))
        size = math.ceil(count / PROCESSES)

        def one(first: int) -> bytes:
            part = Part("train", 0, first, min(size, count - first))
            asked = request(config["dataset_settings"], seed, part)
            return subprocess.run([program], input=asked, stdout=subprocess.PIPE, check=True).stdout

        with ThreadPoolExecutor(PROCESSES) as pool:
            output = b"".join(pool.map(one, range(0, count, size)))
        return np.frombuffer(output, [(name, "<f8") for name in COLUMNS]).copy()

    def price(self, method: str, setting: object, rows: np.ndarray) -> np.ndarray:
        """Price, delta, vega, and whether the method covers the contract, one row each."""
        self.path("dp_price")
        return self.in_parallel(lambda part: self.run("dp_price", [method, setting], part, 4), rows)

    def move_near_boundary(self, rows: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
        """The list near the boundary that belongs to a partition, with labels."""
        near = config["near_boundary"]
        arguments = [near["seed"], near["contracts"], near["most_deviations"]]
        arguments += [near["largest_log_moneyness"], *label_setting(config)]
        numbers = self.run("dp_near_boundary", arguments, rows, len(CONTRACT) + len(LABELS))
        return np.array(
            [tuple(line) for line in numbers],
            dtype=[(name, "<f8") for name in (*CONTRACT, *LABELS)],
        )

    def boundaries(self, rows: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
        """The spot over the strike of each unit put at which the label method exercises it now.

        NaN if the dataset has no contracts there. All contracts must be exercisable early.
        """
        self.path("dp_near_boundary")
        arguments: list[object] = [0, len(rows), 0, "inf", *label_setting(config)]
        columns = len(CONTRACT) + len(LABELS)
        moved = self.in_parallel(
            lambda part: self.run("dp_near_boundary", arguments, part, columns), rows
        )
        if len(moved) != len(rows):
            raise ValueError("a contract that is never exercised early has no boundary")
        moneyness = moved[:, 1] / moved[:, 2]
        found = np.where(moved[:, 0] == 1.0, 1.0 / moneyness, moneyness)
        return np.where(np.abs(np.log(found)) <= farthest_spot(rows, config), found, np.nan)


# --- Errors ---------------------------------------------------------------------------------------


def errors(rows: np.ndarray, results: np.ndarray, expected: np.ndarray | None = None) -> np.ndarray:
    """Errors of price, delta, and vega on the scale of the task, one row per contract.

    Prices and vegas are divided by spot * exp(-yield * maturity), deltas by the second factor.
    """
    if expected is None:
        expected = np.stack([rows[name] for name in LABELS], axis=1)
    carry = np.exp(-rows["dividend_yield"] * rows["maturity"])
    unit = rows["spot"] * carry
    return (results[:, :3] - expected[:, :3]) / np.stack((unit, carry, unit), axis=1)


def describe(values: np.ndarray) -> dict[str, float]:
    """The statistics that section 3 of the roadmap asks for."""
    size = np.abs(values)
    p95, p99 = np.quantile(size, (0.95, 0.99))
    return {
        "mean_absolute": float(size.mean()),
        "rmse": math.sqrt(float((values * values).mean())),
        "p95": float(p95),
        "p99": float(p99),
        "largest": float(size.max()),
        "bias": float(values.mean()),
    }


def summary(found: np.ndarray) -> dict[str, Any]:
    """The statistics of all three errors."""
    result: dict[str, Any] = {"contracts": len(found)}
    if len(found) > 0:
        result.update({name: describe(found[:, i]) for i, name in enumerate(LABELS)})
    return result


def groups(rows: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Which contracts belong together in the tables of a report."""
    call = rows["type"] == 1.0
    # Positive if the option is in the money.
    inside = np.log(rows["spot"] / rows["strike"]) * np.where(call, 1.0, -1.0)
    exercise = np.where(call, 1.0, -1.0) * (rows["spot"] - rows["strike"])
    early = can_exercise_early(rows)
    exercised = early & (rows["price"] <= exercise * (1.0 + 1e-12)) & (exercise > 0.0)

    def ranges(values: np.ndarray, ends: list[float], names: list[str]) -> dict[str, np.ndarray]:
        place = np.digitize(values, ends)
        return {name: place == index for index, name in enumerate(names)}

    return {
        "type": {"put": ~call, "call": call},
        "maturity": ranges(
            rows["maturity"],
            [7.0 / 365.0, 0.25, 1.0],
            ["up to a week", "up to 3 months", "up to a year", "longer"],
        ),
        "moneyness": ranges(
            inside,
            [-0.1, -0.02, 0.02, 0.1],
            [
                "more than 10% out of the money",
                "2% to 10% out of the money",
                "within 2% of the strike",
                "2% to 10% in the money",
                "more than 10% in the money",
            ],
        ),
        "volatility": ranges(
            rows["volatility"],
            [0.1, 0.2, 0.4],
            ["below 10%", "10% to 20%", "20% to 40%", "above 40%"],
        ),
        "exercise": {
            "never exercised early": ~early,
            "held": early & ~exercised,
            "exercised now": exercised,
        },
    }


def tables(rows: np.ndarray, found: np.ndarray) -> dict[str, Any]:
    """All statistics of a list of contracts."""
    early = can_exercise_early(rows)
    return {
        "all": summary(found),
        "can be exercised early": summary(found[early]),
        "groups": {
            title: {name: summary(found[chosen]) for name, chosen in parts.items()}
            for title, parts in groups(rows).items()
        },
    }


def compare_with_limits(statistics: Mapping[str, Any], limits: Mapping[str, float]) -> dict:
    """Every limit, such as price_rmse, with the value that was measured."""
    checks = {}
    for name, limit in limits.items():
        quantity, _, measure = name.partition("_")
        value = statistics[quantity][measure]
        checks[name] = {"value": value, "limit": limit, "passed": bool(value <= limit)}
    return checks


# --- Gates ----------------------------------------------------------------------------------------


def writable(value: Any) -> Any:
    """The same report with infinities and NaN as text, which JSON has no numbers for."""
    if isinstance(value, Mapping):
        return {name: writable(part) for name, part in value.items()}
    if isinstance(value, list):
        return [writable(part) for part in value]
    return str(value) if isinstance(value, float) and not math.isfinite(value) else value


def report_checks(title: str, checks: Mapping[str, Mapping[str, Any]]) -> bool:
    for name, check in checks.items():
        verdict = "passed" if check["passed"] else "FAILED"
        print(f"{verdict}: {title}, {name}: {check['value']:.2e}, limit {check['limit']:.1e}")
    return all(check["passed"] for check in checks.values())


def measure_formula(config: Mapping[str, Any], programs: Programs) -> dict[str, Any]:
    """Gate 1. The errors are against the reference, not against the labels."""
    rows = read_partition(
        ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"], "validation"
    )
    near = programs.move_near_boundary(rows, config)
    *boundary, _ = label_setting(config)
    limits = config["limits"]["formula"]
    result: dict[str, Any] = {"checks": {}}
    for title, contracts, limit in (
        ("validation", rows, limits["price_rmse"]),
        ("near_boundary", near, limits["price_rmse_near_boundary"]),
    ):
        actual = programs.price(EXACT, "/".join(map(str, boundary)), contracts)
        expected = programs.price(*REFERENCE, contracts)
        statistics = summary(errors(contracts, actual, expected))
        result[title] = statistics
        result["checks"][title] = compare_with_limits(statistics, {"price_rmse": limit})
    return result


def measure_model_file(
    config: Mapping[str, Any], programs: Programs, model: Path
) -> dict[str, Any]:
    """Gate 2: C++ agrees with Python on the test vectors, and refuses a changed file."""
    kinds = ["U4", *["<f8"] * (len(CONTRACT) + len(LABELS) - 1)]
    table = np.genfromtxt(
        model / "test_vectors.csv", delimiter=",", names=True, dtype=kinds, encoding="ascii"
    )
    rows = np.zeros(len(table), dtype=[(name, "<f8") for name in (*CONTRACT, *LABELS)])
    rows["type"] = table["type"] == "call"
    for name in (*CONTRACT[1:], *LABELS):
        rows[name] = table[name]

    def price(folder: Path) -> np.ndarray | None:
        """Nothing if the program refuses the model."""
        try:
            return programs.price("Network", folder, rows)
        except subprocess.CalledProcessError:
            return None

    results = price(model)
    refused = {}
    for name in ("manifest.txt", "weights.bin", "test_vectors.csv"):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "model"
            shutil.copytree(model, copy)
            content = bytearray((copy / name).read_bytes())
            content[len(content) // 2] ^= 1
            (copy / name).write_bytes(content)
            refused[name] = price(copy) is None
    differences = (
        dict.fromkeys(LABELS, math.inf)
        if results is None
        else dict(zip(LABELS, np.abs(errors(rows, results)).max(axis=0).tolist(), strict=True))
    )
    checks = {
        name: {"value": differences[name], "limit": limit, "passed": differences[name] <= limit}
        for name, limit in config["limits"]["model_file"].items()
    }
    return {
        "test_vectors": len(rows),
        "changed_files_refused": refused,
        "passed": all(refused.values()) and all(check["passed"] for check in checks.values()),
        "checks": checks,
    }


def measure_accuracy(
    config: Mapping[str, Any], programs: Programs, model: Path, rows: np.ndarray
) -> dict[str, Any]:
    """The errors of a network on a partition, and near the boundary.

    Near the boundary, a network that has the spot as an input does not cover every contract. ALO
    prices the others, so they are counted but say nothing about the network.
    """
    result: dict[str, Any] = {"checks": {}, "left_to_alo": {}}
    near = programs.move_near_boundary(rows, config)
    for title, contracts in (("all", rows), ("near_boundary", near)):
        results = programs.price("Network", model, contracts)
        covered = results[:, 3] == 1.0
        if title == "all" and not bool(covered.all()):
            raise ValueError("the network does not cover all contracts of its own range")
        result["left_to_alo"][title] = int((~covered).sum())
        contracts, results = contracts[covered], results[covered]
        result[title] = tables(contracts, errors(contracts, results))
        result["checks"][title] = compare_with_limits(result[title]["all"], config["limits"][title])
    return result


class Worst:
    """The largest amount of every kind, and the contract where it was found."""

    def __init__(self, limit: float) -> None:
        self.limit = limit
        self.found: dict[str, dict[str, Any]] = {}

    def add(self, amounts: Mapping[str, np.ndarray], lines: np.ndarray) -> None:
        for name, amount in amounts.items():
            place = np.unravel_index(np.argmax(amount), amount.shape)  # NaN counts as the largest
            value = float(amount[place])
            entry = self.found.setdefault(name, {"value": -math.inf, "limit": self.limit})
            above = int((~(amount <= self.limit)).sum())  # and here it counts as too large
            entry["above_limit"] = entry.get("above_limit", 0) + above
            if math.isnan(value) or value > entry["value"]:  # so nothing replaces a NaN
                entry["value"] = value
                entry["contract"] = {column: float(lines[place][column]) for column in CONTRACT}

    def checks(self) -> dict[str, dict[str, Any]]:
        return {
            name: {**entry, "passed": bool(entry["value"] <= entry["limit"])}
            for name, entry in self.found.items()
        }


def at_the_switch(
    price: Callable[[np.ndarray], np.ndarray], held: np.ndarray, exercised_now: np.ndarray
) -> dict[str, Any]:
    """How far the price and its slope are from those of exercising, right next to the boundary.

    Each pair of contracts differs only in the spot. Halving their distance finds the spot at which
    the pricer switches from holding to exercising.
    """
    if len(held) == 0:
        return {"boundaries": 0}
    held, exercised_now = held.copy(), exercised_now.copy()
    for _ in range(45):
        middle = held.copy()
        middle["spot"] = 0.5 * (held["spot"] + exercised_now["spot"])
        now = exercised(middle, price(middle))
        exercised_now["spot"] = np.where(now, middle["spot"], exercised_now["spot"])
        held["spot"] = np.where(now, held["spot"], middle["spot"])
    results = price(held)
    slope = np.where(held["type"] == 1.0, 1.0, -1.0)
    return {
        "boundaries": len(held),
        "slope": describe(results[:, 1] - slope),
        "price": describe((results[:, 0] - exercise_values(held)) / held["spot"]),
    }


def measure_shape(
    config: Mapping[str, Any], programs: Programs, method: str, setting: object
) -> dict[str, Any]:
    """Gate 5. Slopes are reported beside it, but they are not part of the gate."""
    settings = config["shape"]
    count = settings["volatility_lines"]
    # About one contract in nine can never be exercised early. Its price is the European one.
    contracts = programs.draw(math.ceil(1.25 * count), settings["seed"], config)
    contracts = contracts[can_exercise_early(contracts)][:count]
    if len(contracts) < max(count, settings["spot_lines"]):
        raise ValueError("too few of the new contracts can be exercised early")

    label = "/".join(map(str, label_setting(config)))
    broken, broken_slopes = Worst(settings["largest_violation"]), Worst(math.inf)
    points = left_to_alo = steps = flat = 0
    held, exercised_now = [], []

    def price(lines: np.ndarray, method: str, setting: object) -> np.ndarray:
        return programs.price(method, setting, lines.ravel()).reshape(*lines.shape, 4)

    def check(lines: np.ndarray, moving: str) -> tuple[np.ndarray, np.ndarray]:
        nonlocal points, left_to_alo
        results = price(lines, method, setting)
        floors = price(lines, "European floor", "-")[..., 0]
        unit = lines["spot"] * np.exp(-lines["dividend_yield"] * lines["maturity"])
        broken.add(rules(lines, results[..., 0], floors, moving), lines)
        broken_slopes.add({"negative vega": -results[..., 2] / unit}, lines)
        points += lines.size
        left_to_alo += int((results[..., 3] != 1.0).sum())
        return results, price(lines, "ALO", label)

    for first in range(0, settings["spot_lines"], 1000):
        part = contracts[first : min(first + 1000, settings["spot_lines"])]
        boundaries = programs.boundaries(part, config)
        lines = spot_lines(part, boundaries, farthest_spot(part, config), settings)
        results, expected = check(lines, "spot")
        broken_slopes.add(slopes(lines, results[..., 1], expected[..., 1]), lines)
        chosen, holds, exercises = switches(lines, results)
        held.append(lines[chosen, holds])
        exercised_now.append(lines[chosen, exercises])
    for first in range(0, count, 2000):
        lines = volatility_lines(contracts[first : first + 2000], settings)
        results, expected = check(lines, "volatility")
        unit = lines["spot"] * np.exp(-lines["dividend_yield"] * lines["maturity"])
        must_rise, do_not = flat_steps(
            results[..., 0], expected[..., 2] / unit, settings["vega_that_must_show"]
        )
        steps, flat = steps + must_rise, flat + do_not

    checks = broken.checks()
    checks["steps in volatility without a rise"] = {
        "value": flat,
        "limit": 0,
        "passed": flat == 0 and steps > 0,
        "steps": steps,
    }
    return {
        "checks": checks,
        "passed": all(check["passed"] for check in checks.values()),
        "lines": {"spot": settings["spot_lines"], "volatility": count},
        "points": points,
        "left_to_alo": left_to_alo,
        "slopes": broken_slopes.found,
        "at_the_boundary": at_the_switch(
            lambda rows: programs.price(method, setting, rows),
            np.concatenate(held),
            np.concatenate(exercised_now),
        ),
    }


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=("formula", "accuracy", "shape"))
    parser.add_argument("attempt", type=int, nargs="?")
    options = parser.parse_args(arguments)
    if (options.what == "formula") != (options.attempt is None):
        parser.error("accuracy and shape need an attempt, and formula does not take one")

    config = load_config()
    commit = require_clean_tree(config)
    output = ROOT / config["output"]
    programs = Programs(output / "programs")
    all_passed = True

    def finish(gate: int, path: Path, about: dict[str, Any], report: dict[str, Any]) -> None:
        """Writes the whole report and records the outcome."""
        nonlocal all_passed
        report = writable(report)
        made_by = {
            **about,
            "commit": commit,
            "config_sha256": config["sha256"],
            "command": shlex.join(["python3", *sys.argv]),
            "programs": programs.digests,
            "cpu": cpu_model(),
        }
        passed = bool(report.pop("passed"))
        all_passed = all_passed and passed
        write_file(path, as_json({"gate": gate, "passed": passed, **made_by, **report}))
        outcome = {"gate": gate, "passed": passed, **made_by, "checks": report["checks"]}
        add_entry(ROOT / config["record"], "gate", outcome)
        print(f"gate {gate} {'passed' if passed else 'FAILED'}, see {path.relative_to(ROOT)}")

    if options.what == "formula":
        report = measure_formula(config, programs)
        passed = [report_checks(title, checks) for title, checks in report["checks"].items()]
        finish(1, output / "formula.json", {}, {**report, "passed": all(passed)})
        sys.exit(0 if all_passed else 1)

    folder = output / f"attempt-{options.attempt:02d}"
    model = folder / "model"
    about = {
        "attempt": options.attempt,
        "model_sha256": digest((model / "manifest.txt").read_bytes()),
    }
    if options.what == "shape":
        report = measure_shape(config, programs, "Network", model)
        report_checks("shape", report["checks"])
        finish(5, folder / "shape.json", about, report)
    else:
        report = measure_model_file(config, programs, model)
        report_checks("C++ and Python", report["checks"])
        finish(2, folder / "model-file.json", about, report)
        if not all_passed:
            sys.exit("the errors cannot be measured before C++ and Python agree")
        rows = read_partition(
            ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"], "validation"
        )
        report = measure_accuracy(config, programs, model, rows)
        passed = [report_checks(title, checks) for title, checks in report["checks"].items()]
        finish(3, folder / "accuracy.json", about, {**report, "passed": all(passed)})
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
