#!/usr/bin/env python3
"""Measure the errors of the C++ pricer that uses a small network (task 10B).

    python3 scripts/measure_american_network.py formula
    python3 scripts/measure_american_network.py accuracy ATTEMPT
    python3 scripts/measure_american_network.py shape ATTEMPT
    python3 scripts/measure_american_network.py holdout_1 ATTEMPT
    python3 scripts/measure_american_network.py choose
    python3 scripts/measure_american_network.py holdout_2

``formula`` is gate 1: the price formula with the boundary of the label method in place of a
network. ``accuracy`` is gates 2 and 3 for a trained network: whether C++ and Python agree, and the
errors on the validation set. ``shape`` is gate 5: whether its prices move with the spot and the
volatility as they must. ``holdout_1`` is a check along the way. ``choose`` picks one network by the
rule of the specification, and copies its model to cpp/fast/models and the speed comparison to docs.
``holdout_2`` is gate 6 for that network, and it works only once. Each takes a minute or two on four
cores and adds its result to the record of task 10B.

All prices come from the C++ programs, so the errors include their rounding. The other scripts of
task 10B use the functions below.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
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
from differentiable_pricing.ml.american_network_record import add_entry, find_entries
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
from freeze_american_network_results import SPEED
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
CHOSEN: Final = ROOT / "cpp/fast/models/american-network-v1"
# A more accurate network is preferred to the fastest one if it needs at most this much more time.
CLOSE_IN_TIME: Final = 1.1
# The files that decide what the pricer of a network gives.
PRICER: Final = ("cpp/fast/include", "cpp/fast/src")
# Before a holdout is opened, everything is tried with this many contracts of the validation set.
REHEARSAL_CONTRACTS: Final = 400
# A vega counts as zero up to this fraction of spot * exp(-yield * maturity), and a delta up to this
# fraction of exp(-yield * maturity) (roadmap, section 12).
NEAR_ZERO: Final = 1e-8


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

    def output(self, name: str, arguments: Iterable[object], rows: np.ndarray) -> bytes:
        """What one process writes when it gets these contracts."""
        contracts = np.stack([rows[column] for column in CONTRACT], axis=1).astype("<f8")
        command = [str(self.path(name)), *map(str, arguments)]
        return subprocess.run(
            command, input=contracts.tobytes(), stdout=subprocess.PIPE, check=True
        ).stdout

    def run(
        self, name: str, arguments: Iterable[object], rows: np.ndarray, columns: int
    ) -> np.ndarray:
        """Sends the contracts to one process, and reads this many numbers per line of output."""
        return np.frombuffer(self.output(name, arguments, rows), "<f8").reshape(-1, columns)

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

    def price(
        self, method: str, setting: object, rows: np.ndarray, *, greeks: bool = True
    ) -> np.ndarray:
        """Price, delta, vega, and whether the method covers the contract, one row each.

        Without ``greeks``, delta and vega are NaN.
        """
        self.path("dp_price")
        arguments = [method, setting] if greeks else [method, setting, "price-only"]
        return self.in_parallel(lambda part: self.run("dp_price", arguments, part, 4), rows)

    def move_near_boundary(
        self, rows: np.ndarray, config: Mapping[str, Any], count: int | None = None
    ) -> np.ndarray:
        """The list near the boundary that belongs to a partition, with labels.

        It uses the first contracts that can be exercised early, as many as the configuration says
        unless ``count`` is given.
        """
        near = config["near_boundary"]
        arguments = [near["seed"], count or near["contracts"], near["most_deviations"]]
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


def read_csv(path: Path, columns: Sequence[str]) -> np.ndarray:
    """Contracts from a file with a header, with the type as a number like everywhere else."""
    with path.open(encoding="ascii") as stream:
        lines = list(csv.DictReader(stream))
    rows = np.zeros(len(lines), dtype=[(name, "<f8") for name in columns])
    rows["type"] = [{"put": 0.0, "call": 1.0}[line["type"]] for line in lines]
    for name in columns:
        if name != "type":
            rows[name] = [float(line[name]) for line in lines]
    return rows


# --- Errors ---------------------------------------------------------------------------------------


def labels_of(rows: np.ndarray) -> np.ndarray:
    return np.stack([rows[name] for name in LABELS], axis=1)


def units(rows: np.ndarray) -> np.ndarray:
    """What price, delta, and vega are divided by, one row per contract.

    That is spot * exp(-yield * maturity) for the price and the vega, and the second factor for the
    delta.
    """
    carry = np.exp(-rows["dividend_yield"] * rows["maturity"])
    return np.stack((rows["spot"] * carry, carry, rows["spot"] * carry), axis=1)


def errors(rows: np.ndarray, results: np.ndarray, expected: np.ndarray | None = None) -> np.ndarray:
    """Errors of price, delta, and vega on the scale of the task, one row per contract.

    The labels are expected unless something else is given.
    """
    if expected is None:
        expected = labels_of(rows)
    return (results[:, :3] - expected[:, :3]) / units(rows)


def signs(rows: np.ndarray, results: np.ndarray, expected: np.ndarray) -> dict[str, dict[str, int]]:
    """How often delta and vega have the wrong sign, or are zero in only one of the two results."""
    counts = {}
    for index, name in enumerate(LABELS[1:], 1):
        ours, theirs = (values[:, index] / units(rows)[:, index] for values in (results, expected))
        zero, expected_zero = np.abs(ours) <= NEAR_ZERO, np.abs(theirs) <= NEAR_ZERO
        cases = {
            "both zero": zero & expected_zero,
            "only this one zero": zero & ~expected_zero,
            "only the expected one zero": ~zero & expected_zero,
            "opposite signs": ~zero & ~expected_zero & (ours * theirs < 0.0),
        }
        counts[name] = {case: int(chosen.sum()) for case, chosen in cases.items()}
    return counts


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


def record_gate(
    config: Mapping[str, Any],
    programs: Programs,
    commit: str,
    gate: int,
    path: Path,
    about: Mapping[str, Any],
    report: Mapping[str, Any],
) -> bool:
    """Writes the whole report, records the outcome, and returns whether the gate passed.

    ``about`` says which network was measured, or is empty.
    """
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
    write_file(path, as_json({"gate": gate, "passed": passed, **made_by, **report}))
    outcome = {"gate": gate, "passed": passed, **made_by, "checks": report["checks"]}
    add_entry(ROOT / config["record"], "gate", outcome)
    print(f"gate {gate} {'passed' if passed else 'FAILED'}, see {path.relative_to(ROOT)}")
    return passed


def attempt_folder(config: Mapping[str, Any], attempt: int) -> Path:
    return ROOT / config["output"] / f"attempt-{attempt:02d}"


def about_network(config: Mapping[str, Any], attempt: int) -> dict[str, Any]:
    """What identifies a trained network in the record."""
    manifest = attempt_folder(config, attempt) / "model/manifest.txt"
    return {"attempt": attempt, "model_sha256": digest(manifest.read_bytes())}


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
    rows = read_csv(model / "test_vectors.csv", (*CONTRACT, *LABELS))

    def price(folder: Path) -> np.ndarray | None:
        """Nothing if the program refuses the model."""
        try:
            return programs.price("Network", folder, rows)
        except subprocess.CalledProcessError:
            return None

    results = price(model)
    print("next come damaged copies of the model, and the program must refuse them", flush=True)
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
        result[title]["signs"] = signs(contracts, results, labels_of(contracts))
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


# --- The choice -----------------------------------------------------------------------------------


def last_result(
    config: Mapping[str, Any], gate: int, model_sha256: str | None = None
) -> dict[str, Any] | None:
    """The last result of a gate for exactly this model, under this configuration."""
    about = {} if model_sha256 is None else {"model_sha256": model_sha256}
    record = ROOT / config["record"]
    found = find_entries(record, "gate", gate=gate, config_sha256=config["sha256"], **about)
    return found[-1] if found else None


def changed_since(commit: str) -> list[str]:
    """The files of the C++ pricer that differ from a commit."""

    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        command = ["git", "-C", str(ROOT), *arguments]
        return subprocess.run(command, capture_output=True, text=True)

    if run("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        run("fetch", "origin", commit)  # this clone does not have the whole history
    found = run("diff", "--name-only", commit, "--", *PRICER)
    if found.returncode != 0:
        raise ValueError(f"commit {commit} is not here, so nothing can be compared with it")
    return found.stdout.split()


def require_todays_pricer(measured: Mapping[str, Any], title: str) -> None:
    """Refuses to go on if the C++ pricer has changed since this result was measured."""
    if changed := changed_since(measured["commit"]):
        raise ValueError(f"{', '.join(changed)} changed since {title}, so repeat that gate")


def require_gates(config: Mapping[str, Any], gates: Iterable[int], model_sha256: str) -> None:
    """Refuses to go on unless these gates have passed for this model and for today's pricer."""
    for gate in gates:
        result = last_result(config, gate, None if gate == 1 else model_sha256)
        if result is None or not result["passed"]:
            raise ValueError(f"gate {gate} has not passed for this model")
        require_todays_pricer(result, f"gate {gate}")


def check_dataset(config: Mapping[str, Any]) -> None:
    """Refuses to go on unless the dataset is here and is the frozen one, going by its manifest."""
    folder = ROOT / config["dataset_folder"]
    here, frozen = folder / "manifest.json", ROOT / config["dataset_manifest"]
    if not here.exists():
        raise ValueError(f"the dataset is not in {folder}")
    if json.loads(here.read_bytes())["files"] != json.loads(frozen.read_bytes())["files"]:
        raise ValueError(f"{folder} does not hold the frozen dataset")


def choose_network(config: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The chosen network, and all networks that pass gates 3 to 5. Only the record decides.

    The fastest of them wins. If others need at most 10% more time, the most accurate of these wins.
    All results must be about today's pricer.
    """
    comparisons = set()
    good = []
    for finished in find_entries(ROOT / config["record"], "attempt_finished"):
        attempt, model = finished["attempt"], finished["model_sha256"]
        accuracy, speed, shape = (last_result(config, gate, model) for gate in (3, 4, 5))
        if accuracy is None:
            raise ValueError(f"first measure the accuracy of attempt {attempt}")
        if not accuracy["passed"]:
            continue
        if speed is None or shape is None:
            raise ValueError(f"first measure the speed and the shape of attempt {attempt}")
        for gate, measured in ((3, accuracy), (4, speed), (5, shape)):
            require_todays_pricer(measured, f"gate {gate} of attempt {attempt}")
        comparisons.add(speed["comparison_sha256"])
        if speed["passed"] and shape["passed"]:
            good.append(
                {
                    "attempt": attempt,
                    "model_sha256": model,
                    "ns": speed["checks"]["random: ns for one price"]["value"],
                    "validation_price_rmse": accuracy["checks"]["all"]["price_rmse"]["value"],
                }
            )
    if not good:
        raise ValueError("no network passes gates 3 to 5, so the answer is no")
    if len(comparisons) > 1:
        raise ValueError("the times come from several runs: time all networks together")
    fastest = min(network["ns"] for network in good)
    close = [network for network in good if network["ns"] <= CLOSE_IN_TIME * fastest]
    return min(close, key=lambda network: network["validation_price_rmse"]), good


def choose(config: Mapping[str, Any], commit: str) -> None:
    """Records the choice, which is final, and copies the files behind it to where Git has them."""
    record = ROOT / config["record"]
    if find_entries(record, "choice"):
        raise ValueError("the choice was already made")
    chosen, good = choose_network(config)
    if about_network(config, chosen["attempt"])["model_sha256"] != chosen["model_sha256"]:
        raise ValueError(f"the model file of attempt {chosen['attempt']} is not the measured one")
    speed = last_result(config, 4, chosen["model_sha256"])
    assert speed is not None
    comparison = (ROOT / config["output"] / speed["comparison"]).read_bytes()
    if digest(comparison) != speed["comparison_sha256"]:
        raise ValueError("the speed comparison is not the recorded one")
    write_file(ROOT / SPEED, comparison)
    shutil.copytree(attempt_folder(config, chosen["attempt"]) / "model", CHOSEN, dirs_exist_ok=True)
    about = {"commit": commit, "config_sha256": config["sha256"], "passed_gates_3_to_5": good}
    add_entry(record, "choice", {**chosen, **about}, once={})
    print(f"attempt {chosen['attempt']} is chosen, and its model is in {CHOSEN.relative_to(ROOT)}")


# --- Commands -------------------------------------------------------------------------------------


def check_model(config: Mapping[str, Any], programs: Programs, model: Path) -> dict[str, Any]:
    """The result of gate 2, which is also printed."""
    report = measure_model_file(config, programs, model)
    report_checks("C++ and Python", report["checks"])
    return report


def check_accuracy(
    config: Mapping[str, Any], programs: Programs, model: Path, rows: np.ndarray
) -> dict[str, Any]:
    """The errors on a partition, and whether all are within their limits, which is also printed."""
    report = measure_accuracy(config, programs, model, rows)
    passed = [report_checks(title, checks) for title, checks in report["checks"].items()]
    return {**report, "passed": all(passed)}


def use_holdout(
    config: Mapping[str, Any], programs: Programs, commit: str, partition: str, attempt: int | None
) -> bool:
    """The errors on a holdout. The second one is for the chosen network only, and only once."""
    record = ROOT / config["record"]
    if partition == "holdout_2":
        choice = find_entries(record, "choice")
        if not choice:
            raise ValueError("first choose a network")
        attempt, folder, reason = choice[0]["attempt"], CHOSEN, "gate 6 for the chosen network"
    else:
        assert attempt is not None
        folder = attempt_folder(config, attempt) / "model"
        reason = f"a check of attempt {attempt}"
    about = {"attempt": attempt, "model_sha256": digest((folder / "manifest.txt").read_bytes())}
    if partition == "holdout_2":
        if about["model_sha256"] != choice[0]["model_sha256"]:
            raise ValueError("the committed model is not the chosen one")
        require_gates(config, range(1, 6), about["model_sha256"])
    # Whatever can go wrong should go wrong before the holdout is opened.
    check_dataset(config)
    if not check_model(config, programs, folder)["passed"]:
        raise ValueError("C++ and Python do not agree")
    dataset, manifest = ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"]
    few = read_partition(dataset, manifest, "validation")[:REHEARSAL_CONTRACTS]
    as_json(writable(measure_accuracy(config, programs, folder, few)))
    rows = read_partition(dataset, manifest, partition, record=record, reason=reason)
    report = check_accuracy(config, programs, folder, rows)
    path = attempt_folder(config, attempt) / f"{partition}.json"
    if partition == "holdout_2":
        return record_gate(config, programs, commit, 6, path, about, report)
    write_file(path, as_json(writable({**about, "commit": commit, **report})))
    result = {**about, "partition": partition, "passed": report["passed"]}
    add_entry(record, "holdout_result", writable({**result, "checks": report["checks"]}))
    return bool(report["passed"])


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    with_attempt = ("accuracy", "shape", "holdout_1")
    parser.add_argument("what", choices=("formula", *with_attempt, "choose", "holdout_2"))
    parser.add_argument("attempt", type=int, nargs="?")
    options = parser.parse_args(arguments)
    if (options.what in with_attempt) != (options.attempt is not None):
        parser.error(f"only {', '.join(with_attempt)} need an attempt")

    config = load_config()
    commit = require_clean_tree(config)
    output = ROOT / config["output"]
    programs = Programs(output / "programs")

    def finish(gate: int, path: Path, about: Mapping[str, Any], report: Mapping[str, Any]) -> bool:
        return record_gate(config, programs, commit, gate, path, about, report)

    if options.what == "formula":
        report = measure_formula(config, programs)
        passed = [report_checks(title, checks) for title, checks in report["checks"].items()]
        good = finish(1, output / "formula.json", {}, {**report, "passed": all(passed)})
        sys.exit(0 if good else 1)
    if options.what in ("choose", "holdout_1", "holdout_2"):
        try:
            if options.what == "choose":
                choose(config, commit)
                return
            good = use_holdout(config, programs, commit, options.what, options.attempt)
        except ValueError as error:
            sys.exit(str(error))
        sys.exit(0 if good else 1)

    folder = attempt_folder(config, options.attempt)
    about = about_network(config, options.attempt)
    model = folder / "model"
    if options.what == "shape":
        report = measure_shape(config, programs, "Network", model)
        report_checks("shape", report["checks"])
        good = finish(5, folder / "shape.json", about, report)
        sys.exit(0 if good else 1)

    if not finish(2, folder / "model-file.json", about, check_model(config, programs, model)):
        sys.exit("the errors cannot be measured before C++ and Python agree")
    rows = read_partition(
        ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"], "validation"
    )
    report = check_accuracy(config, programs, model, rows)
    good = finish(3, folder / "accuracy.json", about, report)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
