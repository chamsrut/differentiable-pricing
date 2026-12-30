#!/usr/bin/env python3
"""Measure a trained network for American options on stocks with cash dividends (task 10C).

    python3 scripts/measure_american_dividend_network.py model_file ATTEMPT

``model_file`` is gate 3. C++ and Python have to agree on the test vectors of the model, the C++
program has to refuse a model that was changed, and the exact Greeks have to agree with shifted
inputs on random puts. This takes less than a minute on four cores and adds its result to the record
of task 10C.

All prices come from the C++ program, so the errors include its rounding.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Final

import numpy as np
from american_dividend_config import load_networks, request
from differentiable_pricing.ml import american_dividend_greeks as greeks
from differentiable_pricing.ml.american_dividend_file import read_test_vectors
from differentiable_pricing.ml.american_dividend_pricer import GREEKS, problems_of
from differentiable_pricing.ml.american_network_record import find_entries
from generate_american_dataset import ROOT
from generate_american_dividend_dataset import columns, fields
from measure_american_network import (
    Programs,
    about_network,
    attempt_folder,
    describe,
    record_gate,
    report_checks,
    require_clean_tree,
)

# So far above today's boundary, in standard deviations, the pricer corrects its own error. The same
# number is in cpp/fast/src/dividend_quote.hpp.
ERROR_REACH: Final = 0.25

Checks = dict[str, dict[str, Any]]


def price(programs: Programs, model: Path, problems: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """Price, Greeks, and the log of the spot below which each put is exercised today."""
    command = [str(programs.path("dp_price_dividends")), str(model)]
    puts = np.hstack([problems, spots[:, None]]).astype("<f8")

    def one(part: np.ndarray) -> bytes:
        return subprocess.run(
            command, input=part.tobytes(), stdout=subprocess.PIPE, check=True
        ).stdout

    cores = os.cpu_count() or 1
    with ThreadPoolExecutor(cores) as pool:
        output = b"".join(pool.map(one, np.array_split(puts, cores)))
    return np.frombuffer(output, "<f8").reshape(len(puts), 1 + len(GREEKS))


def compare(values: Mapping[str, float], limits: Mapping[str, float]) -> Checks:
    return {
        name: {"value": values[name], "limit": limit, "passed": bool(values[name] <= limit)}
        for name, limit in limits.items()
    }


# --- Gate 3 ---------------------------------------------------------------------------------------


def largest_differences(programs: Programs, model: Path) -> dict[str, float]:
    """Between C++ and Python, over the test vectors of the model."""
    problems, spots, expected = read_test_vectors(model)
    found = price(programs, model, problems, spots)[:, : len(GREEKS)]
    differences = greeks.as_judged(found, spots) - greeks.as_judged(expected, spots)
    return dict(zip(GREEKS, np.abs(differences).max(0).tolist(), strict=True))


def refused_files(programs: Programs, model: Path) -> dict[str, bool]:
    """Changes one bit of each file, and says whether C++ refuses the model."""
    print("next come damaged copies of the model, and the program must refuse them", flush=True)
    one = read_test_vectors(model)
    refused = {}
    for name in ("manifest.txt", "weights.bin", "test_vectors.csv"):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "model"
            shutil.copytree(model, copy)
            content = bytearray((copy / name).read_bytes())
            content[len(content) // 2] ^= 1
            (copy / name).write_bytes(content)
            try:
                price(programs, copy, one[0][:1], one[1][:1])
                refused[name] = False
            except subprocess.CalledProcessError:
                refused[name] = True
    return refused


def random_puts(
    config: Mapping[str, Any], programs: Programs, model: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Puts of the promised range that the network does not exercise today, one spot for each."""
    count, drawn = config["greeks"]["puts"], 2 * config["greeks"]["puts"]
    asked = request(
        config["ranges"]["promised"],
        config["problems_settings"]["strata"],
        [
            *(("seed", config["greeks"]["seed"]), ("partition", 0), ("first_row", 0)),
            *(("rows", drawn), ("corners", 0), ("spots", 1), ("everything", 0)),
            ("call_grid", config["dataset_config_settings"]["call_grid"]),
        ],
    )
    command = [str(programs.path("dp_generate_dividends"))]
    output = subprocess.run(command, input=asked, stdout=subprocess.PIPE, check=True).stdout
    rows = np.frombuffer(output, fields(columns("train", spots=1)))
    problems, spots = problems_of(rows), rows["spot"]
    held = greeks.is_held(price(programs, model, problems, spots)[:, 0], spots)
    chosen = np.flatnonzero(held)[:count]
    if len(chosen) != count:
        raise RuntimeError("too many of the random puts are exercised today or have no price")
    return problems[chosen], spots[chosen]


def compare_greeks(config: Mapping[str, Any], programs: Programs, model: Path) -> dict[str, Any]:
    """The exact Greeks against shifted inputs.

    If the slope at a put is not sure enough, what counts is the average over a window. There is a
    list of all these puts, because they lie next to the switches of the pricer.
    """
    settings = config["greeks"]
    problems, spots = random_puts(config, programs, model)
    quotes = partial(price, programs, model)
    here = quotes(problems, spots)
    exact = greeks.as_judged(here[:, : len(GREEKS)], spots)[:, 1:]
    shifted = greeks.from_shifts(quotes, problems, spots)
    differences = exact - shifted.slopes
    allowed = {
        name: settings["share_of_limit"] * config["limits"]["all"][f"{name}_rmse"]
        for name in greeks.GREEKS
    }
    sure = shifted.errors <= settings["most_doubt"] * np.array(list(allowed.values()))
    errors = np.where(sure, differences, shifted.mismatches)

    # Infinite if nobody would exercise the put today at any spot.
    boundary = np.nan_to_num(here[:, -1], nan=-np.inf)
    above = (np.log(spots) - boundary) / (problems[:, 2] * np.sqrt(problems[:, 3]))
    groups = {
        "all": np.ones(len(spots), dtype=bool),
        "own_error_corrected": above < ERROR_REACH,
        "others": above >= ERROR_REACH,
    }
    result: dict[str, Any] = {name: {"puts": int(group.sum())} for name, group in groups.items()}
    for title, group in groups.items():
        if group.any():
            for index, name in enumerate(greeks.GREEKS):
                result[title][name] = describe(errors[group, index])
    by_average = [
        {
            "greek": greeks.GREEKS[index],
            "put": int(put),
            "deviations_above_boundary": float(above[put]),
            "difference_from_slope": float(differences[put, index]),
            "standard_error_of_slope": float(shifted.errors[put, index]),
            "difference_from_average": float(shifted.mismatches[put, index]),
        }
        for index, put in np.argwhere(~sure.T)
    ]
    rmse = {name: result["all"][name]["rmse"] for name in allowed}
    shares = dict(zip(allowed, (1.0 - sure.mean(0)).tolist(), strict=True))
    most = dict.fromkeys(allowed, settings["most_by_average"])
    return {
        "rmse": compare(rmse, allowed),
        "by_average": compare(shares, most),
        "groups": result,
        "puts_by_average": by_average,
    }


def measure_model_file(
    config: Mapping[str, Any], programs: Programs, model: Path
) -> dict[str, Any]:
    vectors = compare(largest_differences(programs, model), config["limits"]["model_file"])
    refused = refused_files(programs, model)
    shifted = compare_greeks(config, programs, model)
    checks = {
        "test_vectors": vectors,  # C++ against Python
        "greeks": shifted["rmse"],  # against shifted inputs
        "by_average": shifted["by_average"],  # share of the puts whose slope is not sure enough
    }
    passed = [report_checks(title, each) for title, each in checks.items()]
    return {
        "passed": all(passed) and all(refused.values()),
        "checks": checks,
        "changed_files_refused": refused,
        "greeks": shifted["groups"],
        "puts_by_average": shifted["puts_by_average"],
    }


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=("model_file",))
    parser.add_argument("attempt", type=int)
    options = parser.parse_args(arguments)

    config = load_networks()
    commit = require_clean_tree(config)
    folder = attempt_folder(config, options.attempt)
    about = about_network(config, options.attempt)
    if not find_entries(ROOT / config["record"], "attempt_finished", **about):
        sys.exit("the record has no finished attempt with this model")
    programs = Programs(folder / "programs")
    report = measure_model_file(config, programs, folder / "model")
    good = record_gate(config, programs, commit, 3, folder / "model-file.json", about, report)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
