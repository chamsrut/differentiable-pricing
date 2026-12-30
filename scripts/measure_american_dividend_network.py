#!/usr/bin/env python3
"""Measure a trained network for American options on stocks with cash dividends (task 10C).

    python3 scripts/measure_american_dividend_network.py model_file ATTEMPT

``model_file`` is gate 3. C++ and Python have to agree on the test vectors of the model, the C++
program has to refuse a model that was changed, and the exact Greeks have to agree with shifted
inputs on random puts, anywhere and near today's boundary. This takes about a minute on four cores
and adds its result to the record of task 10C.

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
from differentiable_pricing.ml.american_dividend_file import read_form, read_test_vectors
from differentiable_pricing.ml.american_dividend_network import FORM
from differentiable_pricing.ml.american_dividend_pricer import (
    GREEKS,
    PERIODS,
    PROBLEM,
    problems_of,
)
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

# How far above today's boundary, in standard deviations, a put is still near it.
NEAR: Final = 0.5

Checks = dict[str, dict[str, Any]]
Puts = tuple[np.ndarray, np.ndarray]  # problems, and one spot for each


def price(programs: Programs, model: Path, problems: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """Price, Greeks, and the log of today's boundary, see cpp/fast/apps/price_dividends.cpp."""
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


def lowest_spots(limits: Mapping[str, Any], problems: np.ndarray) -> np.ndarray:
    """Where a range ends for each problem, as in cpp/fast/apps/dividend_sampling.hpp."""
    deviations = problems[:, 2] * np.sqrt(problems[:, 3])
    paid = problems[:, 5 + PERIODS : PROBLEM].sum(1)
    most = np.minimum(limits["all_dividends"], np.exp(-limits["zero_spot"] * deviations))
    return np.maximum(np.maximum(limits["spot"][0], np.exp(-5.0 * deviations)), paid / most)


def stay_in_range(limits: Mapping[str, Any], problems: np.ndarray) -> np.ndarray:
    """Whether shifted inputs keep the dividends of a problem in the range of the network.

    Either all dividends but the first are small, or all of them are large, compared with the
    interest since the ex-date before. If the interest grows a little, a dividend may no longer be
    large. The network has no price for puts between both cases.
    """
    dates = problems[:, 5 : 5 + PERIODS]
    amounts = problems[:, 5 + PERIODS : PROBLEM]
    exists = np.arange(PERIODS) < problems[:, 4:5]

    def all_large(rate: float, first_date: float) -> np.ndarray:
        years = np.diff(dates, prepend=0.0)
        years[:, 0] *= first_date
        interest = np.expm1(rate * problems[:, :1] * years)
        return ((amounts > limits["large"] * interest) | ~exists).all(1)

    small = (problems[:, 4] <= 1.0) | ~all_large(1.0, 1.0)
    return small | (
        all_large(1.0 + greeks.RATE_SHIFT, 1.0) & all_large(1.0, 1.0 + greeks.DATE_SHIFT)
    )


def random_puts(
    config: Mapping[str, Any], programs: Programs, model: Path
) -> tuple[dict[str, Puts], float]:
    """Puts of the promised range that the network does not exercise today.

    One group has a random spot for each problem. The other has spots near the network's own
    boundary. The control network has none, so there it is missing. Some random puts are left out,
    because shifted inputs would carry them out of the range of the network. Also returns their
    share.
    """
    settings = config["greeks"]
    asked = request(
        config["ranges"]["promised"],
        config["problems_settings"]["strata"],
        [
            *(("seed", settings["seed"]), ("partition", 0), ("first_row", 0)),
            *(("rows", 2 * settings["puts"]), ("corners", 0), ("spots", 1), ("everything", 0)),
            ("call_grid", config["dataset_config_settings"]["call_grid"]),
        ],
    )
    command = [str(programs.path("dp_generate_dividends"))]
    output = subprocess.run(command, input=asked, stdout=subprocess.PIPE, check=True).stdout
    rows = np.frombuffer(output, fields(columns("train", spots=1)))
    stays = stay_in_range(config["ranges"]["promised"], problems_of(rows))
    problems, spots = problems_of(rows[stays]), rows["spot"][stays]

    def held(problems: np.ndarray, spots: np.ndarray, count: int) -> Puts:
        prices = price(programs, model, problems, spots)[:, 0]
        if not np.isfinite(prices).all():
            raise RuntimeError("some of the random puts have no price")
        chosen = np.flatnonzero(greeks.is_held(prices, spots))[:count]
        if len(chosen) != count:
            raise RuntimeError("too many of the random puts are exercised today")
        return problems[chosen], spots[chosen]

    groups = {"anywhere": held(problems, spots, settings["puts"])}
    if read_form(model) == FORM:
        # Not a number if nobody would exercise the put today at any spot.
        boundary = price(programs, model, problems, spots)[:, -1]
        above = np.random.default_rng(settings["seed"]).uniform(0.0, NEAR, len(problems))
        near = np.exp(boundary + above * problems[:, 2] * np.sqrt(problems[:, 3]))
        inside = near > lowest_spots(config["ranges"]["promised"], problems)
        near_puts = held(problems[inside], near[inside], settings["puts_near_boundary"])
        groups["near_boundary"] = near_puts
    return groups, 1.0 - float(stays.mean())


def compare_group(
    config: Mapping[str, Any], programs: Programs, model: Path, puts: Puts, share: float
) -> dict[str, Any]:
    """The exact Greeks of some puts against shifted inputs.

    If the slope at a put is not sure enough, what counts is the average over a window. There is a
    list of all these puts, because they lie next to the switches of the pricer. ``share`` says how
    much of a Greek's limit its RMSE may be.
    """
    settings, (problems, spots) = config["greeks"], puts
    quotes = partial(price, programs, model)
    here = quotes(problems, spots)
    exact = greeks.as_judged(here[:, : len(GREEKS)], spots)[:, 1:]
    shifted = greeks.from_shifts(quotes, problems, spots)
    differences = exact - shifted.slopes
    allowed = {name: share * config["limits"]["all"][f"{name}_rmse"] for name in greeks.GREEKS}
    sure = shifted.errors <= settings["most_doubt"] * np.array(list(allowed.values()))
    errors = np.where(sure, differences, shifted.mismatches)
    statistics = {
        name: describe(errors[shifted.compared[:, index], index])
        for index, name in enumerate(greeks.GREEKS)
    }

    # Infinite if nobody would exercise the put today at any spot.
    boundary = np.nan_to_num(here[:, -1], nan=-np.inf)
    above = (np.log(spots) - boundary) / (problems[:, 2] * np.sqrt(problems[:, 3]))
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
    return {
        "puts": len(spots),
        "statistics": statistics,
        "rmse": compare({name: each["rmse"] for name, each in statistics.items()}, allowed),
        "by_average": dict(zip(allowed, (1.0 - sure.mean(0)).tolist(), strict=True)),
        "not_compared": dict(zip(allowed, (1.0 - shifted.compared.mean(0)).tolist(), strict=True)),
        "puts_by_average": by_average,
    }


def compare_greeks(config: Mapping[str, Any], programs: Programs, model: Path) -> dict[str, Any]:
    """Each group of random puts, with the checks that it has to pass."""
    settings, results = config["greeks"], {}
    groups, left_out = random_puts(config, programs, model)
    for name, puts in groups.items():
        anywhere = name == "anywhere"
        share = settings["share_of_limit" if anywhere else "share_near_boundary"]
        group = compare_group(config, programs, model, puts, share)
        # Next to the boundary there are many kinks, so any number of puts may need the average.
        most = settings["most_by_average"] if anywhere else 1.0
        group["by_average"] = compare(group["by_average"], dict.fromkeys(greeks.GREEKS, most))
        most = settings["most_not_compared"]
        group["not_compared"] = compare(group["not_compared"], dict.fromkeys(greeks.GREEKS, most))
        group["left_out"] = compare({"share": left_out}, {"share": settings["most_left_out"]})
        results[name] = group
    return results


def measure_model_file(
    config: Mapping[str, Any], programs: Programs, model: Path
) -> dict[str, Any]:
    vectors = compare(largest_differences(programs, model), config["limits"]["model_file"])
    refused = refused_files(programs, model)
    groups = compare_greeks(config, programs, model)
    checks = {"test_vectors": vectors}  # C++ against Python
    for name, group in groups.items():
        # Against shifted inputs, and three shares: of the puts whose slope is not sure enough, of
        # those that say nothing, and of the random puts that this does not look at.
        for kind in ("rmse", "by_average", "not_compared", "left_out"):
            checks[f"{name}, {kind}"] = group.pop(kind)
    passed = [report_checks(title, each) for title, each in checks.items()]
    return {
        "passed": all(passed) and all(refused.values()),
        "checks": checks,
        "changed_files_refused": refused,
        "greeks": groups,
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
