#!/usr/bin/env python3
"""Measure a trained network for American options on stocks with cash dividends (task 10C).

    python3 scripts/measure_american_dividend_network.py model_file ATTEMPT
    python3 scripts/measure_american_dividend_network.py accuracy ATTEMPT
    python3 scripts/measure_american_dividend_network.py shape ATTEMPT
    python3 scripts/measure_american_dividend_network.py outside ATTEMPT

``model_file`` is gate 3. C++ and Python have to agree on the test vectors of the model, the C++
program has to refuse a model that was changed, and the exact Greeks have to agree with shifted
inputs on random puts, anywhere and near today's boundary. This takes about a minute on four cores.

``accuracy`` is gate 4: the errors on `validation`, for puts, for calls, and for puts near today's
boundary. A part of it is also priced at a finer setting, and by another method. The first time,
that takes some minutes.

``shape`` is gate 6: how prices move with the spot and the volatility, and what happens at the
switches of the pricer. This takes about an hour. A run that was stopped goes on with the next part.

``outside`` is no gate. It measures how fast the errors of the network alone grow outside the range
that it was trained on.

Each of them adds its result to the record of task 10C. All prices come from the C++ programs, so
the errors include their rounding.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Final

import american_dividend_errors as errors
import american_dividend_outside as outside
import american_dividend_shape as shape
import numpy as np
from american_dividend_config import load_evaluation, load_networks, request
from differentiable_pricing.ml import american_dividend_greeks as greeks
from differentiable_pricing.ml.american_dividend_file import read_form, read_test_vectors
from differentiable_pricing.ml.american_dividend_network import FORM
from differentiable_pricing.ml.american_dividend_pricer import (
    GREEKS,
    PERIODS,
    PROBLEM,
    problems_of,
)
from differentiable_pricing.ml.american_network_data import read_partition
from differentiable_pricing.ml.american_network_record import (
    add_entry,
    find_entries,
    read_record,
)
from generate_american_dataset import ROOT, as_json, cpu_model, digest
from generate_american_dataset import write as write_file
from generate_american_dividend_dataset import columns, fields
from measure_american_network import (
    Programs,
    about_network,
    attempt_folder,
    describe,
    record_gate,
    report_checks,
    require_clean_tree,
    require_gates,
    writable,
)

# How far above today's boundary, in standard deviations, a put is still near it.
NEAR: Final = 0.5

Checks = dict[str, dict[str, Any]]
Puts = tuple[np.ndarray, np.ndarray]  # problems, and one spot for each


def price(
    programs: Programs, model: Path, problems: np.ndarray, spots: np.ndarray, *more: str
) -> np.ndarray:
    """Price, Greeks, and the log of today's boundary, see cpp/fast/apps/price_dividends.cpp."""
    command = [str(programs.path("dp_price_dividends")), str(model), *more]
    puts = np.hstack([problems, spots[:, None]]).astype("<f8")

    def one(part: np.ndarray) -> bytes:
        return subprocess.run(
            command, input=part.tobytes(), stdout=subprocess.PIPE, check=True
        ).stdout

    cores = os.cpu_count() or 1
    with ThreadPoolExecutor(cores) as pool:
        output = b"".join(pool.map(one, np.array_split(puts, cores)))
    return np.frombuffer(output, "<f8").reshape(len(puts), -1)


def output_of(
    programs: Programs,
    command: Sequence[object],
    given: bytes,
    kept: Path,
    *,
    about: str = "",
    nothing_if: str | None = None,
) -> bytes:
    """What a slow C++ program writes for an input.

    The output is ``kept`` in a folder, so the same run is never repeated. ``about`` says what else
    it depends on, such as the digest of a model. If the program refuses the input with the message
    ``nothing_if``, the output is empty.
    """
    name, *arguments = map(str, command)
    path = programs.path(name)
    identity = "\n".join((programs.digests[name], *arguments, about, digest(given)))
    output = kept / f"{name}-{digest(identity.encode())[:16]}"
    if not output.exists():
        run = subprocess.run([path, *arguments], input=given, capture_output=True)
        refused = run.returncode != 0
        if refused and (nothing_if is None or nothing_if not in run.stderr.decode()):
            raise RuntimeError(f"{name} stopped: {run.stderr.decode()}")
        write_file(output, b"" if refused else run.stdout)
    return output.read_bytes()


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


# --- Gate 4 ---------------------------------------------------------------------------------------


def quotes_of(
    programs: Programs, model: Path, options: errors.Options
) -> tuple[np.ndarray, np.ndarray]:
    """Price and Greeks of the finished pricer, and how much its fast part counts for each option.

    The PDE has the rest. The control network has puts only, and no PDE beside it.
    """
    if read_form(model) != FORM:
        found = price(programs, model, options.problems, options.spots)
        return found[:, : len(GREEKS)], np.ones(len(options))
    command = [programs.path("dp_price_dividend_options"), model]
    given = options.rows().astype("<f8").tobytes()
    output = subprocess.run(command, input=given, stdout=subprocess.PIPE, check=True).stdout
    found = np.frombuffer(output, "<f8").reshape(len(options), len(GREEKS) + 1)
    return found[:, :-1], found[:, -1]


def priced_again(
    programs: Programs, options: errors.Options, puts: str, grid: int, kept: Path
) -> np.ndarray:
    """Price and Greeks by the methods of the labels, see cpp/fast/apps/reprice_dividends.cpp."""
    given = options.rows().astype("<f8").tobytes()
    output = output_of(programs, ("dp_reprice_dividends", puts, grid), given, kept)
    return np.frombuffer(output, "<f8").reshape(len(options), len(GREEKS))


def compare_with_reference(
    settings: Mapping[str, Any],
    programs: Programs,
    model: Path,
    rows: np.ndarray,
    kept: Path,
    from_pde: float,
) -> dict[str, Any]:
    """Network, labels, and reference on the first problems of a partition.

    The roadmap asks for all three differences, so that an error of the labels is never charged to
    the network. Another method confirms the puts. Fails if the reference is not clearly better
    than the labels, or if the other method does not confirm it, because then it says nothing.
    ``from_pde`` is how far both may be apart.
    """
    few = rows[: settings["problems"]]
    parts = {"puts": errors.puts_of, "near the boundary": errors.puts_near_boundary}
    if read_form(model) == FORM:
        parts["calls"] = errors.calls_of
    by_pde = ("price", "delta")  # all that the PDE gives without shifted inputs
    result: dict[str, Any] = {}
    references = {}
    for title, options_of in parts.items():
        options = options_of(few)
        quotes, share = quotes_of(programs, model, options)
        setting = settings["puts"], settings["call_grid"]
        reference = references[title] = priced_again(programs, options, *setting, kept)
        fewer = options_of(rows[: settings["finer_problems"]])
        setting = settings["finer_puts"], settings["finer_call_grid"]
        finest = priced_again(programs, fewer, *setting, kept)
        ours, count = share == 1.0, len(fewer)
        result[title] = {
            name: errors.summary(
                *of.compare(one, other), by_pde if title == "calls" else errors.VALUES
            )
            for name, of, one, other in (
                ("network - labels", options[ours], quotes[ours], options.labels[ours]),
                ("network - reference", options[ours], quotes[ours], reference[ours]),
                ("labels - reference", options, options.labels, reference),
                ("labels - finest", fewer, fewer.labels, finest),
                ("reference - finest", fewer, reference[:count], finest),
            )
        }
        for name in by_pde if title == "calls" else ("price",):
            labels, better = (
                result[title][f"{each} - finest"][name]["rmse"] for each in ("labels", "reference")
            )
            enough = max(labels / settings["times_as_accurate"], settings["exact_enough"])
            if not better <= enough:
                about = f"its {name} is off by {better:.1e}, and that of the labels by {labels:.1e}"
                raise ValueError(f"the reference for {title} is not accurate enough: {about}")
    every = slice(None, None, few["spot"].shape[1])  # the first spot of each problem
    first = errors.puts_of(few)[every]
    pde = priced_again(programs, first, "pde", settings["put_grid"], kept)
    for name, quotes in (
        ("network", quotes_of(programs, model, first)[0]),
        ("labels", first.labels),
        ("reference", references["puts"][every]),
    ):
        result["puts"][f"{name} - PDE"] = errors.summary(*first.compare(quotes, pde), by_pde)
    apart = result["puts"]["reference - PDE"]["price"]["rmse"]
    if not apart <= from_pde:
        raise ValueError(f"the PDE does not confirm the reference: they differ by {apart:.1e}")
    return result


def measure_accuracy(
    config: Mapping[str, Any],
    settings: Mapping[str, Any],
    programs: Programs,
    model: Path,
    rows: np.ndarray,
    kept: Path,
) -> dict[str, Any]:
    """The errors on a partition. ``settings`` are those of the reference."""
    limits = config["limits"]
    strata = [stratum["name"] for stratum in config["problems_settings"]["strata"]]
    groups = {"puts": errors.puts_of(rows), "near the boundary": errors.puts_near_boundary(rows)}
    if read_form(model) == FORM:
        groups["calls"] = errors.calls_of(rows)
    checks, tables, covered = {}, {}, {}
    for title, options in groups.items():
        quotes, share = quotes_of(programs, model, options)
        ours = share == 1.0
        if title == "calls":
            # Where the borrow cost alone makes early exercise worth something, calls are outside
            # the promised range, and the PDE prices them.
            others = errors.summary(*options[~ours].compare(quotes[~ours], options.labels[~ours]))
            tables["calls outside the range"] = others
            bound = errors.borrow_cost_bound(options)
            # Rounding decides for a call that is this close to the edge.
            sure = np.abs(bound - errors.MOST_LEFT_OUT) > 1e-6 * errors.MOST_LEFT_OUT
            other_range = int((sure & (ours != (bound <= errors.MOST_LEFT_OUT))).sum())
        elif not ours.all():
            raise ValueError("the network does not cover all puts of its own range")
        covered[title] = options[ours], quotes[ours]
        tables[title] = errors.tables(*covered[title], strata)
        near = title == "near the boundary"
        checks[title] = errors.checks(
            tables[title],
            limits["near_boundary" if near else "all"],
            limits["exercise"]["most_disagree"] if title == "puts" else None,
        )
    if "calls" in covered:
        # Nothing may be left out that belongs to the promised range.
        checks["calls"]["in_another_range"] = {
            **{"value": other_range, "limit": 0, "passed": other_range == 0},
            **{"outside": tables["calls outside the range"]["options"], "calls": len(rows)},
        }
        both = [covered[title] for title in ("puts", "calls")]
        options = errors.together([options for options, _ in both])
        quotes = np.concatenate([quotes for _, quotes in both])
        tables["puts and calls"] = errors.tables(options, quotes, strata)
    passed = [report_checks(title, each) for title, each in checks.items()]
    return {
        "passed": all(passed),
        "checks": checks,
        "errors": tables,
        "reference": compare_with_reference(
            *(settings, programs, model, rows, kept),
            config["problems_settings"]["label_limits"]["pde_price"],
        ),
    }


# --- Gate 6 ---------------------------------------------------------------------------------------


def measure_shape(
    config: Mapping[str, Any],
    settings: Mapping[str, Any],
    programs: Programs,
    model: Path,
    kept: Path,
) -> dict[str, Any]:
    if read_form(model) != FORM:
        raise ValueError("there is no shape test for the control, because it only has puts")
    given = request(
        config["ranges"]["promised"],
        config["problems_settings"]["strata"],
        [("partition", 0), ("first_row", 0), ("corners", 0), *settings.items()],
    )
    about = digest((model / "manifest.txt").read_bytes())
    results = {}
    for part in ("lines", "switches", "edges", "borders"):
        print(f"now come the {part}", flush=True)
        command = ("dp_check_dividend_shape", model, part)
        output = output_of(programs, command, given, kept, about=about)
        results |= shape.read(output.decode().splitlines())
    limits = config["limits"]["near_boundary"]
    of_price = {name: limit for name, limit in limits.items() if name.startswith("price_")}
    report = shape.judge(results, settings, of_price)
    report_checks("shape", report["checks"])
    return report


# --- Outside the trained range --------------------------------------------------------------------


def measure_outside(
    config: Mapping[str, Any],
    settings: Mapping[str, Any],
    programs: Programs,
    model: Path,
    kept: Path,
) -> dict[str, Any]:
    """How fast the errors of the network alone grow there. Nothing is promised about them."""

    def generate(given: bytes) -> bytes:
        refusal = "hardly any problem"
        return output_of(programs, ("dp_generate_dividends",), given, kept, nothing_if=refusal)

    def price_alone(problems: np.ndarray, spots: np.ndarray) -> np.ndarray:
        return price(programs, model, problems, spots, "price-only")[:, 0]

    report = outside.measure(config["ranges"]["trained"], settings, generate, price_alone)
    print("price RMSE in millionths of the spot, by the distance from each edge of the range")
    print(f"{'':44}", *(f"{distance:>8.0%}" for distance in settings["distances"]))
    for edge, results in report.items():
        errors_there = (each["price"]["rmse"] if "price" in each else np.nan for each in results)
        print(f"{edge:44}", *(f"{1e6 * error:8.1f}" for error in errors_there))
    return report


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=("model_file", "accuracy", "shape", "outside"))
    parser.add_argument("attempt", type=int)
    options = parser.parse_args(arguments)

    config, evaluation = load_networks(), load_evaluation()
    commit = require_clean_tree(config)
    folder, record = attempt_folder(config, options.attempt), ROOT / config["record"]
    about = about_network(config, options.attempt)
    if not find_entries(record, "attempt_finished", **about):
        sys.exit("the record has no finished attempt with this model")
    programs, model = Programs(folder / "programs"), folder / "model"
    path = folder / f"{options.what.replace('_', '-')}.json"
    kept = ROOT / config["output"] / "kept"
    try:
        if options.what == "model_file":
            report = measure_model_file(config, programs, model)
            good = record_gate(config, programs, commit, 3, path, about, report)
            sys.exit(0 if good else 1)
        require_gates(config, (3,), about["model_sha256"])
        about["evaluation_sha256"] = evaluation["sha256"]
        for entry in read_record(record):
            if entry.get("evaluation_sha256", evaluation["sha256"]) != evaluation["sha256"]:
                raise ValueError("the record has a result with other settings for the evaluation")
        if options.what == "accuracy":
            gate = 4
            dataset = (ROOT / config[name] for name in ("dataset_folder", "dataset_manifest"))
            rows = read_partition(*dataset, "validation")
            report = measure_accuracy(config, evaluation["reference"], programs, model, rows, kept)
        elif options.what == "shape":
            gate = 6
            report = measure_shape(config, evaluation["shape"], programs, model, kept)
        else:
            errors_there = measure_outside(config, evaluation["outside"], programs, model, kept)
            about |= {
                **{"commit": commit, "config_sha256": config["sha256"]},
                **{"command": shlex.join(["python3", *sys.argv]), "cpu": cpu_model()},
                "programs": programs.digests,
            }
            found = writable({**about, "errors": errors_there})
            write_file(path, as_json(found))
            add_entry(record, "outside_the_range", found)
            return
    except ValueError as error:
        sys.exit(str(error))
    good = record_gate(config, programs, commit, gate, path, about, report)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
