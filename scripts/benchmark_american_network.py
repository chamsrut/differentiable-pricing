#!/usr/bin/env python3
"""Compare trained networks with every other pricer in speed, at equal error (gate 4 of task 10B).

    python3 scripts/benchmark_american_network.py [ATTEMPT]...

One program times all pricers in turn on one core, so nothing else may be running. A rival counts
only if its errors on the same contracts are no larger than those of the network. ALO has every
improvement that the network's pricer has, and a search over its settings and both of its starts
looks for the fastest one. All errors are against the reference. At the end, all cores run the same
pricer at once, for the networks and their closest rivals. This takes about 25 minutes, and every
network gets an entry in the record of task 10B. Without attempts, it compares all networks that
meet the error limits, which is what the choice needs.

The limits hold on one type of rented machine (see scripts/rented_speed_test.sh). On any other one,
the comparison is saved and shown, but it does not count as gate 4, and nothing is recorded.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final, NamedTuple

import numpy as np
from differentiable_pricing.ml.american_network_data import CONTRACT, LABELS
from differentiable_pricing.ml.american_network_record import find_entries
from freeze_american_network_results import compact_json
from generate_american_dataset import ROOT, cpu_model, digest
from generate_american_dataset import write as write_file
from measure_american_network import (
    PROCESSES,
    REFERENCE,
    Programs,
    about_network,
    attempt_folder,
    compare_with_limits,
    errors,
    farthest_spot,
    last_result,
    load_config,
    read_csv,
    record_gate,
    require_clean_tree,
    summary,
    writable,
)

# The type of machine on which the limits hold (DEC-058): CPU-TURIN.360V.1440G of the cloud provider
# Verda. AMD's server processors of the generation Turin are those of family 26.
PROCESSOR: Final = {"vendor_id": "AuthenticAMD", "cpu family": "26"}
CORES: Final = 360

BASELINES: Final = ROOT / "docs/results/american_baselines_results_v1.json"
STRESS_LIST: Final = ROOT / "cpp/fast/data/stress.csv"

# What a boundary can start from instead of the first guess of QD+.
SHARED_CURVE: Final = " from shared curve"
# ALO's settings: nodes, iterations, boundary points, and price points.
ALO_SEARCH: Final = ((4, 5, 6, 7, 8, 10, 12, 16), range(1, 7), (4, 8, 16), (7, 15, 23, 31))
# How a rival gets from the quick times of the search into the full comparison.
CLOSE_IN_TIME: Final = 1.1
MOST_PER_COMPARISON: Final = 4
# The chart shows the fastest ALO at each of these errors.
CHART_ERRORS: Final = (1e-5, 3e-6, 1e-6, 3e-7, 1e-7)
# A table is as good as a network if it meets the same limits and needs at most this much more time.
AS_GOOD: Final = 1.1

# The errors of a slow pricer are measured on fewer contracts: as many as one core prices in this
# many seconds, but at least the second number.
ERROR_SECONDS: Final = 10.0
FEWEST_CONTRACTS: Final = 200

# Times count only if other programs use at most this many cores, which is 3% of four cores, or this
# share of a large machine, where the system itself needs a little more.
OTHERS_MAY_USE: Final = 0.12
OTHERS_MAY_USE_OF_ALL: Final = 0.001
# Before the first timing, the machine must be quiet for this long.
QUIET_SECONDS: Final = 2.0
# When all cores work at once, every pricer gets this many rounds of this many seconds.
ALL_CORES: Final = (5, 0.4)

# The labels of the whole dataset took this many seconds on four cores (task 10A).
LABEL_SECONDS: Final = 205.0


class Pricer(NamedTuple):
    method: str
    setting: str


class Kind(NamedTuple):
    """What is timed, one contract at a time."""

    title: str
    time: str  # its name in the output of dp_time
    errors: int  # how many of the errors in price, delta, and vega must be no larger


KINDS: Final = (
    Kind("price", "one_price_ns", 1),
    Kind("price, delta, and vega", "one_with_greeks_ns", 3),
)
# Not a part of the gate, but reported: a slightly larger error in vega could otherwise exclude a
# rival that is as good in practice.
EQUAL_PRICE: Final = Kind("price, delta, and vega, at equal price error", "one_with_greeks_ns", 1)
LISTS: Final = ("random", "near_boundary")
# Tables in the network's place, by the size of their grids. Those of the plan correct the first
# guess. Others hold the whole boundary, like the network of attempt 3, or correct the shared curve.
TABLES: Final = tuple(
    Pricer("Boundary table", size + kind)
    for kind in ("", " without first guess", SHARED_CURVE)
    for size in ("30x15x12", "40x20x16", "60x30x24", "80x40x32")
)
ALO_NAMES: Final = ("ALO", "Improved ALO")
# Its iteration does not always converge. It is judged on the other contracts, to its advantage.
MAY_FAIL: Final = "Existing PDE"


def improved_alo() -> list[Pricer]:
    """Every setting of the search, from both starts."""
    return [
        Pricer("Improved ALO", "/".join(map(str, setting)) + start)
        for start in ("", SHARED_CURVE)
        for setting in itertools.product(*ALO_SEARCH)
    ]


def baselines() -> dict[Pricer, float]:
    """The pricers of task 10A, and the nanoseconds that each needed with delta and vega."""
    lines = json.loads(BASELINES.read_text())["times"]["random"][1:]
    return {
        Pricer(line["method"], line["setting"]): line["one_with_greeks_ns"]["median"]
        for line in lines
    }


def processor() -> dict[str, str]:
    """What Linux says about the first core."""
    lines = Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
    pairs = (line.split(":", 1) for line in lines if ":" in line)
    return {name.strip(): value.strip() for name, value in pairs}


def limits_hold_here() -> bool:
    """Whether this is the type of machine on which the limits hold."""
    here = processor()
    return os.cpu_count() == CORES and all(here.get(name) == PROCESSOR[name] for name in PROCESSOR)


def accurate_attempts(config: Mapping[str, Any]) -> list[int]:
    """The finished attempts whose networks meet the error limits. Only they need a speed."""
    record = ROOT / config["record"]
    for started in find_entries(record, "attempt_started")[-1:]:
        if not find_entries(record, "attempt_finished", attempt=started["attempt"]):
            sys.exit(f"attempt {started['attempt']} is not finished")
    found = []
    for finished in find_entries(record, "attempt_finished"):
        accuracy = last_result(config, 3, finished["model_sha256"])
        if accuracy is None:
            sys.exit(f"first measure the accuracy of attempt {finished['attempt']}")
        if accuracy["passed"]:
            found.append(finished["attempt"])
    return found


# --- Contracts ------------------------------------------------------------------------------------


def make_chains(contracts: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    """For each contract, a chain with the same maturity: half a batch of strikes, as put and call.

    A chain fills a batch, and its strikes cover the moneyness of the dataset.
    """
    batch = config["speed"]["batch"]
    lines = np.repeat(contracts[:, None], batch, axis=1)
    places = np.tile(np.linspace(-1.0, 1.0, batch // 2), 2)
    lines["strike"] = lines["spot"] * np.exp(places * farthest_spot(contracts, config)[:, None])
    lines["type"] = np.repeat([0.0, 1.0], batch // 2)
    return lines.ravel()


def make_lists(
    config: Mapping[str, Any], programs: Programs, networks: Sequence[Pricer]
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Random contracts, as many near the boundary, and chains.

    A network that has the spot as an input does not cover every contract near the boundary. Those
    are left out for all pricers. The second result is their share for each network.
    """
    count = config["speed"]["contracts"]
    # About half of them have a boundary, and one close enough to the strike.
    drawn = programs.draw(math.ceil(2.5 * count), config["speed"]["seed"], config)
    random = drawn[:count]
    near = programs.move_near_boundary(drawn, config, len(drawn))
    covered = np.ones(len(near), dtype=bool)
    left_out = {}
    for network in networks:
        if not bool((programs.price(*network, random)[:, 3] == 1.0).all()):
            raise ValueError("a network does not cover all contracts of its own range")
        found = programs.price(*network, near)[:, 3] == 1.0
        left_out[network.setting] = float((~found).mean())
        covered &= found
    near = near[covered][:count]
    if len(random) < count or len(near) < count:
        raise ValueError("too few contracts for a fair comparison")
    # Some tables of task 10A do not cover negative rates.
    chains = make_chains(random[random["rate"] > 0.0][: math.ceil(count / 256)], config)
    return {"random": random, "near_boundary": near, "chains": chains}, left_out


# --- Errors ---------------------------------------------------------------------------------------


def rmse(found: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(found * found, axis=0))


def as_accurate(rival: np.ndarray, network: np.ndarray, count: int) -> bool:
    """Whether the first ``count`` errors of a rival are no larger than those of a network.

    Both hold errors in price, delta, and vega, and NaN for contracts without a result. Only the
    contracts that both have priced count.
    """
    both = ~np.isnan(rival[:, 0]) & ~np.isnan(network[:, 0])
    if not bool(both.any()):
        return False
    return bool((rmse(rival[both, :count]) <= rmse(network[both, :count])).all())


def measured_errors(
    programs: Programs, pricer: Pricer, rows: np.ndarray, reference: np.ndarray, count: int
) -> np.ndarray:
    """The errors for the first ``count`` contracts, and NaN where the pricer gives no result."""
    results = programs.price(*pricer, rows[:count])
    covered = results[:, 3] == 1.0
    priced = np.isfinite(results[:, :3]).all(axis=1)
    if missing := int((covered & ~priced).sum()):
        found = f"{pricer.method} {pricer.setting} gave no number for {missing} contracts"
        if pricer.method != MAY_FAIL:
            raise ValueError(found)
        print(found, flush=True)
        covered &= priced
    found = np.full((len(rows), len(LABELS)), np.nan)
    found[:count][covered] = errors(
        rows[:count][covered], results[covered], reference[:count][covered]
    )
    return found


def contracts_for_errors(nanoseconds: float, available: int) -> int:
    affordable = ERROR_SECONDS * 1e9 / nanoseconds
    return int(min(max(affordable, FEWEST_CONTRACTS), available))


# --- Times ----------------------------------------------------------------------------------------


class IdleShare:
    """Measures how much of the machine nothing was using since this object was made."""

    def __init__(self) -> None:
        self.start = self._read()

    @staticmethod
    def _read() -> tuple[int, int]:
        ticks = [int(value) for value in Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
        return ticks[3] + ticks[4], sum(ticks[:8])  # a core that waits for a disk is idle

    def __call__(self) -> float:
        idle, total = (now - before for now, before in zip(self._read(), self.start, strict=True))
        return idle / total if total else 1.0


def require_quiet(idle: float, used_here: float) -> float:
    """Refuses to go on if other programs used more than a sliver of the machine.

    ``used_here`` is how many cores the comparison itself was using.
    """
    cores = os.cpu_count() or 1
    others = (1.0 - idle) * cores - used_here
    print(f"other programs use {max(others, 0.0):.2f} cores", flush=True)
    if others > max(OTHERS_MAY_USE, OTHERS_MAY_USE_OF_ALL * cores):
        raise RuntimeError(
            f"something else was running on {others:.2f} cores, so the times would be wrong"
        )
    return idle


def quiet_now() -> float:
    share = IdleShare()
    time.sleep(QUIET_SECONDS)
    return require_quiet(share(), 0.0)


def time_pricers(
    programs: Programs,
    pricers: Iterable[Pricer],
    rows: np.ndarray,
    rounds: int,
    seconds: float,
    calls: str,
) -> tuple[dict[str, Any], dict[Pricer, dict[str, Any]]]:
    """The machine, and what dp_time says about every pricer."""
    arguments = [rounds, seconds, calls, *itertools.chain.from_iterable(pricers)]
    output = programs.output("dp_time", arguments, rows).decode()
    machine, *lines = (json.loads(line) for line in output.splitlines())
    return machine, {Pricer(line["method"], line["setting"]): line for line in lines}


def time_all_cores(
    programs: Programs, pricers: Iterable[Pricer], rows: np.ndarray
) -> list[dict[str, Any]]:
    """How many prices per second all cores manage together, in batches.

    The contracts of a batch should differ in their volatility, as on a real surface. A chain with
    one volatility needs the boundary only once, whatever the pricer.
    """
    arguments = [*ALL_CORES, *itertools.chain.from_iterable(pricers)]
    try:
        output = programs.output("dp_all_cores", arguments, rows).decode()
    except subprocess.CalledProcessError as error:
        # This is not a part of gate 4, so it must not cost the comparison.
        print(f"no result for all cores at once: {error}", flush=True)
        return []
    return [json.loads(line) for line in output.splitlines()]


# --- The search over ALO's settings ---------------------------------------------------------------


def search_alo(
    programs: Programs,
    settings: Sequence[Pricer],
    lists: Mapping[str, np.ndarray],
    references: Mapping[str, np.ndarray],
) -> dict[Pricer, dict[str, np.ndarray]]:
    """The errors in price, delta, and vega of every setting on both lists, as RMSE."""
    programs.path("dp_price")

    def one(pricer: Pricer) -> dict[str, np.ndarray]:
        found = {}
        for name in LISTS:
            results = programs.run("dp_price", pricer, lists[name], 4)
            found[name] = rmse(errors(lists[name], results, references[name]))
            if not bool(np.isfinite(found[name]).all()):
                raise ValueError(f"ALO with the setting {pricer.setting} gave no number")
        return found

    with ThreadPoolExecutor(PROCESSES) as pool:
        return dict(zip(settings, pool.map(one, settings), strict=True))


def worth_timing(
    found: Mapping[Pricer, Mapping[str, np.ndarray]],
    times: Mapping[Pricer, Mapping[str, Any]],
    networks: Iterable[Mapping[str, np.ndarray]],
) -> list[Pricer]:
    """The settings that may be the fastest in some comparison, and those for the chart.

    ``networks`` holds the RMSEs of each network on both lists.
    """
    chosen: set[Pricer] = set()

    def by_time(name: str, kind: Kind, limits: np.ndarray) -> list[tuple[float, Pricer]]:
        good = [p for p, values in found.items() if (values[name][: len(limits)] <= limits).all()]
        return sorted((times[pricer][kind.time]["median"], pricer) for pricer in good)

    for limits, name, kind in itertools.product(networks, LISTS, (*KINDS, EQUAL_PRICE)):
        good = by_time(name, kind, limits[name][: kind.errors])
        close = [pricer for ns, pricer in good if ns <= CLOSE_IN_TIME * good[0][0]]
        chosen.update(close[:MOST_PER_COMPARISON])
    for level in CHART_ERRORS:
        chosen.update(pricer for _, pricer in by_time("random", KINDS[0], np.array([level]))[:1])
    return sorted(chosen)


# --- Gate 4 ---------------------------------------------------------------------------------------


def judge(
    network: Pricer,
    found: Mapping[Pricer, Mapping[str, np.ndarray]],
    times: Mapping[str, Mapping[Pricer, Mapping[str, Any]]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Gate 4 for one network, and the rivals behind it."""
    speed = config["speed"]
    checks: dict[str, dict[str, Any]] = {}
    rivals: dict[str, dict[str, Any]] = {}

    def nanoseconds(pricer: Pricer, name: str, kind: Kind) -> float:
        return float(times[name][pricer][kind.time]["median"])

    def fastest(pricers: Iterable[Pricer], name: str, kind: Kind) -> dict[str, Any] | None:
        """The fastest one of those whose errors are no larger than the network's."""
        good = [
            (nanoseconds(pricer, name, kind), pricer)
            for pricer in pricers
            if as_accurate(found[pricer][name], found[network][name], kind.errors)
        ]
        if not good:
            return None
        ns, pricer = min(good)
        return {
            "method": pricer.method,
            "setting": pricer.setting,
            "ns": ns,
            "times_the_network": ns / nanoseconds(network, name, kind),
            "rmse": rmse(found[pricer][name][~np.isnan(found[pricer][name][:, 0])]).tolist(),
        }

    def at_least(value: float, least: float) -> dict[str, Any]:
        return {"value": value, "at_least": least, "passed": value >= least}

    groups = {
        "ALO": [p for p in found if p.method in ALO_NAMES],
        "another baseline": [
            p
            for p in found
            if p.method not in (*ALO_NAMES, "Network", "Boundary table", "Interpolation table")
        ],
        "interpolation table": [p for p in found if p.method == "Interpolation table"],
        "table inside the design": [p for p in found if p.method == "Boundary table"],
    }
    for name in LISTS:
        own = nanoseconds(network, name, KINDS[0])
        most = speed["most_nanoseconds"]
        checks[f"{name}: ns for one price"] = {"value": own, "limit": most, "passed": own <= most}
        for kind in (*KINDS, EQUAL_PRICE):
            title = f"{name}: {kind.title}"
            rivals[title] = {
                "network_ns": nanoseconds(network, name, kind),
                "network_rmse": rmse(found[network][name]).tolist(),
                **{group: fastest(pricers, name, kind) for group, pricers in groups.items()},
            }
            if kind is EQUAL_PRICE:
                continue
            for group, least in (("ALO", speed["least_speedup"]), ("another baseline", 1.0)):
                rival = rivals[title][group]
                # Without a rival that is as accurate, the network is the fastest by definition.
                ratio = math.inf if rival is None else rival["times_the_network"]
                checks[f"{title}: times as fast as {group}"] = at_least(ratio, least)
    return {
        "checks": checks,
        "passed": all(check["passed"] for check in checks.values()),
        "rivals": rivals,
        "tables_as_good": [
            table.setting
            for table in groups["table inside the design"]
            if nanoseconds(table, "random", KINDS[0])
            <= AS_GOOD * nanoseconds(network, "random", KINDS[0])
            and meets_limits(found[table], config)
        ],
    }


def meets_limits(found: Mapping[str, np.ndarray], config: Mapping[str, Any]) -> bool:
    """Whether a pricer meets the error limits of gate 3 on these lists."""
    return all(
        check["passed"]
        for name, limits in (("random", "all"), ("near_boundary", "near_boundary"))
        for check in compare_with_limits(summary(found[name]), config["limits"][limits]).values()
    )


def break_even(network_ns: float, rival_ns: float, training_seconds: float) -> float:
    """After how many prices the time for labels and training is saved, on the same cores.

    Labels and training were timed on the machine of the cloud session. If the prices were timed on
    a faster one, this count is too high.
    """
    if rival_ns <= network_ns:
        return math.inf
    return PROCESSES * (LABEL_SECONDS + training_seconds) / ((rival_ns - network_ns) * 1e-9)


def outside_the_trained_range(programs: Programs, network: Pricer) -> dict[str, Any]:
    """How many contracts of the stress list ALO has to price, and how long that takes."""
    stress = read_csv(STRESS_LIST, CONTRACT)
    covered = programs.price(*network, stress)[:, 3] == 1.0
    result: dict[str, Any] = {"contracts": len(stress), "left_to_alo": int((~covered).sum())}
    for title, chosen in (("covered", covered), ("left to ALO", ~covered)):
        if bool(chosen.any()):
            _, times = time_pricers(programs, [network], stress[chosen], 5, 0.02, "one")
            result[title] = {kind.time: times[network][kind.time]["median"] for kind in KINDS}
    return result


# --- The whole comparison -------------------------------------------------------------------------


def compare(
    config: Mapping[str, Any],
    programs: Programs,
    networks: Sequence[Pricer],
    settings: Sequence[Pricer],
    slow: Mapping[Pricer, float],
) -> tuple[dict[str, Any], dict[Pricer, dict[str, Any]]]:
    """The errors and times of all pricers, and the verdict on each network."""
    speed = config["speed"]
    idle = {"start": quiet_now()}  # The times come much later, so a busy machine should fail here.
    lists, left_out = make_lists(config, programs, networks)
    references = {name: programs.price(*REFERENCE, lists[name]) for name in LISTS}
    print("the contracts and their reference prices are ready", flush=True)

    found: dict[Pricer, dict[str, np.ndarray]] = {}
    for pricer in (*networks, *TABLES, *slow):
        found[pricer] = {
            name: measured_errors(
                programs,
                pricer,
                lists[name],
                references[name],
                contracts_for_errors(slow.get(pricer, 1.0), len(lists[name])),
            )
            for name in LISTS
        }
    searched = search_alo(programs, settings, lists, references)
    print(f"the errors of {len(found) + len(searched)} pricers are measured", flush=True)

    idle["before_times"] = quiet_now()
    _, quick = time_pricers(programs, settings, lists["random"][:2000], 3, 0.01, "one")
    limits = [{name: rmse(found[network][name]) for name in LISTS} for network in networks]
    for pricer in worth_timing(searched, quick, limits):
        found[pricer] = {
            name: measured_errors(programs, pricer, lists[name], references[name], len(lists[name]))
            for name in LISTS
        }
    print(f"{len(found)} pricers are timed in full", flush=True)

    times = {}
    for name, calls in (("random", "both"), ("near_boundary", "one"), ("chains", "batch")):
        share = IdleShare()
        machine, times[name] = time_pricers(
            programs, found, lists[name], speed["rounds"], 0.05, calls
        )
        idle[name] = require_quiet(share(), 1.0)

    report = {
        "machine": {key: machine[key] for key in ("cpu", "compiler", "flags", "batch", "rounds")},
        "idle_share": idle,
        "contracts": {name: len(rows) for name, rows in lists.items()},
        "left_out_near_the_boundary": left_out,
        "pricers": [
            {
                "method": pricer.method,
                "setting": pricer.setting,
                "errors": {
                    name: summary(values[~np.isnan(values[:, 0])])
                    for name, values in found[pricer].items()
                },
                "times": {
                    name: {
                        key: value
                        for key, value in found_times[pricer].items()
                        if key not in Pricer._fields
                    }
                    for name, found_times in times.items()
                },
            }
            for pricer in found
        ],
        "alo_search": [
            {
                "setting": pricer.setting,
                "rmse": {name: values.tolist() for name, values in searched[pricer].items()},
                "quick_ns": {kind.time: quick[pricer][kind.time]["median"] for kind in KINDS},
            }
            for pricer in settings
        ],
    }
    verdicts = {
        network: {
            **judge(network, found, times, config),
            "outside_the_trained_range": outside_the_trained_range(programs, network),
        }
        for network in networks
    }
    closest = {
        Pricer(rivals["ALO"]["method"], rivals["ALO"]["setting"])
        for verdict in verdicts.values()
        for title, rivals in verdict["rivals"].items()
        if title.startswith("random") and rivals["ALO"] is not None
    }
    busy = [*networks, *TABLES, *sorted(closest)]
    report["all_cores"] = time_all_cores(programs, busy, lists["random"])
    return report, verdicts


def print_checks(checks: Mapping[str, Mapping[str, Any]]) -> None:
    for name, check in checks.items():
        verdict = "passed" if check["passed"] else "FAILED"
        bound = "at_least" if "at_least" in check else "limit"
        words = bound.replace("_", " ")
        print(f"{verdict}: {name}: {check['value']:.4g}, {words} {check[bound]:g}")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("attempts", type=int, nargs="*")
    asked = parser.parse_args(arguments).attempts

    config = load_config()
    attempts = sorted(set(asked or accurate_attempts(config)))
    commit = require_clean_tree(config)
    output = ROOT / config["output"]
    programs = Programs(output / "programs")
    for name in ("dp_generate", "dp_near_boundary", "dp_price", "dp_time", "dp_all_cores"):
        programs.path(name)  # A program that cannot be built should fail now, not at the end.
    networks = {}
    seconds = {}
    for attempt in attempts:
        found = find_entries(ROOT / config["record"], "attempt_finished", attempt=attempt)
        if not found:
            sys.exit(f"attempt {attempt} is not finished")
        if about_network(config, attempt)["model_sha256"] != found[-1]["model_sha256"]:
            sys.exit(f"the model file of attempt {attempt} is not the one in the record")
        networks[Pricer("Network", str(attempt_folder(config, attempt) / "model"))] = attempt
        seconds[attempt] = found[-1]["seconds"]
    counts = limits_hold_here()
    if not counts:
        print("the limits hold on another machine, so nothing here counts as gate 4", flush=True)
    report, verdicts = compare(config, programs, list(networks), improved_alo(), baselines())
    for network, attempt in networks.items():
        for title, rivals in verdicts[network]["rivals"].items():
            for name in ("ALO", "table inside the design"):
                if rivals[name] is not None:
                    rivals[name]["break_even_prices"] = break_even(
                        rivals["network_ns"], rivals[name]["ns"], seconds[attempt]
                    )
            print(f"attempt {attempt}, {title}: {rivals['network_ns']:.0f} ns, {rivals['ALO']}")
    names = {network.setting: f"attempt {attempt}" for network, attempt in networks.items()}
    for line in (*report["pricers"], *report["all_cores"]):
        line["setting"] = names.get(line["setting"], line["setting"])
    left_out = report["left_out_near_the_boundary"]
    report["left_out_near_the_boundary"] = {names[path]: left_out[path] for path in left_out}
    about_networks = ("rivals", "tables_as_good", "outside_the_trained_range")
    content = compact_json(
        {
            "commit": commit,
            "config_sha256": config["sha256"],
            "programs": programs.digests,
            "cpu": cpu_model(),
            "cores": os.cpu_count(),
            **writable(report),
            "networks": [
                {
                    "attempt": attempt,
                    **writable({name: verdicts[network][name] for name in about_networks}),
                }
                for network, attempt in networks.items()
            ],
        }
    )
    path = output / f"speed-{digest(content)[:12]}.json"
    write_file(path, content)
    all_passed = counts
    for network, attempt in networks.items():
        verdict = verdicts[network]
        print_checks(verdict["checks"])
        if not counts:
            continue
        about = {
            **about_network(config, attempt),
            "compared_with": [other for other in attempts if other != attempt],
            "comparison": path.name,
            "comparison_sha256": digest(content),
        }
        folder = attempt_folder(config, attempt)
        good = record_gate(config, programs, commit, 4, folder / "speed.json", about, verdict)
        all_passed = all_passed and good
    if counts:
        print("every network has its entry in the record", flush=True)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
