"""Judges the shape of the prices for stocks with cash dividends (gate 6 of task 10C).

cpp/fast/apps/check_dividend_shape.cpp measures it. The program counts how many amounts are above
their limit, and a result that is not a number counts as well.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from itertools import product
from typing import Any, Final

import numpy as np
from measure_american_network import compare_with_limits, describe

RULES: Final = {
    "spot": (
        *("above its upper bound", "below its floor", "moves the wrong way"),
        "above a straight line",
    ),
    "volatility": (
        *("above its upper bound", "below its floor", "moves the wrong way"),
        "does not rise with the volatility",
    ),
}
SWITCHES: Final = {
    "put": (
        *("exercised today", "periods with exercise", "periods that begin with certain exercise"),
        *("number of points", "dividends that may take the whole stock"),
        "periods after the first ex-date with exercise",
    ),
    "call": ("ex-dates with exercise", "number of points"),
}
EDGES: Final = {
    ("put", "spot"): (
        "all dividends relative to the spot",
        "all dividends relative to the spot and the volatility",
    ),
    ("put", "volatility"): (
        *("lowest volatility", "highest volatility", "highest volatility for the time to expiry"),
        "all dividends relative to the spot and the volatility",
    ),
    ("call", "spot"): ("exercise because of the borrow cost",),
    ("call", "volatility"): ("exercise because of the borrow cost",),
}
BORDERS: Final = (
    *("the last day before expiry", "every dividend above the interest"),
    "one more dividend",
)
# The gate is about these. The other inputs of a switch are only reported.
JUDGED: Final = ("spot", "volatility")
# The rule for a line across an edge of the range. The others are only reported there, because
# nothing is promised beyond the edge, and next to the exercise boundary the PDE itself is off by up
# to 1.4e-5 of the spot.
ACROSS: Final = "moves the wrong way"


def expected() -> set[tuple[str, str, str, str]]:
    """Every result that there must be: its test, the type of the options, the input, the name."""
    types = ("put", "call")
    lines = {
        ("lines", kind, moving, rule)
        for kind, moving in product(types, JUDGED)
        for rule in RULES[moving]
    }
    switches = {
        ("switches", kind, moving, switch)
        for kind, moving in product(types, (*JUDGED, "rate", "date"))
        for switch in SWITCHES[kind]
    }
    edges = {("edges", *where, name) for where, names in EDGES.items() for name in names}
    return lines | switches | edges | {("borders", "put", "", name) for name in BORDERS}


def read(lines: Iterable[str]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """The results of the C++ program."""
    results: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for line in lines:
        result = json.loads(line)
        name = result.get("rule", result.get("switch"))
        key = result["test"], result["type"], result.get("input", ""), name
        if key in results:
            raise ValueError(f"the shape test has two results for {key}")
        results[key] = result
    return results


def check(amounts: Mapping[str, Any], limit: float, least: int) -> dict[str, Any]:
    """Whether no amount is above the limit, and whether there are enough of them."""
    rmse, largest = amounts["rmse_and_largest"]
    return {
        "value": largest,
        "limit": limit,
        "passed": amounts["above_limit"] == 0 and amounts["count"] >= least,
        "above_limit": amounts["above_limit"],
        "count": amounts["count"],
        "rmse": rmse,
        # Rate, borrow cost, volatility, time to expiry, spot, and each dividend: date and amount.
        "largest_at": amounts["largest_at"],
    }


def check_rule(name: str, result: Mapping[str, Any], limit: float, least: int) -> dict[str, Any]:
    """One rule for the prices on a line. It is not enough if one stays the same and has to rise."""
    return check(result, 0.0 if name == "does not rise with the volatility" else limit, least)


def judge(
    results: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
    settings: Mapping[str, Any],
    price_limits: Mapping[str, float],
) -> dict[str, Any]:
    """The checks of gate 6, and what is only reported.

    At the edges of the range, the price passes gradually from the network to the PDE. It must not
    jump at either end of that stretch, and it must not move the wrong way on it. A poor network
    would pass both tests, because it is mixed in so gradually. So its price at the edge also has
    to be as close to the PDE as ``price_limits`` say.
    """
    if set(results) != expected():
        raise ValueError(f"the shape test has other results: {set(results) ^ expected()}")
    limit = settings["limit"]
    checks, reported = {}, {}
    for (test, kind, moving, name), result in results.items():
        title = ", ".join(filter(None, (test, kind, moving, name)))
        if test == "lines":
            # A rule says nothing if hardly any line had a place for it.
            each = check_rule(name, result["amounts"], limit, least=1)
            each["lines"] = result["lines"]
            each["passed"] &= 2 * result["lines"] >= settings["rows"]
            checks[title] = each
            continue
        judged = moving in JUDGED
        least = settings["edges" if test == "edges" else "switches"] if judged else 0
        for part in ("jump", "wrong_way"):
            if part in result:
                where = checks if judged else reported
                where[f"{title}, {part.replace('_', ' ')}"] = check(result[part], limit, least)
        if "both_ways" in result:
            reported[f"{title}, both ways"] = check(result["both_ways"], limit, 0)
        if test == "edges":
            for rule in RULES[moving]:
                where = checks if rule == ACROSS else reported
                where[f"{title}, {rule}"] = check_rule(rule, result["line"][rule], limit, least)
            found = {"price": describe(np.array(result["differences"], float))}
            for measure, each in compare_with_limits(found, price_limits).items():
                checks[f"{title}, network against PDE, {measure}"] = each
    return {
        "passed": all(each["passed"] for each in checks.values()),
        "checks": checks,
        "reported": reported,
    }
