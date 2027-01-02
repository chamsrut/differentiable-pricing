"""The errors of a pricer for American options on stocks with cash dividends (gate 4 of task 10C).

An option has a strike of one. The errors are in the units of the limits: relative to the spot,
gamma for a move of 1%, theta for a day, and rho for a percentage point.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Final

import numpy as np
from differentiable_pricing.ml.american_dividend_greeks import GREEKS, as_judged, is_held
from differentiable_pricing.ml.american_dividend_pricer import PERIODS, PROBLEM, problems_of
from measure_american_network import compare_with_limits, describe

VALUES: Final = ("price", *GREEKS)
DAY: Final = 1.0 / 365.0
# A call is in the promised range if the borrow cost alone makes early exercise worth at most this
# much, relative to the spot.
MOST_LEFT_OUT: Final = 1e-7
# The options with the largest errors of rho do not count toward its limit. This is their share.
RHO_LEFT_OUT: Final = 1e-3


@dataclass(frozen=True)
class Options:
    """Some options and their labels, one row for each."""

    calls: np.ndarray  # whether it is a call
    problems: np.ndarray
    spots: np.ndarray
    labels: np.ndarray  # price and Greeks, per unit and per year
    strata: np.ndarray

    def __len__(self) -> int:
        return len(self.spots)

    def __getitem__(self, chosen: np.ndarray | slice) -> Options:
        return Options(*(getattr(self, field.name)[chosen] for field in fields(self)))

    def rows(self) -> np.ndarray:
        """In the form that cpp/fast/apps/price_dividend_options.cpp reads."""
        return np.column_stack((self.calls.astype(float), self.problems, self.spots))

    def held(self, prices: np.ndarray) -> np.ndarray:
        """Whether an option with this price is not exercised today.

        Nobody exercises a call today, because every ex-date lies in the future.
        """
        return self.calls | is_held(prices, self.spots)

    def compare(self, one: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The differences of two methods, and where they agree about exercise today."""
        differences = as_judged(one, self.spots) - as_judged(other, self.spots)
        return differences, self.held(one[:, 0]) == self.held(other[:, 0])


def together(parts: Sequence[Options]) -> Options:
    return Options(
        *(
            np.concatenate([getattr(part, field.name) for part in parts])
            for field in fields(Options)
        )
    )


def _options(rows: np.ndarray, call: bool, chosen: np.ndarray, values: np.ndarray) -> Options:
    """``chosen`` says which row each option belongs to, and ``values`` has its spot and labels."""
    kind = np.full(len(chosen), call)
    problems, strata = problems_of(rows)[chosen], rows["stratum"][chosen].astype(int)
    return Options(kind, problems, values[:, 0], values[:, 1:], strata)


def puts_of(rows: np.ndarray) -> Options:
    """The puts of a partition: every problem at all of its spots."""
    values = np.stack([rows[name] for name in ("spot", *VALUES)], -1)
    chosen = np.repeat(np.arange(len(rows)), values.shape[1])
    return _options(rows, False, chosen, values.reshape(len(chosen), -1))


def calls_of(rows: np.ndarray) -> Options:
    """The calls of a partition: every problem at its first spot."""
    values = np.column_stack((rows["spot"][:, 0], rows["call"]))
    return _options(rows, True, np.arange(len(rows)), values)


def puts_near_boundary(rows: np.ndarray) -> Options:
    """One more put for every problem in which it may pay to exercise today."""
    chosen = np.flatnonzero(np.isfinite(rows["near_boundary"][:, 0]))
    return _options(rows, False, chosen, rows["near_boundary"][chosen])


def borrow_cost_bound(options: Options) -> np.ndarray:
    """What the borrow cost alone makes early exercise of each call worth, at most.

    This is borrow_cost_bound() of cpp/fast/src/dividend_range.hpp, written once more, so that the
    pricer alone does not say which calls count: the borrow cost for the whole time, times a call
    on a stock that pays nothing, with the strike at which the borrow cost is as high as the
    interest.
    """
    rate, cost, volatility, maturity = options.problems[:, :4].T
    normal = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)), otypes=[float])
    deviation = volatility * np.sqrt(maturity)
    with np.errstate(divide="ignore"):  # without a borrow cost, that strike is infinite
        above = np.log(options.spots * cost / rate) + rate * maturity
    d = above / deviation - 0.5 * deviation
    with np.errstate(over="ignore", invalid="ignore"):
        call = normal(d + deviation) - np.exp(-above) * normal(d)
    return np.where(cost > 0.0, cost * maturity * call, 0.0)


# --- Statistics -----------------------------------------------------------------------------------


def summary(found: np.ndarray, agree: np.ndarray, values: Sequence[str] = VALUES) -> dict[str, Any]:
    """The statistics of each error. Gamma only counts where both methods agree about exercise."""
    result: dict[str, Any] = {"options": len(found), "disagree": int((~agree).sum())}
    for index, name in enumerate(values):
        errors = found[agree if name == "gamma" else slice(None), index]
        if len(errors) > 0:
            result[name] = describe(errors)
    return result


def rho_that_counts(errors: np.ndarray) -> np.ndarray:
    """The errors of rho without the largest ones (DEC-076, DEC-077).

    Rho itself jumps at some points, and a handful of options next to them would decide about the
    limit. A missing number always counts.
    """
    left_out = int(RHO_LEFT_OUT * len(errors))
    if left_out == 0 or not np.isfinite(errors).all():
        return errors
    return errors[np.argsort(np.abs(errors))[:-left_out]]


def groups(options: Options, strata: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    """Which options belong together in the tables of a report."""
    problems, spots = options.problems, options.spots
    volatility, maturity, count = problems[:, 2], problems[:, 3], problems[:, 4]
    dates, amounts = problems[:, 5 : 5 + PERIODS], problems[:, 5 + PERIODS : PROBLEM]
    exists = np.arange(PERIODS) < count[:, None]
    last = np.where(exists, dates, 0.0).max(1)
    apart = np.divide(last - dates[:, 0], count - 1.0, out=np.zeros_like(last), where=count > 1.0)
    first = np.where(count > 0.0, dates[:, 0], np.inf)
    # Positive if the option is in the money.
    inside = np.log(spots) * np.where(options.calls, 1.0, -1.0)

    def parts(values: np.ndarray, *limits: tuple[str, float]) -> dict[str, np.ndarray]:
        """Each part has a name and ends at a limit, which belongs to it."""
        place = np.searchsorted([limit for _, limit in limits], values)
        return {name: place == index for index, (name, _) in enumerate(limits)}

    held = options.held(options.labels[:, 0])
    return {
        "time to expiry": parts(
            maturity,
            ("up to a week", 7.0 * DAY),
            ("up to 3 months", 0.25),
            ("up to a year", 1.0),
            ("longer", np.inf),
        ),
        "moneyness": parts(
            inside,
            ("more than 10% out of the money", -0.1),
            ("2% to 10% out of the money", -0.02),
            ("within 2% of the strike", 0.02),
            ("2% to 10% in the money", 0.1),
            ("more than 10% in the money", np.inf),
        ),
        "volatility": parts(
            volatility,
            ("up to 10%", 0.1),
            ("10% to 20%", 0.2),
            ("20% to 40%", 0.4),
            ("above 40%", np.inf),
        ),
        "exercise today, by the labels": {"held": held, "exercised": ~held},
        "number of dividends": parts(
            count, ("none", 0.0), ("one", 1.0), ("2 to 4", 4.0), ("5 to 8", 8.0), ("more", np.inf)
        ),
        "all dividends, relative to the spot": parts(
            np.where(exists, amounts, 0.0).sum(1) / spots,
            ("none", 0.0),
            ("up to 1%", 0.01),
            ("1% to 3%", 0.03),
            ("more", np.inf),
        ),
        "time between ex-dates, on average": parts(
            apart,
            ("fewer than two dividends", 0.0),
            ("about a month", 0.15),
            ("about a quarter", 0.35),
            ("about half a year", 0.75),
            ("about a year", np.inf),
        ),
        "time to the first ex-date": parts(
            first,
            ("up to a week", 7.0 * DAY),
            ("up to a month", 30.0 * DAY),
            ("longer", 1e9),
            ("no dividend", np.inf),
        ),
        "kind of problem": {name: options.strata == index for index, name in enumerate(strata)},
    }


def tables(options: Options, quotes: np.ndarray, strata: Sequence[str]) -> dict[str, Any]:
    """All statistics of some options. ``quotes`` has the price and the Greeks of the pricer."""
    found, agree = options.compare(quotes, options.labels)
    return {
        "all": summary(found, agree),
        # Gamma's error with the options that do not count, and how far off their prices are.
        "gamma_with_all": describe(found[:, 2]),
        "price_where_they_disagree": describe(found[~agree, 0]) if not agree.all() else {},
        "rho_that_counts": describe(rho_that_counts(found[:, 5])),
        "groups": {
            title: {name: summary(found[chosen], agree[chosen]) for name, chosen in each.items()}
            for title, each in groups(options, strata).items()
        },
    }


def checks(
    table: Mapping[str, Any], limits: Mapping[str, float], most_disagree: float | None = None
) -> dict[str, Any]:
    """Every limit with the value that was measured.

    With ``most_disagree``, the labels and the pricer may only disagree about exercise for this
    share of the options, because gamma does not count for them. The largest errors of rho do not
    count toward its limit, see rho_that_counts().
    """
    result = compare_with_limits(table["all"] | {"rho": table["rho_that_counts"]}, limits)
    if "rho_rmse" in result:
        result["rho_rmse"]["with_all"] = table["all"]["rho"]["rmse"]
    if most_disagree is not None:
        share = table["all"]["disagree"] / table["all"]["options"]
        result["disagree_about_exercise"] = {
            "value": share,
            "limit": most_disagree,
            "passed": share <= most_disagree,
        }
    return result
