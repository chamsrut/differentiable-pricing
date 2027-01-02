"""Tests of the errors that gate 4 of task 10C reports."""

from __future__ import annotations

import math
from collections.abc import Callable
from statistics import NormalDist

import american_dividend_models as models
import numpy as np
import pytest
from differentiable_pricing.ml.american_dividend_greeks import gamma_errors
from differentiable_pricing.ml.american_dividend_pricer import PERIODS, PROBLEM

import american_dividend_config as settings  # isort: skip  # its folder comes from the models
import american_dividend_errors as errors  # isort: skip

CONFIG = settings.load_networks()
LIMITS = CONFIG["limits"]["all"]
STRATA = [stratum["name"] for stratum in CONFIG["problems_settings"]["strata"]]
DAY = 1.0 / 365.0


@pytest.fixture(scope="module")
def rows() -> np.ndarray:
    return models.measured_rows(60, seed=12)


def test_every_option_has_its_own_labels(rows: np.ndarray) -> None:
    puts, calls = errors.puts_of(rows), errors.calls_of(rows)
    assert (len(puts), len(calls)) == (120, 60)
    assert not puts.calls.any()
    assert calls.calls.all()
    for row, spot in ((0, 0), (17, 1), (59, 0)):
        put = puts[np.array([2 * row + spot])]
        assert put.spots[0] == rows["spot"][row, spot]
        assert put.labels[0].tolist() == [rows[name][row, spot] for name in errors.VALUES]
        assert put.strata[0] == rows["stratum"][row]
        assert calls.spots[row] == rows["spot"][row, 0]
        assert calls.labels[row].tolist() == rows["call"][row].tolist()
        # The rows in the form that the C++ programs read.
        read = put.rows()[0]
        names = ("rate", "yield", "volatility", "maturity", "dividends")
        assert read[:6].tolist() == [0.0, *(rows[name][row] for name in names)]
        assert read[6 : 6 + PERIODS].tolist() == rows["date"][row].tolist()
        assert read[6 + PERIODS : -1].tolist() == rows["amount"][row].tolist()
        assert read[-1] == put.spots[0]
        assert calls.rows()[row, 0] == 1.0


def test_only_puts_that_may_be_exercised_today_are_near_the_boundary(rows: np.ndarray) -> None:
    near = errors.puts_near_boundary(rows)
    may = np.isfinite(rows["near_boundary"]).all(1)
    assert 0 < len(near) == may.sum() < 60
    np.testing.assert_array_equal(near.spots, rows["near_boundary"][may, 0])
    np.testing.assert_array_equal(near.labels, rows["near_boundary"][may, 1:])
    np.testing.assert_array_equal(near.problems[:, 2], rows["volatility"][may])
    assert near.held(near.labels[:, 0]).all()


def test_the_errors_have_the_units_of_the_limits(rows: np.ndarray) -> None:
    puts = errors.puts_of(rows)
    spots, ones = puts.spots, np.ones(len(puts))
    gamma_per_percent, year, percent = 0.01 * spots, 365.0, 100.0
    wrong = puts.labels + np.column_stack(
        (
            LIMITS["price_rmse"] * spots,
            LIMITS["delta_rmse"] * ones,
            LIMITS["gamma_rmse"] / gamma_per_percent,
            LIMITS["vega_rmse"] * spots,
            LIMITS["theta_rmse"] * year * spots,
            LIMITS["rho_rmse"] * percent * spots,
        )
    )
    found, _ = puts.compare(wrong, puts.labels)
    for name, each in zip(errors.VALUES, found.T, strict=True):
        np.testing.assert_allclose(each, LIMITS[f"{name}_rmse"], rtol=1e-6)


def test_gamma_only_counts_where_both_agree_about_exercise(rows: np.ndarray) -> None:
    puts = errors.puts_of(rows)
    held = puts.held(puts.labels[:, 0])
    assert 5 < held.sum() < 115
    quotes = puts.labels.copy()
    quotes[:, 2] += 1e-3
    exercised, waiting = np.flatnonzero(held)[:3], np.flatnonzero(~held)[:2]
    quotes[exercised, 0] = 1.0 - puts.spots[exercised]
    quotes[waiting, 0] += 1e-6
    table = errors.tables(puts, quotes, STRATA)
    same = gamma_errors(puts.labels, quotes, puts.spots)
    assert table["all"]["disagree"] == 5 == same.disagree * len(puts)
    assert table["all"]["gamma"]["rmse"] == pytest.approx(same.rmse)
    assert table["gamma_with_all"]["rmse"] == pytest.approx(same.rmse_with_all)
    assert table["price_where_they_disagree"]["largest"] == same.largest_price_error
    assert table["all"]["price"]["largest"] == same.largest_price_error
    # Nobody exercises a call today, so all of them count.
    calls = errors.calls_of(rows)
    low = calls.labels.copy()
    low[:, 0] = 0.0
    assert errors.tables(calls, low, STRATA)["all"]["disagree"] == 0


def test_every_option_is_in_one_part_of_each_group(rows: np.ndarray) -> None:
    puts, calls = errors.puts_of(rows), errors.calls_of(rows)
    both = errors.together((puts, calls))
    assert len(both) == 180
    assert both.labels[120].tolist() == calls.labels[0].tolist()
    for title, parts in errors.groups(both, STRATA).items():
        assert (np.sum(list(parts.values()), axis=0) == 1).all(), title
    table = errors.tables(both, both.labels, STRATA)
    for parts in table["groups"].values():
        assert sum(part["options"] for part in parts.values()) == 180
    # Groups without options have no errors.
    only_puts = errors.groups(puts, STRATA)["kind of problem"]
    assert set(only_puts) == set(STRATA)
    empty = errors.summary(np.empty((0, 6)), np.empty(0, dtype=bool))
    assert empty == {"options": 0, "disagree": 0}


def one_option(**changes: float) -> errors.Options:
    """A put, at the money, for three months, with these changes."""
    values = {"call": 0.0, "volatility": 0.3, "maturity": 0.25, "spot": 1.0} | changes
    problem = np.zeros(PROBLEM)
    problem[[0, 2, 3]] = 0.04, values["volatility"], values["maturity"]
    dates, amount = values.get("dates", ()), values.get("amount", 0.004)
    problem[4] = len(dates)
    problem[5 : 5 + len(dates)] = dates
    problem[5 + PERIODS :][: len(dates)] = amount
    price = values.get("price", 0.2)
    return errors.Options(
        np.array([values["call"] == 1.0]),
        problem[None],
        np.array([values["spot"]]),
        np.array([[price, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        np.array([2]),
    )


@pytest.mark.parametrize(
    ("changes", "group", "part"),
    [
        ({"maturity": 7 * DAY}, "time to expiry", "up to a week"),
        ({"maturity": 8 * DAY}, "time to expiry", "up to 3 months"),
        ({"maturity": 0.25}, "time to expiry", "up to 3 months"),
        ({"maturity": 1.1}, "time to expiry", "longer"),
        ({"spot": 0.95}, "moneyness", "2% to 10% in the money"),
        ({"spot": 0.95, "call": 1.0}, "moneyness", "2% to 10% out of the money"),
        ({"spot": 1.2}, "moneyness", "more than 10% out of the money"),
        ({"spot": 1.01}, "moneyness", "within 2% of the strike"),
        ({"volatility": 0.1}, "volatility", "up to 10%"),
        ({"volatility": 0.41}, "volatility", "above 40%"),
        ({"spot": 0.7, "price": 0.3}, "exercise today, by the labels", "exercised"),
        ({"spot": 0.7, "price": 0.31}, "exercise today, by the labels", "held"),
        ({"spot": 1.3, "price": 0.3, "call": 1.0}, "exercise today, by the labels", "held"),
        ({}, "number of dividends", "none"),
        ({"dates": (0.1,)}, "number of dividends", "one"),
        ({"dates": (0.1, 0.2)}, "number of dividends", "2 to 4"),
        ({"dates": np.linspace(0.01, 0.2, 9)}, "number of dividends", "more"),
        ({"dates": (0.1, 0.2)}, "all dividends, relative to the spot", "up to 1%"),
        ({"dates": (0.1, 0.2), "spot": 0.7}, "all dividends, relative to the spot", "1% to 3%"),
        ({}, "all dividends, relative to the spot", "none"),
        ({"dates": (0.1,)}, "time between ex-dates, on average", "fewer than two dividends"),
        ({"dates": (0.05, 0.1, 0.25)}, "time between ex-dates, on average", "about a month"),
        ({"dates": (0.01, 0.24)}, "time between ex-dates, on average", "about a quarter"),
        ({"dates": (0.01,)}, "time to the first ex-date", "up to a week"),
        ({"dates": (0.05, 0.2)}, "time to the first ex-date", "up to a month"),
        ({"dates": (0.2,)}, "time to the first ex-date", "longer"),
        ({}, "time to the first ex-date", "no dividend"),
        ({}, "kind of problem", STRATA[2]),
    ],
)
def test_the_groups(changes: dict[str, float], group: str, part: str) -> None:
    parts = errors.groups(one_option(**changes), STRATA)[group]
    assert [name for name, chosen in parts.items() if chosen[0]] == [part]


Change = Callable[[np.ndarray, np.ndarray], None]


def failed(rows: np.ndarray, change: Change) -> set[str]:
    """The limits that a pricer with errors misses. ``change`` gets its quotes and the spots."""
    puts = errors.puts_of(rows)
    quotes = puts.labels.copy()
    change(quotes, puts.spots)
    table = errors.tables(puts, quotes, STRATA)
    checks = errors.checks(table, LIMITS, most_disagree=0.02)
    assert set(checks) == {*LIMITS, "disagree_about_exercise"}
    return {name for name, check in checks.items() if not check["passed"]}


def a_wrong_greek(index: int, share: float) -> Change:
    """Every put has this error, as a share of the limit."""

    def change(quotes: np.ndarray, spots: np.ndarray) -> None:
        ones = np.ones(len(spots))
        units = (spots, ones, 100.0 / spots, spots, 365.0 * spots, 100.0 * spots)
        quotes[:, index] += share * LIMITS[f"{errors.VALUES[index]}_rmse"] * units[index]

    return change


@pytest.mark.parametrize("index", range(1, 6))
def test_the_limit_of_every_greek_is_checked(index: int, rows: np.ndarray) -> None:
    assert failed(rows, a_wrong_greek(index, 0.99)) == set()
    assert failed(rows, a_wrong_greek(index, 1.01)) == {f"{errors.VALUES[index]}_rmse"}


@pytest.mark.parametrize(
    ("count", "error", "expected"),
    [
        (0, 0.0, set()),
        (1, 3.2e-5, set()),
        (1, 3.4e-5, {"price_rmse"}),
        (2, 2e-5, {"price_p99"}),
        (1, 1.1e-4, {"price_rmse", "price_largest"}),
    ],
)
def test_the_limits_of_the_price(
    count: int, error: float, expected: set[str], rows: np.ndarray
) -> None:
    def change(quotes: np.ndarray, spots: np.ndarray) -> None:
        held = np.flatnonzero(quotes[:, 0] > 1.0 - spots + 1e-9)[:count]
        quotes[held, 0] += error * spots[held]

    assert failed(rows, change) == expected


def test_what_the_borrow_cost_alone_may_make_exercise_worth(rows: np.ndarray) -> None:
    """Against the formula of Black and Scholes as textbooks write it."""
    calls = errors.calls_of(rows)
    bound = errors.borrow_cost_bound(calls)
    rate, cost, volatility, maturity = calls.problems[:, :4].T
    assert (bound[cost == 0.0] == 0.0).all()
    assert (bound > errors.MOST_LEFT_OUT).any()
    assert ((bound > 0.0) & (bound < errors.MOST_LEFT_OUT)).any()
    for index in np.flatnonzero(cost):
        spot, strike, years = calls.spots[index], rate[index] / cost[index], maturity[index]
        spread = volatility[index] * math.sqrt(years)
        upper = (math.log(spot / strike) + rate[index] * years) / spread + spread / 2.0
        normal = NormalDist().cdf
        call = spot * normal(upper)
        call -= strike * math.exp(-rate[index] * years) * normal(upper - spread)
        expected = cost[index] * years * call / spot
        assert bound[index] == pytest.approx(expected, rel=1e-9, abs=1e-14)


def test_a_missing_number_fails(rows: np.ndarray) -> None:
    def change(quotes: np.ndarray, spots: np.ndarray) -> None:
        quotes[3, 0] = quotes[4, 5] = np.nan

    assert failed(rows, change) >= {"price_rmse", "price_p99", "price_largest", "rho_rmse"}


@pytest.mark.parametrize(
    ("large", "missing", "passes"), [(0, 0, True), (2, 0, True), (3, 0, False), (0, 1, False)]
)
def test_only_the_largest_errors_of_rho_do_not_count(
    large: int, missing: int, passes: bool, rows: np.ndarray
) -> None:
    puts = errors.puts_of(np.tile(rows, 17))  # 2,040 puts, and 0.1% of them are two
    quotes = puts.labels.copy()
    quotes[:, 5] += 0.9 * LIMITS["rho_rmse"] * 100.0 * puts.spots
    quotes[5 : 5 + large, 5] -= 1.0
    quotes[100 : 100 + missing, 5] = np.nan
    table = errors.tables(puts, quotes, STRATA)
    check = errors.checks(table, LIMITS)["rho_rmse"]
    assert check["passed"] == passes
    # The report also has the error with all options.
    found, _ = puts.compare(quotes, puts.labels)
    everything = pytest.approx(np.sqrt((found[:, 5] ** 2).mean()), nan_ok=True)
    assert check["with_all"] == everything
    assert table["all"]["rho"]["rmse"] == everything
    if large == 2:
        assert check["with_all"] > 2.0 * check["limit"] > check["value"]
        assert check["value"] == pytest.approx(0.9 * check["limit"])


@pytest.mark.parametrize(("count", "expected"), [(2, set()), (3, {"disagree_about_exercise"})])
def test_too_many_disagreements_fail(count: int, expected: set[str], rows: np.ndarray) -> None:
    def change(quotes: np.ndarray, spots: np.ndarray) -> None:
        exercised = np.flatnonzero(quotes[:, 0] <= 1.0 - spots + 1e-12)[:count]
        quotes[exercised, 0] += 1e-9

    assert failed(rows, change) == expected
