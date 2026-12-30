"""Tests of the plain network, the control of task 10C."""

from __future__ import annotations

import american_dividend_models as models
import numpy as np
import torch
from differentiable_pricing.ml import american_dividend_plain as plain
from differentiable_pricing.ml.american_dividend_file import as_stored
from differentiable_pricing.ml.american_dividend_network import WIDTHS, weight_count
from differentiable_pricing.ml.american_dividend_pricer import GREEKS, PERIODS
from differentiable_pricing.ml.american_dividend_training import (
    Examples,
    Goal,
    Settings,
    shared_zeros,
)

PROBLEMS, SPOTS = models.random_problems(120, seed=9)
GIVEN = torch.from_numpy(PROBLEMS)
SEEN = plain.as_seen(GIVEN, torch.from_numpy(np.log(SPOTS))[:, None])
SIZE = plain.Size(6, 8)


def test_the_control_is_as_large_as_the_largest_other_network() -> None:
    assert plain.Size(32, 38).weights == 4_207
    assert abs(plain.Size(32, 38).weights / weight_count(max(WIDTHS)) - 1.0) < 0.01


def test_what_the_network_sees() -> None:
    assert torch.isfinite(SEEN.option).all() and torch.isfinite(SEEN.dividends).all()
    np.testing.assert_array_equal(SEEN.paid.sum(1), PROBLEMS[:, 4])
    number = int(np.argmax(PROBLEMS[:, 4] == 3))
    rate, borrow_cost, volatility, maturity, _, *dates_and_amounts = PROBLEMS[number]
    dates, amounts = np.split(np.array(dates_and_amounts), 2)
    deviation = volatility * np.sqrt(maturity)
    interest, cost = rate * maturity / deviation, borrow_cost * maturity / deviation
    expected = np.log(0.01 + interest), np.arcsinh(10 * (interest - cost)), np.log(0.02 + deviation)
    np.testing.assert_allclose(SEEN.option[number], expected)
    since = np.array([dates[0], dates[1] - dates[0], dates[2] - dates[1]])
    expected = (np.sqrt(dates[:3] / maturity), np.sqrt(since / maturity))
    np.testing.assert_allclose(SEEN.dividends[number, :3, :2].T, expected)
    expected = amounts[:3] / (amounts[:3] + rate * since), np.log(amounts[:3] / deviation)
    np.testing.assert_allclose(SEEN.dividends[number, :3, 2:].T, expected)
    np.testing.assert_allclose(SEEN.spots[number, 0], np.log(SPOTS[number]) / deviation)


def test_only_dividends_that_are_paid_count() -> None:
    weights = models.random_plain_weights(SIZE, seed=2)
    results = plain.network(weights, SIZE, SEEN)
    others = PROBLEMS.copy()
    unpaid = np.arange(PERIODS) >= PROBLEMS[:, 4:5]
    others[:, 5:][np.hstack((unpaid, unpaid))] = 0.7
    seen = plain.as_seen(torch.from_numpy(others), torch.from_numpy(np.log(SPOTS))[:, None])
    np.testing.assert_array_equal(plain.network(weights, SIZE, seen), results)
    # Every dividend that is paid does.
    for number in np.flatnonzero(PROBLEMS[:, 4] > 0)[:20]:
        for place in range(int(PROBLEMS[number, 4])):
            others = PROBLEMS[number : number + 1].copy()
            others[0, 5 + PERIODS + place] *= 1.5
            seen = plain.as_seen(torch.from_numpy(others), SEEN.spots[number : number + 1])
            seen = plain.Seen(seen.option, seen.dividends, seen.paid, SEEN.spots[number][None])
            assert (plain.network(weights, SIZE, seen) != results[number]).any()


def test_slopes_and_scales() -> None:
    weights = models.random_plain_weights(SIZE, seed=3)
    results = plain.network(weights, SIZE, SEEN)
    moved = [
        plain.network(
            weights, SIZE, plain.Seen(SEEN.option, SEEN.dividends, SEEN.paid, SEEN.spots + move)
        )
        for move in (1e-5, -1e-5)
    ]
    slopes = (moved[0][:, 0] - moved[1][:, 0]) / 2e-5
    np.testing.assert_allclose(results[:, 1], slopes, atol=1e-9)

    scales = plain.scales_of(SEEN)
    scaled = scales.apply(SEEN)
    for values in (scaled.option, scaled.dividends[scaled.paid], scaled.spots):
        np.testing.assert_allclose(values.mean(0), 0.0, atol=1e-9)
        np.testing.assert_allclose(values.std(0), 1.0, rtol=1e-6)
    in_file = plain.network(scales.to_file(weights, SIZE), SIZE, SEEN)
    np.testing.assert_allclose(in_file[:, 0], plain.network(weights, SIZE, scaled)[:, 0])


def test_european_puts() -> None:
    """They cannot be worth more than American ones, and are worth as much if nobody exercises."""
    europeans = models.pricer().europeans(PROBLEMS, SPOTS)
    assert np.isfinite(europeans).all()
    americans = models.pricer().prices(PROBLEMS, SPOTS[:, None], np.zeros((len(PROBLEMS), 80)))
    gains = americans[:, 0, 0] - europeans[:, 0]
    assert (gains > -1e-7).all()
    assert (gains <= plain.most_worth(GIVEN).numpy()).all()
    assert (gains > 1e-4).any()


def test_the_first_weights_give_european_prices() -> None:
    weights = plain.first_weights(SIZE, torch.Generator().manual_seed(1))
    assert not plain.network(weights, SIZE, SEEN).any()
    found = plain.quotes(models.pricer(), SIZE, weights, PROBLEMS, SPOTS)
    europeans = models.pricer().europeans(PROBLEMS, SPOTS)
    exercised = europeans[:, 0] <= 1.0 - SPOTS
    np.testing.assert_allclose(found[~exercised], europeans[~exercised])
    assert exercised.any()
    np.testing.assert_array_equal(found[exercised, 1], -1.0)
    assert not found[exercised, 2:].any()
    np.testing.assert_array_equal(found[exercised, 0], 1.0 - SPOTS[exercised])


def test_greeks_match_shifted_inputs() -> None:
    pricer = models.pricer()
    weights = as_stored(models.random_plain_weights(SIZE, seed=4))
    found = plain.quotes(pricer, SIZE, weights, PROBLEMS, SPOTS)
    held = found[:, 1] > -1.0

    def early(problems: np.ndarray, spots: np.ndarray) -> np.ndarray:
        given = torch.from_numpy(problems)
        seen = plain.as_seen(given, torch.from_numpy(np.log(spots))[:, None])
        return (plain.most_worth(given) * plain.network(weights, SIZE, seen)[:, 0, 0]).numpy()

    def slope(column: int | None, size: np.ndarray) -> np.ndarray:
        """The central difference in a number of the problems, or in the spot."""
        values = []
        for move in (size, -size):
            problems, spots = PROBLEMS.copy(), SPOTS.copy()
            if column is None:
                spots += move
            elif column == 3:  # the date moves on, so everything comes closer
                problems[:, 3] -= move
                problems[:, 5 : 5 + PERIODS] -= move[:, None] * (problems[:, 5 : 5 + PERIODS] > 0)
            else:
                problems[:, column] += move
            values.append(early(problems, spots))
        return (values[0] - values[1]) / (2.0 * size)

    # The European part comes from C++ in single precision. Its tests are those of the pricer.
    added = found - pricer.europeans(PROBLEMS, SPOTS)
    first = np.where(PROBLEMS[:, 4] > 0, PROBLEMS[:, 5], PROBLEMS[:, 3])
    for greek, column, size in (
        ("delta", None, 1e-4 * SPOTS),
        ("rho", 0, 1e-4 * PROBLEMS[:, 0]),
        ("vega", 2, 1e-4 * PROBLEMS[:, 2]),
        ("theta", 3, 1e-4 * first),
    ):
        by_shift = slope(column, size)
        np.testing.assert_allclose(
            added[held, GREEKS.index(greek)], by_shift[held], rtol=1e-5, atol=1e-8, err_msg=greek
        )
    middle = early(PROBLEMS, SPOTS)
    size = 1e-3 * SPOTS
    bend = (early(PROBLEMS, SPOTS + size) - 2.0 * middle + early(PROBLEMS, SPOTS - size)) / size**2
    np.testing.assert_allclose(added[held, 2], bend[held], rtol=1e-4, atol=1e-7)


# --- Training -------------------------------------------------------------------------------------


def share_of(price: np.ndarray, delta: np.ndarray, spots: np.ndarray) -> plain.PlainShare:
    examples = Examples(PROBLEMS, spots, price, delta)
    settings = Settings(0.0, 0.01, 1e-3, 4.0, 8, 0.1, 1.5, 5, patience=40, least_progress=0.01)
    scales = plain.scales_of(plain.as_seen(GIVEN, torch.from_numpy(np.log(spots))))
    common = (Goal(3e-6, 1e-4, 10.0), settings, examples, examples)
    curvatures = shared_zeros(2, SIZE.weights, SIZE.weights)
    return plain.PlainShare(models.pricer(), SIZE, scales, *common, curvatures, 0)


def test_a_put_that_is_exercised_too_early_still_teaches() -> None:
    spots = SPOTS[:, None]
    europeans = models.pricer().europeans(PROBLEMS, SPOTS)
    exercise = 1.0 - SPOTS
    # All labels are a little above what exercise pays, so nobody exercises.
    label = np.maximum(europeans[:, 0], exercise + 1e-3)
    share = share_of(label[:, None], europeans[:, 1:2], spots)
    order = np.argsort(PROBLEMS[:, 4], kind="stable")
    too_early = (europeans[:, 0] < exercise)[order]
    assert too_early.any()

    weights = plain.first_weights(SIZE, torch.Generator().manual_seed(1)).numpy()
    errors = share.prepare(weights)[:, 0, 0]
    # In training, such a put has the value of holding it, and a larger error than in the pricer.
    expected = (europeans[:, 0] - label) / (3e-6 * SPOTS)
    np.testing.assert_allclose(errors, expected[order], atol=1e-6)
    assert share.derivatives(np.flatnonzero(too_early))[:, 0].any(1).all()
    values = share.validation_values(weights)[:, 0, 0]
    np.testing.assert_allclose(values, np.maximum(europeans[:, 0], exercise), atol=1e-12)


def test_a_put_that_is_rightly_exercised_has_no_error() -> None:
    spots = np.full((len(PROBLEMS), 2), 0.5)
    share = share_of(1.0 - spots, np.full_like(spots, -1.0), spots)
    weights = plain.first_weights(SIZE, torch.Generator().manual_seed(1)).numpy()
    errors = share.prepare(weights)
    europeans = models.pricer().europeans(share.examples.problems, spots[:, 0])
    exercised = europeans[:, 0] <= 0.5
    assert exercised.sum() > 10
    assert not errors[exercised].any()
    assert not share.derivatives(np.flatnonzero(exercised)).any()
    assert (errors[~exercised, 0] > 0.0).all()
    # The validation set keeps its order.
    values = share.validation_values(weights)
    exercised = models.pricer().europeans(PROBLEMS, spots[:, 0])[:, 0] <= 0.5
    np.testing.assert_array_equal(values[exercised], [[[0.5, 0.5], [-1.0, -1.0]]] * sum(exercised))
