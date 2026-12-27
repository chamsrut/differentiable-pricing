"""Tests of the shape rules of task 10B, with violations planted on purpose."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import american_network_models as models
import numpy as np
import pytest
from differentiable_pricing.ml import american_network_shape as shape

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import measure_american_network as measure

SETTINGS = {
    "spot_points": 41,
    "points_near_boundary": 21,
    "near_boundary_deviations": 0.1,
    "volatility_points": 11,
    "volatility": [0.05, 0.8],
}


def european(lines: np.ndarray) -> np.ndarray:
    """Black-Scholes prices, deltas, and vegas of any array of contracts."""
    normal = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)))
    root = np.sqrt(lines["maturity"])
    deviation = lines["volatility"] * root
    carry = lines["rate"] - lines["dividend_yield"]
    d1 = np.log(lines["spot"] / lines["strike"]) + carry * lines["maturity"]
    d1 = d1 / deviation + deviation / 2.0
    sign = np.where(lines["type"] == 1.0, 1.0, -1.0)
    stock = lines["spot"] * np.exp(-lines["dividend_yield"] * lines["maturity"])
    strike = lines["strike"] * np.exp(-lines["rate"] * lines["maturity"])
    price = sign * (stock * normal(sign * d1) - strike * normal(sign * (d1 - deviation)))
    delta = sign * stock / lines["spot"] * normal(sign * d1)
    vega = stock * np.exp(-d1 * d1 / 2.0) / math.sqrt(2.0 * math.pi) * root
    return np.stack((price, delta, vega), axis=-1)


def example_lines() -> tuple[np.ndarray, np.ndarray]:
    contracts = models.random_contracts(2, seed=21)
    boundaries = np.exp(-np.linspace(0.0, 0.6, len(contracts)))
    boundaries[::5] = np.nan
    farthest = np.minimum(0.7, 5.0 * contracts["volatility"] * np.sqrt(contracts["maturity"]))
    return (
        shape.spot_lines(contracts, boundaries, farthest, SETTINGS),
        shape.volatility_lines(contracts, SETTINGS),
    )


def test_lines_cover_the_range_and_crowd_around_the_boundary() -> None:
    contracts = models.random_contracts(1, seed=20)[:3]
    contracts["type"], contracts["volatility"] = [0.0, 1.0, 0.0], 0.2
    contracts["maturity"] = 1.0
    farthest = np.array([0.7, 0.7, 0.5])
    boundaries = np.array([0.8, 0.8, math.nan])
    lines = shape.spot_lines(contracts, boundaries, farthest, SETTINGS)
    assert lines.shape == (3, 62)
    log_moneyness = np.log(lines["spot"] / lines["strike"])
    # Around the strike, a point may appear twice.
    assert bool((np.diff(log_moneyness, axis=1) >= 0.0).all())
    assert bool((np.diff(log_moneyness[:2], axis=1) > 0.0).all())
    np.testing.assert_allclose(log_moneyness[:, 0], -farthest)
    np.testing.assert_allclose(log_moneyness[:, -1], farthest)
    # As a unit put, a call has spot and strike swapped.
    for line, middle in zip(log_moneyness, (math.log(0.8), -math.log(0.8), 0.0), strict=True):
        assert int((np.abs(line - middle) < 0.02).sum()) >= 21
    for name in ("strike", "maturity", "rate", "dividend_yield", "volatility", "type"):
        assert bool((lines[name] == contracts[name][:, None]).all())

    moved = shape.volatility_lines(contracts, SETTINGS)["volatility"]
    assert moved.shape == (3, 11)
    np.testing.assert_allclose(moved[:, [0, -1]], [[0.05, 0.8]] * 3)


def test_distances_from_chords_match_a_search_over_all_pairs() -> None:
    generator = np.random.default_rng(22)
    places = np.sort(generator.uniform(0.0, 1.0, (6, 15)), axis=1)
    values = (places - 0.4) ** 2 + generator.normal(0.0, [[0.0], [1e-3], [1e-2], [0.1], [1], [9]])
    values = values + generator.normal(0.0, 1e-3, values.shape) * np.arange(6)[:, None]
    found = shape.above_chords(places, values)
    for line in range(6):
        for point in range(15):
            most = 0.0
            for left in range(point):
                for right in range(point + 1, 15):
                    x, y = places[line, [left, right]], values[line, [left, right]]
                    most = max(most, values[line, point] - np.interp(places[line, point], x, y))
            assert found[line, point] == pytest.approx(most, abs=1e-12)


def test_a_repeated_point_does_no_harm() -> None:
    places = np.array([[0.0, 1.0, 1.0, 2.0, 3.0, 3.0]])
    values = np.array([[1.0, 0.5, 0.5, 0.2, 0.3, 0.3]])
    np.testing.assert_allclose(shape.above_chords(places, values), 0.0, atol=1e-15)
    values[0, 1:3] = 0.7
    np.testing.assert_allclose(shape.above_chords(places, values)[0], [0, 0.1, 0.1, 0, 0, 0])


def test_european_prices_break_no_rule() -> None:
    for lines, moving in zip(example_lines(), ("spot", "volatility"), strict=True):
        prices = european(lines)[..., 0]
        for name, amount in shape.rules(lines, prices, prices, moving).items():
            assert float(amount.max()) < 1e-13, name


@pytest.mark.parametrize("size", [1e-5, 1e-3])
def test_a_planted_mistake_is_found(size: float) -> None:
    spot_lines, volatility_lines = example_lines()
    unit = spot_lines["spot"]

    # A slow drift, which is tiny from one point to the next, against the direction of the price.
    prices = european(spot_lines)[..., 0]
    call = spot_lines["type"] == 1.0
    far = np.where(call, prices[:, -1:], prices[:, :1])  # flat, so that only the drift is left
    drift = np.linspace(0.0, size, prices.shape[1]) * np.where(call, -1.0, 1.0) * unit[:, :1]
    broken = shape.rules(spot_lines, far + drift, 0.0 * prices, "spot")
    found = broken["moves the wrong way with the spot"].max(axis=1)
    np.testing.assert_allclose(found, size, rtol=0.2)

    # One price that is too high, in the middle of a straight stretch.
    prices = np.where(call, 0.3, -0.3) * spot_lines["spot"] + spot_lines["strike"]
    prices[:, 30] += size * unit[:, 30]
    broken = shape.rules(spot_lines, prices, 0.0 * prices, "spot")
    np.testing.assert_allclose(broken["above a straight line"].max(axis=1), size, rtol=0.2)

    prices = european(volatility_lines)[..., 0]
    prices[:, 7] = prices[:, 6] - size * volatility_lines["spot"][:, 7]
    floors = prices.copy()
    floors[:, 3] += size * volatility_lines["spot"][:, 3]
    broken = shape.rules(volatility_lines, prices, floors, "volatility")
    assert bool((broken["falls with volatility"].max(axis=1) >= 0.999 * size).all())
    assert bool((broken["below its floor"].max(axis=1) >= 0.999 * size).all())
    most = np.where(volatility_lines["type"] == 1.0, volatility_lines["spot"], 0.0)
    most += np.where(volatility_lines["type"] == 0.0, volatility_lines["strike"], 0.0)
    prices = most * 1.1 + size * volatility_lines["spot"]
    broken = shape.rules(volatility_lines, prices, floors, "volatility")
    assert bool((broken["above its upper bound"] >= 0.999 * size).all())


def test_a_violation_is_a_fraction_of_the_spot() -> None:
    contracts = models.random_contracts(1, seed=5)[:4]
    contracts["dividend_yield"], contracts["maturity"] = 0.12, 2.0
    lines = np.repeat(contracts[:, None], 3, axis=1)
    floors = np.zeros(lines.shape)
    prices = lines["spot"] * (0.1 + np.array([0.0, 1e-3, 1e-3 - 0.9e-6]))
    broken = shape.rules(lines, prices, floors, "volatility")
    np.testing.assert_allclose(broken["falls with volatility"].max(axis=1), 0.9e-6, rtol=1e-6)


def test_a_price_must_rise_where_the_vega_is_visible() -> None:
    vegas = np.array([[0.0, 0.002, 0.002, 0.002, 0.0005]])
    assert shape.flat_steps(np.array([[1.0, 1.0, 1.1, 1.2, 1.2]]), vegas, 0.001) == (2, 0)
    assert shape.flat_steps(np.array([[1.0, 1.0, 1.0, 1.2, 1.2]]), vegas, 0.001) == (2, 1)
    assert shape.flat_steps(np.array([[1.0, 1.0, math.nan, 1.2, 1.2]]), vegas, 0.001) == (2, 2)


def test_slopes_are_checked_on_their_own() -> None:
    lines, _ = example_lines()
    exact = european(lines)[..., 1]
    for name, amount in shape.slopes(lines, exact, exact).items():
        assert float(amount.max()) < 1e-13, name
    broken = exact.copy()
    broken[:, 20:] -= 0.01
    found = {name: a.max(axis=1) for name, a in shape.slopes(lines, broken, exact).items()}
    np.testing.assert_allclose(found["unexpected change between neighbours"], 0.01)
    assert bool((found["falls with the spot"] > 0.0).any())
    outside = shape.slopes(lines, np.where(lines["type"] == 1.0, 1.02, 0.02), exact)
    np.testing.assert_allclose(outside["outside its bounds"], 0.02)


def test_the_switch_between_holding_and_exercising_is_found() -> None:
    contracts = models.random_contracts(1, seed=23)[:4]
    contracts["type"], contracts["spot"], contracts["strike"] = [0.0, 1.0, 0.0, 1.0], 100.0, 100.0
    farthest = np.full(4, 0.5)
    lines = shape.spot_lines(contracts, np.array([0.8, 0.8, 0.8, 0.8]), farthest, SETTINGS)
    value = shape.exercise_values(lines)
    results = np.stack((np.maximum(value, 0.0), 0.0 * value, 0.0 * value), axis=-1)
    # The third is never exercised, and the last always is where it is worth something.
    now = np.abs(np.log(lines["spot"] / 100.0)) >= -math.log(0.8)
    now[2] = False
    now[3] = True
    results[..., 2] = np.where(now & (value > 0.0), 0.0, 1.0)
    chosen, held, first = shape.switches(lines, results)
    assert chosen.tolist() == [0, 1, 3]
    spots = lines["spot"]
    assert spots[0, first[0]] <= 80.0 < spots[0, held[0]]
    assert spots[1, held[1]] < 125.0 <= spots[1, first[1]]
    assert held[0] == first[0] + 1 and held[1] == first[1] - 1
    assert spots[3, held[2]] <= 100.0 < spots[3, first[2]]


class PretendPrograms:
    """Stands in for the C++ programs. Every price is a Black-Scholes price, or exercising."""

    def __init__(self, mistake: float = 0.0, *, exercise: bool = False) -> None:
        self.mistake = mistake
        self.exercise = exercise

    def draw(self, count: int, seed: int, config: dict) -> np.ndarray:
        return models.random_contracts(1 + count // 5, seed=seed)

    def boundaries(self, rows: np.ndarray, config: dict) -> np.ndarray:
        return np.full(len(rows), math.nan)

    def price(self, method: str, setting: object, rows: np.ndarray) -> np.ndarray:
        results = np.zeros((len(rows), 4))
        results[:, :3], results[:, 3] = european(rows), 1.0
        if method != "Network":
            return results
        wrong = np.abs(np.log(rows["spot"] / rows["strike"])) < 0.02
        results[wrong, 0] += self.mistake * rows["spot"][wrong]
        if self.exercise:
            value = shape.exercise_values(rows)
            now = value > results[:, 0]
            slope = np.where(rows["type"] == 1.0, 1.0, -1.0)
            results[now, :3] = np.stack((value, slope, 0.0 * value), axis=-1)[now]
        return results


def small_shape_check(programs: PretendPrograms) -> dict:
    config = measure.load_config()
    config["shape"].update(SETTINGS, spot_lines=40, volatility_lines=60)
    return measure.measure_shape(config, programs, "Network", "-")


def test_the_whole_check_passes_good_prices_and_finds_bad_ones() -> None:
    report = small_shape_check(PretendPrograms())
    assert report["passed"]
    assert report["points"] == 40 * 62 + 60 * 11
    assert report["left_to_alo"] == 0
    assert report["checks"]["steps in volatility without a rise"]["steps"] > 100
    assert report["at_the_boundary"] == {"boundaries": 0}

    # A missing price fails every rule that sees it.
    for mistake, rule in ((2e-5, "above a straight line"), (math.nan, "above its upper bound")):
        report = small_shape_check(PretendPrograms(mistake))
        assert not report["passed"]
        assert not report["checks"][rule]["passed"]
        contract = report["checks"][rule]["contract"]
        assert abs(math.log(contract["spot"] / contract["strike"])) < 0.02


def test_a_missing_value_is_never_replaced_by_a_good_one() -> None:
    lines = models.random_contracts(1, seed=24)[:4].reshape(2, 2)
    worst = measure.Worst(1.0)
    for amounts in ([[0.1, 0.2], [0.3, 0.4]], [[0.1, 0.2], [math.nan, 5.0]], [[0.0, 2.0]] * 2):
        worst.add({"rule": np.array(amounts)}, lines)
    check = worst.checks()["rule"]
    assert math.isnan(check["value"])
    assert not check["passed"]
    assert check["above_limit"] == 4
    assert check["contract"]["spot"] == lines[1, 0]["spot"]


def test_the_kink_where_a_pricer_starts_to_exercise_is_measured() -> None:
    """The larger of the European price and the exercise value has a kink, but no jump."""
    report = small_shape_check(PretendPrograms(exercise=True))
    found = report["at_the_boundary"]
    assert found["boundaries"] >= 5
    assert found["price"]["largest"] < 1e-12
    assert found["slope"]["largest"] > 1e-3
