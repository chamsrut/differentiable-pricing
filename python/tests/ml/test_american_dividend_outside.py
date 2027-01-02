"""Tests of the errors outside the trained range that the report of task 10C shows."""

from __future__ import annotations

import math
import subprocess
from functools import cache

import american_dividend_models  # noqa: F401  # it makes the scripts importable
import numpy as np
import pytest
from differentiable_pricing.ml.american_dividend_pricer import PERIODS

import american_dividend_config as settings  # isort: skip
import american_dividend_outside as outside  # isort: skip
from generate_american_dataset import build  # isort: skip
from generate_american_dividend_dataset import columns, fields  # isort: skip

TRAINED = settings.load_networks()["ranges"]["trained"]
FEW = {**settings.load_evaluation()["outside"], "problems": 12, "spots": 2}


@cache
def generate(given: bytes) -> bytes:
    run = subprocess.run([build("dp_generate_dividends")], input=given, capture_output=True)
    if run.returncode != 0:
        assert b"hardly any problem" in run.stderr
        return b""
    return run.stdout


def draw(edge: str, distance: float) -> np.ndarray:
    given = outside.asked(TRAINED, FEW, edge, distance)
    return np.frombuffer(generate(given), fields(columns("train", FEW["spots"])))


def quantities(row: np.ndarray) -> dict[str, list[float]]:
    """What each limit of the range is about, computed once more."""
    rate, cost, volatility, maturity = (
        float(row[name]) for name in ("rate", "yield", "volatility", "maturity")
    )
    count = int(row["dividends"])
    dates, amounts = row["date"][:count].tolist(), row["amount"][:count].tolist()
    sizes = [
        amount / (math.exp(rate * (date - before)) - math.exp(cost * (date - before)))
        for before, date, amount in zip(dates, dates[1:], amounts[1:], strict=False)
    ]
    return {
        "volatility": [volatility],
        "maturity": [maturity],
        "deviation": [volatility * math.sqrt(maturity)],
        "rate": [rate],
        "borrow_cost": [cost / rate],
        "dividend": amounts,
        "small": sizes,
        "all_dividends": (sum(amounts) / row["spot"]).tolist(),
    }


@pytest.mark.parametrize("distance", [0.0, 0.25])
@pytest.mark.parametrize("edge", outside.EDGES)
def test_the_problems_are_beyond_one_edge_only(edge: str, distance: float) -> None:
    limit_name, upper = outside.EDGES[edge]
    width = 1.0 + FEW["width"]
    near, far = (1.0 / width, 1.0) if distance == 0.0 else (1.25, 1.25 * width)
    rows = draw(edge, distance)
    assert len(rows) == 12
    for row in rows:
        for name, values in quantities(row).items():
            low, high = TRAINED[name] if isinstance(TRAINED[name], list) else (0.0, TRAINED[name])
            if name != limit_name:
                assert all(low * 0.999999 <= value <= high * 1.000001 for value in values), name
                continue
            # The value that is furthest out. Each spot has its own share of the dividends.
            worst = [max(values) / high if upper else low / min(values)]
            if name == "all_dividends":
                worst = [value / high for value in values]
            assert all(near * 0.999999 <= value <= far * 1.000001 for value in worst), name


def test_nothing_is_twice_as_far_as_the_highest_volatility_for_the_time_to_expiry() -> None:
    (_, volatility), (_, maturity) = TRAINED["volatility"], TRAINED["maturity"]
    assert volatility * math.sqrt(maturity) < 2.0 * TRAINED["deviation"]
    assert len(draw("highest volatility for the time to expiry", 1.0)) == 0


def test_every_edge_has_its_own_problems() -> None:
    rows = [draw(edge, distance)[0] for edge in list(outside.EDGES)[:3] for distance in (0.0, 0.1)]
    assert len({float(row["rate"]) for row in rows}) == len(rows)


def test_the_report_has_the_errors_at_every_distance(monkeypatch: pytest.MonkeyPatch) -> None:
    edges = ("highest borrow cost", "highest volatility for the time to expiry", "highest rate")
    monkeypatch.setattr(outside, "EDGES", {edge: outside.EDGES[edge] for edge in edges})
    few = {**FEW, "distances": [0.0, 1.0]}
    labels: dict[bytes, float] = {}

    def remember(given: bytes) -> bytes:
        output = generate(given)
        rows = np.frombuffer(output, fields(columns("train", few["spots"])))
        for row in rows:
            for spot, price in zip(row["spot"], row["price"], strict=True):
                labels[float(row["rate"]), float(spot)] = float(price)
        return output

    def price(problems: np.ndarray, spots: np.ndarray) -> np.ndarray:
        """Off by 2e-6 of the spot, and without a price for the first put."""
        assert (problems[:, 1] < problems[:, 0]).all()
        found = np.array([labels[p[0], s] for p, s in zip(problems, spots, strict=True)])
        found += 2e-6 * spots
        found[0] = np.nan
        return found

    report = outside.measure(TRAINED, few, remember, price)
    assert list(report) == list(edges)
    for edge, results in report.items():
        assert [result["distance"] for result in results] == [0.0, 1.0], edge
        near, far = results
        assert (near["puts"], near["without_a_price"]) == (24, 1)
        assert near["price"]["rmse"] == pytest.approx(2e-6)
        assert near["price"]["bias"] == pytest.approx(2e-6)
        assert 0.0 <= near["exercised"] < 1.0
        assert 0.0 < near["dividends"] <= PERIODS
        assert near["replaced"] >= 0.0
        if edge == "highest borrow cost":  # above the rate, so there is no formula
            assert (far["puts"], far["without_a_price"]) == (24, 24)
            assert "price" not in far
        elif edge == "highest rate":
            assert (far["puts"], far["without_a_price"]) == (24, 1)
        else:
            assert far == {"distance": 1.0, "puts": 0, "without_a_price": 0}


def test_the_strata_cover_the_trained_range() -> None:
    stratum = FEW["stratum"]
    for name in outside.DRAWN:
        assert stratum[name] == TRAINED[name]
    assert stratum["dividend"][0] < TRAINED["small"] < stratum["dividend"][1]
    assert TRAINED["dividends"] == PERIODS
