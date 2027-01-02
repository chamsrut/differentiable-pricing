"""Tests of the judge of gate 6 of task 10C, with the results of the real C++ program."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import american_dividend_models as models
import pytest

import american_dividend_config as settings  # isort: skip  # its folder comes from the models
import american_dividend_shape as shape  # isort: skip
import measure_american_dividend_network as measure  # isort: skip

EVALUATION = settings.load_evaluation()
CONFIG = settings.load_networks()
# What the network may be off at an edge of the range. Without training, it is off by more.
ROUGH = {"price_rmse": 0.1, "price_p99": 0.1, "price_largest": 0.1}
# So few options that the test takes seconds.
FEW = {
    **EVALUATION["shape"],
    **{"rows": 6, "spot_points": 41, "points_near": 21, "volatility_step": 0.05},
    **{"switches": 1, "most_rows": 400, "edges": 1, "steps": 2},
}
Results = dict[tuple[str, str, str, str], dict[str, Any]]


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """The report for a small network with random weights, and the folder of the outputs."""
    folder = tmp_path_factory.mktemp("shape")
    programs = measure.Programs(folder / "programs")
    model, kept = models.FOLDER / "dividends_32", folder / "kept"
    return measure.measure_shape(CONFIG, FEW, programs, model, kept), kept


@pytest.fixture
def results(measured: tuple[dict[str, Any], Path]) -> Results:
    _, kept = measured
    outputs = sorted(kept.iterdir())
    assert len(outputs) == 4  # lines, switches, edges, and borders
    lines = [line for output in outputs for line in output.read_text().splitlines()]
    found = shape.read(lines)
    assert len(found) == len(lines)
    return copy.deepcopy(found)


def test_even_a_network_without_training_has_the_right_shape(
    measured: tuple[dict[str, Any], Path], results: Results
) -> None:
    report, _ = measured
    checks, reported = report["checks"], report["reported"]
    # But at the edges of the range, its prices are not close enough to those of the PDE.
    assert not report["passed"]
    missed = [title for title, check in checks.items() if not check["passed"]]
    assert missed
    assert all("edges, put" in title and "network against PDE" in title for title in missed)
    limits = CONFIG["limits"]["near_boundary"]
    of_price = {name: limits[name] for name in ROUGH}
    assert report == shape.judge(results, FEW, of_price)
    assert shape.judge(results, FEW, ROUGH)["passed"]
    for title in (
        "lines, put, spot, above a straight line",
        "lines, call, volatility, moves the wrong way",
        "switches, put, spot, exercised today, jump",
        "switches, call, volatility, number of points, wrong way",
        "edges, put, volatility, lowest volatility, jump",
        "edges, call, spot, exercise because of the borrow cost, moves the wrong way",
    ):
        assert checks[title]["passed"]
        assert checks[title]["count"] > 0
    for title in (
        "switches, put, rate, exercised today, jump",
        "edges, put, volatility, lowest volatility, both ways",
        "edges, put, volatility, lowest volatility, does not rise with the volatility",
        "edges, put, spot, all dividends relative to the spot, above a straight line",
        "borders, put, one more dividend, both ways",
    ):
        assert title in reported
    for title, check in checks.items():
        name = title.rpartition(", ")[2]
        assert check["limit"] == of_price.get(name, 0.0 if "not rise" in name else 1e-6)
    # A price that keeps a rule with room to spare does not count as a violation.
    for check in (*checks.values(), *reported.values()):
        assert check.get("rmse", 0.0) <= max(check["value"], 0.0)
    of_edge = "edges, call, volatility, exercise because of the borrow cost, network against PDE, "
    largest = results["edges", "call", "volatility", "exercise because of the borrow cost"]
    assert checks[f"{of_edge}price_largest"]["value"] == pytest.approx(
        largest["both_ways"]["rmse_and_largest"][1]
    )


def test_the_program_finds_violations(tmp_path: Path) -> None:
    """With a limit below zero, every amount is one, so each check of the C++ program fails."""
    impossible = {**FEW, "limit": -1.0}
    programs = measure.Programs(tmp_path / "programs")
    model = models.FOLDER / "dividends_32"
    report = measure.measure_shape(CONFIG, impossible, programs, model, tmp_path / "kept")
    for title, check in report["checks"].items():
        # These two have limits of their own.
        if "does not rise" not in title and "network against PDE" not in title:
            # The upper bound lies far above most prices.
            assert check["above_limit"] > 0 or "upper bound" in title, title
            assert not check["passed"] or "upper bound" in title, title


def test_a_network_that_is_wrong_at_an_edge_fails(results: Results) -> None:
    edge = "edges", "put", "volatility", "highest volatility"
    title = ", ".join(edge)
    results[edge]["differences"] = [0.0] * 199 + [1.01e-4]
    strict = {"price_rmse": 1e-5, "price_p99": 5e-5, "price_largest": 1e-4}
    checks = shape.judge(results, FEW, strict)["checks"]
    assert not checks[f"{title}, network against PDE, price_largest"]["passed"]
    assert checks[f"{title}, network against PDE, price_rmse"]["passed"]
    # One missing price is enough.
    results[edge]["differences"] = [0.0] * 199 + [float("nan")]
    checks = shape.judge(results, FEW, strict)["checks"]
    for name in strict:
        assert not checks[f"{title}, network against PDE, {name}"]["passed"]


def failed(results: Results, settings: dict[str, Any] = FEW) -> list[str]:
    report = shape.judge(results, settings, ROUGH)
    titles = [title for title, check in report["checks"].items() if not check["passed"]]
    assert report["passed"] == (not titles)
    return titles


@pytest.mark.parametrize(
    ("result", "part", "title"),
    [
        (
            ("lines", "call", "spot", "moves the wrong way"),
            "amounts",
            "lines, call, spot, moves the wrong way",
        ),
        (
            ("lines", "put", "volatility", "does not rise with the volatility"),
            "amounts",
            "lines, put, volatility, does not rise with the volatility",
        ),
        (
            ("switches", "put", "volatility", "periods with exercise"),
            "wrong_way",
            "switches, put, volatility, periods with exercise, wrong way",
        ),
        (
            ("edges", "put", "spot", "all dividends relative to the spot"),
            "jump",
            "edges, put, spot, all dividends relative to the spot, jump",
        ),
        (
            ("edges", "call", "volatility", "exercise because of the borrow cost"),
            "line: moves the wrong way",
            "edges, call, volatility, exercise because of the borrow cost, moves the wrong way",
        ),
        (
            ("edges", "put", "volatility", "lowest volatility"),
            "line: does not rise with the volatility",
            None,
        ),
        (("switches", "put", "date", "periods with exercise"), "jump", None),
        (("switches", "call", "rate", "number of points"), "wrong_way", None),
        (("edges", "put", "spot", "all dividends relative to the spot"), "both_ways", None),
        (("borders", "put", "", "one more dividend"), "both_ways", None),
    ],
)
def test_one_amount_above_its_limit_fails_unless_it_is_only_reported(
    result: tuple[str, str, str, str], part: str, title: str | None, results: Results
) -> None:
    amounts = results[result]
    for key in part.split(": "):
        amounts = amounts[key]
    amounts["above_limit"] += 1
    assert failed(results) == ([] if title is None else [title])


def test_there_must_be_enough_options(results: Results) -> None:
    switch = ("switches", "call", "spot", "number of points")
    count = results[switch]["jump"]["count"]
    title = "switches, call, spot, number of points"
    assert failed(results, {**FEW, "switches": count}) == []
    assert f"{title}, jump" in failed(results, {**FEW, "switches": count + 1})
    # Nothing is known about a rule without a single point, although nothing is above its limit.
    rule = ("lines", "put", "spot", "below its floor")
    results[rule]["amounts"] |= {"count": 0, "above_limit": 0}
    assert failed(results) == ["lines, put, spot, below its floor"]
    # Or about a rule that had a point on a few lines only.
    results[rule]["amounts"]["count"] = 1000
    assert results[rule]["lines"] == FEW["rows"]
    results[rule]["lines"] = FEW["rows"] // 2
    assert failed(results) == []
    results[rule]["lines"] -= 1
    assert failed(results) == ["lines, put, spot, below its floor"]
    # The other inputs only have a report.
    results[rule]["lines"] += 1
    results["switches", "put", "rate", "exercised today"]["jump"]["count"] = 0
    assert failed(results) == []


def test_the_results_have_to_be_complete(results: Results) -> None:
    lost = results.pop(("edges", "put", "volatility", "lowest volatility"))
    with pytest.raises(ValueError, match="lowest volatility"):
        shape.judge(results, FEW, ROUGH)
    results["edges", "put", "volatility", "lowest volatility"] = lost
    results["edges", "put", "volatility", "a new edge"] = lost
    with pytest.raises(ValueError, match="a new edge"):
        shape.judge(results, FEW, ROUGH)
    # A result that appears twice could hide the first one.
    with pytest.raises(ValueError, match="two results for"):
        shape.read([json.dumps(lost), json.dumps(lost)])


def test_the_settings_are_those_of_the_plan() -> None:
    plan = (models.ROOT / "docs/tasks/active/task-10c-cash-dividends.md").read_text()
    settings = EVALUATION["shape"]
    assert f"{settings['switches']:,} random contracts are placed on it" in " ".join(plan.split())
    assert (
        f"| Material shape violation | More than {settings['limit']:.0e}".replace("e-0", "e-")
        in plan
    )
    assert settings["edges"] == settings["switches"]
    assert (settings["volatility_step"], settings["step"]) == (0.0025, 0.0005)
