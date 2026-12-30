"""Gate 1 of task 10C: the request for the C++ program, and the verdict on made-up numbers."""

import copy
import importlib
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK = {"put_grids": [6400], "call_grids": [1600, 3200]}


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("check_american_dividend_labels")


@pytest.fixture
def config(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("american_dividend_config")


def fields(struct: str) -> list[str]:
    """The members of a struct of the C++ program, in their order."""
    header = (ROOT / "cpp/fast/apps/dividend_sampling.hpp").read_text(encoding="utf-8")
    body = header.split(f"struct {struct} {{")[1].split("};")[0]
    return re.findall(r"^\s+(?:Range|double|bool|std::\S+) (\w+);", body, re.MULTILINE)


def test_the_request_names_everything_in_the_order_of_the_program(config) -> None:
    assert fields("DividendRange") == list(config.RANGE)
    names = ["of_interest" if name == "size" else name for name in config.STRATUM]
    assert fields("DividendStratum") == names


def test_the_request_of_the_real_configuration(config) -> None:
    loaded = config.load()
    settings = [("seed", 5), ("grids", 2, 100, 200)]
    lines = config.request(loaded["range"]["promised"], loaded["strata"], settings)
    seed, grids, limits, *strata = lines.decode().splitlines()
    assert (seed, grids) == ("seed 5", "grids 2 100 200")
    assert limits.startswith("range 0.05 1.0 0.0027397260273972603 3.0 1.0 0.005 0.08 0.0 0.5 12 ")
    assert len(limits.split()) == 1 + 19
    assert limits.endswith(" 0.5 2.0 0")  # gate 1 compares dividends with the whole interest
    assert len(strata) == 5
    weights = [float(line.split()[1]) for line in strata]
    assert sum(weights) == pytest.approx(1.0)
    # The shares that the plan promises: half from the whole range, and so on.
    assert [weights[0] + weights[1], *weights[2:]] == pytest.approx([0.5, 0.2, 0.2, 0.1])


def test_an_unknown_setting_is_refused(config) -> None:
    changed = copy.deepcopy(config.load())
    changed["strata"][0]["volatilty"] = [0.1, 0.2]
    with pytest.raises(ValueError, match="volatilty"):
        config.request(changed["range"]["promised"], changed["strata"], [])


def test_the_configuration_matches_the_specification() -> None:
    """The promised range and the limits are fixed before any training (DEC-063)."""
    content = (ROOT / "configs/american_dividend_v1.toml").read_text(encoding="utf-8")
    config = tomllib.loads(content)
    promised = config["range"]["promised"]
    assert promised["volatility"] == [0.05, 1.0]
    assert promised["maturity"] == [1 / 365, 3.0]
    assert (promised["deviation"], promised["dividends"]) == (1.0, 12)
    assert promised["rate"] == [0.005, 0.08]
    assert promised["borrow_cost"] == [0.0, 0.5]
    assert promised["dividend"] == [0.0005, 0.03]
    assert (promised["all_dividends"], promised["zero_spot"]) == (0.1, 3.0)
    assert (promised["small"], promised["large"]) == (0.7, 1.0)
    assert promised["spot"] == [0.5, 2.0]
    trained = config["range"]["trained"]
    for name in ("volatility", "maturity", "rate", "borrow_cost", "dividend", "spot"):
        assert trained[name][0] <= promised[name][0]
        assert trained[name][1] >= promised[name][1]
    for name in ("deviation", "dividends", "all_dividends", "small"):
        assert trained[name] > promised[name]
    assert config["label_check"]["rows"] == 2000
    assert config["label_check"]["corners"] == 4
    assert config["label_limits"] == {
        "reference_price": 3e-8,
        "pde_price": 1e-7,
        "pde_price_largest": 1e-6,
        "delta": 1e-5,
        "gamma": 3e-5,
        "vega": 2e-5,
        "theta": 1e-7,
        "rho": 1e-6,
    }


def row(spot: float) -> dict:
    """A problem on which all methods agree."""
    greeks = [0.1, -0.5, 2.0, 0.3, -0.04, -0.6]
    changes = [0.1, -0.5, 0.02 * spot, 0.3, -0.04, -0.6]
    return {
        "row": 0,
        "stratum": 0,
        "spot": [spot],
        "labels": greeks,
        "reference": list(greeks),
        "label_changes": list(changes),
        "put_prices": [0.1, 0.1],
        "call_prices": [0.2, 0.2],
        "put_mixed_steps": [0, 0],
        "call_mixed_steps": [0, 0],
        "put_changes_6400": list(changes),
        "call_changes_1600": list(changes),
        "call_changes_3200": list(changes),
    }


def failed(checks, rows: list[dict]) -> list[str]:
    limits = tomllib.loads((ROOT / "configs/american_dividend_v1.toml").read_text())["label_limits"]
    verdict = checks.judge(checks.compare(rows, CHECK), limits)
    assert len(verdict) == 1 + 3 * 2 + 5 * 2
    return [name for name, check in verdict.items() if not check["passed"]]


def test_methods_that_agree_pass(checks) -> None:
    assert failed(checks, [row(0.8), row(1.25)]) == []


@pytest.mark.parametrize(
    ("method", "index", "size", "expected"),
    [
        ("reference", 0, 4e-8, ["labels with reference, price"]),
        ("put_prices", 1, 1.2e-7, ["labels with PDE, price", "PDE with the grid before, price"]),
        ("put_prices", 0, 1.2e-7, ["puts: PDE with the grid before, price"]),
        ("call_prices", 1, 1.2e-7, ["calls: PDE with the grid before, price"]),
        ("put_changes_6400", 1, 1.1e-5, ["puts: changes of labels with PDE, delta"]),
        ("put_changes_6400", 2, 3.3e-5, ["puts: changes of labels with PDE, gamma"]),
        ("label_changes", 3, 2.2e-5, ["puts: changes of labels with PDE, vega"]),
        ("label_changes", 4, 365 * 1.1e-7, ["puts: changes of labels with PDE, theta"]),
        ("label_changes", 5, 100 * 1.1e-6, ["puts: changes of labels with PDE, rho"]),
        ("call_changes_1600", 5, 100 * 1.1e-6, ["calls: changes of PDE with the grid before, rho"]),
    ],
)
def test_an_error_above_its_limit_fails(checks, method, index, size, expected) -> None:
    rows = [row(1.0), row(1.0)]
    for sample in rows:
        sample[method][index] += size
    found = failed(checks, rows)
    assert len(found) == len(expected)
    assert all(name.endswith(end) for name, end in zip(found, expected, strict=True))


def test_one_large_error_among_many_fails(checks) -> None:
    rows = [row(1.0) for _ in range(1000)]
    rows[7]["put_prices"][1] += 1.1e-6
    assert failed(checks, rows) == [
        "puts: labels with PDE, largest",
        "puts: PDE with the grid before, largest",
    ]


def test_a_missing_number_is_an_error(checks) -> None:
    broken = row(1.0)
    broken["label_changes"][5] = float("nan")
    with pytest.raises(ValueError, match="not finite"):
        failed(checks, [broken])
