"""Gate 2 of task 10C: the verdict on made-up prices."""

import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("check_american_dividend_formula")


def row(number: int, error: float = 0.0, spot: float = 1.0, **others) -> dict:
    """A put that is worth 0.1. The error is a share of the spot."""
    return {
        "row": number,
        "stratum": 0,
        "spot": [spot],
        "near_boundary": False,
        "reference_and_formula": [0.1, 0.1 + error * spot],
        **others,
    }


def rows() -> list[dict]:
    """Exact prices: random ones, a corner, one near the boundary, and an exercised put."""
    return [
        *(row(number) for number in range(4)),
        row(4, stratum="corner"),
        row(5, near_boundary=True),
        row(6, reference_and_formula=[0.5]),
    ]


def failed(checks, found: list[dict]) -> list[str]:
    verdict = checks.judge({"native": checks.errors(rows()), "portable": checks.errors(found)})
    assert len(verdict) == 4
    return [name for name, check in verdict.items() if not check["passed"]]


def test_exact_prices_pass(checks) -> None:
    assert failed(checks, rows()) == []


def test_the_limits_are_those_of_the_specification(checks) -> None:
    assert checks.LIMITS == {"all": 1e-6, "near the boundary": 2e-6}
    specification = ROOT / "docs/tasks/active/task-10c-cash-dividends.md"
    text = " ".join(specification.read_text(encoding="utf-8").split())
    assert "the price has an RMSE of at most 1e-6, and 2e-6 near the boundary" in text


@pytest.mark.parametrize("spot", [0.5, 2.0])
def test_errors_count_as_a_share_of_the_spot(checks, spot) -> None:
    # One error among the five prices that count: its share of the RMSE is 1 / sqrt(5).
    small, large = 2.2e-6, 2.3e-6
    for error, expected in ((small, []), (large, ["portable, all"])):
        changed = rows()
        changed[2] = row(2, error, spot)
        assert failed(checks, changed) == expected


def test_prices_near_the_boundary_have_their_own_limit(checks) -> None:
    changed = rows()
    changed[5] = row(5, 1.9e-6, near_boundary=True)
    assert failed(checks, changed) == []
    changed[5] = row(5, 2.1e-6, near_boundary=True)
    assert failed(checks, changed) == ["portable, near the boundary"]


def test_the_report_names_the_worst_problem(checks) -> None:
    changed = rows()
    changed[4] = row(4, -3e-6, stratum="corner")
    found = checks.errors(changed)
    assert (found["all"]["count"], found["corners"]["count"]) == (5, 1)
    assert found["all"]["row_of_largest"] == found["corners"]["row_of_largest"] == 4
    assert found["corners"]["largest"] == pytest.approx(3e-6)


def test_a_price_that_is_not_a_number_is_an_error(checks) -> None:
    broken = json.loads(json.dumps(row(0)).replace("0.1]", "NaN]"))
    with pytest.raises(ValueError, match="not finite"):
        checks.errors([broken, *rows()])
