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


def output(avx512: bool, rows: list[dict]) -> bytes:
    return "\n".join(map(json.dumps, [{"avx512": avx512}, *rows])).encode()


def test_a_run_has_to_be_complete(checks) -> None:
    two_spots = [row(number, spot=spot) for number in range(3) for spot in (0.9, 1.1)]
    near = row(1, near_boundary=True)
    assert checks.read(output(True, [*two_spots, near]), "native", 3) == [*two_spots, near]
    for incomplete in (two_spots[1:], [*two_spots[:-1], near], two_spots + two_spots[:1], []):
        with pytest.raises(ValueError, match="missing"):
            checks.read(output(True, incomplete), "native", 3)


def test_each_build_has_to_check_its_own_code(checks) -> None:
    two_spots = [row(0), row(0)]
    assert checks.read(output(False, two_spots), "portable", 1) == two_spots
    for build_name, avx512 in (("native", False), ("portable", True)):
        with pytest.raises(ValueError, match=build_name):
            checks.read(output(avx512, two_spots), build_name, 1)


def test_the_names_of_the_checks(checks) -> None:
    assert set(checks.judge(dict.fromkeys(checks.PROGRAMS, checks.errors(rows())))) == checks.CHECKS


def test_a_price_that_is_not_a_number_is_an_error(checks) -> None:
    broken = json.loads(json.dumps(row(0)).replace("0.1]", "NaN]"))
    with pytest.raises(ValueError, match="not finite"):
        checks.errors([broken, *rows()])
