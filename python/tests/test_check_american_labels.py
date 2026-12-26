"""The label checks of task 10B: the verdict on numbers that are made up here."""

import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    path = SCRIPTS / "check_american_labels.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judge(checks, tree: float = 9e-8, labels: float = 4e-5, grids: float = 2e-5) -> list[bool]:
    def line(compared: str, price: float = 0.0, vega: float = 0.0) -> dict:
        return {
            "compared": f"{compared} at the boundary",
            "price_error": {"rmse": price},
            "vega_error": {"rmse": vega},
        }

    trees = {name: [line("tree 262144 with reference", tree)] for name in checks.LISTS}
    lines = [
        line("labels with grid 12800", vega=1.0),  # the coarser grid proves nothing by itself
        line("labels with grid 25600", vega=labels),
        line("grid 25600 with the one before", vega=grids),
    ]
    return [check["passed"] for check in checks.judge(trees, lines).values()]


def test_errors_below_every_limit_pass(checks) -> None:
    assert judge(checks) == [True] * 6


@pytest.mark.parametrize(
    ("errors", "failed"),
    [
        ({"tree": 1.1e-7}, 4),
        ({"labels": 5.1e-5}, 1),
        ({"grids": 2.6e-5}, 1),
        ({"labels": float("nan")}, 1),
    ],
)
def test_an_error_above_its_limit_fails(checks, errors, failed) -> None:
    assert judge(checks, **errors).count(False) == failed
