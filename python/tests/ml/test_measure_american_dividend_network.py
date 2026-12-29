"""Tests of the script that measures the networks for cash dividends (task 10C)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import american_dividend_models as models
import numpy as np
import pytest
from differentiable_pricing.ml import american_dividend_greeks as greeks
from differentiable_pricing.ml.american_dividend_file import read_test_vectors
from differentiable_pricing.ml.american_network_record import add_entry

import american_dividend_config as settings  # isort: skip  # its folder comes from the models
import measure_american_dividend_network as measure  # isort: skip

CONFIG = settings.load_networks()


# --- Greeks from shifted inputs -------------------------------------------------------------------


def values_of(function: Any, widths: np.ndarray) -> np.ndarray:
    """A function of the shift, at all places that `slopes` needs."""
    shifts = np.array([-1.0, 1.0])[:, None, None] * np.outer(greeks.WINDOWS, greeks.STEPS)
    return function(widths[:, None, None, None] * shifts)


def test_the_slope_of_a_smooth_function() -> None:
    widths = np.array([0.02, 0.2])
    found, errors = greeks.slopes(values_of(lambda x: np.exp(2.0 * x), widths), widths)
    np.testing.assert_allclose(found, 2.0, atol=1e-6)
    assert (errors < 1e-6).all()


def test_the_standard_error_covers_rounding() -> None:
    source = np.random.default_rng(5)
    widths = np.full(2000, 0.1)

    def rounded(x: np.ndarray) -> np.ndarray:
        return np.sin(x) + 1e-6 * source.normal(size=x.shape)

    found, errors = greeks.slopes(values_of(rounded, widths), widths)
    scores = (found - 1.0) / errors
    assert np.sqrt(np.mean(scores**2)) == pytest.approx(1.0, abs=0.2)
    # Two prices at the same distance would have an error of 1.4e-6 / 0.2.
    assert np.sqrt(np.mean((found - 1.0) ** 2)) < 2e-5


def test_a_kink_only_spoils_the_wide_windows() -> None:
    widths = np.array([1.0, 1.0])
    kinks = np.array([0.1, 0.01])[:, None, None, None]
    found, errors = greeks.slopes(
        values_of(lambda x: x + 3.0 * np.maximum(0.0, x - kinks), widths), widths
    )
    assert found[0] == pytest.approx(1.0, abs=1e-9)
    assert errors[0] < 1e-9
    assert errors[1] > 1e-3  # no window is narrow enough


def test_shifts_give_the_greeks_of_european_puts() -> None:
    problems, spots = models.random_problems(300, seed=41)
    exact = greeks.as_judged(models.pricer().europeans(problems, spots), spots)[:, 1:]
    found, errors = greeks.from_shifts(models.pricer().europeans, problems, spots)
    limits = CONFIG["limits"]["all"]
    for index, name in enumerate(greeks.GREEKS):
        tenth = 0.1 * limits[f"{name}_rmse"]
        clear = errors[:, index] < 0.3 * tenth
        assert clear.mean() > 0.98
        difference = (exact - found)[clear, index]
        assert np.sqrt(np.mean(difference**2)) < 0.3 * tenth, name
        assert np.abs(exact[:, index]).max() > 30.0 * tenth  # there is something to compare


# --- Gate 3 ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def programs(tmp_path_factory: pytest.TempPathFactory) -> measure.Programs:
    return measure.Programs(tmp_path_factory.mktemp("programs"))


SMALL = {**CONFIG, "greeks": {**CONFIG["greeks"], "seed": 6, "puts": 120, "most_left_out": 0.05}}


def test_a_model_file_passes(programs: measure.Programs) -> None:
    report = measure.measure_model_file(SMALL, programs, models.FOLDER / "dividends_plain")
    assert report["passed"]
    assert report["changed_files_refused"] == dict.fromkeys(
        ("manifest.txt", "weights.bin", "test_vectors.csv"), True
    )
    checks = report["checks"]
    assert set(checks["test_vectors"]) == {"price", *greeks.GREEKS}
    assert set(checks["greeks"]) == set(greeks.GREEKS)
    assert report["greeks"]["all"]["puts"] == 120
    assert report["greeks"]["own_error_corrected"]["puts"] == 0  # only the other design does that
    assert report["greeks"]["all"]["theta"]["compared"] > 114


def test_puts_near_the_boundary_are_counted_on_their_own(programs: measure.Programs) -> None:
    found = measure.compare_greeks(SMALL, programs, models.FOLDER / "dividends_48")["groups"]
    assert found["own_error_corrected"]["puts"] > 0
    assert found["own_error_corrected"]["puts"] + found["others"]["puts"] == 120


def test_a_wrong_greek_or_a_wrong_result_fails(
    programs: measure.Programs, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, model = measure.price, models.FOLDER / "dividends_plain"

    def wrong(*arguments: Any) -> np.ndarray:
        results = real(*arguments).copy()
        results[:, 3] += 3e-5 * arguments[-1]  # vega, by a bit more than a tenth of its limit
        return results

    monkeypatch.setattr(measure, "price", wrong)
    found = measure.compare_greeks(SMALL, programs, model)
    assert [name for name, check in found["rmse"].items() if not check["passed"]] == ["vega"]
    differences = measure.largest_differences(programs, model)
    assert differences["vega"] == pytest.approx(3e-5, rel=0.02)
    assert differences["rho"] < 1e-7
    monkeypatch.setattr(measure, "price", lambda *arguments: np.nan * real(*arguments))
    found = measure.compare_greeks(SMALL, programs, model)
    for checks in (found["rmse"], found["left_out"]):
        assert not any(check["passed"] for check in checks.values())


def test_the_reader_gives_back_the_test_vectors(tmp_path: Path) -> None:
    models.write_test_model(tmp_path, models.network.FORM, (32,), count=30)
    problems, spots = models.random_problems(30, seed=2)  # as in the model
    again, same_spots, results = read_test_vectors(tmp_path)
    np.testing.assert_array_equal(again, problems)
    np.testing.assert_array_equal(same_spots, spots)
    assert results.shape == (30, 6)
    assert (results[:, 0] > 0.0).all()


def test_only_the_model_of_a_finished_attempt_is_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / CONFIG["output"] / "attempt-01/model"
    folder.mkdir(parents=True)
    (folder / "manifest.txt").write_text("a model")
    record = tmp_path / CONFIG["record"]
    record.parent.mkdir()
    about = {"attempt": 1, "model_sha256": "of another model"}
    add_entry(record, "attempt_finished", about)
    monkeypatch.setattr(measure, "ROOT", tmp_path)
    monkeypatch.setattr("measure_american_network.ROOT", tmp_path)
    monkeypatch.setattr(measure, "require_clean_tree", lambda config: "a commit")
    with pytest.raises(SystemExit, match="no finished attempt"):
        measure.main(["model_file", "1"])
