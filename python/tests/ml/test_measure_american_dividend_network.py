"""Tests of the script that measures the networks for cash dividends (task 10C)."""

from __future__ import annotations

import math
import subprocess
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


def places(widths: np.ndarray) -> np.ndarray:
    """All shifts that `slopes` and `mismatches` need."""
    shifts = greeks.SIDES[:, None, None] * np.outer(greeks.WINDOWS, greeks.STEPS)
    return widths[:, None, None, None] * shifts


def everywhere(values: np.ndarray) -> np.ndarray:
    """The puts are held at every shift."""
    return np.ones(values.shape, dtype=bool)


def test_the_slope_of_a_smooth_function() -> None:
    widths = np.array([0.02, 0.2])
    values = np.exp(2.0 * places(widths))
    found, errors = greeks.slopes(values, everywhere(values), widths)
    np.testing.assert_allclose(found, 2.0, atol=1e-6)
    assert (errors < 1e-6).all()


def test_the_standard_error_covers_rounding() -> None:
    widths = np.full(2000, 0.1)
    shifts = places(widths)
    noise = 1e-6 * np.random.default_rng(5).normal(size=shifts.shape)
    found, errors = greeks.slopes(np.sin(shifts) + noise, everywhere(shifts), widths)
    scores = (found - 1.0) / errors
    assert np.sqrt(np.mean(scores**2)) == pytest.approx(1.0, abs=0.2)
    # Two prices at the same distance would have an error of 1.4e-6 / 0.2.
    assert np.sqrt(np.mean((found - 1.0) ** 2)) < 2e-5


def with_a_kink(at: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Functions with a slope of 1 below a kink and 4 above it, with their slopes and widths."""
    widths = np.ones(len(at))
    shifts, kinks = places(widths), np.array(at)[:, None, None, None]
    return shifts + 3.0 * np.maximum(0.0, shifts - kinks), 1.0 + 3.0 * (shifts > kinks), widths


def test_a_kink_only_spoils_the_wide_windows() -> None:
    values, _, widths = with_a_kink([0.1, 0.01, 0.0])
    found, errors = greeks.slopes(values, everywhere(values), widths)
    assert found[0] == pytest.approx(1.0, abs=1e-9)
    assert errors[0] < 1e-9
    # No window is narrow enough for the second one. The third one has its kink at the put itself.
    assert (errors[1:] > 1e-3).all()


def test_a_slope_only_counts_where_the_put_is_held_on_both_sides() -> None:
    values, _, widths = with_a_kink([5.0, 5.0])
    held = everywhere(values)
    held[0, 0, :2, 3] = held[1, 0, :, -1] = False
    values[~held] = 7.0
    found, errors = greeks.slopes(values, held, widths)
    assert found[0] == pytest.approx(1.0, abs=1e-9)
    assert errors[0] < 1e-9
    assert np.isinf(errors[1])


def test_the_average_over_a_window_is_right_across_a_kink() -> None:
    values, slopes, widths = with_a_kink([0.1, 0.01, -0.01])
    held = everywhere(values)
    assert (greeks.mismatches(values, slopes, held, widths) < 0.15).all()
    wrong = greeks.mismatches(values, slopes + 0.5, held, widths)
    np.testing.assert_allclose(wrong, 0.5, atol=0.15)
    np.testing.assert_allclose(
        greeks.mismatches(np.sin(values), np.cos(values), held, widths)[0], 0.0, atol=1e-6
    )


def test_an_exercised_put_says_nothing_about_the_greeks_of_others() -> None:
    values, slopes, widths = with_a_kink([5.0])
    held = everywhere(values)
    held[:, 0, :, -1] = False  # the lowest place in each window
    values[~held] = 7.0
    found = greeks.mismatches(values, slopes + 0.5, held, widths)
    np.testing.assert_allclose(found, 0.5, atol=1e-9)
    held[:, 1, :, -1] = False
    assert np.isnan(greeks.mismatches(values, slopes, held, widths)).all()


def quotes_with_gamma(spots: np.ndarray, boundary: float) -> np.ndarray:
    """Puts with a gamma of 3 that are worth a little more than exercising them, if held."""
    held = spots > boundary
    quotes = np.zeros((len(spots), 6))
    quotes[:, 0] = 1.0 - spots + np.where(held, 1e-7 + 1.5 * (spots - 0.8) ** 2, 0.0)
    quotes[:, 2] = np.where(held, 3.0, 0.0)
    return quotes


def test_gamma_only_counts_where_both_agree_on_exercise() -> None:
    spots = np.linspace(0.6, 1.0, 4001)
    labels = quotes_with_gamma(spots, 0.8)
    quotes = quotes_with_gamma(spots, 0.80025)  # exercises two more puts, which are worth more
    quotes[:, 2] *= 1.001

    found = greeks.gamma_errors(labels, quotes, spots)
    assert found.disagree == 2 / 4001
    assert found.rmse == pytest.approx(
        0.01 * 0.003 * np.sqrt(np.mean(spots[spots > 0.8] ** 2) / 2), 0.01
    )
    assert found.rmse_with_all == pytest.approx(0.01 * 0.8 * 3.0 * np.sqrt(2 / 4001), 0.01)
    assert found.largest_price_error == pytest.approx((1e-7 + 1.5 * 0.0002**2) / 0.8, 0.01)

    # Two methods that always agree. No price is left out then.
    assert greeks.gamma_errors(labels, labels, spots) == greeks.GammaErrors(0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("wrong", [-0.002, 0.002])
def test_a_wrong_boundary_cannot_hide_behind_that_rule(wrong: float) -> None:
    spots = np.linspace(0.6, 1.0, 4001)
    found = greeks.gamma_errors(
        quotes_with_gamma(spots, 0.8), quotes_with_gamma(spots, 0.8 + wrong), spots
    )
    assert found.rmse == 0.0
    assert found.disagree > CONFIG["limits"]["exercise"]["most_disagree"]


def test_shifts_give_the_greeks_of_european_puts() -> None:
    problems, spots = models.random_problems(300, seed=41)
    exact = greeks.as_judged(models.pricer().europeans(problems, spots), spots)[:, 1:]
    shifted = greeks.from_shifts(models.pricer().europeans, problems, spots)
    limits = CONFIG["limits"]["all"]
    for index, name in enumerate(greeks.GREEKS):
        tenth = 0.1 * limits[f"{name}_rmse"]
        # A European put may be worth less than exercise, and then the checks leave it out.
        held = np.isfinite(shifted.errors[:, index])
        assert held.mean() > 0.8
        clear = shifted.errors[:, index] < 0.3 * tenth
        assert clear[held].mean() > 0.98
        difference = (exact - shifted.slopes)[clear, index]
        assert np.sqrt(np.mean(difference**2)) < 0.3 * tenth, name
        found = shifted.mismatches[shifted.compared[:, index], index]
        assert len(found) > 200
        assert np.sqrt(np.mean(found**2)) < tenth, name
        assert np.abs(exact[:, index]).max() > 30.0 * tenth  # there is something to compare


# --- Gate 3 ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def programs(tmp_path_factory: pytest.TempPathFactory) -> measure.Programs:
    return measure.Programs(tmp_path_factory.mktemp("programs"))


def test_the_trained_test_model_is_nearly_right(programs: measure.Programs) -> None:
    """Some tests in C++ need such a network. Its weights depend a little on the processor."""
    new = models.labelled_by_the_solver(300, seed=8)
    problems, spots = np.repeat(new.problems, new.spots.shape[1], axis=0), new.spots.ravel()
    found = measure.price(programs, models.FOLDER / "dividends_trained", problems, spots)
    errors = (found[:, 0] - new.price.ravel()) / spots
    assert np.sqrt(np.mean(errors**2)) < 2e-5


FEW = {"seed": 6, "puts": 120, "puts_near_boundary": 50, "most_by_average": 0.05}
SMALL = {**CONFIG, "greeks": {**CONFIG["greeks"], **FEW}}


@pytest.mark.parametrize(
    ("model", "puts"),
    [
        ("dividends_48", {"anywhere": 120, "near_boundary": 50}),
        ("dividends_plain", {"anywhere": 120}),
    ],
)
def test_a_model_file_passes(model: str, puts: dict[str, int], programs: measure.Programs) -> None:
    report = measure.measure_model_file(SMALL, programs, models.FOLDER / model)
    assert report["passed"]
    assert report["changed_files_refused"] == dict.fromkeys(
        ("manifest.txt", "weights.bin", "test_vectors.csv"), True
    )
    checks = report["checks"]
    assert set(checks["test_vectors"]) == {"price", *greeks.GREEKS}
    assert {name: group["puts"] for name, group in report["greeks"].items()} == puts
    for name, count in puts.items():
        for kind in ("rmse", "by_average", "not_compared"):
            assert set(checks[f"{name}, {kind}"]) == set(greeks.GREEKS)
        assert set(checks[f"{name}, left_out"]) == {"share"}
        listed = [each["greek"] for each in report["greeks"][name]["puts_by_average"]]
        for greek, check in checks[f"{name}, by_average"].items():
            assert count * check["value"] == pytest.approx(listed.count(greek))


def test_the_puts_near_the_boundary(programs: measure.Programs) -> None:
    model = models.FOLDER / "dividends_48"
    groups, left_out = measure.random_puts(SMALL, programs, model)
    assert 0.0 < left_out < 0.02
    problems, spots = groups["near_boundary"]
    results = measure.price(programs, model, problems, spots)
    above = (np.log(spots) - results[:, -1]) / (problems[:, 2] * np.sqrt(problems[:, 3]))
    assert above.min() < 0.1
    assert above.max() > 0.4
    assert ((above > 0.0) & (above < measure.NEAR + 1e-9)).all()
    assert (results[:, 0] > 1.0 - spots).all()
    assert (spots > measure.lowest_spots(SMALL["ranges"]["promised"], problems)).all()


def test_the_lowest_spots_are_those_of_the_dataset(programs: measure.Programs) -> None:
    limits = CONFIG["ranges"]["promised"]
    asked = settings.request(
        limits,
        CONFIG["problems_settings"]["strata"],
        [
            *(("seed", 3), ("partition", 0), ("first_row", 0), ("rows", 200), ("corners", 0)),
            *(("spots", 200), ("everything", 0), ("call_grid", 50)),
        ],
    )
    command = [str(programs.path("dp_generate_dividends"))]
    output = subprocess.run(command, input=asked, stdout=subprocess.PIPE, check=True).stdout
    rows = np.frombuffer(output, measure.fields(measure.columns("train", spots=200)))
    lowest = measure.lowest_spots(limits, measure.problems_of(rows))
    # The logs of the spots are spread evenly over the range, so the lowest of 200 is close to it.
    gaps = np.log(rows["spot"].min(1) / lowest)
    assert (gaps >= 0.0).all()
    assert np.median(gaps / np.log(rows["spot"].max(1) / lowest)) < 0.01
    # Each of the three rules sets the end for some of them.
    paid = lowest > np.maximum(limits["spot"][0], np.exp(-5.0 * deviations_of(rows)) + 1e-12)
    assert 0 < paid.sum() < 200
    assert 0 < (lowest == limits["spot"][0]).sum() < 200


def test_shifted_inputs_keep_large_dividends_large() -> None:
    rate, apart = 0.04, 0.25
    interest = math.expm1(rate * apart)
    # The size of each dividend, compared with the interest since the ex-date before.
    cases = {
        (): True,
        (1.05,): True,  # a single dividend may have any size
        (0.5, 0.5): True,
        (1.05, 0.5): True,
        (1.5, 1.5): True,
        (1.5, 1.15): True,
        (1.5, 1.05): False,  # 8% more interest
        (1.15, 1.5): False,  # 20% more time until the first ex-date
    }
    problems = np.zeros((len(cases), measure.PROBLEM))
    for problem, sizes in zip(problems, cases, strict=True):
        count = len(sizes)
        problem[:5] = rate, 0.0, 0.3, apart * (count + 1), count
        problem[5 : 5 + count] = apart * np.arange(1, count + 1)
        problem[5 + measure.PERIODS :][:count] = np.multiply(sizes, interest)
    found = measure.stay_in_range(CONFIG["ranges"]["promised"], problems)
    assert found.tolist() == list(cases.values())


def deviations_of(rows: np.ndarray) -> np.ndarray:
    return rows["volatility"] * np.sqrt(rows["maturity"])


def failed(groups: dict[str, Any]) -> set[tuple[str, str]]:
    """The groups and Greeks that do not agree with shifted inputs."""
    checks = ((name, *each) for name, group in groups.items() for each in group["rmse"].items())
    return {(name, greek) for name, greek, check in checks if not check["passed"]}


def test_a_wrong_greek_or_a_wrong_result_fails(
    programs: measure.Programs, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, model = measure.price, models.FOLDER / "dividends_plain"

    def wrong(*arguments: Any) -> np.ndarray:
        results = real(*arguments).copy()
        results[:, 3] += 3e-5 * arguments[-1]  # vega, by a bit more than a tenth of its limit
        return results

    monkeypatch.setattr(measure, "price", wrong)
    assert failed(measure.compare_greeks(SMALL, programs, model)) == {("anywhere", "vega")}
    differences = measure.largest_differences(programs, model)
    assert differences["vega"] == pytest.approx(3e-5, rel=0.02)
    assert differences["rho"] < 1e-7


def test_an_error_next_to_the_boundary_fails(
    programs: measure.Programs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Few of the puts anywhere have it, so their RMSE may hide it."""
    real, model = measure.price, models.FOLDER / "dividends_48"
    assert failed(measure.compare_greeks(SMALL, programs, model)) == set()

    def wrong(*arguments: Any) -> np.ndarray:
        problems, spots = arguments[-2:]
        results = real(*arguments).copy()
        above = (np.log(spots) - results[:, -1]) / (problems[:, 2] * np.sqrt(problems[:, 3]))
        close = (above > 0.0) & (above < 0.1)
        results[close, 4] += 365.0 * 1e-6 * spots[close]  # theta, by its limit
        return results

    monkeypatch.setattr(measure, "price", wrong)
    assert ("near_boundary", "theta") in failed(measure.compare_greeks(SMALL, programs, model))


@pytest.mark.parametrize("first", [0, 1])
def test_a_result_without_a_number_fails(
    first: int, programs: measure.Programs, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, model = measure.price, models.FOLDER / "dividends_plain"

    def missing(*arguments: Any) -> np.ndarray:
        results = real(*arguments).copy()
        results[:, first:] = np.nan
        return results

    monkeypatch.setattr(measure, "price", missing)
    if first == 0:
        with pytest.raises(RuntimeError, match="have no price"):
            measure.compare_greeks(SMALL, programs, model)
    else:
        every = {("anywhere", name) for name in greeks.GREEKS}
        assert failed(measure.compare_greeks(SMALL, programs, model)) == every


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
