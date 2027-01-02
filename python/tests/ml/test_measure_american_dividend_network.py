"""Tests of the script that measures the networks for cash dividends (task 10C)."""

from __future__ import annotations

import copy
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import american_dividend_models as models
import numpy as np
import pytest
from differentiable_pricing.ml import american_dividend_greeks as greeks
from differentiable_pricing.ml.american_dividend_file import read_test_vectors
from differentiable_pricing.ml.american_network_record import add_entry, find_entries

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


# --- Gate 4 ---------------------------------------------------------------------------------------

# So few problems, and such coarse grids, that the tests take seconds.
REFERENCE = {
    **settings.load_evaluation()["reference"],
    **{"problems": 6, "finer_problems": 3, "put_grid": 400},
    **{"call_grid": 4 * models.CALL_GRID, "finer_call_grid": 8 * models.CALL_GRID},
}
# With so coarse a grid, the PDE is further from the reference than at gate 1.
COARSE = copy.deepcopy(CONFIG)
COARSE["problems_settings"]["label_limits"]["pde_price"] = 2e-6


@pytest.fixture(scope="module")
def rows() -> np.ndarray:
    return models.measured_rows(60, seed=12)


@pytest.fixture(scope="module")
def kept(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("kept")


def missed(report: dict[str, Any]) -> set[tuple[str, str]]:
    assert report["passed"] == all(
        check["passed"] for checks in report["checks"].values() for check in checks.values()
    )
    return {
        (title, name)
        for title, checks in report["checks"].items()
        for name, check in checks.items()
        if not check["passed"]
    }


def test_the_errors_of_a_network_on_a_partition(
    programs: measure.Programs, rows: np.ndarray, kept: Path
) -> None:
    model = models.FOLDER / "dividends_trained"
    report = measure.measure_accuracy(COARSE, REFERENCE, programs, model, rows, kept)
    checks, tables = report["checks"], report["errors"]
    limits = CONFIG["limits"]
    assert set(checks) == {"puts", "near the boundary", "calls"}
    assert set(checks["puts"]) == {*limits["all"], "disagree_about_exercise"}
    assert set(checks["calls"]) == {*limits["all"], "in_another_range"}
    assert set(checks["near the boundary"]) == set(limits["near_boundary"])
    assert checks["puts"]["disagree_about_exercise"]["limit"] == limits["exercise"]["most_disagree"]

    # A few seconds of training are not enough for puts. Calls do not need the network.
    found = missed(report)
    assert ("puts", "price_rmse") in found
    assert ("near the boundary", "price_rmse") in found
    assert not {name for title, name in found if title == "calls" and name.startswith("price")}

    # The same errors, computed once more.
    problems, spots = np.repeat(measure.problems_of(rows), 2, axis=0), rows["spot"].ravel()
    apart = measure.price(programs, model, problems, spots)[:, 0] - rows["price"].ravel()
    of_puts = tables["puts"]["all"]
    assert of_puts["options"] == 120
    assert of_puts["price"]["rmse"] == pytest.approx(np.sqrt(np.mean((apart / spots) ** 2)))
    assert of_puts["price"]["largest"] == pytest.approx(np.abs(apart / spots).max())
    outside = tables["calls outside the range"]["options"]
    assert 0 < outside < 30
    assert tables["calls"]["all"]["options"] == 60 - outside
    assert checks["calls"]["in_another_range"]["value"] == 0
    assert checks["calls"]["in_another_range"]["outside"] == outside
    assert tables["puts and calls"]["all"]["options"] == 180 - outside
    assert tables["near the boundary"]["all"]["options"] == int(
        np.isfinite(rows["near_boundary"]).all(1).sum()
    )


def test_network_labels_and_reference_are_compared(
    programs: measure.Programs, rows: np.ndarray, kept: Path
) -> None:
    model = models.FOLDER / "dividends_trained"
    report = measure.compare_with_reference(REFERENCE, programs, model, rows, kept, 2e-6)
    three = {f"{one} - reference" for one in ("network", "labels")} | {"network - labels"}
    finest = {"labels - finest", "reference - finest"}
    by_pde = {"network - PDE", "labels - PDE", "reference - PDE"}
    assert set(report["puts"]) == three | finest | by_pde
    assert set(report["near the boundary"]) == set(report["calls"]) == three | finest

    def rmse(title: str, pair: str, name: str = "price") -> float:
        return report[title][pair][name]["rmse"]

    # Next to the errors of this network, those of the labels are nothing.
    assert rmse("puts", "network - reference") == pytest.approx(
        rmse("puts", "network - labels"), rel=1e-3
    )
    for one in ("labels", "reference"):
        assert 1e-8 < rmse("puts", f"{one} - PDE") < 2e-6
    with pytest.raises(ValueError, match="the PDE does not confirm the reference"):
        measure.compare_with_reference(REFERENCE, programs, model, rows, kept, 1e-8)
    assert report["puts"]["network - labels"]["options"] == 12
    assert report["puts"]["labels - finest"]["options"] == 6
    assert report["puts"]["reference - PDE"]["options"] == 6
    # The PDE has no other Greeks, so nothing says that they are right.
    assert set(report["calls"]["labels - reference"]) == {"options", "disagree", "price", "delta"}


def test_the_control_only_has_puts(
    programs: measure.Programs, rows: np.ndarray, kept: Path
) -> None:
    model = models.FOLDER / "dividends_plain"
    report = measure.measure_accuracy(COARSE, REFERENCE, programs, model, rows, kept)
    assert set(report["checks"]) == set(report["errors"]) == {"puts", "near the boundary"}
    assert set(report["reference"]) == {"puts", "near the boundary"}
    assert ("puts", "price_rmse") in missed(report)


def test_only_a_pricer_with_small_errors_passes(
    programs: measure.Programs, rows: np.ndarray, kept: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = models.FOLDER / "dividends_48"
    error = np.zeros(3)  # of the first price of each group, relative to the spot
    left_out: list[int] = []  # calls of the promised range that the pricer does not cover

    def almost_the_labels(
        programs: measure.Programs, model: Path, options: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        quotes, share = options.labels.copy(), np.ones(len(options))
        if options.calls.all():
            # Their errors do not count, because they are outside the range.
            outside = measure.errors.borrow_cost_bound(options) > measure.errors.MOST_LEFT_OUT
            assert outside.any()
            share[outside] = 0.5
            quotes[outside] += 1.0
            share[left_out] = 0.999
        group = 2 if options.calls.all() else 0 if len(options) == 120 else 1
        quotes[0, 0] += error[group] * options.spots[0]
        return quotes, share

    monkeypatch.setattr(measure, "quotes_of", almost_the_labels)
    compared = {"compare_with_reference": lambda *arguments: {}}
    monkeypatch.setattr(measure, "compare_with_reference", compared["compare_with_reference"])

    def report() -> dict[str, Any]:
        return measure.measure_accuracy(CONFIG, REFERENCE, programs, model, rows, kept)

    assert missed(report()) == set()
    largest = {"price_rmse", "price_largest"}
    for group, title in enumerate(("puts", "near the boundary", "calls")):
        error[:] = 0.0
        error[group] = 1.5e-4
        found = missed(report())
        assert {each for each, _ in found} == {title}
        assert largest <= {name for _, name in found}
    # A pricer may not say on its own which calls count.
    error[:] = 0.0
    left_out.append(int(np.flatnonzero(rows["yield"] == 0.0)[0]))
    assert missed(report()) == {("calls", "in_another_range")}


def test_the_network_has_to_cover_its_range(
    programs: measure.Programs, rows: np.ndarray, kept: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = measure.quotes_of

    def not_all(*arguments: Any) -> tuple[np.ndarray, np.ndarray]:
        quotes, share = real(*arguments)
        return quotes, np.where(np.arange(len(share)) == 7, 0.999, share)

    monkeypatch.setattr(measure, "quotes_of", not_all)
    with pytest.raises(ValueError, match="does not cover all puts"):
        measure.measure_accuracy(
            CONFIG, REFERENCE, programs, models.FOLDER / "dividends_48", rows, kept
        )


def test_the_labels_come_out_again(
    programs: measure.Programs, rows: np.ndarray, kept: Path
) -> None:
    """Bit by bit, so the program that prices the reference uses the methods of the labels."""
    options = measure.errors.together(
        [measure.errors.puts_of(rows[:12]), measure.errors.calls_of(rows[:12])]
    )
    again = measure.priced_again(programs, options, "labels", models.CALL_GRID, kept)
    puts, calls = ~options.calls, options.calls
    np.testing.assert_array_equal(again[puts], options.labels[puts])
    np.testing.assert_array_equal(again[calls, :2], options.labels[calls, :2])
    assert np.isnan(again[calls, 2:]).all()
    by_pde = measure.priced_again(programs, options, "pde", 400, kept)
    assert np.abs(by_pde[:, 0] - options.labels[:, 0]).max() < 1e-4
    assert np.isnan(by_pde[:, 2:]).all()


def test_a_poor_reference_is_refused(
    programs: measure.Programs, rows: np.ndarray, kept: Path
) -> None:
    poor = {**REFERENCE, "call_grid": models.CALL_GRID}
    arguments = programs, models.FOLDER / "dividends_48", rows, kept, 2e-6
    with pytest.raises(ValueError, match="reference for calls is not accurate enough"):
        measure.compare_with_reference(poor, *arguments)
    # Where the labels are exact but for rounding, nothing has to be three times as good.
    measure.compare_with_reference({**poor, "exact_enough": 1e-3}, *arguments)


def test_slow_programs_never_repeat_a_run(
    programs: measure.Programs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = []
    real = subprocess.run

    def count(command: Any, **options: Any) -> Any:
        runs.append(command)
        return real(command, **options)

    monkeypatch.setattr(subprocess, "run", count)
    options = measure.errors.puts_of(models.measured_rows(60, seed=12)[:1])
    given = options.rows().astype("<f8").tobytes()
    command = ("dp_reprice_dividends", "labels", 200)
    first = measure.output_of(programs, command, given, tmp_path)
    assert len(first) == 2 * 6 * 8
    assert measure.output_of(programs, command, given, tmp_path) == first
    assert len(runs) == 1
    for other in (
        {"command": ("dp_reprice_dividends", "labels", 100)},
        {"command": ("dp_reprice_dividends", "reference", 200)},
        {"given": given[: len(given) // 2]},
        {"about": "another model"},
    ):
        changed = {"command": command, "given": given, "about": ""} | other
        about = changed.pop("about")
        measure.output_of(programs, *changed.values(), tmp_path, about=about)
        measure.output_of(programs, *changed.values(), tmp_path, about=about)
    assert len(runs) == 5
    assert len(list(tmp_path.iterdir())) == 5


def test_a_program_that_stops_leaves_nothing_behind(
    programs: measure.Programs, tmp_path: Path
) -> None:
    command = ("dp_reprice_dividends", "labels", 200)
    with pytest.raises(RuntimeError, match="dp_reprice_dividends stopped"):
        measure.output_of(programs, command, b"12345678", tmp_path)
    assert list(tmp_path.iterdir()) == []
    # An expected refusal is a result like any other.
    for _ in range(2):
        assert measure.output_of(programs, command, b"1", tmp_path, nothing_if="") == b""
    assert len(list(tmp_path.iterdir())) == 1


# --- Gate 6, and outside the trained range --------------------------------------------------------


def test_the_control_has_no_shape_test(programs: measure.Programs, kept: Path) -> None:
    shape = settings.load_evaluation()["shape"]
    with pytest.raises(ValueError, match="only has puts"):
        measure.measure_shape(CONFIG, shape, programs, models.FOLDER / "dividends_plain", kept)


@pytest.mark.parametrize("model", ["dividends_trained", "dividends_plain"])
def test_the_errors_outside_the_trained_range(
    model: str,
    programs: measure.Programs,
    kept: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    edges = ("highest rate", "longest time to expiry")
    monkeypatch.setattr(
        measure.outside, "EDGES", {name: measure.outside.EDGES[name] for name in edges}
    )
    few = {**settings.load_evaluation()["outside"], "problems": 10, "distances": [0.0, 1.0]}
    report = measure.measure_outside(CONFIG, few, programs, models.FOLDER / model, kept)
    for edge, results in report.items():
        for result in results:
            assert (result["puts"], result["without_a_price"]) == (80, 0), edge
            assert 1e-8 < result["price"]["rmse"] < 0.1, edge
    *_, rate, maturity = capsys.readouterr().out.splitlines()
    assert rate.split()[:2] == ["highest", "rate"]
    assert float(rate.split()[-2]) == pytest.approx(
        1e6 * report["highest rate"][0]["price"]["rmse"], abs=0.06
    )
    assert maturity.startswith("longest time to expiry")


# --- The command line -----------------------------------------------------------------------------

Folder = tuple[Path, Path]  # of the repository, and the record in it


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Folder:
    """A folder with a model and an empty record, in place of the repository."""
    model = tmp_path / CONFIG["output"] / "attempt-01/model"
    model.mkdir(parents=True)
    (model / "manifest.txt").write_text("a model")
    record = tmp_path / CONFIG["record"]
    record.parent.mkdir()
    monkeypatch.setattr(measure, "ROOT", tmp_path)
    monkeypatch.setattr("measure_american_network.ROOT", tmp_path)
    monkeypatch.setattr("measure_american_network.changed_since", lambda commit: [])
    monkeypatch.setattr(measure, "require_clean_tree", lambda config: "a commit")
    monkeypatch.setattr(measure, "read_partition", lambda *arguments: arguments[-1])
    return tmp_path, record


def test_only_the_model_of_a_finished_attempt_is_measured(repository: Folder) -> None:
    _, record = repository
    about = {"attempt": 1, "model_sha256": "of another model"}
    add_entry(record, "attempt_finished", about)
    with pytest.raises(SystemExit, match="no finished attempt"):
        measure.main(["model_file", "1"])


class StandIn:
    """Takes the place of a slow measurement and keeps what it was called with."""

    def __init__(self) -> None:
        self.passes = True
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *arguments: Any) -> dict[str, Any]:
        self.calls.append(arguments)
        checks = {"something": {"passed": self.passes}}
        return {"passed": self.passes, "checks": checks, "errors": {"all": math.inf}}


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> StandIn:
    found = StandIn()
    for name in ("model_file", "accuracy", "shape", "outside"):
        monkeypatch.setattr(measure, f"measure_{name}", found)
    return found


def code_of(what: str) -> int | str | None:
    """With what the script ends."""
    try:
        measure.main([what, "1"])
    except SystemExit as stopped:
        return stopped.code
    return None


@pytest.mark.parametrize("what", ["accuracy", "shape", "outside"])
def test_the_settings_cannot_change_after_a_result(
    what: str, repository: Folder, stand_in: StandIn
) -> None:
    _, record = repository
    about = measure.about_network(CONFIG, 1)
    add_entry(record, "attempt_finished", about)
    assert code_of("model_file") == 0
    add_entry(record, "outside_the_range", {"evaluation_sha256": "of other settings"})
    message = "the record has a result with other settings for the evaluation"
    assert code_of(what) == message
    assert len(stand_in.calls) == 1
    assert code_of("model_file") == 0  # has nothing to do with these settings


@pytest.mark.parametrize("what", ["accuracy", "shape", "outside"])
def test_everything_else_needs_gate_3(what: str, repository: Folder, stand_in: StandIn) -> None:
    _, record = repository
    add_entry(record, "attempt_finished", measure.about_network(CONFIG, 1))
    assert code_of(what) == "gate 3 has not passed for this model"
    stand_in.passes = False
    assert code_of("model_file") == 1
    assert code_of(what) == "gate 3 has not passed for this model"
    assert len(stand_in.calls) == 1
    stand_in.passes = True
    assert code_of("model_file") == 0
    assert not code_of(what)
    assert len(stand_in.calls) == 3


@pytest.mark.parametrize(("what", "gate"), [("accuracy", 4), ("shape", 6), ("outside", None)])
def test_what_the_record_says(
    what: str,
    gate: int | None,
    repository: Folder,
    stand_in: StandIn,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, record = repository
    about, evaluation = measure.about_network(CONFIG, 1), settings.load_evaluation()
    add_entry(record, "attempt_finished", about)
    assert code_of("model_file") == 0
    assert code_of(what) == (None if gate is None else 0)

    output = root / CONFIG["output"]
    config, section, _, model, *rest = stand_in.calls[-1]
    assert config["sha256"] == CONFIG["sha256"]
    assert section == evaluation["reference" if what == "accuracy" else what]
    assert model == output / "attempt-01/model"
    assert rest == [*(["validation"] if what == "accuracy" else []), output / "kept"]

    written = json.loads((output / f"attempt-01/{what}.json").read_text())
    event = "outside_the_range" if gate is None else "gate"
    for entry in (written, find_entries(record, event)[-1]):
        assert entry["model_sha256"] == about["model_sha256"]
        assert entry["evaluation_sha256"] == evaluation["sha256"]
        assert entry["commit"] == "a commit"
        assert entry["config_sha256"] == CONFIG["sha256"]
        assert {"command", "cpu", "programs"} <= set(entry)
        assert entry.get("gate") == gate
    assert written["errors"] is not None
    if gate is not None:
        assert find_entries(record, "gate")[-1]["passed"]
        stand_in.passes = False
        assert code_of(what) == 1
        assert not find_entries(record, "gate")[-1]["passed"]

    def refuse(*arguments: Any) -> dict[str, Any]:
        raise ValueError("this says nothing")

    monkeypatch.setattr(measure, f"measure_{what}", refuse)
    before = record.read_bytes()
    assert code_of(what) == "this says nothing"
    assert record.read_bytes() == before
